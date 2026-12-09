const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const inkling2 = @import("models/inkling2.zig");
const inkling2_mtp = @import("models/inkling2_mtp.zig");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");
const ink_chat = @import("inkling_chat_template.zig");
const sampler = @import("sampler.zig");
const prompt_lookup = @import("prompt_lookup.zig");
const server_mod = @import("server.zig");

const c = @cImport({
    @cInclude("arpa/inet.h");
    @cInclude("errno.h");
    @cInclude("fcntl.h");
    @cInclude("netinet/in.h");
    @cInclude("netinet/tcp.h");
    @cInclude("signal.h");
    @cInclude("sys/socket.h");
    @cInclude("sys/stat.h");
    @cInclude("sys/time.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

const ZeroingAllocator = struct {
    child: std.mem.Allocator,

    fn allocator(self: *ZeroingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        if (new_len < memory.len) std.crypto.secureZero(u8, memory[new_len..]);
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        if (new_len < memory.len) std.crypto.secureZero(u8, memory[new_len..]);
        if (self.child.rawResize(memory, alignment, new_len, ret_addr)) return memory.ptr;
        const new_ptr = self.child.rawAlloc(new_len, alignment, ret_addr) orelse return null;
        const copy_len = @min(memory.len, new_len);
        @memcpy(new_ptr[0..copy_len], memory[0..copy_len]);
        std.crypto.secureZero(u8, memory);
        self.child.rawFree(memory, alignment, ret_addr);
        return new_ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *ZeroingAllocator = @ptrCast(@alignCast(ctx));
        std.crypto.secureZero(u8, memory);
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

const ApiMode = enum {
    openai_chat,
    openai_completions,
    ollama_chat,
    ollama_generate,

    fn isOllama(self: ApiMode) bool {
        return self == .ollama_chat or self == .ollama_generate;
    }
};

fn nowNs() u64 {
    var ts: c.struct_timespec = undefined;
    _ = c.clock_gettime(c.CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

fn unixSec() i64 {
    return @intCast(c.time(null));
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = c.send(fd, data.ptr + off, data.len - off, c.MSG_NOSIGNAL);
        if (n <= 0) return error.ClientDisconnected;
        off += @intCast(n);
    }
}

fn sendHttpResponse(fd: c_int, status: []const u8, content_type: []const u8, body: []const u8, cors_origin: ?[]const u8) void {
    var hdr_buf: [768]u8 = undefined;
    const hdr = if (cors_origin) |orig|
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: {s}\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
            .{ status, content_type, body.len, orig },
        ) catch return
    else
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{ status, content_type, body.len },
        ) catch return;
    writeAll(fd, hdr) catch return;
    if (body.len > 0) writeAll(fd, body) catch return;
}

fn sendJsonError(fd: c_int, status: []const u8, msg: []const u8, cors_origin: ?[]const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}", .{msg}) catch return;
    sendHttpResponse(fd, status, "application/json", body, cors_origin);
}

fn startSseStream(fd: c_int, cors_origin: ?[]const u8) !void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = if (cors_origin) |orig|
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: {s}\r\n\r\n",
            .{orig},
        )
    else
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
    try writeAll(fd, hdr);
}

fn startNdjsonStream(fd: c_int, cors_origin: ?[]const u8) !void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = if (cors_origin) |orig|
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: {s}\r\n\r\n",
            .{orig},
        )
    else
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
    try writeAll(fd, hdr);
}

const HttpRequest = struct {
    method: []u8,
    path: []u8,
    body: []u8,

    fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
        allocator.free(self.method);
        allocator.free(self.path);
        allocator.free(self.body);
    }
};

fn readHttpRequest(allocator: std.mem.Allocator, fd: c_int, max_body_bytes: usize) !HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    var tmp: [8192]u8 = undefined;

    var header_end: ?usize = null;
    while (header_end == null) {
        const n = c.recv(fd, &tmp, tmp.len, 0);
        if (n <= 0) return error.ClientDisconnected;
        try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            header_end = idx + 4;
        } else if (buf.items.len > 65536) {
            return error.HeaderTooLarge;
        }
    }

    const hdr_end = header_end.?;
    const headers = buf.items[0 .. hdr_end - 4];
    const line_end = std.mem.indexOf(u8, headers, "\r\n") orelse headers.len;
    const req_line = headers[0..line_end];

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = parts.next() orelse return error.MalformedRequest;
    const raw_path = parts.next() orelse return error.MalformedRequest;
    const path_s = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[0..q] else raw_path;

    const method_owned = try allocator.dupe(u8, method_s);
    errdefer allocator.free(method_owned);
    const path_owned = try allocator.dupe(u8, path_s);
    errdefer allocator.free(path_owned);

    var content_len: usize = 0;
    var is_chunked = false;
    var h_lines = std.mem.splitSequence(u8, headers[line_end..], "\r\n");
    while (h_lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            content_len = std.fmt.parseInt(usize, val, 10) catch 0;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (std.ascii.indexOfIgnoreCase(val, "chunked") != null) is_chunked = true;
        }
    }
    if (content_len > max_body_bytes) return error.BodyTooLarge;

    var body_out: std.ArrayList(u8) = .empty;
    errdefer body_out.deinit(allocator);

    if (is_chunked) {
        var raw_body: std.ArrayList(u8) = .empty;
        defer raw_body.deinit(allocator);
        try raw_body.appendSlice(allocator, buf.items[hdr_end..]);
        var pos: usize = 0;
        while (true) {
            while (std.mem.indexOfPos(u8, raw_body.items, pos, "\r\n") == null) {
                const n = c.recv(fd, &tmp, tmp.len, 0);
                if (n <= 0) return error.ClientDisconnected;
                try raw_body.appendSlice(allocator, tmp[0..@intCast(n)]);
                if (raw_body.items.len > max_body_bytes + 65536) return error.BodyTooLarge;
            }
            const crlf = std.mem.indexOfPos(u8, raw_body.items, pos, "\r\n").?;
            const sz_raw = std.mem.trim(u8, raw_body.items[pos..crlf], " \t");
            const sz_s = if (std.mem.indexOfScalar(u8, sz_raw, ';')) |semi| sz_raw[0..semi] else sz_raw;
            const chunk_sz = std.fmt.parseInt(usize, sz_s, 16) catch return error.MalformedChunk;
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            if (body_out.items.len + chunk_sz > max_body_bytes) return error.BodyTooLarge;
            while (raw_body.items.len < pos + chunk_sz + 2) {
                const n = c.recv(fd, &tmp, tmp.len, 0);
                if (n <= 0) return error.ClientDisconnected;
                try raw_body.appendSlice(allocator, tmp[0..@intCast(n)]);
                if (raw_body.items.len > max_body_bytes + 65536) return error.BodyTooLarge;
            }
            try body_out.appendSlice(allocator, raw_body.items[pos .. pos + chunk_sz]);
            pos += chunk_sz + 2;
        }
    } else if (content_len > 0) {
        try body_out.ensureTotalCapacity(allocator, content_len);
        const initial = @min(buf.items.len - hdr_end, content_len);
        try body_out.appendSlice(allocator, buf.items[hdr_end .. hdr_end + initial]);
        while (body_out.items.len < content_len) {
            const want = @min(tmp.len, content_len - body_out.items.len);
            const n = c.recv(fd, &tmp, want, 0);
            if (n <= 0) return error.ClientDisconnected;
            try body_out.appendSlice(allocator, tmp[0..@intCast(n)]);
        }
    }

    return .{
        .method = method_owned,
        .path = path_owned,
        .body = try body_out.toOwnedSlice(allocator),
    };
}

fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    if (obj.get(key)) |v| {
        if (v == .string) return v.string;
    }
    return null;
}

fn getOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    if (obj.get(key)) |v| {
        if (v == .bool) return v.bool;
    }
    return null;
}

fn getOptFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    if (obj.get(key)) |v| {
        switch (v) {
            .float => |f| return @floatCast(f),
            .integer => |n| return @floatFromInt(n),
            else => {},
        }
    }
    return null;
}

fn getOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    if (obj.get(key)) |v| {
        if (v == .integer and v.integer >= 0) {
            return @intCast(@min(v.integer, std.math.maxInt(u32)));
        }
    }
    return null;
}

fn getOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    if (obj.get(key)) |v| {
        if (v == .integer and v.integer >= 0) {
            return @intCast(v.integer);
        }
    }
    return null;
}

fn formatIsoTimestamp(buf: *[32]u8) []const u8 {
    const t = c.time(null);
    var tm: c.struct_tm = undefined;
    _ = c.gmtime_r(&t, &tm);
    return std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            @as(u32, @intCast(tm.tm_year + 1900)),
            @as(u32, @intCast(tm.tm_mon + 1)),
            @as(u32, @intCast(tm.tm_mday)),
            @as(u32, @intCast(tm.tm_hour)),
            @as(u32, @intCast(tm.tm_min)),
            @as(u32, @intCast(tm.tm_sec)),
        },
    ) catch "2026-01-01T00:00:00Z";
}

const InklingServerState = struct {
    allocator: std.mem.Allocator,
    cfg: server_mod.ServeConfig,
    model_name: []const u8,
    ctx: *vk_ctx.VkCtx,
    tok: *tok_mod.Tokenizer,
    model: *inkling2.Inkling2Model,
    mtp: ?*inkling2_mtp.Inkling2Mtp,
    cached_ids: std.ArrayList(u32),
    lookup: prompt_lookup.PromptLookupIndex,
    req_counter: u64 = 0,
    started_at: i64 = 0,
    model_size_bytes: u64 = 0,
    model_digest: [64]u8 = [_]u8{'0'} ** 64,

    fn resetAll(self: *InklingServerState) void {
        self.model.resetCache();
        if (self.mtp) |m| m.reset();
        if (self.cached_ids.items.len > 0) {
            std.crypto.secureZero(u32, self.cached_ids.items);
            self.cached_ids.clearRetainingCapacity();
        }
        self.lookup.reset();
    }
};

fn writeSseDelta(
    fd: c_int,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    delta_field: []const u8,
    delta_text: []const u8,
    is_completions: bool,
) !void {
    if (delta_text.len == 0) return;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    if (is_completions) {
        const prefix = try std.fmt.allocPrint(
            allocator,
            "data: {{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,\"text\":",
            .{ cmpl_id, created, model_name },
        );
        defer allocator.free(prefix);
        try out.appendSlice(allocator, prefix);
        try chat_mod.appendJsonString(&out, allocator, delta_text);
        try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
    } else {
        const prefix = try std.fmt.allocPrint(
            allocator,
            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":",
            .{ cmpl_id, created, model_name, delta_field },
        );
        defer allocator.free(prefix);
        try out.appendSlice(allocator, prefix);
        try chat_mod.appendJsonString(&out, allocator, delta_text);
        try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
    }
    try writeAll(fd, out.items);
}

fn writeSseToolCall(
    fd: c_int,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    tc_idx: usize,
    tc_id: []const u8,
    tc_name: []const u8,
    tc_args_json: []const u8,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    const prefix = try std.fmt.allocPrint(
        allocator,
        "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"{s}\",\"type\":\"function\",\"function\":{{\"name\":",
        .{ cmpl_id, created, model_name, tc_idx, tc_id },
    );
    defer allocator.free(prefix);
    try out.appendSlice(allocator, prefix);
    try chat_mod.appendJsonString(&out, allocator, tc_name);
    try out.appendSlice(allocator, ",\"arguments\":");
    try chat_mod.appendJsonString(&out, allocator, tc_args_json);
    try out.appendSlice(allocator, "}}]}},\"finish_reason\":null}]}\n\n");
    try writeAll(fd, out.items);
}

fn writeSseFinish(
    fd: c_int,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    finish_reason: []const u8,
    is_completions: bool,
) !void {
    const obj = if (is_completions) "text_completion" else "chat.completion.chunk";
    const chunk = if (is_completions)
        try std.fmt.allocPrint(
            allocator,
            "data: {{\"id\":\"{s}\",\"object\":\"{s}\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}\n\n",
            .{ cmpl_id, obj, created, model_name, finish_reason },
        )
    else
        try std.fmt.allocPrint(
            allocator,
            "data: {{\"id\":\"{s}\",\"object\":\"{s}\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\n",
            .{ cmpl_id, obj, created, model_name, finish_reason },
        );
    defer allocator.free(chunk);
    try writeAll(fd, chunk);
}

fn writeSseUsage(
    fd: c_int,
    allocator: std.mem.Allocator,
    cmpl_id: []const u8,
    created: i64,
    model_name: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    expose_cached: bool,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    const prefix = try std.fmt.allocPrint(
        allocator,
        "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}",
        .{ cmpl_id, created, model_name, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens },
    );
    defer allocator.free(prefix);
    try out.appendSlice(allocator, prefix);
    if (expose_cached) {
        var cb: [96]u8 = undefined;
        const cs = try std.fmt.bufPrint(&cb, ",\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}", .{cached_tokens});
        try out.appendSlice(allocator, cs);
    }
    try out.appendSlice(allocator, "}}\n\n");
    try writeAll(fd, out.items);
}

fn writeOllamaDelta(
    fd: c_int,
    allocator: std.mem.Allocator,
    model_name: []const u8,
    is_generate: bool,
    is_thinking: bool,
    text: []const u8,
) !void {
    if (text.len == 0) return;
    var ts_buf: [32]u8 = undefined;
    const ts = formatIsoTimestamp(&ts_buf);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":");
    try chat_mod.appendJsonString(&out, allocator, model_name);
    try out.appendSlice(allocator, ",\"created_at\":\"");
    try out.appendSlice(allocator, ts);
    if (is_generate) {
        if (is_thinking) {
            try out.appendSlice(allocator, "\",\"response\":\"\",\"thinking\":");
        } else {
            try out.appendSlice(allocator, "\",\"response\":");
        }
        try chat_mod.appendJsonString(&out, allocator, text);
    } else {
        if (is_thinking) {
            try out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":");
        } else {
            try out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":");
        }
        try chat_mod.appendJsonString(&out, allocator, text);
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, ",\"done\":false}\n");
    try writeAll(fd, out.items);
}

fn handleGenerate(
    st: *InklingServerState,
    allocator: std.mem.Allocator,
    fd: c_int,
    body: []const u8,
    api_mode: ApiMode,
) void {
    const is_ollama = api_mode.isOllama();
    const is_completions = (api_mode == .openai_completions or api_mode == .ollama_generate);

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        sendJsonError(fd, "400 Bad Request", "Invalid JSON body", st.cfg.cors_origin);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendJsonError(fd, "400 Bad Request", "JSON body must be an object", st.cfg.cors_origin);
        return;
    }
    const obj = parsed.value.object;

    const req_model = getOptString(obj, "model") orelse st.model_name;
    const stream = getOptBool(obj, "stream") orelse is_ollama;
    const include_usage = if (obj.get("stream_options")) |so|
        (if (so == .object) (getOptBool(so.object, "include_usage") orelse false) else false)
    else
        false;

    const opts_map: ?std.json.ObjectMap = if (obj.get("options")) |ov|
        (if (ov == .object) ov.object else null)
    else
        null;

    var max_tokens: u32 = st.cfg.default_max_tokens;
    if (opts_map) |om| {
        if (om.get("num_predict")) |np| {
            if (np == .integer and np.integer > 0) {
                max_tokens = @intCast(@min(np.integer, std.math.maxInt(u32)));
            }
        }
    }
    if (getOptU32(obj, "max_completion_tokens")) |mt| {
        max_tokens = mt;
    } else if (getOptU32(obj, "max_tokens")) |mt| {
        max_tokens = mt;
    }

    const s_cfg = sampler.SampleConfig{
        .temperature = (if (opts_map) |om| getOptFloat(om, "temperature") else null) orelse getOptFloat(obj, "temperature") orelse st.cfg.default_temp,
        .top_p = (if (opts_map) |om| getOptFloat(om, "top_p") else null) orelse getOptFloat(obj, "top_p") orelse st.cfg.default_top_p,
        .top_k = (if (opts_map) |om| getOptU32(om, "top_k") else null) orelse getOptU32(obj, "top_k") orelse st.cfg.default_top_k,
        .min_p = (if (opts_map) |om| getOptFloat(om, "min_p") else null) orelse getOptFloat(obj, "min_p") orelse 0.0,
        .repetition_penalty = (if (opts_map) |om| getOptFloat(om, "repeat_penalty") else null) orelse getOptFloat(obj, "repetition_penalty") orelse 1.0,
        .presence_penalty = (if (opts_map) |om| getOptFloat(om, "presence_penalty") else null) orelse getOptFloat(obj, "presence_penalty") orelse 0.0,
    };
    const seed_val: u64 = (if (opts_map) |om| getOptU64(om, "seed") else null) orelse getOptU64(obj, "seed") orelse nowNs();
    var rng = std.Random.Xoshiro256.init(seed_val);

    var enable_thinking: ?bool = getOptBool(obj, "enable_thinking");
    var reasoning_effort: ?[]const u8 = getOptString(obj, "reasoning_effort");
    var preserve_thinking: bool = true;
    if (obj.get("think")) |tv| {
        if (tv == .bool) {
            enable_thinking = tv.bool;
        } else if (tv == .string) {
            reasoning_effort = tv.string;
        }
    }
    if (obj.get("chat_template_kwargs")) |ctk| {
        if (ctk == .object) {
            if (getOptBool(ctk.object, "enable_thinking")) |b| enable_thinking = b;
            if (getOptString(ctk.object, "reasoning_effort")) |s| reasoning_effort = s;
            if (getOptBool(ctk.object, "preserve_thinking")) |b| preserve_thinking = b;
        }
    }

    // Handle keep_alive: 0 immediate session unload
    var unload_after = false;
    if (obj.get("keep_alive")) |ka| {
        if (ka == .integer and ka.integer == 0) unload_after = true;
        if (ka == .string and (std.mem.eql(u8, ka.string, "0") or std.mem.eql(u8, ka.string, "0s"))) unload_after = true;
    }

    // Build prompt token IDs
    var prompt_ids: []u32 = &.{};
    defer if (prompt_ids.len > 0) allocator.free(prompt_ids);

    if (api_mode == .openai_completions) {
        const p_str = getOptString(obj, "prompt") orelse {
            sendJsonError(fd, "400 Bad Request", "Missing prompt", st.cfg.cors_origin);
            return;
        };
        prompt_ids = st.tok.encode(allocator, p_str, true) catch {
            sendJsonError(fd, "500 Internal Server Error", "Tokenization failed", st.cfg.cors_origin);
            return;
        };
    } else if (api_mode == .ollama_generate) {
        const p_str = getOptString(obj, "prompt") orelse "";
        if (p_str.len == 0 and unload_after) {
            st.resetAll();
            var ts_buf: [32]u8 = undefined;
            const ts = formatIsoTimestamp(&ts_buf);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(allocator);
            const r = std.fmt.allocPrint(allocator, "{{\"model\":\"{s}\",\"created_at\":\"{s}\",\"response\":\"\",\"done\":true,\"done_reason\":\"unload\"}}", .{ req_model, ts }) catch return;
            defer allocator.free(r);
            sendHttpResponse(fd, "200 OK", "application/json", r, st.cfg.cors_origin);
            return;
        }
        const raw_mode = getOptBool(obj, "raw") orelse false;
        if (raw_mode) {
            prompt_ids = st.tok.encode(allocator, p_str, true) catch return;
        } else {
            var tmp_ids: std.ArrayList(u32) = .empty;
            errdefer tmp_ids.deinit(allocator);
            if (getOptString(obj, "system")) |sys_s| {
                if (sys_s.len > 0) {
                    tmp_ids.append(allocator, ink_chat.TOK_MSG_SYSTEM) catch return;
                    tmp_ids.append(allocator, ink_chat.TOK_CONTENT_TEXT) catch return;
                    st.tok.encodeAppend(sys_s, false, &tmp_ids, allocator) catch return;
                    tmp_ids.append(allocator, ink_chat.TOK_END_MESSAGE) catch return;
                }
            }
            const eff = ink_chat.resolveEffortStr(enable_thinking, reasoning_effort) catch "0.9";
            tmp_ids.append(allocator, ink_chat.TOK_MSG_SYSTEM) catch return;
            tmp_ids.append(allocator, ink_chat.TOK_CONTENT_TEXT) catch return;
            var ebuf: [64]u8 = undefined;
            const eline = std.fmt.bufPrint(&ebuf, "Thinking effort level: {s}", .{eff}) catch "Thinking effort level: 0.9";
            st.tok.encodeAppend(eline, false, &tmp_ids, allocator) catch return;
            tmp_ids.append(allocator, ink_chat.TOK_END_MESSAGE) catch return;

            tmp_ids.append(allocator, ink_chat.TOK_MSG_USER) catch return;
            tmp_ids.append(allocator, ink_chat.TOK_CONTENT_TEXT) catch return;
            st.tok.encodeAppend(p_str, false, &tmp_ids, allocator) catch return;
            tmp_ids.append(allocator, ink_chat.TOK_END_MESSAGE) catch return;
            prompt_ids = tmp_ids.toOwnedSlice(allocator) catch return;
        }
    } else {
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, "400 Bad Request", "Missing messages array", st.cfg.cors_origin);
            return;
        };
        const rendered = ink_chat.encodeChatMessages(
            st.tok,
            allocator,
            msgs_val,
            obj.get("tools"),
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
        ) catch {
            sendJsonError(fd, "400 Bad Request", "Invalid chat messages", st.cfg.cors_origin);
            return;
        };
        prompt_ids = rendered.ids;
    }

    if (prompt_ids.len == 0) {
        sendJsonError(fd, "400 Bad Request", "Empty prompt", st.cfg.cors_origin);
        return;
    }
    if (prompt_ids.len + 16 >= st.model.max_full_ctx) {
        sendJsonError(fd, "400 Bad Request", "Prompt exceeds max_ctx", st.cfg.cors_origin);
        return;
    }

    st.req_counter += 1;
    const req_id = st.req_counter;
    const created = unixSec();
    var id_buf: [64]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "chatcmpl-nanovk-ink-{d}", .{req_id}) catch "chatcmpl-nanovk";

    if (stream) {
        if (is_ollama) {
            startNdjsonStream(fd, st.cfg.cors_origin) catch return;
        } else {
            startSseStream(fd, st.cfg.cors_origin) catch return;
        }
    }

    const t_req_start = nowNs();

    // Monotonic prefix cache match: reuse live KV + conv + MTP state if prompt strictly extends cached_ids!
    var cached_tokens: usize = 0;
    if (st.cfg.enable_prefix_cache and
        st.cached_ids.items.len > 0 and
        prompt_ids.len > st.cached_ids.items.len and
        st.model.pos == st.cached_ids.items.len and
        std.mem.eql(u32, prompt_ids[0..st.cached_ids.items.len], st.cached_ids.items))
    {
        cached_tokens = st.cached_ids.items.len;
    } else {
        st.resetAll();
    }

    // Build O(1) prompt lookup index over prompt + generated history
    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(allocator);
    hist.ensureTotalCapacity(allocator, prompt_ids.len + 256) catch {};
    hist.appendSlice(allocator, prompt_ids) catch {};
    st.lookup.reset();
    st.lookup.indexUpTo(allocator, hist.items) catch {};

    const greedy = s_cfg.isGreedy();
    const use_mtp = (st.mtp != null);

    var seen_counts: std.AutoHashMapUnmanaged(u32, u32) = .{};
    defer seen_counts.deinit(allocator);
    const seen_ptr: ?*const std.AutoHashMapUnmanaged(u32, u32) = if (s_cfg.hasPenalties()) &seen_counts else null;

    // 1. Batched prefill (chunks up to MAX_BATCH=30, final logits chunk <= MAX_LOGITS_BATCH=8) with SSE keepalives
    const t_pf_start = nowNs();
    var last_ka = t_pf_start;
    var first_tok: u32 = 0;
    var off: usize = cached_tokens;
    var pf_chunks: usize = 0;
    const mtp_obs_start: usize = if (prompt_ids.len > inkling2_mtp.CTX_CAP) (prompt_ids.len - inkling2_mtp.CTX_CAP) else 0;
    while (off < prompt_ids.len) {
        const rem = prompt_ids.len - off;
        const n: usize = if (rem <= inkling2.MAX_LOGITS_BATCH)
            rem
        else if (rem <= inkling2.MAX_BATCH)
            rem - 1 // leave 1 final token for logits <= MAX_LOGITS_BATCH
        else
            inkling2.MAX_BATCH;
        const is_last = (off + n == prompt_ids.len);
        const need_mtp_obs = use_mtp and (off + n > mtp_obs_start);
        const pos0: u32 = st.model.pos;
        const br = st.model.stepBatch(
            prompt_ids[off .. off + n],
            is_last,
            is_last and !greedy,
            need_mtp_obs,
            false,
        ) catch return;
        if (st.mtp) |m| {
            if (need_mtp_obs) {
                m.observeAndStage(@intCast(n), @intCast(n), pos0) catch return;
            } else {
                m.ctx_total = pos0 + @as(u32, @intCast(n));
            }
        }
        if (st.cfg.enable_prefix_cache) {
            st.cached_ids.appendSlice(st.allocator, prompt_ids[off .. off + n]) catch {};
        }
        if (is_last) {
            if (greedy) {
                first_tok = br.next_toks[n - 1];
            } else {
                const dist = sampler.buildFilteredDistF32(st.model.logitsF32Row(n - 1), s_cfg, seen_ptr);
                first_tok = dist.sample(&rng);
            }
        }
        off += n;
        pf_chunks += 1;
        if (st.model.hotCacheHasEmptySlots()) {
            _ = st.model.syncHotExpertsCapped(96, 24);
        } else if (pf_chunks % 4 == 0) {
            _ = st.model.syncHotExpertsCapped(64, 16);
        }
        if (stream and !is_ollama and !is_last) {
            const now = nowNs();
            if (now - last_ka >= 2_000_000_000) {
                writeAll(fd, ": keepalive\n\n") catch return;
                last_ka = now;
            }
        }
    }
    _ = st.model.syncHotExpertsCapped(64, 24);
    const pf_ns = nowNs() - t_pf_start;

    // 2. Speculative decode loop (8-token Markov MTP + O(1) PromptLookupIndex)
    const t_gen_start = nowNs();
    var parser = ink_chat.InklingStreamParser{};
    defer parser.deinit(allocator);

    var full_content: std.ArrayList(u8) = .empty;
    defer full_content.deinit(allocator);
    var full_reasoning: std.ArrayList(u8) = .empty;
    defer full_reasoning.deinit(allocator);

    const EmittedTc = struct { id: []u8, name: []u8, args: []u8 };
    var all_tcs: std.ArrayList(EmittedTc) = .empty;
    defer {
        for (all_tcs.items) |tc| {
            allocator.free(tc.id);
            allocator.free(tc.name);
            allocator.free(tc.args);
        }
        all_tcs.deinit(allocator);
    }

    var events: std.ArrayList(ink_chat.StreamEvent) = .empty;
    defer events.deinit(allocator);

    var completion_tokens: u32 = 0;
    var stopped = false;
    var hit_length = false;
    var cur_tok: u32 = first_tok;
    var total_drafted: usize = 0;
    var total_accepted: usize = 0;
    var ng_accepted: usize = 0;
    var ng_rounds: usize = 0;

    const emitTok = struct {
        fn run(
            st_in: *InklingServerState,
            alloc_in: std.mem.Allocator,
            fd_in: c_int,
            tok_id: u32,
            parser_in: *ink_chat.InklingStreamParser,
            events_in: *std.ArrayList(ink_chat.StreamEvent),
            full_c: *std.ArrayList(u8),
            full_r: *std.ArrayList(u8),
            tcs: *std.ArrayList(EmittedTc),
            is_stream: bool,
            is_ol: bool,
            is_cmpl: bool,
            cid: []const u8,
            cr: i64,
            mname: []const u8,
            rid: u64,
        ) !void {
            events_in.clearRetainingCapacity();
            if (is_cmpl) {
                if (tok_id < st_in.tok.base_vocab_size) {
                    var out: std.ArrayList(u8) = .empty;
                    errdefer out.deinit(alloc_in);
                    try parser_in.utf8_dec.pushBytes(st_in.tok.tokenBytes(tok_id), &out, alloc_in);
                    if (out.items.len > 0) {
                        if (is_stream) {
                            if (is_ol) {
                                try writeOllamaDelta(fd_in, alloc_in, mname, true, false, out.items);
                            } else {
                                try writeSseDelta(fd_in, alloc_in, cid, cr, mname, "text", out.items, true);
                            }
                        } else {
                            try full_c.appendSlice(alloc_in, out.items);
                        }
                    }
                    out.deinit(alloc_in);
                }
                return;
            }
            try parser_in.pushToken(st_in.tok, alloc_in, tok_id, events_in);
            for (events_in.items) |ev| {
                switch (ev) {
                    .content => |txt| {
                        defer alloc_in.free(txt);
                        if (is_stream) {
                            if (is_ol) {
                                try writeOllamaDelta(fd_in, alloc_in, mname, false, false, txt);
                            } else {
                                try writeSseDelta(fd_in, alloc_in, cid, cr, mname, "content", txt, false);
                            }
                        } else {
                            try full_c.appendSlice(alloc_in, txt);
                        }
                    },
                    .reasoning => |txt| {
                        defer alloc_in.free(txt);
                        if (is_stream) {
                            if (is_ol) {
                                try writeOllamaDelta(fd_in, alloc_in, mname, false, true, txt);
                            } else {
                                try writeSseDelta(fd_in, alloc_in, cid, cr, mname, "reasoning_content", txt, false);
                            }
                        } else {
                            try full_r.appendSlice(alloc_in, txt);
                        }
                    },
                    .tool_call => |tc| {
                        const tc_idx = tcs.items.len;
                        const tc_id = try std.fmt.allocPrint(alloc_in, "call_ink_{d}_{d}", .{ rid, tc_idx });
                        try tcs.append(alloc_in, .{ .id = tc_id, .name = tc.name, .args = tc.arguments_json });
                        if (is_stream and !is_ol) {
                            try writeSseToolCall(fd_in, alloc_in, cid, cr, mname, tc_idx, tc_id, tc.name, tc.arguments_json);
                        }
                    },
                }
            }
        }
    }.run;

    // Emit first generated token from prefill
    if (max_tokens > 0) {
        if (ink_chat.isStopToken(cur_tok)) {
            stopped = true;
        } else {
            completion_tokens += 1;
            if (s_cfg.hasPenalties()) {
                const gop = seen_counts.getOrPut(allocator, cur_tok) catch return;
                if (!gop.found_existing) gop.value_ptr.* = 0;
                gop.value_ptr.* += 1;
            }
            emitTok(st, allocator, fd, cur_tok, &parser, &events, &full_content, &full_reasoning, &all_tcs, stream, is_ollama, is_completions, cmpl_id, created, req_model, req_id) catch {
                stopped = true;
            };
        }
    }

    var drafts: [inkling2_mtp.GAMMA]u32 = undefined;
    var verify_buf: [inkling2.MAX_LOGITS_BATCH]u32 = undefined;
    var cur_gamma: u32 = 3;
    var copy_streak: usize = 0;
    var dec_rounds: usize = 0;

    while (!stopped and completion_tokens < max_tokens and st.model.pos + 8 < st.model.max_full_ctx) {
        const rem_budget: u32 = max_tokens - completion_tokens;
        const pos0: u32 = st.model.pos;
        verify_buf[0] = cur_tok;

        var n_draft: u32 = 0;
        var used_ng = false;

        // Try O(1) prompt suffix lookup outside reasoning blocks (up to 7 draft tokens in MAX_BATCH=8!)
        if (!parser.inReasoning() and rem_budget >= 4) {
            var ng_buf: [7]u32 = undefined;
            const min_mlen: usize = if (copy_streak >= 2) 4 else if (copy_streak >= 1) 5 else 6;
            const mres = st.lookup.match(hist.items, cur_tok, min_mlen, 5, 7, rem_budget, &ng_buf);
            if (mres.draft_len >= 3) {
                for (0..mres.draft_len) |j| verify_buf[1 + j] = ng_buf[j];
                n_draft = @intCast(mres.draft_len);
                used_ng = true;
                ng_rounds += 1;
            }
        }

        // Otherwise use Inkling 2's 8-token Markov MTP drafter (adaptive gamma 1..5)
        if (n_draft == 0 and use_mtp and rem_budget >= 2) {
            const want_g: u32 = @min(cur_gamma, rem_budget - 1);
            st.mtp.?.draft(cur_tok, pos0, want_g, drafts[0..want_g]) catch break;
            for (0..want_g) |j| verify_buf[1 + j] = drafts[j];
            n_draft = want_g;
        }

        const S: u32 = 1 + n_draft;
        const br = st.model.stepBatch(
            verify_buf[0..S],
            true,
            !greedy,
            use_mtp,
            n_draft > 0,
        ) catch break;

        total_drafted += n_draft;

        var n_acc: u32 = 0;
        var bonus: u32 = 0;
        if (greedy) {
            while (n_acc < n_draft) : (n_acc += 1) {
                if (br.next_toks[n_acc] != verify_buf[1 + n_acc]) break;
            }
            bonus = br.next_toks[n_acc];
        } else {
            var diverged = false;
            for (0..n_draft) |j| {
                const dist = sampler.buildFilteredDistF32(st.model.logitsF32Row(j), s_cfg, seen_ptr);
                const d_tok = verify_buf[1 + j];
                const p_d = dist.probOf(d_tok);
                const u = rng.random().float(f32);
                if (p_d > 0.0 and u < p_d) {
                    n_acc += 1;
                } else {
                    bonus = sampler.sampleExcluding(&dist, d_tok, &rng);
                    diverged = true;
                    break;
                }
            }
            if (!diverged) {
                const dist = sampler.buildFilteredDistF32(st.model.logitsF32Row(n_acc), s_cfg, seen_ptr);
                bonus = dist.sample(&rng);
            }
        }

        total_accepted += n_acc;
        if (used_ng) {
            ng_accepted += n_acc;
            copy_streak = if (n_acc >= 2) copy_streak + 1 else 0;
        } else {
            copy_streak = 0;
            if (n_draft > 0) {
                if (n_acc == n_draft) {
                    cur_gamma = @min(cur_gamma + 1, 5);
                } else if (n_acc == 0) {
                    cur_gamma = if (cur_gamma > 1) cur_gamma - 1 else 1;
                } else if (n_acc + 1 < n_draft) {
                    cur_gamma = @max(n_acc + 1, 1);
                }
            }
        }

        const keep: u32 = 1 + n_acc;
        st.model.rewindTo(pos0, S, keep);
        if (st.mtp) |m| {
            m.observeAndStage(S, keep, pos0) catch break;
        }
        if (st.cfg.enable_prefix_cache) {
            st.cached_ids.appendSlice(st.allocator, verify_buf[0..keep]) catch {};
        }
        hist.appendSlice(allocator, verify_buf[0..keep]) catch {};
        st.lookup.indexUpTo(allocator, hist.items) catch {};
        dec_rounds += 1;
        if (st.model.hotCacheHasEmptySlots()) {
            if (dec_rounds % 2 == 0) _ = st.model.syncHotExpertsCapped(48, 12);
        } else if (dec_rounds % 6 == 0) {
            _ = st.model.syncHotExpertsCapped(24, 6);
        }

        // Emit accepted draft tokens
        for (0..n_acc) |j| {
            const tok_id = verify_buf[1 + j];
            if (ink_chat.isStopToken(tok_id)) {
                stopped = true;
                break;
            }
            completion_tokens += 1;
            if (s_cfg.hasPenalties()) {
                const gop = seen_counts.getOrPut(allocator, tok_id) catch break;
                if (!gop.found_existing) gop.value_ptr.* = 0;
                gop.value_ptr.* += 1;
            }
            emitTok(st, allocator, fd, tok_id, &parser, &events, &full_content, &full_reasoning, &all_tcs, stream, is_ollama, is_completions, cmpl_id, created, req_model, req_id) catch {
                stopped = true;
                break;
            };
            if (completion_tokens >= max_tokens) {
                hit_length = true;
                break;
            }
        }
        if (stopped or hit_length) break;

        // Emit bonus token
        if (ink_chat.isStopToken(bonus)) {
            stopped = true;
            break;
        }
        completion_tokens += 1;
        cur_tok = bonus;
        if (s_cfg.hasPenalties()) {
            const gop = seen_counts.getOrPut(allocator, bonus) catch break;
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
        emitTok(st, allocator, fd, bonus, &parser, &events, &full_content, &full_reasoning, &all_tcs, stream, is_ollama, is_completions, cmpl_id, created, req_model, req_id) catch {
            stopped = true;
            break;
        };
    }

    if (!stopped and completion_tokens >= max_tokens) hit_length = true;

    // Flush any remaining UTF-8 or buffered tool call
    events.clearRetainingCapacity();
    parser.finish(allocator, &events) catch {};
    for (events.items) |ev| {
        switch (ev) {
            .content => |txt| {
                defer allocator.free(txt);
                if (stream) {
                    if (is_ollama) {
                        writeOllamaDelta(fd, allocator, req_model, is_completions, false, txt) catch {};
                    } else {
                        writeSseDelta(fd, allocator, cmpl_id, created, req_model, if (is_completions) "text" else "content", txt, is_completions) catch {};
                    }
                } else {
                    full_content.appendSlice(allocator, txt) catch {};
                }
            },
            .reasoning => |txt| {
                defer allocator.free(txt);
                if (stream) {
                    if (is_ollama) {
                        writeOllamaDelta(fd, allocator, req_model, is_completions, true, txt) catch {};
                    } else {
                        writeSseDelta(fd, allocator, cmpl_id, created, req_model, "reasoning_content", txt, false) catch {};
                    }
                } else {
                    full_reasoning.appendSlice(allocator, txt) catch {};
                }
            },
            .tool_call => |tc| {
                const tc_idx = all_tcs.items.len;
                const tc_id = std.fmt.allocPrint(allocator, "call_ink_{d}_{d}", .{ req_id, tc_idx }) catch continue;
                all_tcs.append(allocator, .{ .id = tc_id, .name = tc.name, .args = tc.arguments_json }) catch continue;
                if (stream and !is_ollama) {
                    writeSseToolCall(fd, allocator, cmpl_id, created, req_model, tc_idx, tc_id, tc.name, tc.arguments_json) catch {};
                }
            },
        }
    }

    const gen_ns = nowNs() - t_gen_start;
    const total_ns = nowNs() - t_req_start;
    const finish_reason: []const u8 = if (all_tcs.items.len > 0)
        "tool_calls"
    else if (hit_length)
        "length"
    else
        "stop";

    if (stream) {
        if (is_ollama) {
            var ts_buf: [32]u8 = undefined;
            const ts = formatIsoTimestamp(&ts_buf);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(allocator);
            out.appendSlice(allocator, "{\"model\":") catch return;
            chat_mod.appendJsonString(&out, allocator, req_model) catch return;
            out.appendSlice(allocator, ",\"created_at\":\"") catch return;
            out.appendSlice(allocator, ts) catch return;
            if (is_completions) {
                out.appendSlice(allocator, "\",\"response\":\"\"") catch return;
            } else {
                out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"") catch return;
                if (all_tcs.items.len > 0) {
                    out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                    for (all_tcs.items, 0..) |tc, ti| {
                        if (ti > 0) out.append(allocator, ',') catch return;
                        out.appendSlice(allocator, "{\"function\":{\"name\":") catch return;
                        chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                        out.appendSlice(allocator, ",\"arguments\":") catch return;
                        out.appendSlice(allocator, tc.args) catch return;
                        out.appendSlice(allocator, "}}") catch return;
                    }
                    out.append(allocator, ']') catch return;
                }
                out.append(allocator, '}') catch return;
            }
            const tail = std.fmt.allocPrint(
                allocator,
                ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}\n",
                .{ finish_reason, total_ns, prompt_ids.len, pf_ns, completion_tokens, gen_ns },
            ) catch return;
            defer allocator.free(tail);
            out.appendSlice(allocator, tail) catch return;
            writeAll(fd, out.items) catch {};
        } else {
            writeSseFinish(fd, allocator, cmpl_id, created, req_model, finish_reason, is_completions) catch {};
            if (include_usage) {
                writeSseUsage(fd, allocator, cmpl_id, created, req_model, prompt_ids.len, completion_tokens, cached_tokens, st.cfg.enable_prefix_cache) catch {};
            }
            writeAll(fd, "data: [DONE]\n\n") catch {};
        }
    } else {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);
        if (is_ollama) {
            var ts_buf: [32]u8 = undefined;
            const ts = formatIsoTimestamp(&ts_buf);
            out.appendSlice(allocator, "{\"model\":") catch return;
            chat_mod.appendJsonString(&out, allocator, req_model) catch return;
            out.appendSlice(allocator, ",\"created_at\":\"") catch return;
            out.appendSlice(allocator, ts) catch return;
            if (is_completions) {
                out.appendSlice(allocator, "\",\"response\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
                if (full_reasoning.items.len > 0) {
                    out.appendSlice(allocator, ",\"thinking\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
                }
            } else {
                out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
                if (full_reasoning.items.len > 0) {
                    out.appendSlice(allocator, ",\"thinking\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
                }
                if (all_tcs.items.len > 0) {
                    out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                    for (all_tcs.items, 0..) |tc, ti| {
                        if (ti > 0) out.append(allocator, ',') catch return;
                        out.appendSlice(allocator, "{\"function\":{\"name\":") catch return;
                        chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                        out.appendSlice(allocator, ",\"arguments\":") catch return;
                        out.appendSlice(allocator, tc.args) catch return;
                        out.appendSlice(allocator, "}}") catch return;
                    }
                    out.append(allocator, ']') catch return;
                }
                out.append(allocator, '}') catch return;
            }
            const tail = std.fmt.allocPrint(
                allocator,
                ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}",
                .{ finish_reason, total_ns, prompt_ids.len, pf_ns, completion_tokens, gen_ns },
            ) catch return;
            defer allocator.free(tail);
            out.appendSlice(allocator, tail) catch return;
            sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
        } else {
            const prefix = std.fmt.allocPrint(
                allocator,
                "{{\"id\":\"{s}\",\"object\":\"{s}\",\"created\":{d},\"model\":\"{s}\",\"system_fingerprint\":\"nanovk\",\"choices\":[{{\"index\":0,",
                .{ cmpl_id, if (is_completions) "text_completion" else "chat.completion", created, req_model },
            ) catch return;
            defer allocator.free(prefix);
            out.appendSlice(allocator, prefix) catch return;
            if (is_completions) {
                out.appendSlice(allocator, "\"text\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
            } else {
                out.appendSlice(allocator, "\"message\":{\"role\":\"assistant\",\"content\":") catch return;
                if (full_content.items.len == 0 and all_tcs.items.len > 0) {
                    out.appendSlice(allocator, "null") catch return;
                } else {
                    chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
                }
                if (full_reasoning.items.len > 0) {
                    out.appendSlice(allocator, ",\"reasoning_content\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
                }
                if (all_tcs.items.len > 0) {
                    out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                    for (all_tcs.items, 0..) |tc, ti| {
                        if (ti > 0) out.append(allocator, ',') catch return;
                        out.appendSlice(allocator, "{\"id\":\"") catch return;
                        out.appendSlice(allocator, tc.id) catch return;
                        out.appendSlice(allocator, "\",\"type\":\"function\",\"function\":{\"name\":") catch return;
                        chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                        out.appendSlice(allocator, ",\"arguments\":") catch return;
                        chat_mod.appendJsonString(&out, allocator, tc.args) catch return;
                        out.appendSlice(allocator, "}}") catch return;
                    }
                    out.append(allocator, ']') catch return;
                }
                out.append(allocator, '}') catch return;
            }
            const usage_s = if (st.cfg.enable_prefix_cache)
                std.fmt.allocPrint(
                    allocator,
                    ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
                    .{ finish_reason, prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens, cached_tokens },
                ) catch return
            else
                std.fmt.allocPrint(
                    allocator,
                    ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ finish_reason, prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens },
                ) catch return;
            defer allocator.free(usage_s);
            out.appendSlice(allocator, usage_s) catch return;
            sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
        }
    }

    const gen_s = @as(f64, @floatFromInt(gen_ns)) / 1e9;
    const tok_s = if (gen_s > 0.0) @as(f64, @floatFromInt(completion_tokens)) / gen_s else 0.0;
    const acc_pct = if (total_drafted > 0) 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)) else 0.0;
    const hr = st.model.hotCacheHitRatePair();
    std.debug.print(
        "[ink req #{d}] prompt={d} (cached={d}) prefill={d:.1}ms | gen={d} tok ({d:.2} tok/s, spec={d:.1}% ng={d}/{d}, hot={d:.1}%/{d:.1}%) | finish={s}\n",
        .{
            req_id,
            prompt_ids.len,
            cached_tokens,
            @as(f64, @floatFromInt(pf_ns)) / 1e6,
            completion_tokens,
            tok_s,
            acc_pct,
            ng_accepted,
            ng_rounds,
            hr.nvfp4,
            hr.mxfp8,
            finish_reason,
        },
    );

    if (!st.cfg.enable_prefix_cache or unload_after) {
        st.resetAll();
    }
}

fn handleConnection(st: *InklingServerState, req_alloc: std.mem.Allocator, fd: c_int) void {
    defer _ = c.close(fd);
    var one: c_int = 1;
    _ = c.setsockopt(fd, c.IPPROTO_TCP, c.TCP_NODELAY, &one, @sizeOf(c_int));
    if (st.cfg.io_timeout_sec > 0) {
        const tv = c.struct_timeval{ .tv_sec = @intCast(st.cfg.io_timeout_sec), .tv_usec = 0 };
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_RCVTIMEO, &tv, @sizeOf(c.struct_timeval));
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_SNDTIMEO, &tv, @sizeOf(c.struct_timeval));
    }

    var req = readHttpRequest(req_alloc, fd, st.cfg.max_body_bytes) catch return;
    defer req.deinit(req_alloc);

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        sendHttpResponse(fd, "204 No Content", "text/plain", "", st.cfg.cors_origin);
        return;
    }

    if (std.mem.eql(u8, req.method, "GET")) {
        if (std.mem.eql(u8, req.path, "/health")) {
            sendHttpResponse(fd, "200 OK", "application/json", "{\"status\":\"ok\"}", st.cfg.cors_origin);
        } else if (std.mem.eql(u8, req.path, "/")) {
            sendHttpResponse(fd, "200 OK", "text/plain", "Ollama is running", st.cfg.cors_origin);
        } else if (std.mem.eql(u8, req.path, "/api/version")) {
            sendHttpResponse(fd, "200 OK", "application/json", "{\"version\":\"0.6.5\"}", st.cfg.cors_origin);
        } else if (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models")) {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(req_alloc);
            out.appendSlice(req_alloc, "{\"object\":\"list\",\"data\":[") catch return;
            const entry = std.fmt.allocPrint(
                req_alloc,
                "{{\"id\":\"{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"nanovk\"}}",
                .{ st.model_name, st.started_at },
            ) catch return;
            defer req_alloc.free(entry);
            out.appendSlice(req_alloc, entry) catch return;
            for (st.cfg.model_aliases) |al| {
                const aent = std.fmt.allocPrint(
                    req_alloc,
                    ",{{\"id\":\"{s}\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"nanovk\"}}",
                    .{ al, st.started_at },
                ) catch continue;
                defer req_alloc.free(aent);
                out.appendSlice(req_alloc, aent) catch {};
            }
            out.appendSlice(req_alloc, "]}") catch return;
            sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
        } else if (std.mem.eql(u8, req.path, "/api/tags")) {
            var ts_buf: [32]u8 = undefined;
            const ts = formatIsoTimestamp(&ts_buf);
            const body = std.fmt.allocPrint(
                req_alloc,
                "{{\"models\":[{{\"name\":\"{s}\",\"model\":\"{s}\",\"modified_at\":\"{s}\",\"size\":{d},\"digest\":\"{s}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"inkling2\",\"parameter_size\":\"26.4B\",\"quantization_level\":\"NVFP4\"}}}}]}}",
                .{ st.model_name, st.model_name, ts, st.model_size_bytes, st.model_digest },
            ) catch return;
            defer req_alloc.free(body);
            sendHttpResponse(fd, "200 OK", "application/json", body, st.cfg.cors_origin);
        } else if (std.mem.eql(u8, req.path, "/api/ps")) {
            var ts_buf: [32]u8 = undefined;
            const ts = formatIsoTimestamp(&ts_buf);
            const vram = st.model.vramAllocatedBytes();
            const body = std.fmt.allocPrint(
                req_alloc,
                "{{\"models\":[{{\"name\":\"{s}\",\"model\":\"{s}\",\"size\":{d},\"digest\":\"{s}\",\"size_vram\":{d},\"expires_at\":\"{s}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"inkling2\",\"parameter_size\":\"26.4B\",\"quantization_level\":\"NVFP4\"}}}}]}}",
                .{ st.model_name, st.model_name, st.model_size_bytes, st.model_digest, vram, ts },
            ) catch return;
            defer req_alloc.free(body);
            sendHttpResponse(fd, "200 OK", "application/json", body, st.cfg.cors_origin);
        } else {
            sendJsonError(fd, "404 Not Found", "Not found", st.cfg.cors_origin);
        }
        return;
    }

    if (std.mem.eql(u8, req.method, "POST")) {
        if (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions")) {
            handleGenerate(st, req_alloc, fd, req.body, .openai_chat);
        } else if (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions")) {
            handleGenerate(st, req_alloc, fd, req.body, .openai_completions);
        } else if (std.mem.eql(u8, req.path, "/api/chat")) {
            handleGenerate(st, req_alloc, fd, req.body, .ollama_chat);
        } else if (std.mem.eql(u8, req.path, "/api/generate")) {
            handleGenerate(st, req_alloc, fd, req.body, .ollama_generate);
        } else {
            sendJsonError(fd, "404 Not Found", "Not found", st.cfg.cors_origin);
        }
        return;
    }

    sendJsonError(fd, "405 Method Not Allowed", "Method not allowed", st.cfg.cors_origin);
}

pub fn runInklingServer(allocator: std.mem.Allocator, cfg: server_mod.ServeConfig) !void {
    const t0 = nowNs();

    var ctx = try vk_ctx.VkCtx.initOpts(cfg.gpu_pci_bus);
    defer ctx.deinit();

    var tok = try tok_mod.Tokenizer.initFromDir(allocator, cfg.model_dir);
    defer tok.deinit();

    var model = try inkling2.Inkling2Model.init(allocator, &ctx, cfg.model_dir, cfg.max_ctx);
    defer model.deinit();

    var mtp_storage: inkling2_mtp.Inkling2Mtp = undefined;
    var mtp_ptr: ?*inkling2_mtp.Inkling2Mtp = null;
    if (cfg.use_mtp) {
        var mtp_path_buf: [1024]u8 = undefined;
        const mtp_path = try std.fmt.bufPrint(&mtp_path_buf, "{s}/mtp.safetensors", .{cfg.model_dir});
        if (inkling2_mtp.Inkling2Mtp.init(allocator, &ctx, &model, mtp_path)) |m| {
            mtp_storage = m;
            mtp_ptr = &mtp_storage;
        } else |err| {
            std.debug.print("  [inkling serve] MTP drafter unavailable ({any}), continuing with plain decode\n", .{err});
        }
    }
    defer if (mtp_ptr) |m| m.deinit();

    var lookup = try prompt_lookup.PromptLookupIndex.init(allocator);
    defer lookup.deinit(allocator);

    const resolved_name: []const u8 = if (std.mem.eql(u8, cfg.model_name, "qwen4-35b-a3b")) "inkling-2-mini" else cfg.model_name;

    var st = InklingServerState{
        .allocator = allocator,
        .cfg = cfg,
        .model_name = resolved_name,
        .ctx = &ctx,
        .tok = &tok,
        .model = &model,
        .mtp = mtp_ptr,
        .cached_ids = .empty,
        .lookup = lookup,
        .started_at = unixSec(),
        .model_size_bytes = model.store.total_bytes,
    };
    defer st.cached_ids.deinit(allocator);

    _ = c.signal(c.SIGPIPE, c.SIG_IGN);

    const listen_fd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var reuse: c_int = 1;
    _ = c.setsockopt(listen_fd, c.SOL_SOCKET, c.SO_REUSEADDR, &reuse, @sizeOf(c_int));

    var addr = std.mem.zeroes(c.struct_sockaddr_in);
    addr.sin_family = c.AF_INET;
    addr.sin_port = c.htons(cfg.port);
    const host_z = try allocator.dupeZ(u8, cfg.host);
    defer allocator.free(host_z);
    if (c.inet_pton(c.AF_INET, host_z.ptr, &addr.sin_addr) != 1) {
        std.debug.print("Invalid numeric --host IPv4 address '{s}'\n", .{cfg.host});
        return error.InvalidHostAddress;
    }

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) < 0) {
        std.debug.print("bind({s}:{d}) failed\n", .{ cfg.host, cfg.port });
        return error.BindFailed;
    }
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    var pci_buf: [32]u8 = undefined;
    const load_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    std.debug.print(
        "nanovk Inkling2 server ready in {d:.2} s (gpu={s} pci={s}, model={s}, max_ctx={d}, vram={d:.2} GiB, mtp={any})\n",
        .{
            load_s,
            ctx.info.nameSlice(),
            ctx.info.formatPciBus(&pci_buf),
            resolved_name,
            cfg.max_ctx,
            @as(f64, @floatFromInt(model.vramAllocatedBytes())) / (1024.0 * 1024.0 * 1024.0),
            mtp_ptr != null,
        },
    );
    std.debug.print(
        "Listening on http://{s}:{d} (OpenAI /v1 + Ollama /api, prefix_cache={any}, io_timeout={d}s, cors={s})\n",
        .{ cfg.host, cfg.port, cfg.enable_prefix_cache, cfg.io_timeout_sec, cfg.cors_origin orelse "none" },
    );

    var zero_alloc_wrap = ZeroingAllocator{ .child = allocator };
    const req_alloc = zero_alloc_wrap.allocator();

    while (true) {
        const client_fd = c.accept(listen_fd, null, null);
        if (client_fd < 0) continue;
        handleConnection(&st, req_alloc, client_fd);
    }
}
