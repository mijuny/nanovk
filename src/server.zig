const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const ane_ctx = @import("backend/ane_ctx.zig");
const qwen4 = @import("models/qwen4.zig");
const qwen4_ane = @import("models/qwen4_ane.zig");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");
const inkling_chat = @import("inkling_chat_template.zig");
const inkling_server = @import("inkling_server.zig");
const sampler = @import("sampler.zig");
const prompt_lookup = @import("prompt_lookup.zig");

const c = @cImport({
    @cInclude("arpa/inet.h");
    @cInclude("errno.h");
    @cInclude("fcntl.h");
    @cInclude("netinet/in.h");
    @cInclude("netinet/tcp.h");
    @cInclude("poll.h");
    @cInclude("signal.h");
    @cInclude("sys/socket.h");
    @cInclude("sys/stat.h");
    @cInclude("sys/time.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

pub const ServeConfig = struct {
    model_dir: []const u8,
    model_name: []const u8 = "qwen4-35b-a3b",
    model_aliases: []const []const u8 = &.{},
    gpu_pci_bus: ?[]const u8 = null,
    anec_dir: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8098,
    max_ctx: u32 = 32768,
    default_temp: f32 = 0.6,
    default_top_p: f32 = 0.95,
    default_top_k: u32 = 20,
    default_max_tokens: u32 = 8192,
    use_mtp: bool = true,
    kv_q8: bool = false,
    enable_prefix_cache: bool = true,
    per_user_cache: bool = false,
    api_key: ?[]const u8 = null,
    api_keys_file: ?[]const u8 = null,
    cache_ttl_sec: u32 = 0,
    max_kv_archives: u32 = 4,
    cors_origin: ?[]const u8 = null,
    io_timeout_sec: u32 = 30,
    max_body_bytes: usize = 16 * 1024 * 1024,
    max_batch_slots: u32 = 1,
};

const OwnerId = [32]u8;
const DEFAULT_OWNER: OwnerId = [_]u8{0xA5} ** 32;

fn ownerEql(a: ?OwnerId, b: ?OwnerId) bool {
    const av = a orelse return false;
    const bv = b orelse return false;
    return std.crypto.timing_safe.eql(OwnerId, av, bv);
}

var g_stop_requested: std.atomic.Value(bool) = .init(false);
var g_reload_requested: std.atomic.Value(bool) = .init(false);

fn handleStopSignal(_: std.posix.SIG) callconv(.c) void {
    g_stop_requested.store(true, .release);
}

fn handleReloadSignal(_: std.posix.SIG) callconv(.c) void {
    g_reload_requested.store(true, .release);
}

fn installSignalHandlers() void {
    g_stop_requested.store(false, .release);
    g_reload_requested.store(false, .release);
    std.posix.sigaction(std.posix.SIG.PIPE, &.{
        .handler = .{ .handler = std.posix.SIG.IGN },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    }, null);
    std.posix.sigaction(std.posix.SIG.INT, &.{
        .handler = .{ .handler = handleStopSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    }, null);
    std.posix.sigaction(std.posix.SIG.TERM, &.{
        .handler = .{ .handler = handleStopSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    }, null);
    std.posix.sigaction(std.posix.SIG.HUP, &.{
        .handler = .{ .handler = handleReloadSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    }, null);
}

const AuthStore = struct {
    salt: [32]u8,
    require_auth: bool = false,
    allowed_hashes: std.ArrayList(OwnerId) = .empty,

    fn init(allocator: std.mem.Allocator, api_key: ?[]const u8, api_keys_file: ?[]const u8) !AuthStore {
        var salt: [32]u8 = [_]u8{0} ** 32;
        var filled: usize = 0;
        const ufd = c.open("/dev/urandom", c.O_RDONLY);
        if (ufd >= 0) {
            defer _ = c.close(ufd);
            while (filled < salt.len) {
                const n = c.read(ufd, salt[filled..].ptr, salt.len - filled);
                if (n <= 0) break;
                filled += @intCast(n);
            }
        }
        if (filled < salt.len) {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            const t_ns = nowNs();
            const pid = c.getpid();
            h.update(std.mem.asBytes(&t_ns));
            h.update(std.mem.asBytes(&pid));
            h.final(&salt);
        }

        var store = AuthStore{ .salt = salt };
        errdefer store.deinit(allocator);

        if (api_key) |k| {
            const trimmed = std.mem.trim(u8, k, " \t\r\n");
            if (trimmed.len > 0) {
                try store.allowed_hashes.append(allocator, store.hashToken(trimmed));
                store.require_auth = true;
            }
        }
        if (api_keys_file) |path| {
            const path_z = try allocator.dupeZ(u8, path);
            defer allocator.free(path_z);
            const fd = c.open(path_z.ptr, c.O_RDONLY);
            if (fd < 0) return error.ApiKeysFileOpenFailed;
            defer _ = c.close(fd);
            var raw: std.ArrayList(u8) = .empty;
            defer {
                std.crypto.secureZero(u8, raw.items);
                raw.deinit(allocator);
            }
            var tmp: [4096]u8 = undefined;
            defer std.crypto.secureZero(u8, &tmp);
            while (true) {
                const n = c.read(fd, &tmp, tmp.len);
                if (n <= 0) break;
                try raw.appendSlice(allocator, tmp[0..@intCast(n)]);
                if (raw.items.len > 1024 * 1024) return error.ApiKeysFileTooLarge;
            }
            var it = std.mem.splitScalar(u8, raw.items, '\n');
            while (it.next()) |line| {
                const trimmed = std.mem.trim(u8, line, " \t\r");
                if (trimmed.len == 0 or trimmed[0] == '#') continue;
                try store.allowed_hashes.append(allocator, store.hashToken(trimmed));
            }
            if (store.allowed_hashes.items.len == 0) return error.ApiKeysFileEmpty;
            store.require_auth = true;
        }
        return store;
    }

    fn deinit(self: *AuthStore, allocator: std.mem.Allocator) void {
        if (self.allowed_hashes.items.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.allowed_hashes.items));
        }
        self.allowed_hashes.deinit(allocator);
        std.crypto.secureZero(u8, &self.salt);
    }

    fn hashToken(self: *const AuthStore, token: []const u8) OwnerId {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(&self.salt);
        h.update(&[_]u8{0});
        h.update(token);
        var out: OwnerId = undefined;
        h.final(&out);
        return out;
    }

    fn isOwnerAllowed(self: *const AuthStore, owner: OwnerId) bool {
        if (!self.require_auth) return true;
        for (self.allowed_hashes.items) |allowed| {
            if (std.crypto.timing_safe.eql(OwnerId, owner, allowed)) return true;
        }
        return false;
    }

    /// Hot-reloads keys from `api_keys_file` (plus optional `api_key`) keeping the same per-process salt
    /// so active valid users retain their warm caches while revoked keys lose access immediately.
    fn reloadFromFile(self: *AuthStore, allocator: std.mem.Allocator, api_key: ?[]const u8, api_keys_file: ?[]const u8) !usize {
        const path = api_keys_file orelse return self.allowed_hashes.items.len;
        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);
        const fd = c.open(path_z.ptr, c.O_RDONLY);
        if (fd < 0) return error.ApiKeysFileOpenFailed;
        defer _ = c.close(fd);

        var raw: std.ArrayList(u8) = .empty;
        defer {
            std.crypto.secureZero(u8, raw.items);
            raw.deinit(allocator);
        }
        var tmp: [4096]u8 = undefined;
        defer std.crypto.secureZero(u8, &tmp);
        while (true) {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) break;
            try raw.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (raw.items.len > 1024 * 1024) return error.ApiKeysFileTooLarge;
        }

        var next_hashes: std.ArrayList(OwnerId) = .empty;
        errdefer {
            if (next_hashes.items.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(next_hashes.items));
            next_hashes.deinit(allocator);
        }
        if (api_key) |k| {
            const trimmed = std.mem.trim(u8, k, " \t\r\n");
            if (trimmed.len > 0) try next_hashes.append(allocator, self.hashToken(trimmed));
        }
        var it = std.mem.splitScalar(u8, raw.items, '\n');
        while (it.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0 or trimmed[0] == '#') continue;
            try next_hashes.append(allocator, self.hashToken(trimmed));
        }
        if (next_hashes.items.len == 0) return error.ApiKeysFileEmpty;

        if (self.allowed_hashes.items.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.allowed_hashes.items));
        }
        self.allowed_hashes.deinit(allocator);
        self.allowed_hashes = next_hashes;
        self.require_auth = true;
        return self.allowed_hashes.items.len;
    }

    const AuthResult = struct {
        authorized: bool,
        owner: ?OwnerId,
    };

    /// Validates an incoming request's optional auth token and derives its cache `OwnerId`.
    /// When `per_user_cache` is true, missing tokens receive `owner = null` (strictly uncached).
    fn authenticate(self: *const AuthStore, token_opt: ?[]const u8, per_user_cache: bool) AuthResult {
        if (token_opt) |tok| {
            if (tok.len > 0) {
                const digest = self.hashToken(tok);
                if (self.require_auth) {
                    var matched = false;
                    for (self.allowed_hashes.items) |allowed| {
                        if (std.crypto.timing_safe.eql(OwnerId, digest, allowed)) matched = true;
                    }
                    if (!matched) return .{ .authorized = false, .owner = null };
                }
                return .{ .authorized = true, .owner = if (per_user_cache) digest else DEFAULT_OWNER };
            }
        }
        if (self.require_auth) return .{ .authorized = false, .owner = null };
        return .{ .authorized = true, .owner = if (per_user_cache) null else DEFAULT_OWNER };
    }
};

/// Wrapping allocator that cryptographically zeroes all freed or shrunk memory
/// before returning it to the underlying allocator (prevents prompt/response residue in RAM).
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
    const hdr = if (cors_origin) |origin|
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Content-Length: {d}\r\n" ++
                "Access-Control-Allow-Origin: {s}\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Connection: close\r\n\r\n",
            .{ status, content_type, body.len, origin },
        ) catch return
    else
        std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 {s}\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Content-Length: {d}\r\n" ++
                "Connection: close\r\n\r\n",
            .{ status, content_type, body.len },
        ) catch return;
    writeAll(fd, hdr) catch return;
    if (body.len > 0) writeAll(fd, body) catch return;
}

fn sendJsonError(fd: c_int, allocator: std.mem.Allocator, status: []const u8, msg: []const u8, cors_origin: ?[]const u8) void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    buf.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    chat_mod.appendJsonString(&buf, allocator, msg) catch return;
    buf.appendSlice(allocator, ",\"type\":\"invalid_request_error\"}}") catch return;
    sendHttpResponse(fd, status, "application/json", buf.items, cors_origin);
}

fn sendStreamHeaders(fd: c_int, content_type: []const u8, cors_origin: ?[]const u8) !void {
    var hdr_buf: [768]u8 = undefined;
    const hdr = if (cors_origin) |origin|
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "X-Accel-Buffering: no\r\n" ++
                "Access-Control-Allow-Origin: {s}\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Connection: close\r\n\r\n",
            .{ content_type, origin },
        )
    else
        try std.fmt.bufPrint(
            &hdr_buf,
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: {s}\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "X-Accel-Buffering: no\r\n" ++
                "Connection: close\r\n\r\n",
            .{content_type},
        );
    try writeAll(fd, hdr);
}

fn sendSseHeaders(fd: c_int, cors_origin: ?[]const u8) !void {
    try sendStreamHeaders(fd, "text/event-stream", cors_origin);
}

fn sendNdjsonHeaders(fd: c_int, cors_origin: ?[]const u8) !void {
    try sendStreamHeaders(fd, "application/x-ndjson", cors_origin);
}

fn formatIso8601Utc(sec_i64: i64, buf: *[32]u8) []const u8 {
    const sec: u64 = if (sec_i64 > 0) @intCast(sec_i64) else 0;
    const es = std.time.epoch.EpochSeconds{ .secs = sec };
    const ed = es.getEpochDay();
    const yd = ed.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,
        md.month.numeric(),
        @as(u32, md.day_index) + 1,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn computeModelDigest(allocator: std.mem.Allocator, model_dir: []const u8) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const idx_path = std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir}) catch null;
    defer if (idx_path) |p| allocator.free(p);
    var hashed_file = false;
    if (idx_path) |p| {
        if (allocator.dupeZ(u8, p)) |pz| {
            defer allocator.free(pz);
            const fd = c.open(pz.ptr, c.O_RDONLY);
            if (fd >= 0) {
                defer _ = c.close(fd);
                var tmp: [16384]u8 = undefined;
                while (true) {
                    const n = c.read(fd, &tmp, tmp.len);
                    if (n <= 0) break;
                    hasher.update(tmp[0..@intCast(n)]);
                }
                hashed_file = true;
            }
        } else |_| {}
    }
    if (!hashed_file) hasher.update(model_dir);
    var digest_bytes: [32]u8 = undefined;
    hasher.final(&digest_bytes);
    return std.fmt.bytesToHex(digest_bytes, .lower);
}

/// Cleans model output when Ollama `format: "json"` is requested:
/// trims whitespace, unwraps ```json ... ``` fences, and extracts a top-level JSON object/array if wrapped in prose.
fn cleanJsonContent(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, "```")) {
        if (std.mem.indexOfScalar(u8, s, '\n')) |nl| {
            s = s[nl + 1 ..];
            if (std.mem.lastIndexOf(u8, s, "```")) |end_fence| {
                s = s[0..end_fence];
            }
            s = std.mem.trim(u8, s, " \t\r\n");
        }
    }
    if (s.len == 0 or s[0] == '{' or s[0] == '[') return s;
    const obj_start = std.mem.indexOfScalar(u8, s, '{');
    const arr_start = std.mem.indexOfScalar(u8, s, '[');
    if (obj_start != null and (arr_start == null or obj_start.? < arr_start.?)) {
        if (std.mem.lastIndexOfScalar(u8, s, '}')) |end_i| {
            if (end_i > obj_start.?) return s[obj_start.? .. end_i + 1];
        }
    } else if (arr_start) |as| {
        if (std.mem.lastIndexOfScalar(u8, s, ']')) |end_i| {
            if (end_i > as) return s[as .. end_i + 1];
        }
    }
    return s;
}

const HttpRequest = struct {
    method: []u8,
    path: []u8,
    body: []u8,
    auth_token: ?[]u8 = null,

    fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
        allocator.free(self.method);
        allocator.free(self.path);
        allocator.free(self.body);
        if (self.auth_token) |tok| {
            std.crypto.secureZero(u8, tok);
            allocator.free(tok);
            self.auth_token = null;
        }
    }
};

fn extractHeaderToken(hdr_bytes: []const u8, first_crlf: usize) ?[]const u8 {
    if (first_crlf + 2 >= hdr_bytes.len) return null;
    var lines = std.mem.splitSequence(u8, hdr_bytes[first_crlf + 2 ..], "\r\n");
    var x_api_key: ?[]const u8 = null;
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const k = std.mem.trim(u8, line[0..colon], " \t");
        const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(k, "authorization")) {
            if (v.len > 7 and std.ascii.eqlIgnoreCase(v[0..7], "bearer ")) {
                const tok = std.mem.trim(u8, v[7..], " \t");
                if (tok.len > 0) return tok;
            }
        } else if (std.ascii.eqlIgnoreCase(k, "x-api-key") and v.len > 0) {
            x_api_key = v;
        }
    }
    return x_api_key;
}

const ParsedHeaders = struct {
    content_len: ?usize = null,
    is_chunked: bool = false,
};

fn parseHeaderMeta(hdr_bytes: []const u8, first_crlf: usize) !ParsedHeaders {
    var meta = ParsedHeaders{};
    if (first_crlf + 2 < hdr_bytes.len) {
        var lines = std.mem.splitSequence(u8, hdr_bytes[first_crlf + 2 ..], "\r\n");
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const k = std.mem.trim(u8, line[0..colon], " \t");
            const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(k, "content-length")) {
                meta.content_len = std.fmt.parseInt(usize, v, 10) catch return error.BadContentLength;
            } else if (std.ascii.eqlIgnoreCase(k, "transfer-encoding")) {
                if (std.ascii.indexOfIgnoreCase(v, "chunked") != null) meta.is_chunked = true;
            }
        }
    }
    return meta;
}

fn parseCompleteHttpRequest(allocator: std.mem.Allocator, raw: []const u8, h_end: usize, meta: ParsedHeaders) !HttpRequest {
    const hdr_bytes = raw[0 .. h_end - 4];
    const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
    const req_line = hdr_bytes[0..first_crlf];

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = parts.next() orelse return error.MalformedRequest;
    const raw_target = parts.next() orelse return error.MalformedRequest;
    const q_pos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    const path_s = raw_target[0..q_pos];

    const method_owned = try allocator.dupe(u8, method_s);
    errdefer allocator.free(method_owned);
    const path_owned = try allocator.dupe(u8, path_s);
    errdefer allocator.free(path_owned);
    const auth_owned: ?[]u8 = if (extractHeaderToken(hdr_bytes, first_crlf)) |tok|
        try allocator.dupe(u8, tok)
    else
        null;
    errdefer if (auth_owned) |a| {
        std.crypto.secureZero(u8, a);
        allocator.free(a);
    };

    const body_owned = if (meta.is_chunked)
        try decodeChunked(allocator, raw[h_end..])
    else blk: {
        const want = meta.content_len orelse 0;
        const end_idx = @min(raw.len, h_end + want);
        break :blk try allocator.dupe(u8, raw[h_end..end_idx]);
    };

    return HttpRequest{
        .method = method_owned,
        .path = path_owned,
        .body = body_owned,
        .auth_token = auth_owned,
    };
}

fn decodeChunked(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse break;
        const size_line = std.mem.trim(u8, raw[pos..crlf], " \t");
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const chunk_len = std.fmt.parseInt(usize, size_line[0..semi], 16) catch return error.BadChunkedBody;
        pos = crlf + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.len) return error.IncompleteChunkedBody;
        try out.appendSlice(allocator, raw[pos .. pos + chunk_len]);
        pos += chunk_len;
        if (pos + 2 <= raw.len and raw[pos] == '\r' and raw[pos + 1] == '\n') pos += 2;
    }
    return out.toOwnedSlice(allocator);
}

fn readHttpRequest(allocator: std.mem.Allocator, fd: c_int, max_req_bytes: usize) !HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    var tmp: [16384]u8 = undefined;
    defer std.crypto.secureZero(u8, &tmp);
    var header_end: ?usize = null;
    while (header_end == null) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) return error.ConnectionClosed;
        try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
        if (buf.items.len > max_req_bytes) return error.RequestTooLarge;
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |pos| {
            header_end = pos + 4;
        }
    }

    const h_end = header_end.?;
    const hdr_bytes = buf.items[0 .. h_end - 4];
    const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
    const meta = try parseHeaderMeta(hdr_bytes, first_crlf);

    if (meta.is_chunked) {
        while (std.mem.indexOf(u8, buf.items[h_end..], "\r\n0\r\n\r\n") == null and
            !std.mem.startsWith(u8, buf.items[h_end..], "0\r\n\r\n"))
        {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) break;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (buf.items.len > max_req_bytes) return error.RequestTooLarge;
        }
    } else {
        const want = meta.content_len orelse 0;
        if (want > max_req_bytes) return error.RequestTooLarge;
        while (buf.items.len < h_end + want) {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) return error.ConnectionClosed;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (buf.items.len > max_req_bytes + h_end) return error.RequestTooLarge;
        }
    }
    return try parseCompleteHttpRequest(allocator, buf.items, h_end, meta);
}

/// Multi-slot owner-scoped Prefix KV/GDN Checkpoint Cache + Pinned-RAM Archived Full-KV Cache!
/// - Each VRAM slot (`0..num_vram_slots-1`) holds up to 8 live rolling checkpoints sharing that slot's VRAM KV:
///     [0] system+tools prefix; [1] latest prompt end; [2] latest full turn end;
///     [3..7] rolling historical turn checkpoints (demoted on turn advance for fast edits/retries).
/// - Shared host-RAM archive pool (configurable `0..16`, default 4) snapshots FullAttn (+ MTP on slot 0) KV
///   into pinned host RAM via ONE PCIe DMA batch before a VRAM slot is reassigned to another session/owner.
/// - Owner isolation: every live VRAM slot and archived session is tagged with an `OwnerId` (salted 256-bit hash
///   of the caller's bearer token when `--per-user-cache` is enabled). Different owners NEVER match or reuse each
///   other's cache, anonymous requests (`owner == null`) NEVER read/write cache, and VRAM is scrubbed on owner switch,
///   TTL expiry, disconnect, or shutdown.
const PrefixCache = struct {
    const MAX_LIVE_SLOTS: usize = 8;
    const HIST_START: usize = 3;
    const MIN_HIST_GAP: u32 = 256;
    const MAX_ARCHIVES_CAP: usize = 16;
    const MIN_ARCHIVE_TOKENS: usize = 1024;

    const VramSlotCache = struct {
        owner: ?OwnerId = null,
        last_used: u64 = 0,
        last_used_ns: u64 = 0,
        mtp_valid: bool = false,
        snaps: [MAX_LIVE_SLOTS]?qwen4.Qwen4Model.PrefixSnapshot = .{null} ** MAX_LIVE_SLOTS,

        fn clearSnaps(self: *VramSlotCache, allocator: std.mem.Allocator) void {
            for (&self.snaps) |*s| {
                if (s.*) |*snap| {
                    snap.deinit(allocator);
                    s.* = null;
                }
            }
        }

        fn hasAnySnap(self: *const VramSlotCache) bool {
            for (self.snaps) |s| {
                if (s != null) return true;
            }
            return false;
        }
    };

    const ArchivedSession = struct {
        owner: OwnerId,
        kv: qwen4.Qwen4Model.KvBackup,
        snaps: [2]?qwen4.Qwen4Model.PrefixSnapshot = .{ null, null }, // [0]=sys_end, [1]=deepest
        last_used: u64 = 0,
        last_used_ns: u64 = 0,

        fn deinit(self: *ArchivedSession, allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx) void {
            self.kv.deinit(ctx);
            for (&self.snaps) |*s| {
                if (s.*) |*sp| {
                    sp.deinit(allocator);
                    s.* = null;
                }
            }
            std.crypto.secureZero(u8, &self.owner);
        }
    };

    const SlotRestoreResult = struct {
        slot: u32,
        cached_tokens: usize,
        mtp_valid: bool,
    };

    allocator: std.mem.Allocator,
    num_vram_slots: usize,
    max_archives: usize,
    vram_slots: [qwen4.MAX_SLOTS]VramSlotCache = [_]VramSlotCache{.{}} ** qwen4.MAX_SLOTS,
    archives: [MAX_ARCHIVES_CAP]?ArchivedSession = .{null} ** MAX_ARCHIVES_CAP,
    use_tick: u64 = 0,

    fn init(allocator: std.mem.Allocator, num_vram_slots: u32, max_archives: u32) PrefixCache {
        return .{
            .allocator = allocator,
            .num_vram_slots = @min(@max(@as(usize, num_vram_slots), 1), qwen4.MAX_SLOTS),
            .max_archives = @min(@as(usize, max_archives), MAX_ARCHIVES_CAP),
        };
    }

    fn deinit(self: *PrefixCache, ctx: *const vk_ctx.VkCtx) void {
        for (0..self.num_vram_slots) |vs| {
            self.vram_slots[vs].clearSnaps(self.allocator);
            self.vram_slots[vs].owner = null;
            self.vram_slots[vs].mtp_valid = false;
        }
        for (&self.archives) |*a| {
            if (a.*) |*arch| {
                arch.deinit(self.allocator, ctx);
                a.* = null;
            }
        }
    }

    fn clearVramSlot(self: *PrefixCache, vslot: u32, model: ?*qwen4.Qwen4Model) void {
        if (vslot >= self.num_vram_slots) return;
        const vc = &self.vram_slots[vslot];
        vc.clearSnaps(self.allocator);
        if (vc.owner) |*o| std.crypto.secureZero(u8, o);
        vc.owner = null;
        vc.last_used = 0;
        vc.last_used_ns = 0;
        vc.mtp_valid = false;
        if (model) |m| m.scrubSlot(vslot);
    }

    /// Archive VRAM slot `vslot` (sys_end + deepest) into pinned host RAM under its current `owner`!
    fn archiveVramSlot(self: *PrefixCache, vslot: u32, model: *const qwen4.Qwen4Model, exclude_idx: ?usize) void {
        if (vslot >= self.num_vram_slots) return;
        const vc = &self.vram_slots[vslot];
        const owner = vc.owner orelse {
            vc.clearSnaps(self.allocator);
            return;
        };
        if (self.max_archives == 0) {
            vc.clearSnaps(self.allocator);
            vc.owner = null;
            vc.mtp_valid = false;
            return;
        }

        var deepest_idx: ?usize = null;
        var deepest_pos: u32 = 0;
        for (vc.snaps, 0..) |snap_opt, idx| {
            const sp = snap_opt orelse continue;
            if (sp.pos > deepest_pos) {
                deepest_pos = sp.pos;
                deepest_idx = idx;
            }
        }
        const di = deepest_idx orelse {
            vc.clearSnaps(self.allocator);
            vc.owner = null;
            vc.mtp_valid = false;
            return;
        };
        if (deepest_pos < MIN_ARCHIVE_TOKENS) {
            vc.clearSnaps(self.allocator);
            vc.owner = null;
            vc.mtp_valid = false;
            return;
        }

        // Choose archive slot (prefer empty, else LRU), skipping `exclude_idx` if switching from another archive
        var target_opt: ?usize = null;
        for (0..self.max_archives) |ai| {
            if (exclude_idx != null and ai == exclude_idx.?) continue;
            if (self.archives[ai] == null) {
                target_opt = ai;
                break;
            }
        }
        if (target_opt == null) {
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (0..self.max_archives) |ai| {
                if (exclude_idx != null and ai == exclude_idx.?) continue;
                if (self.archives[ai]) |arch| {
                    if (arch.last_used < oldest_tick) {
                        oldest_tick = arch.last_used;
                        target_opt = ai;
                    }
                }
            }
        }
        const target = target_opt orelse {
            vc.clearSnaps(self.allocator);
            vc.owner = null;
            vc.mtp_valid = false;
            return;
        };

        const deepest = &vc.snaps[di].?;
        const mtp_pos_cap: u32 = if (vslot == 0 and vc.mtp_valid) deepest.mtp_pos else 0;
        const t0 = nowNs();
        const kv = model.captureKvBackupSlot(vslot, deepest.pos, mtp_pos_cap) catch {
            vc.clearSnaps(self.allocator);
            vc.owner = null;
            vc.mtp_valid = false;
            return;
        };
        const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

        if (self.archives[target]) |*old| {
            old.deinit(self.allocator, model.ctx);
            self.archives[target] = null;
        }
        self.use_tick += 1;
        var new_arch = ArchivedSession{
            .owner = owner,
            .kv = kv,
            .last_used = self.use_tick,
            .last_used_ns = nowNs(),
        };
        if (di != 0 and vc.snaps[0] != null) {
            new_arch.snaps[0] = vc.snaps[0];
            vc.snaps[0] = null;
        }
        new_arch.snaps[1] = vc.snaps[di];
        vc.snaps[di] = null;
        vc.clearSnaps(self.allocator);
        vc.owner = null;
        vc.mtp_valid = false;
        self.archives[target] = new_arch;

        std.debug.print("  [kv-archive] saved vslot {d} -> archive {d}: {d} tok ({d:.1} MiB RAM) in {d:.1}ms\n", .{
            vslot,
            target,
            deepest_pos,
            @as(f64, @floatFromInt(kv.buf.size)) / (1024.0 * 1024.0),
            ms,
        });
    }

    /// Expire and securely wipe any idle VRAM slot or host-RAM archive untouched for >= `ttl_sec` seconds.
    fn sweepExpired(self: *PrefixCache, model: *qwen4.Qwen4Model, active_mask: []const bool, now_ns: u64, ttl_sec: u32) usize {
        if (ttl_sec == 0) return 0;
        const ttl_ns: u64 = @as(u64, ttl_sec) * std.time.ns_per_s;
        var wiped: usize = 0;
        for (0..self.num_vram_slots) |vs| {
            if (vs < active_mask.len and active_mask[vs]) continue;
            const vc = &self.vram_slots[vs];
            if (vc.owner != null and vc.last_used_ns > 0 and now_ns >= vc.last_used_ns +| ttl_ns) {
                self.clearVramSlot(@intCast(vs), model);
                wiped += 1;
            }
        }
        for (0..self.max_archives) |ai| {
            if (self.archives[ai]) |*arch| {
                if (arch.last_used_ns > 0 and now_ns >= arch.last_used_ns +| ttl_ns) {
                    arch.deinit(self.allocator, model.ctx);
                    self.archives[ai] = null;
                    wiped += 1;
                }
            }
        }
        if (wiped > 0) {
            std.debug.print("  [cache-ttl] scrubbed {d} expired slot/archive(s)\n", .{wiped});
        }
        return wiped;
    }

    /// Scrub any idle VRAM slot or host-RAM archive whose owner is no longer permitted by `auth`.
    fn purgeRevoked(self: *PrefixCache, model: *qwen4.Qwen4Model, auth: *const AuthStore, active_mask: []const bool) usize {
        if (!auth.require_auth) return 0;
        var purged: usize = 0;
        for (0..self.num_vram_slots) |vs| {
            if (vs < active_mask.len and active_mask[vs]) continue;
            if (self.vram_slots[vs].owner) |owner| {
                if (!auth.isOwnerAllowed(owner)) {
                    self.clearVramSlot(@intCast(vs), model);
                    purged += 1;
                }
            }
        }
        for (0..self.max_archives) |ai| {
            if (self.archives[ai]) |*arch| {
                if (!auth.isOwnerAllowed(arch.owner)) {
                    arch.deinit(self.allocator, model.ctx);
                    self.archives[ai] = null;
                    purged += 1;
                }
            }
        }
        return purged;
    }

    fn pickTargetFreeSlot(self: *const PrefixCache, active_mask: []const bool, owner_opt: ?OwnerId, prefer_slot0: bool) ?u32 {
        if (prefer_slot0 and self.num_vram_slots > 0 and !active_mask[0]) {
            if (self.vram_slots[0].owner == null or ownerEql(self.vram_slots[0].owner, owner_opt)) return 0;
        }
        // Prefer an unowned free slot first (avoids evicting another user's warm VRAM slot)
        for (0..self.num_vram_slots) |vs| {
            if (active_mask[vs]) continue;
            if (self.vram_slots[vs].owner == null) return @intCast(vs);
        }
        // When completely idle and prefer_slot0 is true, slot 0 enables solo-MTP (previous owner archived first)
        if (prefer_slot0 and !active_mask[0]) return 0;
        // Otherwise pick LRU idle slot
        var best_vs: ?u32 = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (0..self.num_vram_slots) |vs| {
            if (active_mask[vs]) continue;
            if (self.vram_slots[vs].last_used < oldest_tick) {
                oldest_tick = self.vram_slots[vs].last_used;
                best_vs = @intCast(vs);
            }
        }
        return best_vs;
    }

    /// Acquire a free VRAM slot for `owner_opt` and restore the longest matching prefix (`< prompt.len`)
    /// owned by `owner_opt` from idle VRAM slots or host-RAM archives.
    /// Strict isolation: NEVER matches a different owner, NEVER caches if `owner_opt == null`, and ALWAYS
    /// scrubs the target VRAM slot when changing owner or starting cold.
    fn acquireAndRestoreSlot(
        self: *PrefixCache,
        model: *qwen4.Qwen4Model,
        active_mask: []const bool,
        owner_opt: ?OwnerId,
        prompt: []const u32,
        enable_cache: bool,
        prefer_slot0: bool,
    ) ?SlotRestoreResult {
        const allow_cache = enable_cache and owner_opt != null;
        if (!allow_cache) {
            const target = self.pickTargetFreeSlot(active_mask, null, prefer_slot0) orelse return null;
            if (enable_cache) self.archiveVramSlot(target, model, null);
            self.clearVramSlot(target, model);
            return .{ .slot = target, .cached_tokens = 0, .mtp_valid = (target == 0 and model.mtp != null) };
        }

        const owner = owner_opt.?;

        // 1. Search idle VRAM slots owned by `owner`
        var best_live_vs: ?u32 = null;
        var best_live_si: usize = 0;
        var best_live_len: usize = 0;
        for (0..self.num_vram_slots) |vs| {
            if (active_mask[vs]) continue;
            const vc = &self.vram_slots[vs];
            if (!ownerEql(vc.owner, owner)) continue;
            for (vc.snaps, 0..) |snap_opt, si| {
                const snap = snap_opt orelse continue;
                if (snap.tokens.len == 0 or snap.tokens.len >= prompt.len) continue;
                if (snap.tokens.len > best_live_len and std.mem.eql(u32, snap.tokens, prompt[0..snap.tokens.len])) {
                    best_live_len = snap.tokens.len;
                    best_live_vs = @intCast(vs);
                    best_live_si = si;
                }
            }
        }

        // 2. Search host-RAM archives owned by `owner`
        var best_arch_idx: ?usize = null;
        var best_arch_si: usize = 0;
        var best_arch_len: usize = 0;
        for (0..self.max_archives) |ai| {
            const arch = self.archives[ai] orelse continue;
            if (!ownerEql(arch.owner, owner)) continue;
            for (arch.snaps, 0..) |snap_opt, si| {
                const snap = snap_opt orelse continue;
                if (snap.tokens.len == 0 or snap.tokens.len >= prompt.len) continue;
                if (snap.tokens.len > best_arch_len and std.mem.eql(u32, snap.tokens, prompt[0..snap.tokens.len])) {
                    best_arch_len = snap.tokens.len;
                    best_arch_idx = ai;
                    best_arch_si = si;
                }
            }
        }

        // A. Live VRAM hit (zero KV copy!)
        if (best_live_vs) |vs| {
            if (best_live_len >= best_arch_len) {
                const vc = &self.vram_slots[vs];
                const snap = &vc.snaps[best_live_si].?;
                model.restorePrefixSnapshotSlot(vs, snap);
                const restored_pos = snap.pos;
                for (&vc.snaps) |*s| {
                    if (s.*) |*sp| {
                        if (sp.pos > restored_pos) {
                            sp.deinit(self.allocator);
                            s.* = null;
                        }
                    }
                }
                self.use_tick += 1;
                vc.last_used = self.use_tick;
                vc.last_used_ns = nowNs();
                const mtp_ok = (vs == 0 and model.mtp != null and vc.mtp_valid and snap.mtp_pos > 0 and snap.mtp_pos + 1 >= snap.pos);
                return .{ .slot = vs, .cached_tokens = best_live_len, .mtp_valid = mtp_ok };
            }
        }

        // B. Archived host-RAM hit (DMA restore into a free VRAM slot!)
        if (best_arch_idx) |ai| {
            const target = self.pickTargetFreeSlot(active_mask, owner, prefer_slot0) orelse return null;
            self.archiveVramSlot(target, model, ai);
            // Scrub previous owner's VRAM before restoring new owner's archive
            self.clearVramSlot(target, model);

            var arch = self.archives[ai].?;
            self.archives[ai] = null;

            const matched = &arch.snaps[best_arch_si].?;
            const restored_pos = matched.pos;
            const restored_len = matched.tokens.len;
            const mtp_ok = (target == 0 and model.mtp != null and arch.kv.has_mtp and matched.mtp_pos > 0 and matched.mtp_pos + 1 >= matched.pos);
            const t0 = nowNs();
            model.restoreKvBackupSlot(target, &arch.kv, matched.pos, if (mtp_ok) matched.mtp_pos else 0) catch {
                arch.deinit(self.allocator, model.ctx);
                self.clearVramSlot(target, model);
                return .{ .slot = target, .cached_tokens = 0, .mtp_valid = (target == 0 and model.mtp != null) };
            };
            model.restorePrefixSnapshotSlot(target, matched);
            if (target == 0 and !mtp_ok) model.mtp_pos = 0;
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

            const vc = &self.vram_slots[target];
            self.use_tick += 1;
            vc.owner = owner;
            vc.last_used = self.use_tick;
            vc.last_used_ns = nowNs();
            vc.mtp_valid = mtp_ok;
            if (arch.snaps[0]) |sp0| {
                if (sp0.pos <= restored_pos) {
                    vc.snaps[0] = sp0;
                    arch.snaps[0] = null;
                }
            }
            if (arch.snaps[1]) |sp1| {
                if (sp1.pos <= restored_pos) {
                    vc.snaps[2] = sp1;
                    arch.snaps[1] = null;
                }
            }
            arch.deinit(self.allocator, model.ctx);

            std.debug.print("  [kv-archive] restored archive {d} -> vslot {d}: {d} tok in {d:.1}ms\n", .{ ai, target, restored_len, ms });
            return .{ .slot = target, .cached_tokens = restored_len, .mtp_valid = mtp_ok };
        }

        // C. Cold miss -> pick free slot (prefer slot 0 if idle), archive previous owner, scrub VRAM!
        const target = self.pickTargetFreeSlot(active_mask, owner, prefer_slot0) orelse return null;
        self.archiveVramSlot(target, model, null);
        self.clearVramSlot(target, model);
        const vc = &self.vram_slots[target];
        self.use_tick += 1;
        vc.owner = owner;
        vc.last_used = self.use_tick;
        vc.last_used_ns = nowNs();
        vc.mtp_valid = (target == 0 and model.mtp != null);
        return .{ .slot = target, .cached_tokens = 0, .mtp_valid = vc.mtp_valid };
    }

    /// Single-slot convenience wrapper (used by `max_batch_slots == 1`).
    fn restoreLongestPrefix(self: *PrefixCache, model: *qwen4.Qwen4Model, owner_opt: ?OwnerId, prompt: []const u32) usize {
        var mask = [_]bool{false} ** qwen4.MAX_SLOTS;
        const r = self.acquireAndRestoreSlot(model, &mask, owner_opt, prompt, true, true) orelse {
            model.scrubSlot(0);
            return 0;
        };
        return r.cached_tokens;
    }

    fn demoteToHistoryOn(self: *PrefixCache, vc: *VramSlotCache, cand_in: qwen4.Qwen4Model.PrefixSnapshot) void {
        var cand = cand_in;
        if (cand.pos < 512) {
            cand.deinit(self.allocator);
            return;
        }
        if (vc.snaps[0]) |s0| {
            if (cand.pos <= s0.pos + MIN_HIST_GAP) {
                cand.deinit(self.allocator);
                return;
            }
        }
        var empty_idx: ?usize = null;
        for (HIST_START..MAX_LIVE_SLOTS) |hi| {
            if (vc.snaps[hi]) |hs| {
                const diff = if (cand.pos >= hs.pos) (cand.pos - hs.pos) else (hs.pos - cand.pos);
                if (diff < MIN_HIST_GAP) {
                    cand.deinit(self.allocator);
                    return;
                }
            } else if (empty_idx == null) {
                empty_idx = hi;
            }
        }
        if (empty_idx) |ei| {
            vc.snaps[ei] = cand;
            return;
        }
        var max_hist_pos: u32 = 0;
        for (HIST_START..MAX_LIVE_SLOTS) |hi| {
            const p = vc.snaps[hi].?.pos;
            if (p > max_hist_pos) max_hist_pos = p;
        }
        var evict_idx: usize = HIST_START;
        var min_gap: u32 = std.math.maxInt(u32);
        var evict_pos: u32 = std.math.maxInt(u32);
        for (HIST_START..MAX_LIVE_SLOTS) |hi| {
            const p = vc.snaps[hi].?.pos;
            if (p == max_hist_pos) continue;
            var nearest: u32 = std.math.maxInt(u32);
            if (vc.snaps[0]) |s0| {
                const d = if (p >= s0.pos) (p - s0.pos) else (s0.pos - p);
                if (d < nearest) nearest = d;
            }
            for (HIST_START..MAX_LIVE_SLOTS) |hj| {
                if (hj == hi) continue;
                const pj = vc.snaps[hj].?.pos;
                const d = if (p >= pj) (p - pj) else (pj - p);
                if (d < nearest) nearest = d;
            }
            if (nearest < min_gap or (nearest == min_gap and p < evict_pos)) {
                min_gap = nearest;
                evict_pos = p;
                evict_idx = hi;
            }
        }
        vc.snaps[evict_idx].?.deinit(self.allocator);
        vc.snaps[evict_idx] = cand;
    }

    fn saveVramSlotCheckpoint(
        self: *PrefixCache,
        vslot: u32,
        ckpt_slot: usize,
        owner_opt: ?OwnerId,
        mtp_valid: bool,
        model: *const qwen4.Qwen4Model,
        tokens: []const u32,
    ) void {
        const owner = owner_opt orelse return;
        if (tokens.len == 0 or vslot >= self.num_vram_slots or ckpt_slot >= MAX_LIVE_SLOTS) return;
        const vc = &self.vram_slots[vslot];
        vc.owner = owner;
        self.use_tick += 1;
        vc.last_used = self.use_tick;
        vc.last_used_ns = nowNs();
        vc.mtp_valid = (vslot == 0 and mtp_valid);
        if (vc.snaps[ckpt_slot]) |old| {
            if (old.tokens.len == tokens.len and std.mem.eql(u32, old.tokens, tokens)) return;
            vc.snaps[ckpt_slot] = null;
            if ((ckpt_slot == 1 or ckpt_slot == 2) and old.tokens.len < tokens.len and std.mem.eql(u32, old.tokens, tokens[0..old.tokens.len])) {
                self.demoteToHistoryOn(vc, old);
            } else {
                var tmp = old;
                tmp.deinit(self.allocator);
            }
        }
        vc.snaps[ckpt_slot] = model.capturePrefixSnapshotSlot(self.allocator, vslot, tokens) catch null;
    }

    /// Single-slot convenience wrapper (vslot 0).
    fn saveSlot(self: *PrefixCache, ckpt_slot: usize, owner_opt: ?OwnerId, model: *const qwen4.Qwen4Model, tokens: []const u32) void {
        self.saveVramSlotCheckpoint(0, ckpt_slot, owner_opt, model.mtp != null, model, tokens);
    }
};

const ServerState = struct {
    allocator: std.mem.Allocator,
    cfg: ServeConfig,
    auth: AuthStore,
    ctx: vk_ctx.VkCtx,
    model: qwen4.Qwen4Model,
    tok: tok_mod.Tokenizer,
    ane_lib: ?ane_ctx.AneLib = null,
    ane_bank: ?qwen4_ane.AneSharedExpertBank = null,
    prefix_cache: PrefixCache,
    lookup_idx: prompt_lookup.PromptLookupIndex,
    req_counter: u64 = 0,
    started_at: i64,
    model_digest: [64]u8,

    fn deinit(self: *ServerState) void {
        self.lookup_idx.deinit(self.allocator);
        self.prefix_cache.deinit(&self.ctx);
        self.model.scrubAllSlots();
        self.auth.deinit(self.allocator);
        if (self.ane_bank) |*b| b.deinit();
        if (self.ane_lib) |*l| l.close();
        self.tok.deinit();
        self.model.deinit();
        self.ctx.deinit();
    }
};

fn getOptBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getOptFloat(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn getOptU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(@min(n, std.math.maxInt(u32))) else null,
        .float => |f| if (f >= 0) @intFromFloat(@min(f, @as(f64, std.math.maxInt(u32)))) else null,
        else => null,
    };
}

fn getOptU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| @bitCast(n),
        else => null,
    };
}

const SseWriter = struct {
    allocator: std.mem.Allocator,
    fd: c_int,
    mode: ApiMode,
    model_name: []const u8,
    prefix: []u8,
    buf: std.ArrayList(u8) = .empty,

    fn init(allocator: std.mem.Allocator, fd: c_int, mode: ApiMode, cmpl_id: []const u8, created: i64, model_name: []const u8) !SseWriter {
        var pre: std.ArrayList(u8) = .empty;
        errdefer pre.deinit(allocator);
        if (!mode.isOllama()) {
            try pre.appendSlice(allocator, "data: {\"id\":");
            try chat_mod.appendJsonString(&pre, allocator, cmpl_id);
            var hdr_buf: [128]u8 = undefined;
            const hdr = try std.fmt.bufPrint(&hdr_buf, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
            try pre.appendSlice(allocator, hdr);
            try chat_mod.appendJsonString(&pre, allocator, model_name);
            try pre.appendSlice(allocator, ",\"system_fingerprint\":\"nanovk\",\"choices\":[{\"index\":0,\"delta\":{");
        }
        var buf: std.ArrayList(u8) = .empty;
        try buf.ensureTotalCapacity(allocator, 2048);
        return .{
            .allocator = allocator,
            .fd = fd,
            .mode = mode,
            .model_name = model_name,
            .prefix = try pre.toOwnedSlice(allocator),
            .buf = buf,
        };
    }

    fn deinit(self: *SseWriter) void {
        self.allocator.free(self.prefix);
        self.buf.deinit(self.allocator);
    }

    fn appendDelta(
        self: *SseWriter,
        reasoning: ?[]const u8,
        content: ?[]const u8,
        tool_call: ?struct { idx: usize, id: []const u8, name: []const u8, args: []const u8 },
        finish_reason: ?[]const u8,
    ) !void {
        const out = &self.buf;
        const alloc = self.allocator;
        if (self.mode.isOllama()) {
            if (finish_reason != null) return; // Ollama final chunk emitted with counts/durations after loop
            var ts_buf: [32]u8 = undefined;
            const ts_str = formatIso8601Utc(unixSec(), &ts_buf);
            try out.appendSlice(alloc, "{\"model\":");
            try chat_mod.appendJsonString(out, alloc, self.model_name);
            try out.appendSlice(alloc, ",\"created_at\":\"");
            try out.appendSlice(alloc, ts_str);
            if (self.mode == .ollama_generate) {
                try out.appendSlice(alloc, "\",\"response\":");
                try chat_mod.appendJsonString(out, alloc, content orelse "");
                if (reasoning) |r| {
                    try out.appendSlice(alloc, ",\"thinking\":");
                    try chat_mod.appendJsonString(out, alloc, r);
                }
                try out.appendSlice(alloc, ",\"done\":false}\n");
            } else {
                try out.appendSlice(alloc, "\",\"message\":{\"role\":\"assistant\",\"content\":");
                try chat_mod.appendJsonString(out, alloc, content orelse "");
                if (reasoning) |r| {
                    try out.appendSlice(alloc, ",\"thinking\":");
                    try chat_mod.appendJsonString(out, alloc, r);
                }
                if (tool_call) |tc| {
                    try out.appendSlice(alloc, ",\"tool_calls\":[{\"function\":{\"name\":");
                    try chat_mod.appendJsonString(out, alloc, tc.name);
                    try out.appendSlice(alloc, ",\"arguments\":");
                    const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
                    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                        try out.appendSlice(alloc, trimmed);
                    } else {
                        try out.appendSlice(alloc, "{}");
                    }
                    try out.appendSlice(alloc, "}}]");
                }
                try out.appendSlice(alloc, "},\"done\":false}\n");
            }
            return;
        }

        try out.appendSlice(alloc, self.prefix);

        var wrote_field = false;
        if (reasoning != null or content != null or tool_call != null) {
            try out.appendSlice(alloc, "\"role\":\"assistant\"");
            wrote_field = true;
        }
        if (reasoning) |r| {
            if (wrote_field) try out.append(alloc, ',');
            try out.appendSlice(alloc, "\"reasoning_content\":");
            try chat_mod.appendJsonString(out, alloc, r);
            wrote_field = true;
        }
        if (content) |ct| {
            if (wrote_field) try out.append(alloc, ',');
            try out.appendSlice(alloc, "\"content\":");
            try chat_mod.appendJsonString(out, alloc, ct);
            wrote_field = true;
        }
        if (tool_call) |tc| {
            if (wrote_field) try out.append(alloc, ',');
            var idx_buf: [64]u8 = undefined;
            const t_pre = try std.fmt.bufPrint(&idx_buf, "\"tool_calls\":[{{\"index\":{d},\"id\":", .{tc.idx});
            try out.appendSlice(alloc, t_pre);
            try chat_mod.appendJsonString(out, alloc, tc.id);
            try out.appendSlice(alloc, ",\"type\":\"function\",\"function\":{\"name\":");
            try chat_mod.appendJsonString(out, alloc, tc.name);
            try out.appendSlice(alloc, ",\"arguments\":");
            try chat_mod.appendJsonString(out, alloc, tc.args);
            try out.appendSlice(alloc, "}}]");
        }

        try out.appendSlice(alloc, "},\"finish_reason\":");
        if (finish_reason) |fr| {
            try chat_mod.appendJsonString(out, alloc, fr);
        } else {
            try out.appendSlice(alloc, "null");
        }
        try out.appendSlice(alloc, "}]}\n\n");
    }

    fn flush(self: *SseWriter) !void {
        if (self.buf.items.len == 0) return;
        try writeAll(self.fd, self.buf.items);
        self.buf.clearRetainingCapacity();
    }
};

fn buildDistFromModel(
    model: *const qwen4.Qwen4Model,
    slot: usize,
    from_prefill: bool,
    cfg: sampler.SampleConfig,
    seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
) sampler.FilteredDist {
    if (!cfg.hasPenalties() and model.cand_delta > 0.0) {
        const gc = if (from_prefill) model.getPrefillGpuCands() else model.getGpuCands(slot);
        if (!gc.overflow) {
            return sampler.buildFilteredDistFromCands(gc.ids, gc.vals, cfg);
        }
    }
    const logits = if (from_prefill) model.getPrefillLogitsBf16() else model.getLogitsBf16(slot);
    return sampler.buildFilteredDist(logits, cfg, seen_counts);
}

fn writeSseUsageChunk(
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

    try out.appendSlice(allocator, "data: {\"id\":");
    try chat_mod.appendJsonString(&out, allocator, cmpl_id);
    var buf: [256]u8 = undefined;
    const mid = try std.fmt.bufPrint(&buf, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    try out.appendSlice(allocator, mid);
    try chat_mod.appendJsonString(&out, allocator, model_name);
    const tail = if (expose_cached)
        try std.fmt.bufPrint(
            &buf,
            ",\"system_fingerprint\":\"nanovk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\n",
            .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens },
        )
    else
        try std.fmt.bufPrint(
            &buf,
            ",\"system_fingerprint\":\"nanovk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
            .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens },
        );
    try out.appendSlice(allocator, tail);
    try writeAll(fd, out.items);
}

/// Prefill `tokens[cached_len..]` in S<=512 chunks (using Dual-ANE on full S=512 chunks when loaded!),
/// sync MTP KV cache via shifted observe, save system-turn checkpoint if applicable, and emit SSE keepalives.
fn prefillWithCache(
    st: *ServerState,
    fd: c_int,
    stream: bool,
    prompt: []const u32,
    cached_len: usize,
    sys_end_hint: usize,
    use_mtp: bool,
    owner_opt: ?OwnerId,
) !struct { logits_from_prefill_buf: bool, greedy_tok: u32, last_chunk_len: usize } {
    const m = &st.model;
    const total = prompt.len;
    const ane_ptr: ?*const qwen4_ane.AneSharedExpertBank = if (st.ane_bank) |*b| b else null;
    const allow_cache = st.cfg.enable_prefix_cache and owner_opt != null;

    // Identify end of ALL leading system+tools turns for prefix caching (tools turn 0 + user-supplied system turn(s))!
    var sys_end: usize = sys_end_hint;
    if (sys_end == 0) {
        for (0..prompt.len) |i| {
            if (prompt[i] == tok_mod.TOK_IM_END) {
                sys_end = if (i + 1 < prompt.len and prompt[i + 1] == 198) i + 2 else i + 1;
                break;
            }
        }
    }
    const want_sys_ckpt = allow_cache and (sys_end >= 64 and sys_end < prompt.len and cached_len < sys_end);

    var off = cached_len;
    var last_used_prefill_buf = false;
    var last_greedy: u32 = 0;
    var last_chunk_len: usize = 1;

    while (off < total) {
        var target_end = @min(off + 512, total);
        // Stop cleanly at `sys_end` so we can snapshot the exact system+tools prefix!
        if (want_sys_ckpt and off < sys_end and target_end > sys_end) {
            target_end = sys_end;
        }
        // At long contexts, discrete GPUs benefit from split-KV attention for small tails.
        const cutoff: usize = if (st.ctx.info.is_discrete)
            (if (off >= 16384) @as(usize, 48) else qwen4.MAX_BATCH)
        else if (m.pipes.gdn_chunk_xmx != null or m.pipes.gdn_chunk_g13d != null)
            24
        else
            64;
        target_end = off + qwen4.promptChunkLen(target_end - off, m.pipes.use_alu_gemm, cutoff);
        const chunk = prompt[off..target_end];
        const is_last = (target_end == total);
        last_chunk_len = chunk.len;

        if (chunk.len > qwen4.MAX_BATCH) {
            // Overlap next chunk's NVMe PLE prefetch on CPU while GPU executes this chunk!
            m.ple_prefetch_next = if (target_end < total) prompt[target_end..@min(target_end + 512, total)] else null;
            const pr = try m.prefillChunk(chunk, is_last, false, ane_ptr);
            last_used_prefill_buf = true;
            if (is_last) last_greedy = pr.next_tok;

            // Feed shifted (token, trunk_hyper) pairs into MTP 1-layer KV cache in ONE KV-only Tensor Core pass!
            if (use_mtp and m.mtp != null) {
                try m.mtpObservePrefillChunk(chunk, off == 0);
            }
            // Mid-prefill HotExpertCache warmup after first >=256-tok chunk so remaining chunks of long prompts run hot!
            if (off == 0 and chunk.len >= 256 and target_end < total) {
                _ = m.rebalanceHotExperts(nowNs());
                _ = m.syncHotExperts();
            }
        } else {
            const r = try m.stepBatch(chunk, is_last, false, false);
            last_used_prefill_buf = false;
            if (is_last) last_greedy = r.next_toks[chunk.len - 1];

            if (use_mtp and m.mtp != null) {
                try m.mtpObservePromptBatch(chunk, off == 0);
            }
        }

        off = target_end;

        if (want_sys_ckpt and off == sys_end) {
            st.prefix_cache.saveSlot(0, owner_opt, m, prompt[0..sys_end]);
        }

        if (stream and off < total) {
            var ka_buf: [64]u8 = undefined;
            const ka = try std.fmt.bufPrint(&ka_buf, ": keepalive {d}/{d}\n\n", .{ off, total });
            try writeAll(fd, ka);
        }
    }

    // Save end-of-prompt checkpoint in slot 1 only for longer prompts (>= 128 tok) so short-prompt TTFT stays minimal!
    if (allow_cache and prompt.len >= 128) {
        st.prefix_cache.saveSlot(1, owner_opt, m, prompt);
    }
    return .{ .logits_from_prefill_buf = last_used_prefill_buf, .greedy_tok = last_greedy, .last_chunk_len = last_chunk_len };
}

fn handleChatCompletions(st: *ServerState, req_alloc: std.mem.Allocator, fd: c_int, body: []const u8, mode: ApiMode, owner_opt: ?OwnerId) void {
    const allocator = req_alloc;
    const cors = st.cfg.cors_origin;
    const is_ollama = mode.isOllama();
    const allow_cache = st.cfg.enable_prefix_cache and owner_opt != null;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid JSON request body", cors);
        return;
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        sendJsonError(fd, allocator, "400 Bad Request", "Request body must be a JSON object", cors);
        return;
    }
    const obj = parsed.value.object;

    const model_name = getOptString(obj, "model") orelse st.cfg.model_name;

    // Handle Ollama keep_alive/unload no-op requests (e.g. POST /api/generate {"model": ..., "keep_alive": 0} with no prompt)
    if (is_ollama and obj.get("prompt") == null and obj.get("messages") == null) {
        if (!st.cfg.enable_prefix_cache) {
            st.lookup_idx.reset();
            st.model.scrubSessionMemory();
        }
        var ts_b: [32]u8 = undefined;
        const ts_str = formatIso8601Utc(unixSec(), &ts_b);
        var resp: std.ArrayList(u8) = .empty;
        defer resp.deinit(allocator);
        resp.appendSlice(allocator, "{\"model\":") catch return;
        chat_mod.appendJsonString(&resp, allocator, model_name) catch return;
        resp.appendSlice(allocator, ",\"created_at\":\"") catch return;
        resp.appendSlice(allocator, ts_str) catch return;
        if (mode == .ollama_chat) {
            resp.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"unload\"}") catch return;
        } else {
            resp.appendSlice(allocator, "\",\"response\":\"\",\"done\":true,\"done_reason\":\"unload\"}") catch return;
        }
        sendHttpResponse(fd, "200 OK", "application/json", resp.items, cors);
        return;
    }

    const stream = getOptBool(obj, "stream") orelse is_ollama;
    var include_usage = false;
    if (obj.get("stream_options")) |so| {
        if (so == .object) include_usage = getOptBool(so.object, "include_usage") orelse false;
    }

    // Parse optional Ollama `options` object (takes priority in Ollama mode, falls back to top-level/defaults)
    const opts_map: ?std.json.ObjectMap = if (obj.get("options")) |ov| (if (ov == .object) ov.object else null) else null;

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
        .frequency_penalty = (if (opts_map) |om| getOptFloat(om, "frequency_penalty") else null) orelse getOptFloat(obj, "frequency_penalty") orelse 0.0,
    };
    const seed_val: u64 = (if (opts_map) |om| getOptU64(om, "seed") else null) orelse getOptU64(obj, "seed") orelse nowNs();
    var rng = std.Random.Xoshiro256.init(seed_val);

    // Detect Ollama JSON format request (`"format": "json"` or JSON Schema object)
    var want_json_format = false;
    if (obj.get("format")) |fv| {
        if (fv == .string and std.ascii.eqlIgnoreCase(fv.string, "json")) {
            want_json_format = true;
        } else if (fv == .object) {
            want_json_format = true;
        }
    }

    // Parse optional custom stop strings (from top-level `stop` and Ollama `options.stop`)
    var stop_strs: std.ArrayList([]const u8) = .empty;
    defer stop_strs.deinit(allocator);
    const stop_sources = [_]?std.json.Value{
        obj.get("stop"),
        if (opts_map) |om| om.get("stop") else null,
    };
    for (stop_sources) |sv_opt| {
        if (sv_opt) |sv| {
            if (sv == .string and sv.string.len > 0) {
                stop_strs.append(allocator, sv.string) catch {};
            } else if (sv == .array) {
                for (sv.array.items) |it| {
                    if (it == .string and it.string.len > 0) stop_strs.append(allocator, it.string) catch {};
                }
            }
        }
    }

    // Build prompt token IDs
    var prompt_ids: []u32 = &.{};
    var sys_end: usize = 0;
    var starts_in_reasoning = false;
    const tools_val = obj.get("tools");
    const is_raw_completions: bool = (mode == .openai_completions) or (mode == .ollama_generate and (getOptBool(obj, "raw") orelse false));

    // Resolve thinking flags across OpenAI (`enable_thinking`, `reasoning_effort`, `chat_template_kwargs`) and Ollama (`think`)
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

    if (is_raw_completions) {
        const pv = obj.get("prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return;
        };
        if (pv == .string) {
            prompt_ids = st.tok.encode(allocator, pv.string, true) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Tokenization failed", cors);
                return;
            };
        } else if (pv == .array) {
            var list: std.ArrayList(u32) = .empty;
            defer list.deinit(allocator);
            for (pv.array.items) |it| {
                if (it == .integer and it.integer >= 0) {
                    list.append(allocator, @intCast(it.integer)) catch {};
                }
            }
            prompt_ids = list.toOwnedSlice(allocator) catch return;
        } else {
            sendJsonError(fd, allocator, "400 Bad Request", "Invalid 'prompt' type", cors);
            return;
        }
    } else if (mode == .ollama_generate) {
        const pv = getOptString(obj, "prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'", cors);
            return;
        };
        // Render Ollama /api/generate via chat template (with optional `system`)
        var synth_arr = std.json.Array.init(allocator);
        defer synth_arr.deinit();
        var sys_obj: std.json.ObjectMap = .empty;
        defer sys_obj.deinit(allocator);
        if (getOptString(obj, "system")) |sys_str| {
            if (sys_str.len > 0) {
                sys_obj.put(allocator, "role", .{ .string = "system" }) catch return;
                sys_obj.put(allocator, "content", .{ .string = sys_str }) catch return;
                synth_arr.append(.{ .object = sys_obj }) catch return;
            }
        }
        var usr_obj: std.json.ObjectMap = .empty;
        defer usr_obj.deinit(allocator);
        usr_obj.put(allocator, "role", .{ .string = "user" }) catch return;
        usr_obj.put(allocator, "content", .{ .string = pv }) catch return;
        synth_arr.append(.{ .object = usr_obj }) catch return;

        const rendered = chat_mod.renderChatPrompt(
            allocator,
            &st.tok,
            .{ .array = synth_arr },
            null,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            true,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Chat template error: {s}", .{@errorName(err)}) catch "Invalid generate prompt";
            sendJsonError(fd, allocator, "400 Bad Request", emsg, cors);
            return;
        };
        prompt_ids = rendered.ids;
        sys_end = rendered.sys_end;
        starts_in_reasoning = rendered.starts_in_reasoning;
    } else {
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'messages'", cors);
            return;
        };
        const rendered = chat_mod.renderChatPrompt(
            allocator,
            &st.tok,
            msgs_val,
            tools_val,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            true,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Chat template error: {s}", .{@errorName(err)}) catch "Invalid chat messages";
            sendJsonError(fd, allocator, "400 Bad Request", emsg, cors);
            return;
        };
        prompt_ids = rendered.ids;
        sys_end = rendered.sys_end;
        starts_in_reasoning = rendered.starts_in_reasoning;
    }
    defer allocator.free(prompt_ids);

    if (prompt_ids.len == 0) {
        sendJsonError(fd, allocator, "400 Bad Request", "Empty prompt", cors);
        return;
    }
    if (prompt_ids.len + 4 >= st.model.max_ctx) {
        sendJsonError(fd, allocator, "400 Bad Request", "Prompt exceeds max_ctx", cors);
        return;
    }

    st.req_counter += 1;
    const created = unixSec();
    var id_buf: [48]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "chatcmpl-nano-{d}-{x}", .{ st.req_counter, @as(u32, @truncate(nowNs())) }) catch "chatcmpl-nano";

    if (stream) {
        if (is_ollama) {
            sendNdjsonHeaders(fd, cors) catch return;
        } else {
            sendSseHeaders(fd, cors) catch return;
        }
    }

    // In stateless/PHI mode (--no-prefix-cache) or unauthenticated --per-user-cache request, always scrub GPU + lookup state when request finishes.
    defer if (!allow_cache) {
        st.lookup_idx.reset();
        st.prefix_cache.clearVramSlot(0, &st.model);
        if (!st.cfg.enable_prefix_cache) st.model.scrubSessionMemory();
    };

    // 1. Prefix KV/GDN cache lookup + chunked prefill
    // Enable GPU candidate compaction when sampling with temperature > 0 and no penalties!
    const use_gpu_cands = !s_cfg.isGreedy() and !s_cfg.hasPenalties();
    st.model.setCandDelta(if (use_gpu_cands) @max(10.0, 14.0 * s_cfg.temperature) else 0.0);
    defer st.model.setCandDelta(0.0);

    const t_pre0 = nowNs();
    const cached_tokens: usize = if (allow_cache)
        st.prefix_cache.restoreLongestPrefix(&st.model, owner_opt, prompt_ids)
    else blk: {
        if (st.cfg.enable_prefix_cache) st.prefix_cache.archiveVramSlot(0, &st.model, null);
        st.prefix_cache.clearVramSlot(0, &st.model);
        break :blk 0;
    };
    const use_mtp = st.cfg.use_mtp and st.model.mtp != null and !s_cfg.hasPenalties();
    const pre_res = prefillWithCache(st, fd, stream and !is_ollama, prompt_ids, cached_tokens, sys_end, use_mtp, owner_opt) catch |err| {
        std.debug.print("[req] prefill error: {s}\n", .{@errorName(err)});
        return;
    };
    const prefill_ns = nowNs() - t_pre0;
    const prefill_ms = @as(f64, @floatFromInt(prefill_ns)) / 1e6;
    if (st.req_counter == 1) {
        _ = st.model.rebalanceHotExperts(nowNs());
        _ = st.model.syncHotExperts();
    }

    // Track seen token counts (for optional repetition/presence/frequency penalties)
    var seen_counts: std.AutoHashMapUnmanaged(u32, u32) = .{};
    defer seen_counts.deinit(allocator);
    if (s_cfg.hasPenalties()) {
        for (prompt_ids) |tid| {
            const gop = seen_counts.getOrPut(allocator, tid) catch break;
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    // Sample first generated token from prefill logits (uses GPU compacted candidates when active!)
    var cur_tok: u32 = if (s_cfg.isGreedy())
        pre_res.greedy_tok
    else blk: {
        const slot = if (pre_res.logits_from_prefill_buf) 0 else (pre_res.last_chunk_len - 1);
        const d0 = buildDistFromModel(&st.model, slot, pre_res.logits_from_prefill_buf, s_cfg, &seen_counts);
        break :blk d0.sample(&rng);
    };

    // Output tracking (for non-streaming assembly AND turn-end prefix checkpointing)
    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);
    all_tokens.appendSlice(allocator, prompt_ids) catch {};

    var full_reasoning: std.ArrayList(u8) = .empty;
    defer full_reasoning.deinit(allocator);
    var full_content: std.ArrayList(u8) = .empty;
    defer full_content.deinit(allocator);

    var full_tcs: std.ArrayList(EmittedTc) = .empty;
    defer {
        for (full_tcs.items) |tc| {
            allocator.free(tc.id);
            allocator.free(tc.name);
            allocator.free(tc.args);
        }
        full_tcs.deinit(allocator);
    }

    var parser = chat_mod.Qwen4StreamParser.init(allocator, &st.tok, if (is_raw_completions) null else tools_val, starts_in_reasoning);
    defer parser.deinit();

    var sse_writer: ?SseWriter = if (stream)
        (SseWriter.init(allocator, fd, mode, cmpl_id, created, model_name) catch return)
    else
        null;
    defer if (sse_writer) |*sw| sw.deinit();

    // Helper to process one emitted token ID through parser + buffered SSE + stop string check
    var completion_tokens: u32 = 0;
    var stopped = false;
    var finish_reason: []const u8 = "length";
    var tc_seq: usize = 0;

    const emitToken = struct {
        fn run(
            tok_id: u32,
            alloc_in: std.mem.Allocator,
            st_in: *ServerState,
            sw_in: ?*SseWriter,
            is_raw: bool,
            p_in: *chat_mod.Qwen4StreamParser,
            f_reas: *std.ArrayList(u8),
            f_cont: *std.ArrayList(u8),
            f_tcs: *std.ArrayList(EmittedTc),
            tc_seq_in: *usize,
            stops: []const []const u8,
            seen: *std.AutoHashMapUnmanaged(u32, u32),
            has_pen: bool,
            comp_cnt: *u32,
            stopped_in: *bool,
            fin_in: *[]const u8,
        ) !void {
            comp_cnt.* += 1;
            if (has_pen) {
                const gop = try seen.getOrPut(alloc_in, tok_id);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
            if (is_raw) {
                if (tok_id == tok_mod.TOK_IM_END or tok_id == tok_mod.TOK_ENDOFTEXT) {
                    stopped_in.* = true;
                    fin_in.* = "stop";
                    return;
                }
                const piece = st_in.tok.tokenBytes(tok_id);
                try f_cont.appendSlice(alloc_in, piece);
                if (sw_in) |sw| try sw.appendDelta(null, piece, null, null);
                return;
            }

            const ev = try p_in.feed(tok_id);
            switch (ev) {
                .none => {},
                .stop_eos => {
                    stopped_in.* = true;
                    fin_in.* = if (p_in.emitted_tool_calls > 0) "tool_calls" else "stop";
                },
                .reasoning_delta => |txt| {
                    try f_reas.appendSlice(alloc_in, txt);
                    if (sw_in) |sw| try sw.appendDelta(txt, null, null, null);
                },
                .content_delta => |txt| {
                    try f_cont.appendSlice(alloc_in, txt);
                    for (stops) |ss| {
                        if (std.mem.endsWith(u8, f_cont.items, ss)) {
                            stopped_in.* = true;
                            fin_in.* = "stop";
                            return;
                        }
                    }
                    if (sw_in) |sw| try sw.appendDelta(null, txt, null, null);
                },
                .tool_call => |tc_const| {
                    var tc = tc_const;
                    defer tc.deinit(alloc_in);
                    const idx = tc_seq_in.*;
                    tc_seq_in.* += 1;
                    var cid_buf: [48]u8 = undefined;
                    const cid = try std.fmt.bufPrint(&cid_buf, "call_{x}_{d}", .{ @as(u32, @truncate(nowNs())), idx });
                    if (sw_in) |sw| {
                        try sw.appendDelta(null, null, .{
                            .idx = idx,
                            .id = cid,
                            .name = tc.name,
                            .args = tc.arguments_json,
                        }, null);
                    } else {
                        try f_tcs.append(alloc_in, .{
                            .id = try alloc_in.dupe(u8, cid),
                            .name = try alloc_in.dupe(u8, tc.name),
                            .args = try alloc_in.dupe(u8, tc.arguments_json),
                        });
                    }
                },
            }
        }
    }.run;

    const sw_ptr: ?*SseWriter = if (sse_writer) |*sw| sw else null;
    const t_gen0 = nowNs();
    var mtp_drafted: u32 = 0;
    var mtp_accepted: u32 = 0;
    var ngram_hits: u32 = 0;
    var ngram_accepted: u32 = 0;

    // Emit the first token sampled from prefill
    if (max_tokens > 0) {
        emitToken(cur_tok, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
            stopped = true;
        };
        if (sw_ptr) |sw| sw.flush() catch {
            stopped = true;
        };
    } else {
        stopped = true;
    }

    // 2. Decode loop: Adaptive 1-Submit Fused MTP (gamma=1/2) + Zero-Cost Prompt-Lookup N-Gram Hybrid!
    //    Maintains exact greedy & exact lossless temp>0 sampling AND exact MTP KV cache sync across all modes.
    var pending_commit: ?struct { pos0: u32, S: u32, keep: u32, obs_len: u32 = 0, obs_toks: [qwen4.MAX_BATCH]u32 = undefined } = null;
    var cur_draft: u32 = 0;
    var cur_draft2: u32 = 0;
    var cur_q_dist: sampler.FilteredDist = .{};
    var cur_q_dist2: sampler.FilteredDist = .{};
    var cur_gamma: u32 = 1;
    var consec_acc: u32 = 0;
    var ngram_cooldown: u32 = 0;
    var ngram_miss_streak: u32 = 0;
    var ngram_hit_streak: u32 = 0;
    var has_cur_draft = false;
    st.lookup_idx.reset();

    if (use_mtp and !stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
        var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
        st.model.copyTailToMtpIn(0);
        const p0_init = st.model.pos;
        if (st.model.mtpDraftChain(&.{cur_tok}, 1, &draft_arr)) |_| {
            st.model.mtp_pos = p0_init;
            if (s_cfg.isGreedy()) {
                cur_draft = draft_arr[0];
            } else {
                cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                cur_draft = cur_q_dist.sample(&rng);
            }
            cur_gamma = 1;
            has_cur_draft = true;
        } else |_| {
            stopped = true;
        }
    }

    while (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
        if (use_mtp and has_cur_draft) {
            const pos0 = st.model.pos;
            const rem_budget: usize = max_tokens - completion_tokens;

            // A. Zero-cost Multi-Length Suffix Prompt-Lookup (full 64K-96K context in ~1 us, K=4..11, disabled in <think>!)
            var ng_k: usize = 0;
            var ng_draft: [qwen4.MAX_BATCH]u32 = undefined;
            if (parser.state != .reasoning and ngram_cooldown == 0 and rem_budget >= 5 and all_tokens.items.len >= 10 and pos0 + 14 < st.model.max_ctx) {
                st.lookup_idx.indexUpTo(allocator, all_tokens.items) catch {};
                const min_mlen: usize = if (ngram_hit_streak >= 2) 4 else if (ngram_hit_streak >= 1) 5 else 6;
                const mres = st.lookup_idx.match(all_tokens.items, cur_tok, min_mlen, 7, 11, rem_budget, &ng_draft);
                ng_k = mres.draft_len;
            }
            if (ngram_cooldown > 0) ngram_cooldown -= 1;

            if (ng_k >= 3) {
                ngram_hits += 1;
                var batch_toks: [qwen4.MAX_BATCH]u32 = undefined;
                batch_toks[0] = cur_tok;
                for (0..ng_k) |j| batch_toks[1 + j] = ng_draft[j];
                const vr = st.model.stepBatch(batch_toks[0 .. ng_k + 1], true, false, true) catch break;

                var n_acc: u32 = 0;
                var bonus: u32 = 0;
                if (s_cfg.isGreedy()) {
                    while (n_acc < ng_k and vr.next_toks[n_acc] == ng_draft[n_acc]) : (n_acc += 1) {}
                    bonus = vr.next_toks[n_acc];
                } else {
                    var rejected = false;
                    for (0..ng_k) |j| {
                        const pj = buildDistFromModel(&st.model, j, false, s_cfg, null);
                        const p_d = pj.probOf(ng_draft[j]);
                        if (p_d > 0.0 and (p_d >= 1.0 or rng.random().float(f32) < p_d)) {
                            n_acc += 1;
                        } else {
                            bonus = sampler.sampleExcluding(&pj, ng_draft[j], &rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        const p_last = buildDistFromModel(&st.model, ng_k, false, s_cfg, null);
                        bonus = p_last.sample(&rng);
                    }
                }

                const keep: u32 = n_acc + 1;
                ngram_accepted += n_acc;
                mtp_drafted += @intCast(ng_k);
                mtp_accepted += n_acc;
                if (n_acc < 3) {
                    const shift: u5 = @intCast(@min(ngram_miss_streak, 3));
                    ngram_cooldown = @as(u32, 8) << shift;
                    ngram_miss_streak += 1;
                    ngram_hit_streak = 0;
                } else {
                    ngram_miss_streak = 0;
                    ngram_hit_streak += 1;
                }

                all_tokens.append(allocator, cur_tok) catch {};
                for (0..n_acc) |j| {
                    all_tokens.append(allocator, ng_draft[j]) catch {};
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(ng_draft[j], allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                }
                if (!stopped and completion_tokens < max_tokens) {
                    emitToken(bonus, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                }
                if (sw_ptr) |sw| sw.flush() catch {
                    stopped = true;
                };
                cur_tok = bonus;

                if (!stopped and completion_tokens < max_tokens and pos0 + keep + 4 < st.model.max_ctx) {
                    var seed_buf: [qwen4.MAX_BATCH]u32 = undefined;
                    for (0..n_acc) |j| {
                        st.model.copyTrunkHyperToMtpIn(j, j);
                        seed_buf[j] = ng_draft[j];
                    }
                    st.model.copyTrunkHyperToMtpIn(n_acc, n_acc);
                    seed_buf[n_acc] = bonus;
                    var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                    st.model.mtp_pos = pos0;
                    const next_g: u32 = 1;
                    st.model.mtpCommitAndDraft(pos0, @intCast(ng_k + 1), keep, seed_buf[0..keep], next_g, &draft_arr) catch break;
                    st.model.mtp_pos = pos0 + keep;
                    if (s_cfg.isGreedy()) {
                        cur_draft = draft_arr[0];
                        cur_draft2 = if (next_g >= 2) draft_arr[1] else 0;
                        cur_gamma = next_g;
                    } else {
                        cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                        cur_draft = cur_q_dist.sample(&rng);
                        if (next_g >= 2 and cur_draft == draft_arr[0]) {
                            cur_q_dist2 = buildDistFromModel(&st.model, 1, false, s_cfg, null);
                            cur_draft2 = cur_q_dist2.sample(&rng);
                            cur_gamma = 2;
                        } else {
                            cur_gamma = 1;
                        }
                    }
                } else {
                    for (0..n_acc) |j| st.model.copyTrunkHyperToMtpIn(j, j);
                    st.model.saveTrunkTail(n_acc);
                    var pc_obs: [qwen4.MAX_BATCH]u32 = undefined;
                    for (0..n_acc) |j| pc_obs[j] = ng_draft[j];
                    pending_commit = .{ .pos0 = pos0, .S = @intCast(ng_k + 1), .keep = keep, .obs_len = n_acc, .obs_toks = pc_obs };
                    st.model.mtp_pos = pos0;
                }
            } else if (cur_gamma == 1) {
                // B. 1-Submit Fused MTP gamma=1 (dominates gamma=2 on Qwen4's 1-layer MTP head!)
                mtp_drafted += 1;
                const want_next_g: u32 = 1;
                const vr = st.model.stepVerifyAndDraftN(cur_tok, cur_draft, want_next_g) catch break;

                var accepted = false;
                var tok1: u32 = 0;
                var tok2: u32 = 0;

                if (s_cfg.isGreedy()) {
                    tok1 = vr.next_toks[0];
                    if (tok1 == cur_draft) {
                        accepted = true;
                        tok2 = vr.next_toks[1];
                    }
                } else {
                    const p0 = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                    const p_d = p0.probOf(cur_draft);
                    const q_d = cur_q_dist.probOf(cur_draft);
                    if (q_d > 0.0 and (p_d >= q_d or rng.random().float(f32) * q_d < p_d)) {
                        accepted = true;
                        tok1 = cur_draft;
                        const p1 = buildDistFromModel(&st.model, 1, false, s_cfg, null);
                        tok2 = p1.sample(&rng);
                    } else {
                        accepted = false;
                        tok1 = sampler.sampleResidual(&p0, &cur_q_dist, &rng);
                    }
                }

                if (accepted) {
                    mtp_accepted += 1;
                    consec_acc += 1;
                    st.model.commitFastAccept(pos0, 2);
                    all_tokens.append(allocator, cur_tok) catch {};
                    all_tokens.append(allocator, tok1) catch {};

                    emitToken(tok1, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                    if (sw_ptr) |sw| sw.flush() catch {
                        stopped = true;
                    };
                    cur_tok = tok2;

                    if (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
                        if (s_cfg.isGreedy()) {
                            st.model.mtp_pos = pos0 + 2;
                            cur_draft = vr.spec_next_draft;
                            if (want_next_g >= 2) {
                                cur_draft2 = vr.spec_next_draft2;
                                cur_gamma = 2;
                            }
                        } else if (tok2 == vr.next_toks[1]) {
                            st.model.mtp_pos = pos0 + 2;
                            cur_q_dist = buildDistFromModel(&st.model, 4, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                            if (want_next_g >= 2 and cur_draft == vr.spec_next_draft) {
                                cur_q_dist2 = buildDistFromModel(&st.model, 5, false, s_cfg, null);
                                cur_draft2 = cur_q_dist2.sample(&rng);
                                cur_gamma = 2;
                            } else {
                                cur_gamma = 1;
                            }
                        } else {
                            var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                            st.model.mtp_pos = pos0;
                            st.model.mtpDraftChain(&.{ tok1, tok2 }, 1, &draft_arr) catch break;
                            st.model.mtp_pos = pos0 + 2;
                            cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                            cur_gamma = 1;
                        }
                    } else {
                        st.model.mtp_pos = pos0 + 1;
                        st.model.saveMtpInToTail(1);
                    }
                } else {
                    consec_acc = 0;
                    st.model.mtp_pos = pos0;
                    all_tokens.append(allocator, cur_tok) catch {};

                    emitToken(tok1, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (sw_ptr) |sw| sw.flush() catch {
                        stopped = true;
                    };
                    cur_tok = tok1;

                    if (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
                        var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                        st.model.mtpCommitAndDraft(pos0, 2, 1, &.{tok1}, 1, &draft_arr) catch break;
                        st.model.mtp_pos = pos0 + 1;
                        if (s_cfg.isGreedy()) {
                            cur_draft = draft_arr[0];
                        } else {
                            cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                        }
                        cur_gamma = 1;
                    } else {
                        pending_commit = .{ .pos0 = pos0, .S = 2, .keep = 1 };
                        st.model.saveMtpInToTail(0);
                    }
                }
            } else {
                // C. 1-Submit Fused MTP gamma=2 (S=3 verify + 2-step MTP draft in ONE Vulkan submit!)
                mtp_drafted += 2;
                const vr = st.model.stepVerifyAndDraft2(cur_tok, cur_draft, cur_draft2, 2) catch break;

                var n_acc: u32 = 0;
                var tok1: u32 = 0;
                var tok2: u32 = 0;
                var tok3: u32 = 0;

                if (s_cfg.isGreedy()) {
                    if (vr.next_toks[0] == cur_draft) {
                        tok1 = cur_draft;
                        if (vr.next_toks[1] == cur_draft2) {
                            n_acc = 2;
                            tok2 = cur_draft2;
                            tok3 = vr.next_toks[2];
                        } else {
                            n_acc = 1;
                            tok2 = vr.next_toks[1];
                        }
                    } else {
                        n_acc = 0;
                        tok1 = vr.next_toks[0];
                    }
                } else {
                    const p0 = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                    const p_d0 = p0.probOf(cur_draft);
                    const q_d0 = cur_q_dist.probOf(cur_draft);
                    if (q_d0 > 0.0 and (p_d0 >= q_d0 or rng.random().float(f32) * q_d0 < p_d0)) {
                        tok1 = cur_draft;
                        const p1 = buildDistFromModel(&st.model, 1, false, s_cfg, null);
                        const p_d1 = p1.probOf(cur_draft2);
                        const q_d1 = cur_q_dist2.probOf(cur_draft2);
                        if (q_d1 > 0.0 and (p_d1 >= q_d1 or rng.random().float(f32) * q_d1 < p_d1)) {
                            n_acc = 2;
                            tok2 = cur_draft2;
                            const p2 = buildDistFromModel(&st.model, 2, false, s_cfg, null);
                            tok3 = p2.sample(&rng);
                        } else {
                            n_acc = 1;
                            tok2 = sampler.sampleResidual(&p1, &cur_q_dist2, &rng);
                        }
                    } else {
                        n_acc = 0;
                        tok1 = sampler.sampleResidual(&p0, &cur_q_dist, &rng);
                    }
                }

                mtp_accepted += n_acc;
                if (n_acc == 2) {
                    consec_acc += 2;
                    st.model.commitFastAccept(pos0, 3);
                    all_tokens.append(allocator, cur_tok) catch {};
                    all_tokens.append(allocator, tok1) catch {};
                    all_tokens.append(allocator, tok2) catch {};

                    emitToken(tok1, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok3, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                    if (sw_ptr) |sw| sw.flush() catch {
                        stopped = true;
                    };
                    cur_tok = tok3;

                    if (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
                        if (s_cfg.isGreedy()) {
                            st.model.mtp_pos = pos0 + 3;
                            cur_draft = vr.spec_next_draft;
                            cur_draft2 = vr.spec_next_draft2;
                            cur_gamma = 2;
                        } else if (tok3 == vr.next_toks[2]) {
                            st.model.mtp_pos = pos0 + 3;
                            cur_q_dist = buildDistFromModel(&st.model, 4, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                            if (cur_draft == vr.spec_next_draft) {
                                cur_q_dist2 = buildDistFromModel(&st.model, 5, false, s_cfg, null);
                                cur_draft2 = cur_q_dist2.sample(&rng);
                                cur_gamma = 2;
                            } else {
                                cur_gamma = 1;
                            }
                        } else {
                            var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                            st.model.mtp_pos = pos0;
                            st.model.mtpDraftChain(&.{ tok1, tok2, tok3 }, 2, &draft_arr) catch break;
                            st.model.mtp_pos = pos0 + 3;
                            cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                            if (cur_draft == draft_arr[0]) {
                                cur_q_dist2 = buildDistFromModel(&st.model, 1, false, s_cfg, null);
                                cur_draft2 = cur_q_dist2.sample(&rng);
                                cur_gamma = 2;
                            } else {
                                cur_gamma = 1;
                            }
                        }
                    } else {
                        st.model.mtp_pos = pos0 + 2;
                        st.model.saveMtpInToTail(2);
                    }
                } else if (n_acc == 1) {
                    consec_acc = 2;
                    st.model.mtp_pos = pos0;
                    all_tokens.append(allocator, cur_tok) catch {};
                    all_tokens.append(allocator, tok1) catch {};

                    emitToken(tok1, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                    if (sw_ptr) |sw| sw.flush() catch {
                        stopped = true;
                    };
                    cur_tok = tok2;

                    if (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
                        var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                        st.model.mtpCommitAndDraft(pos0, 3, 2, &.{ tok1, tok2 }, 1, &draft_arr) catch break;
                        st.model.mtp_pos = pos0 + 2;
                        if (s_cfg.isGreedy()) {
                            cur_draft = draft_arr[0];
                        } else {
                            cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                        }
                        cur_gamma = 1;
                    } else {
                        pending_commit = .{ .pos0 = pos0, .S = 3, .keep = 2 };
                        st.model.mtp_pos = pos0 + 1;
                        st.model.saveMtpInToTail(1);
                    }
                } else {
                    consec_acc = 0;
                    st.model.mtp_pos = pos0;
                    all_tokens.append(allocator, cur_tok) catch {};

                    emitToken(tok1, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (sw_ptr) |sw| sw.flush() catch {
                        stopped = true;
                    };
                    cur_tok = tok1;

                    if (!stopped and completion_tokens < max_tokens and st.model.pos + 4 < st.model.max_ctx) {
                        var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                        st.model.mtpCommitAndDraft(pos0, 3, 1, &.{tok1}, 1, &draft_arr) catch break;
                        st.model.mtp_pos = pos0 + 1;
                        if (s_cfg.isGreedy()) {
                            cur_draft = draft_arr[0];
                        } else {
                            cur_q_dist = buildDistFromModel(&st.model, 0, false, s_cfg, null);
                            cur_draft = cur_q_dist.sample(&rng);
                        }
                        cur_gamma = 1;
                    } else {
                        pending_commit = .{ .pos0 = pos0, .S = 3, .keep = 1 };
                        st.model.saveMtpInToTail(0);
                    }
                }
            }
        } else {
            // Plain S=1 decode
            const step_in = [_]u32{cur_tok};
            const r = st.model.stepBatch(&step_in, true, false, false) catch break;
            all_tokens.append(allocator, cur_tok) catch {};

            const next_tok: u32 = if (s_cfg.isGreedy())
                r.next_toks[0]
            else blk: {
                const d = buildDistFromModel(&st.model, 0, false, s_cfg, &seen_counts);
                break :blk d.sample(&rng);
            };

            emitToken(next_tok, allocator, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                stopped = true;
            };
            if (sw_ptr) |sw| sw.flush() catch {
                stopped = true;
            };
            cur_tok = next_tok;
        }
    }

    const gen_ns = nowNs() - t_gen0;
    const gen_ms = @as(f64, @floatFromInt(gen_ns)) / 1e6;
    const gen_tok_s = if (gen_ms > 0.0 and completion_tokens > 0) @as(f64, @floatFromInt(completion_tokens)) / (gen_ms / 1000.0) else 0.0;
    const acc_pct = if (mtp_drafted > 0) @as(f64, @floatFromInt(mtp_accepted)) * 100.0 / @as(f64, @floatFromInt(mtp_drafted)) else 0.0;

    if (stream) {
        if (is_ollama) {
            if (sw_ptr) |sw| sw.flush() catch {};
            var done_buf: std.ArrayList(u8) = .empty;
            defer done_buf.deinit(allocator);
            var ts_b: [32]u8 = undefined;
            const ts_str = formatIso8601Utc(unixSec(), &ts_b);
            done_buf.appendSlice(allocator, "{\"model\":") catch {};
            chat_mod.appendJsonString(&done_buf, allocator, model_name) catch {};
            done_buf.appendSlice(allocator, ",\"created_at\":\"") catch {};
            done_buf.appendSlice(allocator, ts_str) catch {};
            if (mode == .ollama_generate) {
                done_buf.appendSlice(allocator, "\",\"response\":\"\"") catch {};
            } else {
                done_buf.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"}") catch {};
            }
            var tb: [320]u8 = undefined;
            const tail_s = std.fmt.bufPrint(
                &tb,
                ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}\n",
                .{ finish_reason, prefill_ns + gen_ns, prompt_ids.len, prefill_ns, completion_tokens, gen_ns },
            ) catch "";
            done_buf.appendSlice(allocator, tail_s) catch {};
            writeAll(fd, done_buf.items) catch {};
        } else {
            if (sw_ptr) |sw| {
                sw.appendDelta(null, null, null, finish_reason) catch {};
                sw.flush() catch {};
            }
            if (include_usage) {
                writeSseUsageChunk(fd, allocator, cmpl_id, created, model_name, prompt_ids.len, completion_tokens, cached_tokens, allow_cache) catch {};
            }
            writeAll(fd, "data: [DONE]\n\n") catch {};
        }
    }

    // Flush final deferred MTP commit (+ optional n-gram MTP KV observe), save end-of-turn prefix checkpoint, & promote hot experts AFTER [DONE]!
    if (allow_cache) {
        if (pending_commit) |pc| {
            if (pc.obs_len > 0) {
                st.model.mtpCommitAndObserve(pc.pos0, pc.S, pc.keep, pc.obs_toks[0..pc.obs_len]) catch {};
            } else {
                st.model.commitSpec(pc.pos0, pc.S, pc.keep) catch {};
            }
        }
        if (all_tokens.items.len > prompt_ids.len and all_tokens.items.len == st.model.pos) {
            st.prefix_cache.saveSlot(2, owner_opt, &st.model, all_tokens.items);
        }
    }
    _ = st.model.rebalanceHotExperts(nowNs());
    _ = st.model.syncHotExperts();

    std.debug.print("[req #{d}] prompt={d} (cached={d}) prefill={d:.1}ms | gen={d} tok ({d:.2} tok/s, spec={d:.1}% ng={d}/{d}, hot={d:.1}%) | finish={s}\n", .{
        st.req_counter,
        prompt_ids.len,
        cached_tokens,
        prefill_ms,
        completion_tokens,
        gen_tok_s,
        acc_pct,
        ngram_accepted,
        ngram_hits,
        st.model.hotExpertHitRatePct(),
        finish_reason,
    });

    if (!stream) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);
        const content_slice: []const u8 = if (want_json_format) cleanJsonContent(full_content.items) else full_content.items;

        if (is_ollama) {
            var ts_b: [32]u8 = undefined;
            const ts_str = formatIso8601Utc(unixSec(), &ts_b);
            out.appendSlice(allocator, "{\"model\":") catch return;
            chat_mod.appendJsonString(&out, allocator, model_name) catch return;
            out.appendSlice(allocator, ",\"created_at\":\"") catch return;
            out.appendSlice(allocator, ts_str) catch return;
            if (mode == .ollama_generate) {
                out.appendSlice(allocator, "\",\"response\":") catch return;
                chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
                if (full_reasoning.items.len > 0) {
                    out.appendSlice(allocator, ",\"thinking\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
                }
            } else {
                out.appendSlice(allocator, "\",\"message\":{\"role\":\"assistant\",\"content\":") catch return;
                chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
                if (full_reasoning.items.len > 0) {
                    out.appendSlice(allocator, ",\"thinking\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
                }
                if (full_tcs.items.len > 0) {
                    out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                    for (full_tcs.items, 0..) |tc, ti| {
                        if (ti > 0) out.append(allocator, ',') catch return;
                        out.appendSlice(allocator, "{\"function\":{\"name\":") catch return;
                        chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                        out.appendSlice(allocator, ",\"arguments\":") catch return;
                        const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
                        if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                            out.appendSlice(allocator, trimmed) catch return;
                        } else {
                            out.appendSlice(allocator, "{}") catch return;
                        }
                        out.appendSlice(allocator, "}}") catch return;
                    }
                    out.append(allocator, ']') catch return;
                }
                out.append(allocator, '}') catch return;
            }
            var tb: [320]u8 = undefined;
            const tail = std.fmt.bufPrint(
                &tb,
                ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}",
                .{ finish_reason, prefill_ns + gen_ns, prompt_ids.len, prefill_ns, completion_tokens, gen_ns },
            ) catch return;
            out.appendSlice(allocator, tail) catch return;
            sendHttpResponse(fd, "200 OK", "application/json", out.items, cors);
            return;
        }

        out.appendSlice(allocator, "{\"id\":") catch return;
        chat_mod.appendJsonString(&out, allocator, cmpl_id) catch return;
        var b: [256]u8 = undefined;
        const obj_str = if (is_raw_completions) "text_completion" else "chat.completion";
        const mid = std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, created }) catch return;
        out.appendSlice(allocator, mid) catch return;
        chat_mod.appendJsonString(&out, allocator, model_name) catch return;
        out.appendSlice(allocator, ",\"system_fingerprint\":\"nanovk\",\"choices\":[{\"index\":0,") catch return;

        if (is_raw_completions) {
            out.appendSlice(allocator, "\"text\":") catch return;
            chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
            out.appendSlice(allocator, ",\"finish_reason\":") catch return;
            chat_mod.appendJsonString(&out, allocator, finish_reason) catch return;
        } else {
            out.appendSlice(allocator, "\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            if (content_slice.len == 0 and full_tcs.items.len > 0) {
                out.appendSlice(allocator, "null") catch return;
            } else {
                chat_mod.appendJsonString(&out, allocator, content_slice) catch return;
            }
            if (full_reasoning.items.len > 0) {
                out.appendSlice(allocator, ",\"reasoning_content\":") catch return;
                chat_mod.appendJsonString(&out, allocator, full_reasoning.items) catch return;
            }
            if (full_tcs.items.len > 0) {
                out.appendSlice(allocator, ",\"tool_calls\":[") catch return;
                for (full_tcs.items, 0..) |tc, ti| {
                    if (ti > 0) out.append(allocator, ',') catch return;
                    out.appendSlice(allocator, "{\"id\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, tc.id) catch return;
                    out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, tc.name) catch return;
                    out.appendSlice(allocator, ",\"arguments\":") catch return;
                    chat_mod.appendJsonString(&out, allocator, tc.args) catch return;
                    out.appendSlice(allocator, "}}") catch return;
                }
                out.append(allocator, ']') catch return;
            }
            out.appendSlice(allocator, "},\"finish_reason\":") catch return;
            chat_mod.appendJsonString(&out, allocator, finish_reason) catch return;
        }

        const tail = if (allow_cache)
            std.fmt.bufPrint(
                &b,
                "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
                .{ prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens, cached_tokens },
            ) catch return
        else
            std.fmt.bufPrint(
                &b,
                "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                .{ prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens },
            ) catch return;
        out.appendSlice(allocator, tail) catch return;
        sendHttpResponse(fd, "200 OK", "application/json", out.items, cors);
    }
}

fn appendOllamaModelEntry(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    name: []const u8,
    digest: []const u8,
    size_bytes: u64,
    vram_bytes: u64,
    modified_at: []const u8,
    is_ps: bool,
) !void {
    try out.appendSlice(allocator, "{\"name\":");
    try chat_mod.appendJsonString(out, allocator, name);
    try out.appendSlice(allocator, ",\"model\":");
    try chat_mod.appendJsonString(out, allocator, name);
    var num_b: [512]u8 = undefined;
    if (is_ps) {
        const s = try std.fmt.bufPrint(
            &num_b,
            ",\"size\":{d},\"digest\":\"{s}\",\"size_vram\":{d},\"expires_at\":\"2099-01-01T00:00:00Z\",\"details\":{{\"format\":\"safetensors\",\"family\":\"qwen4\",\"parameter_size\":\"35B-A3B\",\"quantization_level\":\"oQ4e\"}}}}",
            .{ size_bytes, digest, vram_bytes },
        );
        try out.appendSlice(allocator, s);
    } else {
        const s = try std.fmt.bufPrint(
            &num_b,
            ",\"modified_at\":\"{s}\",\"size\":{d},\"digest\":\"{s}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"qwen4\",\"parameter_size\":\"35B-A3B\",\"quantization_level\":\"oQ4e\"}}}}",
            .{ modified_at, size_bytes, digest },
        );
        try out.appendSlice(allocator, s);
    }
}

fn sendOllamaModelsResponse(st: *const ServerState, fd: c_int, is_ps: bool) void {
    const allocator = st.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var ts_b: [32]u8 = undefined;
    const mod_at = formatIso8601Utc(st.started_at, &ts_b);
    const sz = st.model.store.total_bytes;
    const vram_sz = if (st.ctx.info.is_discrete) st.model.store.vram_bytes else sz;

    out.appendSlice(allocator, "{\"models\":[") catch return;
    appendOllamaModelEntry(&out, allocator, st.cfg.model_name, &st.model_digest, sz, vram_sz, mod_at, is_ps) catch return;
    for (st.cfg.model_aliases) |alias| {
        if (std.mem.eql(u8, alias, st.cfg.model_name)) continue;
        out.append(allocator, ',') catch return;
        appendOllamaModelEntry(&out, allocator, alias, &st.model_digest, sz, vram_sz, mod_at, is_ps) catch return;
    }
    out.appendSlice(allocator, "]}") catch return;
    sendHttpResponse(fd, "200 OK", "application/json", out.items, st.cfg.cors_origin);
}

const EmittedTc = struct { id: []u8, name: []u8, args: []u8 };

fn jobCandDelta(s_cfg: sampler.SampleConfig) f32 {
    if (s_cfg.isGreedy() or s_cfg.hasPenalties()) return 0.0;
    return if (s_cfg.temperature <= 1.0) 14.0 else @ceil(14.0 * s_cfg.temperature);
}

fn configureClientSocket(fd: c_int, io_timeout_sec: u32) void {
    var nodelay: c_int = 1;
    _ = c.setsockopt(fd, c.IPPROTO_TCP, c.TCP_NODELAY, &nodelay, @sizeOf(c_int));
    if (io_timeout_sec > 0) {
        const tv = c.struct_timeval{ .tv_sec = @intCast(io_timeout_sec), .tv_usec = 0 };
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_RCVTIMEO, &tv, @sizeOf(c.struct_timeval));
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_SNDTIMEO, &tv, @sizeOf(c.struct_timeval));
    }
}

const GenRoute = struct {
    mode: ApiMode,
    owner: ?OwnerId,
};

/// Handles non-generation HTTP routes (OPTIONS, GET /health, /api/tags, /api/ps, /v1/models, etc.)
/// and enforces Bearer/X-Api-Key auth when configured.
/// Returns `null` if the request was already answered (caller closes fd), or `GenRoute` for generation POSTs.
fn handleNonGenRoute(st: *const ServerState, req_alloc: std.mem.Allocator, client_fd: c_int, req: *const HttpRequest) ?GenRoute {
    const cfg = st.cfg;
    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        sendHttpResponse(client_fd, "204 No Content", "text/plain", "", cfg.cors_origin);
        return null;
    } else if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/")) {
        sendHttpResponse(client_fd, "200 OK", "text/plain", "Ollama is running", cfg.cors_origin);
        return null;
    } else if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
        sendHttpResponse(client_fd, "200 OK", "application/json", "{\"status\":\"ok\"}", cfg.cors_origin);
        return null;
    }

    const auth_res = st.auth.authenticate(req.auth_token, cfg.per_user_cache);
    if (!auth_res.authorized) {
        sendJsonError(client_fd, req_alloc, "401 Unauthorized", "Missing or invalid API key", cfg.cors_origin);
        return null;
    }

    if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/version")) {
        sendHttpResponse(client_fd, "200 OK", "application/json", "{\"version\":\"0.5.0-nanovk\"}", cfg.cors_origin);
        return null;
    } else if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/tags")) {
        sendOllamaModelsResponse(st, client_fd, false);
        return null;
    } else if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/ps")) {
        sendOllamaModelsResponse(st, client_fd, true);
        return null;
    } else if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models"))) {
        var mbuf: std.ArrayList(u8) = .empty;
        defer mbuf.deinit(req_alloc);
        var ts_b: [64]u8 = undefined;
        const ts_s = std.fmt.bufPrint(&ts_b, "{d}", .{st.started_at}) catch "0";
        mbuf.appendSlice(req_alloc, "{\"object\":\"list\",\"data\":[{\"id\":") catch return null;
        chat_mod.appendJsonString(&mbuf, req_alloc, cfg.model_name) catch return null;
        mbuf.appendSlice(req_alloc, ",\"object\":\"model\",\"created\":") catch return null;
        mbuf.appendSlice(req_alloc, ts_s) catch return null;
        mbuf.appendSlice(req_alloc, ",\"owned_by\":\"nanovk\"}") catch return null;
        for (cfg.model_aliases) |alias| {
            if (std.mem.eql(u8, alias, cfg.model_name)) continue;
            mbuf.appendSlice(req_alloc, ",{\"id\":") catch return null;
            chat_mod.appendJsonString(&mbuf, req_alloc, alias) catch return null;
            mbuf.appendSlice(req_alloc, ",\"object\":\"model\",\"created\":") catch return null;
            mbuf.appendSlice(req_alloc, ts_s) catch return null;
            mbuf.appendSlice(req_alloc, ",\"owned_by\":\"nanovk\"}") catch return null;
        }
        mbuf.appendSlice(req_alloc, ",{\"id\":\"default_model\",\"object\":\"model\",\"created\":") catch return null;
        mbuf.appendSlice(req_alloc, ts_s) catch return null;
        mbuf.appendSlice(req_alloc, ",\"owned_by\":\"nanovk\"},{\"id\":") catch return null;
        chat_mod.appendJsonString(&mbuf, req_alloc, cfg.model_dir) catch return null;
        mbuf.appendSlice(req_alloc, ",\"object\":\"model\",\"created\":") catch return null;
        mbuf.appendSlice(req_alloc, ts_s) catch return null;
        mbuf.appendSlice(req_alloc, ",\"owned_by\":\"nanovk\"}]}") catch return null;
        sendHttpResponse(client_fd, "200 OK", "application/json", mbuf.items, cfg.cors_origin);
        return null;
    } else if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions"))) {
        return .{ .mode = .openai_chat, .owner = auth_res.owner };
    } else if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions"))) {
        return .{ .mode = .openai_completions, .owner = auth_res.owner };
    } else if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/chat")) {
        return .{ .mode = .ollama_chat, .owner = auth_res.owner };
    } else if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/generate")) {
        return .{ .mode = .ollama_generate, .owner = auth_res.owner };
    } else {
        sendJsonError(client_fd, req_alloc, "404 Not Found", "Unknown endpoint", cfg.cors_origin);
        return null;
    }
}

const BatchPhase = enum { prefilling, decoding };

const BatchJob = struct {
    slot: u32,
    fd: c_int,
    mode: ApiMode,
    owner_id: ?OwnerId = null,
    allow_cache: bool = false,
    phase: BatchPhase = .prefilling,
    stream: bool,
    include_usage: bool,
    want_json_format: bool,
    is_raw_completions: bool,
    model_name: []u8,
    cmpl_id_buf: [48]u8 = undefined,
    cmpl_id_len: usize = 0,
    created: i64,
    max_tokens: u32,
    prompt_tokens: usize,
    cached_tokens: usize = 0,
    sys_end: usize = 0,
    prompt_ids_owned: ?[]u32 = null,
    prefill_off: usize = 0,
    all_tokens: std.ArrayList(u32) = .empty,
    s_cfg: sampler.SampleConfig,
    rng: std.Random.Xoshiro256,
    stop_strs: std.ArrayList([]u8) = .empty,
    seen_counts: std.AutoHashMapUnmanaged(u32, u32) = .{},
    full_reasoning: std.ArrayList(u8) = .empty,
    full_content: std.ArrayList(u8) = .empty,
    full_tcs: std.ArrayList(EmittedTc) = .empty,
    // Retained only when request included `tools` (Qwen4StreamParser references tools_val)
    tools_body_owned: ?[]u8 = null,
    tools_parsed_owned: ?std.json.Parsed(std.json.Value) = null,
    parser: chat_mod.Qwen4StreamParser,
    sse_writer: ?SseWriter = null,
    cur_tok: u32 = 0,
    completion_tokens: u32 = 0,
    stopped: bool = false,
    disconnected: bool = false,
    finish_reason: []const u8 = "length",
    tc_seq: usize = 0,
    prefill_t0: u64 = 0,
    prefill_ns: u64 = 0,
    gen_t0: u64 = 0,
    req_id: u64 = 0,
    // Dynamic solo-MTP state (active when slot == 0 and lone active job)
    mtp_valid: bool = false,
    mtp_draft_ready: bool = false,
    mtp_cur_draft: u32 = 0,
    mtp_q_dist: sampler.FilteredDist = .{},
    mtp_drafted: u64 = 0,
    mtp_accepted: u64 = 0,

    fn cmplId(self: *const BatchJob) []const u8 {
        return self.cmpl_id_buf[0..self.cmpl_id_len];
    }

    fn deinit(self: *BatchJob, allocator: std.mem.Allocator) void {
        if (self.sse_writer) |*sw| sw.deinit();
        self.parser.deinit();
        if (self.tools_parsed_owned) |*tp| tp.deinit();
        if (self.tools_body_owned) |tb| allocator.free(tb);
        if (self.prompt_ids_owned) |pids| allocator.free(pids);
        self.all_tokens.deinit(allocator);
        for (self.full_tcs.items) |tc| {
            allocator.free(tc.id);
            allocator.free(tc.name);
            allocator.free(tc.args);
        }
        self.full_tcs.deinit(allocator);
        self.full_content.deinit(allocator);
        self.full_reasoning.deinit(allocator);
        self.seen_counts.deinit(allocator);
        for (self.stop_strs.items) |s| allocator.free(s);
        self.stop_strs.deinit(allocator);
        allocator.free(self.model_name);
        if (self.owner_id) |*o| std.crypto.secureZero(u8, o);
    }

    fn emitOneToken(self: *BatchJob, allocator: std.mem.Allocator, tok: *const tok_mod.Tokenizer, tok_id: u32) void {
        const sw_ptr: ?*SseWriter = if (self.sse_writer) |*sw| sw else null;
        self.completion_tokens += 1;
        if (self.s_cfg.hasPenalties()) {
            if (self.seen_counts.getOrPut(allocator, tok_id)) |gop| {
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            } else |_| {}
        }
        if (self.is_raw_completions) {
            if (tok_id == tok_mod.TOK_IM_END or tok_id == tok_mod.TOK_ENDOFTEXT) {
                self.stopped = true;
                self.finish_reason = "stop";
                return;
            }
            const piece = tok.tokenBytes(tok_id);
            self.full_content.appendSlice(allocator, piece) catch {
                self.stopped = true;
                return;
            };
            if (sw_ptr) |sw| {
                sw.appendDelta(null, piece, null, null) catch {
                    self.stopped = true;
                    return;
                };
                sw.flush() catch {
                    self.stopped = true;
                    return;
                };
            }
            return;
        }

        const ev = self.parser.feed(tok_id) catch {
            self.stopped = true;
            return;
        };
        switch (ev) {
            .none => {},
            .stop_eos => {
                self.stopped = true;
                self.finish_reason = if (self.parser.emitted_tool_calls > 0) "tool_calls" else "stop";
            },
            .reasoning_delta => |txt| {
                self.full_reasoning.appendSlice(allocator, txt) catch {
                    self.stopped = true;
                    return;
                };
                if (sw_ptr) |sw| {
                    sw.appendDelta(txt, null, null, null) catch {
                        self.stopped = true;
                        return;
                    };
                }
            },
            .content_delta => |txt| {
                self.full_content.appendSlice(allocator, txt) catch {
                    self.stopped = true;
                    return;
                };
                for (self.stop_strs.items) |ss| {
                    if (std.mem.endsWith(u8, self.full_content.items, ss)) {
                        self.stopped = true;
                        self.finish_reason = "stop";
                        return;
                    }
                }
                if (sw_ptr) |sw| {
                    sw.appendDelta(null, txt, null, null) catch {
                        self.stopped = true;
                        return;
                    };
                }
            },
            .tool_call => |tc_const| {
                var tc = tc_const;
                defer tc.deinit(allocator);
                const idx = self.tc_seq;
                self.tc_seq += 1;
                var cid_buf: [48]u8 = undefined;
                const cid = std.fmt.bufPrint(&cid_buf, "call_{x}_{d}", .{ @as(u32, @truncate(nowNs())), idx }) catch "call_0";
                if (sw_ptr) |sw| {
                    sw.appendDelta(null, null, .{
                        .idx = idx,
                        .id = cid,
                        .name = tc.name,
                        .args = tc.arguments_json,
                    }, null) catch {
                        self.stopped = true;
                        return;
                    };
                } else {
                    const id_d = allocator.dupe(u8, cid) catch {
                        self.stopped = true;
                        return;
                    };
                    const nm_d = allocator.dupe(u8, tc.name) catch {
                        allocator.free(id_d);
                        self.stopped = true;
                        return;
                    };
                    const ar_d = allocator.dupe(u8, tc.arguments_json) catch {
                        allocator.free(id_d);
                        allocator.free(nm_d);
                        self.stopped = true;
                        return;
                    };
                    self.full_tcs.append(allocator, .{ .id = id_d, .name = nm_d, .args = ar_d }) catch {
                        allocator.free(id_d);
                        allocator.free(nm_d);
                        allocator.free(ar_d);
                        self.stopped = true;
                        return;
                    };
                }
            },
        }
        if (sw_ptr) |sw| {
            sw.flush() catch {
                self.disconnected = true;
                self.stopped = true;
            };
        }
    }
};

fn isClientDisconnected(fd: c_int) bool {
    var pfd = c.struct_pollfd{
        .fd = fd,
        .events = c.POLLIN | c.POLLHUP | c.POLLERR,
        .revents = 0,
    };
    const pr = c.poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if ((pfd.revents & (c.POLLHUP | c.POLLERR)) != 0) return true;
    if ((pfd.revents & c.POLLIN) != 0) {
        var peek: [1]u8 = undefined;
        const n = c.recv(fd, &peek, 1, c.MSG_PEEK | c.MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
}

fn finishBatchJob(st: *ServerState, req_alloc: std.mem.Allocator, job: *BatchJob) void {
    const cors = st.cfg.cors_origin;
    const is_ollama = job.mode.isOllama();
    const gen_ns = if (job.gen_t0 > 0) (nowNs() - job.gen_t0) else 0;
    const gen_ms = @as(f64, @floatFromInt(gen_ns)) / 1e6;
    const prefill_ms = @as(f64, @floatFromInt(job.prefill_ns)) / 1e6;
    const gen_tok_s = if (gen_ms > 0.0 and job.completion_tokens > 0)
        @as(f64, @floatFromInt(job.completion_tokens)) / (gen_ms / 1000.0)
    else
        0.0;
    const acc_pct = if (job.mtp_drafted > 0)
        @as(f64, @floatFromInt(job.mtp_accepted)) * 100.0 / @as(f64, @floatFromInt(job.mtp_drafted))
    else
        0.0;

    if (!job.disconnected and job.phase == .decoding) {
        if (job.stream) {
            const sw_ptr: ?*SseWriter = if (job.sse_writer) |*sw| sw else null;
            if (is_ollama) {
                if (sw_ptr) |sw| sw.flush() catch {};
                var done_buf: std.ArrayList(u8) = .empty;
                defer done_buf.deinit(req_alloc);
                var ts_b: [32]u8 = undefined;
                const ts_str = formatIso8601Utc(unixSec(), &ts_b);
                done_buf.appendSlice(req_alloc, "{\"model\":") catch {};
                chat_mod.appendJsonString(&done_buf, req_alloc, job.model_name) catch {};
                done_buf.appendSlice(req_alloc, ",\"created_at\":\"") catch {};
                done_buf.appendSlice(req_alloc, ts_str) catch {};
                if (job.mode == .ollama_generate) {
                    done_buf.appendSlice(req_alloc, "\",\"response\":\"\"") catch {};
                } else {
                    done_buf.appendSlice(req_alloc, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"}") catch {};
                }
                var tb: [320]u8 = undefined;
                const tail_s = std.fmt.bufPrint(
                    &tb,
                    ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}\n",
                    .{ job.finish_reason, job.prefill_ns + gen_ns, job.prompt_tokens, job.prefill_ns, job.completion_tokens, gen_ns },
                ) catch "";
                done_buf.appendSlice(req_alloc, tail_s) catch {};
                writeAll(job.fd, done_buf.items) catch {};
            } else {
                if (sw_ptr) |sw| {
                    sw.appendDelta(null, null, null, job.finish_reason) catch {};
                    sw.flush() catch {};
                }
                if (job.include_usage) {
                    writeSseUsageChunk(job.fd, req_alloc, job.cmplId(), job.created, job.model_name, job.prompt_tokens, job.completion_tokens, job.cached_tokens, job.allow_cache) catch {};
                }
                writeAll(job.fd, "data: [DONE]\n\n") catch {};
            }
        } else {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(req_alloc);
            const content_slice: []const u8 = if (job.want_json_format) cleanJsonContent(job.full_content.items) else job.full_content.items;

            if (is_ollama) {
                var ts_b: [32]u8 = undefined;
                const ts_str = formatIso8601Utc(unixSec(), &ts_b);
                var ok = true;
                out.appendSlice(req_alloc, "{\"model\":") catch {
                    ok = false;
                };
                if (ok) chat_mod.appendJsonString(&out, req_alloc, job.model_name) catch {
                    ok = false;
                };
                if (ok) out.appendSlice(req_alloc, ",\"created_at\":\"") catch {
                    ok = false;
                };
                if (ok) out.appendSlice(req_alloc, ts_str) catch {
                    ok = false;
                };
                if (ok and job.mode == .ollama_generate) {
                    out.appendSlice(req_alloc, "\",\"response\":") catch {
                        ok = false;
                    };
                    if (ok) chat_mod.appendJsonString(&out, req_alloc, content_slice) catch {
                        ok = false;
                    };
                    if (ok and job.full_reasoning.items.len > 0) {
                        out.appendSlice(req_alloc, ",\"thinking\":") catch {
                            ok = false;
                        };
                        if (ok) chat_mod.appendJsonString(&out, req_alloc, job.full_reasoning.items) catch {
                            ok = false;
                        };
                    }
                } else if (ok) {
                    out.appendSlice(req_alloc, "\",\"message\":{\"role\":\"assistant\",\"content\":") catch {
                        ok = false;
                    };
                    if (ok) chat_mod.appendJsonString(&out, req_alloc, content_slice) catch {
                        ok = false;
                    };
                    if (ok and job.full_reasoning.items.len > 0) {
                        out.appendSlice(req_alloc, ",\"thinking\":") catch {
                            ok = false;
                        };
                        if (ok) chat_mod.appendJsonString(&out, req_alloc, job.full_reasoning.items) catch {
                            ok = false;
                        };
                    }
                    if (ok and job.full_tcs.items.len > 0) {
                        out.appendSlice(req_alloc, ",\"tool_calls\":[") catch {
                            ok = false;
                        };
                        for (job.full_tcs.items, 0..) |tc, ti| {
                            if (!ok) break;
                            if (ti > 0) out.append(req_alloc, ',') catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, "{\"function\":{\"name\":") catch {
                                ok = false;
                                break;
                            };
                            chat_mod.appendJsonString(&out, req_alloc, tc.name) catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, ",\"arguments\":") catch {
                                ok = false;
                                break;
                            };
                            const trimmed = std.mem.trim(u8, tc.args, " \t\r\n");
                            if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
                                out.appendSlice(req_alloc, trimmed) catch {
                                    ok = false;
                                    break;
                                };
                            } else {
                                out.appendSlice(req_alloc, "{}") catch {
                                    ok = false;
                                    break;
                                };
                            }
                            out.appendSlice(req_alloc, "}}") catch {
                                ok = false;
                                break;
                            };
                        }
                        if (ok) out.append(req_alloc, ']') catch {
                            ok = false;
                        };
                    }
                    if (ok) out.append(req_alloc, '}') catch {
                        ok = false;
                    };
                }
                if (ok) {
                    var tb: [320]u8 = undefined;
                    const tail = std.fmt.bufPrint(
                        &tb,
                        ",\"done\":true,\"done_reason\":\"{s}\",\"total_duration\":{d},\"load_duration\":0,\"prompt_eval_count\":{d},\"prompt_eval_duration\":{d},\"eval_count\":{d},\"eval_duration\":{d}}}",
                        .{ job.finish_reason, job.prefill_ns + gen_ns, job.prompt_tokens, job.prefill_ns, job.completion_tokens, gen_ns },
                    ) catch "";
                    out.appendSlice(req_alloc, tail) catch {
                        ok = false;
                    };
                }
                if (ok) sendHttpResponse(job.fd, "200 OK", "application/json", out.items, cors);
            } else {
                var ok = true;
                out.appendSlice(req_alloc, "{\"id\":") catch {
                    ok = false;
                };
                if (ok) chat_mod.appendJsonString(&out, req_alloc, job.cmplId()) catch {
                    ok = false;
                };
                var b: [256]u8 = undefined;
                const obj_str = if (job.is_raw_completions) "text_completion" else "chat.completion";
                const mid = std.fmt.bufPrint(&b, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_str, job.created }) catch "";
                if (ok) out.appendSlice(req_alloc, mid) catch {
                    ok = false;
                };
                if (ok) chat_mod.appendJsonString(&out, req_alloc, job.model_name) catch {
                    ok = false;
                };
                if (ok) out.appendSlice(req_alloc, ",\"system_fingerprint\":\"nanovk\",\"choices\":[{\"index\":0,") catch {
                    ok = false;
                };
                if (ok and job.is_raw_completions) {
                    out.appendSlice(req_alloc, "\"text\":") catch {
                        ok = false;
                    };
                    if (ok) chat_mod.appendJsonString(&out, req_alloc, content_slice) catch {
                        ok = false;
                    };
                    if (ok) out.appendSlice(req_alloc, ",\"finish_reason\":") catch {
                        ok = false;
                    };
                    if (ok) chat_mod.appendJsonString(&out, req_alloc, job.finish_reason) catch {
                        ok = false;
                    };
                } else if (ok) {
                    out.appendSlice(req_alloc, "\"message\":{\"role\":\"assistant\",\"content\":") catch {
                        ok = false;
                    };
                    if (ok) {
                        if (content_slice.len == 0 and job.full_tcs.items.len > 0) {
                            out.appendSlice(req_alloc, "null") catch {
                                ok = false;
                            };
                        } else {
                            chat_mod.appendJsonString(&out, req_alloc, content_slice) catch {
                                ok = false;
                            };
                        }
                    }
                    if (ok and job.full_reasoning.items.len > 0) {
                        out.appendSlice(req_alloc, ",\"reasoning_content\":") catch {
                            ok = false;
                        };
                        if (ok) chat_mod.appendJsonString(&out, req_alloc, job.full_reasoning.items) catch {
                            ok = false;
                        };
                    }
                    if (ok and job.full_tcs.items.len > 0) {
                        out.appendSlice(req_alloc, ",\"tool_calls\":[") catch {
                            ok = false;
                        };
                        for (job.full_tcs.items, 0..) |tc, ti| {
                            if (!ok) break;
                            if (ti > 0) out.append(req_alloc, ',') catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, "{\"id\":") catch {
                                ok = false;
                                break;
                            };
                            chat_mod.appendJsonString(&out, req_alloc, tc.id) catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, ",\"type\":\"function\",\"function\":{\"name\":") catch {
                                ok = false;
                                break;
                            };
                            chat_mod.appendJsonString(&out, req_alloc, tc.name) catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, ",\"arguments\":") catch {
                                ok = false;
                                break;
                            };
                            chat_mod.appendJsonString(&out, req_alloc, tc.args) catch {
                                ok = false;
                                break;
                            };
                            out.appendSlice(req_alloc, "}}") catch {
                                ok = false;
                                break;
                            };
                        }
                        if (ok) out.append(req_alloc, ']') catch {
                            ok = false;
                        };
                    }
                    if (ok) out.appendSlice(req_alloc, "},\"finish_reason\":") catch {
                        ok = false;
                    };
                    if (ok) chat_mod.appendJsonString(&out, req_alloc, job.finish_reason) catch {
                        ok = false;
                    };
                }
                if (ok) {
                    const tail = if (job.allow_cache)
                        std.fmt.bufPrint(
                            &b,
                            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
                            .{ job.prompt_tokens, job.completion_tokens, job.prompt_tokens + job.completion_tokens, job.cached_tokens },
                        ) catch ""
                    else
                        std.fmt.bufPrint(
                            &b,
                            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                            .{ job.prompt_tokens, job.completion_tokens, job.prompt_tokens + job.completion_tokens },
                        ) catch "";
                    out.appendSlice(req_alloc, tail) catch {
                        ok = false;
                    };
                }
                if (ok) sendHttpResponse(job.fd, "200 OK", "application/json", out.items, cors);
            }
        }
    }

    _ = c.close(job.fd);

    if (job.allow_cache and !job.disconnected and job.phase == .decoding) {
        const slot_pos = if (job.slot == 0) st.model.pos else st.model.slot_pos[job.slot];
        if (job.all_tokens.items.len > job.prompt_tokens and job.all_tokens.items.len == slot_pos) {
            st.prefix_cache.saveVramSlotCheckpoint(job.slot, 2, job.owner_id, job.mtp_valid, &st.model, job.all_tokens.items);
        } else {
            const vc = &st.prefix_cache.vram_slots[job.slot];
            vc.owner = job.owner_id;
            vc.last_used_ns = nowNs();
            vc.mtp_valid = (job.slot == 0 and job.mtp_valid);
        }
    } else {
        st.prefix_cache.clearVramSlot(job.slot, &st.model);
    }

    std.debug.print("[req #{d} slot={d}] prompt={d} (cached={d}) prefill={d:.1}ms | gen={d} tok ({d:.2} tok/s, spec={d:.1}%) | finish={s}\n", .{
        job.req_id,
        job.slot,
        job.prompt_tokens,
        job.cached_tokens,
        prefill_ms,
        job.completion_tokens,
        gen_tok_s,
        acc_pct,
        if (job.disconnected) "disconnect" else job.finish_reason,
    });

    if (job.req_id == 1) {
        _ = st.model.rebalanceHotExperts(nowNs());
        _ = st.model.syncHotExperts();
    }
    job.deinit(req_alloc);
    req_alloc.destroy(job);
}

/// Admits a generation HTTP request into a free VRAM slot (reusing an owner-matching warm slot/archive when enabled),
/// prepares chunked prefill state, and returns the `*BatchJob` immediately without blocking other active slots!
fn admitBatchJob(
    st: *ServerState,
    req_alloc: std.mem.Allocator,
    fd: c_int,
    body_in: []u8,
    mode: ApiMode,
    owner_opt: ?OwnerId,
    active_mask: []const bool,
    prefer_slot0: bool,
) ?*BatchJob {
    const cors = st.cfg.cors_origin;
    const is_ollama = mode.isOllama();
    var body_owned: ?[]u8 = body_in;
    defer if (body_owned) |b| req_alloc.free(b);

    var parsed_opt: ?std.json.Parsed(std.json.Value) = std.json.parseFromSlice(std.json.Value, req_alloc, body_owned.?, .{}) catch {
        sendJsonError(fd, req_alloc, "400 Bad Request", "Invalid JSON request body", cors);
        _ = c.close(fd);
        return null;
    };
    defer if (parsed_opt) |*p| p.deinit();

    if (parsed_opt.?.value != .object) {
        sendJsonError(fd, req_alloc, "400 Bad Request", "Request body must be a JSON object", cors);
        _ = c.close(fd);
        return null;
    }
    const obj = parsed_opt.?.value.object;
    const model_name_ref = getOptString(obj, "model") orelse st.cfg.model_name;

    // Handle Ollama keep_alive/unload no-op requests immediately
    if (is_ollama and obj.get("prompt") == null and obj.get("messages") == null) {
        var ts_b: [32]u8 = undefined;
        const ts_str = formatIso8601Utc(unixSec(), &ts_b);
        var resp: std.ArrayList(u8) = .empty;
        defer resp.deinit(req_alloc);
        resp.appendSlice(req_alloc, "{\"model\":") catch {
            _ = c.close(fd);
            return null;
        };
        chat_mod.appendJsonString(&resp, req_alloc, model_name_ref) catch {
            _ = c.close(fd);
            return null;
        };
        resp.appendSlice(req_alloc, ",\"created_at\":\"") catch {
            _ = c.close(fd);
            return null;
        };
        resp.appendSlice(req_alloc, ts_str) catch {
            _ = c.close(fd);
            return null;
        };
        if (mode == .ollama_chat) {
            resp.appendSlice(req_alloc, "\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"unload\"}") catch {
                _ = c.close(fd);
                return null;
            };
        } else {
            resp.appendSlice(req_alloc, "\",\"response\":\"\",\"done\":true,\"done_reason\":\"unload\"}") catch {
                _ = c.close(fd);
                return null;
            };
        }
        sendHttpResponse(fd, "200 OK", "application/json", resp.items, cors);
        _ = c.close(fd);
        return null;
    }

    const stream = getOptBool(obj, "stream") orelse is_ollama;
    var include_usage = false;
    if (obj.get("stream_options")) |so| {
        if (so == .object) include_usage = getOptBool(so.object, "include_usage") orelse false;
    }
    const opts_map: ?std.json.ObjectMap = if (obj.get("options")) |ov| (if (ov == .object) ov.object else null) else null;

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
        .frequency_penalty = (if (opts_map) |om| getOptFloat(om, "frequency_penalty") else null) orelse getOptFloat(obj, "frequency_penalty") orelse 0.0,
    };
    const seed_val: u64 = (if (opts_map) |om| getOptU64(om, "seed") else null) orelse getOptU64(obj, "seed") orelse nowNs();

    var want_json_format = false;
    if (obj.get("format")) |fv| {
        if (fv == .string and std.ascii.eqlIgnoreCase(fv.string, "json")) {
            want_json_format = true;
        } else if (fv == .object) {
            want_json_format = true;
        }
    }

    var prompt_ids: []u32 = &.{};
    var sys_end: usize = 0;
    var starts_in_reasoning = false;
    const tools_val = obj.get("tools");
    const is_raw_completions: bool = (mode == .openai_completions) or (mode == .ollama_generate and (getOptBool(obj, "raw") orelse false));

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

    if (is_raw_completions) {
        const pv = obj.get("prompt") orelse {
            sendJsonError(fd, req_alloc, "400 Bad Request", "Missing 'prompt'", cors);
            _ = c.close(fd);
            return null;
        };
        if (pv == .string) {
            prompt_ids = st.tok.encode(req_alloc, pv.string, true) catch {
                sendJsonError(fd, req_alloc, "500 Internal Server Error", "Tokenization failed", cors);
                _ = c.close(fd);
                return null;
            };
        } else if (pv == .array) {
            var list: std.ArrayList(u32) = .empty;
            defer list.deinit(req_alloc);
            for (pv.array.items) |it| {
                if (it == .integer and it.integer >= 0) {
                    list.append(req_alloc, @intCast(it.integer)) catch {};
                }
            }
            prompt_ids = list.toOwnedSlice(req_alloc) catch {
                _ = c.close(fd);
                return null;
            };
        } else {
            sendJsonError(fd, req_alloc, "400 Bad Request", "Invalid 'prompt' type", cors);
            _ = c.close(fd);
            return null;
        }
    } else if (mode == .ollama_generate) {
        const pv = getOptString(obj, "prompt") orelse {
            sendJsonError(fd, req_alloc, "400 Bad Request", "Missing 'prompt'", cors);
            _ = c.close(fd);
            return null;
        };
        var synth_arr = std.json.Array.init(req_alloc);
        defer synth_arr.deinit();
        var sys_obj: std.json.ObjectMap = .empty;
        defer sys_obj.deinit(req_alloc);
        if (getOptString(obj, "system")) |sys_str| {
            if (sys_str.len > 0) {
                sys_obj.put(req_alloc, "role", .{ .string = "system" }) catch {
                    _ = c.close(fd);
                    return null;
                };
                sys_obj.put(req_alloc, "content", .{ .string = sys_str }) catch {
                    _ = c.close(fd);
                    return null;
                };
                synth_arr.append(.{ .object = sys_obj }) catch {
                    _ = c.close(fd);
                    return null;
                };
            }
        }
        var usr_obj: std.json.ObjectMap = .empty;
        defer usr_obj.deinit(req_alloc);
        usr_obj.put(req_alloc, "role", .{ .string = "user" }) catch {
            _ = c.close(fd);
            return null;
        };
        usr_obj.put(req_alloc, "content", .{ .string = pv }) catch {
            _ = c.close(fd);
            return null;
        };
        synth_arr.append(.{ .object = usr_obj }) catch {
            _ = c.close(fd);
            return null;
        };

        const rendered = chat_mod.renderChatPrompt(
            req_alloc,
            &st.tok,
            .{ .array = synth_arr },
            null,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            true,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Chat template error: {s}", .{@errorName(err)}) catch "Invalid generate prompt";
            sendJsonError(fd, req_alloc, "400 Bad Request", emsg, cors);
            _ = c.close(fd);
            return null;
        };
        prompt_ids = rendered.ids;
        sys_end = rendered.sys_end;
        starts_in_reasoning = rendered.starts_in_reasoning;
    } else {
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, req_alloc, "400 Bad Request", "Missing 'messages'", cors);
            _ = c.close(fd);
            return null;
        };
        const rendered = chat_mod.renderChatPrompt(
            req_alloc,
            &st.tok,
            msgs_val,
            tools_val,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            true,
        ) catch |err| {
            var ebuf: [128]u8 = undefined;
            const emsg = std.fmt.bufPrint(&ebuf, "Chat template error: {s}", .{@errorName(err)}) catch "Invalid chat messages";
            sendJsonError(fd, req_alloc, "400 Bad Request", emsg, cors);
            _ = c.close(fd);
            return null;
        };
        prompt_ids = rendered.ids;
        sys_end = rendered.sys_end;
        starts_in_reasoning = rendered.starts_in_reasoning;
    }
    var prompt_owned: ?[]u32 = prompt_ids;
    defer if (prompt_owned) |p| req_alloc.free(p);

    if (prompt_ids.len == 0) {
        sendJsonError(fd, req_alloc, "400 Bad Request", "Empty prompt", cors);
        _ = c.close(fd);
        return null;
    }
    if (prompt_ids.len + 4 >= st.model.max_ctx) {
        sendJsonError(fd, req_alloc, "400 Bad Request", "Prompt exceeds max_ctx", cors);
        _ = c.close(fd);
        return null;
    }

    if (sys_end == 0) {
        for (0..prompt_ids.len) |i| {
            if (prompt_ids[i] == tok_mod.TOK_IM_END) {
                sys_end = if (i + 1 < prompt_ids.len and prompt_ids[i + 1] == 198) i + 2 else i + 1;
                break;
            }
        }
    }

    const t_pre0 = nowNs();
    const restore = st.prefix_cache.acquireAndRestoreSlot(
        &st.model,
        active_mask,
        owner_opt,
        prompt_ids,
        st.cfg.enable_prefix_cache,
        prefer_slot0,
    ) orelse {
        sendJsonError(fd, req_alloc, "503 Service Unavailable", "All inference slots busy", cors);
        _ = c.close(fd);
        return null;
    };
    const slot = restore.slot;
    const allow_cache = st.cfg.enable_prefix_cache and owner_opt != null;

    const job = req_alloc.create(BatchJob) catch {
        sendJsonError(fd, req_alloc, "500 Internal Server Error", "Out of memory", cors);
        _ = c.close(fd);
        return null;
    };
    const model_name_dup = req_alloc.dupe(u8, model_name_ref) catch {
        req_alloc.destroy(job);
        _ = c.close(fd);
        return null;
    };

    st.req_counter += 1;
    const created = unixSec();
    job.* = .{
        .slot = slot,
        .fd = fd,
        .mode = mode,
        .owner_id = owner_opt,
        .allow_cache = allow_cache,
        .phase = .prefilling,
        .stream = stream,
        .include_usage = include_usage,
        .want_json_format = want_json_format,
        .is_raw_completions = is_raw_completions,
        .model_name = model_name_dup,
        .created = created,
        .max_tokens = max_tokens,
        .prompt_tokens = prompt_ids.len,
        .cached_tokens = restore.cached_tokens,
        .sys_end = sys_end,
        .prompt_ids_owned = prompt_owned,
        .prefill_off = restore.cached_tokens,
        .s_cfg = s_cfg,
        .rng = std.Random.Xoshiro256.init(seed_val),
        .parser = chat_mod.Qwen4StreamParser.init(req_alloc, &st.tok, if (is_raw_completions) null else tools_val, starts_in_reasoning),
        .prefill_t0 = t_pre0,
        .req_id = st.req_counter,
        .mtp_valid = restore.mtp_valid and st.cfg.use_mtp and !s_cfg.hasPenalties(),
    };
    prompt_owned = null;
    const cid_slice = std.fmt.bufPrint(&job.cmpl_id_buf, "chatcmpl-nano-{d}-{x}", .{ st.req_counter, @as(u32, @truncate(nowNs())) }) catch "chatcmpl-nano";
    job.cmpl_id_len = cid_slice.len;

    if (allow_cache) {
        job.all_tokens.appendSlice(req_alloc, job.prompt_ids_owned.?) catch {};
    }

    // Duplicate stop strings so parsed request can be freed/zeroed immediately unless tools are active
    const stop_sources = [_]?std.json.Value{
        obj.get("stop"),
        if (opts_map) |om| om.get("stop") else null,
    };
    for (stop_sources) |sv_opt| {
        if (sv_opt) |sv| {
            if (sv == .string and sv.string.len > 0) {
                if (req_alloc.dupe(u8, sv.string)) |ds| {
                    job.stop_strs.append(req_alloc, ds) catch req_alloc.free(ds);
                } else |_| {}
            } else if (sv == .array) {
                for (sv.array.items) |it| {
                    if (it == .string and it.string.len > 0) {
                        if (req_alloc.dupe(u8, it.string)) |ds| {
                            job.stop_strs.append(req_alloc, ds) catch req_alloc.free(ds);
                        } else |_| {}
                    }
                }
            }
        }
    }

    if (!is_raw_completions and tools_val != null) {
        // Transfer ownership of parsed JSON + body into job until completion (then ZeroingAllocator wipes it)
        job.tools_body_owned = body_owned;
        body_owned = null;
        job.tools_parsed_owned = parsed_opt;
        parsed_opt = null;
    }

    if (s_cfg.hasPenalties()) {
        for (job.prompt_ids_owned.?) |tid| {
            const gop = job.seen_counts.getOrPut(req_alloc, tid) catch break;
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    if (stream) {
        const hdr_ok: bool = blk: {
            if (is_ollama) {
                sendNdjsonHeaders(fd, cors) catch break :blk false;
            } else {
                sendSseHeaders(fd, cors) catch break :blk false;
            }
            break :blk true;
        };
        if (!hdr_ok) {
            _ = c.close(fd);
            if (!allow_cache) st.prefix_cache.clearVramSlot(slot, &st.model);
            job.deinit(req_alloc);
            req_alloc.destroy(job);
            return null;
        }
        job.sse_writer = SseWriter.init(req_alloc, fd, mode, job.cmplId(), created, job.model_name) catch {
            _ = c.close(fd);
            if (!allow_cache) st.prefix_cache.clearVramSlot(slot, &st.model);
            job.deinit(req_alloc);
            req_alloc.destroy(job);
            return null;
        };
    }

    return job;
}

/// Advances a `.prefilling` job by one chunk (`<= 512` tokens). When the final chunk completes,
/// samples & emits token 0, seeds solo-MTP if eligible, and transitions to `.decoding`.
/// Returns `true` if the job finished/errored and should be retired immediately.
fn stepJobPrefillChunk(st: *ServerState, req_alloc: std.mem.Allocator, job: *BatchJob) bool {
    if (isClientDisconnected(job.fd)) {
        job.disconnected = true;
        job.stopped = true;
        return true;
    }
    const prompt_ids = job.prompt_ids_owned orelse {
        job.stopped = true;
        return true;
    };
    const total = prompt_ids.len;
    const want_sys_ckpt = job.allow_cache and (job.sys_end >= 64 and job.sys_end < total and job.cached_tokens < job.sys_end);

    var target_end = @min(job.prefill_off + 512, total);
    if (want_sys_ckpt and job.prefill_off < job.sys_end and target_end > job.sys_end) {
        target_end = job.sys_end;
    }
    const chunk = prompt_ids[job.prefill_off..target_end];
    const is_first_chunk = (job.prefill_off == 0);
    const is_last = (target_end == total);

    st.model.setCandDelta(if (is_last) jobCandDelta(job.s_cfg) else 0.0);
    const ane_ptr: ?*const qwen4_ane.AneSharedExpertBank = if (st.ane_bank) |*b| b else null;
    const pre_res = st.model.prefillSlotChunk(job.slot, chunk, is_first_chunk, is_last, job.mtp_valid, ane_ptr) catch |err| {
        std.debug.print("[req #{d} slot={d}] prefill error: {s}\n", .{ job.req_id, job.slot, @errorName(err) });
        job.disconnected = true;
        job.stopped = true;
        return true;
    };

    job.prefill_off = target_end;

    if (want_sys_ckpt and job.prefill_off == job.sys_end) {
        st.prefix_cache.saveVramSlotCheckpoint(job.slot, 0, job.owner_id, job.mtp_valid, &st.model, prompt_ids[0..job.sys_end]);
    }

    if (!is_last) {
        if (job.stream and !job.mode.isOllama()) {
            var ka_buf: [64]u8 = undefined;
            const ka = std.fmt.bufPrint(&ka_buf, ": keepalive {d}/{d}\n\n", .{ job.prefill_off, total }) catch "";
            if (ka.len > 0) {
                writeAll(job.fd, ka) catch {
                    job.disconnected = true;
                    job.stopped = true;
                    return true;
                };
            }
        }
        return false;
    }

    // Final chunk finished!
    if (job.allow_cache and total >= 128) {
        st.prefix_cache.saveVramSlotCheckpoint(job.slot, 1, job.owner_id, job.mtp_valid, &st.model, prompt_ids);
    }

    job.prefill_ns = nowNs() - job.prefill_t0;
    job.gen_t0 = nowNs();
    job.phase = .decoding;

    job.cur_tok = if (job.s_cfg.isGreedy())
        pre_res.next_tok
    else blk: {
        const l_slot = if (pre_res.logits_from_prefill_buf) 0 else (pre_res.last_chunk_len - 1);
        const d0 = buildDistFromModel(&st.model, l_slot, pre_res.logits_from_prefill_buf, job.s_cfg, &job.seen_counts);
        break :blk d0.sample(&job.rng);
    };

    // Free prompt token buffer immediately (ZeroingAllocator wipes it)
    req_alloc.free(prompt_ids);
    job.prompt_ids_owned = null;

    if (job.max_tokens > 0) {
        job.emitOneToken(req_alloc, &st.tok, job.cur_tok);
    } else {
        job.stopped = true;
    }

    if (job.stopped or job.completion_tokens >= job.max_tokens or st.model.slot_pos[job.slot] + 4 >= st.model.max_ctx) {
        return true;
    }

    // Seed initial solo-MTP draft on slot 0 (read-only draft; trunk remains 100% committed for instant switch to stepBatchMulti!)
    if (job.slot == 0 and job.mtp_valid and st.model.mtp != null and !job.s_cfg.hasPenalties()) {
        var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
        st.model.copyTailToMtpIn(0);
        const p0_init = st.model.pos;
        if (st.model.mtpDraftChain(&.{job.cur_tok}, 1, &draft_arr)) |_| {
            st.model.mtp_pos = p0_init;
            if (job.s_cfg.isGreedy()) {
                job.mtp_cur_draft = draft_arr[0];
            } else {
                job.mtp_q_dist = buildDistFromModel(&st.model, 0, false, job.s_cfg, null);
                job.mtp_cur_draft = job.mtp_q_dist.sample(&job.rng);
            }
            job.mtp_draft_ready = true;
        } else |_| {
            job.mtp_valid = false;
            job.mtp_draft_ready = false;
        }
    }
    return false;
}

/// Runs ONE 1-submit fused MTP gamma=1 step on lone active slot-0 job (`~335-360 tok/s` solo speed!).
/// Leaves trunk 100% committed so a newly arriving 2nd user can seamlessly enter `stepBatchMulti` on the next tick.
fn stepSoloMtp(st: *ServerState, req_alloc: std.mem.Allocator, job: *BatchJob) bool {
    if (isClientDisconnected(job.fd)) {
        job.disconnected = true;
        job.stopped = true;
        return true;
    }
    const pos0 = st.model.pos;
    st.model.setCandDelta(jobCandDelta(job.s_cfg));
    job.mtp_drafted += 1;
    const vr = st.model.stepVerifyAndDraftN(job.cur_tok, job.mtp_cur_draft, 1) catch {
        job.mtp_valid = false;
        job.mtp_draft_ready = false;
        job.disconnected = true;
        job.stopped = true;
        return true;
    };

    var accepted = false;
    var tok1: u32 = 0;
    var tok2: u32 = 0;
    if (job.s_cfg.isGreedy()) {
        tok1 = vr.next_toks[0];
        if (tok1 == job.mtp_cur_draft) {
            accepted = true;
            tok2 = vr.next_toks[1];
        }
    } else {
        const p0 = buildDistFromModel(&st.model, 0, false, job.s_cfg, null);
        const p_d = p0.probOf(job.mtp_cur_draft);
        const q_d = job.mtp_q_dist.probOf(job.mtp_cur_draft);
        if (q_d > 0.0 and (p_d >= q_d or job.rng.random().float(f32) * q_d < p_d)) {
            accepted = true;
            tok1 = job.mtp_cur_draft;
            const p1 = buildDistFromModel(&st.model, 1, false, job.s_cfg, null);
            tok2 = p1.sample(&job.rng);
        } else {
            accepted = false;
            tok1 = sampler.sampleResidual(&p0, &job.mtp_q_dist, &job.rng);
        }
    }

    if (accepted) {
        job.mtp_accepted += 1;
        st.model.commitFastAccept(pos0, 2);
        if (job.allow_cache) {
            job.all_tokens.append(req_alloc, job.cur_tok) catch {};
            job.all_tokens.append(req_alloc, tok1) catch {};
        }
        job.emitOneToken(req_alloc, &st.tok, tok1);
        if (!job.stopped and job.completion_tokens < job.max_tokens) {
            job.emitOneToken(req_alloc, &st.tok, tok2);
        }
        job.cur_tok = tok2;

        if (!job.stopped and job.completion_tokens < job.max_tokens and st.model.pos + 4 < st.model.max_ctx) {
            if (job.s_cfg.isGreedy()) {
                st.model.mtp_pos = pos0 + 2;
                job.mtp_cur_draft = vr.spec_next_draft;
            } else if (tok2 == vr.next_toks[1]) {
                st.model.mtp_pos = pos0 + 2;
                job.mtp_q_dist = buildDistFromModel(&st.model, 4, false, job.s_cfg, null);
                job.mtp_cur_draft = job.mtp_q_dist.sample(&job.rng);
            } else {
                var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
                st.model.mtp_pos = pos0;
                st.model.mtpDraftChain(&.{ tok1, tok2 }, 1, &draft_arr) catch {
                    job.mtp_valid = false;
                    job.mtp_draft_ready = false;
                    return false;
                };
                st.model.mtp_pos = pos0 + 2;
                job.mtp_q_dist = buildDistFromModel(&st.model, 0, false, job.s_cfg, null);
                job.mtp_cur_draft = job.mtp_q_dist.sample(&job.rng);
            }
            return false;
        } else {
            st.model.mtp_pos = pos0 + 1;
            st.model.saveMtpInToTail(1);
            return true;
        }
    } else {
        st.model.mtp_pos = pos0;
        if (job.allow_cache) {
            job.all_tokens.append(req_alloc, job.cur_tok) catch {};
        }
        job.emitOneToken(req_alloc, &st.tok, tok1);
        job.cur_tok = tok1;

        if (!job.stopped and job.completion_tokens < job.max_tokens and st.model.pos + 4 < st.model.max_ctx) {
            var draft_arr: [qwen4.MAX_BATCH]u32 = undefined;
            st.model.mtpCommitAndDraft(pos0, 2, 1, &.{tok1}, 1, &draft_arr) catch {
                job.mtp_valid = false;
                job.mtp_draft_ready = false;
                return true;
            };
            st.model.mtp_pos = pos0 + 1;
            if (job.s_cfg.isGreedy()) {
                job.mtp_cur_draft = draft_arr[0];
            } else {
                job.mtp_q_dist = buildDistFromModel(&st.model, 0, false, job.s_cfg, null);
                job.mtp_cur_draft = job.mtp_q_dist.sample(&job.rng);
            }
            return false;
        } else {
            st.model.commitSpec(pos0, 2, 1) catch {};
            st.model.saveMtpInToTail(0);
            return true;
        }
    }
}

const PendingConn = struct {
    fd: c_int,
    accepted_ns: u64,
    buf: std.ArrayList(u8) = .empty,
    header_end: ?usize = null,
    meta: ParsedHeaders = .{},
    ready_req: ?HttpRequest = null,
    ready_route: ?GenRoute = null,

    fn deinit(self: *PendingConn, allocator: std.mem.Allocator, close_fd: bool) void {
        if (self.ready_req) |*r| {
            r.deinit(allocator);
            self.ready_req = null;
        }
        self.buf.deinit(allocator);
        if (close_fd and self.fd >= 0) {
            _ = c.close(self.fd);
            self.fd = -1;
        }
    }
};

fn setSocketNonBlock(fd: c_int, nonblock: bool) void {
    const flags = c.fcntl(fd, c.F_GETFL, @as(c_int, 0));
    if (flags < 0) return;
    const new_flags = if (nonblock) (flags | c.O_NONBLOCK) else (flags & ~c.O_NONBLOCK);
    _ = c.fcntl(fd, c.F_SETFL, new_flags);
}

/// Continuous micro-batching HTTP scheduler (`--max-batch-slots 2..8`):
/// - Non-blocking HTTP request admission so slow clients never stall active GPU batches and `/health` stays instant.
/// - Owner-scoped per-slot PrefixCache + host-RAM `KvArchive` with `--cache-ttl` auto-wipe & `scrubSlot` on handover.
/// - Chunked/interleaved prefill (`512`-tok chunks interleaved with 4 decode ticks) eliminating multi-second stream freezes.
/// - Dynamic solo-MTP when `num_active == 1` on slot 0 (`~335-360 tok/s`), seamlessly switching to `stepBatchMulti` for `B >= 2`.
fn runBatchedLoop(st: *ServerState, req_alloc: std.mem.Allocator, listen_fd: c_int) void {
    const max_slots: usize = @intCast(st.cfg.max_batch_slots);
    const MAX_PENDING: usize = 16;
    const DECODE_TICKS_PER_PREFILL: usize = 4;

    var active_jobs: [qwen4.MAX_SLOTS]?*BatchJob = .{null} ** qwen4.MAX_SLOTS;
    var active_mask: [qwen4.MAX_SLOTS]bool = [_]bool{false} ** qwen4.MAX_SLOTS;
    var num_active: usize = 0;

    var pending: [MAX_PENDING]?PendingConn = .{null} ** MAX_PENDING;
    var num_pending: usize = 0;
    var last_sweep_ns: u64 = nowNs();

    setSocketNonBlock(listen_fd, true);
    defer {
        for (0..MAX_PENDING) |pi| {
            if (pending[pi]) |*pc| {
                pc.deinit(req_alloc, true);
                pending[pi] = null;
            }
        }
        for (0..max_slots) |si| {
            if (active_jobs[si]) |job| {
                _ = c.close(job.fd);
                st.prefix_cache.clearVramSlot(job.slot, &st.model);
                job.deinit(req_alloc);
                req_alloc.destroy(job);
                active_jobs[si] = null;
            }
        }
    }

    while (!g_stop_requested.load(.acquire)) {
        if (g_reload_requested.swap(false, .acq_rel)) {
            if (st.auth.reloadFromFile(st.allocator, st.cfg.api_key, st.cfg.api_keys_file)) |n_keys| {
                const purged = st.prefix_cache.purgeRevoked(&st.model, &st.auth, active_mask[0..max_slots]);
                std.debug.print("  [auth-reload] reloaded {d} API key(s); purged {d} revoked slot/archive(s)\n", .{ n_keys, purged });
            } else |err| {
                std.debug.print("  [auth-reload] failed ({s}); keeping previous API key set\n", .{@errorName(err)});
            }
        }
        const now = nowNs();
        if (now >= last_sweep_ns + std.time.ns_per_s) {
            last_sweep_ns = now;
            if (st.cfg.cache_ttl_sec > 0) {
                _ = st.prefix_cache.sweepExpired(&st.model, active_mask[0..max_slots], now, st.cfg.cache_ttl_sec);
            }
            if (num_active == 0 and st.model.hasElasticHotCache()) {
                _ = st.model.rebalanceHotExperts(now);
            }
        }

        // 1. Poll listen_fd + pending reading sockets (block up to 1s when completely idle, 0ms when GPU work is active)
        var pfds: [1 + MAX_PENDING]c.struct_pollfd = undefined;
        var pfd_map: [1 + MAX_PENDING]usize = undefined;
        var n_pfds: usize = 0;
        if (num_pending < MAX_PENDING) {
            pfds[n_pfds] = .{ .fd = listen_fd, .events = c.POLLIN, .revents = 0 };
            pfd_map[n_pfds] = MAX_PENDING; // sentinel for listen_fd
            n_pfds += 1;
        }
        for (0..MAX_PENDING) |pi| {
            if (pending[pi]) |pc| {
                if (pc.ready_req == null) {
                    pfds[n_pfds] = .{ .fd = pc.fd, .events = c.POLLIN, .revents = 0 };
                    pfd_map[n_pfds] = pi;
                    n_pfds += 1;
                }
            }
        }

        const has_ready_pending = blk: {
            for (pending) |p_opt| {
                if (p_opt) |pc| {
                    if (pc.ready_req != null) break :blk true;
                }
            }
            break :blk false;
        };
        const poll_timeout: c_int = if (num_active == 0 and !has_ready_pending)
            (if (st.cfg.cache_ttl_sec > 0 or st.model.hasElasticHotCache() or num_pending > 0) 1000 else 1000)
        else
            0;

        if (n_pfds > 0) {
            const pr = c.poll(&pfds, @intCast(n_pfds), poll_timeout);
            if (pr > 0) {
                for (0..n_pfds) |idx| {
                    if (pfds[idx].revents == 0) continue;
                    const slot_idx = pfd_map[idx];
                    if (slot_idx == MAX_PENDING) {
                        // Accept all queued connections into pending slots
                        while (num_pending < MAX_PENDING) {
                            var cli_addr: c.struct_sockaddr_in = undefined;
                            var cli_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
                            const client_fd = c.accept(listen_fd, @ptrCast(&cli_addr), &cli_len);
                            if (client_fd < 0) break;
                            configureClientSocket(client_fd, st.cfg.io_timeout_sec);
                            setSocketNonBlock(client_fd, true);
                            for (0..MAX_PENDING) |pi| {
                                if (pending[pi] == null) {
                                    pending[pi] = .{ .fd = client_fd, .accepted_ns = nowNs() };
                                    num_pending += 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Non-blocking incremental HTTP read on all pending connections
        const timeout_ns: u64 = @as(u64, @max(st.cfg.io_timeout_sec, 1)) * std.time.ns_per_s;
        var tmp: [16384]u8 = undefined;
        defer std.crypto.secureZero(u8, &tmp);
        for (0..MAX_PENDING) |pi| {
            if (pending[pi] == null) continue;
            var pc = &pending[pi].?;
            if (pc.ready_req != null) continue;

            if (nowNs() >= pc.accepted_ns +| timeout_ns) {
                pc.deinit(req_alloc, true);
                pending[pi] = null;
                num_pending -= 1;
                continue;
            }

            var drop_conn = false;
            var too_large = false;
            while (true) {
                const n = c.read(pc.fd, &tmp, tmp.len);
                if (n > 0) {
                    pc.buf.appendSlice(req_alloc, tmp[0..@intCast(n)]) catch {
                        drop_conn = true;
                        break;
                    };
                    if (pc.buf.items.len > st.cfg.max_body_bytes + 65536) {
                        too_large = true;
                        break;
                    }
                    if (pc.header_end == null) {
                        if (std.mem.indexOf(u8, pc.buf.items, "\r\n\r\n")) |pos| {
                            const h_end = pos + 4;
                            const hdr_bytes = pc.buf.items[0..pos];
                            const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
                            pc.meta = parseHeaderMeta(hdr_bytes, first_crlf) catch {
                                drop_conn = true;
                                break;
                            };
                            if (!pc.meta.is_chunked and (pc.meta.content_len orelse 0) > st.cfg.max_body_bytes) {
                                too_large = true;
                                break;
                            }
                            pc.header_end = h_end;
                        }
                    }
                    if (pc.header_end) |h_end| {
                        const complete = if (pc.meta.is_chunked)
                            (std.mem.indexOf(u8, pc.buf.items[h_end..], "\r\n0\r\n\r\n") != null or
                                std.mem.startsWith(u8, pc.buf.items[h_end..], "0\r\n\r\n"))
                        else
                            (pc.buf.items.len >= h_end + (pc.meta.content_len orelse 0));
                        if (complete) {
                            const req = parseCompleteHttpRequest(req_alloc, pc.buf.items, h_end, pc.meta) catch {
                                drop_conn = true;
                                break;
                            };
                            pc.buf.clearAndFree(req_alloc);
                            // Switch back to blocking mode for response writes (bounded by SO_SNDTIMEO)
                            setSocketNonBlock(pc.fd, false);
                            if (handleNonGenRoute(st, req_alloc, pc.fd, &req)) |route| {
                                pc.ready_req = req;
                                pc.ready_route = route;
                            } else {
                                var r_mut = req;
                                r_mut.deinit(req_alloc);
                                drop_conn = true;
                            }
                            break;
                        }
                    }
                } else if (n == 0) {
                    drop_conn = true;
                    break;
                } else {
                    const err_v = std.c._errno().*;
                    if (err_v == @intFromEnum(std.posix.E.AGAIN) or err_v == @intFromEnum(std.posix.E.INTR)) {
                        break;
                    }
                    drop_conn = true;
                    break;
                }
            }
            if (too_large) {
                setSocketNonBlock(pc.fd, false);
                sendJsonError(pc.fd, req_alloc, "413 Payload Too Large", "Request body exceeds limit", st.cfg.cors_origin);
                drop_conn = true;
            }
            if (drop_conn) {
                pc.deinit(req_alloc, true);
                pending[pi] = null;
                num_pending -= 1;
            }
        }

        // 3. Admit ready generation requests into free VRAM slots (oldest first)
        while (num_active < max_slots) {
            var chosen_pi: ?usize = null;
            var oldest_ns: u64 = std.math.maxInt(u64);
            for (0..MAX_PENDING) |pi| {
                if (pending[pi]) |pc| {
                    if (pc.ready_req != null and pc.accepted_ns < oldest_ns) {
                        oldest_ns = pc.accepted_ns;
                        chosen_pi = pi;
                    }
                }
            }
            const pi = chosen_pi orelse break;
            var pc = pending[pi].?;
            pending[pi] = null;
            num_pending -= 1;

            const req = pc.ready_req.?;
            pc.ready_req = null;
            const route = pc.ready_route.?;
            const client_fd = pc.fd;
            pc.fd = -1;
            pc.deinit(req_alloc, false);

            // Free method, path, and auth_token immediately (ZeroingAllocator wipes auth_token); transfer body ownership
            req_alloc.free(req.method);
            req_alloc.free(req.path);
            if (req.auth_token) |tok| {
                std.crypto.secureZero(u8, tok);
                req_alloc.free(tok);
            }

            if (admitBatchJob(st, req_alloc, client_fd, req.body, route.mode, route.owner, active_mask[0..max_slots], num_active == 0)) |job| {
                active_jobs[job.slot] = job;
                active_mask[job.slot] = true;
                num_active += 1;
            }
        }

        if (num_active == 0) continue;

        // 4. Advance ONE chunk (`<= 512` tokens) of the `.prefilling` job with fewest remaining tokens
        //    (shortest-remaining-prefill-first so small prompts never queue behind a 64K prompt!)
        var prefill_idx: ?usize = null;
        var min_prefill_rem: usize = std.math.maxInt(usize);
        for (0..max_slots) |si| {
            if (active_jobs[si]) |job| {
                if (job.phase == .prefilling) {
                    const rem = if (job.prompt_tokens > job.prefill_off) (job.prompt_tokens - job.prefill_off) else 0;
                    if (rem < min_prefill_rem) {
                        min_prefill_rem = rem;
                        prefill_idx = si;
                    }
                }
            }
        }
        if (prefill_idx) |pi| {
            const job = active_jobs[pi].?;
            if (stepJobPrefillChunk(st, req_alloc, job)) {
                finishBatchJob(st, req_alloc, job);
                active_jobs[pi] = null;
                active_mask[pi] = false;
                num_active -= 1;
            }
        }

        if (num_active == 0) continue;

        // 5. Decode active `.decoding` jobs:
        //    - Dynamic solo-MTP when `num_active == 1` on slot 0 with valid MTP draft (`~335-360 tok/s`)!
        //    - Otherwise `stepBatchMulti()` (up to 4 ticks per prefill chunk when another job is prefilling).
        if (num_active == 1) {
            if (active_jobs[0]) |job| {
                if (job.phase == .decoding and job.mtp_draft_ready and st.model.pos + 4 < st.model.max_ctx) {
                    if (stepSoloMtp(st, req_alloc, job)) {
                        finishBatchJob(st, req_alloc, job);
                        active_jobs[0] = null;
                        active_mask[0] = false;
                        num_active -= 1;
                    }
                    continue;
                }
            }
        }

        const has_prefilling = blk: {
            for (0..max_slots) |si| {
                if (active_jobs[si]) |j| {
                    if (j.phase == .prefilling) break :blk true;
                }
            }
            break :blk false;
        };
        const ticks: usize = if (has_prefilling) DECODE_TICKS_PER_PREFILL else 1;

        var tick: usize = 0;
        while (tick < ticks) : (tick += 1) {
            var batch_slots: [qwen4.MAX_SLOTS]u32 = undefined;
            var batch_toks: [qwen4.MAX_SLOTS]u32 = undefined;
            var batch_jobs: [qwen4.MAX_SLOTS]*BatchJob = undefined;
            var B: usize = 0;
            var max_cd: f32 = 0.0;
            for (0..max_slots) |si| {
                if (active_jobs[si]) |job| {
                    if (job.phase != .decoding) continue;
                    if (isClientDisconnected(job.fd)) {
                        job.disconnected = true;
                        job.stopped = true;
                        finishBatchJob(st, req_alloc, job);
                        active_jobs[si] = null;
                        active_mask[si] = false;
                        num_active -= 1;
                        continue;
                    }
                    // Transitioning slot 0 from solo-MTP to stepBatchMulti requires zero rollback:
                    // trunk is already committed; simply invalidate MTP draft for this overlapped turn.
                    if (job.slot == 0 and job.mtp_draft_ready) {
                        job.mtp_draft_ready = false;
                        job.mtp_valid = false;
                    }
                    batch_slots[B] = job.slot;
                    batch_toks[B] = job.cur_tok;
                    batch_jobs[B] = job;
                    const cd = jobCandDelta(job.s_cfg);
                    if (cd > max_cd) max_cd = cd;
                    B += 1;
                }
            }
            if (B == 0) break;

            st.model.setCandDelta(max_cd);
            const br = st.model.stepBatchMulti(batch_slots[0..B], batch_toks[0..B]) catch |err| {
                std.debug.print("[batch] stepBatchMulti error ({s}); aborting {d} active jobs\n", .{ @errorName(err), B });
                for (0..B) |bi| {
                    const job = batch_jobs[bi];
                    const sl = job.slot;
                    job.disconnected = true;
                    job.stopped = true;
                    finishBatchJob(st, req_alloc, job);
                    active_jobs[sl] = null;
                    active_mask[sl] = false;
                    num_active -= 1;
                }
                break;
            };

            for (0..B) |bi| {
                const job = batch_jobs[bi];
                if (job.allow_cache) {
                    job.all_tokens.append(req_alloc, job.cur_tok) catch {};
                }
                const next_tok: u32 = if (job.s_cfg.isGreedy())
                    br.next_toks[bi]
                else blk: {
                    const d = buildDistFromModel(&st.model, bi, false, job.s_cfg, &job.seen_counts);
                    break :blk d.sample(&job.rng);
                };
                job.emitOneToken(req_alloc, &st.tok, next_tok);
                job.cur_tok = next_tok;

                if (job.stopped or job.completion_tokens >= job.max_tokens or st.model.slot_pos[job.slot] + 4 >= st.model.max_ctx) {
                    const sl = job.slot;
                    finishBatchJob(st, req_alloc, job);
                    active_jobs[sl] = null;
                    active_mask[sl] = false;
                    num_active -= 1;
                }
            }
        }
    }
}

fn isInklingModelDir(allocator: std.mem.Allocator, model_dir: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const cfg_path = std.fmt.bufPrint(&path_buf, "{s}/config.json", .{model_dir}) catch return false;
    const path_z = allocator.dupeZ(u8, cfg_path) catch return false;
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, c.O_RDONLY);
    if (fd < 0) return false;
    defer _ = c.close(fd);
    var head: [4096]u8 = undefined;
    const n = c.read(fd, &head, head.len);
    if (n <= 0) return false;
    return std.mem.indexOf(u8, head[0..@intCast(n)], "\"inkling2_loop\"") != null;
}

pub fn runServer(allocator: std.mem.Allocator, cfg_in: ServeConfig) !void {
    if (isInklingModelDir(allocator, cfg_in.model_dir)) {
        return inkling_server.runInklingServer(allocator, cfg_in);
    }
    var cfg = cfg_in;
    if (cfg.max_batch_slots < 1) cfg.max_batch_slots = 1;
    if (cfg.max_batch_slots > qwen4.MAX_SLOTS) cfg.max_batch_slots = qwen4.MAX_SLOTS;
    if (cfg.max_kv_archives > PrefixCache.MAX_ARCHIVES_CAP) cfg.max_kv_archives = PrefixCache.MAX_ARCHIVES_CAP;

    var auth = try AuthStore.init(allocator, cfg.api_key, cfg.api_keys_file);
    errdefer auth.deinit(allocator);
    if (auth.require_auth) cfg.per_user_cache = true;
    // In multi-slot mode without explicit --per-user-cache, keep prefix cache enabled ONLY when owner-scoped
    // or explicitly single-tenant; to stay safe by default on multi-slot servers, require --per-user-cache
    // (or --api-key/--api-keys-file) for cross-turn caching across multiple slots!
    if (cfg.max_batch_slots > 1 and !cfg.per_user_cache) cfg.enable_prefix_cache = false;

    installSignalHandlers();

    const t0 = nowNs();
    var ctx = try vk_ctx.VkCtx.initOpts(cfg.gpu_pci_bus);
    errdefer ctx.deinit();

    var tok = try tok_mod.Tokenizer.initFromDir(allocator, cfg.model_dir);
    errdefer tok.deinit();

    var model = try qwen4.Qwen4Model.initOptsSlots(allocator, &ctx, cfg.model_dir, cfg.max_ctx, cfg.use_mtp, cfg.kv_q8, cfg.max_batch_slots);
    errdefer model.deinit();

    var ane_lib: ?ane_ctx.AneLib = null;
    var ane_bank: ?qwen4_ane.AneSharedExpertBank = null;
    if (cfg.anec_dir) |adir| {
        if (ane_ctx.AneLib.open()) |lib| {
            ane_lib = lib;
            if (qwen4_ane.AneSharedExpertBank.init(allocator, &ane_lib.?, adir)) |bank| {
                ane_bank = bank;
            } else |err| {
                std.debug.print("Warning: Dual-ANE bank load failed ({s}); continuing GPU-only\n", .{@errorName(err)});
            }
        } else |_| {
            std.debug.print("Warning: libane.so not found; continuing GPU-only\n", .{});
        }
    }

    const digest = computeModelDigest(allocator, cfg.model_dir);

    var state = ServerState{
        .allocator = allocator,
        .cfg = cfg,
        .auth = auth,
        .ctx = ctx,
        .model = model,
        .tok = tok,
        .ane_lib = ane_lib,
        .ane_bank = ane_bank,
        .prefix_cache = PrefixCache.init(allocator, cfg.max_batch_slots, if (cfg.enable_prefix_cache) cfg.max_kv_archives else 0),
        .lookup_idx = try prompt_lookup.PromptLookupIndex.init(allocator),
        .started_at = unixSec(),
        .model_digest = digest,
    };
    defer state.deinit();
    state.model.startPleBackgroundWarmup();

    var pci_buf: [32]u8 = undefined;
    const load_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    std.debug.print("nanovk server ready in {d:.2} s (gpu={s} pci={s}, model={s}, max_ctx={d}, kv={s}, slots={d}, mtp={}, dual_ane={}, gdn_z={})\n", .{
        load_s,
        state.ctx.info.nameSlice(),
        state.ctx.info.formatPciBus(&pci_buf),
        cfg.model_name,
        cfg.max_ctx,
        if (state.model.kv_q8) "Q8_0" else "BF16",
        cfg.max_batch_slots,
        state.model.mtp != null,
        state.ane_bank != null,
        if (state.ane_bank) |b| b.has_gdn_z else false,
    });

    const listen_fd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var one: c_int = 1;
    _ = c.setsockopt(listen_fd, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));

    var addr = std.mem.zeroes(c.struct_sockaddr_in);
    addr.sin_family = c.AF_INET;
    addr.sin_port = c.htons(cfg.port);
    const host_z = try allocator.dupeZ(u8, cfg.host);
    defer allocator.free(host_z);
    if (c.inet_pton(c.AF_INET, host_z.ptr, &addr.sin_addr) != 1) {
        std.debug.print("Invalid bind host IPv4 address: '{s}'\n", .{cfg.host});
        return error.InvalidBindHost;
    }

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) < 0) {
        return error.BindFailed;
    }
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    std.debug.print("Listening on http://{s}:{d} (OpenAI /v1 + Ollama /api, max_batch_slots={d}, prefix_cache={}, per_user_cache={}, auth={}, cache_ttl={d}s, kv_archives={d}, io_timeout={d}s, cors={s})\n", .{
        cfg.host,
        cfg.port,
        cfg.max_batch_slots,
        cfg.enable_prefix_cache,
        cfg.per_user_cache,
        state.auth.require_auth,
        cfg.cache_ttl_sec,
        if (cfg.enable_prefix_cache) cfg.max_kv_archives else 0,
        cfg.io_timeout_sec,
        cfg.cors_origin orelse "none",
    });

    var zalloc_state = ZeroingAllocator{ .child = allocator };
    const req_alloc = zalloc_state.allocator();

    if (cfg.max_batch_slots > 1) {
        runBatchedLoop(&state, req_alloc, listen_fd);
        return;
    }

    var active_none = [_]bool{false};
    while (!g_stop_requested.load(.acquire)) {
        if (g_reload_requested.swap(false, .acq_rel)) {
            if (state.auth.reloadFromFile(state.allocator, cfg.api_key, cfg.api_keys_file)) |n_keys| {
                const purged = state.prefix_cache.purgeRevoked(&state.model, &state.auth, &active_none);
                std.debug.print("  [auth-reload] reloaded {d} API key(s); purged {d} revoked slot/archive(s)\n", .{ n_keys, purged });
            } else |err| {
                std.debug.print("  [auth-reload] failed ({s}); keeping previous API key set\n", .{@errorName(err)});
            }
        }
        var pfd = c.struct_pollfd{
            .fd = listen_fd,
            .events = c.POLLIN,
            .revents = 0,
        };
        const pr = c.poll(&pfd, 1, 1000);
        if (pr == 0) {
            const now = nowNs();
            if (cfg.cache_ttl_sec > 0) {
                _ = state.prefix_cache.sweepExpired(&state.model, &active_none, now, cfg.cache_ttl_sec);
            }
            if (state.model.hasElasticHotCache()) {
                _ = state.model.rebalanceHotExperts(now);
            }
            continue;
        }
        if (pr < 0 or (pfd.revents & c.POLLIN) == 0) continue;

        var cli_addr: c.struct_sockaddr_in = undefined;
        var cli_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
        const client_fd = c.accept(listen_fd, @ptrCast(&cli_addr), &cli_len);
        if (client_fd < 0) continue;
        defer _ = c.close(client_fd);

        configureClientSocket(client_fd, cfg.io_timeout_sec);

        var req = readHttpRequest(req_alloc, client_fd, cfg.max_body_bytes) catch |err| {
            if (err == error.RequestTooLarge) {
                sendJsonError(client_fd, req_alloc, "413 Payload Too Large", "Request body exceeds limit", cfg.cors_origin);
            }
            continue;
        };
        defer req.deinit(req_alloc);

        if (handleNonGenRoute(&state, req_alloc, client_fd, &req)) |route| {
            handleChatCompletions(&state, req_alloc, client_fd, req.body, route.mode, route.owner);
        }
    }
}

test "cleanJsonContent unwraps fences and prose" {
    try std.testing.expectEqualStrings("{\"luokka\":\"NORMAALI\"}", cleanJsonContent("  {\"luokka\":\"NORMAALI\"}\n"));
    try std.testing.expectEqualStrings("{\"luokka\":\"KYLLA\"}", cleanJsonContent("```json\n{\"luokka\":\"KYLLA\"}\n```"));
    try std.testing.expectEqualStrings("{\"a\":1}", cleanJsonContent("Vastaus:\n{\"a\":1}\nKiitos."));
    try std.testing.expectEqualStrings("[1, 2]", cleanJsonContent("```\n[1, 2]\n```"));
}

test "formatIso8601Utc epoch and known timestamp" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", formatIso8601Utc(0, &buf));
    try std.testing.expectEqualStrings("2026-12-07T11:45:00Z", formatIso8601Utc(1796643900, &buf));
}

test "ServeConfig defaults are safe for local deployment" {
    const cfg = ServeConfig{ .model_dir = "/tmp/model" };
    try std.testing.expectEqualStrings("127.0.0.1", cfg.host);
    try std.testing.expect(cfg.cors_origin == null);
    try std.testing.expectEqual(@as(u32, 30), cfg.io_timeout_sec);
    try std.testing.expectEqual(@as(u32, 1), cfg.max_batch_slots);
}

test "jobCandDelta quantizes sampling delta cleanly" {
    try std.testing.expectEqual(@as(f32, 0.0), jobCandDelta(.{ .temperature = 0.0 }));
    try std.testing.expectEqual(@as(f32, 14.0), jobCandDelta(.{ .temperature = 0.6 }));
    try std.testing.expectEqual(@as(f32, 14.0), jobCandDelta(.{ .temperature = 1.0 }));
    try std.testing.expectEqual(@as(f32, 21.0), jobCandDelta(.{ .temperature = 1.5 }));
    try std.testing.expectEqual(@as(f32, 0.0), jobCandDelta(.{ .temperature = 0.6, .repetition_penalty = 1.1 }));
}

test "ZeroingAllocator wipes memory on free" {
    var backing: [256]u8 = @splat(0xAA);
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    var za = ZeroingAllocator{ .child = fba.allocator() };
    const a = za.allocator();
    const secret = try a.dupe(u8, "sensitive-patient-token");
    a.free(secret);
    for (backing[0.."sensitive-patient-token".len]) |b| {
        try std.testing.expectEqual(@as(u8, 0), b);
    }
}

comptime {
    _ = inkling_chat;
}

test "readHttpRequest preserves method and path across split-packet body realloc" {
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.socketpair(c.AF_UNIX, c.SOCK_STREAM, 0, &fds));
    defer {
        _ = c.close(fds[0]);
        _ = c.close(fds[1]);
    }
    var za = ZeroingAllocator{ .child = std.testing.allocator };
    const a = za.allocator();

    // Write headers first, then a larger body that forces ArrayList reallocation under ZeroingAllocator
    var body_buf: [2048]u8 = undefined;
    @memset(&body_buf, 'x');
    var hdr_buf: [256]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {d}\r\n\r\n", .{body_buf.len});
    try writeAll(fds[1], hdr);
    try writeAll(fds[1], &body_buf);
    _ = c.shutdown(fds[1], c.SHUT_WR);

    var req = try readHttpRequest(a, fds[0], 65536);
    defer req.deinit(a);
    try std.testing.expectEqualStrings("POST", req.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", req.path);
    try std.testing.expectEqual(body_buf.len, req.body.len);
    try std.testing.expect(req.auth_token == null);
}

test "AuthStore scopes per-user owners and enforces bearer auth" {
    const a = std.testing.allocator;

    // 1. Optional auth + per-user cache isolation
    var open_auth = try AuthStore.init(a, null, null);
    defer open_auth.deinit(a);
    try std.testing.expect(!open_auth.require_auth);

    const anon = open_auth.authenticate(null, true);
    try std.testing.expect(anon.authorized);
    try std.testing.expect(anon.owner == null);
    try std.testing.expect(!ownerEql(anon.owner, anon.owner));

    const user_a = open_auth.authenticate("user-alpha-key", true);
    const user_b = open_auth.authenticate("user-beta-key", true);
    const user_a_again = open_auth.authenticate("user-alpha-key", true);
    try std.testing.expect(user_a.authorized and user_b.authorized);
    try std.testing.expect(ownerEql(user_a.owner, user_a_again.owner));
    try std.testing.expect(!ownerEql(user_a.owner, user_b.owner));
    try std.testing.expect(!ownerEql(user_a.owner, null));

    // 2. Strict auth (--api-key) rejects missing/wrong keys
    var strict_auth = try AuthStore.init(a, "secret-token-42", null);
    defer strict_auth.deinit(a);
    try std.testing.expect(strict_auth.require_auth);
    try std.testing.expect(!strict_auth.authenticate(null, true).authorized);
    try std.testing.expect(!strict_auth.authenticate("wrong-token", true).authorized);
    const ok = strict_auth.authenticate("secret-token-42", true);
    try std.testing.expect(ok.authorized and ok.owner != null);
}

test "extractHeaderToken parses Authorization Bearer and X-Api-Key" {
    const h1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer tok-abc-123\r\nContent-Length: 2";
    const c1 = std.mem.indexOf(u8, h1, "\r\n").?;
    try std.testing.expectEqualStrings("tok-abc-123", extractHeaderToken(h1, c1).?);

    const h2 = "POST /v1/chat/completions HTTP/1.1\r\nx-api-key: key-xyz\r\nContent-Length: 2";
    const c2 = std.mem.indexOf(u8, h2, "\r\n").?;
    try std.testing.expectEqualStrings("key-xyz", extractHeaderToken(h2, c2).?);

    const h3 = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2";
    const c3 = std.mem.indexOf(u8, h3, "\r\n").?;
    try std.testing.expect(extractHeaderToken(h3, c3) == null);
}

test "PrefixCache pickTargetFreeSlot prefers unowned slots then slot0 when idle then LRU" {
    var pc = PrefixCache.init(std.testing.allocator, 4, 8);
    var active = [_]bool{ false, false, false, false };
    const owner_a: OwnerId = [_]u8{1} ** 32;
    const owner_b: OwnerId = [_]u8{9} ** 32;

    // All empty + prefer_slot0 -> slot 0
    try std.testing.expectEqual(@as(?u32, 0), pc.pickTargetFreeSlot(&active, owner_a, true));

    // Slot 0 owned by user A: same owner reuses slot 0 for solo-MTP; different owner gets unowned slot 1
    pc.vram_slots[0].owner = owner_a;
    pc.vram_slots[0].last_used = 10;
    try std.testing.expectEqual(@as(?u32, 0), pc.pickTargetFreeSlot(&active, owner_a, true));
    try std.testing.expectEqual(@as(?u32, 1), pc.pickTargetFreeSlot(&active, owner_b, true));

    // All slots owned -> prefer_slot0=true picks slot 0; prefer_slot0=false picks LRU (slot 2)
    pc.vram_slots[1].owner = [_]u8{2} ** 32;
    pc.vram_slots[1].last_used = 20;
    pc.vram_slots[2].owner = [_]u8{3} ** 32;
    pc.vram_slots[2].last_used = 5;
    pc.vram_slots[3].owner = [_]u8{4} ** 32;
    pc.vram_slots[3].last_used = 30;
    try std.testing.expectEqual(@as(?u32, 0), pc.pickTargetFreeSlot(&active, owner_b, true));
    try std.testing.expectEqual(@as(?u32, 2), pc.pickTargetFreeSlot(&active, owner_b, false));

    // If slot 2 is active, LRU idle is slot 0
    active[2] = true;
    try std.testing.expectEqual(@as(?u32, 0), pc.pickTargetFreeSlot(&active, owner_b, false));
}
