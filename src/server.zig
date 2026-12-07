const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const ane_ctx = @import("backend/ane_ctx.zig");
const qwen4 = @import("models/qwen4.zig");
const qwen4_ane = @import("models/qwen4_ane.zig");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");
const sampler = @import("sampler.zig");
const prompt_lookup = @import("prompt_lookup.zig");

const c = @cImport({
    @cInclude("arpa/inet.h");
    @cInclude("errno.h");
    @cInclude("netinet/in.h");
    @cInclude("netinet/tcp.h");
    @cInclude("signal.h");
    @cInclude("sys/socket.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

pub const ServeConfig = struct {
    model_dir: []const u8,
    anec_dir: ?[]const u8 = null,
    host: []const u8 = "0.0.0.0",
    port: u16 = 8098,
    max_ctx: u32 = 32768,
    default_temp: f32 = 0.6,
    default_top_p: f32 = 0.95,
    default_top_k: u32 = 20,
    default_max_tokens: u32 = 8192,
    use_mtp: bool = true,
    kv_q8: bool = false,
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

fn sendHttpResponse(fd: c_int, status: []const u8, content_type: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\n" ++
            "Content-Type: {s}\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: *\r\n" ++
            "Access-Control-Allow-Headers: *\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status, content_type, body.len },
    ) catch return;
    writeAll(fd, hdr) catch return;
    if (body.len > 0) writeAll(fd, body) catch return;
}

fn sendJsonError(fd: c_int, allocator: std.mem.Allocator, status: []const u8, msg: []const u8) void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    buf.appendSlice(allocator, "{\"error\":{\"message\":") catch return;
    chat_mod.appendJsonString(&buf, allocator, msg) catch return;
    buf.appendSlice(allocator, ",\"type\":\"invalid_request_error\"}}") catch return;
    sendHttpResponse(fd, status, "application/json", buf.items);
}

fn sendSseHeaders(fd: c_int) !void {
    const hdr =
        "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "X-Accel-Buffering: no\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Methods: *\r\n" ++
        "Access-Control-Allow-Headers: *\r\n" ++
        "Connection: close\r\n\r\n";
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

fn readHttpRequest(allocator: std.mem.Allocator, fd: c_int) !HttpRequest {
    const MAX_REQ_BYTES: usize = 32 * 1024 * 1024;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    var tmp: [16384]u8 = undefined;
    var header_end: ?usize = null;
    while (header_end == null) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) return error.ConnectionClosed;
        try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
        if (buf.items.len > MAX_REQ_BYTES) return error.RequestTooLarge;
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |pos| {
            header_end = pos + 4;
        }
    }

    const h_end = header_end.?;
    const hdr_bytes = buf.items[0 .. h_end - 4];
    const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
    const req_line = hdr_bytes[0..first_crlf];

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = parts.next() orelse return error.MalformedRequest;
    const raw_target = parts.next() orelse return error.MalformedRequest;
    const q_pos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    const path_s = raw_target[0..q_pos];

    var content_len: ?usize = null;
    var is_chunked = false;
    if (first_crlf + 2 < hdr_bytes.len) {
        var lines = std.mem.splitSequence(u8, hdr_bytes[first_crlf + 2 ..], "\r\n");
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const k = std.mem.trim(u8, line[0..colon], " \t");
            const v = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(k, "content-length")) {
                content_len = std.fmt.parseInt(usize, v, 10) catch return error.BadContentLength;
            } else if (std.ascii.eqlIgnoreCase(k, "transfer-encoding")) {
                if (std.ascii.indexOfIgnoreCase(v, "chunked") != null) is_chunked = true;
            }
        }
    }

    if (is_chunked) {
        while (std.mem.indexOf(u8, buf.items[h_end..], "\r\n0\r\n\r\n") == null and
            !std.mem.startsWith(u8, buf.items[h_end..], "0\r\n\r\n"))
        {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) break;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
            if (buf.items.len > MAX_REQ_BYTES) return error.RequestTooLarge;
        }
        const decoded = try decodeChunked(allocator, buf.items[h_end..]);
        errdefer allocator.free(decoded);
        return HttpRequest{
            .method = try allocator.dupe(u8, method_s),
            .path = try allocator.dupe(u8, path_s),
            .body = decoded,
        };
    } else {
        const want = content_len orelse 0;
        if (want > MAX_REQ_BYTES) return error.RequestTooLarge;
        while (buf.items.len < h_end + want) {
            const n = c.read(fd, &tmp, tmp.len);
            if (n <= 0) return error.ConnectionClosed;
            try buf.appendSlice(allocator, tmp[0..@intCast(n)]);
        }
        return HttpRequest{
            .method = try allocator.dupe(u8, method_s),
            .path = try allocator.dupe(u8, path_s),
            .body = try allocator.dupe(u8, buf.items[h_end .. h_end + want]),
        };
    }
}

/// 3-slot live monotonic Prefix KV/GDN Checkpoint Cache + 2-slot Pinned-RAM Archived Full-KV Cache!
/// - Live slots share VRAM FullAttn/MTP KV (zero KV copy on monotonic turns):
///     [0] system+tools prefix; [1] previous prompt end; [2] previous full turn end.
/// - Archived sessions (up to 2, for >= 1024-token sessions) snapshot FullAttn+MTP KV into pinned host RAM
///   in ONE ~6-10 ms PCIe DMA batch before a non-matching request (e.g., OpenCode's ~490-tok title generator
///   or switching between OpenCode 13K and Pi 3K) resets live VRAM KV -> restores in ~12 ms instead of 24 s!
const PrefixCache = struct {
    const MAX_ARCHIVES: usize = 2;
    const MIN_ARCHIVE_TOKENS: usize = 1024;

    const ArchivedSession = struct {
        kv: qwen4.Qwen4Model.KvBackup,
        snaps: [2]?qwen4.Qwen4Model.PrefixSnapshot = .{ null, null }, // [0]=sys_end, [1]=deepest
        last_used: u64 = 0,

        fn deinit(self: *ArchivedSession, allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx) void {
            self.kv.deinit(ctx);
            for (&self.snaps) |*s| {
                if (s.*) |*sp| {
                    sp.deinit(allocator);
                    s.* = null;
                }
            }
        }
    };

    allocator: std.mem.Allocator,
    slots: [3]?qwen4.Qwen4Model.PrefixSnapshot = .{ null, null, null },
    archives: [MAX_ARCHIVES]?ArchivedSession = .{ null, null },
    use_tick: u64 = 0,

    fn init(allocator: std.mem.Allocator) PrefixCache {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *PrefixCache, ctx: *const vk_ctx.VkCtx) void {
        self.clearLiveSlots();
        for (&self.archives) |*a| {
            if (a.*) |*arch| {
                arch.deinit(self.allocator, ctx);
                a.* = null;
            }
        }
    }

    fn clearLiveSlots(self: *PrefixCache) void {
        for (&self.slots) |*s| {
            if (s.*) |*snap| {
                snap.deinit(self.allocator);
                s.* = null;
            }
        }
    }

    /// Archive the current live session (sys_end + deepest) into pinned host RAM before overwriting VRAM KV!
    fn archiveLiveSlots(self: *PrefixCache, model: *const qwen4.Qwen4Model, exclude_idx: ?usize) void {
        var deepest_idx: ?usize = null;
        var deepest_pos: u32 = 0;
        for (self.slots, 0..) |slot_opt, idx| {
            const sp = slot_opt orelse continue;
            if (sp.pos > deepest_pos) {
                deepest_pos = sp.pos;
                deepest_idx = idx;
            }
        }
        const di = deepest_idx orelse {
            self.clearLiveSlots();
            return;
        };
        if (deepest_pos < MIN_ARCHIVE_TOKENS) {
            self.clearLiveSlots();
            return;
        }

        // Choose archive slot (prefer empty, else LRU), skipping `exclude_idx` if switching from another archive
        var target_opt: ?usize = null;
        for (0..MAX_ARCHIVES) |ai| {
            if (exclude_idx != null and ai == exclude_idx.?) continue;
            if (self.archives[ai] == null) {
                target_opt = ai;
                break;
            }
        }
        if (target_opt == null) {
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (0..MAX_ARCHIVES) |ai| {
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
            self.clearLiveSlots();
            return;
        };

        const deepest = &self.slots[di].?;
        const t0 = nowNs();
        const kv = model.captureKvBackup(deepest.pos, deepest.mtp_pos) catch {
            self.clearLiveSlots();
            return;
        };
        const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

        if (self.archives[target]) |*old| {
            old.deinit(self.allocator, model.ctx);
            self.archives[target] = null;
        }
        self.use_tick += 1;
        var new_arch = ArchivedSession{
            .kv = kv,
            .last_used = self.use_tick,
        };
        // Keep sys_end (slots[0]) + deepest checkpoint sharing the exact same pinned KV backup!
        if (di != 0 and self.slots[0] != null) {
            new_arch.snaps[0] = self.slots[0];
            self.slots[0] = null;
        }
        new_arch.snaps[1] = self.slots[di];
        self.slots[di] = null;
        self.clearLiveSlots();
        self.archives[target] = new_arch;

        std.debug.print("  [kv-archive] saved slot {d}: {d} tok ({d:.1} MiB RAM) in {d:.1}ms\n", .{
            target,
            deepest_pos,
            @as(f64, @floatFromInt(kv.buf.size)) / (1024.0 * 1024.0),
            ms,
        });
    }

    /// Find longest cached prefix strictly shorter than `prompt` (so at least 1 token runs for fresh logits).
    /// Checks live VRAM slots first, then pinned-RAM archived sessions; preserves >=1024-tok live sessions before reset!
    fn restoreLongestPrefix(self: *PrefixCache, model: *qwen4.Qwen4Model, prompt: []const u32) usize {
        var best_live_idx: ?usize = null;
        var best_live_len: usize = 0;
        for (self.slots, 0..) |slot_opt, idx| {
            const snap = slot_opt orelse continue;
            if (snap.tokens.len == 0 or snap.tokens.len >= prompt.len) continue;
            if (snap.tokens.len > best_live_len and std.mem.eql(u32, snap.tokens, prompt[0..snap.tokens.len])) {
                best_live_len = snap.tokens.len;
                best_live_idx = idx;
            }
        }

        var best_arch_idx: ?usize = null;
        var best_arch_si: usize = 0;
        var best_arch_len: usize = 0;
        for (self.archives, 0..) |arch_opt, ai| {
            const arch = arch_opt orelse continue;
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

        // 1. Live VRAM hit (zero KV copy!)
        if (best_live_idx) |bi| {
            if (best_live_len >= best_arch_len) {
                const snap = &self.slots[bi].?;
                model.restorePrefixSnapshot(snap);
                const restored_pos = snap.pos;
                for (&self.slots) |*s| {
                    if (s.*) |*sp| {
                        if (sp.pos > restored_pos) {
                            sp.deinit(self.allocator);
                            s.* = null;
                        }
                    }
                }
                return best_live_len;
            }
        }

        // 2. Archived pinned-RAM hit (restore FullAttn+MTP KV + GDN in ~12 ms!)
        if (best_arch_idx) |ai| {
            self.archiveLiveSlots(model, ai);
            var arch = self.archives[ai].?;
            self.archives[ai] = null;

            const matched = &arch.snaps[best_arch_si].?;
            const restored_pos = matched.pos;
            const restored_len = matched.tokens.len;
            const t0 = nowNs();
            model.restoreKvBackup(&arch.kv, matched.pos, matched.mtp_pos) catch {
                arch.deinit(self.allocator, model.ctx);
                model.resetCache();
                return 0;
            };
            model.restorePrefixSnapshot(matched);
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

            // Promote valid archived checkpoints (pos <= restored_pos) back into live slots
            if (arch.snaps[0]) |sp0| {
                if (sp0.pos <= restored_pos) {
                    self.slots[0] = sp0;
                    arch.snaps[0] = null;
                }
            }
            if (arch.snaps[1]) |sp1| {
                if (sp1.pos <= restored_pos) {
                    self.slots[2] = sp1;
                    arch.snaps[1] = null;
                }
            }
            arch.deinit(self.allocator, model.ctx);

            std.debug.print("  [kv-archive] restored slot {d}: {d} tok in {d:.1}ms\n", .{ ai, restored_len, ms });
            return restored_len;
        }

        // 3. No prefix matched -> archive current live session if >= 1024 tok, then reset live VRAM cache!
        self.archiveLiveSlots(model, null);
        model.resetCache();
        return 0;
    }

    fn saveSlot(self: *PrefixCache, slot: usize, model: *const qwen4.Qwen4Model, tokens: []const u32) void {
        if (tokens.len == 0) return;
        if (self.slots[slot]) |*old| {
            // Skip redundant copy if identical prefix already saved
            if (old.tokens.len == tokens.len and std.mem.eql(u32, old.tokens, tokens)) return;
            old.deinit(self.allocator);
            self.slots[slot] = null;
        }
        self.slots[slot] = model.capturePrefixSnapshot(self.allocator, tokens) catch null;
    }
};

const ServerState = struct {
    allocator: std.mem.Allocator,
    cfg: ServeConfig,
    ctx: vk_ctx.VkCtx,
    model: qwen4.Qwen4Model,
    tok: tok_mod.Tokenizer,
    ane_lib: ?ane_ctx.AneLib = null,
    ane_bank: ?qwen4_ane.AneSharedExpertBank = null,
    prefix_cache: PrefixCache,
    lookup_idx: prompt_lookup.PromptLookupIndex,
    req_counter: u64 = 0,
    started_at: i64,

    fn deinit(self: *ServerState) void {
        self.lookup_idx.deinit(self.allocator);
        self.prefix_cache.deinit(&self.ctx);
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
    prefix: []u8,
    buf: std.ArrayList(u8) = .empty,

    fn init(allocator: std.mem.Allocator, fd: c_int, cmpl_id: []const u8, created: i64, model_name: []const u8) !SseWriter {
        var pre: std.ArrayList(u8) = .empty;
        errdefer pre.deinit(allocator);
        try pre.appendSlice(allocator, "data: {\"id\":");
        try chat_mod.appendJsonString(&pre, allocator, cmpl_id);
        var hdr_buf: [128]u8 = undefined;
        const hdr = try std.fmt.bufPrint(&hdr_buf, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
        try pre.appendSlice(allocator, hdr);
        try chat_mod.appendJsonString(&pre, allocator, model_name);
        try pre.appendSlice(allocator, ",\"system_fingerprint\":\"nanovk\",\"choices\":[{\"index\":0,\"delta\":{");
        var buf: std.ArrayList(u8) = .empty;
        try buf.ensureTotalCapacity(allocator, 2048);
        return .{
            .allocator = allocator,
            .fd = fd,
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
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    try out.appendSlice(allocator, "data: {\"id\":");
    try chat_mod.appendJsonString(&out, allocator, cmpl_id);
    var buf: [256]u8 = undefined;
    const mid = try std.fmt.bufPrint(&buf, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    try out.appendSlice(allocator, mid);
    try chat_mod.appendJsonString(&out, allocator, model_name);
    const tail = try std.fmt.bufPrint(
        &buf,
        ",\"system_fingerprint\":\"nanovk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\n",
        .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens },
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
) !struct { logits_from_prefill_buf: bool, greedy_tok: u32, last_chunk_len: usize } {
    const m = &st.model;
    const total = prompt.len;
    const ane_ptr: ?*const qwen4_ane.AneSharedExpertBank = if (st.ane_bank) |*b| b else null;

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
    const want_sys_ckpt = (sys_end >= 64 and sys_end < prompt.len and cached_len < sys_end);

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
        // On UMA without coopmat, short remainders <= 64 use S=16 stepBatch; with XMX/coopmat,
        // prefillChunk is already much faster above 24 tokens (and on discrete PCIe GPUs above 16).
        const uma_cutoff: usize = if (m.pipes.qmm_affine8_gemm != null) 24 else 64;
        if (!st.ctx.info.is_discrete and target_end - off <= uma_cutoff and target_end - off > qwen4.MAX_BATCH) {
            target_end = off + qwen4.MAX_BATCH;
        }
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
                _ = m.syncHotExperts();
            }
        } else {
            const r = try m.stepBatch(chunk, is_last, false, false);
            last_used_prefill_buf = false;
            if (is_last) last_greedy = r.next_toks[chunk.len - 1];

            if (use_mtp and m.mtp != null) {
                const n = chunk.len;
                if (off == 0) {
                    for (0..n - 1) |j| m.copyTrunkHyperToMtpIn(j, j);
                    m.saveTrunkTail(n - 1);
                    if (n > 1) try m.mtpObserveBatch(chunk[1..n]);
                } else {
                    m.copyTailToMtpIn(0);
                    for (0..n - 1) |j| m.copyTrunkHyperToMtpIn(j, j + 1);
                    m.saveTrunkTail(n - 1);
                    try m.mtpObserveBatch(chunk);
                }
            }
        }

        off = target_end;

        if (want_sys_ckpt and off == sys_end) {
            st.prefix_cache.saveSlot(0, m, prompt[0..sys_end]);
        }

        if (stream and off < total) {
            var ka_buf: [64]u8 = undefined;
            const ka = try std.fmt.bufPrint(&ka_buf, ": keepalive {d}/{d}\n\n", .{ off, total });
            try writeAll(fd, ka);
        }
    }

    // Save end-of-prompt checkpoint in slot 1 only for longer prompts (>= 128 tok) so short-prompt TTFT stays minimal!
    if (prompt.len >= 128) {
        st.prefix_cache.saveSlot(1, m, prompt);
    }
    return .{ .logits_from_prefill_buf = last_used_prefill_buf, .greedy_tok = last_greedy, .last_chunk_len = last_chunk_len };
}

fn handleChatCompletions(st: *ServerState, fd: c_int, body: []const u8, is_raw_completions: bool) void {
    const allocator = st.allocator;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        sendJsonError(fd, allocator, "400 Bad Request", "Invalid JSON request body");
        return;
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        sendJsonError(fd, allocator, "400 Bad Request", "Request body must be a JSON object");
        return;
    }
    const obj = parsed.value.object;

    const model_name = getOptString(obj, "model") orelse "default_model";
    const stream = getOptBool(obj, "stream") orelse false;
    var include_usage = false;
    if (obj.get("stream_options")) |so| {
        if (so == .object) include_usage = getOptBool(so.object, "include_usage") orelse false;
    }

    const max_tokens: u32 = getOptU32(obj, "max_completion_tokens") orelse
        getOptU32(obj, "max_tokens") orelse st.cfg.default_max_tokens;

    const s_cfg = sampler.SampleConfig{
        .temperature = getOptFloat(obj, "temperature") orelse st.cfg.default_temp,
        .top_p = getOptFloat(obj, "top_p") orelse st.cfg.default_top_p,
        .top_k = getOptU32(obj, "top_k") orelse st.cfg.default_top_k,
        .min_p = getOptFloat(obj, "min_p") orelse 0.0,
        .repetition_penalty = getOptFloat(obj, "repetition_penalty") orelse 1.0,
        .presence_penalty = getOptFloat(obj, "presence_penalty") orelse 0.0,
        .frequency_penalty = getOptFloat(obj, "frequency_penalty") orelse 0.0,
    };
    const seed_val: u64 = getOptU64(obj, "seed") orelse nowNs();
    var rng = std.Random.Xoshiro256.init(seed_val);

    // Parse optional custom stop strings
    var stop_strs: std.ArrayList([]const u8) = .empty;
    defer stop_strs.deinit(allocator);
    if (obj.get("stop")) |sv| {
        if (sv == .string and sv.string.len > 0) {
            stop_strs.append(allocator, sv.string) catch {};
        } else if (sv == .array) {
            for (sv.array.items) |it| {
                if (it == .string and it.string.len > 0) stop_strs.append(allocator, it.string) catch {};
            }
        }
    }

    // Build prompt token IDs
    var prompt_ids: []u32 = &.{};
    var sys_end: usize = 0;
    var starts_in_reasoning = false;
    const tools_val = obj.get("tools");

    if (is_raw_completions) {
        const pv = obj.get("prompt") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'prompt'");
            return;
        };
        if (pv == .string) {
            prompt_ids = st.tok.encode(allocator, pv.string, true) catch {
                sendJsonError(fd, allocator, "500 Internal Server Error", "Tokenization failed");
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
            sendJsonError(fd, allocator, "400 Bad Request", "Invalid 'prompt' type");
            return;
        }
    } else {
        const msgs_val = obj.get("messages") orelse {
            sendJsonError(fd, allocator, "400 Bad Request", "Missing 'messages'");
            return;
        };
        var enable_thinking: ?bool = getOptBool(obj, "enable_thinking");
        var reasoning_effort: ?[]const u8 = getOptString(obj, "reasoning_effort");
        var preserve_thinking: bool = true;
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) {
                if (getOptBool(ctk.object, "enable_thinking")) |b| enable_thinking = b;
                if (getOptString(ctk.object, "reasoning_effort")) |s| reasoning_effort = s;
                if (getOptBool(ctk.object, "preserve_thinking")) |b| preserve_thinking = b;
            }
        }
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
            sendJsonError(fd, allocator, "400 Bad Request", emsg);
            return;
        };
        prompt_ids = rendered.ids;
        sys_end = rendered.sys_end;
        starts_in_reasoning = rendered.starts_in_reasoning;
    }
    defer allocator.free(prompt_ids);

    if (prompt_ids.len == 0) {
        sendJsonError(fd, allocator, "400 Bad Request", "Empty prompt");
        return;
    }
    if (prompt_ids.len + 4 >= st.model.max_ctx) {
        sendJsonError(fd, allocator, "400 Bad Request", "Prompt exceeds max_ctx");
        return;
    }

    st.req_counter += 1;
    const created = unixSec();
    var id_buf: [48]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "chatcmpl-nano-{d}-{x}", .{ st.req_counter, @as(u32, @truncate(nowNs())) }) catch "chatcmpl-nano";

    if (stream) {
        sendSseHeaders(fd) catch return;
    }

    // 1. Prefix KV/GDN cache lookup + chunked prefill
    // Enable GPU candidate compaction when sampling with temperature > 0 and no penalties!
    const use_gpu_cands = !s_cfg.isGreedy() and !s_cfg.hasPenalties();
    st.model.setCandDelta(if (use_gpu_cands) @max(10.0, 14.0 * s_cfg.temperature) else 0.0);
    defer st.model.setCandDelta(0.0);

    const t_pre0 = nowNs();
    const cached_tokens = st.prefix_cache.restoreLongestPrefix(&st.model, prompt_ids);
    const use_mtp = st.cfg.use_mtp and st.model.mtp != null and !s_cfg.hasPenalties();
    const pre_res = prefillWithCache(st, fd, stream, prompt_ids, cached_tokens, sys_end, use_mtp) catch |err| {
        std.debug.print("[req] prefill error: {s}\n", .{@errorName(err)});
        return;
    };
    const prefill_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    if (st.req_counter == 1) _ = st.model.syncHotExperts();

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

    const EmittedTc = struct { id: []u8, name: []u8, args: []u8 };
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
        (SseWriter.init(allocator, fd, cmpl_id, created, model_name) catch return)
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
                const gop = try seen.getOrPut(st_in.allocator, tok_id);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
            if (is_raw) {
                if (tok_id == tok_mod.TOK_IM_END or tok_id == tok_mod.TOK_ENDOFTEXT) {
                    stopped_in.* = true;
                    fin_in.* = "stop";
                    return;
                }
                const piece = st_in.tok.tokenBytes(tok_id);
                try f_cont.appendSlice(st_in.allocator, piece);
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
                    try f_reas.appendSlice(st_in.allocator, txt);
                    if (sw_in) |sw| try sw.appendDelta(txt, null, null, null);
                },
                .content_delta => |txt| {
                    try f_cont.appendSlice(st_in.allocator, txt);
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
                    defer tc.deinit(st_in.allocator);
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
                        try f_tcs.append(st_in.allocator, .{
                            .id = try st_in.allocator.dupe(u8, cid),
                            .name = try st_in.allocator.dupe(u8, tc.name),
                            .args = try st_in.allocator.dupe(u8, tc.arguments_json),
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
        emitToken(cur_tok, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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
                        emitToken(ng_draft[j], st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                }
                if (!stopped and completion_tokens < max_tokens) {
                    emitToken(bonus, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

                    emitToken(tok1, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

                    emitToken(tok1, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

                    emitToken(tok1, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                            stopped = true;
                        };
                    }
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok3, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

                    emitToken(tok1, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                        stopped = true;
                    };
                    if (!stopped and completion_tokens < max_tokens) {
                        emitToken(tok2, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

                    emitToken(tok1, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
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

            emitToken(next_tok, st, sw_ptr, is_raw_completions, &parser, &full_reasoning, &full_content, &full_tcs, &tc_seq, stop_strs.items, &seen_counts, s_cfg.hasPenalties(), &completion_tokens, &stopped, &finish_reason) catch {
                stopped = true;
            };
            if (sw_ptr) |sw| sw.flush() catch {
                stopped = true;
            };
            cur_tok = next_tok;
        }
    }

    const gen_ms = @as(f64, @floatFromInt(nowNs() - t_gen0)) / 1e6;
    const gen_tok_s = if (gen_ms > 0.0 and completion_tokens > 0) @as(f64, @floatFromInt(completion_tokens)) / (gen_ms / 1000.0) else 0.0;
    const acc_pct = if (mtp_drafted > 0) @as(f64, @floatFromInt(mtp_accepted)) * 100.0 / @as(f64, @floatFromInt(mtp_drafted)) else 0.0;

    if (stream) {
        if (sw_ptr) |sw| {
            sw.appendDelta(null, null, null, finish_reason) catch {};
            sw.flush() catch {};
        }
        if (include_usage) {
            writeSseUsageChunk(fd, allocator, cmpl_id, created, model_name, prompt_ids.len, completion_tokens, cached_tokens) catch {};
        }
        writeAll(fd, "data: [DONE]\n\n") catch {};
    }

    // Flush final deferred MTP commit (+ optional n-gram MTP KV observe), save end-of-turn prefix checkpoint, & promote hot experts AFTER [DONE]!
    if (pending_commit) |pc| {
        if (pc.obs_len > 0) {
            st.model.mtpCommitAndObserve(pc.pos0, pc.S, pc.keep, pc.obs_toks[0..pc.obs_len]) catch {};
        } else {
            st.model.commitSpec(pc.pos0, pc.S, pc.keep) catch {};
        }
    }
    if (all_tokens.items.len > prompt_ids.len and all_tokens.items.len == st.model.pos) {
        st.prefix_cache.saveSlot(2, &st.model, all_tokens.items);
    }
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
            chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
            out.appendSlice(allocator, ",\"finish_reason\":") catch return;
            chat_mod.appendJsonString(&out, allocator, finish_reason) catch return;
        } else {
            out.appendSlice(allocator, "\"message\":{\"role\":\"assistant\",\"content\":") catch return;
            if (full_content.items.len == 0 and full_tcs.items.len > 0) {
                out.appendSlice(allocator, "null") catch return;
            } else {
                chat_mod.appendJsonString(&out, allocator, full_content.items) catch return;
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

        const tail = std.fmt.bufPrint(
            &b,
            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
            .{ prompt_ids.len, completion_tokens, prompt_ids.len + completion_tokens, cached_tokens },
        ) catch return;
        out.appendSlice(allocator, tail) catch return;
        sendHttpResponse(fd, "200 OK", "application/json", out.items);
    }
}

pub fn runServer(allocator: std.mem.Allocator, cfg: ServeConfig) !void {
    const t0 = nowNs();
    var ctx = try vk_ctx.VkCtx.init();
    errdefer ctx.deinit();

    var tok = try tok_mod.Tokenizer.initFromDir(allocator, cfg.model_dir);
    errdefer tok.deinit();

    var model = try qwen4.Qwen4Model.initOptsFull(allocator, &ctx, cfg.model_dir, cfg.max_ctx, cfg.use_mtp, cfg.kv_q8);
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

    var state = ServerState{
        .allocator = allocator,
        .cfg = cfg,
        .ctx = ctx,
        .model = model,
        .tok = tok,
        .ane_lib = ane_lib,
        .ane_bank = ane_bank,
        .prefix_cache = PrefixCache.init(allocator),
        .lookup_idx = try prompt_lookup.PromptLookupIndex.init(allocator),
        .started_at = unixSec(),
    };
    defer state.deinit();
    state.model.startPleBackgroundWarmup();

    const load_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    std.debug.print("nanovk server ready in {d:.2} s (max_ctx={d}, kv={s}, mtp={}, dual_ane={}, gdn_z={})\n", .{
        load_s,
        cfg.max_ctx,
        if (state.model.kv_q8) "Q8_0" else "BF16",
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
        addr.sin_addr.s_addr = c.INADDR_ANY;
    }

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) < 0) {
        return error.BindFailed;
    }
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    std.debug.print("Listening on http://{s}:{d}/v1 (OpenAI-compatible SSE + Tool Calls + Prefix KV Cache)\n", .{ cfg.host, cfg.port });

    while (true) {
        var cli_addr: c.struct_sockaddr_in = undefined;
        var cli_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
        const client_fd = c.accept(listen_fd, @ptrCast(&cli_addr), &cli_len);
        if (client_fd < 0) continue;
        defer _ = c.close(client_fd);

        var nodelay: c_int = 1;
        _ = c.setsockopt(client_fd, c.IPPROTO_TCP, c.TCP_NODELAY, &nodelay, @sizeOf(c_int));

        var req = readHttpRequest(allocator, client_fd) catch continue;
        defer req.deinit(allocator);

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            sendHttpResponse(client_fd, "204 No Content", "text/plain", "");
        } else if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
            sendHttpResponse(client_fd, "200 OK", "application/json", "{\"status\":\"ok\"}");
        } else if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models"))) {
            var mbuf: std.ArrayList(u8) = .empty;
            defer mbuf.deinit(allocator);
            var ts_b: [64]u8 = undefined;
            const ts_s = std.fmt.bufPrint(&ts_b, "{d}", .{state.started_at}) catch "0";
            mbuf.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":") catch continue;
            mbuf.appendSlice(allocator, ts_s) catch continue;
            mbuf.appendSlice(allocator, ",\"owned_by\":\"nanovk\"},{\"id\":\"default_model\",\"object\":\"model\",\"created\":") catch continue;
            mbuf.appendSlice(allocator, ts_s) catch continue;
            mbuf.appendSlice(allocator, ",\"owned_by\":\"nanovk\"},{\"id\":") catch continue;
            chat_mod.appendJsonString(&mbuf, allocator, cfg.model_dir) catch continue;
            mbuf.appendSlice(allocator, ",\"object\":\"model\",\"created\":") catch continue;
            mbuf.appendSlice(allocator, ts_s) catch continue;
            mbuf.appendSlice(allocator, ",\"owned_by\":\"nanovk\"}]}") catch continue;
            sendHttpResponse(client_fd, "200 OK", "application/json", mbuf.items);
        } else if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions"))) {
            handleChatCompletions(&state, client_fd, req.body, false);
        } else if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions"))) {
            handleChatCompletions(&state, client_fd, req.body, true);
        } else {
            sendJsonError(client_fd, allocator, "404 Not Found", "Unknown endpoint");
        }
    }
}
