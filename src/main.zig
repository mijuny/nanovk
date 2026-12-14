const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const ane_ctx = @import("backend/ane_ctx.zig");
const safetensors = @import("safetensors.zig");
const inkling2 = @import("models/inkling2.zig");
const inkling2_mtp = @import("models/inkling2_mtp.zig");
const qwen4 = @import("models/qwen4.zig");
const qwen4_ane = @import("models/qwen4_ane.zig");
const qwen4_dflash2 = @import("models/qwen4_dflash2.zig");
const tok_mod = @import("tokenizer.zig");
const chat_mod = @import("chat_template.zig");
const server_mod = @import("server.zig");
const prompt_lookup = @import("prompt_lookup.zig");
const c = @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/stat.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

fn nowNs() u64 {
    var ts: c.struct_timespec = undefined;
    _ = c.clock_gettime(c.CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

const spv_membw align(4) = @embedFile("spv_membw").*;
const spv_rms_norm align(4) = @embedFile("spv_rms_norm").*;
const spv_qmm_affine4 align(4) = @embedFile("spv_qmm_affine4").*;
const spv_qmm_nvfp4 align(4) = @embedFile("spv_qmm_nvfp4").*;

const MembwPush = extern struct {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    stride_vec4: u32,
};

const RmsNormPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32,
    flags: u32,
};

const QmmAffine4Push = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    M: u32,
    K: u32,
    group_size: u32,
    S: u32,
};

const QmmNvfp4Push = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    y_addr: u64,
    M: u32,
    K: u32,
    global_scale: f32,
};

fn readAllFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, c.O_RDONLY);
    if (fd < 0) return error.FileOpenFailed;
    defer _ = c.close(fd);
    var st: c.struct_stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.StatFailed;
    const len: usize = @intCast(st.st_size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < len) {
        const n = c.read(fd, buf.ptr + off, len - off);
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}

fn writeAllFile(allocator: std.mem.Allocator, path: []const u8, data: []const u8) !void {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fd = c.open(path_z.ptr, c.O_WRONLY | c.O_CREAT | c.O_TRUNC, @as(c_uint, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = c.close(fd);
    var off: usize = 0;
    while (off < data.len) {
        const n = c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

fn cmdInfo() !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();
    const inf = ctx.info;
    var pci_buf: [32]u8 = undefined;
    std.debug.print(
        \\nanovk Vulkan BDA Device Info
        \\  device                  : {s} (vendor 0x{x}, pci {s})
        \\  driverVersion           : {d}
        \\  discreteGpu             : {}
        \\  maxStorageBufferRange   : {d} bytes ({d:.2} GiB)
        \\  maxPushConstantsSize    : {d} bytes
        \\  maxComputeSharedMemory  : {d} bytes
        \\  subgroupSize            : {d} (native {d}, range {d}..{d}, force32={})
        \\  timestampPeriod         : {d:.3} ns
        \\  deviceLocal VRAM        : {d:.2} GiB (avail {d:.2} GiB)
        \\  hostVisible RAM         : {d:.2} GiB
        \\  bufferDeviceAddress     : {}
        \\  shaderFloat16           : {}
        \\  storageBuffer16BitAccess: {}
        \\  storageBuffer8BitAccess : {}
        \\  cooperativeMatrix       : {} (16x16={}, 8x16={}, bf16={}, appleFragRc={})
        \\
    , .{
        inf.nameSlice(),
        inf.vendor_id,
        inf.formatPciBus(&pci_buf),
        inf.driver_version,
        inf.is_discrete,
        inf.max_storage_buffer_range,
        @as(f64, @floatFromInt(inf.max_storage_buffer_range)) / (1024.0 * 1024.0 * 1024.0),
        inf.max_push_constants_size,
        inf.max_shared_memory_size,
        inf.subgroup_size,
        inf.native_subgroup_size,
        inf.min_subgroup_size,
        inf.max_subgroup_size,
        inf.force_subgroup_size_32,
        inf.timestamp_period_ns,
        @as(f64, @floatFromInt(inf.device_local_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(inf.device_local_avail_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(inf.host_visible_bytes)) / (1024.0 * 1024.0 * 1024.0),
        inf.has_bda,
        inf.has_fp16,
        inf.has_storage_16bit,
        inf.has_storage_8bit,
        inf.has_coop_mat,
        inf.has_coop_mat_16x16,
        inf.has_coop_mat_8x16,
        inf.has_coop_mat_bf16,
        inf.has_apple_frag_rc,
    });
}

fn cmdMembw(mb: u64, iters: u32) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const bytes: u64 = mb * 1024 * 1024;
    const num_vec4: u32 = @intCast(bytes / 16);
    const workgroups: u32 = 4096;

    const src = try ctx.allocDeviceBuf(bytes);
    defer ctx.freeBuf(src);
    const dst = try ctx.allocBuf(@as(u64, workgroups) * 4);
    defer ctx.freeBuf(dst);

    if (src.is_host_visible) {
        // Touch pages so UMA backing memory is faulted in before timing
        const words = src.asSlice(u32);
        var i: usize = 0;
        while (i < words.len) : (i += 1024) {
            words[i] = @truncate(i ^ 0xA5A5A5A5);
        }
    } else {
        try ctx.zeroBuf(src, 0, src.size);
    }

    const pipe = try ctx.createPipeline(&spv_membw, @sizeOf(MembwPush));
    defer ctx.destroyPipeline(pipe);

    const pc = MembwPush{
        .src_addr = src.addr,
        .dst_addr = dst.addr,
        .num_vec4 = num_vec4,
        .stride_vec4 = 1,
    };

    // Warmup GPU clocks
    for (0..6) |_| {
        _ = try ctx.dispatchTimed(pipe, &pc, workgroups, 1, 1, 2);
    }

    var best_gbps: f64 = 0.0;
    var sum_gbps: f64 = 0.0;
    const runs: u32 = 5;
    for (0..runs) |r| {
        const t0 = nowNs();
        const gpu_ns = try ctx.dispatchTimed(pipe, &pc, workgroups, 1, 1, iters);
        const wall_ns: f64 = @floatFromInt(nowNs() - t0);
        const total_bytes: f64 = @as(f64, @floatFromInt(bytes)) * @as(f64, @floatFromInt(iters));
        const wall_gbps = total_bytes / wall_ns;
        const gpu_gbps = if (gpu_ns > 0) total_bytes / gpu_ns else 0.0;
        if (wall_gbps > best_gbps) best_gbps = wall_gbps;
        sum_gbps += wall_gbps;
        std.debug.print("  run {d}: wall={d:.2} ms ({d:.1} GB/s) | vk_ts={d:.2} ms ({d:.1} GB/s)\n", .{
            r + 1,
            wall_ns / 1e6,
            wall_gbps,
            gpu_ns / 1e6,
            gpu_gbps,
        });
    }
    std.debug.print("nanovk BDA membw ({s}, {d} MiB x {d}): peak={d:.1} GB/s, mean={d:.1} GB/s\n", .{
        ctx.info.nameSlice(),
        mb,
        iters,
        best_gbps,
        sum_gbps / @as(f64, @floatFromInt(runs)),
    });
}

fn cmdInspect(allocator: std.mem.Allocator, path: []const u8) !void {
    var sf = try safetensors.SafetensorsFile.open(allocator, path);
    defer sf.deinit();

    var total_bytes: u64 = 0;
    for (sf.tensors) |t| total_bytes += t.byteLen();
    std.debug.print("Safetensors: {s}\n  tensors: {d}, payload: {d:.2} MiB, file: {d:.2} MiB\n", .{
        path,
        sf.tensors.len,
        @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(sf.mapped.len)) / (1024.0 * 1024.0),
    });
    const show = @min(sf.tensors.len, 12);
    for (sf.tensors[0..show]) |t| {
        std.debug.print("  - {s} [{s}] shape=(", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, idx| {
            if (idx > 0) std.debug.print(",", .{});
            std.debug.print("{d}", .{d});
        }
        std.debug.print(") bytes={d}\n", .{t.byteLen()});
    }
}

fn loadToGpu(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, dir: []const u8, name: []const u8) !vk_ctx.GpuBuf {
    const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, name });
    defer allocator.free(full);
    const data = try readAllFile(allocator, full);
    defer allocator.free(data);
    const buf = try ctx.allocBuf(data.len);
    @memcpy(buf.mapped[0..data.len], data);
    return buf;
}

fn saveFromGpu(allocator: std.mem.Allocator, buf: vk_ctx.GpuBuf, byte_len: usize, dir: []const u8, name: []const u8) !void {
    const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, name });
    defer allocator.free(full);
    try writeAllFile(allocator, full, buf.mapped[0..byte_len]);
}

/// Runs all 4 M0 BDA kernels against binary tensors exported by tests/parity_mlx.py
/// and writes GPU outputs back into `dir` for exact numerical comparison against MLX.
fn cmdParity(allocator: std.mem.Allocator, dir: []const u8) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    // 1. RMSNorm: rows=4, dim=2304, eps=1e-6
    {
        const rows: u32 = 4;
        const dim: u32 = 2304;
        const x = try loadToGpu(allocator, &ctx, dir, "rms_x.bin");
        defer ctx.freeBuf(x);
        const w = try loadToGpu(allocator, &ctx, dir, "rms_w.bin");
        defer ctx.freeBuf(w);
        const out = try ctx.allocBuf(@as(u64, rows) * dim * 2);
        defer ctx.freeBuf(out);

        const pipe = try ctx.createPipeline(&spv_rms_norm, @sizeOf(RmsNormPush));
        defer ctx.destroyPipeline(pipe);
        const pc = RmsNormPush{
            .x_addr = x.addr,
            .w_addr = w.addr,
            .out_addr = out.addr,
            .dim = dim,
            .eps = 1e-6,
            .flags = 0,
        };
        const ns = try ctx.dispatchTimed(pipe, &pc, rows, 1, 1, 1);
        try saveFromGpu(allocator, out, @as(usize, rows) * dim * 2, dir, "rms_out_vk.bin");
        std.debug.print("  [parity] rms_norm ({d}x{d}): {d:.3} ms\n", .{ rows, dim, ns / 1e6 });
    }

    // 2. QMM Affine4 (group_size=32 & group_size=64): S=2, M=1024, K=2048
    inline for (.{ .{ 32, "aff32" }, .{ 64, "aff64" } }) |cfg| {
        const gs: u32 = cfg[0];
        const tag = cfg[1];
        const S: u32 = 2;
        const M: u32 = 1024;
        const K: u32 = 2048;

        const x = try loadToGpu(allocator, &ctx, dir, tag ++ "_x.bin");
        defer ctx.freeBuf(x);
        const w = try loadToGpu(allocator, &ctx, dir, tag ++ "_w.bin");
        defer ctx.freeBuf(w);
        const s = try loadToGpu(allocator, &ctx, dir, tag ++ "_s.bin");
        defer ctx.freeBuf(s);
        const b = try loadToGpu(allocator, &ctx, dir, tag ++ "_b.bin");
        defer ctx.freeBuf(b);
        const y = try ctx.allocBuf(@as(u64, S) * M * 2);
        defer ctx.freeBuf(y);

        const pipe = try ctx.createPipeline(&spv_qmm_affine4, @sizeOf(QmmAffine4Push));
        defer ctx.destroyPipeline(pipe);
        const pc = QmmAffine4Push{
            .x_addr = x.addr,
            .w_addr = w.addr,
            .s_addr = s.addr,
            .b_addr = b.addr,
            .y_addr = y.addr,
            .M = M,
            .K = K,
            .group_size = gs,
            .S = S,
        };
        const gx = (M + 3) / 4;
        const ns = try ctx.dispatchTimed(pipe, &pc, gx, S, 1, 1);
        try saveFromGpu(allocator, y, @as(usize, S) * M * 2, dir, tag ++ "_y_vk.bin");
        std.debug.print("  [parity] qmm_affine4 g={d} ({d}x{d}x{d}): {d:.3} ms\n", .{ gs, S, M, K, ns / 1e6 });
    }

    // 3. QMM NVFP4 (group_size=16, with global_scale=0.375): S=2, M=2304, K=2304
    {
        const S: u32 = 2;
        const M: u32 = 2304;
        const K: u32 = 2304;

        const x = try loadToGpu(allocator, &ctx, dir, "nvfp4_x.bin");
        defer ctx.freeBuf(x);
        const w = try loadToGpu(allocator, &ctx, dir, "nvfp4_w.bin");
        defer ctx.freeBuf(w);
        const s = try loadToGpu(allocator, &ctx, dir, "nvfp4_s.bin");
        defer ctx.freeBuf(s);
        const y = try ctx.allocBuf(@as(u64, S) * M * 2);
        defer ctx.freeBuf(y);

        const pipe = try ctx.createPipeline(&spv_qmm_nvfp4, @sizeOf(QmmNvfp4Push));
        defer ctx.destroyPipeline(pipe);
        const pc = QmmNvfp4Push{
            .x_addr = x.addr,
            .w_addr = w.addr,
            .s_addr = s.addr,
            .y_addr = y.addr,
            .M = M,
            .K = K,
            .global_scale = 0.375,
        };
        const gx = (M + 3) / 4;
        const ns = try ctx.dispatchTimed(pipe, &pc, gx, S, 1, 1);
        try saveFromGpu(allocator, y, @as(usize, S) * M * 2, dir, "nvfp4_y_vk.bin");
        std.debug.print("  [parity] qmm_nvfp4 g=16 ({d}x{d}x{d}): {d:.3} ms\n", .{ S, M, K, ns / 1e6 });
    }
}

fn cmdInklingGen(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    ids_csv: []const u8,
    max_tokens: u32,
    logits_out_path: ?[]const u8,
) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const t_load0 = nowNs();
    var model = try inkling2.Inkling2Model.init(allocator, &ctx, model_dir, 4096);
    defer model.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    std.debug.print("Load time: {d:.2} s\n", .{load_s});

    // Parse comma-separated prompt token IDs
    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(allocator);
    var tok_it = std.mem.splitScalar(u8, ids_csv, ',');
    while (tok_it.next()) |part| {
        if (part.len == 0) continue;
        try prompt_ids.append(allocator, try std.fmt.parseInt(u32, part, 10));
    }
    if (prompt_ids.items.len == 0) return error.EmptyPrompt;

    // Prefill prompt
    const t_pre0 = nowNs();
    var last_res: inkling2.Inkling2Model.StepResult = undefined;
    for (prompt_ids.items, 0..) |tid, idx| {
        const is_last = (idx + 1 == prompt_ids.items.len);
        last_res = try model.step(tid, is_last, is_last and logits_out_path != null);
    }
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    _ = model.syncHotExperts();

    if (logits_out_path) |lp| {
        const logits_f32 = model.logitsF32Slice();
        const raw: [*]const u8 = @ptrCast(logits_f32.ptr);
        try writeAllFile(allocator, lp, raw[0 .. logits_f32.len * 4]);
    }

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(allocator);
    try gen_ids.append(allocator, last_res.next_tok);

    const t_dec0 = nowNs();
    var cur_tok = last_res.next_tok;
    var generated: u32 = 1;
    while (generated < max_tokens) : (generated += 1) {
        last_res = try model.step(cur_tok, true, false);
        cur_tok = last_res.next_tok;
        try gen_ids.append(allocator, cur_tok);
        if ((generated & 31) == 0) _ = model.syncHotExperts();
    }
    const dec_ns = nowNs() - t_dec0;
    const dec_tokens = if (max_tokens > 1) max_tokens - 1 else 1;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
    const dec_tps = (@as(f64, @floatFromInt(dec_tokens)) * 1e9) / @as(f64, @floatFromInt(@max(dec_ns, 1)));

    std.debug.print("Prefill ({d} tok): {d:.2} ms ({d:.1} tok/s) | dispatches/step={d}, barriers/step={d}\n", .{
        prompt_ids.items.len,
        pre_ms,
        @as(f64, @floatFromInt(prompt_ids.items.len)) * 1000.0 / @max(pre_ms, 0.001),
        last_res.dispatches,
        last_res.barriers,
    });
    std.debug.print("Decode ({d} tok): {d:.2} ms -> {d:.2} tok/s ({d:.2} ms/tok) | hot_vram={d:.1}%\n", .{
        dec_tokens,
        dec_ms,
        dec_tps,
        dec_ms / @as(f64, @floatFromInt(dec_tokens)),
        model.hotCacheHitRatePct(),
    });
    std.debug.print("Generated IDs:", .{});
    for (gen_ids.items) |id| {
        std.debug.print(" {d}", .{id});
    }
    std.debug.print("\n", .{});
}

fn cmdInklingMtp(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    ids_csv: []const u8,
    max_tokens: u32,
    max_draft_arg: u32,
) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const t_load0 = nowNs();
    var model = try inkling2.Inkling2Model.init(allocator, &ctx, model_dir, 4096);
    defer model.deinit();

    const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{model_dir});
    defer allocator.free(mtp_path);
    var mtp = try inkling2_mtp.Inkling2Mtp.init(allocator, &ctx, &model, mtp_path);
    defer mtp.deinit();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    std.debug.print("Total load + fold time: {d:.2} s\n", .{load_s});

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(allocator);
    var tok_it = std.mem.splitScalar(u8, ids_csv, ',');
    while (tok_it.next()) |part| {
        if (part.len == 0) continue;
        try prompt_ids.append(allocator, try std.fmt.parseInt(u32, part, 10));
    }
    if (prompt_ids.items.len == 0) return error.EmptyPrompt;

    // 1. Batched prompt prefill (chunks of MAX_BATCH=8) + MTP observe + stage_f_rnn
    const t_pre0 = nowNs();
    var anchor: u32 = 0;
    var off: usize = 0;
    while (off < prompt_ids.items.len) {
        const rem = prompt_ids.items.len - off;
        const n: usize = if (rem <= inkling2.MAX_LOGITS_BATCH)
            rem
        else if (rem <= inkling2.MAX_BATCH)
            rem - 1
        else
            inkling2.MAX_BATCH;
        const is_last = (off + n == prompt_ids.items.len);
        const pos0 = model.pos;
        const r = try model.stepBatch(prompt_ids.items[off .. off + n], is_last, false, true, false);
        try mtp.observeAndStage(@intCast(n), @intCast(n), pos0);
        if (is_last) anchor = r.next_toks[n - 1];
        off += n;
    }
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    _ = model.syncHotExperts();

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(allocator);
    try gen_ids.append(allocator, anchor);

    var anchor_pos: u32 = @intCast(prompt_ids.items.len);
    const max_draft: u32 = @min(@max(max_draft_arg, 1), inkling2_mtp.GAMMA);

    // 2. Speculative draft-verify loop
    const t_dec0 = nowNs();
    var ntoks: u32 = 1;
    var rounds: u32 = 0;
    var total_drafted: u32 = 0;
    var total_accepted: u32 = 0;
    var draft_ns_sum: u64 = 0;
    var verify_ns_sum: u64 = 0;
    var obs_ns_sum: u64 = 0;

    var drafts: [inkling2_mtp.GAMMA]u32 = undefined;
    var verify_buf: [inkling2.MAX_LOGITS_BATCH]u32 = undefined;

    while (ntoks < max_tokens) {
        const num_draft: u32 = @min(max_tokens - ntoks, max_draft);
        const td0 = nowNs();
        try mtp.draft(anchor, anchor_pos, num_draft, drafts[0..num_draft]);
        draft_ns_sum += nowNs() - td0;

        verify_buf[0] = anchor;
        for (0..num_draft) |i| verify_buf[i + 1] = drafts[i];
        const S: u32 = num_draft + 1;

        const tv0 = nowNs();
        const r = try model.stepBatch(verify_buf[0..S], true, false, true, true);
        verify_ns_sum += nowNs() - tv0;

        var n_acc: u32 = 0;
        while (n_acc < num_draft and r.next_toks[n_acc] == drafts[n_acc]) {
            try gen_ids.append(allocator, r.next_toks[n_acc]);
            ntoks += 1;
            n_acc += 1;
            if (ntoks >= max_tokens) break;
        }
        if (ntoks < max_tokens) {
            try gen_ids.append(allocator, r.next_toks[n_acc]);
            ntoks += 1;
        }

        const keep: u32 = n_acc + 1;
        const to0 = nowNs();
        model.rewindTo(anchor_pos, S, keep);
        try mtp.observeAndStage(S, keep, anchor_pos);
        obs_ns_sum += nowNs() - to0;

        anchor = r.next_toks[n_acc];
        anchor_pos += keep;
        rounds += 1;
        total_drafted += num_draft;
        total_accepted += n_acc;
        if ((rounds & 15) == 0) _ = model.syncHotExperts();
    }

    const dec_ns = nowNs() - t_dec0;
    const dec_tokens = if (max_tokens > 1) max_tokens - 1 else 1;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
    const dec_tps = (@as(f64, @floatFromInt(dec_tokens)) * 1e9) / @as(f64, @floatFromInt(@max(dec_ns, 1)));
    const avg_emit = @as(f64, @floatFromInt(dec_tokens)) / @as(f64, @floatFromInt(@max(rounds, 1)));
    const acc_pct = 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(@max(total_drafted, 1)));

    std.debug.print("Prefill ({d} tok): {d:.2} ms ({d:.1} tok/s)\n", .{
        prompt_ids.items.len,
        pre_ms,
        @as(f64, @floatFromInt(prompt_ids.items.len)) * 1000.0 / @max(pre_ms, 0.001),
    });
    std.debug.print("MTP Decode ({d} tok, gamma={d}, {d} rounds): {d:.2} ms -> {d:.2} tok/s ({d:.2} ms/tok) | hot_vram={d:.1}%\n", .{
        dec_tokens,
        max_draft,
        rounds,
        dec_ms,
        dec_tps,
        dec_ms / @as(f64, @floatFromInt(dec_tokens)),
        model.hotCacheHitRatePct(),
    });
    std.debug.print("  accept={d}/{d} ({d:.1}%), avg_emit={d:.2} tok/round | draft={d:.2} ms/rd, verify={d:.2} ms/rd, obs+rw={d:.2} ms/rd\n", .{
        total_accepted,
        total_drafted,
        acc_pct,
        avg_emit,
        @as(f64, @floatFromInt(draft_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(verify_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(obs_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
    });
    std.debug.print("Generated IDs:", .{});
    for (gen_ids.items) |id| {
        std.debug.print(" {d}", .{id});
    }
    std.debug.print("\n", .{});
}

test "Qwen4 prefill chunk boundaries and backend defaults" {
    const expect = std.testing.expectEqual;
    for ([_]usize{ 1, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 511, 512, 513 }, [_]usize{ 1, 15, 16, 16, 16, 16, 32, 33, 63, 64, 65, 511, 512, 512 }) |remaining, n| {
        try expect(n, qwen4.promptChunkLen(remaining, true, null));
        try expect(n, qwen4.promptChunkLen(remaining, true, 64));
    }
    try expect(@as(usize, 16), qwen4.promptChunkLen(512, false, null));
    try expect(@as(usize, 16), qwen4.promptChunkLen(64, false, 64));
    try expect(@as(usize, 25), qwen4.promptChunkLen(25, false, 24));
    try expect(@as(usize, 17), qwen4.promptChunkLen(17, false, 16));
}

const PromptResult = struct { token: u32, dispatches: u32, barriers: u32 };

fn prefillQwen4Cli(model: *qwen4.Qwen4Model, ids: []const u32, export_logits: bool, observe: bool) !PromptResult {
    // Preserve the single-token final projection when exporting reference logits.
    const end = if (export_logits) ids.len - 1 else ids.len;
    var off: usize = 0;
    while (off < ids.len) {
        const n = if (off == end) 1 else qwen4.promptChunkLen(end - off, model.pipes.use_alu_gemm, null);
        const chunk = ids[off..][0..n];
        const last = off + n == ids.len;
        if (n > qwen4.MAX_BATCH) {
            if (!last) model.ple_prefetch_next = ids[off + n .. @min(ids.len, off + n + 512)];
            const r = try model.prefillChunk(chunk, last, false, null);
            if (observe) try model.mtpObservePrefillChunk(chunk, off == 0);
            if (last) return .{ .token = r.next_tok, .dispatches = r.dispatches, .barriers = r.barriers };
        } else {
            const r = try model.stepBatch(chunk, last, last and export_logits, false);
            if (observe) try model.mtpObservePromptBatch(chunk, off == 0);
            if (last) return .{ .token = r.next_toks[n - 1], .dispatches = r.dispatches, .barriers = r.barriers };
        }
        off += n;
    }
    return error.EmptyPrompt;
}

fn cmdQwen4Gen(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    ids_csv: []const u8,
    max_tokens: u32,
    logits_out_path: ?[]const u8,
) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const t_load0 = nowNs();
    var model = try qwen4.Qwen4Model.init(allocator, &ctx, model_dir, 4096);
    defer model.deinit();
    model.startPleBackgroundWarmup();
    if (std.c.getenv("NANOVK_WAIT_PLE") != null) model.waitPleWarmup();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    std.debug.print("Load time: {d:.2} s\n", .{load_s});

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(allocator);
    var tok_it = std.mem.splitScalar(u8, ids_csv, ',');
    while (tok_it.next()) |part| {
        if (part.len == 0) continue;
        try prompt_ids.append(allocator, try std.fmt.parseInt(u32, part, 10));
    }
    if (prompt_ids.items.len == 0) return error.EmptyPrompt;

    const t_pre0 = nowNs();
    var last_res = try prefillQwen4Cli(&model, prompt_ids.items, logits_out_path != null, false);
    var cur_tok = last_res.token;
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    _ = model.syncHotExperts();

    if (logits_out_path) |lp| {
        const logits_f32 = model.logitsF32Slice();
        const raw: [*]const u8 = @ptrCast(logits_f32.ptr);
        try writeAllFile(allocator, lp, raw[0 .. logits_f32.len * 4]);
    }

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(allocator);
    try gen_ids.append(allocator, cur_tok);

    const t_dec0 = nowNs();
    var generated: u32 = 1;
    while (generated < max_tokens) : (generated += 1) {
        const one = [_]u32{cur_tok};
        const r = try model.stepBatch(&one, true, false, false);
        cur_tok = r.next_toks[0];
        last_res = .{ .token = cur_tok, .dispatches = r.dispatches, .barriers = r.barriers };
        try gen_ids.append(allocator, cur_tok);
        if ((generated & 31) == 0) _ = model.syncHotExperts();
    }
    const dec_ns = nowNs() - t_dec0;
    const dec_tokens = if (max_tokens > 1) max_tokens - 1 else 1;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
    const dec_tps = (@as(f64, @floatFromInt(dec_tokens)) * 1e9) / @as(f64, @floatFromInt(@max(dec_ns, 1)));

    std.debug.print("Prefill ({d} tok): {d:.2} ms ({d:.1} tok/s) | dispatches/step={d}, barriers/step={d}\n", .{
        prompt_ids.items.len,
        pre_ms,
        @as(f64, @floatFromInt(prompt_ids.items.len)) * 1000.0 / @max(pre_ms, 0.001),
        last_res.dispatches,
        last_res.barriers,
    });
    std.debug.print("Decode ({d} tok): {d:.2} ms -> {d:.2} tok/s ({d:.2} ms/tok) | hot_vram={d:.1}%\n", .{
        dec_tokens,
        dec_ms,
        dec_tps,
        dec_ms / @as(f64, @floatFromInt(dec_tokens)),
        model.hotExpertHitRatePct(),
    });
    std.debug.print("Generated IDs:", .{});
    for (gen_ids.items) |id| {
        std.debug.print(" {d}", .{id});
    }
    std.debug.print("\n", .{});
}

fn cmdQwen4Mtp(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    ids_csv: []const u8,
    max_tokens: u32,
    max_draft_arg: u32,
) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const t_load0 = nowNs();
    var model = try qwen4.Qwen4Model.initOpts(allocator, &ctx, model_dir, 4096, true);
    defer model.deinit();
    model.startPleBackgroundWarmup();
    if (std.c.getenv("NANOVK_WAIT_PLE") != null) model.waitPleWarmup();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;
    std.debug.print("Load time (trunk + MTP): {d:.2} s\n", .{load_s});

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(allocator);
    var tok_it = std.mem.splitScalar(u8, ids_csv, ',');
    while (tok_it.next()) |part| {
        if (part.len == 0) continue;
        try prompt_ids.append(allocator, try std.fmt.parseInt(u32, part, 10));
    }
    if (prompt_ids.items.len == 0) return error.EmptyPrompt;

    const t_pre0 = nowNs();
    const prompt = try prefillQwen4Cli(&model, prompt_ids.items, false, true);
    var anchor = prompt.token;
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    _ = model.syncHotExperts();

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(allocator);
    try gen_ids.append(allocator, anchor);

    const max_draft: u32 = if (max_draft_arg == 0) 0 else @min(max_draft_arg, qwen4.MAX_BATCH - 1);
    var all_accepted = false;
    var prev_last_draft: u32 = 0;

    // 2. Speculative draft-verify loop (single-submit chained MTP + zero-snapshot GDN verify!)
    const t_dec0 = nowNs();
    var rounds: u32 = 0;
    var total_drafted: u32 = 0;
    var total_accepted: u32 = 0;
    var draft_ns_sum: u64 = 0;
    var verify_ns_sum: u64 = 0;
    var commit_ns_sum: u64 = 0;

    var pending_commit: ?struct { pos0: u32, S: u32, keep: u32 } = null;

    // Fast 1-submit fused verify+draft path for gamma=1, gamma=2, or adaptive+ngram (max_draft==0)!
    if (max_draft == 1 and gen_ids.items.len < max_tokens) {
        const td0 = nowNs();
        var draft_toks: [qwen4.MAX_BATCH]u32 = undefined;
        model.copyTailToMtpIn(0);
        try model.mtpDraftChain(&.{anchor}, 1, &draft_toks);
        var cur_draft: u32 = draft_toks[0];
        draft_ns_sum += nowNs() - td0;

        while (gen_ids.items.len < max_tokens) {
            const pos0 = model.pos;
            const tv0 = nowNs();
            const vr = try model.stepVerifyAndDraft(anchor, cur_draft);
            verify_ns_sum += nowNs() - tv0;

            rounds += 1;
            total_drafted += 1;
            if (vr.next_toks[0] == cur_draft) {
                total_accepted += 1;
                model.commitFastAccept(pos0, 2);
                model.mtp_pos = pos0 + 2;
                if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, cur_draft);
                if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, vr.next_toks[1]);
                anchor = vr.next_toks[1];
                cur_draft = vr.spec_next_draft;
            } else {
                const bonus = vr.next_toks[0];
                model.mtp_pos = pos0;
                if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
                anchor = bonus;
                if (gen_ids.items.len < max_tokens) {
                    const td1 = nowNs();
                    try model.mtpCommitAndDraft(pos0, 2, 1, &.{bonus}, 1, &draft_toks);
                    cur_draft = draft_toks[0];
                    draft_ns_sum += nowNs() - td1;
                }
            }
            if ((rounds & 15) == 0) _ = model.syncHotExperts();
        }
    } else if ((max_draft == 2 or max_draft == 0) and gen_ids.items.len < max_tokens) {
        const adaptive_mode = (max_draft == 0);
        const init_g: u32 = if (adaptive_mode) 1 else 2;
        const td0 = nowNs();
        var draft_toks: [qwen4.MAX_BATCH]u32 = undefined;
        model.copyTailToMtpIn(0);
        const p0_init = model.pos;
        try model.mtpDraftChain(&.{anchor}, init_g, &draft_toks);
        model.mtp_pos = p0_init;
        var cur_d0: u32 = draft_toks[0];
        var cur_d1: u32 = if (init_g >= 2) draft_toks[1] else 0;
        var cur_gamma: u32 = init_g;
        var consec_acc: u32 = 0;
        var ngram_cooldown: u32 = 0;
        var ngram_miss_streak: u32 = 0;
        var ngram_hit_streak: u32 = 0;
        var lookup_idx = try prompt_lookup.PromptLookupIndex.init(allocator);
        defer lookup_idx.deinit(allocator);
        var all_hist: std.ArrayList(u32) = .empty;
        defer all_hist.deinit(allocator);
        try all_hist.appendSlice(allocator, prompt_ids.items);
        draft_ns_sum += nowNs() - td0;

        while (gen_ids.items.len < max_tokens) {
            const rem: usize = max_tokens - gen_ids.items.len;
            const pos0 = model.pos;

            // Optional zero-cost Multi-Length Suffix Prompt-Lookup Speculative Decoding (adaptive mode == 0, K=4..11!)
            var ng_k: usize = 0;
            var ng_draft: [qwen4.MAX_BATCH]u32 = undefined;
            if (adaptive_mode and ngram_cooldown == 0 and rem >= 5 and all_hist.items.len >= 10) {
                try lookup_idx.indexUpTo(allocator, all_hist.items);
                const min_mlen: usize = if (ngram_hit_streak >= 2) 4 else if (ngram_hit_streak >= 1) 5 else 6;
                const mres = lookup_idx.match(all_hist.items, anchor, min_mlen, 7, 11, rem, &ng_draft);
                ng_k = mres.draft_len;
            }
            if (ngram_cooldown > 0) ngram_cooldown -= 1;

            if (ng_k >= 3) {
                var batch_toks: [qwen4.MAX_BATCH]u32 = undefined;
                batch_toks[0] = anchor;
                for (0..ng_k) |j| batch_toks[1 + j] = ng_draft[j];
                const tv0 = nowNs();
                const vr = try model.stepBatch(batch_toks[0 .. ng_k + 1], true, false, true);
                verify_ns_sum += nowNs() - tv0;

                var n_acc: u32 = 0;
                while (n_acc < ng_k and vr.next_toks[n_acc] == ng_draft[n_acc]) : (n_acc += 1) {}
                const keep: u32 = n_acc + 1;
                const bonus: u32 = vr.next_toks[n_acc];
                rounds += 1;
                total_drafted += @intCast(ng_k);
                total_accepted += n_acc;
                if (n_acc < 3) {
                    const shift: u5 = @intCast(@min(ngram_miss_streak, 3));
                    ngram_cooldown = @as(u32, 8) << shift;
                    ngram_miss_streak += 1;
                    ngram_hit_streak = 0;
                } else {
                    ngram_miss_streak = 0;
                    ngram_hit_streak += 1;
                }

                try all_hist.append(allocator, anchor);
                for (0..n_acc) |j| {
                    try all_hist.append(allocator, ng_draft[j]);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, ng_draft[j]);
                }
                if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
                anchor = bonus;

                if (gen_ids.items.len < max_tokens) {
                    const td1 = nowNs();
                    var seed_buf: [qwen4.MAX_BATCH]u32 = undefined;
                    for (0..n_acc) |j| {
                        model.copyTrunkHyperToMtpIn(j, j);
                        seed_buf[j] = ng_draft[j];
                    }
                    model.copyTrunkHyperToMtpIn(n_acc, n_acc);
                    seed_buf[n_acc] = bonus;
                    model.mtp_pos = pos0;
                    const next_g: u32 = 1;
                    try model.mtpCommitAndDraft(pos0, @intCast(ng_k + 1), keep, seed_buf[0..keep], next_g, &draft_toks);
                    model.mtp_pos = pos0 + keep;
                    cur_d0 = draft_toks[0];
                    cur_d1 = if (next_g >= 2) draft_toks[1] else 0;
                    cur_gamma = next_g;
                    draft_ns_sum += nowNs() - td1;
                }
            } else if (cur_gamma == 1) {
                // Keep 1-submit fused gamma=1 in adaptive+ngram mode (1-layer MTP gamma=1 dominates gamma=2!)
                const want_next_g: u32 = 1;
                const tv0 = nowNs();
                const vr = try model.stepVerifyAndDraftN(anchor, cur_d0, want_next_g);
                verify_ns_sum += nowNs() - tv0;

                rounds += 1;
                total_drafted += 1;
                if (vr.next_toks[0] == cur_d0) {
                    total_accepted += 1;
                    consec_acc += 1;
                    model.commitFastAccept(pos0, 2);
                    model.mtp_pos = pos0 + 2;
                    try all_hist.append(allocator, anchor);
                    try all_hist.append(allocator, cur_d0);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, cur_d0);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, vr.next_toks[1]);
                    anchor = vr.next_toks[1];
                    cur_d0 = vr.spec_next_draft;
                    if (want_next_g == 2) {
                        cur_d1 = vr.spec_next_draft2;
                        cur_gamma = 2;
                    }
                } else {
                    consec_acc = 0;
                    const bonus = vr.next_toks[0];
                    model.mtp_pos = pos0;
                    try all_hist.append(allocator, anchor);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
                    anchor = bonus;
                    if (gen_ids.items.len < max_tokens) {
                        const td1 = nowNs();
                        try model.mtpCommitAndDraft(pos0, 2, 1, &.{bonus}, 1, &draft_toks);
                        model.mtp_pos = pos0 + 1;
                        cur_d0 = draft_toks[0];
                        cur_gamma = 1;
                        draft_ns_sum += nowNs() - td1;
                    }
                }
            } else {
                // 1-Submit Fused gamma=2 (S=3 verify + 2-step MTP draft in ONE Vulkan submit!)
                const tv0 = nowNs();
                const vr = try model.stepVerifyAndDraft2(anchor, cur_d0, cur_d1, 2);
                verify_ns_sum += nowNs() - tv0;

                rounds += 1;
                total_drafted += 2;
                if (vr.next_toks[0] == cur_d0 and vr.next_toks[1] == cur_d1) {
                    total_accepted += 2;
                    consec_acc += 2;
                    model.commitFastAccept(pos0, 3);
                    model.mtp_pos = pos0 + 3;
                    try all_hist.append(allocator, anchor);
                    try all_hist.append(allocator, cur_d0);
                    try all_hist.append(allocator, cur_d1);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, cur_d0);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, cur_d1);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, vr.next_toks[2]);
                    anchor = vr.next_toks[2];
                    cur_d0 = vr.spec_next_draft;
                    cur_d1 = vr.spec_next_draft2;
                } else if (vr.next_toks[0] == cur_d0) {
                    total_accepted += 1;
                    consec_acc = if (adaptive_mode) 2 else consec_acc;
                    const bonus = vr.next_toks[1];
                    model.mtp_pos = pos0;
                    try all_hist.append(allocator, anchor);
                    try all_hist.append(allocator, cur_d0);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, cur_d0);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
                    anchor = bonus;
                    if (gen_ids.items.len < max_tokens) {
                        const td1 = nowNs();
                        const next_g: u32 = if (adaptive_mode) 1 else 2;
                        try model.mtpCommitAndDraft(pos0, 3, 2, &.{ cur_d0, bonus }, next_g, &draft_toks);
                        model.mtp_pos = pos0 + 2;
                        cur_d0 = draft_toks[0];
                        cur_d1 = if (next_g >= 2) draft_toks[1] else 0;
                        cur_gamma = next_g;
                        draft_ns_sum += nowNs() - td1;
                    }
                } else {
                    consec_acc = 0;
                    const bonus = vr.next_toks[0];
                    model.mtp_pos = pos0;
                    try all_hist.append(allocator, anchor);
                    if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
                    anchor = bonus;
                    if (gen_ids.items.len < max_tokens) {
                        const td1 = nowNs();
                        const next_g: u32 = if (adaptive_mode) 1 else 2;
                        try model.mtpCommitAndDraft(pos0, 3, 1, &.{bonus}, next_g, &draft_toks);
                        model.mtp_pos = pos0 + 1;
                        cur_d0 = draft_toks[0];
                        cur_d1 = if (next_g >= 2) draft_toks[1] else 0;
                        cur_gamma = next_g;
                        draft_ns_sum += nowNs() - td1;
                    }
                }
            }
            if ((rounds & 15) == 0) _ = model.syncHotExperts();
        }
    } else while (gen_ids.items.len < max_tokens) {
        const rem: u32 = @intCast(max_tokens - gen_ids.items.len);
        const num_draft: u32 = @min(max_draft, if (rem > 1) rem - 1 else 1);

        // A. Single-submit fused (prev commitSpec || chained MTP draft)! Hides ~0.60 ms commit behind draft!
        const td0 = nowNs();
        var draft_toks: [qwen4.MAX_BATCH]u32 = undefined;
        var seed_buf: [2]u32 = undefined;
        const seed: []const u32 = if (!all_accepted) blk: {
            model.copyTailToMtpIn(0);
            seed_buf[0] = anchor;
            break :blk seed_buf[0..1];
        } else blk: {
            seed_buf = .{ prev_last_draft, anchor };
            break :blk seed_buf[0..2];
        };
        if (pending_commit) |pc| {
            try model.mtpCommitAndDraft(pc.pos0, pc.S, pc.keep, seed, num_draft, &draft_toks);
            pending_commit = null;
        } else {
            try model.mtpDraftChain(seed, num_draft, &draft_toks);
        }
        draft_ns_sum += nowNs() - td0;

        // B. Batched target verify S = num_draft + 1 (ZERO 1 GB GDN rollback snapshots!)
        var verify_toks: [qwen4.MAX_BATCH]u32 = undefined;
        verify_toks[0] = anchor;
        for (0..num_draft) |k| verify_toks[1 + k] = draft_toks[k];
        const pos0 = model.pos;

        const tv0 = nowNs();
        const vr = try model.stepBatch(verify_toks[0 .. num_draft + 1], true, false, true);
        verify_ns_sum += nowNs() - tv0;

        // C. Exact greedy accept check
        var n_acc: u32 = 0;
        while (n_acc < num_draft and vr.next_toks[n_acc] == draft_toks[n_acc]) : (n_acc += 1) {}
        const keep: u32 = n_acc + 1;
        const bonus: u32 = vr.next_toks[n_acc];

        // D. Defer GDN+PLE commit to fuse concurrently into next round's MTP draft; update O(1) MTP hidden state now!
        const tc0 = nowNs();
        pending_commit = .{ .pos0 = pos0, .S = num_draft + 1, .keep = keep };
        if (n_acc == num_draft) {
            model.copyTrunkHyperToMtpIn(num_draft - 1, 0);
            model.copyTrunkHyperToMtpIn(num_draft, 1);
            prev_last_draft = draft_toks[num_draft - 1];
            all_accepted = true;
        } else {
            model.mtp_pos = pos0 + n_acc;
            model.saveTrunkTail(n_acc);
            all_accepted = false;
        }
        commit_ns_sum += nowNs() - tc0;

        // Emit accepted draft tokens + bonus token
        for (0..n_acc) |k| {
            if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, draft_toks[k]);
        }
        if (gen_ids.items.len < max_tokens) try gen_ids.append(allocator, bonus);
        anchor = bonus;
        rounds += 1;
        total_drafted += num_draft;
        total_accepted += n_acc;
        if ((rounds & 15) == 0) _ = model.syncHotExperts();
    }
    if (pending_commit) |pc| {
        const tc0 = nowNs();
        try model.commitSpec(pc.pos0, pc.S, pc.keep);
        commit_ns_sum += nowNs() - tc0;
    }

    const dec_ns = nowNs() - t_dec0;
    const dec_tokens = if (max_tokens > 1) max_tokens - 1 else 1;
    const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
    const dec_tps = (@as(f64, @floatFromInt(dec_tokens)) * 1e9) / @as(f64, @floatFromInt(@max(dec_ns, 1)));
    const avg_emit = @as(f64, @floatFromInt(dec_tokens)) / @as(f64, @floatFromInt(@max(rounds, 1)));
    const acc_pct = 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(@max(total_drafted, 1)));

    std.debug.print("Prefill ({d} tok): {d:.2} ms ({d:.1} tok/s)\n", .{
        prompt_ids.items.len,
        pre_ms,
        @as(f64, @floatFromInt(prompt_ids.items.len)) * 1000.0 / @max(pre_ms, 0.001),
    });
    std.debug.print("Qwen4 MTP Decode ({d} tok, gamma={d}, {d} rounds): {d:.2} ms -> {d:.2} tok/s ({d:.2} ms/tok) | hot_vram={d:.1}%\n", .{
        dec_tokens,
        max_draft,
        rounds,
        dec_ms,
        dec_tps,
        dec_ms / @as(f64, @floatFromInt(dec_tokens)),
        model.hotExpertHitRatePct(),
    });
    std.debug.print("  accept={d}/{d} ({d:.1}%), avg_emit={d:.2} tok/round | draft={d:.2} ms/rd, verify={d:.2} ms/rd, commit={d:.2} ms/rd\n", .{
        total_accepted,
        total_drafted,
        acc_pct,
        avg_emit,
        @as(f64, @floatFromInt(draft_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(verify_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
        @as(f64, @floatFromInt(commit_ns_sum)) / 1e6 / @as(f64, @floatFromInt(@max(rounds, 1))),
    });
    std.debug.print("Generated IDs:", .{});
    for (gen_ids.items) |id| {
        std.debug.print(" {d}", .{id});
    }
    std.debug.print("\n", .{});
}

fn cmdAneInfo() !void {
    var lib = try ane_ctx.AneLib.open();
    defer lib.close();
    std.debug.print("nanovk Dual-ANE Device Info (libane.so):\n", .{});
    var found: u32 = 0;
    for (0..2) |id| {
        if (lib.probeDevice(@intCast(id))) |info| {
            const st = ane_ctx.readStats(@intCast(id));
            std.debug.print("  /dev/accel/accel{d}: abi_major={d}, chip_family={d}, hw_jobs={d}, hw_busy={d:.3} ms\n", .{
                id,
                info.abi_major,
                info.chip_family,
                st.jobs,
                @as(f64, @floatFromInt(st.busy_ns)) / 1e6,
            });
            found += 1;
        }
    }
    if (found == 0) std.debug.print("  No ANE devices detected.\n", .{});
}

fn cmdAneBench(allocator: std.mem.Allocator, anec_path: []const u8, iters: u32, gflops_per_call: f64) !void {
    var lib = try ane_ctx.AneLib.open();
    defer lib.close();

    std.debug.print("=== nanovk Dual-ANE + Borealis GPU Contention Benchmark ===\n", .{});
    std.debug.print("Program: {s} | iters={d} | GFLOPs/call={d:.4}\n", .{ anec_path, iters, gflops_per_call });

    var p0 = try ane_ctx.AneProg.load(allocator, &lib, anec_path, 0);
    defer p0.deinit();
    var p1 = try ane_ctx.AneProg.load(allocator, &lib, anec_path, 1);
    defer p1.deinit();

    const in_sz = p0.srcSize(0);
    const out_sz = p0.dstSize(0);
    std.debug.print("Surfaces: src0={d} B, dst0={d} B (loaded on accel0 & accel1)\n", .{ in_sz, out_sz });

    // Fill deterministic non-zero FP16 pattern directly into zero-copy DMA surfaces
    const in0 = try p0.srcMappedSlice(0);
    const in1 = try p1.srcMappedSlice(0);
    const pat = [_]u16{ 0x3800, 0x3C00, 0xB800, 0x3400, 0x3A00, 0xB400, 0x3600, 0x3E00 }; // 0.5, 1.0, -0.5, 0.25, ...
    const in0_u16: [*]u16 = @ptrCast(@alignCast(in0.ptr));
    const in1_u16: [*]u16 = @ptrCast(@alignCast(in1.ptr));
    for (0..(in0.len / 2)) |i| {
        const v = pat[i & 7];
        in0_u16[i] = v;
        in1_u16[i] = v;
    }

    // Warmup & cross-die bit-exact check
    for (0..3) |_| {
        try p0.exec();
        try p1.exec();
    }
    const ref_out = try allocator.alloc(u8, @intCast(out_sz));
    defer allocator.free(ref_out);
    const d0_map = try p0.dstMappedSlice(0);
    const d1_map = try p1.dstMappedSlice(0);
    @memcpy(ref_out, d0_map);
    const die_match = std.mem.eql(u8, d0_map, d1_map);
    std.debug.print("Cross-die parity (accel0 vs accel1): {s}\n", .{if (die_match) "BIT-EXACT" else "MISMATCH"});

    // Stage 1: accel0 solo
    const s0_a = ane_ctx.readStats(0);
    const t0_a = nowNs();
    for (0..iters) |_| try p0.exec();
    const dt0_ns = nowNs() - t0_a;
    const s0_b = ane_ctx.readStats(0);
    const wall0_ms = @as(f64, @floatFromInt(dt0_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const hw0_ms = @as(f64, @floatFromInt(s0_b.busy_ns - s0_a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const tf0 = if (gflops_per_call > 0.0) gflops_per_call / wall0_ms else 0.0;
    std.debug.print("Stage 1 [accel0 solo]:      wall={d:6.3} ms/call | hw_busy={d:6.3} ms/call | jobs=+{d} | {d:5.2} TFLOPS\n", .{
        wall0_ms, hw0_ms, s0_b.jobs - s0_a.jobs, tf0,
    });

    // Stage 2: accel1 solo
    const s1_a = ane_ctx.readStats(1);
    const t1_a = nowNs();
    for (0..iters) |_| try p1.exec();
    const dt1_ns = nowNs() - t1_a;
    const s1_b = ane_ctx.readStats(1);
    const wall1_ms = @as(f64, @floatFromInt(dt1_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const hw1_ms = @as(f64, @floatFromInt(s1_b.busy_ns - s1_a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const tf1 = if (gflops_per_call > 0.0) gflops_per_call / wall1_ms else 0.0;
    std.debug.print("Stage 2 [accel1 solo]:      wall={d:6.3} ms/call | hw_busy={d:6.3} ms/call | jobs=+{d} | {d:5.2} TFLOPS\n", .{
        wall1_ms, hw1_ms, s1_b.jobs - s1_a.jobs, tf1,
    });

    // Stage 3: Dual-ANE concurrent (accel0 + accel1 in 2 threads!)
    const AneWorker = struct {
        fn run(prog: *const ane_ctx.AneProg, n: u32, err_flag: *std.atomic.Value(u32)) void {
            for (0..n) |_| {
                prog.exec() catch {
                    err_flag.store(1, .release);
                    return;
                };
            }
        }
    };

    var err0 = std.atomic.Value(u32).init(0);
    var err1 = std.atomic.Value(u32).init(0);
    const d3_0a = ane_ctx.readStats(0);
    const d3_1a = ane_ctx.readStats(1);
    const t3_a = nowNs();
    const th0 = try std.Thread.spawn(.{}, AneWorker.run, .{ &p0, iters, &err0 });
    const th1 = try std.Thread.spawn(.{}, AneWorker.run, .{ &p1, iters, &err1 });
    th0.join();
    th1.join();
    const dt3_ns = nowNs() - t3_a;
    const d3_0b = ane_ctx.readStats(0);
    const d3_1b = ane_ctx.readStats(1);
    if (err0.load(.acquire) != 0 or err1.load(.acquire) != 0) return error.AneExecFailed;

    const dual_pair_ms = @as(f64, @floatFromInt(dt3_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const dual_hw0_ms = @as(f64, @floatFromInt(d3_0b.busy_ns - d3_0a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const dual_hw1_ms = @as(f64, @floatFromInt(d3_1b.busy_ns - d3_1a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const dual_tf = if (gflops_per_call > 0.0) (2.0 * gflops_per_call) / dual_pair_ms else 0.0;
    const par_scale = (wall0_ms + wall1_ms) / dual_pair_ms;
    std.debug.print("Stage 3 [Dual-ANE solo]:    wall={d:6.3} ms/pair | hw0={d:6.3} ms, hw1={d:6.3} ms | {d:5.2} TFLOPS ({d:.2}x scaling)\n", .{
        dual_pair_ms, dual_hw0_ms, dual_hw1_ms, dual_tf, par_scale,
    });

    // Stage 4: Borealis Vulkan GPU 512 MiB DRAM flood solo vs concurrent with Dual-ANE!
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();
    const mb: u64 = 512;
    const bytes = mb * 1024 * 1024;
    const num_vec4: u32 = @intCast(bytes / 16);
    const src_buf = try ctx.allocBuf(bytes);
    defer ctx.freeBuf(src_buf);
    const dst_buf = try ctx.allocBuf(bytes);
    defer ctx.freeBuf(dst_buf);
    @memset(src_buf.slice(), 0x5A);
    @memset(dst_buf.slice(), 0);
    const pipe = try ctx.createPipeline(&spv_membw, @sizeOf(MembwPush));
    defer ctx.destroyPipeline(pipe);

    const wg_count: u32 = @min((num_vec4 + 255) / 256, 65535);
    const pc = MembwPush{
        .src_addr = src_buf.addr,
        .dst_addr = dst_buf.addr,
        .num_vec4 = num_vec4,
        .stride_vec4 = wg_count * 256,
    };

    // GPU solo baseline (10 x 512 MiB = 10 GiB traffic)
    var b = ctx.batch();
    try b.begin();
    b.dispatch(pipe, &pc, wg_count, 1, 1);
    try b.submitAndWait();

    const gpu_solo_iters: u32 = 12;
    const tg0 = nowNs();
    for (0..gpu_solo_iters) |_| {
        try b.begin();
        b.dispatch(pipe, &pc, wg_count, 1, 1);
        try b.submitAndWait();
    }
    const gpu_solo_ns = nowNs() - tg0;
    const gpu_solo_gbs = (@as(f64, @floatFromInt(gpu_solo_iters)) * @as(f64, @floatFromInt(bytes)) * 2.0) / @as(f64, @floatFromInt(gpu_solo_ns));
    std.debug.print("Stage 4a [Borealis GPU solo]:       {d:6.1} GB/s (512 MiB BDA R+W)\n", .{gpu_solo_gbs});

    // Run Dual-ANE (iters on EACH die) WHILE Borealis GPU blasts 512 MiB DRAM bandwidth continuously!
    const GpuFlood = struct {
        fn run(
            vctx: *const vk_ctx.VkCtx,
            vpipe: vk_ctx.ComputePipeline,
            vpc: MembwPush,
            vwg: u32,
            stop_flag: *std.atomic.Value(u32),
            iters_done: *std.atomic.Value(u64),
            ns_elapsed: *std.atomic.Value(u64),
        ) void {
            var batch = vctx.batch();
            var count: u64 = 0;
            const start = nowNs();
            while (stop_flag.load(.acquire) == 0) {
                batch.begin() catch break;
                batch.dispatch(vpipe, &vpc, vwg, 1, 1);
                batch.submitAndWait() catch break;
                count += 1;
            }
            ns_elapsed.store(nowNs() - start, .release);
            iters_done.store(count, .release);
        }
    };

    var stop_gpu = std.atomic.Value(u32).init(0);
    var gpu_cnt = std.atomic.Value(u64).init(0);
    var gpu_ns = std.atomic.Value(u64).init(1);
    err0.store(0, .release);
    err1.store(0, .release);

    const th_gpu = try std.Thread.spawn(.{}, GpuFlood.run, .{ &ctx, pipe, pc, wg_count, &stop_gpu, &gpu_cnt, &gpu_ns });
    // Brief head start so GPU DRAM flood is already saturating the memory fabric when ANEs start
    _ = c.usleep(5000);

    const d4_0a = ane_ctx.readStats(0);
    const d4_1a = ane_ctx.readStats(1);
    const t4_a = nowNs();
    const th4_0 = try std.Thread.spawn(.{}, AneWorker.run, .{ &p0, iters, &err0 });
    const th4_1 = try std.Thread.spawn(.{}, AneWorker.run, .{ &p1, iters, &err1 });
    th4_0.join();
    th4_1.join();
    const dt4_ns = nowNs() - t4_a;
    const d4_0b = ane_ctx.readStats(0);
    const d4_1b = ane_ctx.readStats(1);

    stop_gpu.store(1, .release);
    th_gpu.join();
    if (err0.load(.acquire) != 0 or err1.load(.acquire) != 0) return error.AneExecFailed;

    const conc_pair_ms = @as(f64, @floatFromInt(dt4_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const conc_hw0_ms = @as(f64, @floatFromInt(d4_0b.busy_ns - d4_0a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const conc_hw1_ms = @as(f64, @floatFromInt(d4_1b.busy_ns - d4_1a.busy_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
    const conc_tf = if (gflops_per_call > 0.0) (2.0 * gflops_per_call) / conc_pair_ms else 0.0;
    const gpu_conc_gbs = (@as(f64, @floatFromInt(gpu_cnt.load(.acquire))) * @as(f64, @floatFromInt(bytes)) * 2.0) / @as(f64, @floatFromInt(@max(gpu_ns.load(.acquire), 1)));

    const ane_delta_pct = 100.0 * (conc_pair_ms - dual_pair_ms) / dual_pair_ms;
    const gpu_delta_pct = 100.0 * (gpu_conc_gbs - gpu_solo_gbs) / gpu_solo_gbs;
    const post_match0 = std.mem.eql(u8, ref_out, try p0.dstMappedSlice(0));
    const post_match1 = std.mem.eql(u8, ref_out, try p1.dstMappedSlice(0));

    std.debug.print("Stage 4b [Dual-ANE + GPU 512M flood]:\n", .{});
    std.debug.print("  Dual-ANE: wall={d:6.3} ms/pair ({s}{d:.1}%) | hw0={d:6.3} ms, hw1={d:6.3} ms | {d:5.2} TFLOPS\n", .{
        conc_pair_ms, if (ane_delta_pct >= 0) "+" else "", ane_delta_pct, conc_hw0_ms, conc_hw1_ms, conc_tf,
    });
    std.debug.print("  GPU BDA:  {d:6.1} GB/s ({s}{d:.1}%, {d}x 512 MiB dispatches during ANE run)\n", .{
        gpu_conc_gbs, if (gpu_delta_pct >= 0) "+" else "", gpu_delta_pct, gpu_cnt.load(.acquire),
    });
    std.debug.print("  Post-contention bit-exact check: accel0={s}, accel1={s}\n", .{
        if (post_match0) "EXACT" else "DIFF",
        if (post_match1) "EXACT" else "DIFF",
    });
}

fn cmdQwen4Dflash2(allocator: std.mem.Allocator, model_dir: []const u8, dflash2_dir: []const u8, ids_csv: []const u8, max_tok: u32, p_min: f32, max_draft: usize) !void {
    const t_load0 = nowNs();
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    var model = try qwen4.Qwen4Model.init(allocator, &ctx, model_dir, 4096);
    defer model.deinit();
    model.startPleBackgroundWarmup();
    if (std.c.getenv("NANOVK_WAIT_PLE") != null) model.waitPleWarmup();

    var drafter = try qwen4_dflash2.DFlash2Drafter.load(allocator, &ctx, dflash2_dir, 4096);
    defer drafter.deinit();
    model.dflash_tap_addr = drafter.tapAddr();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(allocator);
    var it = std.mem.splitScalar(u8, ids_csv, ',');
    while (it.next()) |tok_str| {
        if (tok_str.len == 0) continue;
        try prompt.append(allocator, try std.fmt.parseInt(u32, tok_str, 10));
    }
    if (prompt.items.len == 0) return error.EmptyPrompt;

    // 1. Prompt prefill + DFlash2 context KV injection
    const t_pf0 = nowNs();
    var next_tok: u32 = 0;
    var off: usize = 0;
    while (off < prompt.items.len) {
        const chunk_len: usize = @min(qwen4.MAX_BATCH, prompt.items.len - off);
        const pos0 = model.pos;
        const is_last = (off + chunk_len == prompt.items.len);
        const r = try model.stepBatch(prompt.items[off .. off + chunk_len], is_last, false, false);
        try drafter.inject(pos0, @intCast(chunk_len));
        if (is_last) next_tok = r.next_toks[chunk_len - 1];
        off += chunk_len;
    }
    const pf_ms = @as(f64, @floatFromInt(nowNs() - t_pf0)) / 1e6;

    var gen: std.ArrayList(u32) = .empty;
    defer gen.deinit(allocator);
    try gen.append(allocator, next_tok);

    const t_gen0 = nowNs();
    var rounds: u64 = 0;
    var total_drafted: u64 = 0;
    var total_accepted: u64 = 0;
    var verify_ns: u64 = 0;
    var draft_ns: u64 = 0;
    var sel_ns: u64 = 0;

    // Initial block-8 draft from first generated token
    const td0 = nowNs();
    var sel = try drafter.draft(&model, next_tok, model.pos, p_min, max_draft);
    draft_ns += nowNs() - td0;

    var cur_tok: u32 = next_tok;
    while (gen.items.len < max_tok) {
        const pos0 = model.pos;
        const n_dft = sel.len;
        const S_ver: usize = 1 + n_dft;
        var verify_in: [qwen4_dflash2.BLOCK_SIZE]u32 = undefined;
        verify_in[0] = cur_tok;
        for (0..n_dft) |i| verify_in[1 + i] = sel.toks[i];

        const tv0 = nowNs();
        const vr = try model.stepBatch(verify_in[0..S_ver], true, false, true);
        verify_ns += nowNs() - tv0;

        rounds += 1;
        total_drafted += n_dft;

        var acc: usize = 0;
        while (acc < n_dft and vr.next_toks[acc] == sel.toks[acc]) : (acc += 1) {
            if (gen.items.len < max_tok) try gen.append(allocator, sel.toks[acc]);
        }
        total_accepted += acc;

        const bonus_tok = vr.next_toks[acc];
        if (gen.items.len < max_tok) try gen.append(allocator, bonus_tok);
        const keep: u32 = @intCast(acc + 1);

        if (gen.items.len < max_tok) {
            // Fused single-submit: target commitSpec + DFlash2 KV inject + DFlash2 block-8 draft!
            const tcd0 = nowNs();
            var b = ctx.batch();
            try b.begin();
            model.recordCommitSpec(&b, pos0, @intCast(S_ver), keep);
            drafter.recordInject(&b, pos0, keep);
            b.barrier();
            drafter.recordDraft(&b, &model, bonus_tok, pos0 + keep, max_draft);
            try b.submitAndWait();
            const tcd1 = nowNs();
            sel = drafter.selectDraftTokens(bonus_tok, p_min, max_draft);
            const tcd2 = nowNs();
            draft_ns += tcd1 - tcd0;
            sel_ns += tcd2 - tcd1;
        }
        cur_tok = bonus_tok;
    }

    const gen_s = @as(f64, @floatFromInt(nowNs() - t_gen0)) / 1e9;
    const decode_toks = if (gen.items.len > 1) gen.items.len - 1 else 0;
    const tps = @as(f64, @floatFromInt(decode_toks)) / gen_s;
    const acc_rate = if (total_drafted > 0) 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)) else 0.0;
    const tok_per_rd = if (rounds > 0) @as(f64, @floatFromInt(decode_toks)) / @as(f64, @floatFromInt(rounds)) else 0.0;
    const avg_s = if (rounds > 0) @as(f64, @floatFromInt(total_drafted + rounds)) / @as(f64, @floatFromInt(rounds)) else 0.0;

    std.debug.print("Qwen4-35B-A3B DFlash2 (block=8, p_min={d:.2}, max_d={d}): load={d:.2}s | prefill({d} tok)={d:.1}ms | decode({d} tok)={d:.2}s ({d:.2} tok/s)\n", .{
        p_min, max_draft, load_s, prompt.items.len, pf_ms, decode_toks, gen_s, tps,
    });
    std.debug.print("  rounds={d} | avg_S={d:.2} | accepted={d}/{d} ({d:.1}%, {d:.2} tok/rd) | verify={d:.2}ms/rd | commit+inj+draft={d:.2}ms/rd | sel={d:.3}ms/rd\n", .{
        rounds,
        avg_s,
        total_accepted,
        total_drafted,
        acc_rate,
        tok_per_rd,
        if (rounds > 0) @as(f64, @floatFromInt(verify_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)) else 0.0,
        if (rounds > 0) @as(f64, @floatFromInt(draft_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)) else 0.0,
        if (rounds > 0) @as(f64, @floatFromInt(sel_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)) else 0.0,
    });
    std.debug.print("Generated IDs:", .{});
    for (gen.items) |id| std.debug.print(" {d}", .{id});
    std.debug.print("\n", .{});
}

fn cmdQwen4PrefillBench(allocator: std.mem.Allocator, model_dir: []const u8, anec_dir_opt: ?[]const u8) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const t_load0 = nowNs();
    var model = try qwen4.Qwen4Model.init(allocator, &ctx, model_dir, 4096);
    defer model.deinit();
    model.startPleBackgroundWarmup();
    if (std.c.getenv("NANOVK_WAIT_PLE") != null) model.waitPleWarmup();
    const load_s = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e9;

    var ane_lib_opt: ?ane_ctx.AneLib = null;
    var ane_bank_opt: ?qwen4_ane.AneSharedExpertBank = null;
    defer if (ane_lib_opt) |*al| al.close();
    defer if (ane_bank_opt) |*ab| ab.deinit();

    if (anec_dir_opt) |anec_dir| {
        const t_ane0 = nowNs();
        ane_lib_opt = try ane_ctx.AneLib.open();
        ane_bank_opt = try qwen4_ane.AneSharedExpertBank.init(allocator, &ane_lib_opt.?, anec_dir);
        const ane_bank = ane_bank_opt.?;
        const ane_load_s = @as(f64, @floatFromInt(nowNs() - t_ane0)) / 1e9;
        const handles: u32 = 160 +
            @as(u32, if (ane_bank.has_gdn_z) 60 else 0) +
            @as(u32, if (ane_bank.has_gdn_out) 60 else 0) +
            @as(u32, if (ane_bank.has_gdn_qkv) 30 else 0) +
            @as(u32, if (ane_bank.has_attn_split) 40 else if (ane_bank.has_attn_q) 20 else 0) +
            @as(u32, if (ane_bank.has_attn_o) 20 else 0);
        std.debug.print("Loaded Qwen4 ({d:.2} s) + Dual-ANE bank ({d:.2} s: SE=1 gdn_z={d} gdn_out={d} gdn_qkv={d} attn_q={d} attn_split={d} attn_o={d}, {d} handles)\n", .{
            load_s,
            ane_load_s,
            @intFromBool(ane_bank.has_gdn_z),
            @intFromBool(ane_bank.has_gdn_out),
            @intFromBool(ane_bank.has_gdn_qkv),
            @intFromBool(ane_bank.has_attn_q),
            @intFromBool(ane_bank.has_attn_split),
            @intFromBool(ane_bank.has_attn_o),
            handles,
        });
    } else {
        std.debug.print("Loaded Qwen4 ({d:.2} s, GPU-only prefill benchmark)\n", .{load_s});
    }

    // Deterministic 512-token prompt (repeating realistic ChatML + code tokens)
    const base_seq = [_]u32{
        248045, 846, 198, 7734, 264, 4101, 12654, 7873, 314, 3841, 6646, 440, 913, 31144, 321, 264,
        9522, 4479, 889, 13, 760, 1156, 369, 9859, 264, 4145, 33633, 3296, 25, 328, 3710, 369,
    };
    var prompt: [512]u32 = undefined;
    for (0..512) |i| prompt[i] = base_seq[i % base_seq.len];
    // End cleanly with ChatML assistant turn
    prompt[508] = 248046;
    prompt[509] = 198;
    prompt[510] = 248045;
    prompt[511] = 74455;

    // Warmup PLE pages, GPU pipelines, & HotExpertCache
    model.resetCache();
    _ = try model.prefillChunk(&prompt, true, false, null);
    _ = model.syncHotExperts();

    // 1. Baseline: S=16 chunked GPU-only (31x16 + 15 + 1 so S=1 writes exact logits_f32!)
    model.resetCache();
    const t16_0 = nowNs();
    var tok_s16: u32 = 0;
    var off: usize = 0;
    while (off < 511) {
        const n: usize = @min(16, 511 - off);
        _ = try model.stepBatch(prompt[off .. off + n], false, false, false);
        off += n;
    }
    const r_last = try model.stepBatch(prompt[511..512], true, true, false);
    tok_s16 = r_last.next_toks[0];
    const ms_s16 = @as(f64, @floatFromInt(nowNs() - t16_0)) / 1e6;
    const logits_s16 = try allocator.dupe(f32, model.logitsF32Slice());
    defer allocator.free(logits_s16);

    // 2. GPU-only S=512 single-submit prefill (mean of 3 runs)
    var gpu512_ms_sum: f64 = 0.0;
    var gpu512_ple_sum: f64 = 0.0;
    var tok_gpu512: u32 = 0;
    for (0..3) |_| {
        model.resetCache();
        const r = try model.prefillChunk(&prompt, true, true, null);
        gpu512_ms_sum += r.total_ms;
        gpu512_ple_sum += r.ple_ms;
        tok_gpu512 = r.next_tok;
    }
    const ms_gpu512 = gpu512_ms_sum / 3.0;
    const logits_gpu512 = try allocator.dupe(f32, model.logitsF32Slice());
    defer allocator.free(logits_gpu512);

    const cosSim = struct {
        fn f(a: []const f32, b: []const f32) struct { cos: f64, max_abs: f32 } {
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var mx: f32 = 0.0;
            for (a, b) |x, y| {
                dot += @as(f64, x) * @as(f64, y);
                na += @as(f64, x) * @as(f64, x);
                nb += @as(f64, y) * @as(f64, y);
                const d = @abs(x - y);
                if (d > mx) mx = d;
            }
            return .{ .cos = dot / (@sqrt(na) * @sqrt(nb) + 1e-12), .max_abs = mx };
        }
    }.f;

    const cmp_g = cosSim(logits_s16, logits_gpu512);

    if (ane_bank_opt == null) {
        std.debug.print("\n=== Qwen4-35B-A3B 512-Token Prefill Benchmark ===\n", .{});
        std.debug.print("1. GPU-only S=16x32:          {d:7.2} ms ({d:6.1} tok/s) | next_tok={d}\n", .{
            ms_s16, 512000.0 / ms_s16, tok_s16,
        });
        std.debug.print("2. GPU-only S=512 (1 submit): {d:7.2} ms ({d:6.1} tok/s) | ple={d:.2} ms | next_tok={d} | vs S=16 cos={d:.6}, max_abs={d:.4}\n", .{
            ms_gpu512, 512000.0 / ms_gpu512, gpu512_ple_sum / 3.0, tok_gpu512, cmp_g.cos, cmp_g.max_abs,
        });
        try model.profilePrefill512();
        return;
    }

    const ane_bank = ane_bank_opt.?;
    // Quick sanity check: compare Dual-ANE vs GPU Shared Expert on layer 0 directly using the live mixed buffer!
    {
        const ps = model.prefill_scratch.?;
        const pl = model.psl;
        const mixed_host: [*]const u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.mixed))));
        const sh_gpu_host: [*]const u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.sh_out))));
        const ane_tmp = try allocator.alloc(u16, 512 * 2048);
        defer allocator.free(ane_tmp);
        // Note: ps.mapped currently holds layer 39's mixed & sh_out! Test layer 39 directly!
        try ane_bank.runLayer512(39, mixed_host, ane_tmp.ptr);
        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        var mx: f32 = 0.0;
        var n_nan: usize = 0;
        for (2048..512 * 2048) |i| {
            const a: f32 = @bitCast(@as(u32, sh_gpu_host[i]) << 16);
            const b: f32 = @bitCast(@as(u32, ane_tmp[i]) << 16);
            if (std.math.isNan(b) or std.math.isInf(b)) {
                n_nan += 1;
                continue;
            }
            dot += @as(f64, a) * @as(f64, b);
            na += @as(f64, a) * @as(f64, a);
            nb += @as(f64, b) * @as(f64, b);
            const d = @abs(a - b);
            if (d > mx) mx = d;
        }
        std.debug.print("Layer 39 Shared Expert direct check (GPU vs Dual-ANE): cos={d:.6}, max_abs={d:.4}, nan/inf={d}\n", .{
            dot / (@sqrt(na) * @sqrt(nb) + 1e-12), mx, n_nan,
        });
    }

    // 3. GPU + Dual-ANE Shared Expert Concurrent Offload S=512 (mean of 3 runs)
    // Warmup ANE once
    model.resetCache();
    _ = try model.prefillChunk(&prompt, true, false, &ane_bank);

    const st0_a = ane_ctx.readStats(0);
    const st1_a = ane_ctx.readStats(1);
    var ane512_tot: f64 = 0.0;
    var ane512_attn: f64 = 0.0;
    var ane512_ovl: f64 = 0.0;
    var ane512_ane: f64 = 0.0;
    var tok_ane512: u32 = 0;
    for (0..3) |_| {
        model.resetCache();
        const r = try model.prefillChunk(&prompt, true, true, &ane_bank);
        ane512_tot += r.total_ms;
        ane512_attn += r.gpu_attn_ms;
        ane512_ovl += r.overlap_ms;
        ane512_ane += r.ane_wall_ms;
        tok_ane512 = r.next_tok;
    }
    const st0_b = ane_ctx.readStats(0);
    const st1_b = ane_ctx.readStats(1);
    const logits_ane512 = model.logitsF32Slice();

    const cmp_a = cosSim(logits_gpu512, logits_ane512);

    const ms_ane512 = ane512_tot / 3.0;
    const hw0_ms = @as(f64, @floatFromInt(st0_b.busy_ns - st0_a.busy_ns)) / 1e6 / 3.0;
    const hw1_ms = @as(f64, @floatFromInt(st1_b.busy_ns - st1_a.busy_ns)) / 1e6 / 3.0;

    std.debug.print("\n=== Qwen4-35B-A3B 512-Token Prefill Benchmark ===\n", .{});
    std.debug.print("1. GPU-only S=16x32:          {d:7.2} ms ({d:6.1} tok/s) | next_tok={d}\n", .{
        ms_s16, 512000.0 / ms_s16, tok_s16,
    });
    std.debug.print("2. GPU-only S=512 (1 submit): {d:7.2} ms ({d:6.1} tok/s) | ple={d:.2} ms | next_tok={d} | vs S=16 cos={d:.6}, max_abs={d:.4}\n", .{
        ms_gpu512, 512000.0 / ms_gpu512, gpu512_ple_sum / 3.0, tok_gpu512, cmp_g.cos, cmp_g.max_abs,
    });
    std.debug.print("3. GPU + Dual-ANE SE S=512:   {d:7.2} ms ({d:6.1} tok/s) | next_tok={d} | vs GPU512 cos={d:.6}, max_abs={d:.4}\n", .{
        ms_ane512, 512000.0 / ms_ane512, tok_ane512, cmp_a.cos, cmp_a.max_abs,
    });
    std.debug.print("   Overlap breakdown: attn+hc={d:.2} ms, moe+ane_overlap={d:.2} ms (ane_wall={d:.2} ms inside overlap!)\n", .{
        ane512_attn / 3.0, ane512_ovl / 3.0, ane512_ane / 3.0,
    });
    std.debug.print("   Dual-ANE hw telemetry/run: accel0=+{d} jobs ({d:.2} ms busy), accel1=+{d} jobs ({d:.2} ms busy)\n", .{
        (st0_b.jobs - st0_a.jobs) / 3, hw0_ms, (st1_b.jobs - st1_a.jobs) / 3, hw1_ms,
    });
    try model.profilePrefill512();
}

fn cmdQwen4MultiBatchBench(allocator: std.mem.Allocator, model_dir: []const u8, max_slots_arg: u32, gen_toks: u32) !void {
    const max_slots: u32 = @max(@as(u32, 2), @min(max_slots_arg, qwen4.MAX_SLOTS));
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    var model = try qwen4.Qwen4Model.initOptsSlots(allocator, &ctx, model_dir, 4096, false, true, max_slots);
    defer model.deinit();

    // 8 completely distinct prompts of different lengths (proves per-slot pos + KV + GDN + PLE isolation!)
    const prompts = [8][]const u32{
        &.{ 9707, 11, 1246, 525, 498, 30 },
        &.{ 785, 6722, 315, 9625, 374 },
        &.{ 16, 482, 16, 284, 220, 17, 11, 220, 17, 482, 17, 284 },
        &.{ 3838, 374, 279, 4623, 315, 1657, 30 },
        &.{ 755, 264, 4888, 2299, 304, 15221, 13 },
        &.{ 279, 3974, 13876, 39186, 26397, 916, 279, 15678, 5562 },
        &.{ 12802, 279, 1660, 26525, 315, 3014, 13 },
        &.{ 220, 16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11 },
    };

    // 1. Reference solo outputs on Slot 0 for first 16 tokens of each prompt
    const check_n: usize = @min(@as(usize, gen_toks), 16);
    var ref_toks: [8][16]u32 = undefined;
    for (0..max_slots) |si| {
        var cur = try model.prefillSlot(0, prompts[si], null);
        ref_toks[si][0] = cur;
        for (1..check_n) |t| {
            const br = try model.stepBatch(&.{cur}, true, false, false);
            cur = br.next_toks[0];
            ref_toks[si][t] = cur;
        }
        model.scrubSlot(0);
    }

    // 2. Benchmark & verify B = 1, 2, 4, max_slots
    std.debug.print("\n=== Qwen4-35B-A3B Continuous Multi-Slot Batching Benchmark ({d} tok/slot) ===\n", .{gen_toks});
    const batch_sizes = [_]u32{ 1, 2, 4, 8 };
    for (batch_sizes) |B| {
        if (B > max_slots) continue;
        var slots: [8]u32 = undefined;
        var cur_toks: [8]u32 = undefined;
        var gen_out: [8][16]u32 = undefined;

        for (0..B) |i| {
            slots[i] = @intCast(i);
            cur_toks[i] = try model.prefillSlot(@intCast(i), prompts[i], null);
            gen_out[i][0] = cur_toks[i];
        }

        const t0 = nowNs();
        for (1..gen_toks) |t| {
            const br = try model.stepBatchMulti(slots[0..B], cur_toks[0..B]);
            for (0..B) |i| {
                cur_toks[i] = br.next_toks[i];
                if (t < check_n) gen_out[i][t] = cur_toks[i];
            }
        }
        const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        const total_toks: f64 = @floatFromInt(@as(u32, B) * (gen_toks - 1));
        const agg_tps = total_toks * 1000.0 / ms;
        const per_user_tps = agg_tps / @as(f64, @floatFromInt(B));
        const ms_per_step = ms / @as(f64, @floatFromInt(gen_toks - 1));

        var exact_matches: usize = 0;
        const total_checks: usize = @as(usize, B) * check_n;
        for (0..B) |i| {
            for (0..check_n) |t| {
                if (gen_out[i][t] == ref_toks[i][t]) exact_matches += 1;
            }
            model.scrubSlot(@intCast(i));
        }
        std.debug.print("  B={d}: {d:7.1} agg tok/s ({d:5.1} tok/s/user, {d:5.2} ms/step) | parity vs solo={d}/{d}\n", .{
            B, agg_tps, per_user_tps, ms_per_step, exact_matches, total_checks,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len < 2) {
        std.debug.print(
            \\usage: nanovk <command> [args]
            \\commands:
            \\  info                                               Print Borealis Vulkan BDA device capabilities
            \\  membw [mb=256] [iters=20]                          Run pure-BDA memory bandwidth benchmark
            \\  inspect <file.safetensors>                         Zero-copy mmap safetensors inspection
            \\  parity <fixture_dir>                               Run M0 BDA kernels on MLX parity fixtures
            \\  inkling-gen <dir> <ids_csv> <max_tok> [logits.bin] Run Inkling 2 Mini plain decode
            \\  inkling-mtp <dir> <ids_csv> <max_tok> [gamma=3]    Run Inkling 2 Mini 8-token Markov MTP
            \\  inkling-batch-test <dir>                           Verify Inkling 2 S=8 batch/rewind parity + profile
            \\  qwen4-gen <dir> <ids_csv> <max_tok> [logits.bin]   Run Qwen4-35B-A3B plain decode
            \\  qwen4-mtp <dir> <ids_csv> <max_tok> [gamma=1]      Run Qwen4-35B-A3B built-in MTP speculative decode
            \\  qwen4-batch-test <dir>                             Verify Qwen4 S=8/commitSpec parity + profile
            \\  ane-info                                           Probe Dual-ANE devices and kernel stats
            \\  ane-bench <program.anec> [iters=50] [gflops=0]     Dual-ANE + Borealis GPU contention benchmark
            \\  qwen4-prefill-bench <model_dir> <anec_dir>         Compare Qwen4 512-tok prefill: GPU-only vs GPU+Dual-ANE
            \\  keygen [--add <keys_file>] [--label <name>]        Generate a 256-bit API token (optionally append to keys file)
            \\
        , .{});
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "info")) {
        try cmdInfo();
    } else if (std.mem.eql(u8, cmd, "keygen")) {
        var add_path: ?[]const u8 = null;
        var label: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--add") and i + 1 < args.len) {
                i += 1;
                add_path = args[i];
            } else if (std.mem.eql(u8, args[i], "--label") and i + 1 < args.len) {
                i += 1;
                label = args[i];
            }
        }
        var rand_bytes: [32]u8 = undefined;
        defer std.crypto.secureZero(u8, &rand_bytes);
        const ufd = c.open("/dev/urandom", c.O_RDONLY);
        if (ufd < 0) return error.UrandomOpenFailed;
        defer _ = c.close(ufd);
        var filled: usize = 0;
        while (filled < rand_bytes.len) {
            const n = c.read(ufd, rand_bytes[filled..].ptr, rand_bytes.len - filled);
            if (n <= 0) return error.UrandomReadFailed;
            filled += @intCast(n);
        }
        const hex_chars = "0123456789abcdef";
        var tok_buf: [68]u8 = undefined; // "nvk_" + 64 hex chars
        defer std.crypto.secureZero(u8, &tok_buf);
        @memcpy(tok_buf[0..4], "nvk_");
        for (rand_bytes, 0..) |b, idx| {
            tok_buf[4 + idx * 2] = hex_chars[b >> 4];
            tok_buf[4 + idx * 2 + 1] = hex_chars[b & 0x0f];
        }
        if (add_path) |path| {
            const path_z = try allocator.dupeZ(u8, path);
            const kfd = c.open(path_z.ptr, c.O_WRONLY | c.O_CREAT | c.O_APPEND, @as(c_uint, 0o600));
            if (kfd < 0) return error.ApiKeysFileOpenFailed;
            defer _ = c.close(kfd);
            if (label) |lbl| {
                var lbuf: [256]u8 = undefined;
                const comment = try std.fmt.bufPrint(&lbuf, "# {s}\n", .{lbl});
                _ = c.write(kfd, comment.ptr, comment.len);
            }
            var line_buf: [69]u8 = undefined;
            defer std.crypto.secureZero(u8, &line_buf);
            @memcpy(line_buf[0..68], &tok_buf);
            line_buf[68] = '\n';
            if (c.write(kfd, &line_buf, line_buf.len) != @as(isize, @intCast(line_buf.len))) {
                return error.ApiKeysFileWriteFailed;
            }
        }
        var out_buf: [69]u8 = undefined;
        defer std.crypto.secureZero(u8, &out_buf);
        @memcpy(out_buf[0..68], &tok_buf);
        out_buf[68] = '\n';
        _ = c.write(c.STDOUT_FILENO, &out_buf, out_buf.len);
    } else if (std.mem.eql(u8, cmd, "membw")) {
        const mb: u64 = if (args.len >= 3) try std.fmt.parseInt(u64, args[2], 10) else 256;
        const iters: u32 = if (args.len >= 4) try std.fmt.parseInt(u32, args[3], 10) else 20;
        try cmdMembw(mb, iters);
    } else if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) return error.MissingPath;
        try cmdInspect(allocator, args[2]);
    } else if (std.mem.eql(u8, cmd, "parity")) {
        if (args.len < 3) return error.MissingPath;
        try cmdParity(allocator, args[2]);
    } else if (std.mem.eql(u8, cmd, "inkling-gen")) {
        if (args.len < 5) return error.MissingArgs;
        const max_tok = try std.fmt.parseInt(u32, args[4], 10);
        const logits_out: ?[]const u8 = if (args.len >= 6) args[5] else null;
        try cmdInklingGen(allocator, args[2], args[3], max_tok, logits_out);
    } else if (std.mem.eql(u8, cmd, "inkling-mtp")) {
        if (args.len < 5) return error.MissingArgs;
        const max_tok = try std.fmt.parseInt(u32, args[4], 10);
        const max_draft: u32 = if (args.len >= 6) try std.fmt.parseInt(u32, args[5], 10) else inkling2_mtp.GAMMA;
        try cmdInklingMtp(allocator, args[2], args[3], max_tok, max_draft);
    } else if (std.mem.eql(u8, cmd, "inkling-batch-test")) {
        if (args.len < 3) return error.MissingArgs;
        var ctx = try vk_ctx.VkCtx.init();
        defer ctx.deinit();
        var model = try inkling2.Inkling2Model.init(allocator, &ctx, args[2], 4096);
        defer model.deinit();

        const test_seq = [_]u32{ 200001, 200008, 12800, 315, 279, 1938, 374, 264, 1546, 315, 279, 4340, 13, 200007, 200008, 9906 };
        var seq_out: [16]u32 = undefined;
        for (test_seq, 0..) |tok, i| {
            const r = try model.step(tok, true, false);
            seq_out[i] = r.next_tok;
        }

        // Batched S=8 x 2 test
        model.resetCache();
        const b0 = try model.stepBatch(test_seq[0..8], true, false, true, true);
        const b1 = try model.stepBatch(test_seq[8..16], true, false, true, true);
        var matches: u32 = 0;
        for (0..8) |i| {
            if (b0.next_toks[i] == seq_out[i]) matches += 1;
            if (b1.next_toks[i] == seq_out[8 + i]) matches += 1;
        }
        std.debug.print("Batched S=8 parity vs S=1: {d}/16 exact matches\n", .{matches});
        if (matches < 16) {
            for (0..8) |i| {
                if (b0.next_toks[i] != seq_out[i]) std.debug.print("  mismatch[{d}]: s1={d} s8={d}\n", .{ i, seq_out[i], b0.next_toks[i] });
                if (b1.next_toks[i] != seq_out[8 + i]) std.debug.print("  mismatch[{d}]: s1={d} s8={d}\n", .{ 8 + i, seq_out[8 + i], b1.next_toks[i] });
            }
        }

        // Rewind test: run 0..7, rewind to keep=3, then run 3..15 sequentially!
        model.resetCache();
        _ = try model.stepBatch(test_seq[0..8], true, false, true, true);
        model.rewindTo(0, 8, 3);
        var rw_matches: u32 = 0;
        for (3..16) |i| {
            const r = try model.step(test_seq[i], true, false);
            if (r.next_tok == seq_out[i]) rw_matches += 1 else std.debug.print("  rewind mismatch[{d}]: s1={d} rw={d}\n", .{ i, seq_out[i], r.next_tok });
        }
        std.debug.print("Rewind(keep=3) parity vs S=1: {d}/13 exact matches\n", .{rw_matches});
        try model.profileComponents();
    } else if (std.mem.eql(u8, cmd, "inkling-profile")) {
        if (args.len < 3) return error.MissingArgs;
        var ctx = try vk_ctx.VkCtx.init();
        defer ctx.deinit();
        var model = try inkling2.Inkling2Model.init(allocator, &ctx, args[2], 4096);
        defer model.deinit();
        try model.profileComponents();
    } else if (std.mem.eql(u8, cmd, "qwen4-gen")) {
        if (args.len < 5) return error.MissingArgs;
        const max_tok = try std.fmt.parseInt(u32, args[4], 10);
        const logits_out: ?[]const u8 = if (args.len >= 6) args[5] else null;
        try cmdQwen4Gen(allocator, args[2], args[3], max_tok, logits_out);
    } else if (std.mem.eql(u8, cmd, "qwen4-mtp")) {
        if (args.len < 5) return error.MissingArgs;
        const max_tok = try std.fmt.parseInt(u32, args[4], 10);
        const max_draft: u32 = if (args.len >= 6) try std.fmt.parseInt(u32, args[5], 10) else 1;
        try cmdQwen4Mtp(allocator, args[2], args[3], max_tok, max_draft);
    } else if (std.mem.eql(u8, cmd, "qwen4-batch-test")) {
        if (args.len < 3) return error.MissingArgs;
        var ctx = try vk_ctx.VkCtx.init();
        defer ctx.deinit();
        var model = try qwen4.Qwen4Model.init(allocator, &ctx, args[2], 4096);
        defer model.deinit();

        const test_seq = [_]u32{ 248045, 872, 198, 9707, 11, 1879, 0, 248046, 198, 248045, 77091, 198, 248068, 198, 760, 315 };
        var seq_out: [16]u32 = undefined;
        for (test_seq, 0..) |tok, i| {
            const one = [_]u32{tok};
            const r = try model.stepBatch(&one, true, false, false);
            seq_out[i] = r.next_toks[0];
        }

        // Batched S=8 x 2 test (with spec_verify + commitSpec!)
        model.resetCache();
        const b0 = try model.stepBatch(test_seq[0..8], true, false, true);
        try model.commitSpec(0, 8, 8);
        const b1 = try model.stepBatch(test_seq[8..16], true, false, true);
        try model.commitSpec(8, 8, 8);
        var matches: u32 = 0;
        for (0..8) |i| {
            if (b0.next_toks[i] == seq_out[i]) matches += 1 else std.debug.print("  mismatch[{d}]: s1={d} s8={d}\n", .{ i, seq_out[i], b0.next_toks[i] });
            if (b1.next_toks[i] == seq_out[8 + i]) matches += 1 else std.debug.print("  mismatch[{d}]: s1={d} s8={d}\n", .{ 8 + i, seq_out[8 + i], b1.next_toks[i] });
        }
        std.debug.print("Qwen4 Batched S=8 parity vs S=1: {d}/16 exact matches\n", .{matches});

        // Speculative commitSpec(keep=3) rollback test (GDN + PLE + KV!)
        model.resetCache();
        _ = try model.stepBatch(test_seq[0..8], true, false, true);
        try model.commitSpec(0, 8, 3);
        var rw_matches: u32 = 0;
        for (3..16) |i| {
            const one = [_]u32{test_seq[i]};
            const r = try model.stepBatch(&one, true, false, false);
            if (r.next_toks[0] == seq_out[i]) rw_matches += 1 else std.debug.print("  commitSpec mismatch[{d}]: s1={d} rw={d}\n", .{ i, seq_out[i], r.next_toks[0] });
        }
        std.debug.print("Qwen4 commitSpec(keep=3) parity vs S=1: {d}/13 exact matches\n", .{rw_matches});
        if (model.pipes.use_alu_gemm) {
            // Alternate full and partial accepts, including rollback from the
            // second GDN bank. Compare both predictions on identical prefixes.
            model.resetCache();
            var pos: usize = 0;
            var checked: usize = 0;
            while (pos + 2 <= test_seq.len) {
                const r = try model.stepBatch(test_seq[pos..][0..2], true, false, true);
                if (!std.mem.eql(u32, r.next_toks[0..2], seq_out[pos..][0..2])) {
                    std.debug.print("Qwen4 S=2 mismatch at position {d}\n", .{pos});
                    return error.VerifyParityFailed;
                }
                const keep: u32 = if (pos % 3 == 0) 2 else 1;
                try model.commitSpec(@intCast(pos), 2, keep);
                pos += keep;
                checked += 2;
            }
            std.debug.print("Qwen4 S=2 mixed commits matched all {d} predictions\n", .{checked});
            if (matches != 16 or rw_matches != 13) return error.VerifyParityFailed;
        }
        try model.profileVerify();
    } else if (std.mem.eql(u8, cmd, "ane-info")) {
        try cmdAneInfo();
    } else if (std.mem.eql(u8, cmd, "ane-bench")) {
        if (args.len < 3) return error.MissingArgs;
        const iters: u32 = if (args.len >= 4) try std.fmt.parseInt(u32, args[3], 10) else 50;
        const gflops: f64 = if (args.len >= 5) try std.fmt.parseFloat(f64, args[4]) else 0.0;
        try cmdAneBench(allocator, args[2], iters, gflops);
    } else if (std.mem.eql(u8, cmd, "qwen4-prefill-bench")) {
        if (args.len < 3) return error.MissingArgs;
        const anec_opt: ?[]const u8 = if (args.len >= 4) args[3] else null;
        try cmdQwen4PrefillBench(allocator, args[2], anec_opt);
    } else if (std.mem.eql(u8, cmd, "qwen4-multibatch-bench")) {
        if (args.len < 3) return error.MissingArgs;
        const n_slots: u32 = if (args.len >= 4) try std.fmt.parseInt(u32, args[3], 10) else 8;
        const gen_toks: u32 = if (args.len >= 5) try std.fmt.parseInt(u32, args[4], 10) else 64;
        try cmdQwen4MultiBatchBench(allocator, args[2], n_slots, gen_toks);
    } else if (std.mem.eql(u8, cmd, "qwen4-dflash2")) {
        if (args.len < 6) return error.MissingArgs;
        const max_tok = try std.fmt.parseInt(u32, args[5], 10);
        const p_min: f32 = if (args.len >= 7) try std.fmt.parseFloat(f32, args[6]) else 0.80;
        const max_draft: usize = if (args.len >= 8) try std.fmt.parseInt(usize, args[7], 10) else 4;
        try cmdQwen4Dflash2(allocator, args[2], args[3], args[4], max_tok, p_min, max_draft);
    } else if (std.mem.eql(u8, cmd, "tok-test")) {
        if (args.len < 3) return error.MissingArgs;
        const t0 = nowNs();
        var tok = try tok_mod.Tokenizer.initFromDir(allocator, args[2]);
        defer tok.deinit();
        const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        std.debug.print("Loaded Qwen4 Tiktoken vocab ({d} tokens) in {d:.1} ms\n", .{ tok_mod.VOCAB_SIZE, ms });
        try tok.runGoldenSelfTest(allocator);
        try chat_mod.runSelfTest(allocator, &tok);
    } else if (std.mem.eql(u8, cmd, "xmx-test")) {
        var ctx = try vk_ctx.VkCtx.init();
        defer ctx.deinit();
        try qwen4.runXmxSelfTest(&ctx);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        if (args.len < 3) return error.MissingArgs;
        const srv_alloc = std.heap.c_allocator;
        var cfg = server_mod.ServeConfig{ .model_dir = args[2] };
        var aliases: std.ArrayList([]const u8) = .empty;
        defer aliases.deinit(srv_alloc);
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            const a = args[i];
            if (std.mem.eql(u8, a, "--host") and i + 1 < args.len) {
                i += 1;
                cfg.host = args[i];
            } else if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) {
                i += 1;
                cfg.port = try std.fmt.parseInt(u16, args[i], 10);
            } else if (std.mem.eql(u8, a, "--gpu") and i + 1 < args.len) {
                i += 1;
                cfg.gpu_pci_bus = args[i];
            } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
                i += 1;
                cfg.max_ctx = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
                i += 1;
                cfg.default_temp = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < args.len) {
                i += 1;
                cfg.default_top_p = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--top-k") and i + 1 < args.len) {
                i += 1;
                cfg.default_top_k = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
                i += 1;
                cfg.default_max_tokens = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, a, "--anec-dir") and i + 1 < args.len) {
                i += 1;
                cfg.anec_dir = args[i];
            } else if (std.mem.eql(u8, a, "--model-name") and i + 1 < args.len) {
                i += 1;
                cfg.model_name = args[i];
            } else if (std.mem.eql(u8, a, "--model-alias") and i + 1 < args.len) {
                i += 1;
                try aliases.append(srv_alloc, args[i]);
            } else if (std.mem.eql(u8, a, "--no-mtp")) {
                cfg.use_mtp = false;
            } else if (std.mem.eql(u8, a, "--kv-q8")) {
                cfg.kv_q8 = true;
            } else if (std.mem.eql(u8, a, "--no-prefix-cache")) {
                cfg.enable_prefix_cache = false;
            } else if (std.mem.eql(u8, a, "--per-user-cache")) {
                cfg.per_user_cache = true;
            } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < args.len) {
                i += 1;
                cfg.api_key = args[i];
            } else if (std.mem.eql(u8, a, "--api-keys-file") and i + 1 < args.len) {
                i += 1;
                cfg.api_keys_file = args[i];
            } else if (std.mem.eql(u8, a, "--cache-ttl") and i + 1 < args.len) {
                i += 1;
                cfg.cache_ttl_sec = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, a, "--kv-archives") and i + 1 < args.len) {
                i += 1;
                const n_arch = try std.fmt.parseInt(u32, args[i], 10);
                if (n_arch > 16) {
                    std.debug.print("Invalid --kv-archives {d} (must be 0..16)\n", .{n_arch});
                    return error.InvalidArgs;
                }
                cfg.max_kv_archives = n_arch;
            } else if (std.mem.eql(u8, a, "--cors-origin") and i + 1 < args.len) {
                i += 1;
                cfg.cors_origin = args[i];
            } else if (std.mem.eql(u8, a, "--io-timeout") and i + 1 < args.len) {
                i += 1;
                cfg.io_timeout_sec = try std.fmt.parseInt(u32, args[i], 10);
            } else if (std.mem.eql(u8, a, "--max-batch-slots") and i + 1 < args.len) {
                i += 1;
                const slots = try std.fmt.parseInt(u32, args[i], 10);
                if (slots < 1 or slots > qwen4.MAX_SLOTS) {
                    std.debug.print("Invalid --max-batch-slots {d} (must be 1..{d})\n", .{ slots, qwen4.MAX_SLOTS });
                    return error.InvalidArgs;
                }
                cfg.max_batch_slots = slots;
            }
        }
        cfg.model_aliases = aliases.items;
        try server_mod.runServer(srv_alloc, cfg);
    } else {
        std.debug.print("unknown command: {s}\n", .{cmd});
        return error.UnknownCommand;
    }
}
