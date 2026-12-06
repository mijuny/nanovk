const std = @import("std");
const vk_ctx = @import("backend/vk_ctx.zig");
const safetensors = @import("safetensors.zig");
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
    std.debug.print(
        \\omarchy-nano Vulkan BDA Device Info
        \\  device                  : {s}
        \\  driverVersion           : {d}
        \\  maxStorageBufferRange   : {d} bytes ({d:.2} GiB)
        \\  maxPushConstantsSize    : {d} bytes
        \\  maxComputeSharedMemory  : {d} bytes
        \\  subgroupSize            : {d}
        \\  timestampPeriod         : {d:.3} ns
        \\  heap[0] UMA size        : {d:.2} GiB
        \\  bufferDeviceAddress     : {}
        \\  shaderFloat16           : {}
        \\  storageBuffer16BitAccess: {}
        \\  storageBuffer8BitAccess : {}
        \\
    , .{
        inf.nameSlice(),
        inf.driver_version,
        inf.max_storage_buffer_range,
        @as(f64, @floatFromInt(inf.max_storage_buffer_range)) / (1024.0 * 1024.0 * 1024.0),
        inf.max_push_constants_size,
        inf.max_shared_memory_size,
        inf.subgroup_size,
        inf.timestamp_period_ns,
        @as(f64, @floatFromInt(inf.heap0_bytes)) / (1024.0 * 1024.0 * 1024.0),
        inf.has_bda,
        inf.has_fp16,
        inf.has_storage_16bit,
        inf.has_storage_8bit,
    });
}

fn cmdMembw(mb: u64, iters: u32) !void {
    var ctx = try vk_ctx.VkCtx.init();
    defer ctx.deinit();

    const bytes: u64 = mb * 1024 * 1024;
    const num_vec4: u32 = @intCast(bytes / 16);
    const workgroups: u32 = 4096;

    const src = try ctx.allocBuf(bytes);
    defer ctx.freeBuf(src);
    const dst = try ctx.allocBuf(@as(u64, workgroups) * 4);
    defer ctx.freeBuf(dst);

    // Touch pages so UMA backing memory is faulted in before timing
    const words = src.asSlice(u32);
    var i: usize = 0;
    while (i < words.len) : (i += 1024) {
        words[i] = @truncate(i ^ 0xA5A5A5A5);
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
    std.debug.print("omarchy-nano BDA membw ({s}, {d} MiB x {d}): peak={d:.1} GB/s, mean={d:.1} GB/s\n", .{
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

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len < 2) {
        std.debug.print(
            \\usage: omarchy-nano <command> [args]
            \\commands:
            \\  info                       Print Borealis Vulkan BDA device capabilities
            \\  membw [mb=256] [iters=20]  Run pure-BDA memory bandwidth benchmark
            \\  inspect <file.safetensors> Zero-copy mmap safetensors inspection
            \\  parity <fixture_dir>       Run M0 BDA kernels on MLX parity fixtures
            \\
        , .{});
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "info")) {
        try cmdInfo();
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
    } else {
        std.debug.print("unknown command: {s}\n", .{cmd});
        return error.UnknownCommand;
    }
}
