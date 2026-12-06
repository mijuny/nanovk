const std = @import("std");
const ane_ctx = @import("../backend/ane_ctx.zig");

pub const NUM_LAYERS: usize = 40;
pub const DIE_TOKENS: usize = 256;
pub const DUAL_TOKENS: usize = 512;
pub const DIM: usize = 2048;
pub const INTER: usize = 512;

fn bf16ToF16Slice(src_bf16: [*]const u16, dst_f16: [*]f16, count: usize) void {
    var i: usize = 0;
    while (i + 8 <= count) : (i += 8) {
        const b: @Vector(8, u16) = src_bf16[i..][0..8].*;
        const u: @Vector(8, u32) = @as(@Vector(8, u32), b) << @splat(16);
        const f: @Vector(8, f32) = @bitCast(u);
        const h: @Vector(8, f16) = @floatCast(f);
        dst_f16[i..][0..8].* = h;
    }
    while (i < count) : (i += 1) {
        const f: f32 = @bitCast(@as(u32, src_bf16[i]) << 16);
        dst_f16[i] = @floatCast(f);
    }
}

fn f16ToBf16Slice(src_f16: [*]const f16, dst_bf16: [*]u16, count: usize) void {
    var i: usize = 0;
    while (i + 8 <= count) : (i += 8) {
        const h: @Vector(8, f16) = src_f16[i..][0..8].*;
        const f: @Vector(8, f32) = @floatCast(h);
        const bits: @Vector(8, u32) = @bitCast(f);
        const lsb: @Vector(8, u32) = (bits >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
        const rounded: @Vector(8, u32) = bits +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% lsb);
        const out_u: @Vector(8, u16) = @truncate(rounded >> @splat(16));
        dst_bf16[i..][0..8].* = out_u;
    }
    while (i < count) : (i += 1) {
        const f: f32 = @floatCast(src_f16[i]);
        const bits: u32 = @bitCast(f);
        const lsb = (bits >> 16) & 1;
        dst_bf16[i] = @truncate((bits +% (0x7FFF +% lsb)) >> 16);
    }
}

fn siluMulGuToDown(gu_f16: [*]const f16, down_in_f16: [*]f16) void {
    // gu_f16 layout: [256, 1024] where [r, 0..511] = gate, [r, 512..1023] = up
    // down_in_f16 layout: [256, 512]
    for (0..DIE_TOKENS) |r| {
        const g_row = gu_f16 + r * (2 * INTER);
        const u_row = g_row + INTER;
        const d_row = down_in_f16 + r * INTER;
        for (0..INTER) |c| {
            const gv: f32 = @floatCast(g_row[c]);
            const uv: f32 = @floatCast(u_row[c]);
            const y = (gv / (1.0 + @exp(-gv))) * uv;
            d_row[c] = @floatCast(y);
        }
    }
}

pub const AneSharedExpertBank = struct {
    gu: [NUM_LAYERS][2]ane_ctx.AneProg,
    down: [NUM_LAYERS][2]ane_ctx.AneProg,
    loaded_layers: usize,

    pub fn init(allocator: std.mem.Allocator, lib: *const ane_ctx.AneLib, anec_dir: []const u8) !AneSharedExpertBank {
        var bank: AneSharedExpertBank = undefined;
        bank.loaded_layers = 0;

        errdefer {
            for (0..bank.loaded_layers) |l| {
                bank.gu[l][0].deinit();
                bank.gu[l][1].deinit();
                bank.down[l][0].deinit();
                bank.down[l][1].deinit();
            }
        }

        var path_buf: [512]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            const gu_path = try std.fmt.bufPrint(&path_buf, "{s}/L{d:0>2}_gu.anec", .{ anec_dir, l });
            bank.gu[l][0] = try ane_ctx.AneProg.load(allocator, lib, gu_path, 0);
            bank.gu[l][1] = try ane_ctx.AneProg.load(allocator, lib, gu_path, 1);

            const dn_path = try std.fmt.bufPrint(&path_buf, "{s}/L{d:0>2}_down.anec", .{ anec_dir, l });
            bank.down[l][0] = try ane_ctx.AneProg.load(allocator, lib, dn_path, 0);
            bank.down[l][1] = try ane_ctx.AneProg.load(allocator, lib, dn_path, 1);

            bank.loaded_layers = l + 1;
        }
        return bank;
    }

    pub fn deinit(self: *AneSharedExpertBank) void {
        for (0..self.loaded_layers) |l| {
            self.gu[l][0].deinit();
            self.gu[l][1].deinit();
            self.down[l][0].deinit();
            self.down[l][1].deinit();
        }
    }

    fn runDie(
        gu_prog: *const ane_ctx.AneProg,
        down_prog: *const ane_ctx.AneProg,
        mixed_bf16: [*]const u16,
        sh_out_bf16: [*]u16,
        err_flag: *std.atomic.Value(u32),
    ) void {
        const gu_in_bytes = gu_prog.srcMappedSlice(0) catch {
            err_flag.store(1, .release);
            return;
        };
        const gu_in_f16: [*]f16 = @ptrCast(@alignCast(gu_in_bytes.ptr));
        bf16ToF16Slice(mixed_bf16, gu_in_f16, DIE_TOKENS * DIM);

        gu_prog.exec() catch {
            err_flag.store(2, .release);
            return;
        };

        const gu_out_bytes = gu_prog.dstMappedSlice(0) catch {
            err_flag.store(3, .release);
            return;
        };
        const dn_in_bytes = down_prog.srcMappedSlice(0) catch {
            err_flag.store(4, .release);
            return;
        };
        const gu_out_f16: [*]const f16 = @ptrCast(@alignCast(gu_out_bytes.ptr));
        const dn_in_f16: [*]f16 = @ptrCast(@alignCast(dn_in_bytes.ptr));
        siluMulGuToDown(gu_out_f16, dn_in_f16);

        down_prog.exec() catch {
            err_flag.store(5, .release);
            return;
        };

        const dn_out_bytes = down_prog.dstMappedSlice(0) catch {
            err_flag.store(6, .release);
            return;
        };
        const dn_out_f16: [*]const f16 = @ptrCast(@alignCast(dn_out_bytes.ptr));
        f16ToBf16Slice(dn_out_f16, sh_out_bf16, DIE_TOKENS * DIM);
    }

    /// Runs Qwen4 layer `l` Shared Expert for 512 tokens across BOTH H13J ANEs simultaneously:
    ///   accel0 -> tokens 0..255, accel1 -> tokens 256..511!
    pub fn runLayer512(
        self: *const AneSharedExpertBank,
        layer: usize,
        mixed_bf16: [*]const u16,
        sh_out_bf16: [*]u16,
    ) !void {
        var err0 = std.atomic.Value(u32).init(0);
        var err1 = std.atomic.Value(u32).init(0);
        // Spawn die 1 on a worker thread and run die 0 directly on caller thread (saves 1 thread spawn!)
        const th1 = try std.Thread.spawn(.{}, runDie, .{
            &self.gu[layer][1],
            &self.down[layer][1],
            mixed_bf16 + DIE_TOKENS * DIM,
            sh_out_bf16 + DIE_TOKENS * DIM,
            &err1,
        });
        runDie(&self.gu[layer][0], &self.down[layer][0], mixed_bf16, sh_out_bf16, &err0);
        th1.join();
        if (err0.load(.acquire) != 0 or err1.load(.acquire) != 0) return error.AneSharedExpertFailed;
    }
};
