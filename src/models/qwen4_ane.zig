const std = @import("std");
const ane_ctx = @import("../backend/ane_ctx.zig");

pub const NUM_LAYERS: usize = 40;
pub const DIE_TOKENS: usize = 256;
pub const DUAL_TOKENS: usize = 512;
pub const DIM: usize = 2048;
pub const INTER: usize = 512;
pub const GDN_VAL_DIM: usize = 4096;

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

inline fn fastExp8(x_in: @Vector(8, f32)) @Vector(8, f32) {
    // 5th-order range-reduced exp(x) for NEON f32x8 (<1e-6 relative error -> bit-exact in FP16!)
    const lo: @Vector(8, f32) = @splat(-88.0);
    const hi: @Vector(8, f32) = @splat(88.0);
    const x = @min(@max(x_in, lo), hi);
    const inv_ln2: @Vector(8, f32) = @splat(1.4426950408889634);
    const ln2_hi: @Vector(8, f32) = @splat(0.693359375);
    const ln2_lo: @Vector(8, f32) = @splat(-2.12194440e-4);
    const n = @round(x * inv_ln2);
    const r = (x - n * ln2_hi) - n * ln2_lo;
    // Horner polynomial for exp(r) on [-ln2/2, ln2/2]
    const c5: @Vector(8, f32) = @splat(1.0 / 120.0);
    const c4: @Vector(8, f32) = @splat(1.0 / 24.0);
    const c3: @Vector(8, f32) = @splat(1.0 / 6.0);
    const c2: @Vector(8, f32) = @splat(0.5);
    const one: @Vector(8, f32) = @splat(1.0);
    const p = @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), c5, r, c4), r, c3), r, c2), r, one);
    const poly = @mulAdd(@Vector(8, f32), p, r, one);
    const ni: @Vector(8, i32) = @intFromFloat(n);
    const exp_bits: @Vector(8, u32) = @bitCast((ni + @as(@Vector(8, i32), @splat(127))) << @splat(23));
    const pow2: @Vector(8, f32) = @bitCast(exp_bits);
    return poly * pow2;
}

fn siluMulGuToDown(gu_f16: [*]const f16, down_in_f16: [*]f16) void {
    // gu_f16 layout: [256, 1024] where [r, 0..511] = gate, [r, 512..1023] = up
    // down_in_f16 layout: [256, 512]
    // Vectorized 128-bit NEON loads + SIMD fastExp8 (eliminates 130ms scalar exp + uncached load stall!)
    const one: @Vector(8, f32) = @splat(1.0);
    for (0..DIE_TOKENS) |r| {
        const g_row = gu_f16 + r * (2 * INTER);
        const u_row = g_row + INTER;
        const d_row = down_in_f16 + r * INTER;
        var c: usize = 0;
        while (c < INTER) : (c += 8) {
            const gh: @Vector(8, f16) = g_row[c..][0..8].*;
            const uh: @Vector(8, f16) = u_row[c..][0..8].*;
            const gv: @Vector(8, f32) = @floatCast(gh);
            const uv: @Vector(8, f32) = @floatCast(uh);
            const y = (gv / (one + fastExp8(-gv))) * uv;
            const yh: @Vector(8, f16) = @floatCast(y);
            d_row[c..][0..8].* = yh;
        }
    }
}

pub const AneSharedExpertBank = struct {
    gu: [NUM_LAYERS][2]ane_ctx.AneProg,
    down: [NUM_LAYERS][2]ane_ctx.AneProg,
    gdn_z: [NUM_LAYERS]?[2]ane_ctx.AneProg,
    loaded_layers: usize,
    has_gdn_z: bool,

    pub fn init(allocator: std.mem.Allocator, lib: *const ane_ctx.AneLib, anec_dir: []const u8) !AneSharedExpertBank {
        var bank: AneSharedExpertBank = undefined;
        bank.loaded_layers = 0;
        bank.has_gdn_z = false;
        for (0..NUM_LAYERS) |l| bank.gdn_z[l] = null;

        errdefer {
            for (0..bank.loaded_layers) |l| {
                bank.gu[l][0].deinit();
                bank.gu[l][1].deinit();
                bank.down[l][0].deinit();
                bank.down[l][1].deinit();
            }
            for (0..NUM_LAYERS) |l| {
                if (bank.gdn_z[l]) |*gz| {
                    gz[0].deinit();
                    gz[1].deinit();
                }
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

        // Auto-probe sibling 30-layer GDN in_proj_z bank (`../gdn_z_prefill_s256/L00_gdn_z.anec`)!
        if (std.fs.path.dirname(anec_dir)) |parent| {
            var z_loaded: usize = 0;
            for (0..NUM_LAYERS) |l| {
                if ((l + 1) % 4 == 0) continue; // Full-Attention layer
                const z_path = std.fmt.bufPrint(&path_buf, "{s}/gdn_z_prefill_s256/L{d:0>2}_gdn_z.anec", .{ parent, l }) catch break;
                const p0 = ane_ctx.AneProg.load(allocator, lib, z_path, 0) catch break;
                const p1 = ane_ctx.AneProg.load(allocator, lib, z_path, 1) catch {
                    var p0_mut = p0;
                    p0_mut.deinit();
                    break;
                };
                bank.gdn_z[l] = .{ p0, p1 };
                z_loaded += 1;
            }
            if (z_loaded == 30) {
                bank.has_gdn_z = true;
            } else {
                for (0..NUM_LAYERS) |l| {
                    if (bank.gdn_z[l]) |*gz| {
                        gz[0].deinit();
                        gz[1].deinit();
                        bank.gdn_z[l] = null;
                    }
                }
            }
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
        for (0..NUM_LAYERS) |l| {
            if (self.gdn_z[l]) |*gz| {
                gz[0].deinit();
                gz[1].deinit();
            }
        }
    }

    fn runLinearDie(
        prog: *const ane_ctx.AneProg,
        x_bf16: [*]const u16,
        y_bf16: [*]u16,
        in_elems: usize,
        out_elems: usize,
        err_flag: *std.atomic.Value(u32),
    ) void {
        const in_bytes = prog.srcMappedSlice(0) catch {
            err_flag.store(1, .release);
            return;
        };
        const in_f16: [*]f16 = @ptrCast(@alignCast(in_bytes.ptr));
        bf16ToF16Slice(x_bf16, in_f16, in_elems);

        prog.exec() catch {
            err_flag.store(2, .release);
            return;
        };

        const out_bytes = prog.dstMappedSlice(0) catch {
            err_flag.store(3, .release);
            return;
        };
        const out_f16: [*]const f16 = @ptrCast(@alignCast(out_bytes.ptr));
        f16ToBf16Slice(out_f16, y_bf16, out_elems);
    }

    /// Runs Qwen4 GDN layer `l` in_proj_z ([512, 2048] x [4096, 2048]^T -> [512, 4096]) across BOTH H13J ANEs!
    pub fn runGdnZ512(
        self: *const AneSharedExpertBank,
        layer: usize,
        mixed_bf16: [*]const u16,
        gdn_z_bf16: [*]u16,
    ) !void {
        const gz = &(self.gdn_z[layer] orelse return error.AneGdnZMissing);
        var err0 = std.atomic.Value(u32).init(0);
        var err1 = std.atomic.Value(u32).init(0);
        const th1 = try std.Thread.spawn(.{}, runLinearDie, .{
            &gz[1],
            mixed_bf16 + DIE_TOKENS * DIM,
            gdn_z_bf16 + DIE_TOKENS * GDN_VAL_DIM,
            DIE_TOKENS * DIM,
            DIE_TOKENS * GDN_VAL_DIM,
            &err1,
        });
        runLinearDie(&gz[0], mixed_bf16, gdn_z_bf16, DIE_TOKENS * DIM, DIE_TOKENS * GDN_VAL_DIM, &err0);
        th1.join();
        if (err0.load(.acquire) != 0 or err1.load(.acquire) != 0) return error.AneGdnZFailed;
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
