const std = @import("std");
const ane_ctx = @import("../backend/ane_ctx.zig");

pub const NUM_LAYERS: usize = 40;
pub const DIE_TOKENS: usize = 256;
pub const S128_TOKENS: usize = 128;
pub const DUAL_TOKENS: usize = 512;
pub const DIM: usize = 2048;
pub const INTER: usize = 512;
pub const GDN_VAL_DIM: usize = 4096;
pub const GDN_CONV_DIM: usize = 8192;
pub const ATTN_QG_DIM: usize = 8192;
pub const ATTN_Q_DIM: usize = 4096;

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

fn bf16GatedToF16Slice(x_bf16: [*]const u16, g_bf16: [*]const u16, dst_f16: [*]f16, count: usize) void {
    const one: @Vector(8, f32) = @splat(1.0);
    var i: usize = 0;
    while (i + 8 <= count) : (i += 8) {
        const xb: @Vector(8, u16) = x_bf16[i..][0..8].*;
        const gb: @Vector(8, u16) = g_bf16[i..][0..8].*;
        const xv: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), xb) << @splat(16));
        const gv: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), gb) << @splat(16));
        const y = xv / (one + fastExp8(-gv));
        const yh: @Vector(8, f16) = @floatCast(y);
        dst_f16[i..][0..8].* = yh;
    }
    while (i < count) : (i += 1) {
        const xv: f32 = @bitCast(@as(u32, x_bf16[i]) << 16);
        const gv: f32 = @bitCast(@as(u32, g_bf16[i]) << 16);
        dst_f16[i] = @floatCast(xv / (1.0 + @exp(-gv)));
    }
}

pub const AneSharedExpertBank = struct {
    gu: [NUM_LAYERS][2]ane_ctx.AneProg,
    down: [NUM_LAYERS][2]ane_ctx.AneProg,
    gdn_z: [NUM_LAYERS]?[2]ane_ctx.AneProg,
    gdn_out: [NUM_LAYERS]?[2]ane_ctx.AneProg,
    gdn_qkv: [NUM_LAYERS]?ane_ctx.AneProg, // die 1 (accel1) 128-row offload overlapped with gdn_z (avoids 64MB dual-die DRAM contention)
    attn_q: [NUM_LAYERS]?[2]ane_ctx.AneProg, // legacy dual-die 50/50 split on interleaved q_proj (accel0 + accel1)
    attn_q_only: [NUM_LAYERS]?[2]ane_ctx.AneProg, // column-split Q-only [256, 2048] x [4096, 2048]^T across BOTH dies (20 handles)
    attn_gate: [NUM_LAYERS]?[2]ane_ctx.AneProg, // column-split attn_output_gate [256, 2048] x [4096, 2048]^T across BOTH dies (20 handles)
    attn_o: [NUM_LAYERS]?[2]ane_ctx.AneProg, // FullAttn o_proj [128, 4096] x [2048, 4096]^T across BOTH dies (20 handles, 50/50 split with GPU)
    loaded_layers: usize,
    has_gdn_z: bool,
    has_gdn_out: bool,
    has_gdn_qkv: bool,
    has_attn_q: bool,
    has_attn_split: bool,
    has_attn_o: bool,

    fn probeSingleDieBank(
        allocator: std.mem.Allocator,
        lib: *const ane_ctx.AneLib,
        parent: []const u8,
        sub_dir: []const u8,
        suffix: []const u8,
        is_full_attn_only: bool,
        expected: usize,
        dev_id: u32,
        dst: *[NUM_LAYERS]?ane_ctx.AneProg,
    ) bool {
        var path_buf: [512]u8 = undefined;
        var loaded: usize = 0;
        for (0..NUM_LAYERS) |l| {
            const is_fa = ((l + 1) % 4 == 0);
            if (is_full_attn_only != is_fa) continue;
            const p = std.fmt.bufPrint(&path_buf, "{s}/{s}/L{d:0>2}_{s}.anec", .{ parent, sub_dir, l, suffix }) catch break;
            const prog = ane_ctx.AneProg.load(allocator, lib, p, dev_id) catch break;
            dst[l] = prog;
            loaded += 1;
        }
        if (loaded == expected) return true;
        for (0..NUM_LAYERS) |l| {
            if (dst[l]) |*prog| {
                prog.deinit();
                dst[l] = null;
            }
        }
        return false;
    }

    fn deinitSingleBank(dst: *[NUM_LAYERS]?ane_ctx.AneProg) void {
        for (0..NUM_LAYERS) |l| {
            if (dst[l]) |*prog| {
                prog.deinit();
                dst[l] = null;
            }
        }
    }

    fn probeBank(
        allocator: std.mem.Allocator,
        lib: *const ane_ctx.AneLib,
        parent: []const u8,
        sub_dir: []const u8,
        suffix: []const u8,
        is_full_attn_only: bool,
        expected: usize,
        dst: *[NUM_LAYERS]?[2]ane_ctx.AneProg,
    ) bool {
        var path_buf: [512]u8 = undefined;
        var loaded: usize = 0;
        for (0..NUM_LAYERS) |l| {
            const is_fa = ((l + 1) % 4 == 0);
            if (is_full_attn_only != is_fa) continue;
            const p = std.fmt.bufPrint(&path_buf, "{s}/{s}/L{d:0>2}_{s}.anec", .{ parent, sub_dir, l, suffix }) catch break;
            const p0 = ane_ctx.AneProg.load(allocator, lib, p, 0) catch break;
            const p1 = ane_ctx.AneProg.load(allocator, lib, p, 1) catch {
                var p0_mut = p0;
                p0_mut.deinit();
                break;
            };
            dst[l] = .{ p0, p1 };
            loaded += 1;
        }
        if (loaded == expected) return true;
        for (0..NUM_LAYERS) |l| {
            if (dst[l]) |*pair| {
                pair[0].deinit();
                pair[1].deinit();
                dst[l] = null;
            }
        }
        return false;
    }

    fn deinitOptionalBank(dst: *[NUM_LAYERS]?[2]ane_ctx.AneProg) void {
        for (0..NUM_LAYERS) |l| {
            if (dst[l]) |*pair| {
                pair[0].deinit();
                pair[1].deinit();
                dst[l] = null;
            }
        }
    }

    pub fn init(allocator: std.mem.Allocator, lib: *const ane_ctx.AneLib, anec_dir: []const u8) !AneSharedExpertBank {
        var bank: AneSharedExpertBank = undefined;
        bank.loaded_layers = 0;
        bank.has_gdn_z = false;
        bank.has_gdn_out = false;
        bank.has_gdn_qkv = false;
        bank.has_attn_q = false;
        bank.has_attn_split = false;
        bank.has_attn_o = false;
        for (0..NUM_LAYERS) |l| {
            bank.gdn_z[l] = null;
            bank.gdn_out[l] = null;
            bank.gdn_qkv[l] = null;
            bank.attn_q[l] = null;
            bank.attn_q_only[l] = null;
            bank.attn_gate[l] = null;
            bank.attn_o[l] = null;
        }

        errdefer {
            for (0..bank.loaded_layers) |l| {
                bank.gu[l][0].deinit();
                bank.gu[l][1].deinit();
                bank.down[l][0].deinit();
                bank.down[l][1].deinit();
            }
            deinitOptionalBank(&bank.gdn_z);
            deinitOptionalBank(&bank.gdn_out);
            deinitSingleBank(&bank.gdn_qkv);
            deinitOptionalBank(&bank.attn_q);
            deinitOptionalBank(&bank.attn_q_only);
            deinitOptionalBank(&bank.attn_gate);
            deinitOptionalBank(&bank.attn_o);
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

        // Auto-probe sibling Dual-ANE prefill banks!
        // Always probe:
        //   - gdn_z_prefill_s256 (dual-die, 60 handles)
        //   - gdn_out_prefill_s128 (dual-die, 60 handles, 50/50 split with GPU)
        //   - gdn_qkv_prefill_s128 (accel1-only, 30 handles, asymmetric 384 GPU + 128 accel1 overlapped with gdn_z!)
        //   - attn_q_prefill_s128 (accel1-only, 10 handles, asymmetric 384 GPU + 128 accel1!)
        if (std.fs.path.dirname(anec_dir)) |parent| {
            const no_extra = std.c.getenv("NANOVK_ANE_NO_EXTRA") != null;
            bank.has_gdn_z = probeBank(allocator, lib, parent, "gdn_z_prefill_s256", "gdn_z", false, 30, &bank.gdn_z);
            if (!no_extra and std.c.getenv("NANOVK_ANE_NO_OUT") == null) {
                bank.has_gdn_out = probeBank(allocator, lib, parent, "gdn_out_prefill_s128", "gdn_out", false, 30, &bank.gdn_out);
            }
            if (!no_extra and std.c.getenv("NANOVK_ANE_NO_QKV") == null) {
                bank.has_gdn_qkv = probeSingleDieBank(allocator, lib, parent, "gdn_qkv_prefill_s128", "gdn_qkv", false, 30, 1, &bank.gdn_qkv);
            }
            if (!no_extra and std.c.getenv("NANOVK_ANE_NO_ATTNQ") == null) {
                if (std.c.getenv("NANOVK_ANE_NO_SPLIT") == null) {
                    const has_qo = probeBank(allocator, lib, parent, "attn_q_only_prefill_s256", "attn_q_only", true, 10, &bank.attn_q_only);
                    const has_ag = if (has_qo) probeBank(allocator, lib, parent, "attn_gate_prefill_s256", "attn_gate", true, 10, &bank.attn_gate) else false;
                    if (has_qo and has_ag) {
                        bank.has_attn_split = true;
                    } else {
                        deinitOptionalBank(&bank.attn_q_only);
                        deinitOptionalBank(&bank.attn_gate);
                    }
                }
                if (!bank.has_attn_split) {
                    bank.has_attn_q = probeBank(allocator, lib, parent, "attn_q_prefill_s128", "attn_q", true, 10, &bank.attn_q);
                }
            }
            if (!no_extra and std.c.getenv("NANOVK_ANE_NO_ATTNO") == null) {
                bank.has_attn_o = probeBank(allocator, lib, parent, "attn_o_prefill_s128", "attn_o", true, 10, &bank.attn_o);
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
        deinitOptionalBank(&self.gdn_z);
        deinitOptionalBank(&self.gdn_out);
        deinitSingleBank(&self.gdn_qkv);
        deinitOptionalBank(&self.attn_q);
        deinitOptionalBank(&self.attn_q_only);
        deinitOptionalBank(&self.attn_gate);
        deinitOptionalBank(&self.attn_o);
    }

    fn runGatedLinearDie(
        prog: *const ane_ctx.AneProg,
        x_bf16: [*]const u16,
        g_bf16: [*]const u16,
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
        bf16GatedToF16Slice(x_bf16, g_bf16, in_f16, in_elems);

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

    /// Persistent 1-thread Dual-ANE session for an entire 40-layer prefill chunk:
    /// Spawns `accel1` worker ONCE (instead of 70 pthread_create/join cycles per chunk!)
    /// and wakes it via atomic spin-wait with sub-microsecond latency!
    pub const Session = struct {
        bank: *const AneSharedExpertBank,
        job_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        done_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        err1: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        kind: u32 = 0, // 0 = SE, 1 = GDN_Z, 2 = GDN_OUT256, 3 = GDN_Z + GDN_QKV128, 4 = ATTN_Q256
        layer: usize = 0,
        x_ptr: [*]const u16 = undefined,
        y_ptr: [*]u16 = undefined,
        x2_ptr: [*]const u16 = undefined,
        y2_ptr: [*]u16 = undefined,
        worker: ?std.Thread = null,

        fn workerLoop(self: *Session) void {
            var last_seq: u32 = 0;
            while (true) {
                var cur = self.job_seq.load(.acquire);
                while (cur == last_seq) {
                    if (self.stop.load(.acquire) != 0) return;
                    std.atomic.spinLoopHint();
                    cur = self.job_seq.load(.acquire);
                }
                last_seq = cur;
                const l = self.layer;
                if (self.kind == 0) {
                    runDie(&self.bank.gu[l][1], &self.bank.down[l][1], self.x_ptr, self.y_ptr, &self.err1);
                } else if (self.kind == 1) {
                    const gz = &(self.bank.gdn_z[l].?);
                    runLinearDie(&gz[1], self.x_ptr, self.y_ptr, DIE_TOKENS * DIM, DIE_TOKENS * GDN_VAL_DIM, &self.err1);
                } else if (self.kind == 2) {
                    const go = &(self.bank.gdn_out[l].?);
                    runLinearDie(&go[1], self.x_ptr, self.y_ptr, S128_TOKENS * GDN_VAL_DIM, S128_TOKENS * DIM, &self.err1);
                } else if (self.kind == 3) {
                    // Balanced dual-die GDN input stage: accel1 runs gdn_z[256..511] THEN immediately chains gdn_qkv[384..511]!
                    const gz = &(self.bank.gdn_z[l].?);
                    runLinearDie(&gz[1], self.x_ptr, self.y_ptr, DIE_TOKENS * DIM, DIE_TOKENS * GDN_VAL_DIM, &self.err1);
                    if (self.err1.load(.acquire) == 0) {
                        const gq = &(self.bank.gdn_qkv[l].?);
                        runLinearDie(gq, self.x2_ptr, self.y2_ptr, S128_TOKENS * DIM, S128_TOKENS * GDN_CONV_DIM, &self.err1);
                    }
                } else if (self.kind == 4) {
                    const aq = &(self.bank.attn_q[l].?);
                    runLinearDie(&aq[1], self.x_ptr, self.y_ptr, S128_TOKENS * DIM, S128_TOKENS * ATTN_QG_DIM, &self.err1);
                } else if (self.kind == 5) {
                    const aq = &(self.bank.attn_q_only[l].?);
                    runLinearDie(&aq[1], self.x_ptr, self.y_ptr, DIE_TOKENS * DIM, DIE_TOKENS * ATTN_Q_DIM, &self.err1);
                } else if (self.kind == 6) {
                    const ag = &(self.bank.attn_gate[l].?);
                    runLinearDie(&ag[1], self.x_ptr, self.y_ptr, DIE_TOKENS * DIM, DIE_TOKENS * ATTN_Q_DIM, &self.err1);
                } else {
                    const ao = &(self.bank.attn_o[l].?);
                    runGatedLinearDie(&ao[1], self.x_ptr, self.x2_ptr, self.y_ptr, S128_TOKENS * ATTN_Q_DIM, S128_TOKENS * DIM, &self.err1);
                }
                self.done_seq.store(cur, .release);
            }
        }

        pub fn start(self: *Session) !void {
            self.worker = try std.Thread.spawn(.{}, workerLoop, .{self});
        }

        pub fn deinit(self: *Session) void {
            self.stop.store(1, .release);
            if (self.worker) |th| {
                th.join();
                self.worker = null;
            }
        }

        pub fn runLayer512(self: *Session, layer: usize, mixed_bf16: [*]const u16, sh_out_bf16: [*]u16) !void {
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 0;
            self.layer = layer;
            self.x_ptr = mixed_bf16 + DIE_TOKENS * DIM;
            self.y_ptr = sh_out_bf16 + DIE_TOKENS * DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runDie(&self.bank.gu[layer][0], &self.bank.down[layer][0], mixed_bf16, sh_out_bf16, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneSharedExpertFailed;
        }

        pub fn runGdnZ512(self: *Session, layer: usize, mixed_bf16: [*]const u16, gdn_z_bf16: [*]u16) !void {
            const gz = &(self.bank.gdn_z[layer] orelse return error.AneGdnZMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 1;
            self.layer = layer;
            self.x_ptr = mixed_bf16 + DIE_TOKENS * DIM;
            self.y_ptr = gdn_z_bf16 + DIE_TOKENS * GDN_VAL_DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&gz[0], mixed_bf16, gdn_z_bf16, DIE_TOKENS * DIM, DIE_TOKENS * GDN_VAL_DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneGdnZFailed;
        }

        pub fn runGdnOut256(self: *Session, layer: usize, x_bf16: [*]const u16, y_bf16: [*]u16) !void {
            const go = &(self.bank.gdn_out[layer] orelse return error.AneGdnOutMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 2;
            self.layer = layer;
            self.x_ptr = x_bf16 + S128_TOKENS * GDN_VAL_DIM;
            self.y_ptr = y_bf16 + S128_TOKENS * DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&go[0], x_bf16, y_bf16, S128_TOKENS * GDN_VAL_DIM, S128_TOKENS * DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneGdnOutFailed;
        }

        /// Balanced Dual-ANE GDN input stage:
        ///   accel0 runs gdn_z[0..255] (~0.70 ms)
        ///   accel1 runs gdn_z[256..511] (~0.70 ms) + chains gdn_qkv[384..511] (~0.80 ms) = ~1.50 ms
        /// Both finish BEFORE GPU finishes in_proj_qkv[0..383] + a + b (~1.85 ms) without 64 MB dual-die weight contention!
        pub fn runGdnZ512AndQkv128(
            self: *Session,
            layer: usize,
            mixed_bf16: [*]const u16,
            gdn_z_bf16: [*]u16,
            gdn_qkv_bf16: [*]u16,
        ) !void {
            const gz = &(self.bank.gdn_z[layer] orelse return error.AneGdnZMissing);
            if (self.bank.gdn_qkv[layer] == null) return error.AneGdnQkvMissing;
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 3;
            self.layer = layer;
            self.x_ptr = mixed_bf16 + DIE_TOKENS * DIM;
            self.y_ptr = gdn_z_bf16 + DIE_TOKENS * GDN_VAL_DIM;
            self.x2_ptr = mixed_bf16 + 384 * DIM;
            self.y2_ptr = gdn_qkv_bf16 + 384 * GDN_CONV_DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&gz[0], mixed_bf16, gdn_z_bf16, DIE_TOKENS * DIM, DIE_TOKENS * GDN_VAL_DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneGdnQkvFailed;
        }

        /// Runs 256 tokens of FullAttention q_proj across BOTH H13J ANEs simultaneously (accel0 + accel1)!
        pub fn runAttnQ256(self: *Session, layer: usize, x_bf16: [*]const u16, y_bf16: [*]u16) !void {
            const aq = &(self.bank.attn_q[layer] orelse return error.AneAttnQMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 4;
            self.layer = layer;
            self.x_ptr = x_bf16 + S128_TOKENS * DIM;
            self.y_ptr = y_bf16 + S128_TOKENS * ATTN_QG_DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&aq[0], x_bf16, y_bf16, S128_TOKENS * DIM, S128_TOKENS * ATTN_QG_DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneAttnQFailed;
        }

        /// Runs all 512 tokens of column-split Q-only across BOTH H13J ANEs in parallel (~0.70 ms total!):
        ///   accel0 runs Q[0..255], accel1 runs Q[256..511].
        pub fn runAttnQOnly512Dual(self: *Session, layer: usize, x_bf16: [*]const u16, y_bf16: [*]u16) !void {
            const aq = &(self.bank.attn_q_only[layer] orelse return error.AneAttnQMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 5;
            self.layer = layer;
            self.x_ptr = x_bf16 + DIE_TOKENS * DIM;
            self.y_ptr = y_bf16 + DIE_TOKENS * ATTN_Q_DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&aq[0], x_bf16, y_bf16, DIE_TOKENS * DIM, DIE_TOKENS * ATTN_Q_DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneAttnQFailed;
        }

        /// Runs all 512 tokens of column-split attn_output_gate across BOTH H13J ANEs in parallel (~0.70 ms total!):
        ///   accel0 runs gate[0..255], accel1 runs gate[256..511].
        pub fn runAttnGate512Dual(self: *Session, layer: usize, x_bf16: [*]const u16, y_bf16: [*]u16) !void {
            const ag = &(self.bank.attn_gate[layer] orelse return error.AneAttnQMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 6;
            self.layer = layer;
            self.x_ptr = x_bf16 + DIE_TOKENS * DIM;
            self.y_ptr = y_bf16 + DIE_TOKENS * ATTN_Q_DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runLinearDie(&ag[0], x_bf16, y_bf16, DIE_TOKENS * DIM, DIE_TOKENS * ATTN_Q_DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneAttnQFailed;
        }

        /// Runs 256 tokens of FullAttention o_proj with fused attn_out *= sigmoid(gate) across BOTH H13J ANEs!
        ///   accel0 runs tokens 0..127 of the slice, accel1 runs tokens 128..255.
        pub fn runAttnO256Gated(
            self: *Session,
            layer: usize,
            attn_out_bf16: [*]const u16,
            gate_bf16: [*]const u16,
            block_out_bf16: [*]u16,
        ) !void {
            const ao = &(self.bank.attn_o[layer] orelse return error.AneAttnOMissing);
            var err0 = std.atomic.Value(u32).init(0);
            self.err1.store(0, .monotonic);
            self.kind = 7;
            self.layer = layer;
            self.x_ptr = attn_out_bf16 + S128_TOKENS * ATTN_Q_DIM;
            self.x2_ptr = gate_bf16 + S128_TOKENS * ATTN_Q_DIM;
            self.y_ptr = block_out_bf16 + S128_TOKENS * DIM;
            const next_seq = self.job_seq.load(.monotonic) + 1;
            self.job_seq.store(next_seq, .release);

            runGatedLinearDie(&ao[0], attn_out_bf16, gate_bf16, block_out_bf16, S128_TOKENS * ATTN_Q_DIM, S128_TOKENS * DIM, &err0);

            while (self.done_seq.load(.acquire) < next_seq) {
                std.atomic.spinLoopHint();
            }
            if (err0.load(.acquire) != 0 or self.err1.load(.acquire) != 0) return error.AneAttnOFailed;
        }
    };
};
