const std = @import("std");
const vk_ctx = @import("../backend/vk_ctx.zig");
const weights = @import("../weights.zig");
const inkling2 = @import("inkling2.zig");

const spv_bf16_gemm_s8 align(4) = @embedFile("spv_bf16_gemm_s8").*;
const spv_silu_mul_bf16 align(4) = @embedFile("spv_silu_mul_bf16").*;
const spv_mtp_mix_norm align(4) = @embedFile("spv_mtp_mix_norm").*;
const spv_mtp_rope_kv align(4) = @embedFile("spv_mtp_rope_kv").*;
const spv_mtp_sdpa align(4) = @embedFile("spv_mtp_sdpa").*;
const spv_mtp_fold_lm_head align(4) = @embedFile("spv_mtp_fold_lm_head").*;
const spv_mtp_markov align(4) = @embedFile("spv_mtp_markov").*;

pub const NUM_LAYERS: usize = 3;
pub const DIM: u32 = inkling2.DIM; // 2304
pub const INTER: u32 = 9216;
pub const NUM_HEADS: u32 = 24;
pub const NUM_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const Q_DIM: u32 = NUM_HEADS * HEAD_DIM; // 3072
pub const KV_DIM: u32 = NUM_KV_HEADS * HEAD_DIM; // 1024
pub const CTX_CAP: u32 = 1024;
pub const BLOCK_SIZE: u32 = 8;
pub const GAMMA: u32 = BLOCK_SIZE - 1; // 7
pub const MARKOV_RANK: u32 = 256;
pub const ROPE_THETA: f32 = 1_000_000.0;
pub const RMS_EPS: f32 = 1e-6;
pub const VOCAB: u32 = inkling2.VOCAB_UNPADDED; // 200058
pub const MARKOV_BLOCKS: u32 = 512;

const Bf16GemmPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    y_addr: u64,
    add_addr: u64,
    bias_addr: u64,
    M: u32,
    K: u32,
    S: u32,
    flags: u32,
};

const SiluMulPush = extern struct {
    gate_addr: u64,
    up_addr: u64,
    out_addr: u64,
    N: u32,
};

const MtpMixNormPush = extern struct {
    taps_addr: u64,
    norm_w_addr: u64,
    out_bf16: u64,
    out_f32: u64,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    dim: u32,
    tap_S: u32,
    row_offset: u32,
    eps: f32,
};

const MtpRopeKvPush = extern struct {
    q_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    k_dst_addr: u64,
    v_dst_addr: u64,
    pos0: u32,
    kv_cap: u32,
    mode: u32,
    rope_theta: f32,
    eps: f32,
};

const MtpSdpaPush = extern struct {
    q_addr: u64,
    k_ctx_addr: u64,
    v_ctx_addr: u64,
    k_blk_addr: u64,
    v_blk_addr: u64,
    out_addr: u64,
    anchor_pos: u32,
    ctx_start: u32,
    ctx_end: u32,
    ctx_cap: u32,
    blk_cap: u32,
    window: u32,
    scale: f32,
};

const MtpFoldPush = extern struct {
    lm_w_addr: u64,
    lm_s_addr: u64,
    lm_b_addr: u64,
    proj_t_addr: u64,
    bias_addr: u64,
    fold_w_addr: u64,
    fold_b_addr: u64,
    vocab_size: u32,
    K: u32,
    group_size: u32,
};

const MtpMarkovPush = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64,
    vocab_size: u32,
    step_idx: u32,
    num_blocks: u32,
    phase: u32,
};

const MtpLayerWeights = struct {
    is_local: bool,
    dflare_norm: u64,
    input_ln: u64,
    post_attn_ln: u64,
    q_norm: u64,
    k_norm: u64,
    k_norm_ctx: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    k_proj_ctx: u64,
    v_proj_ctx: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
};

const MtpPipes = struct {
    bf16_gemm: vk_ctx.ComputePipeline,
    silu_mul: vk_ctx.ComputePipeline,
    mix_norm: vk_ctx.ComputePipeline,
    rope_kv: vk_ctx.ComputePipeline,
    sdpa: vk_ctx.ComputePipeline,
    fold_lm_head: vk_ctx.ComputePipeline,
    markov: vk_ctx.ComputePipeline,

    fn init(ctx: *const vk_ctx.VkCtx) !MtpPipes {
        return .{
            .bf16_gemm = try ctx.createPipeline(&spv_bf16_gemm_s8, @sizeOf(Bf16GemmPush)),
            .silu_mul = try ctx.createPipeline(&spv_silu_mul_bf16, @sizeOf(SiluMulPush)),
            .mix_norm = try ctx.createPipeline(&spv_mtp_mix_norm, @sizeOf(MtpMixNormPush)),
            .rope_kv = try ctx.createPipeline(&spv_mtp_rope_kv, @sizeOf(MtpRopeKvPush)),
            .sdpa = try ctx.createPipeline(&spv_mtp_sdpa, @sizeOf(MtpSdpaPush)),
            .fold_lm_head = try ctx.createPipeline(&spv_mtp_fold_lm_head, @sizeOf(MtpFoldPush)),
            .markov = try ctx.createPipeline(&spv_mtp_markov, @sizeOf(MtpMarkovPush)),
        };
    }

    fn deinit(self: *const MtpPipes, ctx: *const vk_ctx.VkCtx) void {
        ctx.destroyPipeline(self.bf16_gemm);
        ctx.destroyPipeline(self.silu_mul);
        ctx.destroyPipeline(self.mix_norm);
        ctx.destroyPipeline(self.rope_kv);
        ctx.destroyPipeline(self.sdpa);
        ctx.destroyPipeline(self.fold_lm_head);
        ctx.destroyPipeline(self.markov);
    }
};

const MtpScratchLayout = struct {
    x_bf16: u64, // bf16 [8, DIM]
    normed_bf16: u64, // bf16 [8, DIM]
    ctx_bf16: u64, // bf16 [8, DIM]
    f_rnn_bf16: u64, // bf16 [1, DIM]
    q_bf16: u64, // bf16 [8, Q_DIM]
    k_bf16: u64, // bf16 [8, KV_DIM]
    v_bf16: u64, // bf16 [8, KV_DIM]
    k_blk: u64, // bf16 [8, 8, 128]
    v_blk: u64, // bf16 [8, 8, 128]
    attn_out: u64, // bf16 [8, Q_DIM]
    gate_bf16: u64, // bf16 [8, INTER]
    up_bf16: u64, // bf16 [8, INTER]
    mlp_mid: u64, // bf16 [8, INTER]
    h_normed: u64, // bf16 [8, DIM] (h = rows 1..7)
    base_logits: u64, // bf16 [7, VOCAB]
    f_term_f32: u64, // f32 [768]
    hf_proj_f32: u64, // f32 [7, 768]
    rnn_state_f32: u64, // f32 [256]
    latent_bf16: u64, // bf16 [256]
    part_val_f32: u64, // f32 [MARKOV_BLOCKS]
    part_idx_u32: u64, // u32 [MARKOV_BLOCKS]
    draft_toks_u32: u64, // u32 [8] (0 = anchor, 1..7 = drafted)
    total_size: u64,

    fn compute() MtpScratchLayout {
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: MtpScratchLayout = undefined;
        const OB: u64 = inkling2.MAX_BATCH;
        l.x_bf16 = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.normed_bf16 = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.ctx_bf16 = alloc(&off, OB * DIM * 2);
        l.f_rnn_bf16 = alloc(&off, DIM * 2);
        l.q_bf16 = alloc(&off, BLOCK_SIZE * Q_DIM * 2);
        l.k_bf16 = alloc(&off, OB * KV_DIM * 2);
        l.v_bf16 = alloc(&off, OB * KV_DIM * 2);
        l.k_blk = alloc(&off, NUM_KV_HEADS * BLOCK_SIZE * HEAD_DIM * 2);
        l.v_blk = alloc(&off, NUM_KV_HEADS * BLOCK_SIZE * HEAD_DIM * 2);
        l.attn_out = alloc(&off, BLOCK_SIZE * Q_DIM * 2);
        l.gate_bf16 = alloc(&off, BLOCK_SIZE * INTER * 2);
        l.up_bf16 = alloc(&off, BLOCK_SIZE * INTER * 2);
        l.mlp_mid = alloc(&off, BLOCK_SIZE * INTER * 2);
        l.h_normed = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.base_logits = alloc(&off, GAMMA * VOCAB * 2);
        l.f_term_f32 = alloc(&off, 3 * MARKOV_RANK * 4);
        l.hf_proj_f32 = alloc(&off, GAMMA * 3 * MARKOV_RANK * 4);
        l.rnn_state_f32 = alloc(&off, MARKOV_RANK * 4);
        l.latent_bf16 = alloc(&off, MARKOV_RANK * 2);
        l.part_val_f32 = alloc(&off, MARKOV_BLOCKS * 4);
        l.part_idx_u32 = alloc(&off, MARKOV_BLOCKS * 4);
        l.draft_toks_u32 = alloc(&off, BLOCK_SIZE * 4);
        l.total_size = off;
        return l;
    }
};

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub const Inkling2Mtp = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    target: *const inkling2.Inkling2Model,
    store: weights.WeightStore,
    pipes: MtpPipes,
    scratch: vk_ctx.GpuBuf,
    vram_scratch: ?vk_ctx.GpuBuf,
    sl: MtpScratchLayout,

    // Context KV rings for the 3 MTP layers: [3, 2, 8, 1024, 128] bf16 (~12 MiB total!)
    ctx_kv_slab: vk_ctx.GpuBuf,
    ctx_k_addr: [NUM_LAYERS]u64,
    ctx_v_addr: [NUM_LAYERS]u64,

    // Sliced rnn_proj weights (w_se [768,512], w_h [768,2304], w_f [768,2304]) + pre-folded vocab head
    rnn_split_slab: vk_ctx.GpuBuf,
    w_se_addr: u64,
    w_h_addr: u64,
    w_f_addr: u64,

    fold_w_buf: vk_ctx.GpuBuf, // bf16 [VOCAB, 256] (~102 MiB)
    fold_b_buf: vk_ctx.GpuBuf, // f32  [VOCAB] (~0.8 MiB)

    // Loaded weights
    fuse_alpha: [4][4]f32, // softmax(fuse_weight, axis=-1)
    layers: [NUM_LAYERS]MtpLayerWeights,
    norm_w: u64,
    mask_embed_addr: u64,
    mask_embed_host: [*]const u8,
    markov_dflare_norm: u64,
    markov_w1: u64,
    rnn_bias: u64,

    // Running state
    ctx_total: u32, // total committed positions observed (0 .. ctx_total-1)

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *const vk_ctx.VkCtx,
        target: *const inkling2.Inkling2Model,
        mtp_path: []const u8,
    ) !Inkling2Mtp {
        var store = weights.WeightStore.initWithReserve(allocator, ctx, 256 * 1024 * 1024);
        errdefer store.deinit();

        const loaded = try store.loadSafetensorsFile(mtp_path, null);
        if (ctx.info.is_discrete) {
            std.debug.print("Inkling2 MTP loaded {d} tensors ({d:.1} MiB: {d:.1} MiB VRAM + {d:.1} MiB host RAM)\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.host_bytes)) / (1024.0 * 1024.0),
            });
        } else {
            std.debug.print("Inkling2 MTP loaded {d} tensors ({d:.1} MiB)\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0),
            });
        }

        const pipes = try MtpPipes.init(ctx);
        errdefer pipes.deinit(ctx);

        const sl = MtpScratchLayout.compute();
        const scratch = try ctx.allocBuf(sl.total_size);
        errdefer ctx.freeBuf(scratch);
        @memset(scratch.slice(), 0);

        var vram_scratch: ?vk_ctx.GpuBuf = null;
        if (ctx.info.is_discrete) {
            if (ctx.allocDeviceBuf(sl.total_size)) |vs| {
                try ctx.zeroBuf(vs, 0, vs.size);
                vram_scratch = vs;
            } else |_| {}
        }
        errdefer if (vram_scratch) |vs| ctx.freeBuf(vs);

        // Compute fuse_alpha = softmax(fuse_weight[4,4], axis=-1) on CPU
        const fw_t = try store.require("fuse_weight");
        const fw_ptr: [*]const u16 = @ptrCast(@alignCast(try store.hostPtr(fw_t)));
        var fuse_alpha: [4][4]f32 = undefined;
        for (0..4) |r| {
            var vals: [4]f32 = undefined;
            var mx: f32 = -1e30;
            for (0..4) |c| {
                vals[c] = bf16BitsToF32(fw_ptr[r * 4 + c]);
                if (vals[c] > mx) mx = vals[c];
            }
            var sum: f32 = 0.0;
            for (0..4) |c| {
                vals[c] = @exp(vals[c] - mx);
                sum += vals[c];
            }
            for (0..4) |c| fuse_alpha[r][c] = vals[c] / sum;
        }

        // Bind 3 layers
        var layers: [NUM_LAYERS]MtpLayerWeights = undefined;
        for (0..NUM_LAYERS) |i| {
            layers[i] = .{
                .is_local = (i == 0 or i == 2),
                .dflare_norm = (try store.requireFmt("layers.{d}.dflare_norm.weight", .{i})).addr,
                .input_ln = (try store.requireFmt("layers.{d}.input_layernorm.weight", .{i})).addr,
                .post_attn_ln = (try store.requireFmt("layers.{d}.post_attention_layernorm.weight", .{i})).addr,
                .q_norm = (try store.requireFmt("layers.{d}.self_attn.q_norm.weight", .{i})).addr,
                .k_norm = (try store.requireFmt("layers.{d}.self_attn.k_norm.weight", .{i})).addr,
                .k_norm_ctx = (try store.requireFmt("layers.{d}.self_attn.k_norm_ctx.weight", .{i})).addr,
                .q_proj = (try store.requireFmt("layers.{d}.self_attn.q_proj.weight", .{i})).addr,
                .k_proj = (try store.requireFmt("layers.{d}.self_attn.k_proj.weight", .{i})).addr,
                .v_proj = (try store.requireFmt("layers.{d}.self_attn.v_proj.weight", .{i})).addr,
                .o_proj = (try store.requireFmt("layers.{d}.self_attn.o_proj.weight", .{i})).addr,
                .k_proj_ctx = (try store.requireFmt("layers.{d}.self_attn.k_proj_ctx.weight", .{i})).addr,
                .v_proj_ctx = (try store.requireFmt("layers.{d}.self_attn.v_proj_ctx.weight", .{i})).addr,
                .gate_proj = (try store.requireFmt("layers.{d}.mlp.gate_proj.weight", .{i})).addr,
                .up_proj = (try store.requireFmt("layers.{d}.mlp.up_proj.weight", .{i})).addr,
                .down_proj = (try store.requireFmt("layers.{d}.mlp.down_proj.weight", .{i})).addr,
            };
        }

        const norm_w = (try store.require("norm.weight")).addr;
        const mask_t = try store.require("mask_embed");
        const mask_embed_host = try store.hostPtr(mask_t);
        const markov_dflare_norm = (try store.require("markov_head.dflare_norm.weight")).addr;
        const markov_w1 = (try store.require("markov_head.markov_w1.weight")).addr;
        const rnn_bias = (try store.require("markov_head.rnn_proj.bias")).addr;

        // Slice rnn_proj.weight [768, 5120] -> w_se [768,512], w_h [768,2304], w_f [768,2304]
        const rnn_w_t = try store.require("markov_head.rnn_proj.weight");
        const rnn_w_ptr: [*]const u16 = @ptrCast(@alignCast(try store.hostPtr(rnn_w_t)));
        const w_se_bytes: u64 = (768 * 512 * 2 + 255) & ~@as(u64, 255);
        const w_h_bytes: u64 = (768 * DIM * 2 + 255) & ~@as(u64, 255);
        const w_f_bytes: u64 = (768 * DIM * 2 + 255) & ~@as(u64, 255);
        const rnn_split_slab = try ctx.allocDeviceBuf(w_se_bytes + w_h_bytes + w_f_bytes);
        errdefer ctx.freeBuf(rnn_split_slab);
        const rnn_tmp = try allocator.alloc(u8, @intCast(w_se_bytes + w_h_bytes + w_f_bytes));
        defer allocator.free(rnn_tmp);

        const w_se_dst: [*]u16 = @ptrCast(@alignCast(rnn_tmp.ptr));
        const w_h_dst: [*]u16 = @ptrCast(@alignCast(rnn_tmp.ptr + @as(usize, @intCast(w_se_bytes))));
        const w_f_dst: [*]u16 = @ptrCast(@alignCast(rnn_tmp.ptr + @as(usize, @intCast(w_se_bytes + w_h_bytes))));
        for (0..768) |row| {
            const src_row = rnn_w_ptr + row * 5120;
            @memcpy(w_se_dst[row * 512 .. row * 512 + 512], src_row[0..512]);
            @memcpy(w_h_dst[row * DIM .. row * DIM + DIM], src_row[512 .. 512 + DIM]);
            @memcpy(w_f_dst[row * DIM .. row * DIM + DIM], src_row[512 + DIM .. 512 + 2 * DIM]);
        }
        try ctx.uploadBuf(rnn_split_slab, 0, rnn_tmp);

        // Pre-fold target lm_head @ hidden_out.weight -> fold_w[VOCAB, 256] bf16 & fold_b[VOCAB] f32 on GPU!
        const h_out_w_t = try store.require("markov_head.hidden_out.weight"); // bf16 [2304, 256]
        const h_out_b_t = try store.require("markov_head.hidden_out.bias"); // bf16 [2304]
        const h_out_w_ptr: [*]const u16 = @ptrCast(@alignCast(try store.hostPtr(h_out_w_t)));

        const proj_t_buf = try ctx.allocBuf(MARKOV_RANK * DIM * 2);
        defer ctx.freeBuf(proj_t_buf);
        const pt_dst: [*]u16 = @ptrCast(@alignCast(proj_t_buf.mapped));
        for (0..DIM) |k| {
            for (0..MARKOV_RANK) |r| {
                pt_dst[r * DIM + k] = h_out_w_ptr[k * MARKOV_RANK + r];
            }
        }

        const fold_w_buf = try ctx.allocDeviceBuf(@as(u64, VOCAB) * MARKOV_RANK * 2);
        errdefer ctx.freeBuf(fold_w_buf);
        const fold_b_buf = try ctx.allocDeviceBuf(@as(u64, VOCAB) * 4);
        errdefer ctx.freeBuf(fold_b_buf);

        {
            var b = ctx.batch();
            try b.begin();
            const fpc = MtpFoldPush{
                .lm_w_addr = target.lm_head.w,
                .lm_s_addr = target.lm_head.s,
                .lm_b_addr = target.lm_head.b,
                .proj_t_addr = proj_t_buf.addr,
                .bias_addr = h_out_b_t.addr,
                .fold_w_addr = fold_w_buf.addr,
                .fold_b_addr = fold_b_buf.addr,
                .vocab_size = VOCAB,
                .K = DIM,
                .group_size = 64,
            };
            b.dispatch(pipes.fold_lm_head, &fpc, 4096, 1, 1);
            try b.submitAndWait();
        }

        // Allocate context KV ring slab [3 layers * 2 * 8 * 1024 * 128 * 2 B = 12 MiB]
        const one_kv_bytes: u64 = (@as(u64, NUM_KV_HEADS) * CTX_CAP * HEAD_DIM * 2 + 255) & ~@as(u64, 255);
        const ctx_kv_slab = try ctx.allocDeviceBuf(NUM_LAYERS * 2 * one_kv_bytes);
        errdefer ctx.freeBuf(ctx_kv_slab);
        try ctx.zeroBuf(ctx_kv_slab, 0, ctx_kv_slab.size);

        var ctx_k_addr: [NUM_LAYERS]u64 = undefined;
        var ctx_v_addr: [NUM_LAYERS]u64 = undefined;
        var off: u64 = 0;
        for (0..NUM_LAYERS) |i| {
            ctx_k_addr[i] = ctx_kv_slab.addr + off;
            off += one_kv_bytes;
            ctx_v_addr[i] = ctx_kv_slab.addr + off;
            off += one_kv_bytes;
        }

        return Inkling2Mtp{
            .allocator = allocator,
            .ctx = ctx,
            .target = target,
            .store = store,
            .pipes = pipes,
            .scratch = scratch,
            .vram_scratch = vram_scratch,
            .sl = sl,
            .ctx_kv_slab = ctx_kv_slab,
            .ctx_k_addr = ctx_k_addr,
            .ctx_v_addr = ctx_v_addr,
            .rnn_split_slab = rnn_split_slab,
            .w_se_addr = rnn_split_slab.addr,
            .w_h_addr = rnn_split_slab.addr + w_se_bytes,
            .w_f_addr = rnn_split_slab.addr + w_se_bytes + w_h_bytes,
            .fold_w_buf = fold_w_buf,
            .fold_b_buf = fold_b_buf,
            .fuse_alpha = fuse_alpha,
            .layers = layers,
            .norm_w = norm_w,
            .mask_embed_addr = mask_t.addr,
            .mask_embed_host = mask_embed_host,
            .markov_dflare_norm = markov_dflare_norm,
            .markov_w1 = markov_w1,
            .rnn_bias = rnn_bias,
            .ctx_total = 0,
        };
    }

    pub fn deinit(self: *Inkling2Mtp) void {
        self.ctx.freeBuf(self.ctx_kv_slab);
        self.ctx.freeBuf(self.fold_b_buf);
        self.ctx.freeBuf(self.fold_w_buf);
        self.ctx.freeBuf(self.rnn_split_slab);
        if (self.vram_scratch) |vs| self.ctx.freeBuf(vs);
        self.ctx.freeBuf(self.scratch);
        self.pipes.deinit(self.ctx);
        self.store.deinit();
    }

    pub fn reset(self: *Inkling2Mtp) void {
        self.ctx.zeroBuf(self.ctx_kv_slab, 0, self.ctx_kv_slab.size) catch {};
        self.ctx_total = 0;
    }

    pub fn scratchBuf(self: *const Inkling2Mtp) vk_ctx.GpuBuf {
        return self.vram_scratch orelse self.scratch;
    }

    pub fn fRnnOffset(self: *const Inkling2Mtp) u64 {
        return self.sl.f_rnn_bf16;
    }

    pub fn fRnnBytes() u64 {
        return DIM * 2;
    }

    fn sAddr(self: *const Inkling2Mtp, off: u64) u64 {
        return self.scratchBuf().addr + off;
    }

    /// Observe `keep` committed rows (`0..keep-1` out of `tap_S`) from `target.tapsAddr()`
    /// starting at absolute position `pos0`, AND stage `f_rnn` from row `keep - 1` (all in 1 submit!).
    pub fn observeAndStage(self: *Inkling2Mtp, tap_S: u32, keep: u32, pos0: u32) !void {
        if (keep == 0) return;
        const gy: u32 = (keep + 7) / 8;

        var b = self.ctx.batch();
        try b.begin();

        for (0..NUM_LAYERS) |i| {
            const lw = self.layers[i];
            const mix_pc = MtpMixNormPush{
                .taps_addr = self.target.tapsAddr(),
                .norm_w_addr = lw.dflare_norm,
                .out_bf16 = self.sAddr(self.sl.ctx_bf16),
                .out_f32 = 0,
                .a0 = self.fuse_alpha[i][0],
                .a1 = self.fuse_alpha[i][1],
                .a2 = self.fuse_alpha[i][2],
                .a3 = self.fuse_alpha[i][3],
                .dim = DIM,
                .tap_S = tap_S,
                .row_offset = 0,
                .eps = RMS_EPS,
            };
            b.dispatch(self.pipes.mix_norm, &mix_pc, keep, 1, 1);
            b.barrier();

            const k_pc = Bf16GemmPush{
                .x_addr = self.sAddr(self.sl.ctx_bf16),
                .w_addr = lw.k_proj_ctx,
                .y_addr = self.sAddr(self.sl.k_bf16),
                .add_addr = 0,
                .bias_addr = 0,
                .M = KV_DIM,
                .K = DIM,
                .S = keep,
                .flags = 0,
            };
            const v_pc = Bf16GemmPush{
                .x_addr = self.sAddr(self.sl.ctx_bf16),
                .w_addr = lw.v_proj_ctx,
                .y_addr = self.sAddr(self.sl.v_bf16),
                .add_addr = 0,
                .bias_addr = 0,
                .M = KV_DIM,
                .K = DIM,
                .S = keep,
                .flags = 0,
            };
            b.dispatch(self.pipes.bf16_gemm, &k_pc, (KV_DIM + 3) / 4, gy, 1);
            b.dispatch(self.pipes.bf16_gemm, &v_pc, (KV_DIM + 3) / 4, gy, 1);
            b.barrier();

            const rk_pc = MtpRopeKvPush{
                .q_addr = 0,
                .k_in_addr = self.sAddr(self.sl.k_bf16),
                .v_in_addr = self.sAddr(self.sl.v_bf16),
                .q_norm_addr = 0,
                .k_norm_addr = lw.k_norm_ctx,
                .k_dst_addr = self.ctx_k_addr[i],
                .v_dst_addr = self.ctx_v_addr[i],
                .pos0 = pos0,
                .kv_cap = CTX_CAP,
                .mode = 0,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
            };
            b.dispatch(self.pipes.rope_kv, &rk_pc, 16, keep, 1);
            b.barrier();
        }

        // Stage f_rnn from the last committed row (keep - 1)
        const f_pc = MtpMixNormPush{
            .taps_addr = self.target.tapsAddr(),
            .norm_w_addr = self.markov_dflare_norm,
            .out_bf16 = self.sAddr(self.sl.f_rnn_bf16),
            .out_f32 = 0,
            .a0 = self.fuse_alpha[3][0],
            .a1 = self.fuse_alpha[3][1],
            .a2 = self.fuse_alpha[3][2],
            .a3 = self.fuse_alpha[3][3],
            .dim = DIM,
            .tap_S = tap_S,
            .row_offset = keep - 1,
            .eps = RMS_EPS,
        };
        b.dispatch(self.pipes.mix_norm, &f_pc, 1, 1, 1);

        try b.submitAndWait();
        self.ctx_total = pos0 + keep;
    }

    /// Drafts `num_draft` (`1..GAMMA`) tokens after `anchor` at `anchor_pos` in ONE SINGLE Vulkan submit!
    /// Returns the drafted tokens `[0..num_draft]` (written into `out_drafts`).
    pub fn draft(self: *Inkling2Mtp, anchor: u32, anchor_pos: u32, num_draft: u32, out_drafts: []u32) !void {
        const gamma: u32 = @min(num_draft, GAMMA);
        const block: u32 = gamma + 1;
        const gy_blk: u32 = (block + 7) / 8;
        const gy_gam: u32 = (gamma + 7) / 8;

        // Pre-populate mask_embed into x_bf16[1..block] and draft_toks[0] = anchor
        const dim_bytes: usize = DIM * 2;
        const x_host = self.scratch.mapped + @as(usize, @intCast(self.sl.x_bf16));
        for (1..block) |r| {
            @memcpy(x_host[r * dim_bytes .. (r + 1) * dim_bytes], self.mask_embed_host[0..dim_bytes]);
        }
        const dtok_host: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.draft_toks_u32))));
        dtok_host[0] = anchor;

        const ctx_start: u32 = if (self.ctx_total > CTX_CAP) (self.ctx_total - CTX_CAP) else 0;
        const ctx_end: u32 = self.ctx_total;

        var b = self.ctx.batch();
        try b.begin();

        if (self.vram_scratch) |vs| {
            b.copyBuf(self.scratch, self.sl.x_bf16 + dim_bytes, vs, self.sl.x_bf16 + dim_bytes, @as(u64, gamma) * dim_bytes);
            b.copyBuf(self.scratch, self.sl.draft_toks_u32, vs, self.sl.draft_toks_u32, 4);
            b.barrierTransferToCompute();
        }

        // 1. Embed anchor token into x_bf16[0]
        const emb_pc = inkling2.EmbedAffine4Push{
            .w_addr = self.target.embed_tokens.w,
            .s_addr = self.target.embed_tokens.s,
            .b_addr = self.target.embed_tokens.b,
            .norm_w_addr = self.target.embed_norm,
            .out_bf16 = self.sAddr(self.sl.x_bf16),
            .out_f32 = 0,
            .tok_ids_addr = 0,
            .tok_id = anchor,
            .dim = DIM,
            .group_size = 64,
            .eps = RMS_EPS,
        };
        b.dispatch(self.target.pipes.embed_affine4, &emb_pc, 1, 1, 1);
        b.barrier();

        // 2. 3 dense BF16 MTP transformer layers (block = gamma + 1 <= 8)
        for (0..NUM_LAYERS) |i| {
            const lw = self.layers[i];

            const ln1_pc = inkling2.RmsNormPush{
                .x_addr = self.sAddr(self.sl.x_bf16),
                .w_addr = lw.input_ln,
                .out_addr = self.sAddr(self.sl.normed_bf16),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 0,
            };
            b.dispatch(self.target.pipes.rms_norm, &ln1_pc, block, 1, 1);
            b.barrier();

            const q_pc = Bf16GemmPush{ .x_addr = self.sAddr(self.sl.normed_bf16), .w_addr = lw.q_proj, .y_addr = self.sAddr(self.sl.q_bf16), .add_addr = 0, .bias_addr = 0, .M = Q_DIM, .K = DIM, .S = block, .flags = 0 };
            const k_pc = Bf16GemmPush{ .x_addr = self.sAddr(self.sl.normed_bf16), .w_addr = lw.k_proj, .y_addr = self.sAddr(self.sl.k_bf16), .add_addr = 0, .bias_addr = 0, .M = KV_DIM, .K = DIM, .S = block, .flags = 0 };
            const v_pc = Bf16GemmPush{ .x_addr = self.sAddr(self.sl.normed_bf16), .w_addr = lw.v_proj, .y_addr = self.sAddr(self.sl.v_bf16), .add_addr = 0, .bias_addr = 0, .M = KV_DIM, .K = DIM, .S = block, .flags = 0 };
            b.dispatch(self.pipes.bf16_gemm, &q_pc, (Q_DIM + 3) / 4, gy_blk, 1);
            b.dispatch(self.pipes.bf16_gemm, &k_pc, (KV_DIM + 3) / 4, gy_blk, 1);
            b.dispatch(self.pipes.bf16_gemm, &v_pc, (KV_DIM + 3) / 4, gy_blk, 1);
            b.barrier();

            const rk_pc = MtpRopeKvPush{
                .q_addr = self.sAddr(self.sl.q_bf16),
                .k_in_addr = self.sAddr(self.sl.k_bf16),
                .v_in_addr = self.sAddr(self.sl.v_bf16),
                .q_norm_addr = lw.q_norm,
                .k_norm_addr = lw.k_norm,
                .k_dst_addr = self.sAddr(self.sl.k_blk),
                .v_dst_addr = self.sAddr(self.sl.v_blk),
                .pos0 = anchor_pos,
                .kv_cap = BLOCK_SIZE,
                .mode = 1,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
            };
            b.dispatch(self.pipes.rope_kv, &rk_pc, 40, block, 1);
            b.barrier();

            const sdpa_pc = MtpSdpaPush{
                .q_addr = self.sAddr(self.sl.q_bf16),
                .k_ctx_addr = self.ctx_k_addr[i],
                .v_ctx_addr = self.ctx_v_addr[i],
                .k_blk_addr = self.sAddr(self.sl.k_blk),
                .v_blk_addr = self.sAddr(self.sl.v_blk),
                .out_addr = self.sAddr(self.sl.attn_out),
                .anchor_pos = anchor_pos,
                .ctx_start = ctx_start,
                .ctx_end = ctx_end,
                .ctx_cap = CTX_CAP,
                .blk_cap = BLOCK_SIZE,
                .window = if (lw.is_local) CTX_CAP else 0,
                .scale = 1.0 / @sqrt(@as(f32, HEAD_DIM)),
            };
            b.dispatch(self.pipes.sdpa, &sdpa_pc, NUM_HEADS, block, 1);
            b.barrier();

            // o_proj + residual add into x_bf16!
            const o_pc = Bf16GemmPush{
                .x_addr = self.sAddr(self.sl.attn_out),
                .w_addr = lw.o_proj,
                .y_addr = self.sAddr(self.sl.x_bf16),
                .add_addr = self.sAddr(self.sl.x_bf16),
                .bias_addr = 0,
                .M = DIM,
                .K = Q_DIM,
                .S = block,
                .flags = 0,
            };
            b.dispatch(self.pipes.bf16_gemm, &o_pc, (DIM + 3) / 4, gy_blk, 1);
            b.barrier();

            // Post-attention norm + SwiGLU MLP + residual add
            const ln2_pc = inkling2.RmsNormPush{
                .x_addr = self.sAddr(self.sl.x_bf16),
                .w_addr = lw.post_attn_ln,
                .out_addr = self.sAddr(self.sl.normed_bf16),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 0,
            };
            b.dispatch(self.target.pipes.rms_norm, &ln2_pc, block, 1, 1);
            b.barrier();

            const gp_pc = Bf16GemmPush{ .x_addr = self.sAddr(self.sl.normed_bf16), .w_addr = lw.gate_proj, .y_addr = self.sAddr(self.sl.gate_bf16), .add_addr = 0, .bias_addr = 0, .M = INTER, .K = DIM, .S = block, .flags = 0 };
            const up_pc = Bf16GemmPush{ .x_addr = self.sAddr(self.sl.normed_bf16), .w_addr = lw.up_proj, .y_addr = self.sAddr(self.sl.up_bf16), .add_addr = 0, .bias_addr = 0, .M = INTER, .K = DIM, .S = block, .flags = 0 };
            b.dispatch(self.pipes.bf16_gemm, &gp_pc, (INTER + 3) / 4, gy_blk, 1);
            b.dispatch(self.pipes.bf16_gemm, &up_pc, (INTER + 3) / 4, gy_blk, 1);
            b.barrier();

            const sm_pc = SiluMulPush{
                .gate_addr = self.sAddr(self.sl.gate_bf16),
                .up_addr = self.sAddr(self.sl.up_bf16),
                .out_addr = self.sAddr(self.sl.mlp_mid),
                .N = block * INTER,
            };
            b.dispatch(self.pipes.silu_mul, &sm_pc, (block * INTER + 255) / 256, 1, 1);
            b.barrier();

            const dn_pc = Bf16GemmPush{
                .x_addr = self.sAddr(self.sl.mlp_mid),
                .w_addr = lw.down_proj,
                .y_addr = self.sAddr(self.sl.x_bf16),
                .add_addr = self.sAddr(self.sl.x_bf16),
                .bias_addr = 0,
                .M = DIM,
                .K = INTER,
                .S = block,
                .flags = 0,
            };
            b.dispatch(self.pipes.bf16_gemm, &dn_pc, (DIM + 3) / 4, gy_blk, 1);
            b.barrier();
        }

        // 3. Final MTP RMSNorm on rows 1..block-1 -> h[gamma, DIM]
        const h_in_addr = self.sAddr(self.sl.x_bf16) + DIM * 2;
        const h_out_addr = self.sAddr(self.sl.h_normed);
        const fn_pc = inkling2.RmsNormPush{
            .x_addr = h_in_addr,
            .w_addr = self.norm_w,
            .out_addr = h_out_addr,
            .dim = DIM,
            .eps = RMS_EPS,
            .flags = 0,
        };
        b.dispatch(self.target.pipes.rms_norm, &fn_pc, gamma, 1, 1);
        b.barrier();

        // 4. Batched base logits = lm_head(h[gamma, DIM]) AND precompute f_term = f_rnn @ w_f^T + rnn_bias CONCURRENTLY!
        const lm_pipe = if (gamma <= 1) self.target.pipes.qmm_affine4 else self.target.pipes.qmm_affine4_s8;
        const lm_pc = inkling2.QmmAffine4Push{
            .x_addr = h_out_addr,
            .w_addr = self.target.lm_head.w,
            .s_addr = self.target.lm_head.s,
            .b_addr = self.target.lm_head.b,
            .y_addr = self.sAddr(self.sl.base_logits),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = gamma,
        };
        const ft_pc = Bf16GemmPush{
            .x_addr = self.sAddr(self.sl.f_rnn_bf16),
            .w_addr = self.w_f_addr,
            .y_addr = self.sAddr(self.sl.f_term_f32),
            .add_addr = 0,
            .bias_addr = self.rnn_bias,
            .M = 3 * MARKOV_RANK,
            .K = DIM,
            .S = 1,
            .flags = 1, // write f32
        };
        const lm_rpw: u32 = if (self.target.pipes.use_simd16) 8 else 4;
        b.dispatch(lm_pipe, &lm_pc, (VOCAB + lm_rpw - 1) / lm_rpw, gy_gam, 1);
        b.dispatch(self.pipes.bf16_gemm, &ft_pc, (3 * MARKOV_RANK + 3) / 4, 1, 1);
        b.barrier();

        // 5. Precompute hf_proj[gamma, 768] = h @ w_h^T + bcast(f_term_f32)
        const hf_pc = Bf16GemmPush{
            .x_addr = h_out_addr,
            .w_addr = self.w_h_addr,
            .y_addr = self.sAddr(self.sl.hf_proj_f32),
            .add_addr = self.sAddr(self.sl.f_term_f32),
            .bias_addr = 0,
            .M = 3 * MARKOV_RANK,
            .K = DIM,
            .S = gamma,
            .flags = 3, // bit 0: write f32, bit 1: add_addr is broadcast f32[M]
        };
        b.dispatch(self.pipes.bf16_gemm, &hf_pc, (3 * MARKOV_RANK + 3) / 4, gy_gam, 1);
        b.barrier();

        // 6. All `gamma` Markov RNN + Pre-Folded Vocab Argmax steps chained in ONE GPU submit!
        for (0..gamma) |step_i| {
            const s_u32: u32 = @intCast(step_i);
            const p0 = MtpMarkovPush{
                .a_addr = self.sAddr(self.sl.rnn_state_f32),
                .b_addr = self.markov_w1,
                .c_addr = self.w_se_addr,
                .d_addr = self.sAddr(self.sl.hf_proj_f32),
                .e_addr = self.sAddr(self.sl.latent_bf16),
                .f_addr = self.sAddr(self.sl.draft_toks_u32),
                .vocab_size = VOCAB,
                .step_idx = s_u32,
                .num_blocks = MARKOV_BLOCKS,
                .phase = 0,
            };
            b.dispatch(self.pipes.markov, &p0, 1, 1, 1);
            b.barrier();

            const p1 = MtpMarkovPush{
                .a_addr = self.sAddr(self.sl.latent_bf16),
                .b_addr = self.fold_w_buf.addr,
                .c_addr = self.fold_b_buf.addr,
                .d_addr = self.sAddr(self.sl.base_logits),
                .e_addr = self.sAddr(self.sl.part_val_f32),
                .f_addr = self.sAddr(self.sl.part_idx_u32),
                .vocab_size = VOCAB,
                .step_idx = s_u32,
                .num_blocks = MARKOV_BLOCKS,
                .phase = 1,
            };
            b.dispatch(self.pipes.markov, &p1, MARKOV_BLOCKS, 1, 1);
            b.barrier();

            const p2 = MtpMarkovPush{
                .a_addr = self.sAddr(self.sl.part_val_f32),
                .b_addr = self.sAddr(self.sl.part_idx_u32),
                .c_addr = self.sAddr(self.sl.draft_toks_u32),
                .d_addr = 0,
                .e_addr = 0,
                .f_addr = 0,
                .vocab_size = VOCAB,
                .step_idx = s_u32,
                .num_blocks = MARKOV_BLOCKS,
                .phase = 2,
            };
            b.dispatch(self.pipes.markov, &p2, 1, 1, 1);
            b.barrier();
        }

        if (self.vram_scratch) |vs| {
            b.barrierComputeToTransfer();
            b.copyBuf(vs, self.sl.draft_toks_u32, self.scratch, self.sl.draft_toks_u32, @as(u64, gamma + 1) * 4);
        }

        try b.submitAndWait();

        for (0..gamma) |i| {
            out_drafts[i] = dtok_host[i + 1];
        }
    }
};
