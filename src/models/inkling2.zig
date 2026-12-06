const std = @import("std");
const vk_ctx = @import("../backend/vk_ctx.zig");
const weights = @import("../weights.zig");

const spv_rms_norm align(4) = @embedFile("spv_rms_norm").*;
const spv_qmm_affine4 align(4) = @embedFile("spv_qmm_affine4").*;
const spv_embed_affine4 align(4) = @embedFile("spv_embed_affine4").*;
const spv_depth_attn align(4) = @embedFile("spv_inkling_depth_attn").*;
const spv_msg_down align(4) = @embedFile("spv_inkling_msg_down").*;
const spv_msg_apply align(4) = @embedFile("spv_inkling_msg_apply").*;
const spv_sconv align(4) = @embedFile("spv_inkling_sconv").*;
const spv_qkvr_kv align(4) = @embedFile("spv_inkling_qkvr_kv").*;
const spv_rel_attn align(4) = @embedFile("spv_inkling_rel_attn_decode").*;
const spv_moe_router align(4) = @embedFile("spv_inkling_moe_router").*;
const spv_moe_gate_up align(4) = @embedFile("spv_inkling_moe_gate_up").*;
const spv_moe_down_combine align(4) = @embedFile("spv_inkling_moe_down_combine").*;
const spv_argmax_softcap align(4) = @embedFile("spv_inkling_argmax_softcap").*;

pub const DIM: u32 = 2304;
pub const NUM_LAYERS: usize = 24;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const NUM_PASSES: usize = 3;
pub const NUM_VISITS: usize = 48; // 6 + 12*3 + 6
pub const NUM_HEADS: u32 = 24;
pub const NUM_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const Q_DIM: u32 = NUM_HEADS * HEAD_DIM; // 3072
pub const KV_DIM: u32 = NUM_KV_HEADS * HEAD_DIM; // 1024
pub const D_REL: u32 = 16;
pub const R_DIM: u32 = NUM_HEADS * D_REL; // 384
pub const REL_EXTENT: u32 = 1024;
pub const SLIDING_WINDOW: u32 = 1024;
pub const NUM_EXPERTS: u32 = 128;
pub const TOP_K: u32 = 8;
pub const INTERMEDIATE: u32 = 1152;
pub const VOCAB_PADDED: u32 = 201024;
pub const VOCAB_UNPADDED: u32 = 200058;
pub const GATE_RANK: u32 = 64;
pub const RMS_EPS: f32 = 1e-6;

// Push constant structs (must match GLSL shaders byte-for-byte)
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
};

const EmbedAffine4Push = extern struct {
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    norm_w_addr: u64,
    out_bf16: u64,
    out_f32: u64,
    tok_id: u32,
    dim: u32,
    group_size: u32,
    eps: f32,
};

const DepthAttnPush = extern struct {
    blocks_addr: u64,
    partial_addr: u64,
    query_addr: u64,
    out_addr: u64,
    save_norm_addr: u64,
    post_norm_w: u64,
    num_blocks: u32,
    dim: u32,
    scale: f32,
    flags: u32,
};

const MsgDownPush = extern struct {
    h_addr: u64,
    m_addr: u64,
    down_w_addr: u64,
    out_addr: u64,
    dim: u32,
    rank: u32,
    eps: f32,
    phase: u32,
};

const MsgApplyPush = extern struct {
    h_addr: u64,
    m_addr: u64,
    down_addr: u64,
    forget_w: u64,
    msg_w: u64,
    out_addr: u64,
    dim: u32,
    rank: u32,
};

const SconvPush = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    dyn_w_addr: u64,
    add_res_addr: u64,
    out_bf16: u64,
    out_f32: u64,
    C: u32,
    num_heads: u32,
    mode: u32,
};

const QkvrKvPush = extern struct {
    q_addr: u64,
    q_scale_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    r_addr: u64,
    r_scale_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    kv_slot: u32,
    kv_stride: u32,
    tau: f32,
    eps: f32,
};

const RelAttnPush = extern struct {
    q_addr: u64,
    r_addr: u64,
    rel_proj_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    sink_addr: u64,
    gate_addr: u64,
    out_addr: u64,
    pos: u32,
    window: u32,
    rel_extent: u32,
    kv_stride: u32,
    scale: f32,
};

const MoeRouterPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    bias_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64,
    dim: u32,
    num_experts: u32,
    top_k: u32,
    route_scale: f32,
    phase: u32,
};

const MoeGateUpPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    gs_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    mode: u32,
};

const MoeDownCombinePush = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    gs_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
    top_k: u32,
    mode: u32,
};

const ArgmaxSoftcapPush = extern struct {
    logits_bf16: u64,
    logits_f32: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    vocab_size: u32,
    softcap: f32,
};

const Affine4Linear = struct {
    w: u64,
    s: u64,
    b: u64,
};

const MessageGateWeights = struct {
    down_w: u64,
    forget_w: u64,
    msg_w: u64,
};

const LayerWeights = struct {
    is_full: bool,
    is_block_boundary: bool,
    is_core: bool,
    is_mxfp8: bool,

    // Norms
    input_ln: u64, // sliding
    q_ln: u64, // full
    k_ln: u64, // full
    v_ln: u64, // full
    post_attn_ln: u64,

    // Depth attention queries (f32)
    attn_query: u64, // 0 on layer 0
    mlp_query: u64,

    // Message gates (core layers 6..17 only)
    q_mg: MessageGateWeights,
    k_mg: MessageGateWeights,
    v_mg: MessageGateWeights,
    mlp_mg: MessageGateWeights,

    // Attention projections (affine4 g=64)
    q_proj: Affine4Linear,
    k_proj: Affine4Linear,
    v_proj: Affine4Linear,
    r_proj: Affine4Linear,
    gate_proj: Affine4Linear,
    sink_proj: Affine4Linear,
    o_proj: Affine4Linear,

    // Attention clips & rel_logits_proj
    q_l2_scale: u64,
    rel_l2_scale: u64,
    rel_logits_proj: u64,

    // Short convolutions
    k_sconv_w: u64, // static: [1024, 4] or dynamic static_weight: [4, 1024]
    k_sconv_proj: Affine4Linear, // dynamic only
    v_sconv_w: u64,
    v_sconv_proj: Affine4Linear, // dynamic only
    post_attn_conv_w: u64,
    post_mlp_conv_w: u64,

    // MoE
    router_w: u64,
    router_bias: u64,
    gate_up_w: u64,
    gate_up_s: u64,
    gate_up_gs: u64, // 0 for MXFP8
    down_w: u64,
    down_s: u64,
    down_gs: u64, // 0 for MXFP8
};

const VisitCache = struct {
    k_addr: u64,
    v_addr: u64,
    max_kv: u32,
    kv_stride: u32,
    conv_k: u64, // f32 [3, 1024]
    conv_v: u64, // f32 [3, 1024]
    conv_attn: u64, // f32 [3, 2304]
    conv_mlp: u64, // f32 [3, 2304]
};

const Pipelines = struct {
    rms_norm: vk_ctx.ComputePipeline,
    qmm_affine4: vk_ctx.ComputePipeline,
    embed_affine4: vk_ctx.ComputePipeline,
    depth_attn: vk_ctx.ComputePipeline,
    msg_down: vk_ctx.ComputePipeline,
    msg_apply: vk_ctx.ComputePipeline,
    sconv: vk_ctx.ComputePipeline,
    qkvr_kv: vk_ctx.ComputePipeline,
    rel_attn: vk_ctx.ComputePipeline,
    moe_router: vk_ctx.ComputePipeline,
    moe_gate_up: vk_ctx.ComputePipeline,
    moe_down_combine: vk_ctx.ComputePipeline,
    argmax_softcap: vk_ctx.ComputePipeline,

    fn init(ctx: *const vk_ctx.VkCtx) !Pipelines {
        return .{
            .rms_norm = try ctx.createPipeline(&spv_rms_norm, @sizeOf(RmsNormPush)),
            .qmm_affine4 = try ctx.createPipeline(&spv_qmm_affine4, @sizeOf(QmmAffine4Push)),
            .embed_affine4 = try ctx.createPipeline(&spv_embed_affine4, @sizeOf(EmbedAffine4Push)),
            .depth_attn = try ctx.createPipeline(&spv_depth_attn, @sizeOf(DepthAttnPush)),
            .msg_down = try ctx.createPipeline(&spv_msg_down, @sizeOf(MsgDownPush)),
            .msg_apply = try ctx.createPipeline(&spv_msg_apply, @sizeOf(MsgApplyPush)),
            .sconv = try ctx.createPipeline(&spv_sconv, @sizeOf(SconvPush)),
            .qkvr_kv = try ctx.createPipeline(&spv_qkvr_kv, @sizeOf(QkvrKvPush)),
            .rel_attn = try ctx.createPipeline(&spv_rel_attn, @sizeOf(RelAttnPush)),
            .moe_router = try ctx.createPipeline(&spv_moe_router, @sizeOf(MoeRouterPush)),
            .moe_gate_up = try ctx.createPipeline(&spv_moe_gate_up, @sizeOf(MoeGateUpPush)),
            .moe_down_combine = try ctx.createPipeline(&spv_moe_down_combine, @sizeOf(MoeDownCombinePush)),
            .argmax_softcap = try ctx.createPipeline(&spv_argmax_softcap, @sizeOf(ArgmaxSoftcapPush)),
        };
    }

    fn deinit(self: *const Pipelines, ctx: *const vk_ctx.VkCtx) void {
        ctx.destroyPipeline(self.rms_norm);
        ctx.destroyPipeline(self.qmm_affine4);
        ctx.destroyPipeline(self.embed_affine4);
        ctx.destroyPipeline(self.depth_attn);
        ctx.destroyPipeline(self.msg_down);
        ctx.destroyPipeline(self.msg_apply);
        ctx.destroyPipeline(self.sconv);
        ctx.destroyPipeline(self.qkvr_kv);
        ctx.destroyPipeline(self.rel_attn);
        ctx.destroyPipeline(self.moe_router);
        ctx.destroyPipeline(self.moe_gate_up);
        ctx.destroyPipeline(self.moe_down_combine);
        ctx.destroyPipeline(self.argmax_softcap);
    }
};

// Scratch buffer layout offsets (all 256-byte aligned inside a single ~4 MiB GpuBuf)
const ScratchLayout = struct {
    hidden_bf16: u64, // bf16 [2304]
    hidden_f32: u64, // f32 [2304]
    residual_f32: u64, // f32 [2304]
    normed_res: u64, // f32 [2304]
    prelude_bf16: u64, // bf16 [2304]
    prelude_f32: u64, // f32 [2304]
    block_states: u64, // f32 [6, 2304]
    bank_block: u64, // f32 [2304]
    bank_partial: u64, // f32 [2304]
    attn_in: u64, // f32 [3, 2304]
    messages: u64, // f32 [4, 2304]
    msg_cat: u64, // bf16 [3, 4608] (concurrent Q/K/V)
    msg_down: u64, // f32 [3, 64] (concurrent Q/K/V)
    router_scores: u64, // f32 [128]
    router_biased: u64, // f32 [128]
    q_f32: u64, // f32 [2304]
    k_f32: u64, // f32 [2304]
    v_f32: u64, // f32 [2304]
    q_in_bf16: u64, // bf16 [2304]
    k_in_bf16: u64, // bf16 [2304]
    v_in_bf16: u64, // bf16 [2304]
    q_proj_out: u64, // bf16 [3072]
    k_proj_out: u64, // bf16 [1024]
    v_proj_out: u64, // bf16 [1024]
    k_conv_out: u64, // bf16 [1024]
    v_conv_out: u64, // bf16 [1024]
    k_dyn_w: u64, // bf16 [32]
    v_dyn_w: u64, // bf16 [32]
    r_proj_out: u64, // bf16 [384]
    gate_proj_out: u64, // bf16 [3072]
    sink_proj_out: u64, // bf16 [24]
    attn_out: u64, // bf16 [3072]
    o_proj_out: u64, // bf16 [2304]
    mlp_in_f32: u64, // f32 [2304]
    mlp_mg_out: u64, // f32 [2304]
    mlp_x_bf16: u64, // bf16 [2304]
    top8_idx: u64, // u32 [8]
    top8_w: u64, // f32 [8]
    moe_mid: u64, // bf16 [8, 1152]
    moe_down_tmp: u64, // bf16 [8, 2304] (36 KB in SLC for parallel 576-WG down_proj!)
    moe_out: u64, // bf16 [2304]
    final_in_f32: u64, // f32 [2304]
    final_norm_bf16: u64, // bf16 [2304]
    logits_bf16: u64, // bf16 [201024]
    logits_f32: u64, // f32 [200058]
    out_tok: u64, // u32 [1]
    out_val: u64, // f32 [1]
    total_size: u64,

    fn compute() ScratchLayout {
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: ScratchLayout = undefined;
        l.hidden_bf16 = alloc(&off, DIM * 2);
        l.hidden_f32 = alloc(&off, DIM * 4);
        l.residual_f32 = alloc(&off, DIM * 4);
        l.normed_res = alloc(&off, DIM * 4);
        l.prelude_bf16 = alloc(&off, DIM * 2);
        l.prelude_f32 = alloc(&off, DIM * 4);
        l.block_states = alloc(&off, 6 * DIM * 4);
        l.bank_block = alloc(&off, DIM * 4);
        l.bank_partial = alloc(&off, DIM * 4);
        l.attn_in = alloc(&off, 3 * DIM * 4);
        l.messages = alloc(&off, 4 * DIM * 4);
        l.msg_cat = alloc(&off, 3 * 2 * DIM * 2);
        l.msg_down = alloc(&off, 3 * GATE_RANK * 4);
        l.router_scores = alloc(&off, NUM_EXPERTS * 4);
        l.router_biased = alloc(&off, NUM_EXPERTS * 4);
        l.q_f32 = alloc(&off, DIM * 4);
        l.k_f32 = alloc(&off, DIM * 4);
        l.v_f32 = alloc(&off, DIM * 4);
        l.q_in_bf16 = alloc(&off, DIM * 2);
        l.k_in_bf16 = alloc(&off, DIM * 2);
        l.v_in_bf16 = alloc(&off, DIM * 2);
        l.q_proj_out = alloc(&off, Q_DIM * 2);
        l.k_proj_out = alloc(&off, KV_DIM * 2);
        l.v_proj_out = alloc(&off, KV_DIM * 2);
        l.k_conv_out = alloc(&off, KV_DIM * 2);
        l.v_conv_out = alloc(&off, KV_DIM * 2);
        l.k_dyn_w = alloc(&off, 32 * 2);
        l.v_dyn_w = alloc(&off, 32 * 2);
        l.r_proj_out = alloc(&off, R_DIM * 2);
        l.gate_proj_out = alloc(&off, Q_DIM * 2);
        l.sink_proj_out = alloc(&off, NUM_HEADS * 2);
        l.attn_out = alloc(&off, Q_DIM * 2);
        l.o_proj_out = alloc(&off, DIM * 2);
        l.mlp_in_f32 = alloc(&off, DIM * 4);
        l.mlp_mg_out = alloc(&off, DIM * 4);
        l.mlp_x_bf16 = alloc(&off, DIM * 2);
        l.top8_idx = alloc(&off, TOP_K * 4);
        l.top8_w = alloc(&off, TOP_K * 4);
        l.moe_mid = alloc(&off, TOP_K * INTERMEDIATE * 2);
        l.moe_down_tmp = alloc(&off, TOP_K * DIM * 2);
        l.moe_out = alloc(&off, DIM * 2);
        l.final_in_f32 = alloc(&off, DIM * 4);
        l.final_norm_bf16 = alloc(&off, DIM * 2);
        l.logits_bf16 = alloc(&off, VOCAB_PADDED * 2);
        l.logits_f32 = alloc(&off, VOCAB_UNPADDED * 4);
        l.out_tok = alloc(&off, 16);
        l.out_val = alloc(&off, 16);
        l.total_size = off;
        return l;
    }
};

pub const Inkling2Model = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    store: weights.WeightStore,
    pipes: Pipelines,
    scratch: vk_ctx.GpuBuf,
    sl: ScratchLayout,
    kv_slab: vk_ctx.GpuBuf,
    conv_slab: vk_ctx.GpuBuf,
    rel_proj_slab: vk_ctx.GpuBuf,
    caches: [NUM_VISITS]VisitCache,

    embed_tokens: Affine4Linear,
    embed_norm: u64,
    message_input_query: u64, // f32 [12, 4, 2304]
    final_input_query: u64, // f32 [2304]
    final_norm: u64,
    lm_head: Affine4Linear,
    layers: [NUM_LAYERS]LayerWeights,

    max_full_ctx: u32,
    pos: u32,

    fn loadAffine4(store: *const weights.WeightStore, comptime prefix_fmt: []const u8, args: anytype) !Affine4Linear {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        var b3: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
        const wk = try std.fmt.bufPrint(&b2, "{s}.weight", .{p});
        const sk = try std.fmt.bufPrint(&b3, "{s}.scales", .{p});
        const w = (try store.require(wk)).addr;
        const s = (try store.require(sk)).addr;
        const bk = try std.fmt.bufPrint(&b2, "{s}.biases", .{p});
        const b = (try store.require(bk)).addr;
        return .{ .w = w, .s = s, .b = b };
    }

    fn loadMsgGate(store: *const weights.WeightStore, layer_idx: usize, name: []const u8) !MessageGateWeights {
        return .{
            .down_w = (try store.requireFmt("model.language_model.layers.{d}.{s}_message_gate.down_proj.weight", .{ layer_idx, name })).addr,
            .forget_w = (try store.requireFmt("model.language_model.layers.{d}.{s}_message_gate.forget_gate_proj.weight", .{ layer_idx, name })).addr,
            .msg_w = (try store.requireFmt("model.language_model.layers.{d}.{s}_message_gate.message_gate_proj.weight", .{ layer_idx, name })).addr,
        };
    }

    pub fn init(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, model_dir: []const u8, max_full_ctx: u32) !Inkling2Model {
        var store = weights.WeightStore.init(allocator, ctx);
        errdefer store.deinit();

        const loaded = try store.loadShardedDir(model_dir, "model.vision_tower.");
        std.debug.print("Inkling2 loaded {d} text tensors ({d:.2} GiB across {d} UMA slabs)\n", .{
            loaded,
            @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
            store.slabs.items.len,
        });

        const pipes = try Pipelines.init(ctx);
        errdefer pipes.deinit(ctx);

        const sl = ScratchLayout.compute();
        const scratch = try ctx.allocBuf(sl.total_size);
        errdefer ctx.freeBuf(scratch);
        @memset(scratch.slice(), 0);

        // Allocate 24 * [1024, 16] bf16 slab for pre-transposed rel_logits_proj (768 KiB)
        const rel_proj_one_bytes: u64 = REL_EXTENT * D_REL * 2;
        const rel_proj_slab = try ctx.allocBuf(NUM_LAYERS * rel_proj_one_bytes);
        errdefer ctx.freeBuf(rel_proj_slab);

        // Bind global weights
        const embed_tokens = try loadAffine4(&store, "model.language_model.embed_tokens", .{});
        const embed_norm = (try store.require("model.language_model.embed_norm.weight")).addr;
        const message_input_query = (try store.require("model.language_model.message_input.query")).addr;
        const final_input_query = (try store.require("model.language_model.final_input.query")).addr;
        const final_norm = (try store.require("model.language_model.norm.weight")).addr;
        const lm_head = try loadAffine4(&store, "lm_head", .{});

        // Bind 24 physical layers
        var layers: [NUM_LAYERS]LayerWeights = undefined;
        for (0..NUM_LAYERS) |i| {
            const is_full = (i == 5 or i == 11 or i == 17 or i == 23);
            const is_core = (i >= CORE_START and i < CORE_END);
            const is_boundary = (i % 6 == 0);

            var gs_key_buf: [256]u8 = undefined;
            const gs_key = try std.fmt.bufPrint(&gs_key_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj.global_scale", .{i});
            const gu_gs_opt = store.get(gs_key);
            const is_mxfp8 = (gu_gs_opt == null);

            var lw: LayerWeights = std.mem.zeroes(LayerWeights);
            lw.is_full = is_full;
            lw.is_block_boundary = is_boundary;
            lw.is_core = is_core;
            lw.is_mxfp8 = is_mxfp8;

            if (is_full) {
                lw.q_ln = (try store.requireFmt("model.language_model.layers.{d}.q_input_layernorm.weight", .{i})).addr;
                lw.k_ln = (try store.requireFmt("model.language_model.layers.{d}.k_input_layernorm.weight", .{i})).addr;
                lw.v_ln = (try store.requireFmt("model.language_model.layers.{d}.v_input_layernorm.weight", .{i})).addr;
            } else {
                lw.input_ln = (try store.requireFmt("model.language_model.layers.{d}.input_layernorm.weight", .{i})).addr;
            }
            lw.post_attn_ln = (try store.requireFmt("model.language_model.layers.{d}.post_attention_layernorm.weight", .{i})).addr;

            if (i > 0) {
                lw.attn_query = (try store.requireFmt("model.language_model.layers.{d}.attention_input.query", .{i})).addr;
            }
            lw.mlp_query = (try store.requireFmt("model.language_model.layers.{d}.mlp_input.query", .{i})).addr;

            if (is_core) {
                lw.q_mg = try loadMsgGate(&store, i, "q");
                lw.k_mg = try loadMsgGate(&store, i, "k");
                lw.v_mg = try loadMsgGate(&store, i, "v");
                lw.mlp_mg = try loadMsgGate(&store, i, "mlp");
            }

            lw.q_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.q_proj", .{i});
            lw.k_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.k_proj", .{i});
            lw.v_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.v_proj", .{i});
            lw.r_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.r_proj", .{i});
            lw.gate_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.gate_proj", .{i});
            lw.sink_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.sink_proj", .{i});
            lw.o_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.o_proj", .{i});

            lw.q_l2_scale = (try store.requireFmt("model.language_model.layers.{d}.self_attn.q_l2_clip.scale", .{i})).addr;
            lw.rel_l2_scale = (try store.requireFmt("model.language_model.layers.{d}.self_attn.rel_l2_clip.scale", .{i})).addr;
            // Pre-transpose rel_logits_proj from [16, 1024] -> [1024, 16] bf16 for 100% coalesced reads!
            const raw_rel = try store.requireFmt("model.language_model.layers.{d}.self_attn.rel_logits_proj.proj", .{i});
            const src_ptr = blk: {
                for (store.slabs.items) |slab| {
                    if (raw_rel.addr >= slab.addr and raw_rel.addr < slab.addr + slab.size) {
                        const off: usize = @intCast(raw_rel.addr - slab.addr);
                        break :blk @as([*]const u16, @ptrCast(@alignCast(slab.mapped + off)));
                    }
                }
                return error.MissingWeight;
            };
            const dst_off: usize = i * @as(usize, @intCast(rel_proj_one_bytes));
            const dst_ptr: [*]u16 = @ptrCast(@alignCast(rel_proj_slab.mapped + dst_off));
            for (0..REL_EXTENT) |dist_i| {
                for (0..D_REL) |dr| {
                    dst_ptr[dist_i * D_REL + dr] = src_ptr[dr * REL_EXTENT + dist_i];
                }
            }
            lw.rel_logits_proj = rel_proj_slab.addr + @as(u64, dst_off);

            if (is_full) {
                lw.k_sconv_w = (try store.requireFmt("model.language_model.layers.{d}.self_attn.k_sconv.static_weight", .{i})).addr;
                lw.k_sconv_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.k_sconv.weight_proj", .{i});
                lw.v_sconv_w = (try store.requireFmt("model.language_model.layers.{d}.self_attn.v_sconv.static_weight", .{i})).addr;
                lw.v_sconv_proj = try loadAffine4(&store, "model.language_model.layers.{d}.self_attn.v_sconv.weight_proj", .{i});
            } else {
                lw.k_sconv_w = (try store.requireFmt("model.language_model.layers.{d}.self_attn.k_sconv.conv1d.weight", .{i})).addr;
                lw.v_sconv_w = (try store.requireFmt("model.language_model.layers.{d}.self_attn.v_sconv.conv1d.weight", .{i})).addr;
            }
            lw.post_attn_conv_w = (try store.requireFmt("model.language_model.layers.{d}.post_attention_convolution.conv1d.weight", .{i})).addr;
            lw.post_mlp_conv_w = (try store.requireFmt("model.language_model.layers.{d}.post_mlp_convolution.conv1d.weight", .{i})).addr;

            lw.router_w = (try store.requireFmt("model.language_model.layers.{d}.mlp.gate.weight", .{i})).addr;
            lw.router_bias = (try store.requireFmt("model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{i})).addr;
            lw.gate_up_w = (try store.requireFmt("model.language_model.layers.{d}.mlp.experts.gate_up_proj.weight", .{i})).addr;
            lw.gate_up_s = (try store.requireFmt("model.language_model.layers.{d}.mlp.experts.gate_up_proj.scales", .{i})).addr;
            lw.down_w = (try store.requireFmt("model.language_model.layers.{d}.mlp.experts.down_proj.weight", .{i})).addr;
            lw.down_s = (try store.requireFmt("model.language_model.layers.{d}.mlp.experts.down_proj.scales", .{i})).addr;
            if (!is_mxfp8) {
                lw.gate_up_gs = gu_gs_opt.?.addr;
                lw.down_gs = (try store.requireFmt("model.language_model.layers.{d}.mlp.experts.down_proj.global_scale", .{i})).addr;
            }

            layers[i] = lw;
        }

        // Allocate KV cache slab & conv state slab for all 48 visits
        var kv_total: u64 = 0;
        var conv_total: u64 = 0;
        var visit_layer_map: [NUM_VISITS]usize = undefined;
        {
            var v: usize = 0;
            for (0..CORE_START) |l| {
                visit_layer_map[v] = l;
                v += 1;
            }
            for (0..NUM_PASSES) |_| {
                for (CORE_START..CORE_END) |l| {
                    visit_layer_map[v] = l;
                    v += 1;
                }
            }
            for (CORE_END..NUM_LAYERS) |l| {
                visit_layer_map[v] = l;
                v += 1;
            }
        }

        for (0..NUM_VISITS) |v| {
            const l = visit_layer_map[v];
            const max_kv: u64 = if (layers[l].is_full) max_full_ctx else SLIDING_WINDOW;
            const one_kv_bytes: u64 = NUM_KV_HEADS * max_kv * HEAD_DIM * 2; // bf16
            kv_total += 2 * ((one_kv_bytes + 255) & ~@as(u64, 255));
            const conv_kv_bytes: u64 = (3 * KV_DIM * 4 + 255) & ~@as(u64, 255);
            const conv_h_bytes: u64 = (3 * DIM * 4 + 255) & ~@as(u64, 255);
            conv_total += 2 * conv_kv_bytes + 2 * conv_h_bytes;
        }

        const kv_slab = try ctx.allocBuf(kv_total);
        errdefer ctx.freeBuf(kv_slab);
        @memset(kv_slab.slice(), 0);

        const conv_slab = try ctx.allocBuf(conv_total);
        errdefer ctx.freeBuf(conv_slab);
        @memset(conv_slab.slice(), 0);

        var caches: [NUM_VISITS]VisitCache = undefined;
        var kv_off: u64 = 0;
        var conv_off: u64 = 0;
        for (0..NUM_VISITS) |v| {
            const l = visit_layer_map[v];
            const max_kv: u32 = if (layers[l].is_full) max_full_ctx else SLIDING_WINDOW;
            const one_kv_bytes: u64 = (@as(u64, NUM_KV_HEADS) * max_kv * HEAD_DIM * 2 + 255) & ~@as(u64, 255);
            const k_addr = kv_slab.addr + kv_off;
            kv_off += one_kv_bytes;
            const v_addr = kv_slab.addr + kv_off;
            kv_off += one_kv_bytes;

            const c_kv_sz: u64 = (3 * KV_DIM * 4 + 255) & ~@as(u64, 255);
            const c_h_sz: u64 = (3 * DIM * 4 + 255) & ~@as(u64, 255);
            const ck = conv_slab.addr + conv_off;
            conv_off += c_kv_sz;
            const cv = conv_slab.addr + conv_off;
            conv_off += c_kv_sz;
            const ca = conv_slab.addr + conv_off;
            conv_off += c_h_sz;
            const cm = conv_slab.addr + conv_off;
            conv_off += c_h_sz;

            caches[v] = .{
                .k_addr = k_addr,
                .v_addr = v_addr,
                .max_kv = max_kv,
                .kv_stride = max_kv * HEAD_DIM,
                .conv_k = ck,
                .conv_v = cv,
                .conv_attn = ca,
                .conv_mlp = cm,
            };
        }

        return Inkling2Model{
            .allocator = allocator,
            .ctx = ctx,
            .store = store,
            .pipes = pipes,
            .scratch = scratch,
            .sl = sl,
            .kv_slab = kv_slab,
            .conv_slab = conv_slab,
            .rel_proj_slab = rel_proj_slab,
            .caches = caches,
            .embed_tokens = embed_tokens,
            .embed_norm = embed_norm,
            .message_input_query = message_input_query,
            .final_input_query = final_input_query,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .max_full_ctx = max_full_ctx,
            .pos = 0,
        };
    }

    pub fn deinit(self: *Inkling2Model) void {
        self.ctx.freeBuf(self.rel_proj_slab);
        self.ctx.freeBuf(self.conv_slab);
        self.ctx.freeBuf(self.kv_slab);
        self.ctx.freeBuf(self.scratch);
        self.pipes.deinit(self.ctx);
        self.store.deinit();
    }

    pub fn resetCache(self: *Inkling2Model) void {
        @memset(self.kv_slab.slice(), 0);
        @memset(self.conv_slab.slice(), 0);
        self.pos = 0;
    }

    fn sAddr(self: *const Inkling2Model, off: u64) u64 {
        return self.scratch.addr + off;
    }

    fn recordMsgGate(
        self: *const Inkling2Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        mg: MessageGateWeights,
        h_addr: u64,
        m_addr: u64,
        out_addr: u64,
    ) void {
        const cat_addr = self.sAddr(self.sl.msg_cat);
        const down_addr = self.sAddr(self.sl.msg_down);
        const norm_pc = MsgDownPush{
            .h_addr = h_addr,
            .m_addr = m_addr,
            .down_w_addr = 0,
            .out_addr = cat_addr,
            .dim = DIM,
            .rank = GATE_RANK,
            .eps = RMS_EPS,
            .phase = 0,
        };
        b.dispatch(self.pipes.msg_down, &norm_pc, 1, 1, 1);
        b.barrier();

        const down_pc = MsgDownPush{
            .h_addr = cat_addr,
            .m_addr = 0,
            .down_w_addr = mg.down_w,
            .out_addr = down_addr,
            .dim = DIM,
            .rank = GATE_RANK,
            .eps = RMS_EPS,
            .phase = 1,
        };
        b.dispatch(self.pipes.msg_down, &down_pc, (GATE_RANK + 3) / 4, 1, 1);
        b.barrier();

        const apply_pc = MsgApplyPush{
            .h_addr = h_addr,
            .m_addr = m_addr,
            .down_addr = down_addr,
            .forget_w = mg.forget_w,
            .msg_w = mg.msg_w,
            .out_addr = out_addr,
            .dim = DIM,
            .rank = GATE_RANK,
        };
        b.dispatch(self.pipes.msg_apply, &apply_pc, (DIM + 3) / 4, 1, 1);
        b.barrier();
    }

    fn recordMsgGateTriplet(
        self: *const Inkling2Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        q_mg: MessageGateWeights,
        k_mg: MessageGateWeights,
        v_mg: MessageGateWeights,
        q_h: u64,
        k_h: u64,
        v_h: u64,
    ) void {
        const dim_f32: u64 = DIM * 4;
        const cat_stride: u64 = 2 * DIM * 2;
        const down_stride: u64 = GATE_RANK * 4;
        const m_base = self.sAddr(self.sl.messages);
        const cat0 = self.sAddr(self.sl.msg_cat);
        const dn0 = self.sAddr(self.sl.msg_down);

        // Phase 0: 3 norm+concat concurrently
        const n0 = MsgDownPush{ .h_addr = q_h, .m_addr = m_base + 0 * dim_f32, .down_w_addr = 0, .out_addr = cat0 + 0 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        const n1 = MsgDownPush{ .h_addr = k_h, .m_addr = m_base + 1 * dim_f32, .down_w_addr = 0, .out_addr = cat0 + 1 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        const n2 = MsgDownPush{ .h_addr = v_h, .m_addr = m_base + 2 * dim_f32, .down_w_addr = 0, .out_addr = cat0 + 2 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        b.dispatch(self.pipes.msg_down, &n0, 1, 1, 1);
        b.dispatch(self.pipes.msg_down, &n1, 1, 1, 1);
        b.dispatch(self.pipes.msg_down, &n2, 1, 1, 1);
        b.barrier();

        // Phase 1: 3 parallel down_projs concurrently (48 WGs total across 64 cores!)
        const d0 = MsgDownPush{ .h_addr = cat0 + 0 * cat_stride, .m_addr = 0, .down_w_addr = q_mg.down_w, .out_addr = dn0 + 0 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        const d1 = MsgDownPush{ .h_addr = cat0 + 1 * cat_stride, .m_addr = 0, .down_w_addr = k_mg.down_w, .out_addr = dn0 + 1 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        const d2 = MsgDownPush{ .h_addr = cat0 + 2 * cat_stride, .m_addr = 0, .down_w_addr = v_mg.down_w, .out_addr = dn0 + 2 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        b.dispatch(self.pipes.msg_down, &d0, (GATE_RANK + 3) / 4, 1, 1);
        b.dispatch(self.pipes.msg_down, &d1, (GATE_RANK + 3) / 4, 1, 1);
        b.dispatch(self.pipes.msg_down, &d2, (GATE_RANK + 3) / 4, 1, 1);
        b.barrier();

        // Phase 2: 3 coalesced msg_apply concurrently (1728 WGs!)
        const a0 = MsgApplyPush{ .h_addr = q_h, .m_addr = m_base + 0 * dim_f32, .down_addr = dn0 + 0 * down_stride, .forget_w = q_mg.forget_w, .msg_w = q_mg.msg_w, .out_addr = self.sAddr(self.sl.q_f32), .dim = DIM, .rank = GATE_RANK };
        const a1 = MsgApplyPush{ .h_addr = k_h, .m_addr = m_base + 1 * dim_f32, .down_addr = dn0 + 1 * down_stride, .forget_w = k_mg.forget_w, .msg_w = k_mg.msg_w, .out_addr = self.sAddr(self.sl.k_f32), .dim = DIM, .rank = GATE_RANK };
        const a2 = MsgApplyPush{ .h_addr = v_h, .m_addr = m_base + 2 * dim_f32, .down_addr = dn0 + 2 * down_stride, .forget_w = v_mg.forget_w, .msg_w = v_mg.msg_w, .out_addr = self.sAddr(self.sl.v_f32), .dim = DIM, .rank = GATE_RANK };
        b.dispatch(self.pipes.msg_apply, &a0, (DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.msg_apply, &a1, (DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.msg_apply, &a2, (DIM + 3) / 4, 1, 1);
        b.barrier();
    }

    fn recordLayer(
        self: *const Inkling2Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        layer_idx: usize,
        visit_idx: usize,
        num_blocks: *u32,
        has_messages: bool,
        core_rel_idx: usize,
    ) void {
        const lw = self.layers[layer_idx];
        const vc = self.caches[visit_idx];
        const dim_f32_bytes: u64 = DIM * 4;

        // 0. If has_messages (loop_pass > 0), compute messages[0..3] = message_input(bank, core_rel_idx)
        if (has_messages) {
            const q_off: u64 = @as(u64, core_rel_idx) * 4 * dim_f32_bytes;
            const msg_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.bank_block),
                .partial_addr = self.sAddr(self.sl.bank_partial),
                .query_addr = self.message_input_query + q_off,
                .out_addr = self.sAddr(self.sl.messages),
                .save_norm_addr = 0,
                .post_norm_w = 0,
                .num_blocks = 1,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 0,
            };
            b.dispatch(self.pipes.depth_attn, &msg_pc, 4, 1, 1);
        }

        // 1-3. Fused unweighted_rms_norm + depth_attn + input_layernorm (saves 2 barriers/layer!)
        var q_x_addr: u64 = undefined;
        var k_x_addr: u64 = undefined;
        var v_x_addr: u64 = undefined;

        const save_nr: u64 = if (lw.is_block_boundary) self.sAddr(self.sl.normed_res) else 0;

        if (lw.attn_query == 0) {
            // Layer 0 (sliding, boundary, no attention_input, no messages):
            // Run unweighted_rms_norm (for block_states[0]) and input_layernorm CONCURRENTLY!
            const nr_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.hidden_f32), .w_addr = 0, .out_addr = self.sAddr(self.sl.normed_res), .dim = DIM, .eps = RMS_EPS, .flags = 3 };
            const ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.hidden_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
            b.dispatch(self.pipes.rms_norm, &nr_pc, 1, 1, 1);
            b.dispatch(self.pipes.rms_norm, &ln_pc, 1, 1, 1);
            b.barrier();
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = q_x_addr;
            v_x_addr = q_x_addr;
        } else if (!lw.is_full and !has_messages) {
            // Common fast case: Sliding layer without messages -> 1 SINGLE fused dispatch (norm + depth_attn + input_ln -> bf16)!
            const da_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.block_states),
                .partial_addr = self.sAddr(self.sl.hidden_f32),
                .query_addr = lw.attn_query,
                .out_addr = self.sAddr(self.sl.q_in_bf16),
                .save_norm_addr = save_nr,
                .post_norm_w = lw.input_ln,
                .num_blocks = num_blocks.*,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 1, // normalize hidden_f32 on the fly
            };
            b.dispatch(self.pipes.depth_attn, &da_pc, 1, 1, 1);
            b.barrier();
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = q_x_addr;
            v_x_addr = q_x_addr;
        } else {
            // Full layer or looped layer with messages: fused norm + depth_attn -> attn_in (f32)
            const num_q: u32 = if (lw.is_full) 3 else 1;
            const da_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.block_states),
                .partial_addr = self.sAddr(self.sl.hidden_f32),
                .query_addr = lw.attn_query,
                .out_addr = self.sAddr(self.sl.attn_in),
                .save_norm_addr = save_nr,
                .post_norm_w = 0,
                .num_blocks = num_blocks.*,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 1,
            };
            b.dispatch(self.pipes.depth_attn, &da_pc, num_q, 1, 1);
            b.barrier();

            if (!lw.is_full) {
                const base_h_f32 = self.sAddr(self.sl.attn_in);
                self.recordMsgGateTriplet(b, lw.q_mg, lw.k_mg, lw.v_mg, base_h_f32, base_h_f32, base_h_f32);
                const q_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.q_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const k_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.k_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.k_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const v_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.v_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.v_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                b.dispatch(self.pipes.rms_norm, &q_ln_pc, 1, 1, 1);
                b.dispatch(self.pipes.rms_norm, &k_ln_pc, 1, 1, 1);
                b.dispatch(self.pipes.rms_norm, &v_ln_pc, 1, 1, 1);
                b.barrier();
            } else {
                var q_src = self.sAddr(self.sl.attn_in) + 0 * dim_f32_bytes;
                var k_src = self.sAddr(self.sl.attn_in) + 1 * dim_f32_bytes;
                var v_src = self.sAddr(self.sl.attn_in) + 2 * dim_f32_bytes;
                if (has_messages) {
                    self.recordMsgGateTriplet(b, lw.q_mg, lw.k_mg, lw.v_mg, q_src, k_src, v_src);
                    q_src = self.sAddr(self.sl.q_f32);
                    k_src = self.sAddr(self.sl.k_f32);
                    v_src = self.sAddr(self.sl.v_f32);
                }
                const q_ln_pc = RmsNormPush{ .x_addr = q_src, .w_addr = lw.q_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const k_ln_pc = RmsNormPush{ .x_addr = k_src, .w_addr = lw.k_ln, .out_addr = self.sAddr(self.sl.k_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const v_ln_pc = RmsNormPush{ .x_addr = v_src, .w_addr = lw.v_ln, .out_addr = self.sAddr(self.sl.v_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                b.dispatch(self.pipes.rms_norm, &q_ln_pc, 1, 1, 1);
                b.dispatch(self.pipes.rms_norm, &k_ln_pc, 1, 1, 1);
                b.dispatch(self.pipes.rms_norm, &v_ln_pc, 1, 1, 1);
                b.barrier();
            }
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = self.sAddr(self.sl.k_in_bf16);
            v_x_addr = self.sAddr(self.sl.v_in_bf16);
        }

        // 4. Launch Q, K, V, R, Gate, Sink (+ dynamic conv weight_projs for FullAttention) CONCURRENTLY!
        const q_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.q_proj.w, .s_addr = lw.q_proj.s, .b_addr = lw.q_proj.b, .y_addr = self.sAddr(self.sl.q_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64 };
        const k_pc = QmmAffine4Push{ .x_addr = k_x_addr, .w_addr = lw.k_proj.w, .s_addr = lw.k_proj.s, .b_addr = lw.k_proj.b, .y_addr = self.sAddr(self.sl.k_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64 };
        const v_pc = QmmAffine4Push{ .x_addr = v_x_addr, .w_addr = lw.v_proj.w, .s_addr = lw.v_proj.s, .b_addr = lw.v_proj.b, .y_addr = self.sAddr(self.sl.v_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64 };
        const r_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.r_proj.w, .s_addr = lw.r_proj.s, .b_addr = lw.r_proj.b, .y_addr = self.sAddr(self.sl.r_proj_out), .M = R_DIM, .K = DIM, .group_size = 64 };
        const g_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.gate_proj.w, .s_addr = lw.gate_proj.s, .b_addr = lw.gate_proj.b, .y_addr = self.sAddr(self.sl.gate_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64 };
        const s_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.sink_proj.w, .s_addr = lw.sink_proj.s, .b_addr = lw.sink_proj.b, .y_addr = self.sAddr(self.sl.sink_proj_out), .M = NUM_HEADS, .K = DIM, .group_size = 64 };
        b.dispatch(self.pipes.qmm_affine4, &q_pc, (Q_DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.qmm_affine4, &k_pc, (KV_DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.qmm_affine4, &v_pc, (KV_DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.qmm_affine4, &r_pc, (R_DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.qmm_affine4, &g_pc, (Q_DIM + 3) / 4, 1, 1);
        b.dispatch(self.pipes.qmm_affine4, &s_pc, (NUM_HEADS + 3) / 4, 1, 1);

        if (lw.is_full) {
            const kd_pc = QmmAffine4Push{ .x_addr = k_x_addr, .w_addr = lw.k_sconv_proj.w, .s_addr = lw.k_sconv_proj.s, .b_addr = lw.k_sconv_proj.b, .y_addr = self.sAddr(self.sl.k_dyn_w), .M = 32, .K = DIM, .group_size = 64 };
            const vd_pc = QmmAffine4Push{ .x_addr = v_x_addr, .w_addr = lw.v_sconv_proj.w, .s_addr = lw.v_sconv_proj.s, .b_addr = lw.v_sconv_proj.b, .y_addr = self.sAddr(self.sl.v_dyn_w), .M = 32, .K = DIM, .group_size = 64 };
            b.dispatch(self.pipes.qmm_affine4, &kd_pc, 8, 1, 1);
            b.dispatch(self.pipes.qmm_affine4, &vd_pc, 8, 1, 1);
        }
        b.barrier();

        // 5. K & V short convolutions (concurrently!)
        const ks_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.k_proj_out),
            .state_addr = vc.conv_k,
            .w_addr = lw.k_sconv_w,
            .dyn_w_addr = if (lw.is_full) self.sAddr(self.sl.k_dyn_w) else 0,
            .add_res_addr = 0,
            .out_bf16 = self.sAddr(self.sl.k_conv_out),
            .out_f32 = 0,
            .C = KV_DIM,
            .num_heads = NUM_KV_HEADS,
            .mode = if (lw.is_full) 1 else 0,
        };
        const vs_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.v_proj_out),
            .state_addr = vc.conv_v,
            .w_addr = lw.v_sconv_w,
            .dyn_w_addr = if (lw.is_full) self.sAddr(self.sl.v_dyn_w) else 0,
            .add_res_addr = 0,
            .out_bf16 = self.sAddr(self.sl.v_conv_out),
            .out_f32 = 0,
            .C = KV_DIM,
            .num_heads = NUM_KV_HEADS,
            .mode = if (lw.is_full) 1 else 0,
        };
        b.dispatch(self.pipes.sconv, &ks_pc, (KV_DIM + 255) / 256, 1, 1);
        b.dispatch(self.pipes.sconv, &vs_pc, (KV_DIM + 255) / 256, 1, 1);
        b.barrier();

        // 6. Fused Q/K/V/R L2Clip + V RMSNorm + Tau + KV Cache Write (1 dispatch!)
        const window: u32 = if (lw.is_full) 0 else SLIDING_WINDOW;
        const kv_slot: u32 = if (window > 0) (self.pos % window) else self.pos;
        var tau: f32 = 1.0;
        if (lw.is_full and (self.pos + 1) > 8192) {
            const ratio: f32 = @as(f32, @floatFromInt(self.pos + 1)) / 8192.0;
            tau = 1.0 + 0.1 * @log(ratio);
        }
        const qkvr_pc = QkvrKvPush{
            .q_addr = self.sAddr(self.sl.q_proj_out),
            .q_scale_addr = lw.q_l2_scale,
            .k_in_addr = self.sAddr(self.sl.k_conv_out),
            .v_in_addr = self.sAddr(self.sl.v_conv_out),
            .r_addr = self.sAddr(self.sl.r_proj_out),
            .r_scale_addr = lw.rel_l2_scale,
            .k_cache_addr = vc.k_addr,
            .v_cache_addr = vc.v_addr,
            .kv_slot = kv_slot,
            .kv_stride = vc.kv_stride,
            .tau = tau,
            .eps = RMS_EPS,
        };
        b.dispatch(self.pipes.qkvr_kv, &qkvr_pc, 64, 1, 1);
        b.barrier();

        // 7. Fused Relative Attention + Sinks + Sigmoid Gate (1 dispatch!)
        const attn_pc = RelAttnPush{
            .q_addr = self.sAddr(self.sl.q_proj_out),
            .r_addr = self.sAddr(self.sl.r_proj_out),
            .rel_proj_addr = lw.rel_logits_proj,
            .k_cache_addr = vc.k_addr,
            .v_cache_addr = vc.v_addr,
            .sink_addr = self.sAddr(self.sl.sink_proj_out),
            .gate_addr = self.sAddr(self.sl.gate_proj_out),
            .out_addr = self.sAddr(self.sl.attn_out),
            .pos = self.pos,
            .window = window,
            .rel_extent = REL_EXTENT,
            .kv_stride = vc.kv_stride,
            .scale = 1.0 / @sqrt(@as(f32, HEAD_DIM)),
        };
        b.dispatch(self.pipes.rel_attn, &attn_pc, NUM_HEADS, 1, 1);
        b.barrier();

        // 8. o_proj (affine4 g=64)
        const o_pc = QmmAffine4Push{
            .x_addr = self.sAddr(self.sl.attn_out),
            .w_addr = lw.o_proj.w,
            .s_addr = lw.o_proj.s,
            .b_addr = lw.o_proj.b,
            .y_addr = self.sAddr(self.sl.o_proj_out),
            .M = DIM,
            .K = Q_DIM,
            .group_size = 64,
        };
        b.dispatch(self.pipes.qmm_affine4, &o_pc, (DIM + 3) / 4, 1, 1);
        b.barrier();

        // 9. post_attention_convolution + block boundary / residual update
        if (lw.is_block_boundary) {
            // Append normed_res to block_states[num_blocks]
            b.copyBuf(
                self.scratch,
                self.sl.normed_res,
                self.scratch,
                self.sl.block_states + @as(u64, num_blocks.*) * dim_f32_bytes,
                dim_f32_bytes,
            );
            num_blocks.* += 1;
        }
        const pa_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.o_proj_out),
            .state_addr = vc.conv_attn,
            .w_addr = lw.post_attn_conv_w,
            .dyn_w_addr = 0,
            .add_res_addr = if (lw.is_block_boundary) 0 else self.sAddr(self.sl.hidden_f32),
            .out_bf16 = 0,
            .out_f32 = self.sAddr(self.sl.residual_f32),
            .C = DIM,
            .num_heads = 0,
            .mode = 0,
        };
        b.dispatch(self.pipes.sconv, &pa_pc, (DIM + 255) / 256, 1, 1);
        b.barrier();

        // 10. Fused unweighted_rms_norm + mlp_input (+ post_attention_layernorm when !has_messages!)
        if (!has_messages) {
            const mlp_da_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.block_states),
                .partial_addr = self.sAddr(self.sl.residual_f32),
                .query_addr = lw.mlp_query,
                .out_addr = self.sAddr(self.sl.mlp_x_bf16),
                .save_norm_addr = 0,
                .post_norm_w = lw.post_attn_ln,
                .num_blocks = num_blocks.*,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 1,
            };
            b.dispatch(self.pipes.depth_attn, &mlp_da_pc, 1, 1, 1);
            b.barrier();
        } else {
            const mlp_da_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.block_states),
                .partial_addr = self.sAddr(self.sl.residual_f32),
                .query_addr = lw.mlp_query,
                .out_addr = self.sAddr(self.sl.mlp_in_f32),
                .save_norm_addr = 0,
                .post_norm_w = 0,
                .num_blocks = num_blocks.*,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 1,
            };
            b.dispatch(self.pipes.depth_attn, &mlp_da_pc, 1, 1, 1);
            b.barrier();
            self.recordMsgGate(b, lw.mlp_mg, self.sAddr(self.sl.mlp_in_f32), self.sAddr(self.sl.messages) + 3 * dim_f32_bytes, self.sAddr(self.sl.mlp_mg_out));
            const pa_ln_pc = RmsNormPush{
                .x_addr = self.sAddr(self.sl.mlp_mg_out),
                .w_addr = lw.post_attn_ln,
                .out_addr = self.sAddr(self.sl.mlp_x_bf16),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 1,
            };
            b.dispatch(self.pipes.rms_norm, &pa_ln_pc, 1, 1, 1);
            b.barrier();
        }

        // 11. 3-Launch Fused MoE (2-phase parallel Router -> Gate+Up+SwiGLU -> Down+Combine)
        const router_p0 = MoeRouterPush{
            .x_addr = self.sAddr(self.sl.mlp_x_bf16),
            .w_addr = lw.router_w,
            .bias_addr = lw.router_bias,
            .idx_out_addr = self.sAddr(self.sl.router_scores),
            .w_out_addr = self.sAddr(self.sl.router_biased),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .route_scale = 8.0,
            .phase = 0,
        };
        const router_p1 = MoeRouterPush{
            .x_addr = self.sAddr(self.sl.router_scores),
            .w_addr = self.sAddr(self.sl.router_biased),
            .bias_addr = 0,
            .idx_out_addr = self.sAddr(self.sl.top8_idx),
            .w_out_addr = self.sAddr(self.sl.top8_w),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .route_scale = 8.0,
            .phase = 1,
        };
        b.dispatch(self.pipes.moe_router, &router_p0, (NUM_EXPERTS + 3) / 4, 1, 1);
        b.barrier();
        b.dispatch(self.pipes.moe_router, &router_p1, 1, 1, 1);
        b.barrier();

        const moe_mode: u32 = if (lw.is_mxfp8) 1 else 0;
        const gu_pc = MoeGateUpPush{
            .x_addr = self.sAddr(self.sl.mlp_x_bf16),
            .w_addr = lw.gate_up_w,
            .s_addr = lw.gate_up_s,
            .gs_addr = lw.gate_up_gs,
            .idx_addr = self.sAddr(self.sl.top8_idx),
            .out_addr = self.sAddr(self.sl.moe_mid),
            .H = INTERMEDIATE,
            .K = DIM,
            .mode = moe_mode,
        };
        const gu_gx: u32 = if (lw.is_mxfp8) (INTERMEDIATE + 7) / 8 else (2 * INTERMEDIATE + 31) / 32;
        b.dispatch(self.pipes.moe_gate_up, &gu_pc, gu_gx, TOP_K, 1);
        b.barrier();

        const dn_pc = MoeDownCombinePush{
            .mid_addr = self.sAddr(self.sl.moe_mid),
            .w_addr = lw.down_w,
            .s_addr = lw.down_s,
            .gs_addr = lw.down_gs,
            .idx_addr = self.sAddr(self.sl.top8_idx),
            .rw_addr = self.sAddr(self.sl.top8_w),
            .out_addr = self.sAddr(self.sl.moe_down_tmp),
            .M = DIM,
            .K = INTERMEDIATE,
            .top_k = TOP_K,
            .mode = moe_mode,
        };
        const dn_gx: u32 = if (lw.is_mxfp8) (DIM + 7) / 8 else (DIM + 31) / 32;
        b.dispatch(self.pipes.moe_down_combine, &dn_pc, dn_gx, TOP_K, 1);
        b.barrier();

        // 12. Fused MoE weighted combine + post_mlp_convolution + residual add (1 dispatch!)
        const pm_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.moe_down_tmp),
            .state_addr = vc.conv_mlp,
            .w_addr = lw.post_mlp_conv_w,
            .dyn_w_addr = self.sAddr(self.sl.top8_w),
            .add_res_addr = self.sAddr(self.sl.residual_f32),
            .out_bf16 = self.sAddr(self.sl.hidden_bf16),
            .out_f32 = self.sAddr(self.sl.hidden_f32),
            .C = DIM,
            .num_heads = TOP_K,
            .mode = 2,
        };
        b.dispatch(self.pipes.sconv, &pm_pc, (DIM + 255) / 256, 1, 1);
        b.barrier();
    }

    pub const StepResult = struct {
        next_tok: u32,
        max_logit: f32,
        dispatches: u32,
        barriers: u32,
    };

    /// Executes ONE complete 48-visit Inkling 2 Mini forward pass in ONE single Vulkan submit!
    /// If `compute_logits` is false (prompt prefill tokens before the last token), skips lm_head + argmax!
    pub fn step(self: *Inkling2Model, tok_id: u32, compute_logits: bool, write_logits_f32: bool) !StepResult {
        var b = self.ctx.batch();
        try b.begin();

        const dim_f32_bytes: u64 = DIM * 4;

        // 1. Embed + embed_norm -> hidden_bf16, hidden_f32
        const emb_pc = EmbedAffine4Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .norm_w_addr = self.embed_norm,
            .out_bf16 = self.sAddr(self.sl.hidden_bf16),
            .out_f32 = self.sAddr(self.sl.hidden_f32),
            .tok_id = tok_id,
            .dim = DIM,
            .group_size = 64,
            .eps = RMS_EPS,
        };
        b.dispatch(self.pipes.embed_affine4, &emb_pc, 1, 1, 1);
        b.barrier();

        var num_blocks: u32 = 0;
        var visit: usize = 0;

        // 2. Prelude: layers 0..5
        for (0..CORE_START) |l| {
            self.recordLayer(&b, l, visit, &num_blocks, false, 0);
            visit += 1;
        }
        // Save prelude hidden_f32 & prelude num_blocks (= 1)
        const prelude_blocks = num_blocks;
        b.copyBuf(self.scratch, self.sl.hidden_f32, self.scratch, self.sl.prelude_f32, dim_f32_bytes);
        b.barrier();

        // 3. Looped Core: 3 passes over layers 6..17
        for (0..NUM_PASSES) |pass| {
            const has_msg = (pass > 0);
            if (has_msg) {
                // bank = (block_states[prelude_blocks + 1 :], unweighted_rms_norm(hidden_f32))
                // prelude_blocks == 1 -> block_states[2] -> bank_block
                b.copyBuf(
                    self.scratch,
                    self.sl.block_states + @as(u64, prelude_blocks + 1) * dim_f32_bytes,
                    self.scratch,
                    self.sl.bank_block,
                    dim_f32_bytes,
                );
                const bp_pc = RmsNormPush{
                    .x_addr = self.sAddr(self.sl.hidden_f32),
                    .w_addr = 0,
                    .out_addr = self.sAddr(self.sl.bank_partial),
                    .dim = DIM,
                    .eps = RMS_EPS,
                    .flags = 3, // f32 -> f32
                };
                b.dispatch(self.pipes.rms_norm, &bp_pc, 1, 1, 1);
                b.barrier();
                // Reset hidden_f32 = prelude_f32, num_blocks = prelude_blocks
                b.copyBuf(self.scratch, self.sl.prelude_f32, self.scratch, self.sl.hidden_f32, dim_f32_bytes);
                b.barrier();
                num_blocks = prelude_blocks;
            }
            for (CORE_START..CORE_END, 0..) |l, rel_i| {
                self.recordLayer(&b, l, visit, &num_blocks, has_msg, rel_i);
                visit += 1;
            }
        }

        // 4. Postlude: layers 18..23
        for (CORE_END..NUM_LAYERS) |l| {
            self.recordLayer(&b, l, visit, &num_blocks, false, 0);
            visit += 1;
        }

        if (compute_logits) {
            // 5. Fused unweighted_rms + final_input + final_norm -> bf16 (1 dispatch!)
            const fin_da_pc = DepthAttnPush{
                .blocks_addr = self.sAddr(self.sl.block_states),
                .partial_addr = self.sAddr(self.sl.hidden_f32),
                .query_addr = self.final_input_query,
                .out_addr = self.sAddr(self.sl.final_norm_bf16),
                .save_norm_addr = 0,
                .post_norm_w = self.final_norm,
                .num_blocks = num_blocks,
                .dim = DIM,
                .scale = 1.0 / @sqrt(@as(f32, DIM)),
                .flags = 1,
            };
            b.dispatch(self.pipes.depth_attn, &fin_da_pc, 1, 1, 1);
            b.barrier();

            const lm_pc = QmmAffine4Push{
                .x_addr = self.sAddr(self.sl.final_norm_bf16),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.sAddr(self.sl.logits_bf16),
                .M = VOCAB_UNPADDED,
                .K = DIM,
                .group_size = 64,
            };
            b.dispatch(self.pipes.qmm_affine4, &lm_pc, (VOCAB_UNPADDED + 3) / 4, 1, 1);
            b.barrier();

            const arg_pc = ArgmaxSoftcapPush{
                .logits_bf16 = self.sAddr(self.sl.logits_bf16),
                .logits_f32 = if (write_logits_f32) self.sAddr(self.sl.logits_f32) else 0,
                .out_tok_addr = self.sAddr(self.sl.out_tok),
                .out_val_addr = self.sAddr(self.sl.out_val),
                .vocab_size = VOCAB_UNPADDED,
                .softcap = 30.0,
            };
            b.dispatch(self.pipes.argmax_softcap, &arg_pc, 1, 1, 1);
        }

        try b.submitAndWait();
        self.pos += 1;

        var next_tok: u32 = 0;
        var max_logit: f32 = 0.0;
        if (compute_logits) {
            const tok_ptr: *const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_tok))));
            const val_ptr: *const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_val))));
            next_tok = tok_ptr.*;
            max_logit = val_ptr.*;
        }
        return .{
            .next_tok = next_tok,
            .max_logit = max_logit,
            .dispatches = b.dispatches,
            .barriers = b.barriers,
        };
    }

    pub fn logitsF32Slice(self: *const Inkling2Model) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.logits_f32))));
        return ptr[0..VOCAB_UNPADDED];
    }

    /// Profiles isolated kernel families (48x each) on real loaded Inkling 2 Mini weights.
    pub fn profileComponents(self: *Inkling2Model) !void {
        const c_time = @cImport(@cInclude("time.h"));
        const nowNs = struct {
            fn f() u64 {
                var ts: c_time.struct_timespec = undefined;
                _ = c_time.clock_gettime(c_time.CLOCK_MONOTONIC, &ts);
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
        }.f;

        // Warm up with 2 real steps so caches & top8_idx are populated
        _ = try self.step(200001, true, false);
        _ = try self.step(200008, true, false);

        const iters: usize = 8;

        // 1. 969 empty barriers
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                for (0..969) |_| b.barrier();
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 969x empty barriers            : {d:6.2} ms\n", .{ms});
        }

        // 2. 48x QKVRSG + O_proj (affine4 g=64)
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                for (0..NUM_VISITS) |v| {
                    const lw = self.layers[v % NUM_LAYERS];
                    const q_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.q_proj.w, .s_addr = lw.q_proj.s, .b_addr = lw.q_proj.b, .y_addr = self.sAddr(self.sl.q_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64 };
                    const k_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.k_proj.w, .s_addr = lw.k_proj.s, .b_addr = lw.k_proj.b, .y_addr = self.sAddr(self.sl.k_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64 };
                    const v_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.v_proj.w, .s_addr = lw.v_proj.s, .b_addr = lw.v_proj.b, .y_addr = self.sAddr(self.sl.v_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64 };
                    const r_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.r_proj.w, .s_addr = lw.r_proj.s, .b_addr = lw.r_proj.b, .y_addr = self.sAddr(self.sl.r_proj_out), .M = R_DIM, .K = DIM, .group_size = 64 };
                    const g_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.gate_proj.w, .s_addr = lw.gate_proj.s, .b_addr = lw.gate_proj.b, .y_addr = self.sAddr(self.sl.gate_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64 };
                    const s_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.sink_proj.w, .s_addr = lw.sink_proj.s, .b_addr = lw.sink_proj.b, .y_addr = self.sAddr(self.sl.sink_proj_out), .M = NUM_HEADS, .K = DIM, .group_size = 64 };
                    const o_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.attn_out), .w_addr = lw.o_proj.w, .s_addr = lw.o_proj.s, .b_addr = lw.o_proj.b, .y_addr = self.sAddr(self.sl.o_proj_out), .M = DIM, .K = Q_DIM, .group_size = 64 };
                    b.dispatch(self.pipes.qmm_affine4, &q_pc, (Q_DIM + 3) / 4, 1, 1);
                    b.dispatch(self.pipes.qmm_affine4, &k_pc, (KV_DIM + 3) / 4, 1, 1);
                    b.dispatch(self.pipes.qmm_affine4, &v_pc, (KV_DIM + 3) / 4, 1, 1);
                    b.dispatch(self.pipes.qmm_affine4, &r_pc, (R_DIM + 3) / 4, 1, 1);
                    b.dispatch(self.pipes.qmm_affine4, &g_pc, (Q_DIM + 3) / 4, 1, 1);
                    b.dispatch(self.pipes.qmm_affine4, &s_pc, (NUM_HEADS + 3) / 4, 1, 1);
                    b.barrier();
                    b.dispatch(self.pipes.qmm_affine4, &o_pc, (DIM + 3) / 4, 1, 1);
                    b.barrier();
                }
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 48x QKVRSG + O_proj (affine4)  : {d:6.2} ms\n", .{ms});
        }

        // 3. 48x MoE (router + gate_up + down_combine)
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                for (0..NUM_VISITS) |v| {
                    const lw = self.layers[v % NUM_LAYERS];
                    const router_p0 = MoeRouterPush{ .x_addr = self.sAddr(self.sl.mlp_x_bf16), .w_addr = lw.router_w, .bias_addr = lw.router_bias, .idx_out_addr = self.sAddr(self.sl.router_scores), .w_out_addr = self.sAddr(self.sl.router_biased), .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .route_scale = 8.0, .phase = 0 };
                    const router_p1 = MoeRouterPush{ .x_addr = self.sAddr(self.sl.router_scores), .w_addr = self.sAddr(self.sl.router_biased), .bias_addr = 0, .idx_out_addr = self.sAddr(self.sl.top8_idx), .w_out_addr = self.sAddr(self.sl.top8_w), .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .route_scale = 8.0, .phase = 1 };
                    const mode: u32 = if (lw.is_mxfp8) 1 else 0;
                    const gu_pc = MoeGateUpPush{ .x_addr = self.sAddr(self.sl.mlp_x_bf16), .w_addr = lw.gate_up_w, .s_addr = lw.gate_up_s, .gs_addr = lw.gate_up_gs, .idx_addr = self.sAddr(self.sl.top8_idx), .out_addr = self.sAddr(self.sl.moe_mid), .H = INTERMEDIATE, .K = DIM, .mode = mode };
                    const dn_pc = MoeDownCombinePush{ .mid_addr = self.sAddr(self.sl.moe_mid), .w_addr = lw.down_w, .s_addr = lw.down_s, .gs_addr = lw.down_gs, .idx_addr = self.sAddr(self.sl.top8_idx), .rw_addr = self.sAddr(self.sl.top8_w), .out_addr = self.sAddr(self.sl.moe_down_tmp), .M = DIM, .K = INTERMEDIATE, .top_k = TOP_K, .mode = mode };
                    const comb_pc = MoeDownCombinePush{ .mid_addr = self.sAddr(self.sl.moe_down_tmp), .w_addr = 0, .s_addr = 0, .gs_addr = 0, .idx_addr = 0, .rw_addr = self.sAddr(self.sl.top8_w), .out_addr = self.sAddr(self.sl.moe_out), .M = DIM, .K = INTERMEDIATE, .top_k = TOP_K, .mode = 2 };
                    b.dispatch(self.pipes.moe_router, &router_p0, (NUM_EXPERTS + 3) / 4, 1, 1);
                    b.barrier();
                    b.dispatch(self.pipes.moe_router, &router_p1, 1, 1, 1);
                    b.barrier();
                    const gu_gx: u32 = if (lw.is_mxfp8) (INTERMEDIATE + 7) / 8 else (2 * INTERMEDIATE + 31) / 32;
                    const dn_gx: u32 = if (lw.is_mxfp8) (DIM + 7) / 8 else (DIM + 31) / 32;
                    b.dispatch(self.pipes.moe_gate_up, &gu_pc, gu_gx, TOP_K, 1);
                    b.barrier();
                    b.dispatch(self.pipes.moe_down_combine, &dn_pc, dn_gx, TOP_K, 1);
                    b.barrier();
                    b.dispatch(self.pipes.moe_down_combine, &comb_pc, (DIM + 255) / 256, 1, 1);
                    b.barrier();
                }
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 48x MoE (router+gu+down)       : {d:6.2} ms\n", .{ms});
        }

        // 4. 96x MessageGate (24 core visits x 4 gates)
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                for (0..24) |v| {
                    const lw = self.layers[CORE_START + (v % 12)];
                    self.recordMsgGateTriplet(&b, lw.q_mg, lw.k_mg, lw.v_mg, self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.hidden_f32));
                    self.recordMsgGate(&b, lw.mlp_mg, self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.messages), self.sAddr(self.sl.mlp_mg_out));
                }
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 96x MessageGate (down+apply)   : {d:6.2} ms\n", .{ms});
        }

        // 5. 1x LM Head + Argmax
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                const lm_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.final_norm_bf16), .w_addr = self.lm_head.w, .s_addr = self.lm_head.s, .b_addr = self.lm_head.b, .y_addr = self.sAddr(self.sl.logits_bf16), .M = VOCAB_UNPADDED, .K = DIM, .group_size = 64 };
                const arg_pc = ArgmaxSoftcapPush{ .logits_bf16 = self.sAddr(self.sl.logits_bf16), .logits_f32 = 0, .out_tok_addr = self.sAddr(self.sl.out_tok), .out_val_addr = self.sAddr(self.sl.out_val), .vocab_size = VOCAB_UNPADDED, .softcap = 30.0 };
                b.dispatch(self.pipes.qmm_affine4, &lm_pc, (VOCAB_UNPADDED + 3) / 4, 1, 1);
                b.barrier();
                b.dispatch(self.pipes.argmax_softcap, &arg_pc, 1, 1, 1);
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 1x LM Head (200K) + Argmax     : {d:6.2} ms\n", .{ms});
        }

        // 6. 48x RelAttn (at pos=64) + QKVR + Sconv + DepthAttn + Norms
        {
            const t0 = nowNs();
            for (0..iters) |_| {
                var b = self.ctx.batch();
                try b.begin();
                for (0..NUM_VISITS) |v| {
                    const lw = self.layers[v % NUM_LAYERS];
                    const vc = self.caches[v];
                    const attn_pc = RelAttnPush{ .q_addr = self.sAddr(self.sl.q_proj_out), .r_addr = self.sAddr(self.sl.r_proj_out), .rel_proj_addr = lw.rel_logits_proj, .k_cache_addr = vc.k_addr, .v_cache_addr = vc.v_addr, .sink_addr = self.sAddr(self.sl.sink_proj_out), .gate_addr = self.sAddr(self.sl.gate_proj_out), .out_addr = self.sAddr(self.sl.attn_out), .pos = 64, .window = SLIDING_WINDOW, .rel_extent = REL_EXTENT, .kv_stride = vc.kv_stride, .scale = 1.0 / @sqrt(@as(f32, HEAD_DIM)) };
                    b.dispatch(self.pipes.rel_attn, &attn_pc, NUM_HEADS, 1, 1);
                    b.barrier();
                }
                try b.submitAndWait();
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] 48x RelAttn (pos=64)           : {d:6.2} ms\n", .{ms});
        }
    }
};
