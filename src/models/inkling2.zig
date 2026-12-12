const std = @import("std");
const vk_ctx = @import("../backend/vk_ctx.zig");
const weights = @import("../weights.zig");

const spv_rms_norm align(4) = @embedFile("spv_rms_norm").*;
const spv_qmm_affine4 align(4) = @embedFile("spv_qmm_affine4").*;
const spv_qmm_affine4_s8 align(4) = @embedFile("spv_qmm_affine4_s8").*;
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
const spv_moe_group align(4) = @embedFile("spv_inkling_moe_group").*;
const spv_moe_gate_up_batched align(4) = @embedFile("spv_inkling_moe_gate_up_batched").*;
const spv_moe_down_batched align(4) = @embedFile("spv_inkling_moe_down_batched").*;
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
pub const SLIDING_RING: u32 = SLIDING_WINDOW + 256; // 1280: zero ring-wrap collision for batched S<=256 & O(1) rollback!
pub const NUM_EXPERTS: u32 = 128;
pub const TOP_K: u32 = 8;
pub const INTERMEDIATE: u32 = 1152;
pub const VOCAB_PADDED: u32 = 201024;
pub const VOCAB_UNPADDED: u32 = 200058;
pub const GATE_RANK: u32 = 64;
pub const RMS_EPS: f32 = 1e-6;
pub const MAX_BATCH: u32 = 256;
pub const MAX_LOGITS_BATCH: u32 = 8;
pub const CAND_CAP: u32 = 256;

// Push constant structs (must match GLSL shaders byte-for-byte)
pub const RmsNormPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32,
    flags: u32,
};

pub const QmmAffine4Push = extern struct {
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

pub const EmbedAffine4Push = extern struct {
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    norm_w_addr: u64,
    out_bf16: u64,
    out_f32: u64,
    tok_ids_addr: u64,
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
    S: u32,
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
    hist_addr: u64,
    C: u32,
    num_heads: u32,
    mode: u32,
    S: u32,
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
    pos0: u32,
    ring_size: u32,
    kv_stride: u32,
    is_full: u32,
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
    pos0: u32,
    window: u32,
    ring_size: u32,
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
    _pad: u32 = 0,
    hits_addr: u64 = 0,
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
    top_k: u32,
    mode: u32,
    cache_slot_addr: u64 = 0,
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
    cache_slot_addr: u64 = 0,
};

const MoeGroupPush = extern struct {
    idx_addr: u64,
    tiles_addr: u64,
    sorted_sk_addr: u64,
    count_addr: u64,
    total_slots: u32,
    num_experts: u32,
};

const MoeBatchedPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    gs_addr: u64,
    tiles_addr: u64,
    sorted_sk_addr: u64,
    count_addr: u64,
    out_addr: u64,
    dim_out: u32,
    K: u32,
    cache_slot_addr: u64 = 0,
    mode: u32 = 0,
    _pad: u32 = 0,
};

const ArgmaxSoftcapPush = extern struct {
    logits_bf16: u64,
    logits_f32: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_ids_addr: u64 = 0,
    cand_vals_addr: u64 = 0,
    cand_cnt_addr: u64 = 0,
    vocab_size: u32,
    softcap: f32,
    cand_window: f32 = 0.0,
    cand_cap: u32 = CAND_CAP,
};

pub const Affine4Linear = struct {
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

    input_ln: u64,
    q_ln: u64,
    k_ln: u64,
    v_ln: u64,
    post_attn_ln: u64,

    attn_query: u64,
    mlp_query: u64,

    q_mg: MessageGateWeights,
    k_mg: MessageGateWeights,
    v_mg: MessageGateWeights,
    mlp_mg: MessageGateWeights,

    q_proj: Affine4Linear,
    k_proj: Affine4Linear,
    v_proj: Affine4Linear,
    r_proj: Affine4Linear,
    gate_proj: Affine4Linear,
    sink_proj: Affine4Linear,
    o_proj: Affine4Linear,

    q_l2_scale: u64,
    rel_l2_scale: u64,
    rel_logits_proj: u64,

    k_sconv_w: u64,
    k_sconv_proj: Affine4Linear,
    v_sconv_w: u64,
    v_sconv_proj: Affine4Linear,
    post_attn_conv_w: u64,
    post_mlp_conv_w: u64,

    router_w: u64,
    router_bias: u64,
    gate_up_w: u64,
    gate_up_s: u64,
    gate_up_gs: u64,
    down_w: u64,
    down_s: u64,
    down_gs: u64,
};

const VisitCache = struct {
    k_addr: u64,
    v_addr: u64,
    k_off: u64,
    v_off: u64,
    is_full: bool,
    max_kv: u32,
    kv_stride: u32,
    conv_k: u64,
    conv_v: u64,
    conv_attn: u64,
    conv_mlp: u64,
    conv_k_off: usize,
    conv_v_off: usize,
    conv_attn_off: usize,
    conv_mlp_off: usize,
    hist_k: u64,
    hist_v: u64,
    hist_attn: u64,
    hist_mlp: u64,
    hist_k_off: usize,
    hist_v_off: usize,
    hist_attn_off: usize,
    hist_mlp_off: usize,
};

pub const Pipelines = struct {
    use_simd16: bool,
    rms_norm: vk_ctx.ComputePipeline,
    qmm_affine4: vk_ctx.ComputePipeline,
    qmm_affine4_s8: vk_ctx.ComputePipeline,
    embed_affine4: vk_ctx.ComputePipeline,
    depth_attn: vk_ctx.ComputePipeline,
    msg_down: vk_ctx.ComputePipeline,
    msg_apply: vk_ctx.ComputePipeline,
    sconv: vk_ctx.ComputePipeline,
    qkvr_kv: vk_ctx.ComputePipeline,
    rel_attn: vk_ctx.ComputePipeline,
    moe_router: vk_ctx.ComputePipeline,
    moe_gate_up: vk_ctx.ComputePipeline,
    moe_gate_up_nvfp4: ?vk_ctx.ComputePipeline,
    moe_down_combine: vk_ctx.ComputePipeline,
    moe_down_combine_nvfp4: ?vk_ctx.ComputePipeline,
    moe_group: vk_ctx.ComputePipeline,
    moe_gate_up_batched: vk_ctx.ComputePipeline,
    moe_gate_up_batched_nvfp4: ?vk_ctx.ComputePipeline,
    moe_down_batched: vk_ctx.ComputePipeline,
    moe_down_batched_nvfp4: ?vk_ctx.ComputePipeline,
    argmax_softcap: vk_ctx.ComputePipeline,

    fn init(ctx: *const vk_ctx.VkCtx) !Pipelines {
        const use_simd16 = !ctx.info.has_coop_mat_16x16 and !ctx.info.has_coop_mat_8x16 and
            ctx.info.vendor_id == 0x8086 and !ctx.info.is_discrete and
            ctx.info.min_subgroup_size <= 16 and ctx.info.max_subgroup_size >= 16 and
            std.c.getenv("NANOVK_NO_SIMD16") == null;
        return .{
            .use_simd16 = use_simd16,
            .rms_norm = try ctx.createPipeline(&spv_rms_norm, @sizeOf(RmsNormPush)),
            .qmm_affine4 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine4, @sizeOf(QmmAffine4Push))
            else
                try ctx.createPipeline(&spv_qmm_affine4, @sizeOf(QmmAffine4Push)),
            .qmm_affine4_s8 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine4_s8, @sizeOf(QmmAffine4Push))
            else
                try ctx.createPipeline(&spv_qmm_affine4_s8, @sizeOf(QmmAffine4Push)),
            .embed_affine4 = try ctx.createPipeline(&spv_embed_affine4, @sizeOf(EmbedAffine4Push)),
            .depth_attn = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_depth_attn, @sizeOf(DepthAttnPush))
            else
                try ctx.createPipeline(&spv_depth_attn, @sizeOf(DepthAttnPush)),
            .msg_down = try ctx.createPipeline(&spv_msg_down, @sizeOf(MsgDownPush)),
            .msg_apply = try ctx.createPipeline(&spv_msg_apply, @sizeOf(MsgApplyPush)),
            .sconv = try ctx.createPipeline(&spv_sconv, @sizeOf(SconvPush)),
            .qkvr_kv = try ctx.createPipeline(&spv_qkvr_kv, @sizeOf(QkvrKvPush)),
            .rel_attn = try ctx.createPipeline(&spv_rel_attn, @sizeOf(RelAttnPush)),
            .moe_router = try ctx.createPipeline(&spv_moe_router, @sizeOf(MoeRouterPush)),
            .moe_gate_up = try ctx.createPipeline(&spv_moe_gate_up, @sizeOf(MoeGateUpPush)),
            .moe_gate_up_nvfp4 = if (use_simd16) try ctx.createPipelineSubgroup16(&spv_moe_gate_up, @sizeOf(MoeGateUpPush)) else null,
            .moe_down_combine = try ctx.createPipeline(&spv_moe_down_combine, @sizeOf(MoeDownCombinePush)),
            .moe_down_combine_nvfp4 = if (use_simd16) try ctx.createPipelineSubgroup16(&spv_moe_down_combine, @sizeOf(MoeDownCombinePush)) else null,
            .moe_group = try ctx.createPipeline(&spv_moe_group, @sizeOf(MoeGroupPush)),
            .moe_gate_up_batched = try ctx.createPipeline(&spv_moe_gate_up_batched, @sizeOf(MoeBatchedPush)),
            .moe_gate_up_batched_nvfp4 = if (use_simd16) try ctx.createPipelineSubgroup16(&spv_moe_gate_up_batched, @sizeOf(MoeBatchedPush)) else null,
            .moe_down_batched = try ctx.createPipeline(&spv_moe_down_batched, @sizeOf(MoeBatchedPush)),
            .moe_down_batched_nvfp4 = if (use_simd16) try ctx.createPipelineSubgroup16(&spv_moe_down_batched, @sizeOf(MoeBatchedPush)) else null,
            .argmax_softcap = try ctx.createPipeline(&spv_argmax_softcap, @sizeOf(ArgmaxSoftcapPush)),
        };
    }

    fn deinit(self: *const Pipelines, ctx: *const vk_ctx.VkCtx) void {
        ctx.destroyPipeline(self.rms_norm);
        ctx.destroyPipeline(self.qmm_affine4);
        ctx.destroyPipeline(self.qmm_affine4_s8);
        ctx.destroyPipeline(self.embed_affine4);
        ctx.destroyPipeline(self.depth_attn);
        ctx.destroyPipeline(self.msg_down);
        ctx.destroyPipeline(self.msg_apply);
        ctx.destroyPipeline(self.sconv);
        ctx.destroyPipeline(self.qkvr_kv);
        ctx.destroyPipeline(self.rel_attn);
        ctx.destroyPipeline(self.moe_router);
        ctx.destroyPipeline(self.moe_gate_up);
        if (self.moe_gate_up_nvfp4) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.moe_down_combine);
        if (self.moe_down_combine_nvfp4) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.moe_group);
        ctx.destroyPipeline(self.moe_gate_up_batched);
        if (self.moe_gate_up_batched_nvfp4) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.moe_down_batched);
        if (self.moe_down_batched_nvfp4) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.argmax_softcap);
    }
};

// Scratch buffer layout offsets (all 256-byte aligned inside a single ~10 MiB GpuBuf for S=1..MAX_BATCH)
const ScratchLayout = struct {
    tok_ids: u64, // u32 [MAX_BATCH]
    hidden_bf16: u64, // bf16 [MAX_BATCH, DIM]
    hidden_f32: u64, // f32 [MAX_BATCH, DIM]
    residual_f32: u64, // f32 [MAX_BATCH, DIM]
    normed_res: u64, // f32 [MAX_BATCH, DIM]
    prelude_f32: u64, // f32 [MAX_BATCH, DIM]
    block_states: u64, // f32 [6, MAX_BATCH, DIM] (stride = S * DIM)
    bank_block: u64, // f32 [MAX_BATCH, DIM]
    bank_partial: u64, // f32 [MAX_BATCH, DIM]
    attn_in: u64, // f32 [3, MAX_BATCH, DIM] (stride = S * DIM)
    messages: u64, // f32 [4, MAX_BATCH, DIM] (stride = S * DIM)
    msg_cat: u64, // bf16 [3, MAX_BATCH, 2*DIM]
    msg_down: u64, // f32 [3, MAX_BATCH, GATE_RANK]
    router_scores: u64, // f32 [MAX_BATCH, 128]
    router_biased: u64, // f32 [MAX_BATCH, 128]
    q_f32: u64, // f32 [MAX_BATCH, DIM]
    k_f32: u64, // f32 [MAX_BATCH, DIM]
    v_f32: u64, // f32 [MAX_BATCH, DIM]
    q_in_bf16: u64, // bf16 [MAX_BATCH, DIM]
    k_in_bf16: u64, // bf16 [MAX_BATCH, DIM]
    v_in_bf16: u64, // bf16 [MAX_BATCH, DIM]
    q_proj_out: u64, // bf16 [MAX_BATCH, Q_DIM]
    k_proj_out: u64, // bf16 [MAX_BATCH, KV_DIM]
    v_proj_out: u64, // bf16 [MAX_BATCH, KV_DIM]
    k_conv_out: u64, // bf16 [MAX_BATCH, KV_DIM]
    v_conv_out: u64, // bf16 [MAX_BATCH, KV_DIM]
    k_dyn_w: u64, // bf16 [MAX_BATCH, 32]
    v_dyn_w: u64, // bf16 [MAX_BATCH, 32]
    r_proj_out: u64, // bf16 [MAX_BATCH, R_DIM]
    gate_proj_out: u64, // bf16 [MAX_BATCH, Q_DIM]
    sink_proj_out: u64, // bf16 [MAX_BATCH, NUM_HEADS]
    attn_out: u64, // bf16 [MAX_BATCH, Q_DIM]
    o_proj_out: u64, // bf16 [MAX_BATCH, DIM]
    mlp_in_f32: u64, // f32 [MAX_BATCH, DIM]
    mlp_mg_out: u64, // f32 [MAX_BATCH, DIM]
    mlp_x_bf16: u64, // bf16 [MAX_BATCH, DIM]
    top8_idx: u64, // u32 [MAX_BATCH, 8]
    top8_w: u64, // f32 [MAX_BATCH, 8]
    moe_tiles: u64, // uvec4 [NUM_EXPERTS]
    moe_sorted_sk: u64, // u32 [MAX_BATCH * 8]
    moe_tile_cnt: u64, // u32 [1]
    moe_mid: u64, // bf16 [MAX_BATCH, 8, INTERMEDIATE]
    moe_down_tmp: u64, // bf16 [MAX_BATCH, 8, DIM]
    moe_out: u64, // bf16 [MAX_BATCH, DIM]
    final_norm_bf16: u64, // bf16 [MAX_BATCH, DIM]
    taps_bf16: u64, // bf16 [4, MAX_BATCH, DIM] (stride = S * DIM)
    logits_bf16: u64, // bf16 [MAX_LOGITS_BATCH, VOCAB_PADDED]
    logits_f32: u64, // f32 [MAX_LOGITS_BATCH, VOCAB_UNPADDED]
    out_tok: u64, // u32 [MAX_LOGITS_BATCH]
    out_val: u64, // f32 [MAX_LOGITS_BATCH]
    cand_ids: u64, // u32 [MAX_LOGITS_BATCH, CAND_CAP]
    cand_vals: u64, // f32 [MAX_LOGITS_BATCH, CAND_CAP]
    cand_cnt: u64, // u32 [MAX_LOGITS_BATCH]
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
        const B: u64 = MAX_BATCH;
        const BL: u64 = MAX_LOGITS_BATCH;
        var l: ScratchLayout = undefined;
        l.tok_ids = alloc(&off, B * 4);
        l.hidden_bf16 = alloc(&off, B * DIM * 2);
        l.hidden_f32 = alloc(&off, B * DIM * 4);
        l.residual_f32 = alloc(&off, B * DIM * 4);
        l.normed_res = alloc(&off, B * DIM * 4);
        l.prelude_f32 = alloc(&off, B * DIM * 4);
        l.block_states = alloc(&off, 6 * B * DIM * 4);
        l.bank_block = alloc(&off, B * DIM * 4);
        l.bank_partial = alloc(&off, B * DIM * 4);
        l.attn_in = alloc(&off, 3 * B * DIM * 4);
        l.messages = alloc(&off, 4 * B * DIM * 4);
        l.msg_cat = alloc(&off, 3 * B * 2 * DIM * 2);
        l.msg_down = alloc(&off, 3 * B * GATE_RANK * 4);
        l.router_scores = alloc(&off, B * NUM_EXPERTS * 4);
        l.router_biased = alloc(&off, B * NUM_EXPERTS * 4);
        l.q_f32 = alloc(&off, B * DIM * 4);
        l.k_f32 = alloc(&off, B * DIM * 4);
        l.v_f32 = alloc(&off, B * DIM * 4);
        l.q_in_bf16 = alloc(&off, B * DIM * 2);
        l.k_in_bf16 = alloc(&off, B * DIM * 2);
        l.v_in_bf16 = alloc(&off, B * DIM * 2);
        l.q_proj_out = alloc(&off, B * Q_DIM * 2);
        l.k_proj_out = alloc(&off, B * KV_DIM * 2);
        l.v_proj_out = alloc(&off, B * KV_DIM * 2);
        l.k_conv_out = alloc(&off, B * KV_DIM * 2);
        l.v_conv_out = alloc(&off, B * KV_DIM * 2);
        l.k_dyn_w = alloc(&off, B * 32 * 2);
        l.v_dyn_w = alloc(&off, B * 32 * 2);
        l.r_proj_out = alloc(&off, B * R_DIM * 2);
        l.gate_proj_out = alloc(&off, B * Q_DIM * 2);
        l.sink_proj_out = alloc(&off, B * NUM_HEADS * 2);
        l.attn_out = alloc(&off, B * Q_DIM * 2);
        l.o_proj_out = alloc(&off, B * DIM * 2);
        l.mlp_in_f32 = alloc(&off, B * DIM * 4);
        l.mlp_mg_out = alloc(&off, B * DIM * 4);
        l.mlp_x_bf16 = alloc(&off, B * DIM * 2);
        l.top8_idx = alloc(&off, B * TOP_K * 4);
        l.top8_w = alloc(&off, B * TOP_K * 4);
        l.moe_tiles = alloc(&off, NUM_EXPERTS * 16);
        l.moe_sorted_sk = alloc(&off, B * TOP_K * 4);
        l.moe_tile_cnt = alloc(&off, 16);
        l.moe_mid = alloc(&off, B * TOP_K * INTERMEDIATE * 2);
        l.moe_down_tmp = alloc(&off, B * TOP_K * DIM * 2);
        l.moe_out = alloc(&off, B * DIM * 2);
        l.final_norm_bf16 = alloc(&off, B * DIM * 2);
        l.taps_bf16 = alloc(&off, 4 * B * DIM * 2);
        l.logits_bf16 = alloc(&off, BL * VOCAB_PADDED * 2);
        l.logits_f32 = alloc(&off, BL * VOCAB_UNPADDED * 4);
        l.out_tok = alloc(&off, BL * 4);
        l.out_val = alloc(&off, BL * 4);
        l.cand_ids = alloc(&off, BL * CAND_CAP * 4);
        l.cand_vals = alloc(&off, BL * CAND_CAP * 4);
        l.cand_cnt = alloc(&off, BL * 4);
        l.total_size = off;
        return l;
    }
};

/// Online self-populating Multi-Slab GLOBAL Hot-Expert VRAM Cache for Inkling-2-Mini:
///   - NVFP4 layers 0..19 (2,560 experts, 4.271 MiB = 0x445800 bytes/slot):
///       gate_up.weight (0x288000), gate_up.scales (0x051000), down.weight (0x144000), down.scales (0x028800)
///   - MXFP8 layers 20..22 (384 experts, 7.831 MiB = 0x7D4C00 bytes/slot):
///       gate_up.weight (0x510000), gate_up.scales (0x028800), down.weight (0x288000), down.scales (0x014400)
///   - Layer 23 MXFP8 stays permanently pinned in VRAM.
const InklingHotExpertCache = struct {
    const NVFP4_LAYERS: usize = 20; // L00..L19
    const MXFP8_FIRST: usize = 20; // L20..L22
    const MXFP8_LAYERS: usize = 3;
    const CACHED_LAYERS: usize = NVFP4_LAYERS + MXFP8_LAYERS; // 23 (L00..L22)
    const NVFP4_SLOT_BYTES: u64 = 0x445800; // 4,478,976 bytes (4.271 MiB)
    const MXFP8_SLOT_BYTES: u64 = 0x7D4C00; // 8,211,456 bytes (7.831 MiB)
    const MAX_POOLS: usize = 8;
    const MAX_NVFP4_PER_POOL: usize = 768; // 3.20 GiB/slab (< 4 GiB RADV maxBufferSize!)
    const MAX_MXFP8_PER_POOL: usize = 384; // 2.93 GiB/slab
    const MAX_NVFP4_SLOTS: usize = NVFP4_LAYERS * NUM_EXPERTS; // 2,560
    const MAX_MXFP8_SLOTS: usize = MXFP8_LAYERS * NUM_EXPERTS; // 384
    const SLOTS_BYTES: u64 = CACHED_LAYERS * NUM_EXPERTS * 8; // u64 direct BDA address (0 = RAM miss)
    const HITS_BYTES: u64 = CACHED_LAYERS * NUM_EXPERTS * 4;
    const NVFP4_SLICE_SIZES = [4]u64{ 0x288000, 0x051000, 0x144000, 0x028800 };
    const NVFP4_SLICE_OFFS = [4]u64{ 0x000000, 0x288000, 0x2D9000, 0x41D000 };
    const MXFP8_SLICE_SIZES = [4]u64{ 0x510000, 0x028800, 0x288000, 0x014400 };
    const MXFP8_SLICE_OFFS = [4]u64{ 0x000000, 0x510000, 0x538800, 0x7C0800 };
    const SLICE_NAMES = [4][]const u8{
        "gate_up_proj.weight", "gate_up_proj.scales",
        "down_proj.weight",    "down_proj.scales",
    };

    const SrcSlice = struct { buf: vk_ctx.GpuBuf, off: u64 };
    const Resident = struct { l: u8, e: u16 }; // l == 0xFF -> free slot
    const PoolLoc = struct { pool_idx: u8, off: u64, addr: u64 };

    nvfp4_pools: [MAX_POOLS]vk_ctx.GpuBuf,
    nvfp4_pool_counts: [MAX_POOLS]u32,
    nvfp4_num_pools: usize,
    nvfp4_total_slots: u32,
    nvfp4_filled: u32,
    nvfp4_resident: [MAX_NVFP4_SLOTS]Resident,

    mxfp8_pools: [MAX_POOLS]vk_ctx.GpuBuf,
    mxfp8_pool_counts: [MAX_POOLS]u32,
    mxfp8_num_pools: usize,
    mxfp8_total_slots: u32,
    mxfp8_filled: u32,
    mxfp8_resident: [MAX_MXFP8_SLOTS]Resident,

    total_vram_bytes: u64,
    meta_buf: vk_ctx.GpuBuf,
    layer_src: [CACHED_LAYERS][4]SrcSlice,

    fn nvfp4Loc(self: *const InklingHotExpertCache, slot: u32) PoolLoc {
        var rem = slot;
        for (0..self.nvfp4_num_pools) |pi| {
            const cnt = self.nvfp4_pool_counts[pi];
            if (rem < cnt) {
                const off = @as(u64, rem) * NVFP4_SLOT_BYTES;
                return .{ .pool_idx = @intCast(pi), .off = off, .addr = self.nvfp4_pools[pi].addr + off };
            }
            rem -= cnt;
        }
        unreachable;
    }

    fn mxfp8Loc(self: *const InklingHotExpertCache, slot: u32) PoolLoc {
        var rem = slot;
        for (0..self.mxfp8_num_pools) |pi| {
            const cnt = self.mxfp8_pool_counts[pi];
            if (rem < cnt) {
                const off = @as(u64, rem) * MXFP8_SLOT_BYTES;
                return .{ .pool_idx = @intCast(pi), .off = off, .addr = self.mxfp8_pools[pi].addr + off };
            }
            rem -= cnt;
        }
        unreachable;
    }

    fn init(ctx: *const vk_ctx.VkCtx, store: *const weights.WeightStore) !?InklingHotExpertCache {
        if (!ctx.info.is_discrete or !store.keep_trunk_moe_in_ram) return null;
        const avail = store.remainingVramBudget();
        if (avail < NVFP4_SLOT_BYTES * 8) return null;

        // Allocate ~12% of remaining VRAM budget to L20..L22 MXFP8 hot experts (matching their ~11% MoE byte share,
        // capped at all 384 slots), and ~88% to L00..L19 NVFP4 hot experts (where 3x-looped core L06..L17 dominates traffic).
        const mxfp8_budget = @min((avail * 12) / 100, MAX_MXFP8_SLOTS * MXFP8_SLOT_BYTES);
        var want_mxfp8: usize = @intCast(@min(mxfp8_budget / MXFP8_SLOT_BYTES, MAX_MXFP8_SLOTS));
        var mxfp8_pools: [MAX_POOLS]vk_ctx.GpuBuf = undefined;
        var mxfp8_pool_counts: [MAX_POOLS]u32 = [_]u32{0} ** MAX_POOLS;
        var mxfp8_num_pools: usize = 0;
        var mxfp8_total_slots: usize = 0;
        var total_vram_bytes: u64 = 0;
        errdefer for (0..mxfp8_num_pools) |pi| ctx.freeBuf(mxfp8_pools[pi]);

        while (want_mxfp8 > 0 and mxfp8_num_pools < MAX_POOLS) {
            var chunk: usize = @min(want_mxfp8, MAX_MXFP8_PER_POOL);
            var got: ?vk_ctx.GpuBuf = null;
            while (chunk > 0) : (chunk -|= 8) {
                if (ctx.allocDeviceBuf(@as(u64, chunk) * MXFP8_SLOT_BYTES)) |buf| {
                    got = buf;
                    break;
                } else |_| {}
            }
            const buf = got orelse break;
            mxfp8_pools[mxfp8_num_pools] = buf;
            mxfp8_pool_counts[mxfp8_num_pools] = @intCast(chunk);
            mxfp8_num_pools += 1;
            mxfp8_total_slots += chunk;
            total_vram_bytes += buf.size;
            want_mxfp8 -= chunk;
            if (chunk < MAX_MXFP8_PER_POOL and want_mxfp8 > 0) break;
        }

        const nvfp4_avail = avail -| total_vram_bytes;
        var want_nvfp4: usize = @intCast(@min(nvfp4_avail / NVFP4_SLOT_BYTES, MAX_NVFP4_SLOTS));
        var nvfp4_pools: [MAX_POOLS]vk_ctx.GpuBuf = undefined;
        var nvfp4_pool_counts: [MAX_POOLS]u32 = [_]u32{0} ** MAX_POOLS;
        var nvfp4_num_pools: usize = 0;
        var nvfp4_total_slots: usize = 0;
        errdefer for (0..nvfp4_num_pools) |pi| ctx.freeBuf(nvfp4_pools[pi]);

        while (want_nvfp4 > 0 and nvfp4_num_pools < MAX_POOLS) {
            var chunk: usize = @min(want_nvfp4, MAX_NVFP4_PER_POOL);
            var got: ?vk_ctx.GpuBuf = null;
            while (chunk > 0) : (chunk -|= 8) {
                if (ctx.allocDeviceBuf(@as(u64, chunk) * NVFP4_SLOT_BYTES)) |buf| {
                    got = buf;
                    break;
                } else |_| {}
            }
            const buf = got orelse break;
            nvfp4_pools[nvfp4_num_pools] = buf;
            nvfp4_pool_counts[nvfp4_num_pools] = @intCast(chunk);
            nvfp4_num_pools += 1;
            nvfp4_total_slots += chunk;
            total_vram_bytes += buf.size;
            want_nvfp4 -= chunk;
            if (chunk < MAX_NVFP4_PER_POOL and want_nvfp4 > 0) break;
        }

        if (nvfp4_total_slots == 0 and mxfp8_total_slots == 0) return null;

        const meta_sz: u64 = SLOTS_BYTES + HITS_BYTES;
        const meta_buf = try ctx.allocBuf(meta_sz);
        errdefer ctx.freeBuf(meta_buf);
        const slots_ptr: [*]u64 = @ptrCast(@alignCast(meta_buf.mapped));
        for (0..CACHED_LAYERS * NUM_EXPERTS) |i| slots_ptr[i] = 0;
        const hits_ptr: [*]u32 = @ptrCast(@alignCast(meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));
        for (0..CACHED_LAYERS * NUM_EXPERTS) |i| hits_ptr[i] = 0;

        var hc = InklingHotExpertCache{
            .nvfp4_pools = nvfp4_pools,
            .nvfp4_pool_counts = nvfp4_pool_counts,
            .nvfp4_num_pools = nvfp4_num_pools,
            .nvfp4_total_slots = @intCast(nvfp4_total_slots),
            .nvfp4_filled = 0,
            .nvfp4_resident = [_]Resident{.{ .l = 0xFF, .e = 0 }} ** MAX_NVFP4_SLOTS,
            .mxfp8_pools = mxfp8_pools,
            .mxfp8_pool_counts = mxfp8_pool_counts,
            .mxfp8_num_pools = mxfp8_num_pools,
            .mxfp8_total_slots = @intCast(mxfp8_total_slots),
            .mxfp8_filled = 0,
            .mxfp8_resident = [_]Resident{.{ .l = 0xFF, .e = 0 }} ** MAX_MXFP8_SLOTS,
            .total_vram_bytes = total_vram_bytes,
            .meta_buf = meta_buf,
            .layer_src = undefined,
        };
        for (0..CACHED_LAYERS) |l| {
            var name_buf: [160]u8 = undefined;
            for (0..4) |si| {
                const full = try std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{s}", .{ l, SLICE_NAMES[si] });
                const t = try store.require(full);
                const bo = store.bufAndOff(t);
                hc.layer_src[l][si] = .{ .buf = bo.buf, .off = bo.off };
            }
        }
        return hc;
    }

    fn deinit(self: *const InklingHotExpertCache, ctx: *const vk_ctx.VkCtx) void {
        ctx.freeBuf(self.meta_buf);
        for (0..self.nvfp4_num_pools) |pi| ctx.freeBuf(self.nvfp4_pools[pi]);
        for (0..self.mxfp8_num_pools) |pi| ctx.freeBuf(self.mxfp8_pools[pi]);
    }

    fn slotsAddr(self: *const InklingHotExpertCache, l: usize) u64 {
        if (l >= CACHED_LAYERS) return 0;
        if (l < NVFP4_LAYERS and self.nvfp4_total_slots == 0) return 0;
        if (l >= MXFP8_FIRST and self.mxfp8_total_slots == 0) return 0;
        return self.meta_buf.addr + @as(u64, l) * NUM_EXPERTS * 8;
    }

    fn hitsAddr(self: *const InklingHotExpertCache, l: usize) u64 {
        if (l >= CACHED_LAYERS) return 0;
        return self.meta_buf.addr + SLOTS_BYTES + @as(u64, l) * NUM_EXPERTS * 4;
    }

    fn hasEmptySlots(self: *const InklingHotExpertCache) bool {
        return self.nvfp4_filled < self.nvfp4_total_slots or self.mxfp8_filled < self.mxfp8_total_slots;
    }

    fn syncWithCap(self: *InklingHotExpertCache, ctx: *const vk_ctx.VkCtx, max_nvfp4: usize, max_mxfp8: usize) !u32 {
        const slots_all: [*]u64 = @ptrCast(@alignCast(self.meta_buf.mapped));
        const hits_all: [*]u32 = @ptrCast(@alignCast(self.meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));

        // Age NVFP4 and MXFP8 hit counters independently so 3x-looped core doesn't starve L20..L22
        {
            var max_h: u32 = 0;
            for (0..NVFP4_LAYERS * NUM_EXPERTS) |i| {
                if (hits_all[i] > max_h) max_h = hits_all[i];
            }
            while (max_h > 64) {
                for (0..NVFP4_LAYERS * NUM_EXPERTS) |i| hits_all[i] >>= 1;
                max_h >>= 1;
            }
        }
        {
            var max_h: u32 = 0;
            const m_off = MXFP8_FIRST * NUM_EXPERTS;
            for (m_off..CACHED_LAYERS * NUM_EXPERTS) |i| {
                if (hits_all[i] > max_h) max_h = hits_all[i];
            }
            while (max_h > 64) {
                for (m_off..CACHED_LAYERS * NUM_EXPERTS) |i| hits_all[i] >>= 1;
                max_h >>= 1;
            }
        }

        const Cand = struct { l: u8, e: u16, hits: u32 };
        const SlotRank = struct { slot: u16, hits: u32 };
        const Promo = struct { slot: u16, old_l: u8, old_e: u16, new_l: u8, new_e: u16 };

        // Select NVFP4 promotions (L00..L19)
        var nv_promos: [MAX_NVFP4_SLOTS]Promo = undefined;
        var n_nv: usize = 0;
        if (self.nvfp4_total_slots > 0 and max_nvfp4 > 0) {
            var cands: [MAX_NVFP4_SLOTS]Cand = undefined;
            var n_cands: usize = 0;
            for (0..NVFP4_LAYERS) |l| {
                const base = l * NUM_EXPERTS;
                for (0..NUM_EXPERTS) |e| {
                    const h = hits_all[base + e];
                    if (h > 0 and slots_all[base + e] == 0) {
                        cands[n_cands] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                        n_cands += 1;
                    }
                }
            }
            if (n_cands > 0) {
                std.mem.sort(Cand, cands[0..n_cands], {}, struct {
                    fn gt(_: void, a: Cand, b: Cand) bool {
                        return a.hits > b.hits;
                    }
                }.gt);
                const n_slots: usize = self.nvfp4_total_slots;
                var ranks: [MAX_NVFP4_SLOTS]SlotRank = undefined;
                for (0..n_slots) |s| {
                    const r = self.nvfp4_resident[s];
                    const h: u32 = if (r.l == 0xFF) 0 else hits_all[@as(usize, r.l) * NUM_EXPERTS + r.e];
                    ranks[s] = .{ .slot = @intCast(s), .hits = h };
                }
                std.mem.sort(SlotRank, ranks[0..n_slots], {}, struct {
                    fn lt(_: void, a: SlotRank, b: SlotRank) bool {
                        return a.hits < b.hits;
                    }
                }.lt);
                const lim = @min(@min(n_cands, n_slots), max_nvfp4);
                for (0..lim) |i| {
                    const c = cands[i];
                    const rk = ranks[i];
                    const old = self.nvfp4_resident[rk.slot];
                    if (old.l != 0xFF and c.hits < rk.hits + (rk.hits >> 2) + 2) break;
                    nv_promos[n_nv] = .{ .slot = rk.slot, .old_l = old.l, .old_e = old.e, .new_l = c.l, .new_e = c.e };
                    n_nv += 1;
                }
            }
        }

        // Select MXFP8 promotions (L20..L22)
        var mx_promos: [MAX_MXFP8_SLOTS]Promo = undefined;
        var n_mx: usize = 0;
        if (self.mxfp8_total_slots > 0 and max_mxfp8 > 0) {
            var cands: [MAX_MXFP8_SLOTS]Cand = undefined;
            var n_cands: usize = 0;
            for (MXFP8_FIRST..CACHED_LAYERS) |l| {
                const base = l * NUM_EXPERTS;
                for (0..NUM_EXPERTS) |e| {
                    const h = hits_all[base + e];
                    if (h > 0 and slots_all[base + e] == 0) {
                        cands[n_cands] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                        n_cands += 1;
                    }
                }
            }
            if (n_cands > 0) {
                std.mem.sort(Cand, cands[0..n_cands], {}, struct {
                    fn gt(_: void, a: Cand, b: Cand) bool {
                        return a.hits > b.hits;
                    }
                }.gt);
                const n_slots: usize = self.mxfp8_total_slots;
                var ranks: [MAX_MXFP8_SLOTS]SlotRank = undefined;
                for (0..n_slots) |s| {
                    const r = self.mxfp8_resident[s];
                    const h: u32 = if (r.l == 0xFF) 0 else hits_all[@as(usize, r.l) * NUM_EXPERTS + r.e];
                    ranks[s] = .{ .slot = @intCast(s), .hits = h };
                }
                std.mem.sort(SlotRank, ranks[0..n_slots], {}, struct {
                    fn lt(_: void, a: SlotRank, b: SlotRank) bool {
                        return a.hits < b.hits;
                    }
                }.lt);
                const lim = @min(@min(n_cands, n_slots), max_mxfp8);
                for (0..lim) |i| {
                    const c = cands[i];
                    const rk = ranks[i];
                    const old = self.mxfp8_resident[rk.slot];
                    if (old.l != 0xFF and c.hits < rk.hits + (rk.hits >> 2) + 2) break;
                    mx_promos[n_mx] = .{ .slot = rk.slot, .old_l = old.l, .old_e = old.e, .new_l = c.l, .new_e = c.e };
                    n_mx += 1;
                }
            }
        }

        if (n_nv == 0 and n_mx == 0) return 0;

        var b = ctx.batch();
        try b.begin();
        for (nv_promos[0..n_nv]) |pr| {
            const loc = self.nvfp4Loc(pr.slot);
            const dst_buf = self.nvfp4_pools[loc.pool_idx];
            for (0..4) |si| {
                const src = self.layer_src[pr.new_l][si];
                const sz = NVFP4_SLICE_SIZES[si];
                b.copyBuf(src.buf, src.off + @as(u64, pr.new_e) * sz, dst_buf, loc.off + NVFP4_SLICE_OFFS[si], sz);
            }
        }
        for (mx_promos[0..n_mx]) |pr| {
            const loc = self.mxfp8Loc(pr.slot);
            const dst_buf = self.mxfp8_pools[loc.pool_idx];
            for (0..4) |si| {
                const src = self.layer_src[pr.new_l][si];
                const sz = MXFP8_SLICE_SIZES[si];
                b.copyBuf(src.buf, src.off + @as(u64, pr.new_e) * sz, dst_buf, loc.off + MXFP8_SLICE_OFFS[si], sz);
            }
        }
        try b.submitAndWait();

        for (nv_promos[0..n_nv]) |pr| {
            const loc = self.nvfp4Loc(pr.slot);
            if (pr.old_l != 0xFF) {
                slots_all[@as(usize, pr.old_l) * NUM_EXPERTS + pr.old_e] = 0;
            } else {
                self.nvfp4_filled += 1;
            }
            slots_all[@as(usize, pr.new_l) * NUM_EXPERTS + pr.new_e] = loc.addr;
            self.nvfp4_resident[pr.slot] = .{ .l = pr.new_l, .e = pr.new_e };
        }
        for (mx_promos[0..n_mx]) |pr| {
            const loc = self.mxfp8Loc(pr.slot);
            if (pr.old_l != 0xFF) {
                slots_all[@as(usize, pr.old_l) * NUM_EXPERTS + pr.old_e] = 0;
            } else {
                self.mxfp8_filled += 1;
            }
            slots_all[@as(usize, pr.new_l) * NUM_EXPERTS + pr.new_e] = loc.addr;
            self.mxfp8_resident[pr.slot] = .{ .l = pr.new_l, .e = pr.new_e };
        }
        return @intCast(n_nv + n_mx);
    }

    fn sync(self: *InklingHotExpertCache, ctx: *const vk_ctx.VkCtx) !u32 {
        return self.syncWithCap(ctx, MAX_NVFP4_SLOTS, MAX_MXFP8_SLOTS);
    }

    const HitRatePair = struct { nvfp4: f64, mxfp8: f64 };

    fn hitRatePair(self: *const InklingHotExpertCache) HitRatePair {
        const slots_all: [*]const u64 = @ptrCast(@alignCast(self.meta_buf.mapped));
        const hits_all: [*]const u32 = @ptrCast(@alignCast(self.meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));
        var nv_tot: u64 = 0;
        var nv_hit: u64 = 0;
        for (0..NVFP4_LAYERS * NUM_EXPERTS) |i| {
            nv_tot += hits_all[i];
            if (slots_all[i] != 0) nv_hit += hits_all[i];
        }
        var mx_tot: u64 = 0;
        var mx_hit: u64 = 0;
        for (MXFP8_FIRST * NUM_EXPERTS..CACHED_LAYERS * NUM_EXPERTS) |i| {
            mx_tot += hits_all[i];
            if (slots_all[i] != 0) mx_hit += hits_all[i];
        }
        return .{
            .nvfp4 = if (nv_tot > 0) @as(f64, @floatFromInt(nv_hit)) * 100.0 / @as(f64, @floatFromInt(nv_tot)) else 0.0,
            .mxfp8 = if (mx_tot > 0) @as(f64, @floatFromInt(mx_hit)) * 100.0 / @as(f64, @floatFromInt(mx_tot)) else 0.0,
        };
    }

    fn hitRatePct(self: *const InklingHotExpertCache) f64 {
        const pair = self.hitRatePair();
        // Byte-traffic-weighted across L00..L19 NVFP4 (~89%) and L20..L22 MXFP8 (~11%)
        return pair.nvfp4 * 0.89 + pair.mxfp8 * 0.11;
    }
};

pub const Inkling2Model = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    store: weights.WeightStore,
    pipes: Pipelines,
    scratch: vk_ctx.GpuBuf,
    vram_scratch: ?vk_ctx.GpuBuf,
    sl: ScratchLayout,
    kv_slab: vk_ctx.GpuBuf,
    conv_slab: vk_ctx.GpuBuf,
    conv_hist_slab: vk_ctx.GpuBuf,
    rel_proj_slab: vk_ctx.GpuBuf,
    caches: [NUM_VISITS]VisitCache,
    hot_cache: ?InklingHotExpertCache,

    embed_tokens: Affine4Linear,
    embed_norm: u64,
    message_input_query: u64,
    final_input_query: u64,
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
        // Reserve VRAM for Inkling2 KV cache, conv states, scratch, and MTP drafter (~1024 MiB headroom)
        const sl = ScratchLayout.compute();
        const full_visits: u64 = 8; // visits hitting layers 5, 11 (x3), 17 (x3), 23
        const local_visits: u64 = NUM_VISITS - full_visits;
        const est_kv: u64 = full_visits * 2 * NUM_KV_HEADS * max_full_ctx * HEAD_DIM * 2 +
            local_visits * 2 * NUM_KV_HEADS * SLIDING_RING * HEAD_DIM * 2;
        const vram_reserve: u64 = est_kv + sl.total_size + 1024 * 1024 * 1024;
        var store = weights.WeightStore.initWithReserve(allocator, ctx, vram_reserve);
        // On discrete GPUs with < 16 GiB weight budget, keep L00..L22 experts in pinned RAM (L23 MXFP8 in VRAM)
        // so ALL remaining VRAM fuels dynamic global NVFP4 + MXFP8 InklingHotExpertCache!
        // On >= 16 GiB budgets (e.g. solo RTX 5090), load all 24 layers directly into full VRAM.
        store.keep_trunk_moe_in_ram = ctx.info.is_discrete and (store.vram_budget_bytes < 16 * 1024 * 1024 * 1024);
        errdefer store.deinit();

        const loaded = try store.loadShardedDir(model_dir, "model.vision_tower.");
        if (ctx.info.is_discrete) {
            std.debug.print("Inkling2 loaded {d} text tensors ({d:.2} GiB total: {d:.2} GiB VRAM [{d} slabs] + {d:.2} GiB host RAM [{d} slabs])\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.vram_slabs.items.len,
                @as(f64, @floatFromInt(store.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.slabs.items.len,
            });
        } else {
            std.debug.print("Inkling2 loaded {d} text tensors ({d:.2} GiB across {d} UMA slabs)\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.slabs.items.len,
            });
        }

        const pipes = try Pipelines.init(ctx);
        errdefer pipes.deinit(ctx);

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

        const rel_proj_one_bytes: u64 = REL_EXTENT * D_REL * 2;
        const rel_proj_slab = try ctx.allocDeviceBuf(NUM_LAYERS * rel_proj_one_bytes);
        errdefer ctx.freeBuf(rel_proj_slab);
        const rel_tmp = try allocator.alloc(u8, @intCast(NUM_LAYERS * rel_proj_one_bytes));
        defer allocator.free(rel_tmp);

        const embed_tokens = try loadAffine4(&store, "model.language_model.embed_tokens", .{});
        const embed_norm = (try store.require("model.language_model.embed_norm.weight")).addr;
        const message_input_query = (try store.require("model.language_model.message_input.query")).addr;
        const final_input_query = (try store.require("model.language_model.final_input.query")).addr;
        const final_norm = (try store.require("model.language_model.norm.weight")).addr;
        const lm_head = try loadAffine4(&store, "lm_head", .{});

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
            const dst_ptr: [*]u16 = @ptrCast(@alignCast(rel_tmp.ptr + dst_off));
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
        try ctx.uploadBuf(rel_proj_slab, 0, rel_tmp);

        // Allocate KV cache slab, conv state slab, and conv rollback history slab for all 48 visits
        var kv_total: u64 = 0;
        var conv_total: u64 = 0;
        var hist_total: u64 = 0;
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

        const c_kv_sz: u64 = (3 * KV_DIM * 4 + 255) & ~@as(u64, 255);
        const c_h_sz: u64 = (3 * DIM * 4 + 255) & ~@as(u64, 255);
        const h_kv_sz: u64 = ((3 + MAX_LOGITS_BATCH) * KV_DIM * 4 + 255) & ~@as(u64, 255);
        const h_h_sz: u64 = ((3 + MAX_LOGITS_BATCH) * DIM * 4 + 255) & ~@as(u64, 255);

        for (0..NUM_VISITS) |v| {
            const l = visit_layer_map[v];
            const max_kv: u64 = if (layers[l].is_full) max_full_ctx else SLIDING_RING;
            const one_kv_bytes: u64 = NUM_KV_HEADS * max_kv * HEAD_DIM * 2;
            kv_total += 2 * ((one_kv_bytes + 255) & ~@as(u64, 255));
            conv_total += 2 * c_kv_sz + 2 * c_h_sz;
            hist_total += 2 * h_kv_sz + 2 * h_h_sz;
        }

        const kv_slab = try ctx.allocDeviceBuf(kv_total);
        errdefer ctx.freeBuf(kv_slab);
        try ctx.zeroBuf(kv_slab, 0, kv_slab.size);

        const conv_slab = try ctx.allocDeviceBuf(conv_total);
        errdefer ctx.freeBuf(conv_slab);
        try ctx.zeroBuf(conv_slab, 0, conv_slab.size);

        const conv_hist_slab = try ctx.allocDeviceBuf(hist_total);
        errdefer ctx.freeBuf(conv_hist_slab);
        try ctx.zeroBuf(conv_hist_slab, 0, conv_hist_slab.size);

        var caches: [NUM_VISITS]VisitCache = undefined;
        var kv_off: u64 = 0;
        var conv_off: u64 = 0;
        var hist_off: u64 = 0;
        for (0..NUM_VISITS) |v| {
            const l = visit_layer_map[v];
            const max_kv: u32 = if (layers[l].is_full) max_full_ctx else SLIDING_RING;
            const one_kv_bytes: u64 = (@as(u64, NUM_KV_HEADS) * max_kv * HEAD_DIM * 2 + 255) & ~@as(u64, 255);
            const k_off = kv_off;
            const k_addr = kv_slab.addr + kv_off;
            kv_off += one_kv_bytes;
            const v_off = kv_off;
            const v_addr = kv_slab.addr + kv_off;
            kv_off += one_kv_bytes;

            const ck_off: usize = @intCast(conv_off);
            const ck = conv_slab.addr + conv_off;
            conv_off += c_kv_sz;
            const cv_off: usize = @intCast(conv_off);
            const cv = conv_slab.addr + conv_off;
            conv_off += c_kv_sz;
            const ca_off: usize = @intCast(conv_off);
            const ca = conv_slab.addr + conv_off;
            conv_off += c_h_sz;
            const cm_off: usize = @intCast(conv_off);
            const cm = conv_slab.addr + conv_off;
            conv_off += c_h_sz;

            const hk_off: usize = @intCast(hist_off);
            const hk = conv_hist_slab.addr + hist_off;
            hist_off += h_kv_sz;
            const hv_off: usize = @intCast(hist_off);
            const hv = conv_hist_slab.addr + hist_off;
            hist_off += h_kv_sz;
            const ha_off: usize = @intCast(hist_off);
            const ha = conv_hist_slab.addr + hist_off;
            hist_off += h_h_sz;
            const hm_off: usize = @intCast(hist_off);
            const hm = conv_hist_slab.addr + hist_off;
            hist_off += h_h_sz;

            caches[v] = .{
                .k_addr = k_addr,
                .v_addr = v_addr,
                .k_off = k_off,
                .v_off = v_off,
                .is_full = layers[l].is_full,
                .max_kv = max_kv,
                .kv_stride = max_kv * HEAD_DIM,
                .conv_k = ck,
                .conv_v = cv,
                .conv_attn = ca,
                .conv_mlp = cm,
                .conv_k_off = ck_off,
                .conv_v_off = cv_off,
                .conv_attn_off = ca_off,
                .conv_mlp_off = cm_off,
                .hist_k = hk,
                .hist_v = hv,
                .hist_attn = ha,
                .hist_mlp = hm,
                .hist_k_off = hk_off,
                .hist_v_off = hv_off,
                .hist_attn_off = ha_off,
                .hist_mlp_off = hm_off,
            };
        }

        const hot_cache = try InklingHotExpertCache.init(ctx, &store);
        errdefer if (hot_cache) |*hc| hc.deinit(ctx);
        if (hot_cache) |hc| {
            std.debug.print("  InklingHotExpertCache: {d}/{d} NVFP4 (L0-19) + {d}/{d} MXFP8 (L20-22) slots ({d:.2} GiB VRAM)\n", .{
                hc.nvfp4_total_slots,
                InklingHotExpertCache.MAX_NVFP4_SLOTS,
                hc.mxfp8_total_slots,
                InklingHotExpertCache.MAX_MXFP8_SLOTS,
                @as(f64, @floatFromInt(hc.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });
        }

        return Inkling2Model{
            .allocator = allocator,
            .ctx = ctx,
            .store = store,
            .pipes = pipes,
            .scratch = scratch,
            .vram_scratch = vram_scratch,
            .sl = sl,
            .kv_slab = kv_slab,
            .conv_slab = conv_slab,
            .conv_hist_slab = conv_hist_slab,
            .rel_proj_slab = rel_proj_slab,
            .caches = caches,
            .hot_cache = hot_cache,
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
        if (self.hot_cache) |*hc| hc.deinit(self.ctx);
        self.ctx.freeBuf(self.rel_proj_slab);
        self.ctx.freeBuf(self.conv_hist_slab);
        self.ctx.freeBuf(self.conv_slab);
        self.ctx.freeBuf(self.kv_slab);
        if (self.vram_scratch) |vs| self.ctx.freeBuf(vs);
        self.ctx.freeBuf(self.scratch);
        self.pipes.deinit(self.ctx);
        self.store.deinit();
    }

    pub fn syncHotExperts(self: *Inkling2Model) u32 {
        if (self.hot_cache) |*hc| {
            return hc.sync(self.ctx) catch 0;
        }
        return 0;
    }

    pub fn syncHotExpertsCapped(self: *Inkling2Model, max_nvfp4: usize, max_mxfp8: usize) u32 {
        if (self.hot_cache) |*hc| {
            return hc.syncWithCap(self.ctx, max_nvfp4, max_mxfp8) catch 0;
        }
        return 0;
    }

    pub fn hotCacheHasEmptySlots(self: *const Inkling2Model) bool {
        if (self.hot_cache) |*hc| return hc.hasEmptySlots();
        return false;
    }

    pub fn hotCacheHitRatePct(self: *const Inkling2Model) f64 {
        if (self.hot_cache) |*hc| return hc.hitRatePct();
        return 0.0;
    }

    pub fn hotCacheHitRatePair(self: *const Inkling2Model) struct { nvfp4: f64, mxfp8: f64 } {
        if (self.hot_cache) |*hc| {
            const p = hc.hitRatePair();
            return .{ .nvfp4 = p.nvfp4, .mxfp8 = p.mxfp8 };
        }
        return .{ .nvfp4 = 100.0, .mxfp8 = 100.0 };
    }

    pub const MtpStateRef = struct {
        ctx_kv_slab: vk_ctx.GpuBuf,
        scratch_buf: vk_ctx.GpuBuf,
        f_rnn_off: u64,
        f_rnn_bytes: u64,
        ctx_total: *u32,
    };

    /// Compact pinned-RAM checkpoint of recurrent convs (3.66 MiB) + 40 sliding-window KV visits + MTP state.
    /// Full-attention KV (8 visits) is strictly append-only so live rollbacks copy ZERO full-attention KV!
    pub const PrefixSnapshot = struct {
        tokens: []u32,
        pos: u32,
        sliding_rows: u32,
        mtp_ctx_total: u32,
        has_mtp: bool,
        state_buf: vk_ctx.GpuBuf,

        pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx) void {
            if (self.tokens.len > 0) std.crypto.secureZero(u32, self.tokens);
            allocator.free(self.tokens);
            ctx.freeBuf(self.state_buf);
            self.tokens = &.{};
            self.pos = 0;
        }
    };

    /// Compact pinned-RAM archive of ONLY the 8 Full-Attention KV visits for 0..max_pos (32 KiB/token).
    /// Paired with PrefixSnapshot(s) so switching sessions or surviving interleaved requests restores in ~20-35 ms!
    pub const KvBackup = struct {
        max_pos: u32,
        buf: vk_ctx.GpuBuf,

        pub fn deinit(self: *KvBackup, ctx: *const vk_ctx.VkCtx) void {
            ctx.freeBuf(self.buf);
            self.max_pos = 0;
        }
    };

    pub fn capturePrefixSnapshot(
        self: *const Inkling2Model,
        allocator: std.mem.Allocator,
        tokens: []const u32,
        mtp_opt: ?MtpStateRef,
    ) !PrefixSnapshot {
        const align256 = struct {
            fn f(v: u64) u64 {
                return (v + 255) & ~@as(u64, 255);
            }
        }.f;
        const pos = self.pos;
        const sliding_rows: u32 = @min(pos, SLIDING_RING);
        const row_bytes: u64 = HEAD_DIM * 2;
        const per_head_bytes: u64 = @as(u64, sliding_rows) * row_bytes;
        const full_slide_one: u64 = @as(u64, NUM_KV_HEADS) * SLIDING_RING * row_bytes;

        var total: u64 = align256(self.conv_slab.size);
        for (self.caches) |vc| {
            if (vc.is_full) continue;
            if (sliding_rows == SLIDING_RING) {
                total += 2 * align256(full_slide_one);
            } else if (sliding_rows > 0) {
                total += 2 * NUM_KV_HEADS * per_head_bytes;
                total = align256(total);
            }
        }
        if (mtp_opt) |ms| {
            total += align256(ms.ctx_kv_slab.size);
            total += align256(ms.f_rnn_bytes);
        }

        const toks_copy = try allocator.dupe(u32, tokens);
        errdefer allocator.free(toks_copy);
        const state_buf = try self.ctx.allocBuf(total);
        errdefer self.ctx.freeBuf(state_buf);

        var b = self.ctx.batch();
        try b.begin();
        var off: u64 = 0;
        b.copyBuf(self.conv_slab, 0, state_buf, off, self.conv_slab.size);
        off += align256(self.conv_slab.size);

        for (self.caches) |vc| {
            if (vc.is_full) continue;
            if (sliding_rows == SLIDING_RING) {
                b.copyBuf(self.kv_slab, vc.k_off, state_buf, off, full_slide_one);
                off += align256(full_slide_one);
                b.copyBuf(self.kv_slab, vc.v_off, state_buf, off, full_slide_one);
                off += align256(full_slide_one);
            } else if (sliding_rows > 0) {
                const head_stride: u64 = @as(u64, vc.max_kv) * row_bytes;
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(self.kv_slab, vc.k_off + @as(u64, h) * head_stride, state_buf, off, per_head_bytes);
                    off += per_head_bytes;
                }
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(self.kv_slab, vc.v_off + @as(u64, h) * head_stride, state_buf, off, per_head_bytes);
                    off += per_head_bytes;
                }
                off = align256(off);
            }
        }
        if (mtp_opt) |ms| {
            b.copyBuf(ms.ctx_kv_slab, 0, state_buf, off, ms.ctx_kv_slab.size);
            off += align256(ms.ctx_kv_slab.size);
            b.copyBuf(ms.scratch_buf, ms.f_rnn_off, state_buf, off, ms.f_rnn_bytes);
            off += align256(ms.f_rnn_bytes);
        }
        try b.submitAndWait();

        return .{
            .tokens = toks_copy,
            .pos = pos,
            .sliding_rows = sliding_rows,
            .mtp_ctx_total = if (mtp_opt) |ms| ms.ctx_total.* else 0,
            .has_mtp = mtp_opt != null,
            .state_buf = state_buf,
        };
    }

    pub fn restorePrefixSnapshot(
        self: *Inkling2Model,
        snap: *const PrefixSnapshot,
        mtp_opt: ?MtpStateRef,
        force_copy: bool,
    ) !void {
        // Monotonic fast path: live VRAM already holds exact conv + sliding + full + MTP state!
        if (!force_copy and self.pos == snap.pos) {
            if (mtp_opt) |ms| {
                if (snap.has_mtp) ms.ctx_total.* = snap.mtp_ctx_total;
            }
            return;
        }
        const align256 = struct {
            fn f(v: u64) u64 {
                return (v + 255) & ~@as(u64, 255);
            }
        }.f;
        const row_bytes: u64 = HEAD_DIM * 2;
        const per_head_bytes: u64 = @as(u64, snap.sliding_rows) * row_bytes;
        const full_slide_one: u64 = @as(u64, NUM_KV_HEADS) * SLIDING_RING * row_bytes;

        var b = self.ctx.batch();
        try b.begin();
        var off: u64 = 0;
        b.copyBuf(snap.state_buf, off, self.conv_slab, 0, self.conv_slab.size);
        off += align256(self.conv_slab.size);

        for (self.caches) |vc| {
            if (vc.is_full) continue;
            if (snap.sliding_rows == SLIDING_RING) {
                b.copyBuf(snap.state_buf, off, self.kv_slab, vc.k_off, full_slide_one);
                off += align256(full_slide_one);
                b.copyBuf(snap.state_buf, off, self.kv_slab, vc.v_off, full_slide_one);
                off += align256(full_slide_one);
            } else if (snap.sliding_rows > 0) {
                const head_stride: u64 = @as(u64, vc.max_kv) * row_bytes;
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(snap.state_buf, off, self.kv_slab, vc.k_off + @as(u64, h) * head_stride, per_head_bytes);
                    off += per_head_bytes;
                }
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(snap.state_buf, off, self.kv_slab, vc.v_off + @as(u64, h) * head_stride, per_head_bytes);
                    off += per_head_bytes;
                }
                off = align256(off);
            }
        }
        if (mtp_opt) |ms| {
            if (snap.has_mtp) {
                b.copyBuf(snap.state_buf, off, ms.ctx_kv_slab, 0, ms.ctx_kv_slab.size);
                off += align256(ms.ctx_kv_slab.size);
                b.copyBuf(snap.state_buf, off, ms.scratch_buf, ms.f_rnn_off, ms.f_rnn_bytes);
                off += align256(ms.f_rnn_bytes);
                ms.ctx_total.* = snap.mtp_ctx_total;
            }
        }
        try b.submitAndWait();
        self.pos = snap.pos;
    }

    pub fn captureKvBackup(self: *const Inkling2Model, max_pos: u32) !KvBackup {
        const rows: u32 = @min(max_pos, self.max_full_ctx);
        const row_bytes: u64 = HEAD_DIM * 2;
        const per_head_bytes: u64 = @as(u64, rows) * row_bytes;
        var full_visits: u64 = 0;
        for (self.caches) |vc| {
            if (vc.is_full) full_visits += 1;
        }
        const total: u64 = @max(full_visits * 2 * NUM_KV_HEADS * per_head_bytes, 256);
        const buf = try self.ctx.allocBuf(total);
        errdefer self.ctx.freeBuf(buf);

        if (rows > 0) {
            var b = self.ctx.batch();
            try b.begin();
            var off: u64 = 0;
            for (self.caches) |vc| {
                if (!vc.is_full) continue;
                const head_stride: u64 = @as(u64, vc.max_kv) * row_bytes;
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(self.kv_slab, vc.k_off + @as(u64, h) * head_stride, buf, off, per_head_bytes);
                    off += per_head_bytes;
                }
                for (0..NUM_KV_HEADS) |h| {
                    b.copyBuf(self.kv_slab, vc.v_off + @as(u64, h) * head_stride, buf, off, per_head_bytes);
                    off += per_head_bytes;
                }
            }
            try b.submitAndWait();
        }
        return .{ .max_pos = rows, .buf = buf };
    }

    pub fn restoreKvBackup(self: *Inkling2Model, backup: *const KvBackup, restore_pos: u32) !void {
        const rows: u32 = @min(restore_pos, backup.max_pos);
        if (rows == 0) return;
        const row_bytes: u64 = HEAD_DIM * 2;
        const copy_head_bytes: u64 = @as(u64, rows) * row_bytes;
        const src_head_stride: u64 = @as(u64, backup.max_pos) * row_bytes;

        var b = self.ctx.batch();
        try b.begin();
        var off: u64 = 0;
        for (self.caches) |vc| {
            if (!vc.is_full) continue;
            const dst_head_stride: u64 = @as(u64, vc.max_kv) * row_bytes;
            for (0..NUM_KV_HEADS) |h| {
                b.copyBuf(backup.buf, off, self.kv_slab, vc.k_off + @as(u64, h) * dst_head_stride, copy_head_bytes);
                off += src_head_stride;
            }
            for (0..NUM_KV_HEADS) |h| {
                b.copyBuf(backup.buf, off, self.kv_slab, vc.v_off + @as(u64, h) * dst_head_stride, copy_head_bytes);
                off += src_head_stride;
            }
        }
        try b.submitAndWait();
    }

    pub fn resetCache(self: *Inkling2Model) void {
        self.ctx.zeroBuf(self.kv_slab, 0, self.kv_slab.size) catch {};
        self.ctx.zeroBuf(self.conv_slab, 0, self.conv_slab.size) catch {};
        self.pos = 0;
    }

    /// Rewinds KV position and all 48x4 convolution states after a speculative `stepBatch` of `S` tokens
    /// when only `keep` (`1 <= keep <= S`) tokens were accepted. O(1) for KV + <0.15 ms copy for convs!
    pub fn rewindTo(self: *Inkling2Model, pos0: u32, S: u32, keep: u32) void {
        self.pos = pos0 + keep;
        if (keep >= S) return;

        const kv_row_bytes: usize = KV_DIM * 4;
        const h_row_bytes: usize = DIM * 4;
        const k_src_shift: usize = @as(usize, keep) * kv_row_bytes;
        const h_src_shift: usize = @as(usize, keep) * h_row_bytes;
        if (self.conv_slab.is_host_visible and self.conv_hist_slab.is_host_visible) {
            const dst_base = self.conv_slab.mapped;
            const src_base = self.conv_hist_slab.mapped;

            for (self.caches) |vc| {
                @memcpy(dst_base[vc.conv_k_off .. vc.conv_k_off + 3 * kv_row_bytes], src_base[vc.hist_k_off + k_src_shift .. vc.hist_k_off + k_src_shift + 3 * kv_row_bytes]);
                @memcpy(dst_base[vc.conv_v_off .. vc.conv_v_off + 3 * kv_row_bytes], src_base[vc.hist_v_off + k_src_shift .. vc.hist_v_off + k_src_shift + 3 * kv_row_bytes]);
                @memcpy(dst_base[vc.conv_attn_off .. vc.conv_attn_off + 3 * h_row_bytes], src_base[vc.hist_attn_off + h_src_shift .. vc.hist_attn_off + h_src_shift + 3 * h_row_bytes]);
                @memcpy(dst_base[vc.conv_mlp_off .. vc.conv_mlp_off + 3 * h_row_bytes], src_base[vc.hist_mlp_off + h_src_shift .. vc.hist_mlp_off + h_src_shift + 3 * h_row_bytes]);
            }
        } else {
            var b = self.ctx.batch();
            b.begin() catch return;
            for (self.caches) |vc| {
                b.copyBuf(self.conv_hist_slab, vc.hist_k_off + k_src_shift, self.conv_slab, vc.conv_k_off, 3 * kv_row_bytes);
                b.copyBuf(self.conv_hist_slab, vc.hist_v_off + k_src_shift, self.conv_slab, vc.conv_v_off, 3 * kv_row_bytes);
                b.copyBuf(self.conv_hist_slab, vc.hist_attn_off + h_src_shift, self.conv_slab, vc.conv_attn_off, 3 * h_row_bytes);
                b.copyBuf(self.conv_hist_slab, vc.hist_mlp_off + h_src_shift, self.conv_slab, vc.conv_mlp_off, 3 * h_row_bytes);
            }
            b.submitAndWait() catch {};
        }
    }

    fn scratchBuf(self: *const Inkling2Model) vk_ctx.GpuBuf {
        return self.vram_scratch orelse self.scratch;
    }

    pub fn tapsAddr(self: *const Inkling2Model) u64 {
        return self.sAddr(self.sl.taps_bf16);
    }

    fn sAddr(self: *const Inkling2Model, off: u64) u64 {
        return self.scratchBuf().addr + off;
    }

    fn recordMsgGate(
        self: *const Inkling2Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        mg: MessageGateWeights,
        h_addr: u64,
        m_addr: u64,
        out_addr: u64,
        S: u32,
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
        b.dispatch(self.pipes.msg_down, &norm_pc, 1, S, 1);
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
        b.dispatch(self.pipes.msg_down, &down_pc, (GATE_RANK + 3) / 4, S, 1);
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
        b.dispatch(self.pipes.msg_apply, &apply_pc, (DIM + 3) / 4, S, 1);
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
        S: u32,
    ) void {
        const s_dim_f32: u64 = @as(u64, S) * DIM * 4;
        const cat_stride: u64 = @as(u64, S) * 2 * DIM * 2;
        const down_stride: u64 = @as(u64, S) * GATE_RANK * 4;
        const m_base = self.sAddr(self.sl.messages);
        const cat0 = self.sAddr(self.sl.msg_cat);
        const dn0 = self.sAddr(self.sl.msg_down);

        const n0 = MsgDownPush{ .h_addr = q_h, .m_addr = m_base + 0 * s_dim_f32, .down_w_addr = 0, .out_addr = cat0 + 0 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        const n1 = MsgDownPush{ .h_addr = k_h, .m_addr = m_base + 1 * s_dim_f32, .down_w_addr = 0, .out_addr = cat0 + 1 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        const n2 = MsgDownPush{ .h_addr = v_h, .m_addr = m_base + 2 * s_dim_f32, .down_w_addr = 0, .out_addr = cat0 + 2 * cat_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 0 };
        b.dispatch(self.pipes.msg_down, &n0, 1, S, 1);
        b.dispatch(self.pipes.msg_down, &n1, 1, S, 1);
        b.dispatch(self.pipes.msg_down, &n2, 1, S, 1);
        b.barrier();

        const d0 = MsgDownPush{ .h_addr = cat0 + 0 * cat_stride, .m_addr = 0, .down_w_addr = q_mg.down_w, .out_addr = dn0 + 0 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        const d1 = MsgDownPush{ .h_addr = cat0 + 1 * cat_stride, .m_addr = 0, .down_w_addr = k_mg.down_w, .out_addr = dn0 + 1 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        const d2 = MsgDownPush{ .h_addr = cat0 + 2 * cat_stride, .m_addr = 0, .down_w_addr = v_mg.down_w, .out_addr = dn0 + 2 * down_stride, .dim = DIM, .rank = GATE_RANK, .eps = RMS_EPS, .phase = 1 };
        b.dispatch(self.pipes.msg_down, &d0, (GATE_RANK + 3) / 4, S, 1);
        b.dispatch(self.pipes.msg_down, &d1, (GATE_RANK + 3) / 4, S, 1);
        b.dispatch(self.pipes.msg_down, &d2, (GATE_RANK + 3) / 4, S, 1);
        b.barrier();

        const a0 = MsgApplyPush{ .h_addr = q_h, .m_addr = m_base + 0 * s_dim_f32, .down_addr = dn0 + 0 * down_stride, .forget_w = q_mg.forget_w, .msg_w = q_mg.msg_w, .out_addr = self.sAddr(self.sl.q_f32), .dim = DIM, .rank = GATE_RANK };
        const a1 = MsgApplyPush{ .h_addr = k_h, .m_addr = m_base + 1 * s_dim_f32, .down_addr = dn0 + 1 * down_stride, .forget_w = k_mg.forget_w, .msg_w = k_mg.msg_w, .out_addr = self.sAddr(self.sl.k_f32), .dim = DIM, .rank = GATE_RANK };
        const a2 = MsgApplyPush{ .h_addr = v_h, .m_addr = m_base + 2 * s_dim_f32, .down_addr = dn0 + 2 * down_stride, .forget_w = v_mg.forget_w, .msg_w = v_mg.msg_w, .out_addr = self.sAddr(self.sl.v_f32), .dim = DIM, .rank = GATE_RANK };
        b.dispatch(self.pipes.msg_apply, &a0, (DIM + 3) / 4, S, 1);
        b.dispatch(self.pipes.msg_apply, &a1, (DIM + 3) / 4, S, 1);
        b.dispatch(self.pipes.msg_apply, &a2, (DIM + 3) / 4, S, 1);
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
        S: u32,
        save_conv_hist: bool,
    ) void {
        const lw = self.layers[layer_idx];
        const vc = self.caches[visit_idx];
        const dim_f32_bytes: u64 = DIM * 4;
        const s_dim_f32: u64 = @as(u64, S) * dim_f32_bytes;
        const qmm_gy: u32 = (S + 7) / 8;

        // 0. If has_messages (loop_pass > 0), compute messages[0..3, S, dim]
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
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &msg_pc, 4, S, 1);
        }

        // 1-3. Fused unweighted_rms_norm + depth_attn + input_layernorm
        var q_x_addr: u64 = undefined;
        var k_x_addr: u64 = undefined;
        var v_x_addr: u64 = undefined;

        const save_nr: u64 = if (lw.is_block_boundary) self.sAddr(self.sl.normed_res) else 0;

        if (lw.attn_query == 0) {
            const nr_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.hidden_f32), .w_addr = 0, .out_addr = self.sAddr(self.sl.normed_res), .dim = DIM, .eps = RMS_EPS, .flags = 3 };
            const ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.hidden_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
            b.dispatch(self.pipes.rms_norm, &nr_pc, S, 1, 1);
            b.dispatch(self.pipes.rms_norm, &ln_pc, S, 1, 1);
            b.barrier();
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = q_x_addr;
            v_x_addr = q_x_addr;
        } else if (!lw.is_full and !has_messages) {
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
                .flags = 1,
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &da_pc, 1, S, 1);
            b.barrier();
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = q_x_addr;
            v_x_addr = q_x_addr;
        } else {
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
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &da_pc, num_q, S, 1);
            b.barrier();

            if (!lw.is_full) {
                const base_h_f32 = self.sAddr(self.sl.attn_in);
                self.recordMsgGateTriplet(b, lw.q_mg, lw.k_mg, lw.v_mg, base_h_f32, base_h_f32, base_h_f32, S);
                const q_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.q_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const k_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.k_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.k_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const v_ln_pc = RmsNormPush{ .x_addr = self.sAddr(self.sl.v_f32), .w_addr = lw.input_ln, .out_addr = self.sAddr(self.sl.v_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                b.dispatch(self.pipes.rms_norm, &q_ln_pc, S, 1, 1);
                b.dispatch(self.pipes.rms_norm, &k_ln_pc, S, 1, 1);
                b.dispatch(self.pipes.rms_norm, &v_ln_pc, S, 1, 1);
                b.barrier();
            } else {
                var q_src = self.sAddr(self.sl.attn_in) + 0 * s_dim_f32;
                var k_src = self.sAddr(self.sl.attn_in) + 1 * s_dim_f32;
                var v_src = self.sAddr(self.sl.attn_in) + 2 * s_dim_f32;
                if (has_messages) {
                    self.recordMsgGateTriplet(b, lw.q_mg, lw.k_mg, lw.v_mg, q_src, k_src, v_src, S);
                    q_src = self.sAddr(self.sl.q_f32);
                    k_src = self.sAddr(self.sl.k_f32);
                    v_src = self.sAddr(self.sl.v_f32);
                }
                const q_ln_pc = RmsNormPush{ .x_addr = q_src, .w_addr = lw.q_ln, .out_addr = self.sAddr(self.sl.q_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const k_ln_pc = RmsNormPush{ .x_addr = k_src, .w_addr = lw.k_ln, .out_addr = self.sAddr(self.sl.k_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                const v_ln_pc = RmsNormPush{ .x_addr = v_src, .w_addr = lw.v_ln, .out_addr = self.sAddr(self.sl.v_in_bf16), .dim = DIM, .eps = RMS_EPS, .flags = 1 };
                b.dispatch(self.pipes.rms_norm, &q_ln_pc, S, 1, 1);
                b.dispatch(self.pipes.rms_norm, &k_ln_pc, S, 1, 1);
                b.dispatch(self.pipes.rms_norm, &v_ln_pc, S, 1, 1);
                b.barrier();
            }
            q_x_addr = self.sAddr(self.sl.q_in_bf16);
            k_x_addr = self.sAddr(self.sl.k_in_bf16);
            v_x_addr = self.sAddr(self.sl.v_in_bf16);
        }

        // 4. Launch Q, K, V, R, Gate, Sink (+ dynamic conv weight_projs for FullAttention) CONCURRENTLY (weight-reusing S-tile)!
        const q_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.q_proj.w, .s_addr = lw.q_proj.s, .b_addr = lw.q_proj.b, .y_addr = self.sAddr(self.sl.q_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64, .S = S };
        const k_pc = QmmAffine4Push{ .x_addr = k_x_addr, .w_addr = lw.k_proj.w, .s_addr = lw.k_proj.s, .b_addr = lw.k_proj.b, .y_addr = self.sAddr(self.sl.k_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64, .S = S };
        const v_pc = QmmAffine4Push{ .x_addr = v_x_addr, .w_addr = lw.v_proj.w, .s_addr = lw.v_proj.s, .b_addr = lw.v_proj.b, .y_addr = self.sAddr(self.sl.v_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64, .S = S };
        const r_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.r_proj.w, .s_addr = lw.r_proj.s, .b_addr = lw.r_proj.b, .y_addr = self.sAddr(self.sl.r_proj_out), .M = R_DIM, .K = DIM, .group_size = 64, .S = S };
        const g_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.gate_proj.w, .s_addr = lw.gate_proj.s, .b_addr = lw.gate_proj.b, .y_addr = self.sAddr(self.sl.gate_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64, .S = S };
        const s_pc = QmmAffine4Push{ .x_addr = q_x_addr, .w_addr = lw.sink_proj.w, .s_addr = lw.sink_proj.s, .b_addr = lw.sink_proj.b, .y_addr = self.sAddr(self.sl.sink_proj_out), .M = NUM_HEADS, .K = DIM, .group_size = 64, .S = S };
        const qmm_pipe = if (S <= 1) self.pipes.qmm_affine4 else self.pipes.qmm_affine4_s8;
        const rpw: u32 = if (self.pipes.use_simd16) 8 else 4;
        b.dispatch(qmm_pipe, &q_pc, (Q_DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.dispatch(qmm_pipe, &k_pc, (KV_DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.dispatch(qmm_pipe, &v_pc, (KV_DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.dispatch(qmm_pipe, &r_pc, (R_DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.dispatch(qmm_pipe, &g_pc, (Q_DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.dispatch(qmm_pipe, &s_pc, (NUM_HEADS + rpw - 1) / rpw, qmm_gy, 1);

        if (lw.is_full) {
            const kd_pc = QmmAffine4Push{ .x_addr = k_x_addr, .w_addr = lw.k_sconv_proj.w, .s_addr = lw.k_sconv_proj.s, .b_addr = lw.k_sconv_proj.b, .y_addr = self.sAddr(self.sl.k_dyn_w), .M = 32, .K = DIM, .group_size = 64, .S = S };
            const vd_pc = QmmAffine4Push{ .x_addr = v_x_addr, .w_addr = lw.v_sconv_proj.w, .s_addr = lw.v_sconv_proj.s, .b_addr = lw.v_sconv_proj.b, .y_addr = self.sAddr(self.sl.v_dyn_w), .M = 32, .K = DIM, .group_size = 64, .S = S };
            b.dispatch(qmm_pipe, &kd_pc, (32 + rpw - 1) / rpw, qmm_gy, 1);
            b.dispatch(qmm_pipe, &vd_pc, (32 + rpw - 1) / rpw, qmm_gy, 1);
        }
        b.barrier();

        // 5. K & V short convolutions (concurrently, saving rollback history if requested!)
        const ks_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.k_proj_out),
            .state_addr = vc.conv_k,
            .w_addr = lw.k_sconv_w,
            .dyn_w_addr = if (lw.is_full) self.sAddr(self.sl.k_dyn_w) else 0,
            .add_res_addr = 0,
            .out_bf16 = self.sAddr(self.sl.k_conv_out),
            .out_f32 = 0,
            .hist_addr = if (save_conv_hist) vc.hist_k else 0,
            .C = KV_DIM,
            .num_heads = NUM_KV_HEADS,
            .mode = if (lw.is_full) 1 else 0,
            .S = S,
        };
        const vs_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.v_proj_out),
            .state_addr = vc.conv_v,
            .w_addr = lw.v_sconv_w,
            .dyn_w_addr = if (lw.is_full) self.sAddr(self.sl.v_dyn_w) else 0,
            .add_res_addr = 0,
            .out_bf16 = self.sAddr(self.sl.v_conv_out),
            .out_f32 = 0,
            .hist_addr = if (save_conv_hist) vc.hist_v else 0,
            .C = KV_DIM,
            .num_heads = NUM_KV_HEADS,
            .mode = if (lw.is_full) 1 else 0,
            .S = S,
        };
        b.dispatch(self.pipes.sconv, &ks_pc, (KV_DIM + 255) / 256, 1, 1);
        b.dispatch(self.pipes.sconv, &vs_pc, (KV_DIM + 255) / 256, 1, 1);
        b.barrier();

        // 6. Fused Q/K/V/R L2Clip + V RMSNorm + Tau + KV Cache Write
        const window: u32 = if (lw.is_full) 0 else SLIDING_WINDOW;
        const ring_size: u32 = if (lw.is_full) 0 else SLIDING_RING;
        const qkvr_pc = QkvrKvPush{
            .q_addr = self.sAddr(self.sl.q_proj_out),
            .q_scale_addr = lw.q_l2_scale,
            .k_in_addr = self.sAddr(self.sl.k_conv_out),
            .v_in_addr = self.sAddr(self.sl.v_conv_out),
            .r_addr = self.sAddr(self.sl.r_proj_out),
            .r_scale_addr = lw.rel_l2_scale,
            .k_cache_addr = vc.k_addr,
            .v_cache_addr = vc.v_addr,
            .pos0 = self.pos,
            .ring_size = ring_size,
            .kv_stride = vc.kv_stride,
            .is_full = if (lw.is_full) 1 else 0,
            .eps = RMS_EPS,
        };
        b.dispatch(self.pipes.qkvr_kv, &qkvr_pc, 64, S, 1);
        b.barrier();

        // 7. Fused Relative Attention + Sinks + Sigmoid Gate (causal for all S tokens!)
        const attn_pc = RelAttnPush{
            .q_addr = self.sAddr(self.sl.q_proj_out),
            .r_addr = self.sAddr(self.sl.r_proj_out),
            .rel_proj_addr = lw.rel_logits_proj,
            .k_cache_addr = vc.k_addr,
            .v_cache_addr = vc.v_addr,
            .sink_addr = self.sAddr(self.sl.sink_proj_out),
            .gate_addr = self.sAddr(self.sl.gate_proj_out),
            .out_addr = self.sAddr(self.sl.attn_out),
            .pos0 = self.pos,
            .window = window,
            .ring_size = ring_size,
            .rel_extent = REL_EXTENT,
            .kv_stride = vc.kv_stride,
            .scale = 1.0 / @sqrt(@as(f32, HEAD_DIM)),
        };
        b.dispatch(self.pipes.rel_attn, &attn_pc, NUM_HEADS, S, 1);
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
            .S = S,
        };
        b.dispatch(qmm_pipe, &o_pc, (DIM + rpw - 1) / rpw, qmm_gy, 1);
        b.barrier();

        // 9. post_attention_convolution + block boundary / residual update
        if (lw.is_block_boundary) {
            const sbuf = self.scratchBuf();
            b.barrierComputeToTransfer();
            b.copyBuf(
                sbuf,
                self.sl.normed_res,
                sbuf,
                self.sl.block_states + @as(u64, num_blocks.*) * s_dim_f32,
                s_dim_f32,
            );
            b.barrierTransferToCompute();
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
            .hist_addr = if (save_conv_hist) vc.hist_attn else 0,
            .C = DIM,
            .num_heads = 0,
            .mode = 0,
            .S = S,
        };
        b.dispatch(self.pipes.sconv, &pa_pc, (DIM + 255) / 256, 1, 1);
        b.barrier();

        // 10. Fused unweighted_rms_norm + mlp_input (+ post_attention_layernorm when !has_messages)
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
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &mlp_da_pc, 1, S, 1);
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
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &mlp_da_pc, 1, S, 1);
            b.barrier();
            self.recordMsgGate(b, lw.mlp_mg, self.sAddr(self.sl.mlp_in_f32), self.sAddr(self.sl.messages) + 3 * s_dim_f32, self.sAddr(self.sl.mlp_mg_out), S);
            const pa_ln_pc = RmsNormPush{
                .x_addr = self.sAddr(self.sl.mlp_mg_out),
                .w_addr = lw.post_attn_ln,
                .out_addr = self.sAddr(self.sl.mlp_x_bf16),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 1,
            };
            b.dispatch(self.pipes.rms_norm, &pa_ln_pc, S, 1, 1);
            b.barrier();
        }

        // 11. 3-Launch Fused MoE
        const c_hits: u64 = if (self.hot_cache) |*hc| hc.hitsAddr(layer_idx) else 0;
        const c_slots: u64 = if (self.hot_cache) |*hc| hc.slotsAddr(layer_idx) else 0;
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
            .hits_addr = 0,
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
            .hits_addr = c_hits,
        };
        b.dispatch(self.pipes.moe_router, &router_p0, (NUM_EXPERTS + 3) / 4, S, 1);
        b.barrier();
        b.dispatch(self.pipes.moe_router, &router_p1, 1, S, 1);
        b.barrier();

        const moe_mode: u32 = if (lw.is_mxfp8) 1 else 0;
        if (S > 1) {
            // MXFP8 reduces across 32 lanes. Only the NVFP4 path can use SIMD16.
            const grp_pc = MoeGroupPush{
                .idx_addr = self.sAddr(self.sl.top8_idx),
                .tiles_addr = self.sAddr(self.sl.moe_tiles),
                .sorted_sk_addr = self.sAddr(self.sl.moe_sorted_sk),
                .count_addr = self.sAddr(self.sl.moe_tile_cnt),
                .total_slots = S * TOP_K,
                .num_experts = NUM_EXPERTS,
            };
            b.dispatch(self.pipes.moe_group, &grp_pc, 1, 1, 1);
            b.barrier();

            const max_active: u32 = @min(S * TOP_K, NUM_EXPERTS);
            const gu_b = MoeBatchedPush{
                .x_addr = self.sAddr(self.sl.mlp_x_bf16),
                .w_addr = lw.gate_up_w,
                .s_addr = lw.gate_up_s,
                .gs_addr = lw.gate_up_gs,
                .tiles_addr = self.sAddr(self.sl.moe_tiles),
                .sorted_sk_addr = self.sAddr(self.sl.moe_sorted_sk),
                .count_addr = self.sAddr(self.sl.moe_tile_cnt),
                .out_addr = self.sAddr(self.sl.moe_mid),
                .dim_out = INTERMEDIATE,
                .K = DIM,
                .cache_slot_addr = c_slots,
                .mode = moe_mode,
            };
            const gu_gx: u32 = if (lw.is_mxfp8) (INTERMEDIATE + 7) / 8 else (2 * INTERMEDIATE + 31) / 32;
            const gu_pipe = if (!lw.is_mxfp8) (self.pipes.moe_gate_up_batched_nvfp4 orelse self.pipes.moe_gate_up_batched) else self.pipes.moe_gate_up_batched;
            b.dispatch(gu_pipe, &gu_b, gu_gx, max_active, 1);
            b.barrier();

            const dn_b = MoeBatchedPush{
                .x_addr = self.sAddr(self.sl.moe_mid),
                .w_addr = lw.down_w,
                .s_addr = lw.down_s,
                .gs_addr = lw.down_gs,
                .tiles_addr = self.sAddr(self.sl.moe_tiles),
                .sorted_sk_addr = self.sAddr(self.sl.moe_sorted_sk),
                .count_addr = self.sAddr(self.sl.moe_tile_cnt),
                .out_addr = self.sAddr(self.sl.moe_down_tmp),
                .dim_out = DIM,
                .K = INTERMEDIATE,
                .cache_slot_addr = c_slots,
                .mode = moe_mode,
            };
            const dn_gx: u32 = if (lw.is_mxfp8) (DIM + 7) / 8 else (DIM + 31) / 32;
            const dn_pipe = if (!lw.is_mxfp8) (self.pipes.moe_down_batched_nvfp4 orelse self.pipes.moe_down_batched) else self.pipes.moe_down_batched;
            b.dispatch(dn_pipe, &dn_b, dn_gx, max_active, 1);
            b.barrier();
        } else {
            const gu_pc = MoeGateUpPush{
                .x_addr = self.sAddr(self.sl.mlp_x_bf16),
                .w_addr = lw.gate_up_w,
                .s_addr = lw.gate_up_s,
                .gs_addr = lw.gate_up_gs,
                .idx_addr = self.sAddr(self.sl.top8_idx),
                .out_addr = self.sAddr(self.sl.moe_mid),
                .H = INTERMEDIATE,
                .K = DIM,
                .top_k = TOP_K,
                .mode = moe_mode,
                .cache_slot_addr = c_slots,
            };
            const gu_gx: u32 = if (lw.is_mxfp8) (INTERMEDIATE + 7) / 8 else (2 * INTERMEDIATE + 31) / 32;
            const gu_pipe = if (!lw.is_mxfp8) (self.pipes.moe_gate_up_nvfp4 orelse self.pipes.moe_gate_up) else self.pipes.moe_gate_up;
            b.dispatch(gu_pipe, &gu_pc, gu_gx, TOP_K, S);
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
                .cache_slot_addr = c_slots,
            };
            const dn_gx: u32 = if (lw.is_mxfp8) (DIM + 7) / 8 else (DIM + 31) / 32;
            const dn_pipe = if (!lw.is_mxfp8) (self.pipes.moe_down_combine_nvfp4 orelse self.pipes.moe_down_combine) else self.pipes.moe_down_combine;
            b.dispatch(dn_pipe, &dn_pc, dn_gx, TOP_K, S);
            b.barrier();
        }

        // 12. Fused MoE weighted combine + post_mlp_convolution + residual add
        const pm_pc = SconvPush{
            .x_addr = self.sAddr(self.sl.moe_down_tmp),
            .state_addr = vc.conv_mlp,
            .w_addr = lw.post_mlp_conv_w,
            .dyn_w_addr = self.sAddr(self.sl.top8_w),
            .add_res_addr = self.sAddr(self.sl.residual_f32),
            .out_bf16 = self.sAddr(self.sl.hidden_bf16),
            .out_f32 = self.sAddr(self.sl.hidden_f32),
            .hist_addr = if (save_conv_hist) vc.hist_mlp else 0,
            .C = DIM,
            .num_heads = TOP_K,
            .mode = 2,
            .S = S,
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

    pub const BatchResult = struct {
        next_toks: [MAX_LOGITS_BATCH]u32,
        max_logits: [MAX_LOGITS_BATCH]f32,
        count: u32,
        dispatches: u32,
        barriers: u32,
    };

    /// Executes S = 1..MAX_BATCH tokens through all 48 Inkling 2 Mini visits in ONE Vulkan submit!
    /// When `capture_taps` is true, populates `taps_bf16[4, S, DIM]` (visits 5, 23, 41 + final_norm_bf16).
    /// When `save_conv_hist` is true, records `[3+S, C]` conv histories for exact `rewindTo(pos0, S, keep)`!
    pub fn stepBatch(
        self: *Inkling2Model,
        tokens: []const u32,
        compute_logits: bool,
        write_logits_f32: bool,
        capture_taps: bool,
        save_conv_hist: bool,
    ) !BatchResult {
        return self.stepBatchEx(tokens, compute_logits, write_logits_f32, capture_taps, save_conv_hist, 0.0);
    }

    /// Extended stepBatch supporting GPU-side top-K candidate compaction (`cand_window > 0.0`)
    /// so non-penalty sampling transfers ~8 KiB of candidates instead of 3-6 MiB of F32 logits!
    pub fn stepBatchEx(
        self: *Inkling2Model,
        tokens: []const u32,
        compute_logits: bool,
        write_logits_f32: bool,
        capture_taps: bool,
        save_conv_hist: bool,
        cand_window: f32,
    ) !BatchResult {
        std.debug.assert(tokens.len >= 1 and tokens.len <= MAX_BATCH);
        if (compute_logits or save_conv_hist) std.debug.assert(tokens.len <= MAX_LOGITS_BATCH);
        const S: u32 = @intCast(tokens.len);

        // Write token IDs into host staging scratch
        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (tokens, 0..) |t, idx| tok_dst[idx] = t;

        var b = self.ctx.batch();
        try b.begin();

        const sbuf = self.scratchBuf();
        if (self.vram_scratch != null) {
            b.copyBuf(self.scratch, self.sl.tok_ids, sbuf, self.sl.tok_ids, @as(u64, S) * 4);
            b.barrierTransferToCompute();
        }

        const s_dim_f32: u64 = @as(u64, S) * DIM * 4;
        const s_dim_bf16: u64 = @as(u64, S) * DIM * 2;
        const qmm_gy: u32 = (S + 7) / 8;

        // 1. Embed + embed_norm -> hidden_bf16, hidden_f32
        const emb_pc = EmbedAffine4Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .norm_w_addr = self.embed_norm,
            .out_bf16 = self.sAddr(self.sl.hidden_bf16),
            .out_f32 = self.sAddr(self.sl.hidden_f32),
            .tok_ids_addr = self.sAddr(self.sl.tok_ids),
            .tok_id = tokens[0],
            .dim = DIM,
            .group_size = 64,
            .eps = RMS_EPS,
        };
        b.dispatch(self.pipes.embed_affine4, &emb_pc, S, 1, 1);
        b.barrier();

        var num_blocks: u32 = 0;
        var visit: usize = 0;

        // 2. Prelude: layers 0..5
        for (0..CORE_START) |l| {
            if (capture_taps and visit == 5) {
                b.barrierComputeToTransfer();
                b.copyBuf(sbuf, self.sl.hidden_bf16, sbuf, self.sl.taps_bf16 + 0 * s_dim_bf16, s_dim_bf16);
                b.barrierTransferToCompute();
            }
            self.recordLayer(&b, l, visit, &num_blocks, false, 0, S, save_conv_hist);
            visit += 1;
        }
        const prelude_blocks = num_blocks;
        b.barrierComputeToTransfer();
        b.copyBuf(sbuf, self.sl.hidden_f32, sbuf, self.sl.prelude_f32, s_dim_f32);
        b.barrierTransferToCompute();

        // 3. Looped Core: 3 passes over layers 6..17
        for (0..NUM_PASSES) |pass| {
            const has_msg = (pass > 0);
            if (has_msg) {
                b.barrierComputeToTransfer();
                b.copyBuf(
                    sbuf,
                    self.sl.block_states + @as(u64, prelude_blocks + 1) * s_dim_f32,
                    sbuf,
                    self.sl.bank_block,
                    s_dim_f32,
                );
                const bp_pc = RmsNormPush{
                    .x_addr = self.sAddr(self.sl.hidden_f32),
                    .w_addr = 0,
                    .out_addr = self.sAddr(self.sl.bank_partial),
                    .dim = DIM,
                    .eps = RMS_EPS,
                    .flags = 3,
                };
                b.dispatch(self.pipes.rms_norm, &bp_pc, S, 1, 1);
                b.barrier();
                b.barrierComputeToTransfer();
                b.copyBuf(sbuf, self.sl.prelude_f32, sbuf, self.sl.hidden_f32, s_dim_f32);
                b.barrierTransferToCompute();
                num_blocks = prelude_blocks;
            }
            for (CORE_START..CORE_END, 0..) |l, rel_i| {
                if (capture_taps and visit == 23) {
                    b.barrierComputeToTransfer();
                    b.copyBuf(sbuf, self.sl.hidden_bf16, sbuf, self.sl.taps_bf16 + 1 * s_dim_bf16, s_dim_bf16);
                    b.barrierTransferToCompute();
                } else if (capture_taps and visit == 41) {
                    b.barrierComputeToTransfer();
                    b.copyBuf(sbuf, self.sl.hidden_bf16, sbuf, self.sl.taps_bf16 + 2 * s_dim_bf16, s_dim_bf16);
                    b.barrierTransferToCompute();
                }
                self.recordLayer(&b, l, visit, &num_blocks, has_msg, rel_i, S, save_conv_hist);
                visit += 1;
            }
        }

        // 4. Postlude: layers 18..23
        for (CORE_END..NUM_LAYERS) |l| {
            self.recordLayer(&b, l, visit, &num_blocks, false, 0, S, save_conv_hist);
            visit += 1;
        }

        if (compute_logits or capture_taps) {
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
                .S = S,
            };
            b.dispatch(self.pipes.depth_attn, &fin_da_pc, 1, S, 1);
            b.barrier();

            if (capture_taps) {
                b.barrierComputeToTransfer();
                b.copyBuf(sbuf, self.sl.final_norm_bf16, sbuf, self.sl.taps_bf16 + 3 * s_dim_bf16, s_dim_bf16);
                b.barrierTransferToCompute();
            }

            if (compute_logits) {
                const lm_pc = QmmAffine4Push{
                    .x_addr = self.sAddr(self.sl.final_norm_bf16),
                    .w_addr = self.lm_head.w,
                    .s_addr = self.lm_head.s,
                    .b_addr = self.lm_head.b,
                    .y_addr = self.sAddr(self.sl.logits_bf16),
                    .M = VOCAB_UNPADDED,
                    .K = DIM,
                    .group_size = 64,
                    .S = S,
                };
                const qmm_lm_pipe = if (S <= 1) self.pipes.qmm_affine4 else self.pipes.qmm_affine4_s8;
                const lm_rpw: u32 = if (self.pipes.use_simd16) 8 else 4;
                b.dispatch(qmm_lm_pipe, &lm_pc, (VOCAB_UNPADDED + lm_rpw - 1) / lm_rpw, qmm_gy, 1);
                b.barrier();

                const use_cands = (cand_window > 0.0);
                const arg_pc = ArgmaxSoftcapPush{
                    .logits_bf16 = self.sAddr(self.sl.logits_bf16),
                    .logits_f32 = if (write_logits_f32) self.sAddr(self.sl.logits_f32) else 0,
                    .out_tok_addr = self.sAddr(self.sl.out_tok),
                    .out_val_addr = self.sAddr(self.sl.out_val),
                    .cand_ids_addr = if (use_cands) self.sAddr(self.sl.cand_ids) else 0,
                    .cand_vals_addr = if (use_cands) self.sAddr(self.sl.cand_vals) else 0,
                    .cand_cnt_addr = if (use_cands) self.sAddr(self.sl.cand_cnt) else 0,
                    .vocab_size = VOCAB_UNPADDED,
                    .softcap = 30.0,
                    .cand_window = cand_window,
                    .cand_cap = CAND_CAP,
                };
                b.dispatch(self.pipes.argmax_softcap, &arg_pc, S, 1, 1);
                if (self.vram_scratch != null) {
                    b.barrierComputeToTransfer();
                    b.copyBuf(sbuf, self.sl.out_tok, self.scratch, self.sl.out_tok, @as(u64, S) * 4);
                    b.copyBuf(sbuf, self.sl.out_val, self.scratch, self.sl.out_val, @as(u64, S) * 4);
                    if (use_cands) {
                        b.copyBuf(sbuf, self.sl.cand_ids, self.scratch, self.sl.cand_ids, @as(u64, S) * CAND_CAP * 4);
                        b.copyBuf(sbuf, self.sl.cand_vals, self.scratch, self.sl.cand_vals, @as(u64, S) * CAND_CAP * 4);
                        b.copyBuf(sbuf, self.sl.cand_cnt, self.scratch, self.sl.cand_cnt, @as(u64, S) * 4);
                    }
                    if (write_logits_f32) {
                        b.copyBuf(sbuf, self.sl.logits_f32, self.scratch, self.sl.logits_f32, @as(u64, S) * @as(u64, VOCAB_UNPADDED) * 4);
                    }
                }
            }
        }

        try b.submitAndWait();
        self.pos += S;

        var res: BatchResult = .{
            .next_toks = [_]u32{0} ** MAX_LOGITS_BATCH,
            .max_logits = [_]f32{0.0} ** MAX_LOGITS_BATCH,
            .count = S,
            .dispatches = b.dispatches,
            .barriers = b.barriers,
        };
        if (compute_logits) {
            const tok_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_tok))));
            const val_ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_val))));
            for (0..S) |i| {
                res.next_toks[i] = tok_ptr[i];
                res.max_logits[i] = val_ptr[i];
            }
        }
        return res;
    }

    /// Executes ONE single token forward pass (delegates cleanly to stepBatch with S=1).
    pub fn step(self: *Inkling2Model, tok_id: u32, compute_logits: bool, write_logits_f32: bool) !StepResult {
        const toks = [_]u32{tok_id};
        const r = try self.stepBatch(&toks, compute_logits, write_logits_f32, false, false);
        return .{
            .next_tok = r.next_toks[0],
            .max_logit = r.max_logits[0],
            .dispatches = r.dispatches,
            .barriers = r.barriers,
        };
    }

    pub fn logitsF32Slice(self: *const Inkling2Model) []const f32 {
        return self.logitsF32Row(0);
    }

    pub fn logitsF32Row(self: *const Inkling2Model, row: usize) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.logits_f32))));
        const base = row * VOCAB_UNPADDED;
        return ptr[base .. base + VOCAB_UNPADDED];
    }

    pub fn candCount(self: *const Inkling2Model, row: usize) u32 {
        const ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_cnt))));
        return ptr[row];
    }

    pub fn candIdsRow(self: *const Inkling2Model, row: usize) []const u32 {
        const cnt: usize = @min(self.candCount(row), CAND_CAP);
        const ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_ids))));
        const base = row * CAND_CAP;
        return ptr[base .. base + cnt];
    }

    pub fn candValsRow(self: *const Inkling2Model, row: usize) []const f32 {
        const cnt: usize = @min(self.candCount(row), CAND_CAP);
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_vals))));
        const base = row * CAND_CAP;
        return ptr[base .. base + cnt];
    }

    pub fn vramAllocatedBytes(self: *const Inkling2Model) u64 {
        var total: u64 = self.store.vram_alloc_bytes;
        if (self.vram_scratch) |vs| total += vs.size;
        if (!self.kv_slab.is_host_visible) total += self.kv_slab.size;
        if (!self.conv_slab.is_host_visible) total += self.conv_slab.size;
        if (!self.conv_hist_slab.is_host_visible) total += self.conv_hist_slab.size;
        if (!self.rel_proj_slab.is_host_visible) total += self.rel_proj_slab.size;
        if (self.hot_cache) |*hc| total += hc.total_vram_bytes;
        return total;
    }

    pub fn profileComponents(self: *Inkling2Model) !void {
        const c_time = @cImport(@cInclude("time.h"));
        const nowNs = struct {
            fn f() u64 {
                var ts: c_time.struct_timespec = undefined;
                _ = c_time.clock_gettime(c_time.CLOCK_MONOTONIC, &ts);
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
        }.f;

        _ = try self.step(200001, true, false);
        _ = try self.step(200008, true, false);

        // Measure S=1 vs S=8 full forward pass latency AND per-component breakdown!
        const s8_toks = [_]u32{ 200001, 200008, 100, 200, 300, 400, 500, 600 };
        const iters: usize = 6;
        for ([_]u32{ 1, 4, 8 }) |batch_s| {
            self.resetCache();
            _ = try self.stepBatch(s8_toks[0..batch_s], true, false, false, false);
            const t0 = nowNs();
            for (0..iters) |_| {
                self.pos = 16;
                _ = try self.stepBatch(s8_toks[0..batch_s], true, false, false, false);
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] Inkling2 full 48-visit S={d}: {d:6.2} ms ({d:.2} ms/tok)\n", .{
                batch_s,
                ms,
                ms / @as(f64, @floatFromInt(batch_s)),
            });
        }
        // Per-component breakdown for S=1 and S=8
        for ([_]u32{ 1, 8 }) |bs| {
            const qmm_pipe = if (bs <= 1) self.pipes.qmm_affine4 else self.pipes.qmm_affine4_s8;
            const rpw: u32 = if (self.pipes.use_simd16) 8 else 4;
            const gy: u32 = (bs + 7) / 8;
            {
                const t0 = nowNs();
                for (0..iters) |_| {
                    var b = self.ctx.batch();
                    try b.begin();
                    for (0..NUM_VISITS) |v| {
                        const lw = self.layers[v % NUM_LAYERS];
                        const q_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.q_proj.w, .s_addr = lw.q_proj.s, .b_addr = lw.q_proj.b, .y_addr = self.sAddr(self.sl.q_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64, .S = bs };
                        const k_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.k_proj.w, .s_addr = lw.k_proj.s, .b_addr = lw.k_proj.b, .y_addr = self.sAddr(self.sl.k_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64, .S = bs };
                        const v_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.v_proj.w, .s_addr = lw.v_proj.s, .b_addr = lw.v_proj.b, .y_addr = self.sAddr(self.sl.v_proj_out), .M = KV_DIM, .K = DIM, .group_size = 64, .S = bs };
                        const r_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.r_proj.w, .s_addr = lw.r_proj.s, .b_addr = lw.r_proj.b, .y_addr = self.sAddr(self.sl.r_proj_out), .M = R_DIM, .K = DIM, .group_size = 64, .S = bs };
                        const g_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.gate_proj.w, .s_addr = lw.gate_proj.s, .b_addr = lw.gate_proj.b, .y_addr = self.sAddr(self.sl.gate_proj_out), .M = Q_DIM, .K = DIM, .group_size = 64, .S = bs };
                        const s_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.q_in_bf16), .w_addr = lw.sink_proj.w, .s_addr = lw.sink_proj.s, .b_addr = lw.sink_proj.b, .y_addr = self.sAddr(self.sl.sink_proj_out), .M = NUM_HEADS, .K = DIM, .group_size = 64, .S = bs };
                        const o_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.attn_out), .w_addr = lw.o_proj.w, .s_addr = lw.o_proj.s, .b_addr = lw.o_proj.b, .y_addr = self.sAddr(self.sl.o_proj_out), .M = DIM, .K = Q_DIM, .group_size = 64, .S = bs };
                        b.dispatch(qmm_pipe, &q_pc, (Q_DIM + rpw - 1) / rpw, gy, 1);
                        b.dispatch(qmm_pipe, &k_pc, (KV_DIM + rpw - 1) / rpw, gy, 1);
                        b.dispatch(qmm_pipe, &v_pc, (KV_DIM + rpw - 1) / rpw, gy, 1);
                        b.dispatch(qmm_pipe, &r_pc, (R_DIM + rpw - 1) / rpw, gy, 1);
                        b.dispatch(qmm_pipe, &g_pc, (Q_DIM + rpw - 1) / rpw, gy, 1);
                        b.dispatch(qmm_pipe, &s_pc, (NUM_HEADS + rpw - 1) / rpw, gy, 1);
                        b.barrier();
                        b.dispatch(qmm_pipe, &o_pc, (DIM + rpw - 1) / rpw, gy, 1);
                        b.barrier();
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("  [prof S={d}] 48x QKVRSG + O_proj : {d:6.2} ms\n", .{ bs, ms });
            }
            {
                const t0 = nowNs();
                for (0..iters) |_| {
                    var b = self.ctx.batch();
                    try b.begin();
                    for (0..NUM_VISITS) |v| {
                        const lw = self.layers[v % NUM_LAYERS];
                        const mode: u32 = if (lw.is_mxfp8) 1 else 0;
                        const gu_pc = MoeGateUpPush{ .x_addr = self.sAddr(self.sl.mlp_x_bf16), .w_addr = lw.gate_up_w, .s_addr = lw.gate_up_s, .gs_addr = lw.gate_up_gs, .idx_addr = self.sAddr(self.sl.top8_idx), .out_addr = self.sAddr(self.sl.moe_mid), .H = INTERMEDIATE, .K = DIM, .top_k = TOP_K, .mode = mode };
                        const dn_pc = MoeDownCombinePush{ .mid_addr = self.sAddr(self.sl.moe_mid), .w_addr = lw.down_w, .s_addr = lw.down_s, .gs_addr = lw.down_gs, .idx_addr = self.sAddr(self.sl.top8_idx), .rw_addr = self.sAddr(self.sl.top8_w), .out_addr = self.sAddr(self.sl.moe_down_tmp), .M = DIM, .K = INTERMEDIATE, .top_k = TOP_K, .mode = mode };
                        const gu_gx: u32 = if (lw.is_mxfp8) (INTERMEDIATE + 7) / 8 else (2 * INTERMEDIATE + 31) / 32;
                        const dn_gx: u32 = if (lw.is_mxfp8) (DIM + 7) / 8 else (DIM + 31) / 32;
                        const gu_p = if (!lw.is_mxfp8) (self.pipes.moe_gate_up_nvfp4 orelse self.pipes.moe_gate_up) else self.pipes.moe_gate_up;
                        const dn_p = if (!lw.is_mxfp8) (self.pipes.moe_down_combine_nvfp4 orelse self.pipes.moe_down_combine) else self.pipes.moe_down_combine;
                        b.dispatch(gu_p, &gu_pc, gu_gx, TOP_K, bs);
                        b.barrier();
                        b.dispatch(dn_p, &dn_pc, dn_gx, TOP_K, bs);
                        b.barrier();
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("  [prof S={d}] 48x MoE (gu+down)   : {d:6.2} ms\n", .{ bs, ms });
            }
            {
                const t0 = nowNs();
                for (0..iters) |_| {
                    var b = self.ctx.batch();
                    try b.begin();
                    const lm_pc = QmmAffine4Push{ .x_addr = self.sAddr(self.sl.final_norm_bf16), .w_addr = self.lm_head.w, .s_addr = self.lm_head.s, .b_addr = self.lm_head.b, .y_addr = self.sAddr(self.sl.logits_bf16), .M = VOCAB_UNPADDED, .K = DIM, .group_size = 64, .S = bs };
                    const arg_pc = ArgmaxSoftcapPush{ .logits_bf16 = self.sAddr(self.sl.logits_bf16), .logits_f32 = 0, .out_tok_addr = self.sAddr(self.sl.out_tok), .out_val_addr = self.sAddr(self.sl.out_val), .vocab_size = VOCAB_UNPADDED, .softcap = 30.0 };
                    b.dispatch(qmm_pipe, &lm_pc, (VOCAB_UNPADDED + rpw - 1) / rpw, gy, 1);
                    b.barrier();
                    b.dispatch(self.pipes.argmax_softcap, &arg_pc, bs, 1, 1);
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("  [prof S={d}] 1x LM Head + Argmax : {d:6.2} ms\n", .{ bs, ms });
            }
            {
                const t0 = nowNs();
                for (0..iters) |_| {
                    var b = self.ctx.batch();
                    try b.begin();
                    for (0..24) |v| {
                        const lw = self.layers[CORE_START + (v % 12)];
                        self.recordMsgGateTriplet(&b, lw.q_mg, lw.k_mg, lw.v_mg, self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.hidden_f32), bs);
                        self.recordMsgGate(&b, lw.mlp_mg, self.sAddr(self.sl.hidden_f32), self.sAddr(self.sl.messages), self.sAddr(self.sl.mlp_mg_out), bs);
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("  [prof S={d}] 96x MessageGate     : {d:6.2} ms\n", .{ bs, ms });
            }
        }
    }
};
