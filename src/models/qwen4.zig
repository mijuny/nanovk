const std = @import("std");
const vk_ctx = @import("../backend/vk_ctx.zig");
const qwen4_ane = @import("qwen4_ane.zig");
const weights = @import("../weights.zig");
const safetensors = @import("../safetensors.zig");
const c_posix = @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/mman.h");
    @cInclude("sys/stat.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

const spv_qmm_affine8 align(4) = @embedFile("spv_qmm_affine8").*;
const spv_qmm_affine8_d align(4) = @embedFile("spv_qmm_affine8_d").*;
const spv_qmm_affine8_s2 align(4) = @embedFile("spv_qmm_affine8_s2").*;
const spv_qmm_affine8_s2_d align(4) = @embedFile("spv_qmm_affine8_s2_d").*;
const spv_qmm_affine8_s3 align(4) = @embedFile("spv_qmm_affine8_s3").*;
const spv_qmm_affine8_s8 align(4) = @embedFile("spv_qmm_affine8_s8").*;
const spv_qmm_affine8_gemm align(4) = @embedFile("spv_qmm_affine8_gemm").*;
const spv_qmm_affine8_gemm_p align(4) = @embedFile("spv_qmm_affine8_gemm_p").*;
const spv_qmm_affine8_gemm_xmx align(4) = @embedFile("spv_qmm_affine8_gemm_xmx").*;
const spv_qmm_affine8_gemm_alu align(4) = @embedFile("spv_qmm_affine8_gemm_alu").*;
const spv_qmm_affine6 align(4) = @embedFile("spv_qmm_affine6").*;
const spv_qmm_affine6_alu align(4) = @embedFile("spv_qmm_affine6_alu").*;
const spv_qmm_affine6_s12 align(4) = @embedFile("spv_qmm_affine6_s12").*;
const spv_qmm_affine6_s2 align(4) = @embedFile("spv_qmm_affine6_s2").*;
const spv_qmm_affine6_s3 align(4) = @embedFile("spv_qmm_affine6_s3").*;
const spv_argmax_fast align(4) = @embedFile("spv_qwen4_argmax_fast").*;
const spv_cand_compact align(4) = @embedFile("spv_qwen4_cand_compact").*;
const spv_embed_affine8 align(4) = @embedFile("spv_embed_affine8").*;
const spv_silu_mul_bf16 align(4) = @embedFile("spv_silu_mul_bf16").*;
const spv_argmax_softcap align(4) = @embedFile("spv_inkling_argmax_softcap").*;
const spv_hc_fuse align(4) = @embedFile("spv_qwen4_hc_fuse").*;
const spv_hc_fuse_d align(4) = @embedFile("spv_qwen4_hc_fuse_d").*;
const spv_hc_norm_s3 align(4) = @embedFile("spv_qwen4_hc_norm_s3").*;
const spv_hc_up_s2 align(4) = @embedFile("spv_qwen4_hc_up_s2").*;
const spv_hc_up_s2_d align(4) = @embedFile("spv_qwen4_hc_up_s2_d").*;
const spv_hc_up_s3 align(4) = @embedFile("spv_qwen4_hc_up_s3").*;
const spv_hc_norm_down align(4) = @embedFile("spv_qwen4_hc_norm_down").*;
const spv_hc_norm_down_d align(4) = @embedFile("spv_qwen4_hc_norm_down_d").*;
const spv_hc_norm_down_xmx16 align(4) = @embedFile("spv_qwen4_hc_norm_down_xmx16").*;
const spv_hc_up_xmx16 align(4) = @embedFile("spv_qwen4_hc_up_xmx16").*;
const spv_hc_up_s2_xmx16 align(4) = @embedFile("spv_qwen4_hc_up_s2_xmx16").*;
const spv_hc_up_s3_xmx16 align(4) = @embedFile("spv_qwen4_hc_up_s3_xmx16").*;
const spv_hc_norm_down_s2 align(4) = @embedFile("spv_qwen4_hc_norm_down_s2").*;
const spv_hc_norm_down_s2_d align(4) = @embedFile("spv_qwen4_hc_norm_down_s2_d").*;
const spv_hc_up_gemm align(4) = @embedFile("spv_qwen4_hc_up_gemm").*;
const spv_hc_up_gemm_p align(4) = @embedFile("spv_qwen4_hc_up_gemm_p").*;
const spv_hc_up_gemm_xmx align(4) = @embedFile("spv_qwen4_hc_up_gemm_xmx").*;
const spv_hc_up_gemm_alu align(4) = @embedFile("spv_qwen4_hc_up_gemm_alu").*;
const spv_ple_post align(4) = @embedFile("spv_qwen4_ple_post").*;
const spv_gdn_conv align(4) = @embedFile("spv_qwen4_gdn_conv").*;
const spv_gdn_delta align(4) = @embedFile("spv_qwen4_gdn_delta").*;
const spv_gdn_delta_p align(4) = @embedFile("spv_qwen4_gdn_delta_p").*;
const spv_gdn_delta_alu align(4) = @embedFile("spv_qwen4_gdn_delta_alu").*;
const spv_gdn_delta_p_alu align(4) = @embedFile("spv_qwen4_gdn_delta_p_alu").*;
const spv_gdn_wy_prep_xmx align(4) = @embedFile("spv_qwen4_gdn_wy_prep_xmx").*;
const spv_gdn_chunk_xmx align(4) = @embedFile("spv_qwen4_gdn_chunk_xmx").*;
const spv_gdn_wy_prep_g13d align(4) = @embedFile("spv_qwen4_gdn_wy_prep_g13d").*;
const spv_gdn_chunk_g13d align(4) = @embedFile("spv_qwen4_gdn_chunk_g13d").*;
const spv_rmsnorm_gated align(4) = @embedFile("spv_qwen4_rmsnorm_gated").*;
const spv_attn_qk_rope align(4) = @embedFile("spv_qwen4_attn_qk_rope").*;
const spv_attn_qk_rope_q8 align(4) = @embedFile("spv_qwen4_attn_qk_rope_q8").*;
const spv_attn_sdpa align(4) = @embedFile("spv_qwen4_attn_sdpa").*;
const spv_attn_sdpa_g13d align(4) = @embedFile("spv_qwen4_attn_sdpa_g13d").*;
const spv_attn_sdpa_q8 align(4) = @embedFile("spv_qwen4_attn_sdpa_q8").*;
const spv_attn_sdpa_q8_g13d align(4) = @embedFile("spv_qwen4_attn_sdpa_q8_g13d").*;
const spv_attn_flash align(4) = @embedFile("spv_qwen4_attn_flash").*;
const spv_attn_flash_q8 align(4) = @embedFile("spv_qwen4_attn_flash_q8").*;
const spv_attn_flash_p align(4) = @embedFile("spv_qwen4_attn_flash_p").*;
const spv_attn_flash_xmx align(4) = @embedFile("spv_qwen4_attn_flash_xmx").*;
const spv_attn_flash_alu align(4) = @embedFile("spv_qwen4_attn_flash_alu").*;
const spv_moe_router align(4) = @embedFile("spv_qwen4_moe_router").*;
const spv_moe_router_gemm align(4) = @embedFile("spv_qwen4_moe_router_gemm").*;
const spv_moe_router_gemm_p align(4) = @embedFile("spv_qwen4_moe_router_gemm_p").*;
const spv_moe_router_gemm_xmx align(4) = @embedFile("spv_qwen4_moe_router_gemm_xmx").*;
const spv_moe_router_gemm_alu align(4) = @embedFile("spv_qwen4_moe_router_gemm_alu").*;
const spv_moe_gate_up align(4) = @embedFile("spv_qwen4_moe_gate_up").*;
const spv_moe_gate_up_xmx16 align(4) = @embedFile("spv_qwen4_moe_gate_up_xmx16").*;
const spv_moe_gate_up_d align(4) = @embedFile("spv_qwen4_moe_gate_up_d").*;
const spv_moe_gate_up_s2 align(4) = @embedFile("spv_qwen4_moe_gate_up_s2").*;
const spv_moe_gate_up_s2_xmx16 align(4) = @embedFile("spv_qwen4_moe_gate_up_s2_xmx16").*;
const spv_moe_gate_up_s2_alu align(4) = @embedFile("spv_qwen4_moe_gate_up_s2_alu").*;
const spv_moe_down_combine align(4) = @embedFile("spv_qwen4_moe_down_combine").*;
const spv_moe_down_fused align(4) = @embedFile("spv_qwen4_moe_down_fused").*;
const spv_moe_down_fused_xmx16 align(4) = @embedFile("spv_qwen4_moe_down_fused_xmx16").*;
const spv_moe_down_fused_d align(4) = @embedFile("spv_qwen4_moe_down_fused_d").*;
const spv_moe_down_fused_s2 align(4) = @embedFile("spv_qwen4_moe_down_fused_s2").*;
const spv_sh_gate_up align(4) = @embedFile("spv_qwen4_sh_gate_up").*;
const spv_sh_gate_up_s2 align(4) = @embedFile("spv_qwen4_sh_gate_up_s2").*;
const spv_sh_gate_up_s3 align(4) = @embedFile("spv_qwen4_sh_gate_up_s3").*;
const spv_moe_group align(4) = @embedFile("spv_qwen4_moe_group").*;
const spv_moe_group_xmx_adaptive align(4) = @embedFile("spv_qwen4_moe_group_xmx_adaptive").*;
const spv_moe_gate_up_gemm_alu_16 align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm_alu_16").*;
const spv_moe_gate_up_gemm_alu_8 align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm_alu_8").*;
const spv_moe_down_gemm_alu_16 align(4) = @embedFile("spv_qwen4_moe_down_gemm_alu_16").*;
const spv_moe_down_gemm_alu_8 align(4) = @embedFile("spv_qwen4_moe_down_gemm_alu_8").*;
const spv_moe_group_xmx align(4) = @embedFile("spv_qwen4_moe_group_xmx").*;
const spv_moe_gate_up_batched align(4) = @embedFile("spv_qwen4_moe_gate_up_batched").*;
const spv_moe_down_batched align(4) = @embedFile("spv_qwen4_moe_down_batched").*;
const spv_moe_gate_up_gemm align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm").*;
const spv_moe_down_gemm align(4) = @embedFile("spv_qwen4_moe_down_gemm").*;
const spv_moe_gate_up_gemm_p align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm_p").*;
const spv_moe_down_gemm_p align(4) = @embedFile("spv_qwen4_moe_down_gemm_p").*;
const spv_moe_gate_up_gemm_xmx align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm_xmx").*;
const spv_moe_down_gemm_xmx align(4) = @embedFile("spv_qwen4_moe_down_gemm_xmx").*;
const spv_moe_gate_up_gemm_alu align(4) = @embedFile("spv_qwen4_moe_gate_up_gemm_alu").*;
const spv_moe_down_gemm_alu align(4) = @embedFile("spv_qwen4_moe_down_gemm_alu").*;
const spv_mtp_prep align(4) = @embedFile("spv_qwen4_mtp_prep").*;
const spv_dflash_tap align(4) = @embedFile("spv_qwen4_dflash_tap").*;

pub const DIM: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = DIM * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const NUM_LAYERS: usize = 40;
pub const NUM_GDN_LAYERS: usize = 30;
pub const NUM_ATTN_LAYERS: usize = 10;

pub const GDN_NK: u32 = 16;
pub const GDN_NV: u32 = 32;
pub const GDN_DK: u32 = 128;
pub const GDN_DV: u32 = 128;
pub const GDN_KEY_DIM: u32 = GDN_NK * GDN_DK; // 2048
pub const GDN_VAL_DIM: u32 = GDN_NV * GDN_DV; // 4096
pub const GDN_CONV_DIM: u32 = GDN_KEY_DIM * 2 + GDN_VAL_DIM; // 8192

pub const ATTN_NH: u32 = 16;
pub const ATTN_NKV: u32 = 2;
pub const ATTN_HD: u32 = 256;
pub const ATTN_Q_DIM: u32 = ATTN_NH * ATTN_HD; // 4096
pub const ATTN_QG_DIM: u32 = ATTN_Q_DIM * 2; // 8192
pub const ATTN_KV_DIM: u32 = ATTN_NKV * ATTN_HD; // 512

pub const NUM_EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const MOE_INTER: u32 = 512;
pub const SHARED_INTER: u32 = 512;
pub const VOCAB: u32 = 248320;
pub const EOS_TOKEN_ID: u32 = 248044;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const MAX_BATCH: u32 = 16;
pub const MAX_SLOTS: u32 = 8;

/// The Xe-LPG prefill router and HC projections switch to GEMMs at 32.
/// Other backends retain their server cutoff or CLI decode batches.
pub fn promptChunkLen(remaining: usize, alu_gemm: bool, server_cutoff: ?usize) usize {
    const cutoff = if (alu_gemm) 31 else server_cutoff orelse return @min(MAX_BATCH, remaining);
    return @min(remaining, if (remaining <= cutoff) @as(usize, MAX_BATCH) else 512);
}

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

// Push constant structs (byte-for-byte with GLSL shaders)
pub const QmmAffine8Push = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    group_size: u32,
    S: u32,
    out_mode: u32,
};

pub const QmmAffine6Push = extern struct {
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

pub const EmbedAffine8Push = extern struct {
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    out_bf16: u64,
    tok_ids_addr: u64,
    tok_id: u32,
    dim: u32,
    group_size: u32,
    tile_count: u32,
};

const SiluMulPush = extern struct {
    gate_addr: u64,
    up_addr: u64,
    out_addr: u64,
    N: u32,
};

const HcFusePush = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64,
    dim: u32,
    lowrank: u32,
    eps: f32,
    mode: u32,
};

const PlePostPush = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64,
    g_addr: u64,
    h_addr: u64,
    dim: u32,
    S: u32,
    eps: f32,
    mode: u32,
};

const GdnConvPush = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    out_addr: u64,
    hist_addr: u64,
    C: u32,
    key_dim: u32,
    S: u32,
    eps: f32,
    mode: u32,
};

const GdnDeltaPush = extern struct {
    qkv_addr: u64,
    a_addr: u64,
    b_addr: u64,
    A_log_addr: u64,
    dt_bias_addr: u64,
    state_addr: u64,
    state_out_addr: u64,
    y_addr: u64,
    z_addr: u64 = 0,
    norm_w_addr: u64 = 0,
    norm_out_addr: u64 = 0,
    sync_addr: u64 = 0,
    S: u32,
    flags: u32,
    eps: f32 = RMS_EPS,
    _pad: u32 = 0,
};

const GdnWyPrepPush = extern struct {
    qkv_addr: u64,
    a_addr: u64,
    b_addr: u64,
    A_log_addr: u64,
    dt_bias_addr: u64,
    wy_addr: u64,
    S: u32,
    _pad: u32 = 0,
};

const GdnChunkXmxPush = extern struct {
    qkv_addr: u64,
    wy_addr: u64,
    state_addr: u64,
    state_out_addr: u64,
    y_addr: u64,
    S: u32,
    flags: u32,
};

const RmsNormGatedPush = extern struct {
    x_addr: u64,
    z_addr: u64,
    w_addr: u64,
    out_addr: u64,
    eps: f32,
};

const AttnQkRopePush = extern struct {
    qg_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    pos0: u32,
    kv_stride: u32,
    rope_theta: f32,
    eps: f32,
    pos_addr: u64 = 0,
};

const AttnQkRopeQ8Push = extern struct {
    qg_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    pos0: u32,
    max_ctx: u32,
    rope_theta: f32,
    eps: f32,
    pos_addr: u64 = 0,
};

const AttnSdpaPush = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    out_addr: u64,
    split_addr: u64 = 0,
    pos0: u32,
    kv_stride: u32,
    scale: f32,
    num_splits: u32 = 1,
    phase: u32 = 0,
    _pad: u32 = 0,
    pos_addr: u64 = 0,
};

const AttnSdpaQ8Push = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    out_addr: u64,
    split_addr: u64 = 0,
    pos0: u32,
    max_ctx: u32,
    scale: f32,
    num_splits: u32 = 1,
    phase: u32 = 0,
    _pad: u32 = 0,
    pos_addr: u64 = 0,
};

const AttnFlashQ8Push = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    out_addr: u64,
    pos0: u32,
    max_ctx: u32,
    scale: f32,
    S: u32,
};

const MoeRouterPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64,
    dim: u32,
    num_experts: u32,
    top_k: u32,
    phase: u32,
};

const MoeGateUpPush = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

const MoeDownCombinePush = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
    phase: u32,
};

const HcUpGemmPush = extern struct {
    down_act_addr: u64,
    up_w_addr: u64,
    up_s_addr: u64,
    up_b_addr: u64,
    normed_addr: u64,
    mixed_addr: u64,
    dim: u32,
    S: u32,
    eps: f32,
    _pad: u32 = 0,
};

const HcNormDownPush = extern struct {
    hyper_addr: u64,
    hc_norm_addr: u64,
    hc_normed_addr: u64,
    down_w_addr: u64,
    down_s_addr: u64,
    down_b_addr: u64,
    down_out_addr: u64,
    inj_w_addr: u64,
    inj_s_addr: u64,
    inj_b_addr: u64,
    inj_out_addr: u64,
    eps: f32,
    S: u32 = 1,
};

const MoeDownFusedPush = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
    S: u32 = 1,
    _pad: u32 = 0,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

const ShGateUpPush = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
};

const ArgmaxFastPush = extern struct {
    logits_bf16: u64,
    part_val_addr: u64,
    part_idx_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    vocab_size: u32,
    phase: u32,
};

const CandCompactPush = extern struct {
    logits_bf16: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    vocab_size: u32,
    max_cands: u32,
    delta: f32,
};

pub const MAX_GPU_CANDS: usize = 512;

const MoeRouterGemmPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    num_experts: u32,
    S: u32,
    _pad: u32 = 0,
};

const AttnFlashPush = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    out_addr: u64,
    pos0: u32,
    kv_stride: u32,
    scale: f32,
    S: u32,
};

const MoeGroupPush = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
};

const MoeGateUpBatchedPush = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

const MoeDownBatchedPush = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

const ArgmaxPush = extern struct {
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
    cand_cap: u32 = 0,
};

const MtpPrepPush = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    dim: u32,
    eps: f32,
    mode: u32,
    _pad: u32 = 0,
};

const DflashTapPush = extern struct {
    hyper_addr: u64,
    tap_addr: u64,
    dim: u32,
    num_taps: u32,
    tap_slot: u32,
    _pad: u32 = 0,
};

const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

pub const QuantLinear = struct {
    w: u64,
    s: u64,
    b: u64,
};

const HcWeights = struct {
    hc_norm: u64,
    down: QuantLinear,
    up: QuantLinear,
    inject: QuantLinear, // 0 for final mixer
};

const PleWeights = struct {
    key_proj: QuantLinear,
    value_proj: QuantLinear,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv1d_w: u64,
};

const LayerWeights = struct {
    is_full_attn: bool,
    has_ple: bool,
    gdn_idx: usize,
    attn_idx: usize,

    attn_hc: HcWeights,
    mlp_hc: HcWeights,

    // GDN weights (when !is_full_attn)
    in_proj_qkv: QuantLinear,
    in_proj_z: QuantLinear,
    in_proj_a: QuantLinear,
    in_proj_b: QuantLinear,
    out_proj_gdn: QuantLinear,
    gdn_conv_w: u64,
    gdn_A_log: u64,
    gdn_dt_bias: u64,
    gdn_norm_w: u64,

    // FullAttention weights (when is_full_attn)
    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    q_norm: u64,
    k_norm: u64,

    // SparseMoeBlock + Shared Expert
    router_w: u64, // bf16 [256, 2048]
    sw_gate: QuantLinear, // affine4 g=64
    sw_up: QuantLinear,
    sw_down: QuantLinear,
    sh_gate: QuantLinear, // affine8 g=128
    sh_up: QuantLinear,
    sh_down: QuantLinear,
    sh_expert_gate: QuantLinear, // affine8 g=64 [1, 2048]
};

const PleShardMmap = struct {
    w_ptr: [*]const u32, // [1250028, 16] u32
    s_ptr: [*]const u16, // [1250028, 4] bf16
    b_ptr: [*]const u16, // [1250028, 4] bf16
};

/// Zero-copy mmap PLE n-gram table (keeps ~11.9 GiB out of the 31.35 GiB Vulkan heap!).
/// Hashes & dequants all 16 heads into UMA scratch in ~0.015 ms BEFORE vkQueueSubmit (ZERO GPU stalls!).
const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayList(safetensors.SafetensorsFile),
    shards: [PLE_SHARDS]PleShardMmap,
    mults: [3]i64,
    sizes: [PLE_HEADS]i64,
    offsets: [PLE_HEADS]i64,
    weight_scale: f32,
    warmed: std.atomic.Value(bool),
    stop_warm: std.atomic.Value(bool),
    warm_thread: ?std.Thread,

    fn warmWorker(self: *PleMmapTable) void {
        // Linux MADV_POPULATE_READ = 22 (populates page cache & installs PTEs without fault storms)
        const MADV_POPULATE_READ: c_int = 22;
        const CHUNK: usize = 4 * 1024 * 1024;
        for (self.mapped_files.items) |sf| {
            var off: usize = 0;
            while (off < sf.mapped.len) : (off += CHUNK) {
                if (self.stop_warm.load(.acquire)) return;
                const len = @min(CHUNK, sf.mapped.len - off);
                _ = c_posix.madvise(@constCast(@ptrCast(sf.mapped.ptr + off)), len, MADV_POPULATE_READ);
            }
        }
        self.warmed.store(true, .release);
    }

    fn startBackgroundWarmup(self: *PleMmapTable) void {
        if (self.warm_thread != null or self.warmed.load(.acquire)) return;
        self.warm_thread = std.Thread.spawn(.{}, warmWorker, .{self}) catch null;
    }

    fn waitWarmup(self: *PleMmapTable) void {
        if (self.warm_thread) |th| {
            th.join();
            self.warm_thread = null;
        }
    }

    fn init(allocator: std.mem.Allocator, model_dir: []const u8, store: *const weights.WeightStore) !PleMmapTable {
        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        const idx_bytes = try readAllFile(allocator, idx_path);
        defer allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const wmap = parsed.value.object.get("weight_map").?.object;

        var ple_files_set = std.StringHashMap(void).init(allocator);
        defer ple_files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, ".ngram_embedding.shards.") != null) {
                try ple_files_set.put(e.value_ptr.*.string, {});
            }
        }

        var mapped_files: std.ArrayList(safetensors.SafetensorsFile) = .empty;
        errdefer {
            for (mapped_files.items) |*f| f.deinit();
            mapped_files.deinit(allocator);
        }

        var shards: [PLE_SHARDS]PleShardMmap = undefined;
        var seen_w = [_]bool{false} ** PLE_SHARDS;
        var seen_s = [_]bool{false} ** PLE_SHARDS;
        var seen_b = [_]bool{false} ** PLE_SHARDS;

        var fit = ple_files_set.keyIterator();
        while (fit.next()) |sname_ptr| {
            const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname_ptr.* });
            defer allocator.free(full);
            const sf = try safetensors.SafetensorsFile.open(allocator, full);
            _ = c_posix.madvise(@constCast(@ptrCast(sf.mapped.ptr)), sf.mapped.len, c_posix.MADV_RANDOM);
            const MADV_HUGEPAGE: c_int = 14;
            _ = c_posix.madvise(@constCast(@ptrCast(sf.mapped.ptr)), sf.mapped.len, MADV_HUGEPAGE);
            try mapped_files.append(allocator, sf);
            const sf_ref = &mapped_files.items[mapped_files.items.len - 1];

            for (sf_ref.tensors) |t| {
                const needle = ".ngram_embedding.shards.";
                const pos = std.mem.indexOf(u8, t.name, needle) orelse continue;
                const rest = t.name[pos + needle.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const sid = try std.fmt.parseInt(usize, rest[0..dot], 10);
                const field = rest[dot + 1 ..];
                const bytes = sf_ref.tensorBytes(t);
                if (std.mem.eql(u8, field, "weight")) {
                    shards[sid].w_ptr = @ptrCast(@alignCast(bytes.ptr));
                    seen_w[sid] = true;
                } else if (std.mem.eql(u8, field, "scales")) {
                    shards[sid].s_ptr = @ptrCast(@alignCast(bytes.ptr));
                    seen_s[sid] = true;
                } else if (std.mem.eql(u8, field, "biases")) {
                    shards[sid].b_ptr = @ptrCast(@alignCast(bytes.ptr));
                    seen_b[sid] = true;
                }
            }
        }
        for (0..PLE_SHARDS) |i| {
            if (!seen_w[i] or !seen_s[i] or !seen_b[i]) return error.MissingPleShard;
        }

        // Load hash constants directly from WeightStore
        const mult_t = try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers");
        const size_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const off_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets");
        const ws_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");

        const m_ptr: [*]const i64 = @ptrCast(@alignCast(try store.hostPtr(mult_t)));
        const s_ptr: [*]const i64 = @ptrCast(@alignCast(try store.hostPtr(size_t)));
        const o_ptr: [*]const i64 = @ptrCast(@alignCast(try store.hostPtr(off_t)));
        const ws_ptr: *const u16 = @ptrCast(@alignCast(try store.hostPtr(ws_t)));

        var mults: [3]i64 = undefined;
        for (0..3) |i| mults[i] = m_ptr[i];
        var sizes: [PLE_HEADS]i64 = undefined;
        var offsets: [PLE_HEADS]i64 = undefined;
        for (0..PLE_HEADS) |i| {
            sizes[i] = s_ptr[i];
            offsets[i] = o_ptr[i];
        }

        return .{
            .allocator = allocator,
            .mapped_files = mapped_files,
            .shards = shards,
            .mults = mults,
            .sizes = sizes,
            .offsets = offsets,
            .weight_scale = bf16ToF32(ws_ptr.*),
            .warmed = std.atomic.Value(bool).init(false),
            .stop_warm = std.atomic.Value(bool).init(false),
            .warm_thread = null,
        };
    }

    fn deinit(self: *PleMmapTable) void {
        self.stop_warm.store(true, .release);
        if (self.warm_thread) |th| th.join();
        for (self.mapped_files.items) |*f| f.deinit();
        self.mapped_files.deinit(self.allocator);
    }

    /// Computes exact NGramEmbedding for `tokens[0..S]` given `prev[2]`, updates `prev`,
    /// records history for rollback, and writes `bf16[S, 2048]` directly to `dst_bf16`!
    fn lookupBatch(
        self: *const PleMmapTable,
        tokens: []const u32,
        prev: *[2]u32,
        tok_hist: *[2 + MAX_BATCH]u32,
        dst_bf16: [*]u16,
    ) void {
        const S = tokens.len;
        tok_hist[0] = prev[0];
        tok_hist[1] = prev[1];
        for (tokens, 0..) |t, i| tok_hist[2 + i] = t;
        prev[0] = tok_hist[S];
        prev[1] = tok_hist[S + 1];

        const eos = EOS_TOKEN_ID;
        const ws = self.weight_scale;
        const page_sz: usize = @intCast(@max(c_posix.getpagesize(), 4096));
        const page_mask: usize = ~(page_sz - 1);

        var coords_sid: [MAX_BATCH][PLE_HEADS]u16 = undefined;
        var coords_rin: [MAX_BATCH][PLE_HEADS]u32 = undefined;

        const is_warm = self.warmed.load(.acquire);
        // Pass 1: compute hashes & submit NVMe reads concurrently via MADV_WILLNEED (skipped once warmed!)
        for (0..S) |t| {
            const t0: i64 = @intCast(tok_hist[2 + t]);
            const t1: i64 = @intCast(tok_hist[1 + t]);
            const t2_raw = tok_hist[0 + t];
            const t2: i64 = @intCast(if (tok_hist[1 + t] == eos) eos else t2_raw);

            const m0 = t0 * self.mults[0];
            const h2: u64 = @bitCast(m0 ^ (t1 * self.mults[1]));
            const h3: u64 = @bitCast((m0 ^ (t1 * self.mults[1])) ^ (t2 * self.mults[2]));

            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const local_row = hval % @as(u64, @intCast(self.sizes[h]));
                const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
                const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
                const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
                coords_sid[t][h] = @intCast(sid);
                coords_rin[t][h] = @intCast(r_in);

                if (!is_warm) {
                    const sh = self.shards[sid];
                    const wa = @intFromPtr(sh.w_ptr + r_in * 16) & page_mask;
                    const sa = @intFromPtr(sh.s_ptr + r_in * 4) & page_mask;
                    const ba = @intFromPtr(sh.b_ptr + r_in * 4) & page_mask;
                    _ = c_posix.madvise(@ptrFromInt(wa), page_sz, c_posix.MADV_WILLNEED);
                    _ = c_posix.madvise(@ptrFromInt(sa), page_sz, c_posix.MADV_WILLNEED);
                    _ = c_posix.madvise(@ptrFromInt(ba), page_sz, c_posix.MADV_WILLNEED);
                }
            }
        }

        // Pass 2: dequantize affine4 g=32 rows -> bf16[S, 2048]
        for (0..S) |t| {
            const out_row = dst_bf16 + t * DIM;
            for (0..PLE_HEADS) |h| {
                const sid: usize = coords_sid[t][h];
                const r_in: usize = coords_rin[t][h];
                const sh = self.shards[sid];
                const w_row = sh.w_ptr + r_in * 16;
                const s_row = sh.s_ptr + r_in * 4;
                const b_row = sh.b_ptr + r_in * 4;
                const dst_h = out_row + h * PLE_HEAD_DIM;

                // 4 groups of 32 elements (= 4 u32 words per group)
                for (0..4) |g| {
                    const sc = bf16ToF32(s_row[g]) * ws;
                    const bi = bf16ToF32(b_row[g]) * ws;
                    for (0..4) |wi| {
                        const packed_w = w_row[g * 4 + wi];
                        const base_d = g * 32 + wi * 8;
                        inline for (0..8) |ni| {
                            const nib: f32 = @floatFromInt((packed_w >> @intCast(ni * 4)) & 0xF);
                            dst_h[base_d + ni] = f32ToBf16(nib * sc + bi);
                        }
                    }
                }
            }
        }
    }

    /// Non-mutating asynchronous NVMe prefetch for up to 512 upcoming tokens (overlapped with GPU prefill!).
    fn prefetchTokens(self: *const PleMmapTable, tokens: []const u32, prev: [2]u32) void {
        if (self.warmed.load(.acquire) or tokens.len == 0) return;
        const S = @min(tokens.len, 512);
        const eos = EOS_TOKEN_ID;
        const page_sz: usize = @intCast(@max(c_posix.getpagesize(), 4096));
        const page_mask: usize = ~(page_sz - 1);

        var p0 = prev[0];
        var p1 = prev[1];
        for (0..S) |t| {
            const cur = tokens[t];
            const t0: i64 = @intCast(cur);
            const t1: i64 = @intCast(p1);
            const t2: i64 = @intCast(if (p1 == eos) eos else p0);
            p0 = p1;
            p1 = cur;

            const m0 = t0 * self.mults[0];
            const h2: u64 = @bitCast(m0 ^ (t1 * self.mults[1]));
            const h3: u64 = @bitCast((m0 ^ (t1 * self.mults[1])) ^ (t2 * self.mults[2]));

            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const local_row = hval % @as(u64, @intCast(self.sizes[h]));
                const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
                const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
                const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
                const sh = self.shards[sid];
                const wa = @intFromPtr(sh.w_ptr + r_in * 16) & page_mask;
                const sa = @intFromPtr(sh.s_ptr + r_in * 4) & page_mask;
                const ba = @intFromPtr(sh.b_ptr + r_in * 4) & page_mask;
                _ = c_posix.madvise(@ptrFromInt(wa), page_sz, c_posix.MADV_WILLNEED);
                _ = c_posix.madvise(@ptrFromInt(sa), page_sz, c_posix.MADV_WILLNEED);
                _ = c_posix.madvise(@ptrFromInt(ba), page_sz, c_posix.MADV_WILLNEED);
            }
        }
    }

    /// Full-chunk (S <= 512) PLE lookup: submits ONE deep MADV_WILLNEED wave across all S tokens
    /// (maximizing NVMe queue depth on cold pages instead of 32 sequential 16-token stalls), then dequants.
    fn lookupChunk512(
        self: *const PleMmapTable,
        tokens: []const u32,
        prev: *[2]u32,
        dst_bf16: [*]u16,
    ) void {
        const S = tokens.len;
        std.debug.assert(S >= 1 and S <= 512);
        const eos = EOS_TOKEN_ID;
        const ws = self.weight_scale;
        const page_sz: usize = @intCast(@max(c_posix.getpagesize(), 4096));
        const page_mask: usize = ~(page_sz - 1);

        var coords_sid: [512][PLE_HEADS]u16 = undefined;
        var coords_rin: [512][PLE_HEADS]u32 = undefined;

        const is_warm = self.warmed.load(.acquire);
        var p0 = prev[0];
        var p1 = prev[1];
        for (0..S) |t| {
            const cur = tokens[t];
            const t0: i64 = @intCast(cur);
            const t1: i64 = @intCast(p1);
            const t2: i64 = @intCast(if (p1 == eos) eos else p0);
            p0 = p1;
            p1 = cur;

            const m0 = t0 * self.mults[0];
            const h2: u64 = @bitCast(m0 ^ (t1 * self.mults[1]));
            const h3: u64 = @bitCast((m0 ^ (t1 * self.mults[1])) ^ (t2 * self.mults[2]));

            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const local_row = hval % @as(u64, @intCast(self.sizes[h]));
                const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
                const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
                const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
                coords_sid[t][h] = @intCast(sid);
                coords_rin[t][h] = @intCast(r_in);

                if (!is_warm) {
                    const sh = self.shards[sid];
                    const wa = @intFromPtr(sh.w_ptr + r_in * 16) & page_mask;
                    const sa = @intFromPtr(sh.s_ptr + r_in * 4) & page_mask;
                    const ba = @intFromPtr(sh.b_ptr + r_in * 4) & page_mask;
                    _ = c_posix.madvise(@ptrFromInt(wa), page_sz, c_posix.MADV_WILLNEED);
                    _ = c_posix.madvise(@ptrFromInt(sa), page_sz, c_posix.MADV_WILLNEED);
                    _ = c_posix.madvise(@ptrFromInt(ba), page_sz, c_posix.MADV_WILLNEED);
                }
            }
        }
        prev[0] = p0;
        prev[1] = p1;

        for (0..S) |t| {
            const out_row = dst_bf16 + t * DIM;
            for (0..PLE_HEADS) |h| {
                const sid: usize = coords_sid[t][h];
                const r_in: usize = coords_rin[t][h];
                const sh = self.shards[sid];
                const w_row = sh.w_ptr + r_in * 16;
                const s_row = sh.s_ptr + r_in * 4;
                const b_row = sh.b_ptr + r_in * 4;
                const dst_h = out_row + h * PLE_HEAD_DIM;

                for (0..4) |g| {
                    const sc = bf16ToF32(s_row[g]) * ws;
                    const bi = bf16ToF32(b_row[g]) * ws;
                    for (0..4) |wi| {
                        const packed_w = w_row[g * 4 + wi];
                        const base_d = g * 32 + wi * 8;
                        inline for (0..8) |ni| {
                            const nib: f32 = @floatFromInt((packed_w >> @intCast(ni * 4)) & 0xF);
                            dst_h[base_d + ni] = f32ToBf16(nib * sc + bi);
                        }
                    }
                }
            }
        }
    }
};

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

fn foldOneInPlace(store: *const weights.WeightStore, t: weights.TensorGpu) !void {
    const ptr: [*]u16 = @ptrCast(@alignCast(try store.hostPtrMut(t)));
    const count: usize = @intCast(t.bytes / 2);
    for (0..count) |i| {
        ptr[i] = f32ToBf16(bf16ToF32(ptr[i]) + 1.0);
    }
}

pub const Pipelines = struct {
    use_simd16: bool,
    use_alu_gemm: bool,
    qmm_affine8_s8_simd16: bool,
    qmm_affine8: vk_ctx.ComputePipeline,
    qmm_affine8_s2: vk_ctx.ComputePipeline,
    qmm_affine8_s3: vk_ctx.ComputePipeline,
    qmm_affine8_s8: vk_ctx.ComputePipeline,
    qmm_affine8_gemm: ?vk_ctx.ComputePipeline,
    qmm_affine6: vk_ctx.ComputePipeline,
    qmm_affine6_s12: vk_ctx.ComputePipeline,
    qmm_affine6_s2: vk_ctx.ComputePipeline,
    qmm_affine6_s3: vk_ctx.ComputePipeline,
    embed_affine8: vk_ctx.ComputePipeline,
    silu_mul: vk_ctx.ComputePipeline,
    argmax: vk_ctx.ComputePipeline,
    argmax_fast: vk_ctx.ComputePipeline,
    cand_compact: vk_ctx.ComputePipeline,
    hc_fuse: vk_ctx.ComputePipeline,
    hc_norm_s3: vk_ctx.ComputePipeline,
    hc_up_xmx16: ?vk_ctx.ComputePipeline,
    hc_up_s2: vk_ctx.ComputePipeline,
    hc_up_s3: vk_ctx.ComputePipeline,
    hc_norm_down: vk_ctx.ComputePipeline,
    hc_norm_down_s2: vk_ctx.ComputePipeline,
    hc_up_gemm: ?vk_ctx.ComputePipeline,
    ple_post: vk_ctx.ComputePipeline,
    gdn_conv: vk_ctx.ComputePipeline,
    gdn_delta: vk_ctx.ComputePipeline,
    gdn_delta_p: vk_ctx.ComputePipeline,
    gdn_delta_alu: ?vk_ctx.ComputePipeline,
    gdn_wy_prep_xmx: ?vk_ctx.ComputePipeline,
    gdn_chunk_xmx: ?vk_ctx.ComputePipeline,
    gdn_wy_prep_g13d: ?vk_ctx.ComputePipeline,
    gdn_chunk_g13d: ?vk_ctx.ComputePipeline,
    rmsnorm_gated: vk_ctx.ComputePipeline,
    attn_qk_rope: vk_ctx.ComputePipeline,
    attn_qk_rope_q8: vk_ctx.ComputePipeline,
    attn_sdpa: vk_ctx.ComputePipeline,
    attn_sdpa_g13d: ?vk_ctx.ComputePipeline,
    attn_sdpa_q8: vk_ctx.ComputePipeline,
    attn_sdpa_q8_g13d: ?vk_ctx.ComputePipeline,
    attn_flash: ?vk_ctx.ComputePipeline,
    attn_flash_q8: ?vk_ctx.ComputePipeline,
    moe_router: vk_ctx.ComputePipeline,
    moe_router_gemm: ?vk_ctx.ComputePipeline,
    moe_gate_up: vk_ctx.ComputePipeline,
    moe_gate_up_s2: vk_ctx.ComputePipeline,
    moe_down_combine: vk_ctx.ComputePipeline,
    moe_down_fused: vk_ctx.ComputePipeline,
    moe_down_fused_s2: vk_ctx.ComputePipeline,
    sh_gate_up: vk_ctx.ComputePipeline,
    sh_gate_up_s2: vk_ctx.ComputePipeline,
    sh_gate_up_s3: vk_ctx.ComputePipeline,
    moe_group: vk_ctx.ComputePipeline,
    moe_gate_up_batched: vk_ctx.ComputePipeline,
    moe_down_batched: vk_ctx.ComputePipeline,
    // 16- and 8-token expert tails, in indirect record order.
    moe_tails: ?[2]struct { gate: vk_ctx.ComputePipeline, down: vk_ctx.ComputePipeline },
    moe_gate_up_gemm: ?vk_ctx.ComputePipeline,
    moe_down_gemm: ?vk_ctx.ComputePipeline,
    mtp_prep: vk_ctx.ComputePipeline,
    dflash_tap: vk_ctx.ComputePipeline,

    fn init(ctx: *const vk_ctx.VkCtx) !Pipelines {
        const use_cm16 = ctx.info.has_coop_mat_16x16;
        const use_xmx = !use_cm16 and ctx.info.has_coop_mat_8x16 and ctx.info.has_coop_mat_bf16;
        const use_simd16 = use_xmx or (!use_cm16 and ctx.info.vendor_id == 0x8086 and !ctx.info.is_discrete and
            ctx.info.min_subgroup_size <= 16 and ctx.info.max_subgroup_size >= 16 and
            std.c.getenv("NANOVK_NO_SIMD16") == null);
        const use_alu_gemm = !use_cm16 and !use_xmx and use_simd16 and
            ctx.info.has_fp16 and (std.c.getenv("NANOVK_NO_ALU_GEMM") == null);
        // Fixed tiles remain faster for some expert distributions on Xe-LPG.
        const adaptive = use_alu_gemm and std.c.getenv("NANOVK_ADAPTIVE_MOE") != null;
        const qmm_s8_simd16 = use_simd16 and !use_xmx;
        return .{
            .use_simd16 = use_simd16,
            .use_alu_gemm = use_alu_gemm,
            .qmm_affine8_s8_simd16 = qmm_s8_simd16,
            .qmm_affine8 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine8, @sizeOf(QmmAffine8Push))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_qmm_affine8_d else &spv_qmm_affine8,
                    @sizeOf(QmmAffine8Push),
                ),
            .qmm_affine8_s2 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine8_s2, @sizeOf(QmmAffine8Push))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_qmm_affine8_s2_d else &spv_qmm_affine8_s2,
                    @sizeOf(QmmAffine8Push),
                ),
            .qmm_affine8_s3 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine8_s3, @sizeOf(QmmAffine8Push))
            else
                try ctx.createPipeline(&spv_qmm_affine8_s3, @sizeOf(QmmAffine8Push)),
            .qmm_affine8_s8 = if (qmm_s8_simd16)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine8_s8, @sizeOf(QmmAffine8Push))
            else
                try ctx.createPipeline(&spv_qmm_affine8_s8, @sizeOf(QmmAffine8Push)),
            .qmm_affine8_gemm = if (use_cm16)
                try ctx.createPipeline(
                    if (ctx.info.has_apple_frag_rc) &spv_qmm_affine8_gemm else &spv_qmm_affine8_gemm_p,
                    @sizeOf(QmmAffine8Push),
                )
            else if (use_xmx)
                try ctx.createPipeline(&spv_qmm_affine8_gemm_xmx, @sizeOf(QmmAffine8Push))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine8_gemm_alu, @sizeOf(QmmAffine8Push))
            else
                null,
            .qmm_affine6 = if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_qmm_affine6_alu, @sizeOf(QmmAffine6Push))
            else
                try ctx.createPipeline(&spv_qmm_affine6, @sizeOf(QmmAffine6Push)),
            .qmm_affine6_s12 = try ctx.createPipeline(&spv_qmm_affine6_s12, @sizeOf(QmmAffine6Push)),
            .qmm_affine6_s2 = try ctx.createPipeline(&spv_qmm_affine6_s2, @sizeOf(QmmAffine6Push)),
            .qmm_affine6_s3 = try ctx.createPipeline(&spv_qmm_affine6_s3, @sizeOf(QmmAffine6Push)),
            .embed_affine8 = try ctx.createPipeline(&spv_embed_affine8, @sizeOf(EmbedAffine8Push)),
            .silu_mul = try ctx.createPipeline(&spv_silu_mul_bf16, @sizeOf(SiluMulPush)),
            .argmax = try ctx.createPipeline(&spv_argmax_softcap, @sizeOf(ArgmaxPush)),
            .argmax_fast = try ctx.createPipeline(&spv_argmax_fast, @sizeOf(ArgmaxFastPush)),
            .cand_compact = try ctx.createPipeline(&spv_cand_compact, @sizeOf(CandCompactPush)),
            .hc_fuse = try ctx.createPipeline(
                if (ctx.info.is_discrete) &spv_hc_fuse_d else &spv_hc_fuse,
                @sizeOf(HcFusePush),
            ),
            .hc_norm_s3 = try ctx.createPipeline(&spv_hc_norm_s3, @sizeOf(HcFusePush)),
            .hc_up_xmx16 = if (use_simd16) try ctx.createPipelineSubgroup16(&spv_hc_up_xmx16, @sizeOf(HcFusePush)) else null,
            .hc_up_s2 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_hc_up_s2_xmx16, @sizeOf(HcFusePush))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_hc_up_s2_d else &spv_hc_up_s2,
                    @sizeOf(HcFusePush),
                ),
            .hc_up_s3 = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_hc_up_s3_xmx16, @sizeOf(HcFusePush))
            else
                try ctx.createPipeline(&spv_hc_up_s3, @sizeOf(HcFusePush)),
            .hc_norm_down = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_hc_norm_down_xmx16, @sizeOf(HcNormDownPush))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_hc_norm_down_d else &spv_hc_norm_down,
                    @sizeOf(HcNormDownPush),
                ),
            .hc_norm_down_s2 = try ctx.createPipeline(
                if (ctx.info.is_discrete) &spv_hc_norm_down_s2_d else &spv_hc_norm_down_s2,
                @sizeOf(HcNormDownPush),
            ),
            .hc_up_gemm = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_hc_up_gemm else &spv_hc_up_gemm_p,
                @sizeOf(HcUpGemmPush),
            ) else if (use_xmx)
                try ctx.createPipeline(&spv_hc_up_gemm_xmx, @sizeOf(HcUpGemmPush))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_hc_up_gemm_alu, @sizeOf(HcUpGemmPush))
            else
                null,
            .ple_post = try ctx.createPipeline(&spv_ple_post, @sizeOf(PlePostPush)),
            .gdn_conv = try ctx.createPipeline(&spv_gdn_conv, @sizeOf(GdnConvPush)),
            .gdn_delta = try ctx.createPipeline(&spv_gdn_delta, @sizeOf(GdnDeltaPush)),
            .gdn_delta_p = if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_gdn_delta_p_alu, @sizeOf(GdnDeltaPush))
            else
                try ctx.createPipeline(&spv_gdn_delta_p, @sizeOf(GdnDeltaPush)),
            .gdn_delta_alu = if (use_alu_gemm) try ctx.createPipelineSubgroup16(&spv_gdn_delta_alu, @sizeOf(GdnDeltaPush)) else null,
            .gdn_wy_prep_xmx = if (use_xmx) try ctx.createPipeline(&spv_gdn_wy_prep_xmx, @sizeOf(GdnWyPrepPush)) else null,
            .gdn_chunk_xmx = if (use_xmx) try ctx.createPipeline(&spv_gdn_chunk_xmx, @sizeOf(GdnChunkXmxPush)) else null,
            .gdn_wy_prep_g13d = if (use_cm16 and ctx.info.has_apple_frag_rc and std.c.getenv("NANOVK_NO_GDN_WY") == null)
                try ctx.createPipeline(&spv_gdn_wy_prep_g13d, @sizeOf(GdnWyPrepPush))
            else
                null,
            .gdn_chunk_g13d = if (use_cm16 and ctx.info.has_apple_frag_rc and std.c.getenv("NANOVK_NO_GDN_WY") == null)
                try ctx.createPipeline(&spv_gdn_chunk_g13d, @sizeOf(GdnChunkXmxPush))
            else
                null,
            .rmsnorm_gated = try ctx.createPipeline(&spv_rmsnorm_gated, @sizeOf(RmsNormGatedPush)),
            .attn_qk_rope = try ctx.createPipeline(&spv_attn_qk_rope, @sizeOf(AttnQkRopePush)),
            .attn_qk_rope_q8 = try ctx.createPipeline(&spv_attn_qk_rope_q8, @sizeOf(AttnQkRopeQ8Push)),
            .attn_sdpa = try ctx.createPipeline(&spv_attn_sdpa, @sizeOf(AttnSdpaPush)),
            .attn_sdpa_g13d = if (use_cm16 and ctx.info.has_apple_frag_rc and std.c.getenv("NANOVK_NO_SDPA_G13D") == null)
                try ctx.createPipeline(&spv_attn_sdpa_g13d, @sizeOf(AttnSdpaPush))
            else
                null,
            .attn_sdpa_q8 = try ctx.createPipeline(&spv_attn_sdpa_q8, @sizeOf(AttnSdpaQ8Push)),
            .attn_sdpa_q8_g13d = if (use_cm16 and ctx.info.has_apple_frag_rc and std.c.getenv("NANOVK_NO_SDPA_G13D") == null)
                try ctx.createPipeline(&spv_attn_sdpa_q8_g13d, @sizeOf(AttnSdpaQ8Push))
            else
                null,
            .attn_flash = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_attn_flash else &spv_attn_flash_p,
                if (ctx.info.has_apple_frag_rc) @sizeOf(AttnFlashPush) else @sizeOf(AttnFlashQ8Push),
            ) else if (use_xmx)
                try ctx.createPipeline(&spv_attn_flash_xmx, @sizeOf(AttnFlashQ8Push))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_attn_flash_alu, @sizeOf(AttnFlashQ8Push))
            else
                null,
            .attn_flash_q8 = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_attn_flash_q8 else &spv_attn_flash_p,
                @sizeOf(AttnFlashQ8Push),
            ) else if (use_xmx)
                try ctx.createPipeline(&spv_attn_flash_xmx, @sizeOf(AttnFlashQ8Push))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_attn_flash_alu, @sizeOf(AttnFlashQ8Push))
            else
                null,
            .moe_router = try ctx.createPipeline(&spv_moe_router, @sizeOf(MoeRouterPush)),
            .moe_router_gemm = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_moe_router_gemm else &spv_moe_router_gemm_p,
                @sizeOf(MoeRouterGemmPush),
            ) else if (use_xmx)
                try ctx.createPipeline(&spv_moe_router_gemm_xmx, @sizeOf(MoeRouterGemmPush))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_moe_router_gemm_alu, @sizeOf(MoeRouterGemmPush))
            else
                null,
            .moe_gate_up = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_moe_gate_up_xmx16, @sizeOf(MoeGateUpPush))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_moe_gate_up_d else &spv_moe_gate_up,
                    @sizeOf(MoeGateUpPush),
                ),
            .moe_gate_up_s2 = if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_moe_gate_up_s2_alu, @sizeOf(MoeGateUpPush))
            else if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_moe_gate_up_s2_xmx16, @sizeOf(MoeGateUpPush))
            else
                try ctx.createPipeline(&spv_moe_gate_up_s2, @sizeOf(MoeGateUpPush)),
            .moe_down_combine = try ctx.createPipeline(&spv_moe_down_combine, @sizeOf(MoeDownCombinePush)),
            .moe_down_fused = if (use_simd16)
                try ctx.createPipelineSubgroup16(&spv_moe_down_fused_xmx16, @sizeOf(MoeDownFusedPush))
            else
                try ctx.createPipeline(
                    if (ctx.info.is_discrete) &spv_moe_down_fused_d else &spv_moe_down_fused,
                    @sizeOf(MoeDownFusedPush),
                ),
            .moe_down_fused_s2 = try ctx.createPipeline(&spv_moe_down_fused_s2, @sizeOf(MoeDownFusedPush)),
            .sh_gate_up = try ctx.createPipeline(&spv_sh_gate_up, @sizeOf(ShGateUpPush)),
            .sh_gate_up_s2 = try ctx.createPipeline(&spv_sh_gate_up_s2, @sizeOf(ShGateUpPush)),
            .sh_gate_up_s3 = try ctx.createPipeline(&spv_sh_gate_up_s3, @sizeOf(ShGateUpPush)),
            .moe_tails = if (adaptive) .{
                .{
                    .gate = try ctx.createPipelineSubgroup16(&spv_moe_gate_up_gemm_alu_16, @sizeOf(MoeGateUpBatchedPush)),
                    .down = try ctx.createPipelineSubgroup16(&spv_moe_down_gemm_alu_16, @sizeOf(MoeDownBatchedPush)),
                },
                .{
                    .gate = try ctx.createPipelineSubgroup16(&spv_moe_gate_up_gemm_alu_8, @sizeOf(MoeGateUpBatchedPush)),
                    .down = try ctx.createPipelineSubgroup16(&spv_moe_down_gemm_alu_8, @sizeOf(MoeDownBatchedPush)),
                },
            } else null,
            .moe_group = try ctx.createPipeline(if (adaptive) &spv_moe_group_xmx_adaptive else if (use_xmx or use_alu_gemm) &spv_moe_group_xmx else &spv_moe_group, @sizeOf(MoeGroupPush)),
            .moe_gate_up_batched = try ctx.createPipeline(&spv_moe_gate_up_batched, @sizeOf(MoeGateUpBatchedPush)),
            .moe_down_batched = try ctx.createPipeline(&spv_moe_down_batched, @sizeOf(MoeDownBatchedPush)),
            .moe_gate_up_gemm = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_moe_gate_up_gemm else &spv_moe_gate_up_gemm_p,
                @sizeOf(MoeGateUpBatchedPush),
            ) else if (use_xmx)
                try ctx.createPipelineSubgroup16(&spv_moe_gate_up_gemm_xmx, @sizeOf(MoeGateUpBatchedPush))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_moe_gate_up_gemm_alu, @sizeOf(MoeGateUpBatchedPush))
            else
                null,
            .moe_down_gemm = if (use_cm16) try ctx.createPipeline(
                if (ctx.info.has_apple_frag_rc) &spv_moe_down_gemm else &spv_moe_down_gemm_p,
                @sizeOf(MoeDownBatchedPush),
            ) else if (use_xmx)
                try ctx.createPipeline(&spv_moe_down_gemm_xmx, @sizeOf(MoeDownBatchedPush))
            else if (use_alu_gemm)
                try ctx.createPipelineSubgroup16(&spv_moe_down_gemm_alu, @sizeOf(MoeDownBatchedPush))
            else
                null,
            .mtp_prep = try ctx.createPipeline(&spv_mtp_prep, @sizeOf(MtpPrepPush)),
            .dflash_tap = try ctx.createPipeline(&spv_dflash_tap, @sizeOf(DflashTapPush)),
        };
    }

    // Each indirect record is eight u32s. The bins write disjoint token/expert
    // pairs within each phase, so they can run without intervening barriers.
    fn dispatchExperts(self: *const Pipelines, b: *vk_ctx.VkCtx.CmdBatch, comptime gate: bool, pc: *const anyopaque, buf: vk_ctx.GpuBuf, offset: u64) void {
        const first = offset + (if (gate) @as(u64, 4) else 16);
        b.dispatchIndirect(if (gate) self.moe_gate_up_gemm.? else self.moe_down_gemm.?, pc, buf, first);
        if (self.moe_tails) |tails| {
            for (tails, 1..) |tail, i| {
                b.dispatchIndirect(if (gate) tail.gate else tail.down, pc, buf, first + i * 32);
            }
        }
    }

    fn deinit(self: *const Pipelines, ctx: *const vk_ctx.VkCtx) void {
        ctx.destroyPipeline(self.qmm_affine8);
        ctx.destroyPipeline(self.qmm_affine8_s2);
        ctx.destroyPipeline(self.qmm_affine8_s3);
        ctx.destroyPipeline(self.qmm_affine8_s8);
        if (self.qmm_affine8_gemm) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.qmm_affine6);
        ctx.destroyPipeline(self.qmm_affine6_s12);
        ctx.destroyPipeline(self.qmm_affine6_s2);
        ctx.destroyPipeline(self.qmm_affine6_s3);
        ctx.destroyPipeline(self.embed_affine8);
        ctx.destroyPipeline(self.silu_mul);
        ctx.destroyPipeline(self.argmax);
        ctx.destroyPipeline(self.argmax_fast);
        ctx.destroyPipeline(self.cand_compact);
        ctx.destroyPipeline(self.hc_fuse);
        ctx.destroyPipeline(self.hc_norm_s3);
        if (self.hc_up_xmx16) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.hc_up_s2);
        ctx.destroyPipeline(self.hc_up_s3);
        ctx.destroyPipeline(self.hc_norm_down);
        ctx.destroyPipeline(self.hc_norm_down_s2);
        if (self.hc_up_gemm) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.ple_post);
        ctx.destroyPipeline(self.gdn_conv);
        ctx.destroyPipeline(self.gdn_delta);
        ctx.destroyPipeline(self.gdn_delta_p);
        if (self.gdn_delta_alu) |p| ctx.destroyPipeline(p);
        if (self.gdn_wy_prep_xmx) |p| ctx.destroyPipeline(p);
        if (self.gdn_chunk_xmx) |p| ctx.destroyPipeline(p);
        if (self.gdn_wy_prep_g13d) |p| ctx.destroyPipeline(p);
        if (self.gdn_chunk_g13d) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.rmsnorm_gated);
        ctx.destroyPipeline(self.attn_qk_rope);
        ctx.destroyPipeline(self.attn_qk_rope_q8);
        ctx.destroyPipeline(self.attn_sdpa);
        if (self.attn_sdpa_g13d) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.attn_sdpa_q8);
        if (self.attn_sdpa_q8_g13d) |p| ctx.destroyPipeline(p);
        if (self.attn_flash) |p| ctx.destroyPipeline(p);
        if (self.attn_flash_q8) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.moe_router);
        if (self.moe_router_gemm) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.moe_gate_up);
        ctx.destroyPipeline(self.moe_gate_up_s2);
        ctx.destroyPipeline(self.moe_down_combine);
        ctx.destroyPipeline(self.moe_down_fused);
        ctx.destroyPipeline(self.moe_down_fused_s2);
        ctx.destroyPipeline(self.sh_gate_up);
        ctx.destroyPipeline(self.sh_gate_up_s2);
        ctx.destroyPipeline(self.sh_gate_up_s3);
        ctx.destroyPipeline(self.moe_group);
        ctx.destroyPipeline(self.moe_gate_up_batched);
        ctx.destroyPipeline(self.moe_down_batched);
        if (self.moe_tails) |tails| {
            for (tails) |tail| {
                ctx.destroyPipeline(tail.gate);
                ctx.destroyPipeline(tail.down);
            }
        }
        if (self.moe_gate_up_gemm) |p| ctx.destroyPipeline(p);
        if (self.moe_down_gemm) |p| ctx.destroyPipeline(p);
        ctx.destroyPipeline(self.mtp_prep);
        ctx.destroyPipeline(self.dflash_tap);
    }
};

const ScratchLayout = struct {
    tok_ids: u64, // u32 [MAX_BATCH]
    hyper: u64, // bf16 [MAX_BATCH, 8192]
    hc_normed: u64, // bf16 [MAX_BATCH, 8192]
    hc_down_act: u64, // bf16 [MAX_BATCH, 256]
    hc_inject: u64, // f32 [MAX_BATCH, 4]
    mixed: u64, // bf16 [MAX_BATCH, 2048]

    // PLE scratch
    ple_emb: u64, // bf16 [MAX_BATCH, 2048] (written by zero-copy mmap before submit!)
    ple_key: u64, // bf16 [MAX_BATCH, 8192]
    ple_val: u64, // bf16 [MAX_BATCH, 2048]
    ple_gated: u64, // bf16 [MAX_BATCH, 8192]
    ple_conv_in: u64, // bf16 [MAX_BATCH, 8192]
    ple_conv_state: u64, // bf16 [MAX_SLOTS, 9, 8192]
    ple_conv_hist: u64, // bf16 [9 + MAX_BATCH, 8192]

    // GDN scratch
    gdn_qkv: u64, // bf16 [MAX_BATCH, 8192]
    gdn_qkv_silu: u64, // bf16 [MAX_BATCH, 8192]
    gdn_z: u64, // bf16 [MAX_BATCH, 4096]
    gdn_a: u64, // bf16 [MAX_BATCH, 32]
    gdn_b: u64, // bf16 [MAX_BATCH, 32]
    gdn_y: u64, // bf16 [MAX_BATCH, 4096]
    gdn_norm_out: u64, // bf16 [MAX_BATCH, 4096]
    gdn_sync: u64, // [0..1023]: u32 done_cnt[256]; [1024..]: f32 wg_sq[MAX_BATCH, 32, 16]
    block_out: u64, // bf16 [MAX_BATCH, 2048]

    // FullAttention scratch
    attn_qg: u64, // bf16 [MAX_BATCH, 8192]
    attn_q: u64, // bf16 [MAX_BATCH, 4096]
    attn_k: u64, // bf16 [MAX_BATCH, 512]
    attn_v: u64, // bf16 [MAX_BATCH, 512]
    attn_out: u64, // bf16 [MAX_BATCH, 4096]
    attn_split: u64, // f32 [512, 16, 260] GQA Split-KV partials (8.13 MiB; supports up to 128 splits for S<=4, 64 for S<=8, 32 for S<=16)

    // MoE + Shared Expert scratch
    router_logits: u64, // f32 [MAX_BATCH, 256]
    top8_idx: u64, // u32 [MAX_BATCH, 8]
    top8_w: u64, // f32 [MAX_BATCH, 8]
    moe_tile_expert: u64, // u32 [384]
    moe_tile_count: u64, // u32 [384]
    moe_tile_sk: u64, // u32 [384 * 32]
    moe_num_tiles: u64, // up to three 8-word indirect records (32, 16, 8 tokens)
    moe_mid: u64, // bf16 [MAX_BATCH, 8, 512]
    moe_down_tmp: u64, // bf16 [MAX_BATCH, 8, 2048]
    sh_gate_out: u64, // bf16 [MAX_BATCH, 512]
    sh_up_out: u64, // bf16 [MAX_BATCH, 512]
    sh_mid: u64, // bf16 [MAX_BATCH, 512]
    sh_out: u64, // bf16 [MAX_BATCH, 2048]
    sh_egate: u64, // bf16 [MAX_BATCH, 1]

    // Output logits & argmax
    logits_bf16: u64, // bf16 [MAX_BATCH, VOCAB]
    logits_f32: u64, // f32 [VOCAB]
    out_tok: u64, // u32 [MAX_BATCH]
    out_val: u64, // f32 [MAX_BATCH]
    argmax_part_val: u64, // f32 [MAX_BATCH, 64]
    argmax_part_idx: u64, // u32 [MAX_BATCH, 64]
    cand_cnt: u64, // u32 [MAX_BATCH]
    cand_ids: u64, // u32 [MAX_BATCH, MAX_GPU_CANDS]
    cand_vals: u64, // f32 [MAX_BATCH, MAX_GPU_CANDS]

    // Built-in MTP scratch
    mtp_hidden_in: u64, // bf16 [MAX_BATCH, HC_DIM]
    mtp_own_hidden: u64, // bf16 [HC_DIM]
    mtp_prev_tail: u64, // bf16 [HC_DIM]
    mtp_draft_toks: u64, // u32 [MAX_BATCH]
    mtp_spec_toks: u64, // u32 [MAX_BATCH] (GPU-built speculative MTP seed tokens!)
    step_ctrl: u64, // 64-byte aligned u32 slots: [+0]=pos, [+64]=mtp_pos, [+128]=mtp_pos_last (for pre-recorded CBs)
    multi_ctrl: u64, // multi-slot ctrl: [+0] pos[8], [+32] kv_off[8], [+96] gdn_st_off[8], [+160] gdn_cv_off[8], [+224] ple_off[8]
    total_size: u64,

    fn compute() ScratchLayout {
        return computeFor(MAX_BATCH, MAX_BATCH);
    }

    fn computeFor(B: u64, logits_rows: u64) ScratchLayout {
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: ScratchLayout = undefined;
        l.tok_ids = alloc(&off, B * 4);
        l.hyper = alloc(&off, B * HC_DIM * 2);
        l.hc_normed = alloc(&off, B * HC_DIM * 2);
        l.hc_down_act = alloc(&off, B * HC_LOWRANK * 2);
        l.hc_inject = alloc(&off, B * HC_COUNT * 4);
        l.mixed = alloc(&off, B * DIM * 2);

        l.ple_emb = alloc(&off, B * DIM * 2);
        l.ple_key = alloc(&off, B * HC_DIM * 2);
        l.ple_val = alloc(&off, B * DIM * 2);
        l.ple_gated = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_in = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_state = alloc(&off, MAX_SLOTS * 9 * HC_DIM * 2);
        l.ple_conv_hist = alloc(&off, (9 + B) * HC_DIM * 2);

        l.gdn_qkv = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = alloc(&off, B * GDN_NV * 2);
        l.gdn_b = alloc(&off, B * GDN_NV * 2);
        l.gdn_y = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_sync = alloc(&off, 1024 + @min(B, MAX_BATCH) * GDN_NV * 16 * 4);
        l.block_out = alloc(&off, B * DIM * 2);

        l.attn_qg = alloc(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = alloc(&off, B * ATTN_Q_DIM * 2);
        const split_slots: u64 = @max(@as(u64, @min(B, MAX_BATCH)) * 32, 4 * 128);
        l.attn_split = alloc(&off, split_slots * ATTN_NH * 260 * 4);

        l.router_logits = alloc(&off, B * NUM_EXPERTS * 4);
        l.top8_idx = alloc(&off, B * TOP_K * 4);
        l.top8_w = alloc(&off, B * TOP_K * 4);
        l.moe_tile_expert = alloc(&off, 512 * 4);
        l.moe_tile_count = alloc(&off, 512 * 4);
        l.moe_tile_sk = alloc(&off, 512 * 32 * 4);
        l.moe_num_tiles = alloc(&off, 3 * 32);
        l.moe_mid = alloc(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_down_tmp = alloc(&off, B * TOP_K * DIM * 2);
        l.sh_gate_out = alloc(&off, B * SHARED_INTER * 2);
        l.sh_up_out = alloc(&off, B * SHARED_INTER * 2);
        l.sh_mid = alloc(&off, B * SHARED_INTER * 2);
        l.sh_out = alloc(&off, B * DIM * 2);
        l.sh_egate = alloc(&off, B * 2);

        l.logits_bf16 = alloc(&off, logits_rows * VOCAB * 2);
        l.logits_f32 = alloc(&off, VOCAB * 4);
        l.out_tok = alloc(&off, logits_rows * 4);
        l.out_val = alloc(&off, logits_rows * 4);
        l.argmax_part_val = alloc(&off, logits_rows * 64 * 4);
        l.argmax_part_idx = alloc(&off, logits_rows * 64 * 4);
        l.cand_cnt = alloc(&off, logits_rows * 4);
        l.cand_ids = alloc(&off, logits_rows * MAX_GPU_CANDS * 4);
        l.cand_vals = alloc(&off, logits_rows * MAX_GPU_CANDS * 4);
        l.mtp_hidden_in = alloc(&off, B * HC_DIM * 2);
        l.mtp_own_hidden = alloc(&off, HC_DIM * 2);
        l.mtp_prev_tail = alloc(&off, HC_DIM * 2);
        l.mtp_draft_toks = alloc(&off, @min(B, MAX_BATCH) * 4);
        l.mtp_spec_toks = alloc(&off, @min(B, MAX_BATCH) * 4);
        l.step_ctrl = alloc(&off, 256);
        l.multi_ctrl = alloc(&off, 512);
        l.total_size = off;
        return l;
    }
};

const GdnCacheEntry = struct {
    conv_addr: u64, // bf16 [3, 8192]
    conv_off: usize,
    hist_addr: u64, // bf16 [3 + MAX_BATCH, 8192]
    hist_off: usize,
    state_addr: u64, // f32 [32, 128, 128] (2 MiB per layer -> 60 MiB total!)
    // Tiny speculative input cache (~256 KB/layer -> 7.8 MiB total vs 1,010 MiB snapshots in MLX!)
    spec_qkv_addr: u64, // bf16 [MAX_BATCH, 8192]
    spec_a_addr: u64, // bf16 [MAX_BATCH, 32]
    spec_b_addr: u64, // bf16 [MAX_BATCH, 32]
};

const AttnCacheEntry = struct {
    k_addr: u64, // bf16 [2, max_ctx, 256] or i8 [2, max_ctx, 256] when kv_q8
    v_addr: u64,
    k_scale_addr: u64 = 0, // f32 [2, max_ctx] when kv_q8
    v_scale_addr: u64 = 0,
    kv_stride: u32,
};

/// Online self-populating GLOBAL Hot-Expert VRAM Cache for discrete GPUs!
/// All available VRAM slots float freely across all 40x256 (layer, expert) pairs so high-skew layers
/// naturally claim more slots than flat layers. Each slot packs all 9 tensors contiguously (1.6875 MiB):
///   gate.{w,s,b} (512K+32K+32K), up.{w,s,b} (512K+32K+32K), down.{w,s,b} (512K+32K+32K).
/// Router phase=1 atomically counts hits[40][256] at zero cost; sync() promotes top global hot experts
/// into GDDR6X VRAM via ONE vkCmdCopyBuffer batch with 2x hysteresis + exponential aging.
const HotExpertCache = struct {
    const SLOT_BYTES: u64 = 0x1B0000; // 1,769,472 bytes (1.6875 MiB)
    const MAX_POOLS: usize = 64;
    const MAX_SLOTS_PER_POOL: usize = 2048; // 3.38 GiB/slab (< 4 GiB RADV maxBufferSize!)
    const ELASTIC_SLAB_SLOTS: usize = 152; // 256.5 MiB/slab for live VRAM shrink/grow on desktop GPUs
    const ELASTIC_SLAB_BYTES: u64 = ELASTIC_SLAB_SLOTS * SLOT_BYTES;
    const GROW_COOLDOWN_NS: u64 = 10 * std.time.ns_per_s;
    const MAX_TOTAL_SLOTS: usize = NUM_LAYERS * NUM_EXPERTS; // 10,240 (100% of all 40x256 experts!)
    const SLOTS_BYTES: u64 = NUM_LAYERS * NUM_EXPERTS * 8; // u64 direct BDA address (0 = RAM miss)
    const HITS_BYTES: u64 = NUM_LAYERS * NUM_EXPERTS * 4;
    const SLICE_SIZES = [9]u64{ 524288, 32768, 32768, 524288, 32768, 32768, 524288, 32768, 32768 };
    const SLICE_OFFS = [9]u64{ 0x000000, 0x080000, 0x088000, 0x090000, 0x110000, 0x118000, 0x120000, 0x1A0000, 0x1A8000 };
    const SLICE_NAMES = [9][]const u8{
        "gate_proj.weight", "gate_proj.scales", "gate_proj.biases",
        "up_proj.weight",   "up_proj.scales",   "up_proj.biases",
        "down_proj.weight", "down_proj.scales", "down_proj.biases",
    };

    const SrcSlice = struct { buf: vk_ctx.GpuBuf, off: u64 };
    const Resident = struct { l: u8, e: u16 }; // l == 0xFF -> free slot
    const PoolLoc = struct { pool_idx: u8, off: u64, addr: u64 };
    const ElasticAction = enum { none, shrink, grow };

    pools: [MAX_POOLS]vk_ctx.GpuBuf,
    pool_slot_counts: [MAX_POOLS]u32,
    num_pools: usize,
    total_vram_bytes: u64,
    meta_buf: vk_ctx.GpuBuf, // [0..SLOTS_BYTES): u64 slot_addrs (0=miss); [SLOTS_BYTES..): u32 hits
    total_slots: u32,
    elastic: bool,
    low_water_bytes: u64,
    high_water_bytes: u64,
    max_vram_bytes: ?u64,
    last_change_ns: u64,
    resident: [MAX_TOTAL_SLOTS]Resident,
    layer_src: [NUM_LAYERS][9]SrcSlice,

    fn slotLoc(self: *const HotExpertCache, global_slot: u32) PoolLoc {
        var rem = global_slot;
        for (0..self.num_pools) |pi| {
            const cnt = self.pool_slot_counts[pi];
            if (rem < cnt) {
                const off = @as(u64, rem) * SLOT_BYTES;
                return .{ .pool_idx = @intCast(pi), .off = off, .addr = self.pools[pi].addr + off };
            }
            rem -= cnt;
        }
        unreachable;
    }

    pub fn decideElasticAction(
        avail: u64,
        low_water: u64,
        high_water: u64,
        num_pools: usize,
        total_slots: u32,
        total_vram_bytes: u64,
        max_vram_bytes: ?u64,
        slab_bytes: u64,
        now_ns: u64,
        last_change_ns: u64,
        grow_cooldown_ns: u64,
    ) ElasticAction {
        if (avail < low_water and num_pools > 0) return .shrink;
        if (avail >= high_water and num_pools < MAX_POOLS and total_slots < MAX_TOTAL_SLOTS) {
            if (max_vram_bytes) |cap| {
                if (total_vram_bytes +| slab_bytes > cap) return .none;
            }
            if (last_change_ns == 0 or now_ns >= last_change_ns +| grow_cooldown_ns) {
                return .grow;
            }
        }
        return .none;
    }

    fn init(ctx: *const vk_ctx.VkCtx, store: *const weights.WeightStore) !?HotExpertCache {
        if (!ctx.info.is_discrete) return null;
        const elastic_env: ?bool = if (std.c.getenv("NANOVK_ELASTIC_CACHE")) |v| blk: {
            const s = std.mem.sliceTo(v, 0);
            break :blk !std.mem.eql(u8, s, "0");
        } else null;
        const elastic = ctx.info.has_mem_budget and (elastic_env orelse (store.compositor_reserve_bytes > 0));
        const slab_slots: usize = if (elastic) ELASTIC_SLAB_SLOTS else MAX_SLOTS_PER_POOL;

        const avail = store.remainingVramBudget();
        var want_slots: usize = @intCast(@min(avail / SLOT_BYTES, MAX_TOTAL_SLOTS));
        if (!elastic and want_slots == 0) return null;

        var pools: [MAX_POOLS]vk_ctx.GpuBuf = undefined;
        var pool_slot_counts: [MAX_POOLS]u32 = [_]u32{0} ** MAX_POOLS;
        var num_pools: usize = 0;
        var total_slots: usize = 0;
        var total_vram_bytes: u64 = 0;
        errdefer for (0..num_pools) |pi| ctx.freeBuf(pools[pi]);

        while (want_slots > 0 and num_pools < MAX_POOLS) {
            var chunk: usize = @min(want_slots, slab_slots);
            var got: ?vk_ctx.GpuBuf = null;
            while (chunk > 0) : (chunk -|= 16) {
                if (ctx.allocDeviceBuf(@as(u64, chunk) * SLOT_BYTES)) |buf| {
                    got = buf;
                    break;
                } else |_| {}
            }
            const buf = got orelse break;
            pools[num_pools] = buf;
            pool_slot_counts[num_pools] = @intCast(chunk);
            num_pools += 1;
            total_slots += chunk;
            total_vram_bytes += buf.size;
            want_slots -= chunk;
            if (chunk < slab_slots and want_slots > 0) break; // hit VRAM limit on partial slab
        }
        if (!elastic and total_slots == 0) return null;

        const meta_sz: u64 = SLOTS_BYTES + HITS_BYTES; // 120 KiB
        const meta_buf = try ctx.allocBuf(meta_sz);
        errdefer ctx.freeBuf(meta_buf);
        const slots_ptr: [*]u64 = @ptrCast(@alignCast(meta_buf.mapped));
        for (0..NUM_LAYERS * NUM_EXPERTS) |i| slots_ptr[i] = 0;
        const hits_ptr: [*]u32 = @ptrCast(@alignCast(meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));
        for (0..NUM_LAYERS * NUM_EXPERTS) |i| hits_ptr[i] = 0;

        const base_reserve: u64 = if (store.compositor_reserve_bytes > 0)
            store.compositor_reserve_bytes
        else
            1024 * 1024 * 1024;
        const low_water: u64 = @max(256 * 1024 * 1024, (base_reserve * 3) / 4);
        const high_water: u64 = low_water + ELASTIC_SLAB_BYTES + 256 * 1024 * 1024;
        const max_vram: ?u64 = if (store.explicit_vram_cap_bytes) |cap|
            (if (cap > store.vram_alloc_bytes) cap - store.vram_alloc_bytes else 0)
        else
            null;

        var hc = HotExpertCache{
            .pools = pools,
            .pool_slot_counts = pool_slot_counts,
            .num_pools = num_pools,
            .total_vram_bytes = total_vram_bytes,
            .meta_buf = meta_buf,
            .total_slots = @intCast(total_slots),
            .elastic = elastic,
            .low_water_bytes = low_water,
            .high_water_bytes = high_water,
            .max_vram_bytes = max_vram,
            .last_change_ns = 0,
            .resident = [_]Resident{.{ .l = 0xFF, .e = 0 }} ** MAX_TOTAL_SLOTS,
            .layer_src = undefined,
        };
        for (0..NUM_LAYERS) |l| {
            var name_buf: [160]u8 = undefined;
            for (0..9) |si| {
                const full = try std.fmt.bufPrint(&name_buf, "language_model.model.layers.{d}.mlp.switch_mlp.{s}", .{ l, SLICE_NAMES[si] });
                const t = try store.require(full);
                const bo = store.bufAndOff(t);
                hc.layer_src[l][si] = .{ .buf = bo.buf, .off = bo.off };
            }
        }
        return hc;
    }

    fn deinit(self: *const HotExpertCache, ctx: *const vk_ctx.VkCtx) void {
        ctx.freeBuf(self.meta_buf);
        for (0..self.num_pools) |pi| ctx.freeBuf(self.pools[pi]);
    }

    fn shrinkOneSlab(self: *HotExpertCache, ctx: *const vk_ctx.VkCtx) bool {
        if (self.num_pools == 0) return false;
        ctx.waitQueueIdle();
        const pi = self.num_pools - 1;
        const cnt = self.pool_slot_counts[pi];
        const start_slot: usize = @intCast(self.total_slots - cnt);
        const end_slot: usize = @intCast(self.total_slots);
        const slots_all: [*]u64 = @ptrCast(@alignCast(self.meta_buf.mapped));
        for (start_slot..end_slot) |s| {
            const r = self.resident[s];
            if (r.l != 0xFF) {
                slots_all[@as(usize, r.l) * NUM_EXPERTS + r.e] = 0;
                self.resident[s] = .{ .l = 0xFF, .e = 0 };
            }
        }
        const freed_bytes = self.pools[pi].size;
        ctx.freeBuf(self.pools[pi]);
        self.total_vram_bytes -= freed_bytes;
        self.total_slots -= cnt;
        self.pool_slot_counts[pi] = 0;
        self.num_pools -= 1;
        return true;
    }

    fn growOneSlab(self: *HotExpertCache, ctx: *const vk_ctx.VkCtx) bool {
        if (self.num_pools >= MAX_POOLS or self.total_slots >= MAX_TOTAL_SLOTS) return false;
        const rem_slots: usize = MAX_TOTAL_SLOTS - @as(usize, self.total_slots);
        var chunk: usize = @min(ELASTIC_SLAB_SLOTS, rem_slots);
        if (self.max_vram_bytes) |cap| {
            if (cap <= self.total_vram_bytes) return false;
            const cap_slots: usize = @intCast((cap - self.total_vram_bytes) / SLOT_BYTES);
            chunk = @min(chunk, cap_slots);
        }
        if (chunk == 0) return false;
        const buf = ctx.allocDeviceBuf(@as(u64, chunk) * SLOT_BYTES) catch return false;
        const old_total: usize = @intCast(self.total_slots);
        self.pools[self.num_pools] = buf;
        self.pool_slot_counts[self.num_pools] = @intCast(chunk);
        self.num_pools += 1;
        self.total_slots += @intCast(chunk);
        self.total_vram_bytes += buf.size;
        for (old_total..@as(usize, self.total_slots)) |s| {
            self.resident[s] = .{ .l = 0xFF, .e = 0 };
        }
        return true;
    }

    /// Dynamically shrinks or grows HotExpertCache slabs based on live VK_EXT_memory_budget VRAM pressure.
    /// Must only be called when no GPU command buffer is in flight (idle poll loop or between requests).
    /// Returns slab count delta (<0 shrunk, >0 grown, 0 unchanged).
    fn rebalance(self: *HotExpertCache, ctx: *const vk_ctx.VkCtx, now_ns: u64) i32 {
        if (!self.elastic) return 0;
        var avail = ctx.queryDeviceLocalAvail() orelse return 0;
        const action = decideElasticAction(
            avail,
            self.low_water_bytes,
            self.high_water_bytes,
            self.num_pools,
            self.total_slots,
            self.total_vram_bytes,
            self.max_vram_bytes,
            ELASTIC_SLAB_BYTES,
            now_ns,
            self.last_change_ns,
            GROW_COOLDOWN_NS,
        );
        switch (action) {
            .none => return 0,
            .shrink => {
                const before_slots = self.total_slots;
                const before_bytes = self.total_vram_bytes;
                var shrunk: i32 = 0;
                while (shrunk < 4 and avail < self.low_water_bytes and self.num_pools > 0) {
                    if (!self.shrinkOneSlab(ctx)) break;
                    shrunk += 1;
                    avail = ctx.queryDeviceLocalAvail() orelse break;
                }
                if (shrunk > 0) {
                    self.last_change_ns = now_ns;
                    const freed_mib = @as(f64, @floatFromInt(before_bytes - self.total_vram_bytes)) / (1024.0 * 1024.0);
                    std.debug.print("[vram-elastic] shrink -{d} slab(s) (-{d:.0} MiB): {d} -> {d} hot slots ({d:.2} GiB VRAM, avail={d} MiB)\n", .{
                        shrunk,
                        freed_mib,
                        before_slots,
                        self.total_slots,
                        @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                        avail / (1024 * 1024),
                    });
                }
                return -shrunk;
            },
            .grow => {
                const before_slots = self.total_slots;
                const before_bytes = self.total_vram_bytes;
                self.last_change_ns = now_ns; // back off cooldown even if alloc fails
                if (!self.growOneSlab(ctx)) return 0;
                avail = ctx.queryDeviceLocalAvail() orelse avail;
                const added_mib = @as(f64, @floatFromInt(self.total_vram_bytes - before_bytes)) / (1024.0 * 1024.0);
                std.debug.print("[vram-elastic] grow +1 slab (+{d:.0} MiB): {d} -> {d} hot slots ({d:.2} GiB VRAM, avail={d} MiB)\n", .{
                    added_mib,
                    before_slots,
                    self.total_slots,
                    @as(f64, @floatFromInt(self.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    avail / (1024 * 1024),
                });
                return 1;
            },
        }
    }

    fn slotsAddr(self: *const HotExpertCache, l: usize) u64 {
        return self.meta_buf.addr + @as(u64, l) * NUM_EXPERTS * 8;
    }

    fn hitsAddr(self: *const HotExpertCache, l: usize) u64 {
        return self.meta_buf.addr + SLOTS_BYTES + @as(u64, l) * NUM_EXPERTS * 4;
    }

    fn poolAddr(_: *const HotExpertCache, _: usize) u64 {
        return 0;
    }

    /// Promotes the hottest global (layer, expert) pairs into VRAM in ONE batched GPU transfer (2x hysteresis + aging).
    fn sync(self: *HotExpertCache, ctx: *const vk_ctx.VkCtx) !u32 {
        const n_slots: usize = self.total_slots;
        if (n_slots == 0) return 0;
        const slots_all: [*]u64 = @ptrCast(@alignCast(self.meta_buf.mapped));
        const hits_all: [*]u32 = @ptrCast(@alignCast(self.meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));

        // Exponential aging: keep hit counts bounded <= 128 so long prefills never freeze decode expert promotion!
        var max_hit: u32 = 0;
        for (0..NUM_LAYERS * NUM_EXPERTS) |i| {
            if (hits_all[i] > max_hit) max_hit = hits_all[i];
        }
        while (max_hit > 128) {
            for (0..NUM_LAYERS * NUM_EXPERTS) |i| hits_all[i] >>= 1;
            max_hit >>= 1;
        }

        // Collect all non-resident candidates with hits > 0
        const Cand = struct { l: u8, e: u16, hits: u32 };
        var cands: [NUM_LAYERS * NUM_EXPERTS]Cand = undefined;
        var n_cands: usize = 0;
        for (0..NUM_LAYERS) |l| {
            const base = l * NUM_EXPERTS;
            for (0..NUM_EXPERTS) |e| {
                const h = hits_all[base + e];
                if (h > 0 and slots_all[base + e] == 0) {
                    cands[n_cands] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                    n_cands += 1;
                }
            }
        }
        if (n_cands == 0) return 0;

        std.mem.sort(Cand, cands[0..n_cands], {}, struct {
            fn gt(_: void, a: Cand, b: Cand) bool {
                return a.hits > b.hits;
            }
        }.gt);

        // Sort current VRAM slots ascending by hits (free slots = 0 first!) for O(n_slots) victim matching
        const SlotRank = struct { slot: u16, hits: u32 };
        var ranks: [MAX_TOTAL_SLOTS]SlotRank = undefined;
        for (0..n_slots) |s| {
            const r = self.resident[s];
            const h: u32 = if (r.l == 0xFF) 0 else hits_all[@as(usize, r.l) * NUM_EXPERTS + r.e];
            ranks[s] = .{ .slot = @intCast(s), .hits = h };
        }
        std.mem.sort(SlotRank, ranks[0..n_slots], {}, struct {
            fn lt(_: void, a: SlotRank, b: SlotRank) bool {
                return a.hits < b.hits;
            }
        }.lt);

        const Promo = struct { slot: u16, old_l: u8, old_e: u16, new_l: u8, new_e: u16 };
        var promos: [MAX_TOTAL_SLOTS]Promo = undefined;
        var n_promos: usize = 0;
        const limit = @min(n_cands, n_slots);
        for (0..limit) |i| {
            const c = cands[i];
            const rk = ranks[i];
            const old = self.resident[rk.slot];
            if (old.l != 0xFF and c.hits < rk.hits * 2 + 2) break;
            promos[n_promos] = .{ .slot = rk.slot, .old_l = old.l, .old_e = old.e, .new_l = c.l, .new_e = c.e };
            n_promos += 1;
        }
        if (n_promos == 0) return 0;

        var b = ctx.batch();
        try b.begin();
        for (promos[0..n_promos]) |pr| {
            const loc = self.slotLoc(pr.slot);
            const dst_buf = self.pools[loc.pool_idx];
            for (0..9) |si| {
                const src = self.layer_src[pr.new_l][si];
                const sz = SLICE_SIZES[si];
                b.copyBuf(src.buf, src.off + @as(u64, pr.new_e) * sz, dst_buf, loc.off + SLICE_OFFS[si], sz);
            }
        }
        try b.submitAndWait();

        for (promos[0..n_promos]) |pr| {
            const loc = self.slotLoc(pr.slot);
            if (pr.old_l != 0xFF) slots_all[@as(usize, pr.old_l) * NUM_EXPERTS + pr.old_e] = 0;
            slots_all[@as(usize, pr.new_l) * NUM_EXPERTS + pr.new_e] = loc.addr;
            self.resident[pr.slot] = .{ .l = pr.new_l, .e = pr.new_e };
        }
        return @intCast(n_promos);
    }

    fn hitRatePct(self: *const HotExpertCache) f64 {
        const slots_all: [*]const u64 = @ptrCast(@alignCast(self.meta_buf.mapped));
        const hits_all: [*]const u32 = @ptrCast(@alignCast(self.meta_buf.mapped + @as(usize, @intCast(SLOTS_BYTES))));
        var total: u64 = 0;
        var cached: u64 = 0;
        for (0..NUM_LAYERS * NUM_EXPERTS) |i| {
            total += hits_all[i];
            if (slots_all[i] != 0) cached += hits_all[i];
        }
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(cached)) * 100.0 / @as(f64, @floatFromInt(total));
    }
};

pub const Qwen4Model = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    store: weights.WeightStore,
    ple_table: PleMmapTable,
    pipes: Pipelines,
    scratch: vk_ctx.GpuBuf,
    vram_scratch: ?vk_ctx.GpuBuf,
    sl: ScratchLayout,
    prefill_scratch: ?vk_ctx.GpuBuf,
    prefill_io: ?vk_ctx.GpuBuf,
    psl: ScratchLayout,

    gdn_state_slab: vk_ctx.GpuBuf, // (num_slots + 1) x 60 MiB (slot 0 ping-pong 0..1; slots 1..N-1 at 2..N)
    gdn_state_stride: u64, // 60 MiB (offset between state banks)
    gdn_state_buf_idx: u1, // active GDN state buffer half for slot 0 (0 or 1)
    gdn_state_override_off: u64 = 0, // non-zero during prefillSlot(slot > 0)
    gdn_conv_slab: vk_ctx.GpuBuf, // num_slots x conv states + histories + tiny spec qkv/a/b
    conv_slot_stride: u64 = 0,
    attn_kv_slab: vk_ctx.GpuBuf, // num_slots x 10 x [K, V (+ K_sc, V_sc if Q8_0)]
    kv_slot_stride: u64 = 0,
    num_slots: u32 = 1,
    slot_pos: [MAX_SLOTS]u32 = [_]u32{0} ** MAX_SLOTS,
    slot_high_water: [MAX_SLOTS]u32 = [_]u32{0} ** MAX_SLOTS,
    mtp_high_water: u32 = 0,
    slot_ple_prev: [MAX_SLOTS][2]u32 = [_][2]u32{.{ EOS_TOKEN_ID, EOS_TOKEN_ID }} ** MAX_SLOTS,
    one_kv_data_sz: u64, // byte size of K or V data per layer
    one_kv_sc_sz: u64, // byte size of K or V f32 scales per layer (0 if BF16)
    per_layer_kv_sz: u64, // 2*one_kv_data_sz + 2*one_kv_sc_sz
    gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry,
    attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry,
    mtp_kv_slab: ?vk_ctx.GpuBuf,
    mtp_kv_cache: AttnCacheEntry,
    mtp: ?MtpWeights,
    mtp_pos: u32,
    hot_cache: ?HotExpertCache,

    embed_tokens: QuantLinear,
    final_mixer: HcWeights,
    lm_head: QuantLinear,
    ple: PleWeights,
    layers: [NUM_LAYERS]LayerWeights,

    ple_prev_toks: [2]u32,
    ple_tok_hist: [2 + MAX_BATCH]u32,
    ple_prefetch_next: ?[]const u32 = null,
    max_ctx: u32,
    kv_q8: bool = false,
    pos: u32,
    cand_delta: f32 = 0.0,
    dflash_tap_addr: u64 = 0,
    // Pre-recorded reusable command buffers: [mode: 0=S1 plain, 1=S2 verify+draft1][gdn_buf_idx: 0..1][split_bucket: 0..5]
    step_cbs: [2][2][6]StepCbSlot = std.mem.zeroes([2][2][6]StepCbSlot),
    // Pre-recorded reusable multi-slot command buffers: [B-1: 0..MAX_SLOTS-1][split_bucket: 0..5]
    multi_cbs: [MAX_SLOTS][6]StepCbSlot = std.mem.zeroes([MAX_SLOTS][6]StepCbSlot),

    const StepCbSlot = struct {
        cb: vk_ctx.vk.VkCommandBuffer = null,
        dispatches: u32 = 0,
        barriers: u32 = 0,
        cand_delta: f32 = -1.0,
        mtp_bk: u8 = 255,
    };

    const MAX_SPLIT_SLOTS: u32 = 512;

    fn splitBucket(self: *const Qwen4Model, p: u32, S: u32) usize {
        if (self.ctx.info.is_discrete) {
            if (p >= 32768) return 5;
            if (p >= 8192) return 4;
            if (p >= 2048) return 3;
            if (p >= 768) return 2;
            if (p >= 256) return 1;
            return 0;
        }
        if (p < 1024) return 0;
        if (self.ctx.info.has_apple_frag_rc) {
            if (S == 1) {
                if (p >= 16384) return 4;
                if (p >= 4096) return 3;
                if (p >= 2048) return 2;
                return 1;
            }
            if (S == 2) {
                if (p >= 16384) return 4;
                if (p >= 4096) return 3;
                if (p >= 2048) return 2;
                return 1;
            }
            if (p >= 2048) return 2;
            return 1;
        }
        if (S == 1) {
            if (p >= 8192) return 3;
            if (p >= 2048) return 2;
            return 1;
        }
        if (S == 2) {
            if (p >= 4096) return 2;
            return 1;
        }
        if (p >= 2048) return 2;
        return 1;
    }

    fn sdpaNumSplits(self: *const Qwen4Model, pos0: u32, S: u32) u32 {
        const s_clamped: u32 = @max(S, 1);
        const cap: u32 = @min(@as(u32, 128), MAX_SPLIT_SLOTS / s_clamped);
        if (self.ctx.info.is_discrete) {
            const want: u32 = if (pos0 >= 32768) 128 else if (pos0 >= 8192) 64 else if (pos0 >= 2048) 32 else if (pos0 >= 768) 16 else 8;
            return @min(want, cap);
        }
        if (self.ctx.info.has_apple_frag_rc) {
            const want: u32 = if (S <= 2)
                (if (pos0 >= 16384) 128 else if (pos0 >= 4096) 64 else if (pos0 >= 2048) 32 else 16)
            else
                (if (pos0 >= 2048) 32 else 16);
            return @min(want, cap);
        }
        const want: u32 = if (S == 1)
            (if (pos0 >= 8192) 64 else if (pos0 >= 2048) 32 else 16)
        else if (S == 2)
            (if (pos0 >= 4096) 32 else 16)
        else
            (if (pos0 >= 2048) 24 else 16);
        return @min(want, cap);
    }

    fn loadQuant(store: *const weights.WeightStore, comptime fmt: []const u8, args: anytype) !QuantLinear {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, fmt, args);
        const wk = try std.fmt.bufPrint(&b2, "{s}.weight", .{p});
        const w = (try store.require(wk)).addr;
        const sk = try std.fmt.bufPrint(&b2, "{s}.scales", .{p});
        const s = (try store.require(sk)).addr;
        const bk = try std.fmt.bufPrint(&b2, "{s}.biases", .{p});
        const b = (try store.require(bk)).addr;
        return .{ .w = w, .s = s, .b = b };
    }

    fn loadFoldedNorm(store: *const weights.WeightStore, comptime fmt: []const u8, args: anytype) !u64 {
        const t = try store.requireFmt(fmt, args);
        try foldOneInPlace(store, t);
        return t.addr;
    }

    fn loadHc(store: *const weights.WeightStore, comptime prefix_fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
        var b1: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
        return .{
            .hc_norm = try loadFoldedNorm(store, "{s}.hc_norm.weight", .{p}),
            .down = try loadQuant(store, "{s}.input_mix_weight_down", .{p}),
            .up = try loadQuant(store, "{s}.input_mix_weight_up", .{p}),
            .inject = if (has_inject) try loadQuant(store, "{s}.block_inject_weight", .{p}) else .{ .w = 0, .s = 0, .b = 0 },
        };
    }

    pub fn init(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, model_dir: []const u8, max_ctx: u32) !Qwen4Model {
        return initOpts(allocator, ctx, model_dir, max_ctx, false);
    }

    pub fn initOpts(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, model_dir: []const u8, max_ctx: u32, load_mtp: bool) !Qwen4Model {
        const env_q8 = std.c.getenv("NANOVK_KV_Q8") != null;
        return initOptsFull(allocator, ctx, model_dir, max_ctx, load_mtp, env_q8);
    }

    pub fn initOptsFull(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, model_dir: []const u8, max_ctx: u32, load_mtp: bool, kv_q8_arg: bool) !Qwen4Model {
        return initOptsSlots(allocator, ctx, model_dir, max_ctx, load_mtp, kv_q8_arg, 1);
    }

    pub fn initOptsSlots(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, model_dir: []const u8, max_ctx: u32, load_mtp: bool, kv_q8_arg: bool, num_slots_arg: u32) !Qwen4Model {
        const num_slots: u32 = @max(@as(u32, 1), @min(num_slots_arg, MAX_SLOTS));
        // Default to symmetric Q8_0 KV on discrete GPUs and <=24 GiB UMA heaps (unless NANOVK_KV_BF16=1)
        const low_mem_uma = !ctx.info.is_discrete and ctx.info.device_local_bytes <= 24 * 1024 * 1024 * 1024;
        const kv_q8 = (kv_q8_arg or (std.c.getenv("NANOVK_KV_Q8") != null) or ctx.info.is_discrete or low_mem_uma) and (std.c.getenv("NANOVK_KV_BF16") == null);
        const one_kv_data_sz: u64 = (@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * (if (kv_q8) @as(u64, 1) else @as(u64, 2)) + 255) & ~@as(u64, 255);
        const one_kv_sc_sz: u64 = if (kv_q8) ((@as(u64, ATTN_NKV) * max_ctx * 4 + 255) & ~@as(u64, 255)) else 0;
        const per_layer_kv_sz: u64 = 2 * one_kv_data_sz + 2 * one_kv_sc_sz;
        const kv_layers: u64 = @as(u64, num_slots) * NUM_ATTN_LAYERS + (if (load_mtp) @as(u64, 1) else 0);
        const vram_reserve: u64 = kv_layers * per_layer_kv_sz + (@as(u64, num_slots) * 80 + 464) * 1024 * 1024;
        var store = weights.WeightStore.initWithReserve(allocator, ctx, vram_reserve);
        // Auto-select full-VRAM vs HotExpertCache on discrete GPUs:
        // Qwen4 trunk + MTP + all 40x256 routed MoE weights need ~19.5 GiB (excl. 515 MiB embed_tokens & 11.9 GiB mmap PLE).
        // When VRAM budget after KV/GDN/scratch reserve >= 20.0 GiB (e.g. 24-32+ GiB RTX 5090),
        // load 100% of switch_mlp directly into VRAM (zero RAM duplicate, zero HotExpertCache warmup/PCIe misses).
        // Override with NANOVK_HOT_CACHE=1 (force HotExpertCache) or NANOVK_HOT_CACHE=0 (force full VRAM).
        const full_model_vram_min: u64 = 20 * 1024 * 1024 * 1024;
        const force_hot_cache: ?bool = if (std.c.getenv("NANOVK_HOT_CACHE")) |v| blk: {
            const s = std.mem.sliceTo(v, 0);
            break :blk !std.mem.eql(u8, s, "0");
        } else null;
        store.keep_trunk_moe_in_ram = if (ctx.info.is_discrete)
            (force_hot_cache orelse (store.vram_budget_bytes < full_model_vram_min))
        else
            false;
        errdefer store.deinit();

        // Skip vision tower, 11.9 GiB PLE shards (zero-copy mmap'd!), and optionally built-in MTP head
        const skip_no_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
            "mtp.",
            "model.mtp.",
            "language_model.mtp.",
        };
        const skip_with_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
        };
        const skip_prefixes: []const []const u8 = if (load_mtp) &skip_with_mtp else &skip_no_mtp;
        const skip_substrs = [_][]const u8{
            ".ngram_embedding.shards.",
            ".indexer.",
        };
        const loaded = try store.loadShardedDirMultiFilter(model_dir, skip_prefixes, &skip_substrs);
        if (ctx.info.is_discrete) {
            std.debug.print("Qwen4 loaded {d} tensors ({d:.2} GiB total: {d:.2} GiB VRAM/{d} slabs + {d:.2} GiB RAM/{d} slabs; PLE zero-copy mmap'd{s})\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.vram_slabs.items.len,
                @as(f64, @floatFromInt(store.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.slabs.items.len,
                if (load_mtp) "; MTP enabled" else "",
            });
        } else {
            std.debug.print("Qwen4 loaded {d} tensors ({d:.2} GiB across {d} UMA slabs; PLE zero-copy mmap'd{s})\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.slabs.items.len,
                if (load_mtp) "; MTP enabled" else "",
            });
        }

        var ple_table = try PleMmapTable.init(allocator, model_dir, &store);
        errdefer ple_table.deinit();

        const pipes = try Pipelines.init(ctx);
        errdefer pipes.deinit(ctx);

        const sl = ScratchLayout.compute();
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

        const embed_tokens = try loadQuant(&store, "language_model.model.embed_tokens", .{});
        const final_mixer = try loadHc(&store, "language_model.model.hyper_connection_mixer", .{}, false);
        const lm_head = try loadQuant(&store, "language_model.lm_head", .{});

        const ple = PleWeights{
            .key_proj = try loadQuant(&store, "language_model.model.layers.1.ple.key_proj", .{}),
            .value_proj = try loadQuant(&store, "language_model.model.layers.1.ple.value_proj", .{}),
            .norm_key = try loadFoldedNorm(&store, "language_model.model.layers.1.ple.norm_key.weight", .{}),
            .norm_query = try loadFoldedNorm(&store, "language_model.model.layers.1.ple.norm_query.weight", .{}),
            .norm_conv = try loadFoldedNorm(&store, "language_model.model.layers.1.ple.norm_conv.weight", .{}),
            .conv1d_w = (try store.require("language_model.model.layers.1.ple.conv1d.weight")).addr,
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        for (0..NUM_LAYERS) |i| {
            const is_full = (i % 4 == 3);
            var lw: LayerWeights = std.mem.zeroes(LayerWeights);
            lw.is_full_attn = is_full;
            lw.has_ple = (i == 1);
            if (is_full) {
                lw.attn_idx = attn_i;
                attn_i += 1;
            } else {
                lw.gdn_idx = gdn_i;
                gdn_i += 1;
            }

            lw.attn_hc = try loadHc(&store, "language_model.model.layers.{d}.attn_hyper_connection", .{i}, true);
            lw.mlp_hc = try loadHc(&store, "language_model.model.layers.{d}.mlp_hyper_connection", .{i}, true);

            if (!is_full) {
                lw.in_proj_qkv = try loadQuant(&store, "language_model.model.layers.{d}.linear_attn.in_proj_qkv", .{i});
                lw.in_proj_z = try loadQuant(&store, "language_model.model.layers.{d}.linear_attn.in_proj_z", .{i});
                lw.in_proj_a = try loadQuant(&store, "language_model.model.layers.{d}.linear_attn.in_proj_a", .{i});
                lw.in_proj_b = try loadQuant(&store, "language_model.model.layers.{d}.linear_attn.in_proj_b", .{i});
                lw.out_proj_gdn = try loadQuant(&store, "language_model.model.layers.{d}.linear_attn.out_proj", .{i});
                lw.gdn_conv_w = (try store.requireFmt("language_model.model.layers.{d}.linear_attn.conv1d.weight", .{i})).addr;
                lw.gdn_A_log = (try store.requireFmt("language_model.model.layers.{d}.linear_attn.A_log", .{i})).addr;
                lw.gdn_dt_bias = (try store.requireFmt("language_model.model.layers.{d}.linear_attn.dt_bias", .{i})).addr;
                // NOTE: linear_attn.norm.weight is NOT folded!
                lw.gdn_norm_w = (try store.requireFmt("language_model.model.layers.{d}.linear_attn.norm.weight", .{i})).addr;
            } else {
                lw.q_proj = try loadQuant(&store, "language_model.model.layers.{d}.self_attn.q_proj", .{i});
                lw.k_proj = try loadQuant(&store, "language_model.model.layers.{d}.self_attn.k_proj", .{i});
                lw.v_proj = try loadQuant(&store, "language_model.model.layers.{d}.self_attn.v_proj", .{i});
                lw.o_proj = try loadQuant(&store, "language_model.model.layers.{d}.self_attn.o_proj", .{i});
                lw.q_norm = try loadFoldedNorm(&store, "language_model.model.layers.{d}.self_attn.q_norm.weight", .{i});
                lw.k_norm = try loadFoldedNorm(&store, "language_model.model.layers.{d}.self_attn.k_norm.weight", .{i});
            }

            lw.router_w = (try store.requireFmt("language_model.model.layers.{d}.mlp.gate.weight", .{i})).addr;
            lw.sw_gate = try loadQuant(&store, "language_model.model.layers.{d}.mlp.switch_mlp.gate_proj", .{i});
            lw.sw_up = try loadQuant(&store, "language_model.model.layers.{d}.mlp.switch_mlp.up_proj", .{i});
            lw.sw_down = try loadQuant(&store, "language_model.model.layers.{d}.mlp.switch_mlp.down_proj", .{i});
            lw.sh_gate = try loadQuant(&store, "language_model.model.layers.{d}.mlp.shared_expert.gate_proj", .{i});
            lw.sh_up = try loadQuant(&store, "language_model.model.layers.{d}.mlp.shared_expert.up_proj", .{i});
            lw.sh_down = try loadQuant(&store, "language_model.model.layers.{d}.mlp.shared_expert.down_proj", .{i});
            lw.sh_expert_gate = try loadQuant(&store, "language_model.model.layers.{d}.mlp.shared_expert_gate", .{i});

            layers[i] = lw;
        }

        // Allocate multi-slot GDN state slab: (num_slots + 1) x 60 MiB (slot 0 ping-pong 0..1; slots 1..N-1 at 2..N)
        const one_state_sz: u64 = (@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4 + 255) & ~@as(u64, 255);
        const gdn_state_stride: u64 = NUM_GDN_LAYERS * one_state_sz;
        const gdn_state_slab = try ctx.allocDeviceBuf((@as(u64, num_slots) + 1) * gdn_state_stride);
        errdefer ctx.freeBuf(gdn_state_slab);
        try ctx.zeroBuf(gdn_state_slab, 0, gdn_state_slab.size);

        // Allocate multi-slot GDN conv + rollback history + tiny spec input slab
        const conv_sz: u64 = (3 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const hist_sz: u64 = ((3 + MAX_BATCH) * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const sqkv_sz: u64 = (@as(u64, MAX_BATCH) * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const sab_sz: u64 = (@as(u64, MAX_BATCH) * GDN_NV * 2 + 255) & ~@as(u64, 255);
        const per_gdn_conv = conv_sz + hist_sz + sqkv_sz + 2 * sab_sz;
        const conv_slot_stride: u64 = NUM_GDN_LAYERS * per_gdn_conv;
        const gdn_conv_slab = try ctx.allocDeviceBuf(@as(u64, num_slots) * conv_slot_stride);
        errdefer ctx.freeBuf(gdn_conv_slab);
        try ctx.zeroBuf(gdn_conv_slab, 0, gdn_conv_slab.size);

        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        for (0..NUM_GDN_LAYERS) |idx| {
            var o = idx * per_gdn_conv;
            const c_off: usize = @intCast(o);
            const c_addr = gdn_conv_slab.addr + o;
            o += conv_sz;
            const h_off: usize = @intCast(o);
            const h_addr = gdn_conv_slab.addr + o;
            o += hist_sz;
            const sq_addr = gdn_conv_slab.addr + o;
            o += sqkv_sz;
            const sa_addr = gdn_conv_slab.addr + o;
            o += sab_sz;
            const sb_addr = gdn_conv_slab.addr + o;

            gdn_caches[idx] = .{
                .conv_addr = c_addr,
                .conv_off = c_off,
                .hist_addr = h_addr,
                .hist_off = h_off,
                .state_addr = gdn_state_slab.addr + idx * one_state_sz,
                .spec_qkv_addr = sq_addr,
                .spec_a_addr = sa_addr,
                .spec_b_addr = sb_addr,
            };
        }

        // Allocate FullAttention KV slab (num_slots x 10 layers; BF16 or Q8_0)
        const kv_slot_stride: u64 = NUM_ATTN_LAYERS * per_layer_kv_sz;
        const attn_kv_slab = try ctx.allocDeviceBuf(@as(u64, num_slots) * kv_slot_stride);
        errdefer ctx.freeBuf(attn_kv_slab);
        try ctx.zeroBuf(attn_kv_slab, 0, attn_kv_slab.size);

        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        for (0..NUM_ATTN_LAYERS) |idx| {
            const lb = attn_kv_slab.addr + idx * per_layer_kv_sz;
            attn_caches[idx] = .{
                .k_addr = lb,
                .v_addr = lb + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) lb + 2 * one_kv_data_sz else 0,
                .v_scale_addr = if (kv_q8) lb + 2 * one_kv_data_sz + one_kv_sc_sz else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        var mtp_opt: ?MtpWeights = null;
        var mtp_kv_slab: ?vk_ctx.GpuBuf = null;
        var mtp_kv_cache = AttnCacheEntry{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0, .kv_stride = max_ctx * ATTN_HD };
        if (load_mtp) {
            var mlw: LayerWeights = std.mem.zeroes(LayerWeights);
            mlw.is_full_attn = true;
            mlw.attn_hc = try loadHc(&store, "mtp.layers.0.attn_hyper_connection", .{}, true);
            mlw.mlp_hc = try loadHc(&store, "mtp.layers.0.mlp_hyper_connection", .{}, true);
            mlw.q_proj = try loadQuant(&store, "mtp.layers.0.self_attn.q_proj", .{});
            mlw.k_proj = try loadQuant(&store, "mtp.layers.0.self_attn.k_proj", .{});
            mlw.v_proj = try loadQuant(&store, "mtp.layers.0.self_attn.v_proj", .{});
            mlw.o_proj = try loadQuant(&store, "mtp.layers.0.self_attn.o_proj", .{});
            mlw.q_norm = try loadFoldedNorm(&store, "mtp.layers.0.self_attn.q_norm.weight", .{});
            mlw.k_norm = try loadFoldedNorm(&store, "mtp.layers.0.self_attn.k_norm.weight", .{});
            mlw.router_w = (try store.require("mtp.layers.0.mlp.gate.weight")).addr;
            mlw.sw_gate = try loadQuant(&store, "mtp.layers.0.mlp.switch_mlp.gate_proj", .{});
            mlw.sw_up = try loadQuant(&store, "mtp.layers.0.mlp.switch_mlp.up_proj", .{});
            mlw.sw_down = try loadQuant(&store, "mtp.layers.0.mlp.switch_mlp.down_proj", .{});
            mlw.sh_gate = try loadQuant(&store, "mtp.layers.0.mlp.shared_expert.gate_proj", .{});
            mlw.sh_up = try loadQuant(&store, "mtp.layers.0.mlp.shared_expert.up_proj", .{});
            mlw.sh_down = try loadQuant(&store, "mtp.layers.0.mlp.shared_expert.down_proj", .{});
            mlw.sh_expert_gate = try loadQuant(&store, "mtp.layers.0.mlp.shared_expert_gate", .{});

            mtp_opt = MtpWeights{
                .pre_fc_norm_embedding = try loadFoldedNorm(&store, "mtp.pre_fc_norm_embedding.weight", .{}),
                .pre_fc_norm_hidden = try loadFoldedNorm(&store, "mtp.pre_fc_norm_hidden.weight", .{}),
                .fc_embedding = try loadQuant(&store, "mtp.fc_embedding", .{}),
                .fc_hidden = try loadQuant(&store, "mtp.fc_hidden", .{}),
                .layer = mlw,
                .final_mixer = try loadHc(&store, "mtp.hyper_connection_mixer", .{}, false),
            };
            const mkv = try ctx.allocDeviceBuf(per_layer_kv_sz);
            try ctx.zeroBuf(mkv, 0, mkv.size);
            mtp_kv_slab = mkv;
            mtp_kv_cache = .{
                .k_addr = mkv.addr,
                .v_addr = mkv.addr + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) mkv.addr + 2 * one_kv_data_sz else 0,
                .v_scale_addr = if (kv_q8) mkv.addr + 2 * one_kv_data_sz + one_kv_sc_sz else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        const total_kv_mib = @as(f64, @floatFromInt(kv_layers * per_layer_kv_sz)) / (1024.0 * 1024.0);
        std.debug.print("  KV cache: {s} ({d:.1} MiB @ max_ctx={d}, slots={d})\n", .{
            if (kv_q8) "Q8_0" else "BF16",
            total_kv_mib,
            max_ctx,
            num_slots,
        });

        const hot_cache = if (store.keep_trunk_moe_in_ram) try HotExpertCache.init(ctx, &store) else null;
        errdefer if (hot_cache) |*hc| hc.deinit(ctx);
        if (hot_cache) |hc| {
            if (hc.elastic) {
                std.debug.print("  HotExpertCache: {d} global slots ({d:.2} GiB VRAM across {d} slabs, elastic {d}..{d} MiB avail)\n", .{
                    hc.total_slots,
                    @as(f64, @floatFromInt(hc.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    hc.num_pools,
                    hc.low_water_bytes / (1024 * 1024),
                    hc.high_water_bytes / (1024 * 1024),
                });
            } else {
                std.debug.print("  HotExpertCache: {d} global slots ({d:.2} GiB VRAM across {d} slabs)\n", .{
                    hc.total_slots,
                    @as(f64, @floatFromInt(hc.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    hc.num_pools,
                });
            }
        }

        return Qwen4Model{
            .allocator = allocator,
            .ctx = ctx,
            .store = store,
            .ple_table = ple_table,
            .pipes = pipes,
            .scratch = scratch,
            .vram_scratch = vram_scratch,
            .sl = sl,
            .prefill_scratch = null,
            .prefill_io = null,
            .psl = ScratchLayout.computeFor(512, 1),
            .gdn_state_slab = gdn_state_slab,
            .gdn_state_stride = gdn_state_stride,
            .gdn_state_buf_idx = 0,
            .gdn_conv_slab = gdn_conv_slab,
            .conv_slot_stride = conv_slot_stride,
            .attn_kv_slab = attn_kv_slab,
            .kv_slot_stride = kv_slot_stride,
            .num_slots = num_slots,
            .one_kv_data_sz = one_kv_data_sz,
            .one_kv_sc_sz = one_kv_sc_sz,
            .per_layer_kv_sz = per_layer_kv_sz,
            .gdn_caches = gdn_caches,
            .attn_caches = attn_caches,
            .mtp_kv_slab = mtp_kv_slab,
            .mtp_kv_cache = mtp_kv_cache,
            .mtp = mtp_opt,
            .mtp_pos = 0,
            .hot_cache = hot_cache,
            .embed_tokens = embed_tokens,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .ple = ple,
            .layers = layers,
            .ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
            .ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH),
            .max_ctx = max_ctx,
            .kv_q8 = kv_q8,
            .pos = 0,
        };
    }

    pub fn deinit(self: *Qwen4Model) void {
        for (&self.step_cbs) |*mode_arr| {
            for (mode_arr) |*gdn_arr| {
                for (gdn_arr) |*slot| {
                    self.ctx.freeCmdBuf(slot.cb);
                    slot.cb = null;
                }
            }
        }
        for (&self.multi_cbs) |*b_arr| {
            for (b_arr) |*slot| {
                self.ctx.freeCmdBuf(slot.cb);
                slot.cb = null;
            }
        }
        if (self.hot_cache) |*hc| hc.deinit(self.ctx);
        if (self.prefill_io) |pio| self.ctx.freeBuf(pio);
        if (self.prefill_scratch) |ps| self.ctx.freeBuf(ps);
        if (self.mtp_kv_slab) |mkv| self.ctx.freeBuf(mkv);
        self.ctx.freeBuf(self.attn_kv_slab);
        self.ctx.freeBuf(self.gdn_conv_slab);
        self.ctx.freeBuf(self.gdn_state_slab);
        if (self.vram_scratch) |vs| self.ctx.freeBuf(vs);
        self.ctx.freeBuf(self.scratch);
        self.pipes.deinit(self.ctx);
        self.ple_table.deinit();
        self.store.deinit();
    }

    pub fn resetCache(self: *Qwen4Model) void {
        // Only zero active 60 MiB GDN state half + conv states! FullAttn & MTP KV caches are
        // strictly causal append-only (0..pos), so zeroing 704 MiB of KV slabs is unnecessary.
        self.ctx.zeroBuf(self.gdn_state_slab, 0, self.gdn_state_stride) catch {};
        self.gdn_state_buf_idx = 0;
        self.ctx.zeroBuf(self.gdn_conv_slab, 0, self.gdn_conv_slab.size) catch {};
        const ple_st_off: usize = @intCast(self.sl.ple_conv_state);
        @memset(self.scratch.mapped[ple_st_off .. ple_st_off + 9 * HC_DIM * 2], 0);
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.pos = 0;
        self.mtp_pos = 0;
    }

    /// Cryptographically/completely zero all active session state in GPU VRAM and host scratch
    /// (both GDN ping-pong halves, conv states, active FullAttn + MTP KV cache rows, and scratch buffers).
    /// Runs in ONE batched vkCmdFillBuffer submit (<0.2 ms on discrete VRAM) for stateless/PHI isolation.
    pub fn scrubSessionMemory(self: *Qwen4Model) void {
        const clear_pos: u32 = @min(self.max_ctx, self.pos + MAX_BATCH);
        const clear_mtp: u32 = @min(self.max_ctx, self.mtp_pos + MAX_BATCH);
        const vec_bytes: u64 = if (self.kv_q8) ATTN_HD else (ATTN_HD * 2);
        const head_stride: u64 = @as(u64, self.max_ctx) * vec_bytes;
        const scale_head_stride: u64 = @as(u64, self.max_ctx) * 4;
        const data_clear: u64 = @as(u64, clear_pos) * vec_bytes;
        const sc_clear: u64 = @as(u64, clear_pos) * 4;
        const mtp_data_clear: u64 = @as(u64, clear_mtp) * vec_bytes;
        const mtp_sc_clear: u64 = @as(u64, clear_mtp) * 4;

        var b = self.ctx.batch();
        if (b.begin()) |_| {
            b.fillZero(self.gdn_state_slab, 0, self.gdn_state_slab.size);
            b.fillZero(self.gdn_conv_slab, 0, self.gdn_conv_slab.size);
            for (0..NUM_ATTN_LAYERS) |l| {
                const lb = @as(u64, l) * self.per_layer_kv_sz;
                for (0..2) |bi| {
                    const data_base = lb + @as(u64, bi) * self.one_kv_data_sz;
                    for (0..ATTN_NKV) |h| {
                        b.fillZero(self.attn_kv_slab, data_base + @as(u64, h) * head_stride, data_clear);
                    }
                }
                if (self.kv_q8) {
                    for (0..2) |bi| {
                        const sc_base = lb + 2 * self.one_kv_data_sz + @as(u64, bi) * self.one_kv_sc_sz;
                        for (0..ATTN_NKV) |h| {
                            b.fillZero(self.attn_kv_slab, sc_base + @as(u64, h) * scale_head_stride, sc_clear);
                        }
                    }
                }
            }
            if (self.mtp_kv_slab) |mkv| {
                for (0..2) |bi| {
                    const data_base = @as(u64, bi) * self.one_kv_data_sz;
                    for (0..ATTN_NKV) |h| {
                        b.fillZero(mkv, data_base + @as(u64, h) * head_stride, mtp_data_clear);
                    }
                }
                if (self.kv_q8) {
                    for (0..2) |bi| {
                        const sc_base = 2 * self.one_kv_data_sz + @as(u64, bi) * self.one_kv_sc_sz;
                        for (0..ATTN_NKV) |h| {
                            b.fillZero(mkv, sc_base + @as(u64, h) * scale_head_stride, mtp_sc_clear);
                        }
                    }
                }
            }
            if (self.vram_scratch) |vs| b.fillZero(vs, 0, vs.size);
            if (self.prefill_scratch) |ps| {
                if (!ps.is_host_visible) b.fillZero(ps, 0, ps.size);
            }
            b.submitAndWait() catch {};
        } else |_| {}

        std.crypto.secureZero(u8, self.scratch.mapped[0..@intCast(self.scratch.size)]);
        if (self.prefill_scratch) |ps| {
            if (ps.is_host_visible) std.crypto.secureZero(u8, ps.mapped[0..@intCast(ps.size)]);
        }
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.pos = 0;
        self.mtp_pos = 0;
    }

    pub fn setCandDelta(self: *Qwen4Model, delta: f32) void {
        self.cand_delta = delta;
    }

    fn sAddr(self: *const Qwen4Model, off: u64) u64 {
        return self.scratch.addr + off;
    }

    fn dAddr(self: *const Qwen4Model, off: u64) u64 {
        return if (self.vram_scratch) |vs| vs.addr + off else self.scratch.addr + off;
    }

    fn gdnStateAddr(self: *const Qwen4Model, gc: GdnCacheEntry) u64 {
        if (self.gdn_state_override_off != 0) return gc.state_addr + self.gdn_state_override_off;
        return gc.state_addr + @as(u64, self.gdn_state_buf_idx) * self.gdn_state_stride;
    }

    /// Zeroes ONLY slot `slot`'s isolated VRAM KV rows (0..high_water), GDN state, GDN conv, and PLE conv state.
    /// Leaves all other concurrent slots untouched (for stateless/PHI isolation during continuous micro-batching).
    pub fn scrubSlot(self: *Qwen4Model, slot: u32) void {
        if (slot >= self.num_slots) return;
        const cur_p = if (slot == 0) @max(self.pos, self.slot_pos[0]) else self.slot_pos[slot];
        const hw_p = @max(cur_p, self.slot_high_water[slot]);
        const clear_pos: u32 = @min(self.max_ctx, hw_p + MAX_BATCH);
        const vec_bytes: u64 = if (self.kv_q8) ATTN_HD else (ATTN_HD * 2);
        const head_stride: u64 = @as(u64, self.max_ctx) * vec_bytes;
        const scale_head_stride: u64 = @as(u64, self.max_ctx) * 4;
        const data_clear: u64 = @as(u64, clear_pos) * vec_bytes;
        const sc_clear: u64 = @as(u64, clear_pos) * 4;
        const kv_base: u64 = @as(u64, slot) * self.kv_slot_stride;

        var b = self.ctx.batch();
        if (b.begin()) |_| {
            if (slot == 0) {
                b.fillZero(self.gdn_state_slab, 0, 2 * self.gdn_state_stride);
            } else {
                b.fillZero(self.gdn_state_slab, (@as(u64, slot) + 1) * self.gdn_state_stride, self.gdn_state_stride);
            }
            b.fillZero(self.gdn_conv_slab, @as(u64, slot) * self.conv_slot_stride, self.conv_slot_stride);
            for (0..NUM_ATTN_LAYERS) |l| {
                const lb = kv_base + @as(u64, l) * self.per_layer_kv_sz;
                for (0..2) |bi| {
                    const data_base = lb + @as(u64, bi) * self.one_kv_data_sz;
                    for (0..ATTN_NKV) |h| {
                        b.fillZero(self.attn_kv_slab, data_base + @as(u64, h) * head_stride, data_clear);
                    }
                }
                if (self.kv_q8) {
                    for (0..2) |bi| {
                        const sc_base = lb + 2 * self.one_kv_data_sz + @as(u64, bi) * self.one_kv_sc_sz;
                        for (0..ATTN_NKV) |h| {
                            b.fillZero(self.attn_kv_slab, sc_base + @as(u64, h) * scale_head_stride, sc_clear);
                        }
                    }
                }
            }
            if (slot == 0) {
                if (self.mtp_kv_slab) |mkv| {
                    const clear_mtp: u32 = @min(self.max_ctx, @max(self.mtp_pos, self.mtp_high_water) + MAX_BATCH);
                    const mtp_data_clear: u64 = @as(u64, clear_mtp) * vec_bytes;
                    const mtp_sc_clear: u64 = @as(u64, clear_mtp) * 4;
                    for (0..2) |bi| {
                        const data_base = @as(u64, bi) * self.one_kv_data_sz;
                        for (0..ATTN_NKV) |h| b.fillZero(mkv, data_base + @as(u64, h) * head_stride, mtp_data_clear);
                    }
                    if (self.kv_q8) {
                        for (0..2) |bi| {
                            const sc_base = 2 * self.one_kv_data_sz + @as(u64, bi) * self.one_kv_sc_sz;
                            for (0..ATTN_NKV) |h| b.fillZero(mkv, sc_base + @as(u64, h) * scale_head_stride, mtp_sc_clear);
                        }
                    }
                }
            }
            b.submitAndWait() catch {};
        } else |_| {}

        const ple_off: usize = @intCast(self.sl.ple_conv_state + @as(u64, slot) * 9 * HC_DIM * 2);
        std.crypto.secureZero(u8, self.scratch.mapped[ple_off .. ple_off + 9 * HC_DIM * 2]);
        self.slot_pos[slot] = 0;
        self.slot_high_water[slot] = 0;
        self.slot_ple_prev[slot] = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        if (slot == 0) {
            const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
            std.crypto.secureZero(u8, self.scratch.mapped[tail_off .. tail_off + HC_DIM * 2]);
            self.gdn_state_buf_idx = 0;
            self.pos = 0;
            self.mtp_pos = 0;
            self.mtp_high_water = 0;
            self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        }
    }

    /// Scrubs every slot's VRAM state plus all scratch/prefill buffers (for clean shutdown / zero-residue exit).
    pub fn scrubAllSlots(self: *Qwen4Model) void {
        for (0..self.num_slots) |s| self.scrubSlot(@intCast(s));
        var b = self.ctx.batch();
        if (b.begin()) |_| {
            if (self.vram_scratch) |vs| b.fillZero(vs, 0, vs.size);
            if (self.prefill_scratch) |ps| b.fillZero(ps, 0, ps.size);
            b.submitAndWait() catch {};
        } else |_| {}
        std.crypto.secureZero(u8, self.scratch.slice());
        if (self.prefill_io) |pio| std.crypto.secureZero(u8, pio.slice());
    }

    pub const PrefillSlotResult = struct {
        next_tok: u32,
        logits_from_prefill_buf: bool,
        last_chunk_len: usize,
    };

    /// Prefills one chunk (`1..512` tokens) directly into isolated slot `slot` (`0..num_slots-1`)
    /// without disturbing any other concurrent slot. Caller must have scrubbed or restored a prefix into `slot`.
    /// When `slot == 0 and observe_mtp`, feeds the chunk into the 1-layer MTP KV cache as well.
    pub fn prefillSlotChunk(
        self: *Qwen4Model,
        slot: u32,
        chunk: []const u32,
        is_first_chunk: bool,
        is_last: bool,
        observe_mtp: bool,
        ane_se: ?*const qwen4_ane.AneSharedExpertBank,
    ) !PrefillSlotResult {
        std.debug.assert(slot < self.num_slots and chunk.len >= 1 and chunk.len <= 512);

        const saved_pos = self.pos;
        const saved_ple_prev = self.ple_prev_toks;
        const saved_ple_st = self.sl.ple_conv_state;
        const saved_gdn_ov = self.gdn_state_override_off;

        const kv_off: u64 = @as(u64, slot) * self.kv_slot_stride;
        const cv_off: u64 = @as(u64, slot) * self.conv_slot_stride;
        const ple_off: u64 = @as(u64, slot) * 9 * HC_DIM * 2;

        if (slot > 0) {
            self.pos = self.slot_pos[slot];
            self.ple_prev_toks = self.slot_ple_prev[slot];
            self.sl.ple_conv_state = saved_ple_st + ple_off;
            self.gdn_state_override_off = (@as(u64, slot) + 1) * self.gdn_state_stride;
            for (0..NUM_ATTN_LAYERS) |l| {
                self.attn_caches[l].k_addr += kv_off;
                self.attn_caches[l].v_addr += kv_off;
                if (self.kv_q8) {
                    self.attn_caches[l].k_scale_addr += kv_off;
                    self.attn_caches[l].v_scale_addr += kv_off;
                }
            }
            for (0..NUM_GDN_LAYERS) |l| {
                self.gdn_caches[l].conv_addr += cv_off;
            }
        }
        defer if (slot > 0) {
            for (0..NUM_ATTN_LAYERS) |l| {
                self.attn_caches[l].k_addr -= kv_off;
                self.attn_caches[l].v_addr -= kv_off;
                if (self.kv_q8) {
                    self.attn_caches[l].k_scale_addr -= kv_off;
                    self.attn_caches[l].v_scale_addr -= kv_off;
                }
            }
            for (0..NUM_GDN_LAYERS) |l| {
                self.gdn_caches[l].conv_addr -= cv_off;
            }
            self.pos = saved_pos;
            self.ple_prev_toks = saved_ple_prev;
            self.sl.ple_conv_state = saved_ple_st;
            self.gdn_state_override_off = saved_gdn_ov;
        };

        var last_tok: u32 = 0;
        var used_prefill = false;
        const do_mtp = (slot == 0 and observe_mtp and self.mtp != null);
        if (chunk.len <= MAX_BATCH) {
            const br = try self.stepBatch(chunk, is_last, false, false);
            used_prefill = false;
            if (is_last) last_tok = br.next_toks[chunk.len - 1];
            if (do_mtp) {
                try self.mtpObservePromptBatch(chunk, is_first_chunk);
                if (self.mtp_pos > self.mtp_high_water) self.mtp_high_water = self.mtp_pos;
            }
        } else {
            const pr = try self.prefillChunk(chunk, is_last, false, ane_se);
            used_prefill = true;
            if (is_last) last_tok = pr.next_tok;
            if (do_mtp) {
                try self.mtpObservePrefillChunk(chunk, is_first_chunk);
                if (self.mtp_pos > self.mtp_high_water) self.mtp_high_water = self.mtp_pos;
            }
        }
        self.slot_pos[slot] = self.pos;
        if (self.pos > self.slot_high_water[slot]) self.slot_high_water[slot] = self.pos;
        self.slot_ple_prev[slot] = self.ple_prev_toks;
        return .{
            .next_tok = last_tok,
            .logits_from_prefill_buf = used_prefill,
            .last_chunk_len = chunk.len,
        };
    }

    /// Prefills `tokens` directly into isolated slot `slot` (`0..num_slots-1`) using full coopmat prefill,
    /// leaving all other concurrent slots untouched. Returns the first predicted next token + logit buffer location.
    pub fn prefillSlotFull(
        self: *Qwen4Model,
        slot: u32,
        tokens: []const u32,
        ane_se: ?*const qwen4_ane.AneSharedExpertBank,
    ) !PrefillSlotResult {
        std.debug.assert(slot < self.num_slots and tokens.len > 0);
        self.scrubSlot(slot);

        var off: usize = 0;
        var res: PrefillSlotResult = .{ .next_tok = 0, .logits_from_prefill_buf = false, .last_chunk_len = 1 };
        while (off < tokens.len) {
            const rem = tokens.len - off;
            const take = @min(rem, 512);
            const is_last = (off + take == tokens.len);
            res = try self.prefillSlotChunk(slot, tokens[off .. off + take], off == 0, is_last, false, ane_se);
            off += take;
        }
        return res;
    }

    pub fn prefillSlot(
        self: *Qwen4Model,
        slot: u32,
        tokens: []const u32,
        ane_se: ?*const qwen4_ane.AneSharedExpertBank,
    ) !u32 {
        return (try self.prefillSlotFull(slot, tokens, ane_se)).next_tok;
    }

    /// Continuous micro-batching decode step: advances `B = slots.len` (`1..MAX_SLOTS`) independent requests
    /// by 1 token each in ONE single Vulkan submit, sharing all 40 layers of weights while keeping every
    /// slot's KV cache, GDN recurrent state, GDN conv state, and PLE conv state 100% isolated in VRAM.
    pub fn stepBatchMulti(
        self: *Qwen4Model,
        slots: []const u32,
        tokens: []const u32,
    ) !BatchResult {
        std.debug.assert(slots.len >= 1 and slots.len <= MAX_SLOTS and slots.len == tokens.len);
        const S: u32 = @intCast(slots.len);

        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        const ple_emb_dst: [*]u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.ple_emb))));
        const ctrl_base = self.scratch.mapped + @as(usize, @intCast(self.sl.multi_ctrl));
        const pos_arr: [*]u32 = @ptrCast(@alignCast(ctrl_base + 0));
        const kv_arr: [*]u64 = @ptrCast(@alignCast(ctrl_base + 32));
        const st_arr: [*]u64 = @ptrCast(@alignCast(ctrl_base + 96));
        const cv_arr: [*]u64 = @ptrCast(@alignCast(ctrl_base + 160));
        const ple_arr: [*]u64 = @ptrCast(@alignCast(ctrl_base + 224));

        var max_pos: u32 = 0;
        var tmp_hist: [2 + MAX_BATCH]u32 = undefined;
        for (slots, 0..) |sl_id, i| {
            std.debug.assert(sl_id < self.num_slots);
            tok_dst[i] = tokens[i];
            if (sl_id == 0) {
                self.slot_pos[0] = self.pos;
                self.slot_ple_prev[0] = self.ple_prev_toks;
            }
            self.ple_table.lookupBatch(tokens[i .. i + 1], &self.slot_ple_prev[sl_id], &tmp_hist, ple_emb_dst + i * DIM);
            const p_i = self.slot_pos[sl_id];
            if (p_i > max_pos) max_pos = p_i;
            pos_arr[i] = p_i;
            kv_arr[i] = @as(u64, sl_id) * self.kv_slot_stride;
            st_arr[i] = @as(u64, if (sl_id == 0) @as(u32, self.gdn_state_buf_idx) else (sl_id + 1)) * self.gdn_state_stride;
            cv_arr[i] = @as(u64, sl_id) * self.conv_slot_stride;
            ple_arr[i] = @as(u64, sl_id) * 9 * HC_DIM * 2;
        }

        const bk = self.splitBucket(max_pos, S);
        const cb_slot = &self.multi_cbs[S - 1][bk];
        if (cb_slot.cb == null or cb_slot.cand_delta != self.cand_delta) {
            if (cb_slot.cb == null) cb_slot.cb = try self.ctx.allocCmdBuf();
            var rb = self.ctx.batchFor(cb_slot.cb);
            try rb.beginReusable();
            self.recordStepBatchMulti(&rb, S, max_pos);
            try rb.end();
            cb_slot.dispatches = rb.dispatches;
            cb_slot.barriers = rb.barriers;
            cb_slot.cand_delta = self.cand_delta;
        }
        try self.ctx.submitReusableAndWait(cb_slot.cb);

        for (slots) |sl_id| {
            self.slot_pos[sl_id] += 1;
            if (self.slot_pos[sl_id] > self.slot_high_water[sl_id]) self.slot_high_water[sl_id] = self.slot_pos[sl_id];
            if (sl_id == 0) {
                self.pos = self.slot_pos[0];
                self.ple_prev_toks = self.slot_ple_prev[0];
            }
        }

        var res: BatchResult = .{
            .next_toks = [_]u32{0} ** MAX_BATCH,
            .max_logits = [_]f32{0.0} ** MAX_BATCH,
            .count = S,
            .dispatches = cb_slot.dispatches,
            .barriers = cb_slot.barriers,
        };
        const tok_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_tok))));
        const val_ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_val))));
        for (0..S) |i| {
            res.next_toks[i] = tok_ptr[i];
            res.max_logits[i] = val_ptr[i];
        }
        return res;
    }

    fn recordStepBatchMulti(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        S: u32,
        max_pos: u32,
    ) void {
        const ctrl_addr = self.sAddr(self.sl.multi_ctrl);

        // 1. Embed affine8 g=64 + tile 4x -> hyper[S, 8192]
        const emb_pc = EmbedAffine8Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.hyper),
            .tok_ids_addr = self.sAddr(self.sl.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = HC_COUNT,
        };
        b.dispatch(self.pipes.embed_affine8, &emb_pc, S, 1, 1);
        b.barrier();

        // 2. All 40 decoder layers
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];

            if (lw.has_ple) {
                self.dispatchQmm8(b, self.ple.key_proj, self.sAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), HC_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, self.ple.value_proj, self.sAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), DIM, DIM, 64, S, 0);
                b.barrier();

                const pg_pc = PlePostPush{
                    .a_addr = self.dAddr(self.sl.ple_key),
                    .b_addr = self.dAddr(self.sl.hyper),
                    .c_addr = self.dAddr(self.sl.ple_val),
                    .d_addr = self.ple.norm_key,
                    .e_addr = self.ple.norm_query,
                    .f_addr = self.ple.norm_conv,
                    .g_addr = self.dAddr(self.sl.ple_gated),
                    .h_addr = self.dAddr(self.sl.ple_conv_in),
                    .dim = DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 0,
                };
                b.dispatch(self.pipes.ple_post, &pg_pc, HC_COUNT, S, 1);
                b.barrier();

                // Mode 2: Multi-slot independent 1-token PLE dilated conv1d
                const pc_pc = PlePostPush{
                    .a_addr = self.dAddr(self.sl.ple_conv_in),
                    .b_addr = self.dAddr(self.sl.ple_gated),
                    .c_addr = self.dAddr(self.sl.hyper),
                    .d_addr = self.ple.conv1d_w,
                    .e_addr = self.sAddr(self.sl.ple_conv_state),
                    .f_addr = ctrl_addr + 224,
                    .g_addr = 0,
                    .h_addr = 0,
                    .dim = HC_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 2,
                };
                b.dispatch(self.pipes.ple_post, &pc_pc, (HC_DIM + 255) / 256, S, 1);
                b.barrier();
            }

            // A. Attention / GDN Hyper-Connection Mix
            self.recordHcMix(b, lw.attn_hc, S);

            // B. Token Mixer
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_idx];
                self.dispatchQmm8(b, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), GDN_CONV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), GDN_VAL_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), GDN_NV, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), GDN_NV, DIM, 64, S, 0);
                b.barrier();

                // Mode 5: Multi-slot independent 1-token Conv1d+SiLU+L2Norm
                const cv_pc = GdnConvPush{
                    .x_addr = self.dAddr(self.sl.gdn_qkv),
                    .state_addr = gc.conv_addr,
                    .w_addr = lw.gdn_conv_w,
                    .out_addr = self.dAddr(self.sl.gdn_qkv_silu),
                    .hist_addr = ctrl_addr + 160,
                    .C = GDN_CONV_DIM,
                    .key_dim = GDN_KEY_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 5,
                };
                b.dispatch(self.pipes.gdn_conv, &cv_pc, 64, S, 1);
                b.barrier();

                // Multi-slot GDN Recurrence + RMSNormGated (fused flags=15 on discrete; separate zero-barrier rmsnorm_gated on UMA)
                const fuse_gdn_norm = self.ctx.info.is_discrete;
                const dl_pc = GdnDeltaPush{
                    .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu),
                    .a_addr = self.dAddr(self.sl.gdn_a),
                    .b_addr = self.dAddr(self.sl.gdn_b),
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = gc.state_addr,
                    .state_out_addr = ctrl_addr + 96,
                    .y_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .norm_w_addr = lw.gdn_norm_w,
                    .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .sync_addr = self.dAddr(self.sl.gdn_sync),
                    .S = S,
                    .flags = if (fuse_gdn_norm) 15 else 11,
                    .eps = RMS_EPS,
                };
                b.dispatch(self.pipes.gdn_delta_alu orelse self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, S);
                b.barrier();
                if (!fuse_gdn_norm) {
                    const rm_pc = RmsNormGatedPush{
                        .x_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .eps = RMS_EPS,
                    };
                    b.dispatch(self.pipes.rmsnorm_gated, &rm_pc, GDN_NV, S, 1);
                    b.barrier();
                }

                self.dispatchQmm8Extra(b, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
                b.barrier();
            } else {
                const ac = self.attn_caches[lw.attn_idx];
                self.dispatchQmm8(b, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), ATTN_QG_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), ATTN_KV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), ATTN_KV_DIM, DIM, 64, S, 0);
                b.barrier();

                // Multi-slot Q/K RoPE + KV Cache Write (pos0 = 0xFFFFFFFF -> reads multi_ctrl pos[s] + kv_off[s])
                self.dispatchAttnQkRopeDyn(b, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0xFFFFFFFF, S, ctrl_addr);
                b.barrier();

                // Multi-slot GQA SDPA (use max_pos to select Split-KV vs 1-pass, pass pos0 = 0xFFFFFFFF)
                self.dispatchAttnSdpaMulti(b, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), self.dAddr(self.sl.attn_split), max_pos, S, ctrl_addr);
                b.barrier();

                self.dispatchQmm8Extra(b, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
                b.barrier();
            }

            // D. MLP Hyper-Connection Mix
            self.recordHcMix(b, lw.mlp_hc, S);

            // E. SparseMoeBlock + Shared Expert (100% shared weights + automatic cross-request expert dedup!)
            const pair_r = (S >= 2 and (S & 1) == 0);
            const rp0 = MoeRouterPush{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .w_out_addr = 0,
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = if (S == 3) 3 else if (pair_r) 2 else 0,
            };
            b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, if (S == 3) 1 else if (pair_r) (S / 2) else S, 1);
            const sh_gu = ShGateUpPush{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.sh_gate.w,
                .gs_addr = lw.sh_gate.s,
                .gb_addr = lw.sh_gate.b,
                .uw_addr = lw.sh_up.w,
                .us_addr = lw.sh_up.s,
                .ub_addr = lw.sh_up.b,
                .out_addr = self.dAddr(self.sl.sh_mid),
                .H = SHARED_INTER,
                .K = DIM,
            };
            if (S >= 2 and (S & 1) == 0) {
                b.dispatch(self.pipes.sh_gate_up_s2, &sh_gu, SHARED_INTER / 4, S / 2, 1);
            } else if (S == 3) {
                b.dispatch(self.pipes.sh_gate_up_s3, &sh_gu, SHARED_INTER / 4, 1, 1);
            } else {
                b.dispatch(self.pipes.sh_gate_up, &sh_gu, SHARED_INTER / 4, S, 1);
            }
            self.dispatchQmm8(b, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 1, DIM, 64, S, 0);
            b.barrier();

            const rp1 = MoeRouterPush{
                .x_addr = self.dAddr(self.sl.router_logits),
                .w_addr = self.expHitsAddr(l),
                .idx_out_addr = self.dAddr(self.sl.top8_idx),
                .w_out_addr = self.dAddr(self.sl.top8_w),
                .dim = S,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 1,
            };
            b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
            self.dispatchQmm8(b, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), DIM, SHARED_INTER, 128, S, 0);
            b.barrier();

            if (self.pipes.gdn_chunk_xmx != null and S >= 8 and self.pipes.moe_gate_up_gemm != null and self.pipes.moe_down_gemm != null) {
                const d_buf = self.vram_scratch orelse self.scratch;
                self.recordRoutedMoe(b, l, lw, d_buf, self.sl, S, false);
                b.barrier();
                const dn1 = MoeDownCombinePush{
                    .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                    .w_addr = self.dAddr(self.sl.sh_out),
                    .s_addr = self.dAddr(self.sl.sh_egate),
                    .b_addr = self.dAddr(self.sl.hc_inject),
                    .idx_addr = self.dAddr(self.sl.top8_w),
                    .out_addr = self.dAddr(self.sl.hyper),
                    .M = DIM,
                    .K = MOE_INTER,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .phase = 1,
                };
                b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                b.barrier();
            } else {
                const c_slot = self.expSlotAddr(l);
                const c_pool = self.expPoolAddr(l);
                const gu_pc = MoeGateUpPush{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .gw_addr = lw.sw_gate.w,
                    .gs_addr = lw.sw_gate.s,
                    .gb_addr = lw.sw_gate.b,
                    .uw_addr = lw.sw_up.w,
                    .us_addr = lw.sw_up.s,
                    .ub_addr = lw.sw_up.b,
                    .idx_addr = self.dAddr(self.sl.top8_idx),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = DIM,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .cache_slot_addr = c_slot,
                    .cache_pool_addr = c_pool,
                };
                if (self.pipes.gdn_chunk_xmx != null and S >= 2 and S <= 7) {
                    b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 8, S * TOP_K, 1);
                } else if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                    b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 4, S * TOP_K, 1);
                } else {
                    b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
                }
                b.barrier();

                const dnf = MoeDownFusedPush{
                    .mid_addr = self.dAddr(self.sl.moe_mid),
                    .w_addr = lw.sw_down.w,
                    .s_addr = lw.sw_down.s,
                    .b_addr = lw.sw_down.b,
                    .idx_addr = self.dAddr(self.sl.top8_idx),
                    .rw_addr = self.dAddr(self.sl.top8_w),
                    .sh_out_addr = self.dAddr(self.sl.sh_out),
                    .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                    .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                    .hyper_addr = self.dAddr(self.sl.hyper),
                    .M = DIM,
                    .K = MOE_INTER,
                    .S = S,
                    .cache_slot_addr = c_slot,
                    .cache_pool_addr = c_pool,
                };
                if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                    b.dispatch(self.pipes.moe_down_fused_s2, &dnf, DIM / 4, 1, 1);
                } else {
                    const dn_wgx: u32 = if (self.pipes.use_simd16) (DIM / 8) else (DIM / 4);
                    b.dispatch(self.pipes.moe_down_fused, &dnf, dn_wgx, S, 1);
                }
                b.barrier();
            }
        }

        // 3. Final HC Mixer + Affine6 LM Head + Argmax / Candidate Compaction
        self.recordHcMix(b, self.final_mixer, S);
        const lm_pc = QmmAffine6Push{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = S,
        };
        if (S == 1) {
            b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
        } else if (S == 2) {
            b.dispatch(self.pipes.qmm_affine6_s2, &lm_pc, (VOCAB + 3) / 4, 1, 1);
        } else if (S == 3) {
            b.dispatch(self.pipes.qmm_affine6_s3, &lm_pc, (VOCAB + 3) / 4, 1, 1);
        } else {
            b.dispatch(self.pipes.qmm_affine6, &lm_pc, if (self.pipes.use_alu_gemm) ((VOCAB + 7) / 8) else ((VOCAB + 3) / 4), (S + 7) / 8, 1);
        }
        b.barrier();
        self.recordArgmaxFast(b, self.dAddr(self.sl.logits_bf16), self.scratch.addr, self.sl, self.sAddr(self.sl.out_tok), self.sAddr(self.sl.out_val), S, false);
    }

    fn dispatchAttnSdpaMulti(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        split_addr: u64,
        max_pos: u32,
        S: u32,
        ctrl_addr: u64,
    ) void {
        const sc: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        const split_thresh: u32 = if (self.ctx.info.is_discrete) 256 else 1024;
        const use_split = (S <= MAX_BATCH and max_pos >= split_thresh and split_addr != 0);
        const num_splits: u32 = self.sdpaNumSplits(max_pos, S);
        if (self.kv_q8) {
            var pc = AttnSdpaQ8Push{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .out_addr = out_addr,
                .split_addr = split_addr,
                .pos0 = 0xFFFFFFFF,
                .max_ctx = self.max_ctx,
                .scale = sc,
                .num_splits = if (use_split) num_splits else 1,
                .phase = if (use_split) 1 else 0,
                .pos_addr = ctrl_addr,
            };
            if (use_split) {
                b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NKV, S, num_splits);
                b.barrier();
                pc.phase = 2;
                b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NH, S, 1);
            } else {
                b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NH, S, 1);
            }
        } else {
            var pc = AttnSdpaPush{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .out_addr = out_addr,
                .split_addr = split_addr,
                .pos0 = 0xFFFFFFFF,
                .kv_stride = ac.kv_stride,
                .scale = sc,
                .num_splits = if (use_split) num_splits else 1,
                .phase = if (use_split) 1 else 0,
                .pos_addr = ctrl_addr,
            };
            if (use_split) {
                b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NKV, S, num_splits);
                b.barrier();
                pc.phase = 2;
                b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NH, S, 1);
            } else {
                b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NH, S, 1);
            }
        }
    }

    fn gdnAltStateAddr(self: *const Qwen4Model, gc: GdnCacheEntry) u64 {
        return gc.state_addr + @as(u64, self.gdn_state_buf_idx ^ 1) * self.gdn_state_stride;
    }

    fn dispatchQmm8Extra(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        q: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        group_size: u32,
        S: u32,
        out_mode: u32,
    ) void {
        const pc = QmmAffine8Push{
            .x_addr = x_addr,
            .w_addr = q.w,
            .s_addr = q.s,
            .b_addr = q.b,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .group_size = group_size,
            .S = S,
            .out_mode = out_mode,
        };
        // Keep the SIMD16 FP32 decode reduction order throughout verification.
        const gemm_min: u32 = if (self.pipes.use_alu_gemm) MAX_BATCH + 1 else if (self.pipes.gdn_chunk_xmx != null) 8 else 32;
        const rpw: u32 = if (self.pipes.use_simd16) 8 else 4;
        const rpw_s8: u32 = if (self.pipes.qmm_affine8_s8_simd16) 8 else 4;
        if (S <= 1) {
            b.dispatch(self.pipes.qmm_affine8, &pc, (M + rpw - 1) / rpw, 1, 1);
        } else if (S == 2) {
            b.dispatch(self.pipes.qmm_affine8_s2, &pc, (M + rpw - 1) / rpw, 1, 1);
        } else if (S == 3) {
            b.dispatch(self.pipes.qmm_affine8_s3, &pc, (M + rpw - 1) / rpw, 1, 1);
        } else if (S >= gemm_min and M >= 256 and self.pipes.qmm_affine8_gemm != null) {
            b.dispatch(self.pipes.qmm_affine8_gemm.?, &pc, (M + 63) / 64, (S + 63) / 64, 1);
        } else {
            b.dispatch(self.pipes.qmm_affine8_s8, &pc, (M + rpw_s8 - 1) / rpw_s8, (S + 7) / 8, 1);
        }
    }

    fn recordArgmaxFast(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        logits_bf16: u64,
        base: u64,
        pl: ScratchLayout,
        out_tok_addr: u64,
        out_val_addr: u64,
        S: u32,
        write_logits_f32: bool,
    ) void {
        self.recordArgmaxFastAtSlot(b, logits_bf16, base, pl, out_tok_addr, out_val_addr, S, write_logits_f32, 0);
    }

    fn recordArgmaxFastAtSlot(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        logits_bf16: u64,
        base: u64,
        pl: ScratchLayout,
        out_tok_addr: u64,
        out_val_addr: u64,
        S: u32,
        write_logits_f32: bool,
        cand_slot_off: u64,
    ) void {
        if (write_logits_f32) {
            const am_pc = ArgmaxPush{
                .logits_bf16 = logits_bf16,
                .logits_f32 = self.sAddr(self.sl.logits_f32),
                .out_tok_addr = out_tok_addr,
                .out_val_addr = out_val_addr,
                .vocab_size = VOCAB,
                .softcap = 0.0,
            };
            b.dispatch(self.pipes.argmax, &am_pc, S, 1, 1);
            return;
        }
        const want_cands = (self.cand_delta > 0.0);
        const cand_cnt_a = base + pl.cand_cnt + cand_slot_off * 4;
        const cand_ids_a = base + pl.cand_ids + cand_slot_off * MAX_GPU_CANDS * 4;
        const cand_vals_a = base + pl.cand_vals + cand_slot_off * MAX_GPU_CANDS * 4;
        const p0 = ArgmaxFastPush{
            .logits_bf16 = logits_bf16,
            .part_val_addr = base + pl.argmax_part_val,
            .part_idx_addr = base + pl.argmax_part_idx,
            .out_tok_addr = out_tok_addr,
            .out_val_addr = out_val_addr,
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        b.dispatch(self.pipes.argmax_fast, &p0, 64, S, 1);
        b.barrier();
        const p1 = ArgmaxFastPush{
            .logits_bf16 = logits_bf16,
            .part_val_addr = base + pl.argmax_part_val,
            .part_idx_addr = base + pl.argmax_part_idx,
            .out_tok_addr = out_tok_addr,
            .out_val_addr = out_val_addr,
            .cand_cnt_addr = if (want_cands) cand_cnt_a else 0,
            .vocab_size = VOCAB,
            .phase = 1,
        };
        b.dispatch(self.pipes.argmax_fast, &p1, 1, S, 1);
        if (want_cands) {
            b.barrier();
            const cc = CandCompactPush{
                .logits_bf16 = logits_bf16,
                .out_val_addr = out_val_addr,
                .cand_cnt_addr = cand_cnt_a,
                .cand_ids_addr = cand_ids_a,
                .cand_vals_addr = cand_vals_a,
                .vocab_size = VOCAB,
                .max_cands = @intCast(MAX_GPU_CANDS),
                .delta = self.cand_delta,
            };
            b.dispatch(self.pipes.cand_compact, &cc, 64, S, 1);
        }
    }

    fn dispatchQmm8(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        q: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        M: u32,
        K: u32,
        group_size: u32,
        S: u32,
        out_mode: u32,
    ) void {
        self.dispatchQmm8Extra(b, q, x_addr, y_addr, 0, M, K, group_size, S, out_mode);
    }

    fn expSlotAddr(self: *const Qwen4Model, l: usize) u64 {
        return if (self.hot_cache) |hc| hc.slotsAddr(l) else 0;
    }

    fn expHitsAddr(self: *const Qwen4Model, l: usize) u64 {
        return if (self.hot_cache) |hc| hc.hitsAddr(l) else 0;
    }

    fn expPoolAddr(self: *const Qwen4Model, l: usize) u64 {
        return if (self.hot_cache) |hc| hc.poolAddr(l) else 0;
    }

    pub fn hasElasticHotCache(self: *const Qwen4Model) bool {
        return if (self.hot_cache) |hc| hc.elastic else false;
    }

    pub fn rebalanceHotExperts(self: *Qwen4Model, now_ns: u64) i32 {
        if (self.hot_cache) |*hc| {
            return hc.rebalance(self.ctx, now_ns);
        }
        return 0;
    }

    pub fn syncHotExperts(self: *Qwen4Model) u32 {
        if (self.hot_cache) |*hc| {
            return hc.sync(self.ctx) catch 0;
        }
        return 0;
    }

    pub fn hotExpertHitRatePct(self: *const Qwen4Model) f64 {
        if (self.hot_cache) |*hc| return hc.hitRatePct();
        return 0.0;
    }

    fn dispatchAttnQkRope(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        qg_in_addr: u64,
        k_in_addr: u64,
        v_in_addr: u64,
        q_norm_addr: u64,
        k_norm_addr: u64,
        q_out_addr: u64,
        pos0: u32,
        S: u32,
    ) void {
        self.dispatchAttnQkRopeDyn(b, ac, qg_in_addr, k_in_addr, v_in_addr, q_norm_addr, k_norm_addr, q_out_addr, pos0, S, 0);
    }

    fn dispatchAttnQkRopeDyn(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        qg_in_addr: u64,
        k_in_addr: u64,
        v_in_addr: u64,
        q_norm_addr: u64,
        k_norm_addr: u64,
        q_out_addr: u64,
        pos0: u32,
        S: u32,
        pos_addr: u64,
    ) void {
        if (self.kv_q8) {
            const pc = AttnQkRopeQ8Push{
                .qg_in_addr = qg_in_addr,
                .k_in_addr = k_in_addr,
                .v_in_addr = v_in_addr,
                .q_norm_addr = q_norm_addr,
                .k_norm_addr = k_norm_addr,
                .q_out_addr = q_out_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .pos_addr = pos_addr,
            };
            b.dispatch(self.pipes.attn_qk_rope_q8, &pc, 20, S, 1);
        } else {
            const pc = AttnQkRopePush{
                .qg_in_addr = qg_in_addr,
                .k_in_addr = k_in_addr,
                .v_in_addr = v_in_addr,
                .q_norm_addr = q_norm_addr,
                .k_norm_addr = k_norm_addr,
                .q_out_addr = q_out_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .pos_addr = pos_addr,
            };
            b.dispatch(self.pipes.attn_qk_rope, &pc, 20, S, 1);
        }
    }

    fn dispatchAttnSdpa(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        split_addr: u64,
        pos0: u32,
        S: u32,
    ) void {
        self.dispatchAttnSdpaDyn(b, ac, q_addr, qg_addr, out_addr, split_addr, pos0, S, 0);
    }

    fn dispatchAttnSdpaDyn(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        split_addr: u64,
        pos0: u32,
        S: u32,
        pos_addr: u64,
    ) void {
        const sc: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        const split_thresh: u32 = if (self.ctx.info.is_discrete) 256 else 1024;
        const use_split = (S <= MAX_BATCH and pos0 >= split_thresh and split_addr != 0);
        const num_splits: u32 = self.sdpaNumSplits(pos0, S);
        if (self.kv_q8) {
            var pc = AttnSdpaQ8Push{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .out_addr = out_addr,
                .split_addr = split_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .scale = sc,
                .num_splits = if (use_split) num_splits else 1,
                .phase = if (use_split) 1 else 0,
                .pos_addr = pos_addr,
            };
            if (use_split) {
                if (self.pipes.attn_sdpa_q8_g13d) |pipe_g13d| {
                    if (num_splits >= 32) {
                        pc._pad = S;
                        b.dispatch(pipe_g13d, &pc, ATTN_NKV, (S + 1) / 2, num_splits);
                    } else {
                        b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NKV, S, num_splits);
                    }
                } else {
                    b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NKV, S, num_splits);
                }
                b.barrier();
                pc.phase = 2;
                b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NH, S, 1);
            } else {
                b.dispatch(self.pipes.attn_sdpa_q8, &pc, ATTN_NH, S, 1);
            }
        } else {
            var pc = AttnSdpaPush{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .out_addr = out_addr,
                .split_addr = split_addr,
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .scale = sc,
                .num_splits = if (use_split) num_splits else 1,
                .phase = if (use_split) 1 else 0,
                .pos_addr = pos_addr,
            };
            if (use_split) {
                if (self.pipes.attn_sdpa_g13d) |pipe_g13d| {
                    if (S >= 2 and num_splits >= 64) {
                        pc._pad = S;
                        b.dispatch(pipe_g13d, &pc, ATTN_NKV, (S + 1) / 2, num_splits);
                    } else {
                        b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NKV, S, num_splits);
                    }
                } else {
                    b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NKV, S, num_splits);
                }
                b.barrier();
                pc.phase = 2;
                b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NH, S, 1);
            } else {
                b.dispatch(self.pipes.attn_sdpa, &pc, ATTN_NH, S, 1);
            }
        }
    }

    fn dispatchAttnFlash(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        pos0: u32,
        S: u32,
    ) void {
        const sc: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        if (!self.ctx.info.has_apple_frag_rc) {
            // Portable VK_KHR_cooperative_matrix FlashAttention-2 (Br=32; supports both BF16 & Q8_0 via k_scale_addr != 0!)
            const pc = AttnFlashQ8Push{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = if (self.kv_q8) ac.k_scale_addr else 0,
                .v_scale_addr = if (self.kv_q8) ac.v_scale_addr else 0,
                .out_addr = out_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .scale = sc,
                .S = S,
            };
            if (self.pipes.use_alu_gemm) {
                b.dispatch(if (self.kv_q8) self.pipes.attn_flash_q8.? else self.pipes.attn_flash.?, &pc, ATTN_NH / 4, (S + 3) / 4, 1);
            } else if (self.pipes.gdn_chunk_xmx != null) {
                b.dispatch(if (self.kv_q8) self.pipes.attn_flash_q8.? else self.pipes.attn_flash.?, &pc, ATTN_NH / 4, (S + 15) / 16, 1);
            } else {
                b.dispatch(if (self.kv_q8) self.pipes.attn_flash_q8.? else self.pipes.attn_flash.?, &pc, ATTN_NH, (S + 31) / 32, 1);
            }
        } else if (self.kv_q8) {
            const pc = AttnFlashQ8Push{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .k_scale_addr = ac.k_scale_addr,
                .v_scale_addr = ac.v_scale_addr,
                .out_addr = out_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .scale = sc,
                .S = S,
            };
            b.dispatch(self.pipes.attn_flash_q8.?, &pc, ATTN_NH, (S + 15) / 16, 1);
        } else {
            const pc = AttnFlashPush{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .out_addr = out_addr,
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .scale = sc,
                .S = S,
            };
            b.dispatch(self.pipes.attn_flash.?, &pc, ATTN_NH, (S + 15) / 16, 1);
        }
    }

    fn recordRoutedMoe(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        l: usize,
        lw: LayerWeights,
        ps: vk_ctx.GpuBuf,
        pl: ScratchLayout,
        S: u32,
        run_sh_down: bool,
    ) void {
        const base = ps.addr;
        const c_slot = self.expSlotAddr(l);
        const c_pool = self.expPoolAddr(l);
        if (((self.pipes.gdn_chunk_xmx != null and S >= 8) or (self.pipes.use_alu_gemm and S >= 16) or S >= 32) and self.pipes.moe_gate_up_gemm != null and self.pipes.moe_down_gemm != null) {
            const total_pairs = S * TOP_K;
            const max_tiles = @min(total_pairs, NUM_EXPERTS + (total_pairs + 15) / 16);
            const grp_pc = MoeGroupPush{
                .idx_addr = base + pl.top8_idx,
                .tile_expert_addr = base + pl.moe_tile_expert,
                .tile_count_addr = base + pl.moe_tile_count,
                .tile_sk_addr = base + pl.moe_tile_sk,
                .num_tiles_addr = base + pl.moe_num_tiles,
                .total_pairs = total_pairs,
                .max_tiles = max_tiles,
            };
            b.dispatch(self.pipes.moe_group, &grp_pc, 1, 1, 1);
            if (run_sh_down) {
                self.dispatchQmm8(b, lw.sh_down, base + pl.sh_mid, base + pl.sh_out, DIM, SHARED_INTER, 128, S, 0);
            }
            b.barrierIndirect();

            const gu_b = MoeGateUpBatchedPush{
                .x_addr = base + pl.mixed,
                .gw_addr = lw.sw_gate.w,
                .gs_addr = lw.sw_gate.s,
                .gb_addr = lw.sw_gate.b,
                .uw_addr = lw.sw_up.w,
                .us_addr = lw.sw_up.s,
                .ub_addr = lw.sw_up.b,
                .tile_expert_addr = base + pl.moe_tile_expert,
                .tile_count_addr = base + pl.moe_tile_count,
                .tile_sk_addr = base + pl.moe_tile_sk,
                .num_tiles_addr = base + pl.moe_num_tiles,
                .out_addr = base + pl.moe_mid,
                .H = MOE_INTER,
                .K = DIM,
                .cache_slot_addr = c_slot,
                .cache_pool_addr = c_pool,
            };
            self.pipes.dispatchExperts(b, true, &gu_b, ps, pl.moe_num_tiles);
            b.barrier();

            const dn_b = MoeDownBatchedPush{
                .mid_addr = base + pl.moe_mid,
                .w_addr = lw.sw_down.w,
                .s_addr = lw.sw_down.s,
                .b_addr = lw.sw_down.b,
                .tile_expert_addr = base + pl.moe_tile_expert,
                .tile_count_addr = base + pl.moe_tile_count,
                .tile_sk_addr = base + pl.moe_tile_sk,
                .num_tiles_addr = base + pl.moe_num_tiles,
                .out_addr = base + pl.moe_down_tmp,
                .M = DIM,
                .K = MOE_INTER,
                .cache_slot_addr = c_slot,
                .cache_pool_addr = c_pool,
            };
            self.pipes.dispatchExperts(b, false, &dn_b, ps, pl.moe_num_tiles);
        } else {
            const gu_pc = MoeGateUpPush{
                .x_addr = base + pl.mixed,
                .gw_addr = lw.sw_gate.w,
                .gs_addr = lw.sw_gate.s,
                .gb_addr = lw.sw_gate.b,
                .uw_addr = lw.sw_up.w,
                .us_addr = lw.sw_up.s,
                .ub_addr = lw.sw_up.b,
                .idx_addr = base + pl.top8_idx,
                .out_addr = base + pl.moe_mid,
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
                .cache_slot_addr = c_slot,
                .cache_pool_addr = c_pool,
            };
            b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
            if (run_sh_down) {
                self.dispatchQmm8(b, lw.sh_down, base + pl.sh_mid, base + pl.sh_out, DIM, SHARED_INTER, 128, S, 0);
            }
            b.barrier();

            const dn0 = MoeDownCombinePush{
                .mid_addr = base + pl.moe_mid,
                .w_addr = lw.sw_down.w,
                .s_addr = lw.sw_down.s,
                .b_addr = lw.sw_down.b,
                .idx_addr = base + pl.top8_idx,
                .out_addr = base + pl.moe_down_tmp,
                .M = DIM,
                .K = MOE_INTER,
                .top_k = TOP_K,
                .group_size = 64,
                .phase = 0,
            };
            b.dispatch(self.pipes.moe_down_combine, &dn0, DIM / 4, TOP_K, S);
        }
    }

    fn recordHcMix(self: *const Qwen4Model, b: *vk_ctx.VkCtx.CmdBatch, hc: HcWeights, S: u32) void {
        self.recordHcMixFrom(b, hc, self.dAddr(self.sl.hyper), S);
    }

    fn recordHcMixFrom(self: *const Qwen4Model, b: *vk_ctx.VkCtx.CmdBatch, hc: HcWeights, hyper_addr: u64, S: u32) void {
        const has_inj = (hc.inject.w != 0);
        // Keep both HC reductions identical to single-token SIMD16 on Xe-LPG.
        // Paired norm/down uses SIMD32, and paired up groups the dot products
        // differently. Either change can flip an expert after BF16 rounding.
        const triple = S == 3 and !self.pipes.use_alu_gemm;
        if (triple) {
            // S=3 weight-sharing path: eliminates 3x down_w DRAM reads (486 -> 162 MiB) & 24 KB smem stall!
            const norm_pc = HcFusePush{
                .a_addr = hyper_addr,
                .b_addr = hc.hc_norm,
                .c_addr = self.dAddr(self.sl.hc_normed),
                .d_addr = 0,
                .e_addr = 0,
                .f_addr = 0,
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 5,
            };
            b.dispatch(self.pipes.hc_norm_s3, &norm_pc, 1, S, 1);
            b.barrier();

            self.dispatchQmm8(b, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down_act), HC_LOWRANK, HC_DIM, 64, S, 2);
            if (has_inj) {
                self.dispatchQmm8(b, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), HC_COUNT, HC_DIM, 64, S, 3);
            }
            b.barrier();
        } else {
            // S=1 / even S (S=2,4,8,16): 65-WG 16 KB smem (S=1,2), 33-WG pair weight-sharing for even S>=4!
            const nd_pc = HcNormDownPush{
                .hyper_addr = hyper_addr,
                .hc_norm_addr = hc.hc_norm,
                .hc_normed_addr = self.dAddr(self.sl.hc_normed),
                .down_w_addr = hc.down.w,
                .down_s_addr = hc.down.s,
                .down_b_addr = hc.down.b,
                .down_out_addr = self.dAddr(self.sl.hc_down_act),
                .inj_w_addr = hc.inject.w,
                .inj_s_addr = hc.inject.s,
                .inj_b_addr = hc.inject.b,
                .inj_out_addr = self.dAddr(self.sl.hc_inject),
                .eps = RMS_EPS,
                .S = S,
            };
            if (self.ctx.info.is_discrete) {
                const norm_pc = HcFusePush{
                    .a_addr = hyper_addr,
                    .b_addr = hc.hc_norm,
                    .c_addr = self.dAddr(self.sl.hc_normed),
                    .d_addr = 0,
                    .e_addr = 0,
                    .f_addr = 0,
                    .dim = DIM,
                    .lowrank = HC_LOWRANK,
                    .eps = RMS_EPS,
                    .mode = 0,
                };
                b.dispatch(self.pipes.hc_fuse, &norm_pc, HC_COUNT, S, 1);
                b.barrier();
                if (S >= 2 and (S & 1) == 0) {
                    b.dispatch(self.pipes.hc_norm_down_s2, &nd_pc, if (has_inj) 260 else 256, S / 2, 1);
                } else {
                    b.dispatch(self.pipes.hc_norm_down, &nd_pc, if (has_inj) 260 else 256, S, 1);
                }
            } else if (!self.pipes.use_alu_gemm and ((S >= 4) or (S == 2 and self.pipes.use_simd16)) and (S & 1) == 0) {
                b.dispatch(self.pipes.hc_norm_down_s2, &nd_pc, if (has_inj) 33 else 32, S / 2, 1);
            } else if (self.pipes.hc_up_xmx16 != null) {
                b.dispatch(self.pipes.hc_norm_down, &nd_pc, if (has_inj) 33 else 32, S, 1);
            } else {
                b.dispatch(self.pipes.hc_norm_down, &nd_pc, if (has_inj) 65 else 64, S, 1);
            }
            b.barrier();
        }

        // 2. Fused up_proj + sigmoid * normed + mean_4 -> mixed[S, 2048]
        const pair_up = (!self.pipes.use_alu_gemm and S >= 2 and (S & 1) == 0);
        const up_pc = HcFusePush{
            .a_addr = self.dAddr(self.sl.hc_down_act),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = if (pair_up) 4 else 1,
        };
        const up_rpw: u32 = if (self.pipes.hc_up_xmx16 != null) 8 else 4;
        if (triple) {
            b.dispatch(self.pipes.hc_up_s3, &up_pc, (DIM + up_rpw - 1) / up_rpw, 1, 1);
        } else if (pair_up) {
            b.dispatch(self.pipes.hc_up_s2, &up_pc, (DIM + up_rpw - 1) / up_rpw, S / 2, 1);
        } else if (self.pipes.hc_up_xmx16) |up16| {
            b.dispatch(up16, &up_pc, (DIM + 7) / 8, S, 1);
        } else {
            b.dispatch(self.pipes.hc_fuse, &up_pc, (DIM + 3) / 4, S, 1);
        }
        b.barrier();
    }

    fn recordMtpStep(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        mtp: MtpWeights,
        tok_ids_addr: u64,
        hidden_in_addr: u64,
        S: u32,
        pos0: u32,
        out_tok_addr: u64,
        compute_logits: bool,
    ) void {
        self.recordMtpStepOnSlot(b, mtp, tok_ids_addr, hidden_in_addr, S, pos0, out_tok_addr, compute_logits, 0);
    }

    fn recordMtpStepOnSlot(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        mtp: MtpWeights,
        tok_ids_addr: u64,
        hidden_in_addr: u64,
        S: u32,
        pos0: u32,
        out_tok_addr: u64,
        compute_logits: bool,
        out_slot: u64,
    ) void {
        self.recordMtpStepOnSlotDyn(b, mtp, tok_ids_addr, hidden_in_addr, S, pos0, out_tok_addr, compute_logits, out_slot, 0, 0);
    }

    fn recordMtpStepOnSlotDyn(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        mtp: MtpWeights,
        tok_ids_addr: u64,
        hidden_in_addr: u64,
        S: u32,
        pos0: u32,
        out_tok_addr: u64,
        compute_logits: bool,
        out_slot: u64,
        pos_addr_qk: u64,
        pos_addr_sdpa: u64,
    ) void {
        // 1. Embed affine8 (tile_count=1) -> ple_emb[S, 2048] (in VRAM scratch!)
        const emb_pc = EmbedAffine8Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.ple_emb),
            .tok_ids_addr = tok_ids_addr,
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = 1,
        };
        b.dispatch(self.pipes.embed_affine8, &emb_pc, S, 1, 1);
        b.barrier();

        // 2. Concurrent pre_fc_norm_embedding (2048) & pre_fc_norm_hidden (8192)
        const ne_pc = MtpPrepPush{ .a_addr = self.dAddr(self.sl.ple_emb), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 };
        const nh_pc = MtpPrepPush{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
        b.dispatch(self.pipes.mtp_prep, &ne_pc, S, 1, 1);
        b.dispatch(self.pipes.mtp_prep, &nh_pc, S, 1, 1);
        b.barrier();

        // 3. Concurrent fc_embedding (S rows) & fc_hidden (S*4 stream rows!)
        self.dispatchQmm8(b, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), DIM, DIM, 64, S, 0);
        self.dispatchQmm8(b, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), DIM, DIM, 64, S * HC_COUNT, 0);
        b.barrier();

        // 4. Unit-weight combine into 4 HC streams -> sl.hyper[S, 8192]
        const cb_pc = MtpPrepPush{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 };
        b.dispatch(self.pipes.mtp_prep, &cb_pc, DIM / 256, S, 1);
        b.barrier();

        // 5. Full-Attention + MoE DecoderLayer (mtp.layers.0)
        // NOTE: Because MTP is a 1-layer head, prefill catchup (`compute_logits == false`) ONLY needs
        // to populate `mtp_kv_cache` (K & V)! Skipping q_proj, SDPA, o_proj, and the entire MoE MLP
        // eliminates 100% of dead compute & PCIe traffic during prefill catchup while staying bit-exact!
        const lw = mtp.layer;
        const ac = self.mtp_kv_cache;
        self.recordHcMix(b, lw.attn_hc, S);
        if (compute_logits) {
            self.dispatchQmm8(b, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), ATTN_QG_DIM, DIM, 64, S, 0);
        }
        self.dispatchQmm8(b, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), ATTN_KV_DIM, DIM, 64, S, 0);
        self.dispatchQmm8(b, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), ATTN_KV_DIM, DIM, 64, S, 0);
        b.barrier();

        self.dispatchAttnQkRopeDyn(
            b,
            ac,
            self.dAddr(self.sl.attn_qg),
            self.dAddr(self.sl.attn_k),
            self.dAddr(self.sl.attn_v),
            lw.q_norm,
            lw.k_norm,
            if (compute_logits) self.dAddr(self.sl.attn_q) else 0,
            pos0,
            S,
            pos_addr_qk,
        );
        b.barrier();

        // Prefill-only observation (`compute_logits == false`): MTP is a pure 1-layer FullAttn+MoE block,
        // so its ONLY persistent cross-token state is `mtp_kv_cache` (just written above!). Skip SDPA/o_proj/MoE!
        if (!compute_logits) return;

        // MTP is 1 layer -> after attn_qk_rope populates mtp_kv_cache[pos0..pos0+S-1],
        // ONLY the last token (S-1) needs SDPA, o_proj, mlp_hc, MoE, final_mixer, and LM Head!
        // Cuts MTP layer compute 2x on S=2 and up to 8x on prompt-lookup sync (100% bit-exact!).
        const last_s: u64 = @as(u64, S - 1);
        const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

        self.dispatchAttnSdpaDyn(
            b,
            ac,
            self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
            self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
            self.dAddr(self.sl.attn_out),
            self.dAddr(self.sl.attn_split),
            pos0 + (S - 1),
            1,
            pos_addr_sdpa,
        );
        b.barrier();

        // Super-fused o_proj + HC inject directly into hyper[S-1] (S=1!)
        self.dispatchQmm8Extra(b, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 64, 1, 4);
        b.barrier();

        self.recordHcMixFrom(b, lw.mlp_hc, last_h_addr, 1);
        const rp0 = MoeRouterPush{ .x_addr = self.dAddr(self.sl.mixed), .w_addr = lw.router_w, .idx_out_addr = self.dAddr(self.sl.router_logits), .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
        b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, 1, 1);
        const sh_gu = ShGateUpPush{ .x_addr = self.dAddr(self.sl.mixed), .gw_addr = lw.sh_gate.w, .gs_addr = lw.sh_gate.s, .gb_addr = lw.sh_gate.b, .uw_addr = lw.sh_up.w, .us_addr = lw.sh_up.s, .ub_addr = lw.sh_up.b, .out_addr = self.dAddr(self.sl.sh_mid), .H = SHARED_INTER, .K = DIM };
        b.dispatch(self.pipes.sh_gate_up, &sh_gu, SHARED_INTER / 4, 1, 1);
        self.dispatchQmm8(b, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 1, DIM, 64, 1, 0);
        b.barrier();

        const rp1 = MoeRouterPush{ .x_addr = self.dAddr(self.sl.router_logits), .w_addr = 0, .idx_out_addr = self.dAddr(self.sl.top8_idx), .w_out_addr = self.dAddr(self.sl.top8_w), .dim = 1, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
        b.dispatch(self.pipes.moe_router, &rp1, 1, 1, 1);
        self.dispatchQmm8(b, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), DIM, SHARED_INTER, 128, 1, 0);
        b.barrier();

        const gu_pc = MoeGateUpPush{ .x_addr = self.dAddr(self.sl.mixed), .gw_addr = lw.sw_gate.w, .gs_addr = lw.sw_gate.s, .gb_addr = lw.sw_gate.b, .uw_addr = lw.sw_up.w, .us_addr = lw.sw_up.s, .ub_addr = lw.sw_up.b, .idx_addr = self.dAddr(self.sl.top8_idx), .out_addr = self.dAddr(self.sl.moe_mid), .H = MOE_INTER, .K = DIM, .top_k = TOP_K, .group_size = 64 };
        b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, 1);
        b.barrier();

        const dnf = MoeDownFusedPush{ .mid_addr = self.dAddr(self.sl.moe_mid), .w_addr = lw.sw_down.w, .s_addr = lw.sw_down.s, .b_addr = lw.sw_down.b, .idx_addr = self.dAddr(self.sl.top8_idx), .rw_addr = self.dAddr(self.sl.top8_w), .sh_out_addr = self.dAddr(self.sl.sh_out), .sh_egate_addr = self.dAddr(self.sl.sh_egate), .hc_inject_addr = self.dAddr(self.sl.hc_inject), .hyper_addr = last_h_addr, .M = DIM, .K = MOE_INTER };
        const dn_wgx_mtp: u32 = if (self.pipes.use_simd16) (DIM / 8) else (DIM / 4);
        b.dispatch(self.pipes.moe_down_fused, &dnf, dn_wgx_mtp, 1, 1);
        b.barrier();

        // 6. Save last token's multi-stream -> mtp_own_hidden CONCURRENTLY with final_mixer (saves 1 barrier!)
        const cp_pc = MtpPrepPush{ .a_addr = last_h_addr, .b_addr = 0, .c_addr = self.dAddr(self.sl.mtp_own_hidden), .dim = HC_DIM, .eps = 0.0, .mode = 2 };
        b.dispatch(self.pipes.mtp_prep, &cp_pc, HC_DIM / 256, 1, 1);

        if (compute_logits) {
            // Final HC mixer reads last_h_addr directly (in parallel with mtp_prep copy!) -> lm_head -> argmax
            // Keep logits_bf16 in VRAM scratch on discrete GPUs (eliminates ~4 ms/step of 2-byte PCIe stores!).
            const logits_a = self.dAddr(self.sl.logits_bf16) + out_slot * VOCAB * 2;
            const out_val_a = self.sAddr(self.sl.out_val) + out_slot * 4;
            self.recordHcMixFrom(b, mtp.final_mixer, last_h_addr, 1);
            const lm_pc = QmmAffine6Push{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = logits_a,
                .M = VOCAB,
                .K = DIM,
                .group_size = 64,
                .S = 1,
            };
            b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
            b.barrier();

            self.recordArgmaxFastAtSlot(b, logits_a, self.scratch.addr, self.sl, out_tok_addr, out_val_a, 1, false, out_slot);
        } else {
            b.barrier();
        }
    }

    /// Copy trunk's pre-final-mixer hidden stream `hyper[slot]` (16 KB) into `dst_slot` of `mtp_hidden_in` or `mtp_prev_tail`.
    pub fn copyTrunkHyperToMtpIn(self: *Qwen4Model, trunk_slot: usize, mtp_slot: usize) void {
        const bytes: usize = HC_DIM * 2;
        const src_off: usize = @as(usize, @intCast(self.sl.hyper)) + trunk_slot * bytes;
        const dst_off: usize = @as(usize, @intCast(self.sl.mtp_hidden_in)) + mtp_slot * bytes;
        @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], self.scratch.mapped[src_off .. src_off + bytes]);
    }

    pub fn saveTrunkTail(self: *Qwen4Model, trunk_slot: usize) void {
        const bytes: usize = HC_DIM * 2;
        const src_off: usize = @as(usize, @intCast(self.sl.hyper)) + trunk_slot * bytes;
        const dst_off: usize = @intCast(self.sl.mtp_prev_tail);
        @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], self.scratch.mapped[src_off .. src_off + bytes]);
    }

    pub fn saveMtpInToTail(self: *Qwen4Model, mtp_slot: usize) void {
        const bytes: usize = HC_DIM * 2;
        const src_off: usize = @as(usize, @intCast(self.sl.mtp_hidden_in)) + mtp_slot * bytes;
        const dst_off: usize = @intCast(self.sl.mtp_prev_tail);
        @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], self.scratch.mapped[src_off .. src_off + bytes]);
    }

    pub fn commitFastAccept(self: *Qwen4Model, pos0: u32, S: u32) void {
        self.pos = pos0 + S;
        self.slot_pos[0] = self.pos;
        if (self.pos > self.slot_high_water[0]) self.slot_high_water[0] = self.pos;
        self.slot_ple_prev[0] = self.ple_prev_toks;
        self.gdn_state_buf_idx ^= 1;
    }

    pub fn copyTailToMtpIn(self: *Qwen4Model, mtp_slot: usize) void {
        const bytes: usize = HC_DIM * 2;
        const src_off: usize = @intCast(self.sl.mtp_prev_tail);
        const dst_off: usize = @as(usize, @intCast(self.sl.mtp_hidden_in)) + mtp_slot * bytes;
        @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], self.scratch.mapped[src_off .. src_off + bytes]);
    }

    /// Copy `count` contiguous rows of `prefill_scratch.hyper[prefill_start..]` into `mtp_hidden_in[mtp_start..]`
    /// AND save `prefill_scratch.hyper[tail_slot]` into `mtp_prev_tail` in ONE zero-alloc GPU transfer!
    pub fn copyPrefillMtpChunk(self: *Qwen4Model, prefill_start: usize, mtp_start: usize, count: usize, tail_slot: usize) void {
        const ps = self.prefill_scratch orelse return;
        const row_bytes: u64 = HC_DIM * 2;
        const tail_src: u64 = self.psl.hyper + @as(u64, tail_slot) * row_bytes;
        const tail_dst: u64 = self.sl.mtp_prev_tail;
        if (ps.is_host_visible) {
            if (count > 0) {
                const s: usize = @intCast(self.psl.hyper + @as(u64, prefill_start) * row_bytes);
                const d: usize = @intCast(self.sl.mtp_hidden_in + @as(u64, mtp_start) * row_bytes);
                const n: usize = @intCast(@as(u64, count) * row_bytes);
                @memcpy(self.scratch.mapped[d .. d + n], ps.mapped[s .. s + n]);
            }
            const ts: usize = @intCast(tail_src);
            const td: usize = @intCast(tail_dst);
            const rb: usize = @intCast(row_bytes);
            @memcpy(self.scratch.mapped[td .. td + rb], ps.mapped[ts .. ts + rb]);
            return;
        }
        var b = self.ctx.batch();
        b.begin() catch return;
        if (count > 0) {
            b.copyBuf(
                ps,
                self.psl.hyper + @as(u64, prefill_start) * row_bytes,
                self.scratch,
                self.sl.mtp_hidden_in + @as(u64, mtp_start) * row_bytes,
                @as(u64, count) * row_bytes,
            );
        }
        b.copyBuf(ps, tail_src, self.scratch, tail_dst, row_bytes);
        b.submitAndWait() catch {};
    }

    pub fn copyPrefillHyperToMtpIn(self: *Qwen4Model, prefill_slot: usize, mtp_slot: usize) void {
        const ps = self.prefill_scratch orelse return;
        const bytes: usize = HC_DIM * 2;
        const src_off: u64 = self.psl.hyper + @as(u64, prefill_slot) * bytes;
        const dst_off: usize = @as(usize, @intCast(self.sl.mtp_hidden_in)) + mtp_slot * bytes;
        if (ps.is_host_visible) {
            const s: usize = @intCast(src_off);
            @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], ps.mapped[s .. s + bytes]);
        } else {
            var b = self.ctx.batch();
            b.begin() catch return;
            b.copyBuf(ps, src_off, self.scratch, @intCast(dst_off), bytes);
            b.submitAndWait() catch {};
        }
    }

    pub fn savePrefillTail(self: *Qwen4Model, prefill_slot: usize) void {
        const ps = self.prefill_scratch orelse return;
        const bytes: usize = HC_DIM * 2;
        const src_off: u64 = self.psl.hyper + @as(u64, prefill_slot) * bytes;
        const dst_off: usize = @intCast(self.sl.mtp_prev_tail);
        if (ps.is_host_visible) {
            const s: usize = @intCast(src_off);
            @memcpy(self.scratch.mapped[dst_off .. dst_off + bytes], ps.mapped[s .. s + bytes]);
        } else {
            var b = self.ctx.batch();
            b.begin() catch return;
            b.copyBuf(ps, src_off, self.scratch, @intCast(dst_off), bytes);
            b.submitAndWait() catch {};
        }
    }

    pub fn getLogitsBf16(self: *const Qwen4Model, slot: usize) []const u16 {
        const off: usize = @as(usize, @intCast(self.sl.logits_bf16)) + slot * VOCAB * 2;
        if (self.vram_scratch) |vs| {
            var b = self.ctx.batch();
            b.begin() catch {};
            b.copyBuf(vs, @intCast(off), self.scratch, @intCast(off), VOCAB * 2);
            b.submitAndWait() catch {};
        }
        const ptr: [*]const u16 = @ptrCast(@alignCast(self.scratch.mapped + off));
        return ptr[0..VOCAB];
    }

    pub fn getPrefillLogitsBf16(self: *const Qwen4Model) []const u16 {
        const ps = self.prefill_scratch.?;
        if (!ps.is_host_visible) {
            const dst_off: usize = @intCast(self.sl.logits_bf16);
            var b = self.ctx.batch();
            b.begin() catch {};
            b.copyBuf(ps, self.psl.logits_bf16, self.scratch, @intCast(dst_off), VOCAB * 2);
            b.submitAndWait() catch {};
            const ptr: [*]const u16 = @ptrCast(@alignCast(self.scratch.mapped + dst_off));
            return ptr[0..VOCAB];
        }
        const off: usize = @intCast(self.psl.logits_bf16);
        const ptr: [*]const u16 = @ptrCast(@alignCast(ps.mapped + off));
        return ptr[0..VOCAB];
    }

    pub const GpuCands = struct {
        ids: []const u32,
        vals: []const f32,
        overflow: bool,
    };

    pub fn getGpuCands(self: *const Qwen4Model, slot: usize) GpuCands {
        const cnt_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_cnt))));
        const raw_cnt = cnt_ptr[slot];
        if (raw_cnt == 0 or raw_cnt > MAX_GPU_CANDS) {
            return .{ .ids = &.{}, .vals = &.{}, .overflow = true };
        }
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_ids)) + slot * MAX_GPU_CANDS * 4));
        const vals_ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.cand_vals)) + slot * MAX_GPU_CANDS * 4));
        return .{ .ids = ids_ptr[0..raw_cnt], .vals = vals_ptr[0..raw_cnt], .overflow = false };
    }

    pub fn getPrefillGpuCands(self: *const Qwen4Model) GpuCands {
        const ps = self.prefill_scratch orelse return .{ .ids = &.{}, .vals = &.{}, .overflow = true };
        if (!ps.is_host_visible) return self.getGpuCands(0);
        const cnt_ptr: [*]const u32 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(self.psl.cand_cnt))));
        const raw_cnt = cnt_ptr[0];
        if (raw_cnt == 0 or raw_cnt > MAX_GPU_CANDS) {
            return .{ .ids = &.{}, .vals = &.{}, .overflow = true };
        }
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(self.psl.cand_ids))));
        const vals_ptr: [*]const f32 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(self.psl.cand_vals))));
        return .{ .ids = ids_ptr[0..raw_cnt], .vals = vals_ptr[0..raw_cnt], .overflow = false };
    }

    pub const PrefixSnapshot = struct {
        tokens: []u32,
        gdn_state: []u8,
        gdn_conv: []u8,
        ple_conv: []u8,
        mtp_prev_tail: [HC_DIM * 2]u8,
        ple_prev_toks: [2]u32,
        pos: u32,
        mtp_pos: u32,

        pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.tokens));
            std.crypto.secureZero(u8, self.gdn_state);
            std.crypto.secureZero(u8, self.gdn_conv);
            std.crypto.secureZero(u8, self.ple_conv);
            std.crypto.secureZero(u8, &self.mtp_prev_tail);
            allocator.free(self.tokens);
            allocator.free(self.gdn_state);
            allocator.free(self.gdn_conv);
            allocator.free(self.ple_conv);
        }
    };

    pub fn capturePrefixSnapshotSlot(self: *const Qwen4Model, allocator: std.mem.Allocator, slot: u32, tokens: []const u32) !PrefixSnapshot {
        std.debug.assert(slot < self.num_slots);
        const ple_sz: usize = 9 * HC_DIM * 2;
        const ple_off: usize = @intCast(self.sl.ple_conv_state + @as(u64, slot) * ple_sz);
        const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
        const stride_usize: usize = @intCast(self.gdn_state_stride);
        const cur_off: u64 = if (slot == 0)
            @as(u64, self.gdn_state_buf_idx) * self.gdn_state_stride
        else
            (@as(u64, slot) + 1) * self.gdn_state_stride;
        const conv_off: u64 = @as(u64, slot) * self.conv_slot_stride;
        const conv_sz: usize = @intCast(self.conv_slot_stride);

        const gdn_state = try allocator.alloc(u8, stride_usize);
        errdefer {
            std.crypto.secureZero(u8, gdn_state);
            allocator.free(gdn_state);
        }
        try self.ctx.downloadBuf(self.gdn_state_slab, cur_off, gdn_state);
        const gdn_conv = try allocator.alloc(u8, conv_sz);
        errdefer {
            std.crypto.secureZero(u8, gdn_conv);
            allocator.free(gdn_conv);
        }
        try self.ctx.downloadBuf(self.gdn_conv_slab, conv_off, gdn_conv);
        var snap = PrefixSnapshot{
            .tokens = try allocator.dupe(u32, tokens),
            .gdn_state = gdn_state,
            .gdn_conv = gdn_conv,
            .ple_conv = try allocator.dupe(u8, self.scratch.mapped[ple_off .. ple_off + ple_sz]),
            .mtp_prev_tail = [_]u8{0} ** (HC_DIM * 2),
            .ple_prev_toks = if (slot == 0) self.ple_prev_toks else self.slot_ple_prev[slot],
            .pos = if (slot == 0) self.pos else self.slot_pos[slot],
            .mtp_pos = if (slot == 0) self.mtp_pos else 0,
        };
        if (slot == 0) {
            @memcpy(&snap.mtp_prev_tail, self.scratch.mapped[tail_off .. tail_off + HC_DIM * 2]);
        }
        return snap;
    }

    pub fn capturePrefixSnapshot(self: *const Qwen4Model, allocator: std.mem.Allocator, tokens: []const u32) !PrefixSnapshot {
        return self.capturePrefixSnapshotSlot(allocator, 0, tokens);
    }

    pub const KvBackup = struct {
        buf: vk_ctx.GpuBuf,
        pos: u32,
        mtp_pos: u32,
        has_mtp: bool = true,

        pub fn deinit(self: *const KvBackup, ctx: *const vk_ctx.VkCtx) void {
            if (self.buf.is_host_visible and self.buf.size > 0) {
                std.crypto.secureZero(u8, self.buf.slice());
            }
            ctx.freeBuf(self.buf);
        }
    };

    fn recordKvTransferSlot(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        slot: u32,
        backup: *const KvBackup,
        is_upload: bool,
        copy_pos: u32,
        copy_mtp_pos: u32,
    ) void {
        const vec_bytes: u64 = if (self.kv_q8) ATTN_HD else (ATTN_HD * 2);
        const head_stride: u64 = @as(u64, self.max_ctx) * vec_bytes;
        const scale_head_stride: u64 = @as(u64, self.max_ctx) * 4;
        const kv_base: u64 = @as(u64, slot) * self.kv_slot_stride;
        var packed_off: u64 = 0;

        // Helper for transferring 1 layer's [K, V (+ K_sc, V_sc if Q8_0)] using v0.4.0 per_layer_kv_sz layout!
        const xferLayer = struct {
            fn run(
                kv_q8: bool,
                one_data: u64,
                one_sc: u64,
                h_stride: u64,
                sc_h_stride: u64,
                v_bytes: u64,
                cb: *vk_ctx.VkCtx.CmdBatch,
                slab: vk_ctx.GpuBuf,
                lb: u64,
                bk_buf: vk_ctx.GpuBuf,
                p_off: *u64,
                up: bool,
                copy_n: u32,
                cap_n: u32,
            ) void {
                const data_copy = @as(u64, copy_n) * v_bytes;
                const data_cap = @as(u64, cap_n) * v_bytes;
                // K and V data buffers (bi=0 -> K, bi=1 -> V)
                for (0..2) |bi| {
                    const data_base = lb + @as(u64, bi) * one_data;
                    for (0..ATTN_NKV) |h| {
                        const slab_off = data_base + @as(u64, h) * h_stride;
                        if (data_copy > 0) {
                            if (up) cb.copyBuf(bk_buf, p_off.*, slab, slab_off, data_copy) else cb.copyBuf(slab, slab_off, bk_buf, p_off.*, data_copy);
                        }
                        p_off.* += data_cap;
                    }
                }
                // K and V scale buffers when Q8_0
                if (kv_q8) {
                    const sc_copy = @as(u64, copy_n) * 4;
                    const sc_cap = @as(u64, cap_n) * 4;
                    for (0..2) |bi| {
                        const sc_base = lb + 2 * one_data + @as(u64, bi) * one_sc;
                        for (0..ATTN_NKV) |h| {
                            const slab_off = sc_base + @as(u64, h) * sc_h_stride;
                            if (sc_copy > 0) {
                                if (up) cb.copyBuf(bk_buf, p_off.*, slab, slab_off, sc_copy) else cb.copyBuf(slab, slab_off, bk_buf, p_off.*, sc_copy);
                            }
                            p_off.* += sc_cap;
                        }
                    }
                }
            }
        }.run;

        // 1. 10 FullAttention layers for `slot`
        for (0..NUM_ATTN_LAYERS) |l| {
            xferLayer(self.kv_q8, self.one_kv_data_sz, self.one_kv_sc_sz, head_stride, scale_head_stride, vec_bytes, b, self.attn_kv_slab, kv_base + @as(u64, l) * self.per_layer_kv_sz, backup.buf, &packed_off, is_upload, copy_pos, backup.pos);
        }
        // 2. 1 MTP FullAttention layer (slot 0 only, if loaded and present in backup)
        if (slot == 0 and backup.has_mtp) {
            if (self.mtp_kv_slab) |mkv| {
                xferLayer(self.kv_q8, self.one_kv_data_sz, self.one_kv_sc_sz, head_stride, scale_head_stride, vec_bytes, b, mkv, 0, backup.buf, &packed_off, is_upload, copy_mtp_pos, backup.mtp_pos);
            }
        }
    }

    /// Snapshot slot `slot`'s FullAttn (+ MTP on slot 0) KV caches [0..pos) into ONE pinned host-RAM Vulkan buffer!
    pub fn captureKvBackupSlot(self: *const Qwen4Model, slot: u32, pos: u32, mtp_pos: u32) !KvBackup {
        std.debug.assert(slot < self.num_slots);
        const include_mtp = (slot == 0 and self.mtp_kv_slab != null and mtp_pos > 0);
        const eff_mtp_pos: u32 = if (include_mtp) mtp_pos else 0;
        const vec_bytes: u64 = if (self.kv_q8) ATTN_HD else (ATTN_HD * 2);
        const per_tok_per_buf: u64 = @as(u64, ATTN_NKV) * (vec_bytes + if (self.kv_q8) @as(u64, 4) else 0);
        const attn_bytes: u64 = (NUM_ATTN_LAYERS * 2) * @as(u64, pos) * per_tok_per_buf;
        const mtp_bytes: u64 = if (include_mtp) (2 * @as(u64, eff_mtp_pos) * per_tok_per_buf) else 0;
        const total_bytes: u64 = @max(@as(u64, 256), (attn_bytes + mtp_bytes + 255) & ~@as(u64, 255));

        const buf = try self.ctx.allocBuf(total_bytes);
        errdefer {
            if (buf.is_host_visible and buf.size > 0) std.crypto.secureZero(u8, buf.slice());
            self.ctx.freeBuf(buf);
        }
        const backup = KvBackup{ .buf = buf, .pos = pos, .mtp_pos = eff_mtp_pos, .has_mtp = include_mtp };

        var b = self.ctx.batch();
        try b.begin();
        self.recordKvTransferSlot(&b, slot, &backup, false, pos, eff_mtp_pos);
        try b.submitAndWait();
        return backup;
    }

    /// Snapshot live FullAttn + MTP KV caches [0..pos) into ONE pinned host-RAM Vulkan buffer via ONE DMA batch!
    pub fn captureKvBackup(self: *const Qwen4Model, pos: u32, mtp_pos: u32) !KvBackup {
        return self.captureKvBackupSlot(0, pos, mtp_pos);
    }

    /// Restore slot `slot`'s FullAttn (+ MTP on slot 0) KV caches [0..restore_pos) from pinned host-RAM backup!
    pub fn restoreKvBackupSlot(self: *Qwen4Model, slot: u32, backup: *const KvBackup, restore_pos: u32, restore_mtp_pos: u32) !void {
        std.debug.assert(slot < self.num_slots);
        const p = @min(restore_pos, backup.pos);
        const mp = if (slot == 0 and backup.has_mtp) @min(restore_mtp_pos, backup.mtp_pos) else 0;
        var b = self.ctx.batch();
        try b.begin();
        self.recordKvTransferSlot(&b, slot, backup, true, p, mp);
        try b.submitAndWait();
        if (p > self.slot_high_water[slot]) self.slot_high_water[slot] = p;
        if (slot == 0 and mp > self.mtp_high_water) self.mtp_high_water = mp;
    }

    /// Restore FullAttn + MTP KV caches [0..restore_pos) from pinned host-RAM backup in ONE DMA batch!
    pub fn restoreKvBackup(self: *Qwen4Model, backup: *const KvBackup, restore_pos: u32, restore_mtp_pos: u32) !void {
        return self.restoreKvBackupSlot(0, backup, restore_pos, restore_mtp_pos);
    }

    pub fn restorePrefixSnapshotSlot(self: *Qwen4Model, slot: u32, snap: *const PrefixSnapshot) void {
        std.debug.assert(slot < self.num_slots);
        const ple_sz: usize = 9 * HC_DIM * 2;
        const ple_off: usize = @intCast(self.sl.ple_conv_state + @as(u64, slot) * ple_sz);
        const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
        const gdn_off: u64 = if (slot == 0) 0 else (@as(u64, slot) + 1) * self.gdn_state_stride;
        const conv_off: u64 = @as(u64, slot) * self.conv_slot_stride;
        self.ctx.uploadBuf(self.gdn_state_slab, gdn_off, snap.gdn_state) catch {};
        self.ctx.uploadBuf(self.gdn_conv_slab, conv_off, snap.gdn_conv) catch {};
        @memcpy(self.scratch.mapped[ple_off .. ple_off + ple_sz], snap.ple_conv);
        self.slot_pos[slot] = snap.pos;
        if (snap.pos > self.slot_high_water[slot]) self.slot_high_water[slot] = snap.pos;
        self.slot_ple_prev[slot] = snap.ple_prev_toks;
        if (slot == 0) {
            self.gdn_state_buf_idx = 0;
            @memcpy(self.scratch.mapped[tail_off .. tail_off + HC_DIM * 2], &snap.mtp_prev_tail);
            self.ple_prev_toks = snap.ple_prev_toks;
            self.pos = snap.pos;
            self.mtp_pos = snap.mtp_pos;
            if (snap.mtp_pos > self.mtp_high_water) self.mtp_high_water = snap.mtp_pos;
        }
    }

    pub fn restorePrefixSnapshot(self: *Qwen4Model, snap: *const PrefixSnapshot) void {
        self.restorePrefixSnapshotSlot(0, snap);
    }

    /// Observe `tokens[0..S]` paired with `mtp_hidden_in[0..S]` (prefill catchup, no logits).
    pub fn mtpObserveBatch(self: *Qwen4Model, tokens: []const u32) !void {
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        const S: u32 = @intCast(tokens.len);
        if (S == 0) return;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (tokens, 0..) |t, i| tok_dst[i] = t;

        var b = self.ctx.batch();
        try b.begin();
        self.recordMtpStep(&b, mtp, self.sAddr(self.sl.tok_ids), self.sAddr(self.sl.mtp_hidden_in), S, self.mtp_pos, 0, false);
        try b.submitAndWait();
        self.mtp_pos += S;
    }

    /// Observe an entire `prefillChunk` (`1..512` tokens) into the 1-layer MTP KV cache in ONE SINGLE Vulkan submit!
    /// Uses KV-only batched Tensor Core prefill directly on `ps` (ZERO MoE MLP, ZERO SDPA, ZERO q_proj, ZERO host copies!)
    /// Works identically on both discrete VRAM `ps` and Apple UMA `ps`, and both Q8_0 and BF16 KV caches!
    pub fn mtpObservePrefillChunk(self: *Qwen4Model, chunk: []const u32, is_first_chunk: bool) !void {
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        const ps = self.prefill_scratch orelse return;
        const chunk_len = chunk.len;
        if (chunk_len == 0) return;

        const pl = self.psl;
        const base = ps.addr;
        const tok_base_addr: u64 = if (ps.is_host_visible)
            base + pl.tok_ids
        else
            self.prefill_io.?.addr;
        const row_bytes: u64 = HC_DIM * 2;

        var b = self.ctx.batch();
        try b.begin();

        // 1. If continuing from a previous chunk, observe (chunk[0], old mtp_prev_tail) on decode scratch (S=1, KV-only)
        if (!is_first_chunk) {
            self.recordMtpStep(&b, mtp, tok_base_addr, self.sAddr(self.sl.mtp_prev_tail), 1, self.mtp_pos, 0, false);
            self.mtp_pos += 1;
        }

        // 2. Save ps.hyper[chunk_len - 1] -> scratch.mtp_prev_tail (non-overlapping with step 3 which writes 0..chunk_len-2!)
        b.copyBuf(ps, pl.hyper + @as(u64, chunk_len - 1) * row_bytes, self.scratch, self.sl.mtp_prev_tail, row_bytes);

        // 3. Observe ALL remaining `S_m = chunk_len - 1` tokens in ONE batched KV-only Tensor Core pass on `ps`!
        if (chunk_len > 1) {
            const S_m: u32 = @intCast(chunk_len - 1);
            const lw = mtp.layer;
            const ac = self.mtp_kv_cache;

            const emb_pc = EmbedAffine8Push{
                .w_addr = self.embed_tokens.w,
                .s_addr = self.embed_tokens.s,
                .b_addr = self.embed_tokens.b,
                .out_bf16 = base + pl.ple_emb,
                .tok_ids_addr = tok_base_addr + 4, // chunk[1..]
                .tok_id = 0,
                .dim = DIM,
                .group_size = 64,
                .tile_count = 1,
            };
            b.dispatch(self.pipes.embed_affine8, &emb_pc, S_m, 1, 1);
            b.barrier();

            const ne_pc = MtpPrepPush{ .a_addr = base + pl.ple_emb, .b_addr = mtp.pre_fc_norm_embedding, .c_addr = base + pl.ple_val, .dim = DIM, .eps = RMS_EPS, .mode = 0 };
            const nh_pc = MtpPrepPush{ .a_addr = base + pl.hyper, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = base + pl.hc_normed, .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
            b.dispatch(self.pipes.mtp_prep, &ne_pc, S_m, 1, 1);
            b.dispatch(self.pipes.mtp_prep, &nh_pc, S_m, 1, 1);
            b.barrier();

            self.dispatchQmm8(&b, mtp.fc_embedding, base + pl.ple_val, base + pl.block_out, DIM, DIM, 64, S_m, 0);
            self.dispatchQmm8(&b, mtp.fc_hidden, base + pl.hc_normed, base + pl.ple_key, DIM, DIM, 64, S_m * HC_COUNT, 0);
            b.barrier();

            const cb_pc = MtpPrepPush{ .a_addr = base + pl.ple_key, .b_addr = base + pl.block_out, .c_addr = base + pl.hyper, .dim = DIM, .eps = RMS_EPS, .mode = 1 };
            b.dispatch(self.pipes.mtp_prep, &cb_pc, DIM / 256, S_m, 1);
            b.barrier();

            self.recordHcMixOn(&b, lw.attn_hc, base, pl, base + pl.hyper, S_m);
            self.dispatchQmm8(&b, lw.k_proj, base + pl.mixed, base + pl.attn_k, ATTN_KV_DIM, DIM, 64, S_m, 0);
            self.dispatchQmm8(&b, lw.v_proj, base + pl.mixed, base + pl.attn_v, ATTN_KV_DIM, DIM, 64, S_m, 0);
            b.barrier();

            self.dispatchAttnQkRope(&b, ac, base + pl.attn_qg, base + pl.attn_k, base + pl.attn_v, lw.q_norm, lw.k_norm, 0, self.mtp_pos, S_m);
            self.mtp_pos += S_m;
        }
        try b.submitAndWait();
    }

    /// Chain ALL `num_draft` MTP draft steps in ONE SINGLE Vulkan submit (ZERO CPU-GPU round-trips between draft tokens!).
    /// `seed_tokens` (len 1 normally: `[anchor]`, or len 2 on all-accept: `[prev_last_draft, anchor]`)
    /// is paired with `mtp_hidden_in[0..seed_tokens.len]`.
    pub fn startPleBackgroundWarmup(self: *Qwen4Model) void {
        // Skip background 11.9-14 GiB PLE prefaulting when MoE is pinned in host RAM (<=20 GiB discrete GPUs)
        // or on <=24 GiB UMA laptops (prevents swap thrashing) unless NANOVK_WAIT_PLE=1 is set.
        // Full-VRAM GPUs (RTX 5090) and 64+ GiB UMA (M1 Ultra) run background PLE warmup cleanly!
        const tight_ram = self.store.keep_trunk_moe_in_ram or (!self.ctx.info.is_discrete and self.ctx.info.device_local_bytes <= 24 * 1024 * 1024 * 1024);
        if (tight_ram and std.c.getenv("NANOVK_WAIT_PLE") == null) return;
        self.ple_table.startBackgroundWarmup();
    }

    pub fn waitPleWarmup(self: *Qwen4Model) void {
        self.ple_table.waitWarmup();
    }

    /// Fused Commit + MTP Draft in ONE SINGLE Vulkan submit (ZERO barrier between them!):
    /// Runs `recordCommitSpec(pos0, verify_S, keep)` (30 trunk GDN states) CONCURRENTLY with `recordMtpStep`!
    /// Completely hides the ~0.60 ms/rd commit behind the ~2.2 ms MTP draft!
    pub fn mtpCommitAndDraft(
        self: *Qwen4Model,
        commit_pos0: u32,
        commit_S: u32,
        commit_keep: u32,
        seed_tokens: []const u32,
        num_draft: u32,
        out_draft: *[MAX_BATCH]u32,
    ) !void {
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        std.debug.assert(seed_tokens.len >= 1 and seed_tokens.len <= MAX_BATCH);
        std.debug.assert(num_draft >= 1 and num_draft < MAX_BATCH);

        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (seed_tokens, 0..) |t, i| tok_dst[i] = t;

        var b = self.ctx.batch();
        try b.begin();

        // 1. MTP draft chain (starts immediately with ZERO commit barrier stall!)
        // Writes draft step k logits/cands to slot k (0, 1, ...) so temp>0 sampling has full q_dist for each step!
        var cur_pos = self.mtp_pos;
        const seed_len: u32 = @intCast(seed_tokens.len);
        self.recordMtpStepOnSlot(&b, mtp, self.sAddr(self.sl.tok_ids), self.sAddr(self.sl.mtp_hidden_in), seed_len, cur_pos, self.sAddr(self.sl.mtp_draft_toks), true, 0);
        cur_pos += seed_len;
        for (1..num_draft) |k| {
            b.barrier();
            const prev_tok_addr = self.sAddr(self.sl.mtp_draft_toks) + @as(u64, k - 1) * 4;
            const next_tok_addr = self.sAddr(self.sl.mtp_draft_toks) + @as(u64, k) * 4;
            self.recordMtpStepOnSlot(&b, mtp, prev_tok_addr, self.dAddr(self.sl.mtp_own_hidden), 1, cur_pos, next_tok_addr, true, @intCast(k));
            cur_pos += 1;
        }
        // 2. Trunk GDN commit: O(1) ping-pong pointer flip on full accept (ZERO dispatches!),
        //    or disjoint fallback commit overlapped with trailing argmax on partial accept/reject!
        self.recordCommitSpec(&b, commit_pos0, commit_S, commit_keep);
        try b.submitAndWait();
        self.mtp_pos = cur_pos;

        const d_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.mtp_draft_toks))));
        for (0..num_draft) |k| out_draft[k] = d_ptr[k];
    }

    pub fn mtpCommitAndObserve(
        self: *Qwen4Model,
        commit_pos0: u32,
        commit_S: u32,
        commit_keep: u32,
        obs_tokens: []const u32,
    ) !void {
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        var b = self.ctx.batch();
        try b.begin();
        if (obs_tokens.len > 0) {
            std.debug.assert(obs_tokens.len <= MAX_BATCH);
            const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
            for (obs_tokens, 0..) |t, i| tok_dst[i] = t;
            self.recordMtpStepOnSlot(&b, mtp, self.sAddr(self.sl.tok_ids), self.sAddr(self.sl.mtp_hidden_in), @intCast(obs_tokens.len), self.mtp_pos, self.sAddr(self.sl.mtp_draft_toks), false, 0);
        }
        self.recordCommitSpec(&b, commit_pos0, commit_S, commit_keep);
        try b.submitAndWait();
        self.mtp_pos += @intCast(obs_tokens.len);
    }

    pub fn mtpDraftChain(self: *Qwen4Model, seed_tokens: []const u32, num_draft: u32, out_draft: *[MAX_BATCH]u32) !void {
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        std.debug.assert(seed_tokens.len >= 1 and seed_tokens.len <= MAX_BATCH);
        std.debug.assert(num_draft >= 1 and num_draft < MAX_BATCH);

        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (seed_tokens, 0..) |t, i| tok_dst[i] = t;

        var b = self.ctx.batch();
        try b.begin();
        var cur_pos = self.mtp_pos;

        // Step 0: seed_tokens[0..seed_len] + mtp_hidden_in -> draft_toks[0] (slot 0)
        const seed_len: u32 = @intCast(seed_tokens.len);
        self.recordMtpStepOnSlot(&b, mtp, self.sAddr(self.sl.tok_ids), self.sAddr(self.sl.mtp_hidden_in), seed_len, cur_pos, self.sAddr(self.sl.mtp_draft_toks), true, 0);
        cur_pos += seed_len;

        // Steps 1..num_draft-1: chain draft_toks[k-1] + mtp_own_hidden -> draft_toks[k] directly on GPU (slot k)!
        for (1..num_draft) |k| {
            b.barrier();
            const prev_tok_addr = self.sAddr(self.sl.mtp_draft_toks) + @as(u64, k - 1) * 4;
            const next_tok_addr = self.sAddr(self.sl.mtp_draft_toks) + @as(u64, k) * 4;
            self.recordMtpStepOnSlot(&b, mtp, prev_tok_addr, self.dAddr(self.sl.mtp_own_hidden), 1, cur_pos, next_tok_addr, true, @intCast(k));
            cur_pos += 1;
        }
        try b.submitAndWait();
        self.mtp_pos = cur_pos;

        const d_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.mtp_draft_toks))));
        for (0..num_draft) |k| out_draft[k] = d_ptr[k];
    }

    pub const BatchResult = struct {
        next_toks: [MAX_BATCH]u32,
        max_logits: [MAX_BATCH]f32,
        spec_next_draft: u32 = 0,
        spec_next_draft2: u32 = 0,
        count: u32,
        dispatches: u32,
        barriers: u32,
    };

    /// Executes S = 1..16 tokens through ALL 40 Qwen4-35B-A3B layers in ONE SINGLE Vulkan submit!
    /// When `spec_verify == true`: GDN state is NOT overwritten (ZERO 1 GB rollback snapshots!),
    /// and tiny qkv/a/b inputs + conv histories are saved for exact `commitSpec(pos0, S, keep)`!
    pub fn stepBatch(
        self: *Qwen4Model,
        tokens: []const u32,
        compute_logits: bool,
        write_logits_f32: bool,
        spec_verify: bool,
    ) !BatchResult {
        return self.stepBatchInner(tokens, compute_logits, write_logits_f32, spec_verify, 0);
    }

    /// 1-Submit Fused Speculative Verify (S=2) + Speculative Next-Round MTP Draft (1 or 2 tokens)!
    /// Eliminates the second vkQueueSubmit + CPU fence round-trip on every accepted round!
    /// Writes verify outputs to slots 0..1 and speculative MTP draft logits/cands to slots 4..5 (zero overlap).
    pub fn stepVerifyAndDraft(self: *Qwen4Model, anchor: u32, draft: u32) !BatchResult {
        const toks = [_]u32{ anchor, draft };
        return self.stepBatchInner(&toks, true, false, true, 1);
    }

    pub fn stepVerifyAndDraftN(self: *Qwen4Model, anchor: u32, draft: u32, next_drafts: u32) !BatchResult {
        const toks = [_]u32{ anchor, draft };
        return self.stepBatchInner(&toks, true, false, true, next_drafts);
    }

    /// 1-Submit Fused Speculative Verify (S=3, gamma=2) + Speculative Next-Round MTP Draft (1 or 2 tokens)!
    /// Writes verify outputs to slots 0..2 and speculative MTP draft logits/cands to slots 4..5 (zero overlap).
    pub fn stepVerifyAndDraft2(self: *Qwen4Model, anchor: u32, d0: u32, d1: u32, next_drafts: u32) !BatchResult {
        const toks = [_]u32{ anchor, d0, d1 };
        return self.stepBatchInner(&toks, true, false, true, next_drafts);
    }

    fn stepBatchInner(
        self: *Qwen4Model,
        tokens: []const u32,
        compute_logits: bool,
        write_logits_f32: bool,
        spec_verify: bool,
        spec_fuse_drafts: u32,
    ) !BatchResult {
        std.debug.assert(tokens.len >= 1 and tokens.len <= MAX_BATCH);
        const S: u32 = @intCast(tokens.len);

        // 0. Pre-submit zero-copy mmap PLE lookup (~0.015 ms at S=1, ZERO GPU stall!)
        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        const ple_emb_dst: [*]u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.ple_emb))));
        self.ple_table.lookupBatch(tokens, &self.ple_prev_toks, &self.ple_tok_hist, ple_emb_dst);

        // Pre-recorded ping/pong command buffer fast path for S=1 plain decode & S=2 fused MTP verify+draft!
        // Eliminates ~1,400 CPU vkCmd* recording calls per token; dynamic pos/mtp_pos read from 16-byte step_ctrl.
        const is_s1_plain = (S == 1 and compute_logits and !write_logits_f32 and !spec_verify and spec_fuse_drafts == 0 and self.dflash_tap_addr == 0);
        const is_s2_mtp1 = (S == 2 and compute_logits and !write_logits_f32 and spec_verify and spec_fuse_drafts == 1 and self.mtp != null and self.dflash_tap_addr == 0);
        const trunk_bk = self.splitBucket(self.pos, S);
        const mtp_bk: u8 = if (is_s2_mtp1) @intCast(self.splitBucket(self.mtp_pos + 1, 1)) else 0;
        const can_prerecord = (self.gdn_state_override_off == 0) and (is_s1_plain or is_s2_mtp1);

        var dispatches: u32 = 0;
        var barriers: u32 = 0;
        if (can_prerecord) {
            const ctrl: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.step_ctrl))));
            ctrl[0] = self.pos;
            ctrl[16] = self.mtp_pos;
            ctrl[32] = self.mtp_pos + 1;
            const mode_idx: usize = if (is_s2_mtp1) 1 else 0;
            const slot = &self.step_cbs[mode_idx][self.gdn_state_buf_idx][trunk_bk];
            if (slot.cb == null or slot.cand_delta != self.cand_delta or slot.mtp_bk != mtp_bk) {
                if (slot.cb == null) slot.cb = try self.ctx.allocCmdBuf();
                var rb = self.ctx.batchFor(slot.cb);
                try rb.beginReusable();
                self.recordStepBatch(&rb, S, compute_logits, write_logits_f32, spec_verify, spec_fuse_drafts, true);
                try rb.end();
                slot.dispatches = rb.dispatches;
                slot.barriers = rb.barriers;
                slot.cand_delta = self.cand_delta;
                slot.mtp_bk = mtp_bk;
            }
            try self.ctx.submitReusableAndWait(slot.cb);
            dispatches = slot.dispatches;
            barriers = slot.barriers;
        } else {
            var b = self.ctx.batch();
            try b.begin();
            self.recordStepBatch(&b, S, compute_logits, write_logits_f32, spec_verify, spec_fuse_drafts, false);
            try b.submitAndWait();
            dispatches = b.dispatches;
            barriers = b.barriers;
        }
        self.pos += S;
        if (self.gdn_state_override_off == 0) {
            self.slot_pos[0] = self.pos;
            if (self.pos > self.slot_high_water[0]) self.slot_high_water[0] = self.pos;
            self.slot_ple_prev[0] = self.ple_prev_toks;
        }

        var res: BatchResult = .{
            .next_toks = [_]u32{0} ** MAX_BATCH,
            .max_logits = [_]f32{0.0} ** MAX_BATCH,
            .spec_next_draft = 0,
            .spec_next_draft2 = 0,
            .count = S,
            .dispatches = dispatches,
            .barriers = barriers,
        };
        if (compute_logits) {
            const tok_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_tok))));
            const val_ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_val))));
            for (0..S) |i| {
                res.next_toks[i] = tok_ptr[i];
                res.max_logits[i] = val_ptr[i];
            }
            if (spec_fuse_drafts > 0 and self.mtp != null) {
                const draft_ptr: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.mtp_draft_toks))));
                res.spec_next_draft = draft_ptr[0];
                if (spec_fuse_drafts >= 2) {
                    res.spec_next_draft2 = draft_ptr[1];
                }
            }
        }
        return res;
    }

    fn recordStepBatch(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        S: u32,
        compute_logits: bool,
        write_logits_f32: bool,
        spec_verify: bool,
        spec_fuse_drafts: u32,
        use_dyn_pos: bool,
    ) void {
        const trunk_pos_addr: u64 = if (use_dyn_pos) self.sAddr(self.sl.step_ctrl) else 0;
        const mtp_pos_addr_qk: u64 = if (use_dyn_pos) self.sAddr(self.sl.step_ctrl) + 64 else 0;
        const mtp_pos_addr_sdpa: u64 = if (use_dyn_pos) self.sAddr(self.sl.step_ctrl) + 128 else 0;

        // 1. Embed affine8 g=64 + tile 4x -> hyper[S, 8192] (in VRAM scratch!)
        const emb_pc = EmbedAffine8Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.hyper),
            .tok_ids_addr = self.sAddr(self.sl.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = HC_COUNT,
        };
        b.dispatch(self.pipes.embed_affine8, &emb_pc, S, 1, 1);
        b.barrier();

        // 2. All 40 decoder layers
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];

            // Optional DFlash2 target hidden-state tap (mean_4 of hyper at start of layers 19,23,27,31,35)
            if (self.dflash_tap_addr != 0) {
                const tap_slot: ?u32 = switch (l) {
                    20 => 0,
                    24 => 1,
                    28 => 2,
                    32 => 3,
                    36 => 4,
                    else => null,
                };
                if (tap_slot) |slot| {
                    const tap_pc = DflashTapPush{
                        .hyper_addr = self.dAddr(self.sl.hyper),
                        .tap_addr = self.dflash_tap_addr,
                        .dim = DIM,
                        .num_taps = 5,
                        .tap_slot = slot,
                    };
                    b.dispatch(self.pipes.dflash_tap, &tap_pc, DIM / 256, S, 1);
                }
            }

            // Layer 1 PLE injection (runs ONCE per step!)
            if (lw.has_ple) {
                self.dispatchQmm8(b, self.ple.key_proj, self.sAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), HC_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, self.ple.value_proj, self.sAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), DIM, DIM, 64, S, 0);
                b.barrier();

                const pg_pc = PlePostPush{
                    .a_addr = self.dAddr(self.sl.ple_key),
                    .b_addr = self.dAddr(self.sl.hyper),
                    .c_addr = self.dAddr(self.sl.ple_val),
                    .d_addr = self.ple.norm_key,
                    .e_addr = self.ple.norm_query,
                    .f_addr = self.ple.norm_conv,
                    .g_addr = self.dAddr(self.sl.ple_gated),
                    .h_addr = self.dAddr(self.sl.ple_conv_in),
                    .dim = DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 0,
                };
                b.dispatch(self.pipes.ple_post, &pg_pc, HC_COUNT, S, 1);
                b.barrier();

                const pc_pc = PlePostPush{
                    .a_addr = self.dAddr(self.sl.ple_conv_in),
                    .b_addr = self.dAddr(self.sl.ple_gated),
                    .c_addr = self.dAddr(self.sl.hyper),
                    .d_addr = self.ple.conv1d_w,
                    .e_addr = self.sAddr(self.sl.ple_conv_state),
                    .f_addr = if (spec_verify) self.sAddr(self.sl.ple_conv_hist) else 0,
                    .g_addr = 0,
                    .h_addr = 0,
                    .dim = HC_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 1,
                };
                b.dispatch(self.pipes.ple_post, &pc_pc, (HC_DIM + 255) / 256, 1, 1);
                b.barrier();
            }

            // A. Attention / GDN Hyper-Connection Mix
            self.recordHcMix(b, lw.attn_hc, S);

            // B. Token Mixer (30x GatedDeltaNet or 10x FullAttention)
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_idx];
                const qkv_silu_addr = if (spec_verify) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
                const a_addr = if (spec_verify) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
                const b_addr = if (spec_verify) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

                // Stage 0: Concurrent in_proj_qkv, in_proj_z, in_proj_a, in_proj_b
                self.dispatchQmm8(b, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), GDN_CONV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), GDN_VAL_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, GDN_NV, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, GDN_NV, DIM, 64, S, 0);
                b.barrier();

                // Stage 1: Fused Conv1d+SiLU+L2Norm
                const cv_pc = GdnConvPush{
                    .x_addr = self.dAddr(self.sl.gdn_qkv),
                    .state_addr = gc.conv_addr,
                    .w_addr = lw.gdn_conv_w,
                    .out_addr = qkv_silu_addr,
                    .hist_addr = if (spec_verify) gc.hist_addr else 0,
                    .C = GDN_CONV_DIM,
                    .key_dim = GDN_KEY_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 2,
                };
                b.dispatch(self.pipes.gdn_conv, &cv_pc, 64, 1, 1);
                b.barrier();

                // Stage 2: Double-buffered GDN Recurrence + RMSNormGated
                // Discrete GPUs fuse cross-WG RMSNormGated (flags=7, -30 barriers); UMA uses separate zero-barrier rmsnorm_gated (flags=3) to avoid G13D L1 coherent flushes.
                const cur_st = self.gdnStateAddr(gc);
                const out_st = if (spec_verify) self.gdnAltStateAddr(gc) else cur_st;
                const fuse_gdn_norm = self.ctx.info.is_discrete;
                const dl_pc = GdnDeltaPush{
                    .qkv_addr = qkv_silu_addr,
                    .a_addr = a_addr,
                    .b_addr = b_addr,
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = cur_st,
                    .state_out_addr = out_st,
                    .y_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .norm_w_addr = lw.gdn_norm_w,
                    .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .sync_addr = self.dAddr(self.sl.gdn_sync),
                    .S = S,
                    .flags = if (fuse_gdn_norm) 7 else 3,
                    .eps = RMS_EPS,
                };
                b.dispatch(self.pipes.gdn_delta_alu orelse self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                b.barrier();
                if (!fuse_gdn_norm) {
                    const rm_pc = RmsNormGatedPush{
                        .x_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .eps = RMS_EPS,
                    };
                    b.dispatch(self.pipes.rmsnorm_gated, &rm_pc, GDN_NV, S, 1);
                    b.barrier();
                }

                self.dispatchQmm8Extra(b, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
                b.barrier();
            } else {
                const ac = self.attn_caches[lw.attn_idx];

                // Concurrent q_proj (q+gate), k_proj, v_proj
                self.dispatchQmm8(b, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), ATTN_QG_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), ATTN_KV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(b, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), ATTN_KV_DIM, DIM, 64, S, 0);
                b.barrier();

                // Fused Q/K RMSNorm + Partial NeoX RoPE (rotary_dim=64) + KV Cache Write
                self.dispatchAttnQkRopeDyn(b, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), self.pos, S, trunk_pos_addr);
                b.barrier();

                // GQA 8-Head Shared Split-KV FlashDecoding (long ctx) / 1-pass FlashDecoding (short ctx) + Fused Output Sigmoid Gate
                self.dispatchAttnSdpaDyn(b, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), self.dAddr(self.sl.attn_split), self.pos, S, trunk_pos_addr);
                b.barrier();

                // Fused o_proj + HC inject directly into hyper (eliminates 10 barriers!)
                self.dispatchQmm8Extra(b, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
                b.barrier();
            }

            // D. MLP Hyper-Connection Mix
            self.recordHcMix(b, lw.mlp_hc, S);

            // E. SparseMoeBlock + Shared Expert CONCURRENTLY (4 barriers total, zero 1-WG stalls!)
            //    Phase 0: Router GEMV + Fused Shared Expert gate+up+SiLU + shared_expert_gate ALL IN PARALLEL!
            const pair_r = (S >= 2 and (S & 1) == 0);
            const rp0 = MoeRouterPush{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .w_out_addr = 0,
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = if (S == 3) 3 else if (pair_r) 2 else 0,
            };
            b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, if (S == 3) 1 else if (pair_r) (S / 2) else S, 1);
            const sh_gu = ShGateUpPush{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.sh_gate.w,
                .gs_addr = lw.sh_gate.s,
                .gb_addr = lw.sh_gate.b,
                .uw_addr = lw.sh_up.w,
                .us_addr = lw.sh_up.s,
                .ub_addr = lw.sh_up.b,
                .out_addr = self.dAddr(self.sl.sh_mid),
                .H = SHARED_INTER,
                .K = DIM,
            };
            if (S >= 2 and (S & 1) == 0) {
                b.dispatch(self.pipes.sh_gate_up_s2, &sh_gu, SHARED_INTER / 4, S / 2, 1);
            } else if (S == 3) {
                b.dispatch(self.pipes.sh_gate_up_s3, &sh_gu, SHARED_INTER / 4, 1, 1);
            } else {
                b.dispatch(self.pipes.sh_gate_up, &sh_gu, SHARED_INTER / 4, S, 1);
            }
            self.dispatchQmm8(b, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 1, DIM, 64, S, 0);
            b.barrier();

            //    Phase 1: Router top-8 softmax HIDDEN BEHIND Shared Expert down_proj CONCURRENTLY!
            const rp1 = MoeRouterPush{
                .x_addr = self.dAddr(self.sl.router_logits),
                .w_addr = self.expHitsAddr(l),
                .idx_out_addr = self.dAddr(self.sl.top8_idx),
                .w_out_addr = self.dAddr(self.sl.top8_w),
                .dim = S,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 1,
            };
            b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
            self.dispatchQmm8(b, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), DIM, SHARED_INTER, 128, S, 0);
            b.barrier();

            //    Phase 2 & 3: Routed MoE Gate+Up + Down + Combine + Shared + HC Inject!
            //    On Xe3 UMA at S>=8 (PromptLookup / DFlash2 / S=16), expert-coalesced TILE_T=32 XMX MoE cuts MoE cost ~2x!
            if (self.pipes.gdn_chunk_xmx != null and S >= 8 and self.pipes.moe_gate_up_gemm != null and self.pipes.moe_down_gemm != null) {
                const d_buf = self.vram_scratch orelse self.scratch;
                self.recordRoutedMoe(b, l, lw, d_buf, self.sl, S, false);
                b.barrier();
                const dn1 = MoeDownCombinePush{
                    .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                    .w_addr = self.dAddr(self.sl.sh_out),
                    .s_addr = self.dAddr(self.sl.sh_egate),
                    .b_addr = self.dAddr(self.sl.hc_inject),
                    .idx_addr = self.dAddr(self.sl.top8_w),
                    .out_addr = self.dAddr(self.sl.hyper),
                    .M = DIM,
                    .K = MOE_INTER,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .phase = 1,
                };
                b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                b.barrier();
            } else {
                const c_slot = self.expSlotAddr(l);
                const c_pool = self.expPoolAddr(l);
                const gu_pc = MoeGateUpPush{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .gw_addr = lw.sw_gate.w,
                    .gs_addr = lw.sw_gate.s,
                    .gb_addr = lw.sw_gate.b,
                    .uw_addr = lw.sw_up.w,
                    .us_addr = lw.sw_up.s,
                    .ub_addr = lw.sw_up.b,
                    .idx_addr = self.dAddr(self.sl.top8_idx),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = DIM,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .cache_slot_addr = c_slot,
                    .cache_pool_addr = c_pool,
                };
                if ((self.pipes.gdn_chunk_xmx != null and S >= 2 and S <= 7) or (self.pipes.use_alu_gemm and S >= 2 and S <= 8)) {
                    b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 8, S * TOP_K, 1);
                } else if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                    b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 4, S * TOP_K, 1);
                } else {
                    b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
                }
                b.barrier();

                //    Phase 3: Super-fused MoE down_proj + combine + shared + HC Inject!
                const dnf = MoeDownFusedPush{
                    .mid_addr = self.dAddr(self.sl.moe_mid),
                    .w_addr = lw.sw_down.w,
                    .s_addr = lw.sw_down.s,
                    .b_addr = lw.sw_down.b,
                    .idx_addr = self.dAddr(self.sl.top8_idx),
                    .rw_addr = self.dAddr(self.sl.top8_w),
                    .sh_out_addr = self.dAddr(self.sl.sh_out),
                    .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                    .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                    .hyper_addr = self.dAddr(self.sl.hyper),
                    .M = DIM,
                    .K = MOE_INTER,
                    .S = S,
                    .cache_slot_addr = c_slot,
                    .cache_pool_addr = c_pool,
                };
                if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                    b.dispatch(self.pipes.moe_down_fused_s2, &dnf, DIM / 4, 1, 1);
                } else {
                    const dn_wgx: u32 = if (self.pipes.use_simd16) (DIM / 8) else (DIM / 4);
                    b.dispatch(self.pipes.moe_down_fused, &dnf, dn_wgx, S, 1);
                }
                b.barrier();
            }
        }

        // Copy tiny final hyper[S, 8192] (16 KiB * S) back to host scratch if MTP needs it
        if (self.mtp != null) {
            if (self.vram_scratch) |vs| {
                b.barrierComputeToTransfer();
                b.copyBuf(vs, self.sl.hyper, self.scratch, self.sl.hyper, @as(u64, S) * HC_DIM * 2);
            }
        }

        // 3. Final Hyper-Connection Mixer + Affine6 LM Head + Greedy Argmax (NO softcap!)
        if (compute_logits) {
            self.recordHcMix(b, self.final_mixer, S);

            const lm_pc = QmmAffine6Push{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = 64,
                .S = S,
            };
            if (S == 1) {
                b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
            } else if (S == 2) {
                b.dispatch(self.pipes.qmm_affine6_s2, &lm_pc, (VOCAB + 3) / 4, 1, 1);
            } else if (S == 3) {
                b.dispatch(self.pipes.qmm_affine6_s3, &lm_pc, (VOCAB + 3) / 4, 1, 1);
            } else {
                b.dispatch(self.pipes.qmm_affine6, &lm_pc, if (self.pipes.use_alu_gemm) ((VOCAB + 7) / 8) else ((VOCAB + 3) / 4), (S + 7) / 8, 1);
            }
            // Concurrently with LM Head (~1.5-2.0 ms), snapshot trunk hyper[0..S] -> mtp_hidden_in[0..S] (0.000 ms extra!)
            if (spec_fuse_drafts > 0 and self.mtp != null and (S == 2 or S == 3)) {
                const cp_h = MtpPrepPush{
                    .a_addr = self.dAddr(self.sl.hyper),
                    .b_addr = 0,
                    .c_addr = self.sAddr(self.sl.mtp_hidden_in),
                    .dim = HC_DIM * S,
                    .eps = 0.0,
                    .mode = 2,
                };
                b.dispatch(self.pipes.mtp_prep, &cp_h, (HC_DIM * S) / 256, 1, 1);
            }
            b.barrier();

            self.recordArgmaxFast(b, self.dAddr(self.sl.logits_bf16), self.scratch.addr, self.sl, self.sAddr(self.sl.out_tok), self.sAddr(self.sl.out_val), S, write_logits_f32 and S == 1);

            if (spec_fuse_drafts > 0 and (S == 2 or S == 3)) {
                if (self.mtp) |mtp| {
                    b.barrier();
                    // Build speculative seed tokens [d0, ..., out_tok[S-1]] directly on GPU (0 CPU round-trip!)
                    const mk_toks = MtpPrepPush{
                        .a_addr = self.sAddr(self.sl.tok_ids),
                        .b_addr = self.sAddr(self.sl.out_tok),
                        .c_addr = self.sAddr(self.sl.mtp_spec_toks),
                        .dim = S,
                        .eps = 0.0,
                        .mode = 3,
                    };
                    b.dispatch(self.pipes.mtp_prep, &mk_toks, 1, 1, 1);
                    b.barrier();
                    // Speculatively run 1-layer MTP draft step 0 into slot 4 (zero overlap with verify slots 0..2!)
                    self.recordMtpStepOnSlotDyn(
                        b,
                        mtp,
                        self.sAddr(self.sl.mtp_spec_toks),
                        self.sAddr(self.sl.mtp_hidden_in),
                        S,
                        self.mtp_pos,
                        self.sAddr(self.sl.mtp_draft_toks),
                        true,
                        4,
                        mtp_pos_addr_qk,
                        mtp_pos_addr_sdpa,
                    );
                    if (spec_fuse_drafts >= 2) {
                        b.barrier();
                        // Chain speculative MTP draft step 1 into slot 5 in the SAME 1 Vulkan submit!
                        self.recordMtpStepOnSlot(
                            b,
                            mtp,
                            self.sAddr(self.sl.mtp_draft_toks),
                            self.dAddr(self.sl.mtp_own_hidden),
                            1,
                            self.mtp_pos + S,
                            self.sAddr(self.sl.mtp_draft_toks) + 4,
                            true,
                            5,
                        );
                    }
                }
            }
        }
    }

    /// Commits exact `keep` (`1 <= keep <= S`) accepted tokens after a `spec_verify = true` batch!
    /// Advances all 30 GDN states by exact `keep` tokens in ONE ~1.5 ms GPU submit (ZERO 1 GB snapshots!),
    /// and rewinds PLE n-gram tokens + PLE conv state + all 30 GDN conv states on UMA in <0.1 ms!
    pub fn recordCommitSpec(self: *Qwen4Model, b: *vk_ctx.VkCtx.CmdBatch, pos0: u32, S: u32, keep: u32) void {
        self.pos = pos0 + keep;
        self.slot_pos[0] = self.pos;
        if (pos0 + S > self.slot_high_water[0]) self.slot_high_water[0] = pos0 + S;

        // O(1) zero-cost ping-pong commit on full speculative accept (keep == S, ~88-90% of MTP rounds!):
        // verify already wrote the post-S state into the alt half, and conv states are already at S!
        if (keep == S) {
            self.slot_ple_prev[0] = self.ple_prev_toks;
            self.gdn_state_buf_idx ^= 1;
            return;
        }

        // 1. Rewind PLE prev tokens & conv states when keep < S
        self.ple_prev_toks[0] = self.ple_tok_hist[keep];
        self.ple_prev_toks[1] = self.ple_tok_hist[keep + 1];
        self.slot_ple_prev[0] = self.ple_prev_toks;

        const ple_row_bytes: usize = HC_DIM * 2;
        const ple_dst_off: usize = @intCast(self.sl.ple_conv_state);
        const ple_src_off: usize = @intCast(self.sl.ple_conv_hist + @as(u64, keep) * ple_row_bytes);
        @memcpy(
            self.scratch.mapped[ple_dst_off .. ple_dst_off + 9 * ple_row_bytes],
            self.scratch.mapped[ple_src_off .. ple_src_off + 9 * ple_row_bytes],
        );

        const gdn_row_bytes: usize = GDN_CONV_DIM * 2;
        const gdn_shift: usize = @as(usize, keep) * gdn_row_bytes;
        if (self.gdn_conv_slab.is_host_visible) {
            for (self.gdn_caches) |gc| {
                @memcpy(
                    self.gdn_conv_slab.mapped[gc.conv_off .. gc.conv_off + 3 * gdn_row_bytes],
                    self.gdn_conv_slab.mapped[gc.hist_off + gdn_shift .. gc.hist_off + gdn_shift + 3 * gdn_row_bytes],
                );
            }
        } else {
            for (self.gdn_caches) |gc| {
                b.copyBuf(self.gdn_conv_slab, gc.hist_off + gdn_shift, self.gdn_conv_slab, gc.conv_off, 3 * gdn_row_bytes);
            }
        }

        // Advance the original bank with the same GDN recurrence used by verification.
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            if (lw.is_full_attn) continue;
            const gc = self.gdn_caches[lw.gdn_idx];
            const cur_st = self.gdnStateAddr(gc);
            const dl_pc = GdnDeltaPush{
                .qkv_addr = gc.spec_qkv_addr,
                .a_addr = gc.spec_a_addr,
                .b_addr = gc.spec_b_addr,
                .A_log_addr = lw.gdn_A_log,
                .dt_bias_addr = lw.gdn_dt_bias,
                .state_addr = cur_st,
                .state_out_addr = cur_st,
                .y_addr = 0,
                .S = keep,
                .flags = 2, // write_state ONLY!
            };
            b.dispatch(self.pipes.gdn_delta_alu orelse self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
        }
    }

    pub fn commitSpec(self: *Qwen4Model, pos0: u32, S: u32, keep: u32) !void {
        var b = self.ctx.batch();
        try b.begin();
        self.recordCommitSpec(&b, pos0, S, keep);
        try b.submitAndWait();
    }

    pub fn logitsF32Slice(self: *const Qwen4Model) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.logits_f32))));
        return ptr[0..VOCAB];
    }

    /// Runs `tokens` (single batch) stopping after `stop_after_layer` (0..39, or 40 = after final_mixer)
    /// and returns a slice of the bf16 output (`hyper[S, 8192]` for 0..39, `mixed[S, 2048]` for 40, `ple_emb[S, 2048]` for -1).
    pub fn debugForward(self: *Qwen4Model, tokens: []const u32, stage: i32) ![]const u16 {
        self.resetCache();
        const S: u32 = @intCast(tokens.len);
        const tok_dst: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        const ple_emb_dst: [*]u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.ple_emb))));
        self.ple_table.lookupBatch(tokens, &self.ple_prev_toks, &self.ple_tok_hist, ple_emb_dst);
        if (stage == -1) return ple_emb_dst[0 .. S * DIM];

        var b = self.ctx.batch();
        try b.begin();

        const emb_pc = EmbedAffine8Push{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.sAddr(self.sl.hyper),
            .tok_ids_addr = self.sAddr(self.sl.tok_ids),
            .tok_id = tokens[0],
            .dim = DIM,
            .group_size = 64,
            .tile_count = HC_COUNT,
        };
        b.dispatch(self.pipes.embed_affine8, &emb_pc, S, 1, 1);
        b.barrier();
        if (stage == -2) {
            try b.submitAndWait();
            const ptr: [*]const u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.hyper))));
            return ptr[0 .. S * HC_DIM];
        }

        const max_l: usize = @min(@as(usize, @intCast(stage + 1)), NUM_LAYERS);
        for (0..max_l) |l| {
            const lw = self.layers[l];
            if (lw.has_ple) {
                self.dispatchQmm8(&b, self.ple.key_proj, self.sAddr(self.sl.ple_emb), self.sAddr(self.sl.ple_key), HC_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, self.ple.value_proj, self.sAddr(self.sl.ple_emb), self.sAddr(self.sl.ple_val), DIM, DIM, 64, S, 0);
                b.barrier();
                const pg_pc = PlePostPush{ .a_addr = self.sAddr(self.sl.ple_key), .b_addr = self.sAddr(self.sl.hyper), .c_addr = self.sAddr(self.sl.ple_val), .d_addr = self.ple.norm_key, .e_addr = self.ple.norm_query, .f_addr = self.ple.norm_conv, .g_addr = self.sAddr(self.sl.ple_gated), .h_addr = self.sAddr(self.sl.ple_conv_in), .dim = DIM, .S = S, .eps = RMS_EPS, .mode = 0 };
                b.dispatch(self.pipes.ple_post, &pg_pc, HC_COUNT, S, 1);
                b.barrier();
                const pc_pc = PlePostPush{ .a_addr = self.sAddr(self.sl.ple_conv_in), .b_addr = self.sAddr(self.sl.ple_gated), .c_addr = self.sAddr(self.sl.hyper), .d_addr = self.ple.conv1d_w, .e_addr = self.sAddr(self.sl.ple_conv_state), .f_addr = 0, .g_addr = 0, .h_addr = 0, .dim = HC_DIM, .S = S, .eps = RMS_EPS, .mode = 1 };
                b.dispatch(self.pipes.ple_post, &pc_pc, (HC_DIM + 255) / 256, 1, 1);
                b.barrier();
            }
            self.recordHcMix(&b, lw.attn_hc, S);
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_idx];
                self.dispatchQmm8(&b, lw.in_proj_qkv, self.sAddr(self.sl.mixed), self.sAddr(self.sl.gdn_qkv), GDN_CONV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.in_proj_z, self.sAddr(self.sl.mixed), self.sAddr(self.sl.gdn_z), GDN_VAL_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.in_proj_a, self.sAddr(self.sl.mixed), self.sAddr(self.sl.gdn_a), GDN_NV, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.in_proj_b, self.sAddr(self.sl.mixed), self.sAddr(self.sl.gdn_b), GDN_NV, DIM, 64, S, 0);
                b.barrier();
                const cv_pc = GdnConvPush{ .x_addr = self.sAddr(self.sl.gdn_qkv), .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = self.sAddr(self.sl.gdn_qkv_silu), .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 0 };
                b.dispatch(self.pipes.gdn_conv, &cv_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                b.barrier();
                const nqk_pc = GdnConvPush{ .x_addr = self.sAddr(self.sl.gdn_qkv_silu), .state_addr = 0, .w_addr = 0, .out_addr = 0, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 1 };
                b.dispatch(self.pipes.gdn_conv, &nqk_pc, 32, S, 1);
                b.barrier();
                const cur_st = self.gdnStateAddr(gc);
                const dl_pc = GdnDeltaPush{ .qkv_addr = self.sAddr(self.sl.gdn_qkv_silu), .a_addr = self.sAddr(self.sl.gdn_a), .b_addr = self.sAddr(self.sl.gdn_b), .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = self.sAddr(self.sl.gdn_y), .S = S, .flags = 3 };
                b.dispatch(if (self.pipes.use_alu_gemm) self.pipes.gdn_delta_p else self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                b.barrier();
                const ng_pc = RmsNormGatedPush{ .x_addr = self.sAddr(self.sl.gdn_y), .z_addr = self.sAddr(self.sl.gdn_z), .w_addr = lw.gdn_norm_w, .out_addr = self.sAddr(self.sl.gdn_norm_out), .eps = RMS_EPS };
                b.dispatch(self.pipes.rmsnorm_gated, &ng_pc, GDN_NV, S, 1);
                b.barrier();
                self.dispatchQmm8(&b, lw.out_proj_gdn, self.sAddr(self.sl.gdn_norm_out), self.sAddr(self.sl.block_out), DIM, GDN_VAL_DIM, 64, S, 0);
                b.barrier();
            } else {
                const ac = self.attn_caches[lw.attn_idx];
                self.dispatchQmm8(&b, lw.q_proj, self.sAddr(self.sl.mixed), self.sAddr(self.sl.attn_qg), ATTN_QG_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.k_proj, self.sAddr(self.sl.mixed), self.sAddr(self.sl.attn_k), ATTN_KV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.v_proj, self.sAddr(self.sl.mixed), self.sAddr(self.sl.attn_v), ATTN_KV_DIM, DIM, 64, S, 0);
                b.barrier();
                self.dispatchAttnQkRope(&b, ac, self.sAddr(self.sl.attn_qg), self.sAddr(self.sl.attn_k), self.sAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.sAddr(self.sl.attn_q), 0, S);
                b.barrier();
                self.dispatchAttnSdpa(&b, ac, self.sAddr(self.sl.attn_q), self.sAddr(self.sl.attn_qg), self.sAddr(self.sl.attn_out), self.sAddr(self.sl.attn_split), 0, S);
                b.barrier();
                self.dispatchQmm8(&b, lw.o_proj, self.sAddr(self.sl.attn_out), self.sAddr(self.sl.block_out), DIM, ATTN_Q_DIM, 64, S, 0);
                b.barrier();
            }
            const inj_pc = HcFusePush{ .a_addr = self.sAddr(self.sl.hyper), .b_addr = self.sAddr(self.sl.block_out), .c_addr = self.sAddr(self.sl.hc_inject), .d_addr = 0, .e_addr = 0, .f_addr = 0, .dim = DIM, .lowrank = HC_LOWRANK, .eps = RMS_EPS, .mode = 2 };
            b.dispatch(self.pipes.hc_fuse, &inj_pc, (DIM + 127) / 128, S, 1);
            b.barrier();
            self.recordHcMix(&b, lw.mlp_hc, S);
            const rp0 = MoeRouterPush{ .x_addr = self.sAddr(self.sl.mixed), .w_addr = lw.router_w, .idx_out_addr = self.sAddr(self.sl.router_logits), .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
            b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, S, 1);
            self.dispatchQmm8(&b, lw.sh_gate, self.sAddr(self.sl.mixed), self.sAddr(self.sl.sh_gate_out), SHARED_INTER, DIM, 128, S, 0);
            self.dispatchQmm8(&b, lw.sh_up, self.sAddr(self.sl.mixed), self.sAddr(self.sl.sh_up_out), SHARED_INTER, DIM, 128, S, 0);
            self.dispatchQmm8(&b, lw.sh_expert_gate, self.sAddr(self.sl.mixed), self.sAddr(self.sl.sh_egate), 1, DIM, 64, S, 0);
            b.barrier();
            const rp1 = MoeRouterPush{ .x_addr = self.sAddr(self.sl.router_logits), .w_addr = 0, .idx_out_addr = self.sAddr(self.sl.top8_idx), .w_out_addr = self.sAddr(self.sl.top8_w), .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
            const sm_pc = SiluMulPush{ .gate_addr = self.sAddr(self.sl.sh_gate_out), .up_addr = self.sAddr(self.sl.sh_up_out), .out_addr = self.sAddr(self.sl.sh_mid), .N = S * SHARED_INTER };
            b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
            b.dispatch(self.pipes.silu_mul, &sm_pc, (S * SHARED_INTER + 255) / 256, 1, 1);
            b.barrier();
            const gu_pc = MoeGateUpPush{ .x_addr = self.sAddr(self.sl.mixed), .gw_addr = lw.sw_gate.w, .gs_addr = lw.sw_gate.s, .gb_addr = lw.sw_gate.b, .uw_addr = lw.sw_up.w, .us_addr = lw.sw_up.s, .ub_addr = lw.sw_up.b, .idx_addr = self.sAddr(self.sl.top8_idx), .out_addr = self.sAddr(self.sl.moe_mid), .H = MOE_INTER, .K = DIM, .top_k = TOP_K, .group_size = 64 };
            b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
            self.dispatchQmm8(&b, lw.sh_down, self.sAddr(self.sl.sh_mid), self.sAddr(self.sl.sh_out), DIM, SHARED_INTER, 128, S, 0);
            b.barrier();
            const dn0 = MoeDownCombinePush{ .mid_addr = self.sAddr(self.sl.moe_mid), .w_addr = lw.sw_down.w, .s_addr = lw.sw_down.s, .b_addr = lw.sw_down.b, .idx_addr = self.sAddr(self.sl.top8_idx), .out_addr = self.sAddr(self.sl.moe_down_tmp), .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 0 };
            b.dispatch(self.pipes.moe_down_combine, &dn0, DIM / 4, TOP_K, S);
            b.barrier();
            const dn1 = MoeDownCombinePush{ .mid_addr = self.sAddr(self.sl.moe_down_tmp), .w_addr = self.sAddr(self.sl.sh_out), .s_addr = self.sAddr(self.sl.sh_egate), .b_addr = self.sAddr(self.sl.hc_inject), .idx_addr = self.sAddr(self.sl.top8_w), .out_addr = self.sAddr(self.sl.hyper), .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
            b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
            b.barrier();
        }
        if (stage == 40) {
            self.recordHcMix(&b, self.final_mixer, S);
            try b.submitAndWait();
            const ptr: [*]const u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.mixed))));
            return ptr[0 .. S * DIM];
        }
        try b.submitAndWait();
        const ptr: [*]const u16 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.hyper))));
        return ptr[0 .. S * HC_DIM];
    }

    /// Observe shifted (hidden, next token) pairs after a stepBatch prompt chunk.
    pub fn mtpObservePromptBatch(self: *Qwen4Model, chunk: []const u32, first: bool) !void {
        const n = chunk.len;
        std.debug.assert(n > 0 and n <= MAX_BATCH);
        if (!first) self.copyTailToMtpIn(0);
        const shift: usize = @intFromBool(!first);
        for (0..n - 1) |j| self.copyTrunkHyperToMtpIn(j, j + shift);
        self.saveTrunkTail(n - 1);
        const tokens = if (first) chunk[1..] else chunk;
        if (tokens.len > 0) try self.mtpObserveBatch(tokens);
    }

    pub const PrefillResult = struct {
        dispatches: u32,
        barriers: u32,
        next_tok: u32,
        ple_ms: f64,
        gpu_attn_ms: f64,
        overlap_ms: f64,
        ane_wall_ms: f64,
        total_ms: f64,
    };

    fn recordHcMixOn(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        hc: HcWeights,
        base: u64,
        pl: ScratchLayout,
        hyper_addr: u64,
        S: u32,
    ) void {
        self.recordHcMixRange(b, hc, base, pl, hyper_addr, 0, S);
    }

    fn recordHcMixRange(
        self: *const Qwen4Model,
        b: *vk_ctx.VkCtx.CmdBatch,
        hc: HcWeights,
        base: u64,
        pl: ScratchLayout,
        hyper_addr: u64,
        tok_off: u64,
        S: u32,
    ) void {
        const inj_out = base + pl.hc_inject + tok_off * HC_COUNT * 4;
        const mixed_out = base + pl.mixed + tok_off * DIM * 2;
        const norm_pc = HcFusePush{
            .a_addr = hyper_addr,
            .b_addr = hc.hc_norm,
            .c_addr = base + pl.hc_normed,
            .d_addr = 0,
            .e_addr = 0,
            .f_addr = 0,
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 0,
        };
        b.dispatch(self.pipes.hc_fuse, &norm_pc, HC_COUNT, S, 1);
        b.barrier();

        if (S >= 32 and self.pipes.qmm_affine8_gemm != null) {
            // Split-K = 8 on hc.down (M=256, K=8192 -> 4*8*8 = 256 WGs = full 64-core M1 Ultra saturation!)
            // Partials f32[8, S, 256] (4 MiB) fit safely in unused pl.gdn_qkv (8 MiB)!
            const sk: u32 = 8;
            const down_pc = QmmAffine8Push{
                .x_addr = base + pl.hc_normed,
                .w_addr = hc.down.w,
                .s_addr = hc.down.s,
                .b_addr = hc.down.b,
                .y_addr = base + pl.hc_down_act,
                .extra_addr = base + pl.gdn_qkv,
                .M = HC_LOWRANK,
                .K = HC_DIM,
                .group_size = 64,
                .S = S,
                .out_mode = 2,
            };
            b.dispatch(self.pipes.qmm_affine8_gemm.?, &down_pc, (HC_LOWRANK + 63) / 64, (S + 63) / 64, sk);
            if (hc.inject.w != 0) {
                self.dispatchQmm8(b, hc.inject, base + pl.hc_normed, inj_out, HC_COUNT, HC_DIM, 64, S, 3);
            }
            b.barrier();

            const red_pc = HcFusePush{
                .a_addr = base + pl.gdn_qkv,
                .b_addr = base + pl.hc_down_act,
                .c_addr = 0,
                .d_addr = 0,
                .e_addr = 0,
                .f_addr = 0,
                .dim = S * HC_LOWRANK,
                .lowrank = sk,
                .eps = 2.0,
                .mode = 3,
            };
            b.dispatch(self.pipes.hc_fuse, &red_pc, (S * HC_LOWRANK + 127) / 128, 1, 1);
            b.barrier();
        } else {
            self.dispatchQmm8(b, hc.down, base + pl.hc_normed, base + pl.hc_down_act, HC_LOWRANK, HC_DIM, 64, S, 2);
            if (hc.inject.w != 0) {
                self.dispatchQmm8(b, hc.inject, base + pl.hc_normed, inj_out, HC_COUNT, HC_DIM, 64, S, 3);
            }
            b.barrier();
        }

        if (S >= 32 and self.pipes.hc_up_gemm != null) {
            const up_g = HcUpGemmPush{
                .down_act_addr = base + pl.hc_down_act,
                .up_w_addr = hc.up.w,
                .up_s_addr = hc.up.s,
                .up_b_addr = hc.up.b,
                .normed_addr = base + pl.hc_normed,
                .mixed_addr = mixed_out,
                .dim = DIM,
                .S = S,
                .eps = RMS_EPS,
            };
            b.dispatch(self.pipes.hc_up_gemm.?, &up_g, (DIM + 63) / 64, (S + 63) / 64, 1);
        } else {
            const up_pc = HcFusePush{
                .a_addr = base + pl.hc_down_act,
                .b_addr = hc.up.w,
                .c_addr = hc.up.s,
                .d_addr = hc.up.b,
                .e_addr = base + pl.hc_normed,
                .f_addr = mixed_out,
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 1,
            };
            b.dispatch(self.pipes.hc_fuse, &up_pc, (DIM + 3) / 4, S, 1);
        }
        b.barrier();
    }

    /// High-throughput prefill for chunks up to S = 512!
    /// When `ane_se != null` and `tokens.len == 512`, offloads all 40 layers of Shared Expert
    /// (gate+up+SiLU+down = 128.8 GFLOPs) to Dual-ANE (accel0: 0..255, accel1: 256..511)
    /// CONCURRENTLY via async Vulkan submit while Borealis GPU executes Routed MoE!
    pub fn prefillChunk(
        self: *Qwen4Model,
        tokens: []const u32,
        compute_last_logits: bool,
        write_logits_f32: bool,
        ane_se: ?*const qwen4_ane.AneSharedExpertBank,
    ) !PrefillResult {
        const nowNs = struct {
            fn f() u64 {
                var ts: c_posix.struct_timespec = undefined;
                _ = c_posix.clock_gettime(c_posix.CLOCK_MONOTONIC, &ts);
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
        }.f;

        std.debug.assert(tokens.len >= 1 and tokens.len <= 512);
        const S: u32 = @intCast(tokens.len);
        const use_ane = (ane_se != null and S == 512);

        if (self.prefill_scratch == null) {
            const buf = self.ctx.allocDeviceBuf(self.psl.total_size) catch try self.ctx.allocBuf(self.psl.total_size);
            try self.ctx.zeroBuf(buf, 0, buf.size);
            self.prefill_scratch = buf;
        }
        const ps = self.prefill_scratch.?;
        const pl = self.psl;
        const base = ps.addr;

        var tok_ids_addr: u64 = base + pl.tok_ids;
        var ple_emb_addr: u64 = base + pl.ple_emb;
        var tok_dst: [*]u32 = undefined;
        var ple_emb_dst: [*]u16 = undefined;
        if (ps.is_host_visible) {
            tok_dst = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.tok_ids))));
            ple_emb_dst = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.ple_emb))));
        } else {
            if (self.prefill_io == null) {
                const io_sz: u64 = 2048 + 512 * DIM * 2;
                const iob = try self.ctx.allocBuf(io_sz);
                @memset(iob.slice(), 0);
                self.prefill_io = iob;
            }
            const pio = self.prefill_io.?;
            tok_ids_addr = pio.addr;
            ple_emb_addr = pio.addr + 2048;
            tok_dst = @ptrCast(@alignCast(pio.mapped));
            ple_emb_dst = @ptrCast(@alignCast(pio.mapped + 2048));
        }

        const t_all0 = nowNs();

        // 0. Zero-copy mmap PLE lookup for the whole chunk (1 deep NVMe MADV_WILLNEED wave across all S tokens!)
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        self.ple_table.lookupChunk512(tokens, &self.ple_prev_toks, ple_emb_dst);
        const ple_ms = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1e6;

        const recordTokenMixerAndMlpHc = struct {
            fn run(m: *const Qwen4Model, b: *vk_ctx.VkCtx.CmdBatch, l: usize, base_a: u64, pl_a: ScratchLayout, S_a: u32, tok_addr_a: u64, ple_addr_a: u64) void {
                const lw = m.layers[l];
                if (l == 0) {
                    const emb_pc = EmbedAffine8Push{
                        .w_addr = m.embed_tokens.w,
                        .s_addr = m.embed_tokens.s,
                        .b_addr = m.embed_tokens.b,
                        .out_bf16 = base_a + pl_a.hyper,
                        .tok_ids_addr = tok_addr_a,
                        .tok_id = 0,
                        .dim = DIM,
                        .group_size = 64,
                        .tile_count = HC_COUNT,
                    };
                    b.dispatch(m.pipes.embed_affine8, &emb_pc, S_a, 1, 1);
                    b.barrier();
                }
                if (m.dflash_tap_addr != 0) {
                    const tap_slot: ?u32 = switch (l) {
                        20 => 0,
                        24 => 1,
                        28 => 2,
                        32 => 3,
                        36 => 4,
                        else => null,
                    };
                    if (tap_slot) |slot| {
                        const tap_pc = DflashTapPush{
                            .hyper_addr = base_a + pl_a.hyper,
                            .tap_addr = m.dflash_tap_addr,
                            .dim = DIM,
                            .num_taps = 5,
                            .tap_slot = slot,
                        };
                        b.dispatch(m.pipes.dflash_tap, &tap_pc, DIM / 256, S_a, 1);
                    }
                }
                if (lw.has_ple) {
                    m.dispatchQmm8(b, m.ple.key_proj, ple_addr_a, base_a + pl_a.ple_key, HC_DIM, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, m.ple.value_proj, ple_addr_a, base_a + pl_a.ple_val, DIM, DIM, 64, S_a, 0);
                    b.barrier();
                    const pg_pc = PlePostPush{
                        .a_addr = base_a + pl_a.ple_key,
                        .b_addr = base_a + pl_a.hyper,
                        .c_addr = base_a + pl_a.ple_val,
                        .d_addr = m.ple.norm_key,
                        .e_addr = m.ple.norm_query,
                        .f_addr = m.ple.norm_conv,
                        .g_addr = base_a + pl_a.ple_gated,
                        .h_addr = base_a + pl_a.ple_conv_in,
                        .dim = DIM,
                        .S = S_a,
                        .eps = RMS_EPS,
                        .mode = 0,
                    };
                    b.dispatch(m.pipes.ple_post, &pg_pc, HC_COUNT, S_a, 1);
                    b.barrier();
                    const pc_pc = PlePostPush{
                        .a_addr = base_a + pl_a.ple_conv_in,
                        .b_addr = base_a + pl_a.ple_gated,
                        .c_addr = base_a + pl_a.hyper,
                        .d_addr = m.ple.conv1d_w,
                        .e_addr = m.sAddr(m.sl.ple_conv_state),
                        .f_addr = 0,
                        .g_addr = 0,
                        .h_addr = 0,
                        .dim = HC_DIM,
                        .S = S_a,
                        .eps = RMS_EPS,
                        .mode = 1,
                    };
                    b.dispatch(m.pipes.ple_post, &pc_pc, (HC_DIM + 255) / 256, 1, 1);
                    b.barrier();
                }

                m.recordHcMixOn(b, lw.attn_hc, base_a, pl_a, base_a + pl_a.hyper, S_a);

                if (!lw.is_full_attn) {
                    const gc = m.gdn_caches[lw.gdn_idx];
                    m.dispatchQmm8(b, lw.in_proj_qkv, base_a + pl_a.mixed, base_a + pl_a.gdn_qkv, GDN_CONV_DIM, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, lw.in_proj_z, base_a + pl_a.mixed, base_a + pl_a.gdn_z, GDN_VAL_DIM, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, lw.in_proj_a, base_a + pl_a.mixed, base_a + pl_a.gdn_a, GDN_NV, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, lw.in_proj_b, base_a + pl_a.mixed, base_a + pl_a.gdn_b, GDN_NV, DIM, 64, S_a, 0);
                    b.barrier();

                    if (S_a >= 16) {
                        const cv3_pc = GdnConvPush{ .x_addr = base_a + pl_a.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = base_a + pl_a.gdn_qkv_silu, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S_a, .eps = RMS_EPS, .mode = 3 };
                        b.dispatch(m.pipes.gdn_conv, &cv3_pc, (GDN_CONV_DIM + 127) / 128, (S_a + 7) / 8, 1);
                        b.barrier();
                        const cv4_pc = GdnConvPush{ .x_addr = base_a + pl_a.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = 0, .out_addr = 0, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S_a, .eps = RMS_EPS, .mode = 4 };
                        b.dispatch(m.pipes.gdn_conv, &cv4_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                        // Note: mode=4 writes gc.conv_addr only; gdn_delta reads gdn_qkv_silu -> runs CONCURRENTLY with gdn_delta!
                    } else {
                        const cv_pc = GdnConvPush{ .x_addr = base_a + pl_a.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = base_a + pl_a.gdn_qkv_silu, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S_a, .eps = RMS_EPS, .mode = 2 };
                        b.dispatch(m.pipes.gdn_conv, &cv_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                        b.barrier();
                    }

                    const cur_st = m.gdnStateAddr(gc);
                    if (S_a >= 64 and m.pipes.gdn_wy_prep_g13d != null and m.pipes.gdn_chunk_g13d != null) {
                        const wy_pc = GdnWyPrepPush{
                            .qkv_addr = base_a + pl_a.gdn_qkv_silu,
                            .a_addr = base_a + pl_a.gdn_a,
                            .b_addr = base_a + pl_a.gdn_b,
                            .A_log_addr = lw.gdn_A_log,
                            .dt_bias_addr = lw.gdn_dt_bias,
                            .wy_addr = base_a + pl_a.moe_down_tmp,
                            .S = S_a,
                        };
                        b.dispatch(m.pipes.gdn_wy_prep_g13d.?, &wy_pc, (S_a + 15) / 16, GDN_NV, 1);
                        b.barrier();
                        const ck_pc = GdnChunkXmxPush{
                            .qkv_addr = base_a + pl_a.gdn_qkv_silu,
                            .wy_addr = base_a + pl_a.moe_down_tmp,
                            .state_addr = cur_st,
                            .state_out_addr = cur_st,
                            .y_addr = base_a + pl_a.gdn_y,
                            .S = S_a,
                            .flags = 3,
                        };
                        b.dispatch(m.pipes.gdn_chunk_g13d.?, &ck_pc, GDN_DV / 16, GDN_NV, 1);
                    } else if (S_a >= 64 and m.pipes.gdn_wy_prep_xmx != null and m.pipes.gdn_chunk_xmx != null) {
                        const wy_pc = GdnWyPrepPush{
                            .qkv_addr = base_a + pl_a.gdn_qkv_silu,
                            .a_addr = base_a + pl_a.gdn_a,
                            .b_addr = base_a + pl_a.gdn_b,
                            .A_log_addr = lw.gdn_A_log,
                            .dt_bias_addr = lw.gdn_dt_bias,
                            .wy_addr = base_a + pl_a.moe_down_tmp,
                            .S = S_a,
                        };
                        b.dispatch(m.pipes.gdn_wy_prep_xmx.?, &wy_pc, (S_a + 31) / 32, GDN_NV, 1);
                        b.barrier();
                        const ck_pc = GdnChunkXmxPush{
                            .qkv_addr = base_a + pl_a.gdn_qkv_silu,
                            .wy_addr = base_a + pl_a.moe_down_tmp,
                            .state_addr = cur_st,
                            .state_out_addr = cur_st,
                            .y_addr = base_a + pl_a.gdn_y,
                            .S = S_a,
                            .flags = 3,
                        };
                        b.dispatch(m.pipes.gdn_chunk_xmx.?, &ck_pc, GDN_DV / 32, GDN_NV, 1);
                    } else if (m.ctx.info.is_discrete and !m.store.keep_trunk_moe_in_ram and S_a >= 64) {
                        const dl_pc = GdnDeltaPush{ .qkv_addr = base_a + pl_a.gdn_qkv_silu, .a_addr = base_a + pl_a.gdn_a, .b_addr = base_a + pl_a.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base_a + pl_a.gdn_y, .S = S_a, .flags = 3 };
                        b.dispatch(m.pipes.gdn_delta_p, &dl_pc, GDN_DV / 4, GDN_NV, 1);
                    } else {
                        const dl_pc = GdnDeltaPush{ .qkv_addr = base_a + pl_a.gdn_qkv_silu, .a_addr = base_a + pl_a.gdn_a, .b_addr = base_a + pl_a.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base_a + pl_a.gdn_y, .S = S_a, .flags = 3 };
                        b.dispatch(if (m.pipes.use_alu_gemm) m.pipes.gdn_delta_p else m.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                    }
                    b.barrier();

                    const ng_pc = RmsNormGatedPush{ .x_addr = base_a + pl_a.gdn_y, .z_addr = base_a + pl_a.gdn_z, .w_addr = lw.gdn_norm_w, .out_addr = base_a + pl_a.gdn_norm_out, .eps = RMS_EPS };
                    b.dispatch(m.pipes.rmsnorm_gated, &ng_pc, GDN_NV, S_a, 1);
                    b.barrier();

                    m.dispatchQmm8Extra(b, lw.out_proj_gdn, base_a + pl_a.gdn_norm_out, base_a + pl_a.hyper, base_a + pl_a.hc_inject, DIM, GDN_VAL_DIM, 64, S_a, 4);
                    b.barrier();
                } else {
                    const ac = m.attn_caches[lw.attn_idx];
                    m.dispatchQmm8(b, lw.q_proj, base_a + pl_a.mixed, base_a + pl_a.attn_qg, ATTN_QG_DIM, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, lw.k_proj, base_a + pl_a.mixed, base_a + pl_a.attn_k, ATTN_KV_DIM, DIM, 64, S_a, 0);
                    m.dispatchQmm8(b, lw.v_proj, base_a + pl_a.mixed, base_a + pl_a.attn_v, ATTN_KV_DIM, DIM, 64, S_a, 0);
                    b.barrier();

                    m.dispatchAttnQkRope(b, ac, base_a + pl_a.attn_qg, base_a + pl_a.attn_k, base_a + pl_a.attn_v, lw.q_norm, lw.k_norm, base_a + pl_a.attn_q, m.pos, S_a);
                    b.barrier();

                    if (S_a >= 32 and m.pipes.attn_flash != null) {
                        m.dispatchAttnFlash(b, ac, base_a + pl_a.attn_q, base_a + pl_a.attn_qg, base_a + pl_a.attn_out, m.pos, S_a);
                    } else {
                        m.dispatchAttnSdpa(b, ac, base_a + pl_a.attn_q, base_a + pl_a.attn_qg, base_a + pl_a.attn_out, base_a + pl_a.attn_split, m.pos, S_a);
                    }
                    b.barrier();

                    m.dispatchQmm8Extra(b, lw.o_proj, base_a + pl_a.attn_out, base_a + pl_a.hyper, base_a + pl_a.hc_inject, DIM, ATTN_Q_DIM, 64, S_a, 4);
                    b.barrier();
                }

                m.recordHcMixOn(b, lw.mlp_hc, base_a, pl_a, base_a + pl_a.hyper, S_a);
            }
        }.run;

        var gpu_attn_ns: u64 = 0;
        var overlap_ns: u64 = 0;
        var ane_ns: u64 = 0;

        var b = self.ctx.batch();
        if (!use_ane) {
            // GPU-only S=1..512 prefill in ONE SINGLE Vulkan submit!
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                recordTokenMixerAndMlpHc(self, &b, l, base, pl, S, tok_ids_addr, ple_emb_addr);

                if (S >= 32 and self.pipes.moe_router_gemm != null) {
                    const rg_pc = MoeRouterGemmPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .out_addr = base + pl.router_logits, .dim = DIM, .num_experts = NUM_EXPERTS, .S = S };
                    b.dispatch(self.pipes.moe_router_gemm.?, &rg_pc, (NUM_EXPERTS + 31) / 32, (S + 63) / 64, 1);
                } else {
                    const rp0 = MoeRouterPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .idx_out_addr = base + pl.router_logits, .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
                    b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, S, 1);
                }
                self.dispatchQmm8(&b, lw.sh_gate, base + pl.mixed, base + pl.sh_gate_out, SHARED_INTER, DIM, 128, S, 0);
                self.dispatchQmm8(&b, lw.sh_up, base + pl.mixed, base + pl.sh_up_out, SHARED_INTER, DIM, 128, S, 0);
                self.dispatchQmm8(&b, lw.sh_expert_gate, base + pl.mixed, base + pl.sh_egate, 1, DIM, 64, S, 0);
                b.barrier();

                const rp1 = MoeRouterPush{ .x_addr = base + pl.router_logits, .w_addr = self.expHitsAddr(l), .idx_out_addr = base + pl.top8_idx, .w_out_addr = base + pl.top8_w, .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
                const sm_pc = SiluMulPush{ .gate_addr = base + pl.sh_gate_out, .up_addr = base + pl.sh_up_out, .out_addr = base + pl.sh_mid, .N = S * SHARED_INTER };
                b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
                b.dispatch(self.pipes.silu_mul, &sm_pc, (S * SHARED_INTER + 255) / 256, 1, 1);
                b.barrier();

                self.recordRoutedMoe(&b, l, lw, ps, pl, S, true);
                b.barrier();

                const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                b.barrier();
            }

            if (compute_last_logits) {
                const last_h = base + pl.hyper + @as(u64, S - 1) * HC_DIM * 2;
                self.recordHcMixOn(&b, self.final_mixer, base, pl, last_h, 1);
                const out_base = if (ps.is_host_visible) base else self.scratch.addr;
                const out_l = if (ps.is_host_visible) pl else self.sl;
                const lm_pc = QmmAffine6Push{ .x_addr = base + pl.mixed, .w_addr = self.lm_head.w, .s_addr = self.lm_head.s, .b_addr = self.lm_head.b, .y_addr = base + pl.logits_bf16, .M = VOCAB, .K = DIM, .group_size = 64, .S = 1 };
                b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
                b.barrier();
                self.recordArgmaxFast(&b, base + pl.logits_bf16, out_base, out_l, out_base + out_l.out_tok, out_base + out_l.out_val, 1, write_logits_f32);
            }
            const t_g0 = nowNs();
            try b.submitAsync();
            if (self.ple_prefetch_next) |next_toks| {
                self.ple_prefetch_next = null;
                self.ple_table.prefetchTokens(next_toks, self.ple_prev_toks);
            }
            try b.wait();
            gpu_attn_ns = nowNs() - t_g0;
        } else {
            // 100% DRM-safe async Vulkan submit + persistent 1-thread Dual-ANE Session!
            // Zero GPU spin-waits (immune to DRM scheduler timeouts under any ANE clock state),
            // while persistent accel1 worker eliminates 70 pthread_create/join calls per chunk!
            const bank = ane_se.?;
            const mixed_host: [*]const u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.mixed))));
            const sh_out_host: [*]u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.sh_out))));
            const gdn_z_host: [*]u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.gdn_z))));
            const gdn_qkv_host: [*]u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.gdn_qkv))));
            const gdn_norm_out_host: [*]const u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.gdn_norm_out))));
            const block_out_host: [*]u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.block_out))));
            const attn_qg_host: [*]u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.attn_qg))));
            const attn_out_host: [*]const u16 = @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.attn_out))));

            var ane_sess = qwen4_ane.AneSharedExpertBank.Session{ .bank = bank };
            try ane_sess.start();
            defer ane_sess.deinit();

            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];

                if (bank.has_gdn_z and !lw.is_full_attn) {
                    const gc = self.gdn_caches[lw.gdn_idx];

                    // Submit A1: [prev MoE combine] + [L0 embed / dflash tap / PLE] + attn_hc -> mixed[512, 2048]
                    const ta0 = nowNs();
                    try b.begin();
                    if (l > 0) {
                        const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                        b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                        b.barrier();
                    }
                    if (l == 0) {
                        const emb_pc = EmbedAffine8Push{ .w_addr = self.embed_tokens.w, .s_addr = self.embed_tokens.s, .b_addr = self.embed_tokens.b, .out_bf16 = base + pl.hyper, .tok_ids_addr = base + pl.tok_ids, .tok_id = 0, .dim = DIM, .group_size = 64, .tile_count = HC_COUNT };
                        b.dispatch(self.pipes.embed_affine8, &emb_pc, S, 1, 1);
                        b.barrier();
                    }
                    if (self.dflash_tap_addr != 0) {
                        const tap_slot: ?u32 = switch (l) { 20 => 0, 24 => 1, 28 => 2, 32 => 3, 36 => 4, else => null };
                        if (tap_slot) |slot| {
                            const tap_pc = DflashTapPush{ .hyper_addr = base + pl.hyper, .tap_addr = self.dflash_tap_addr, .dim = DIM, .num_taps = 5, .tap_slot = slot };
                            b.dispatch(self.pipes.dflash_tap, &tap_pc, DIM / 256, S, 1);
                        }
                    }
                    if (lw.has_ple) {
                        self.dispatchQmm8(&b, self.ple.key_proj, base + pl.ple_emb, base + pl.ple_key, HC_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, self.ple.value_proj, base + pl.ple_emb, base + pl.ple_val, DIM, DIM, 64, S, 0);
                        b.barrier();
                        const pg_pc = PlePostPush{ .a_addr = base + pl.ple_key, .b_addr = base + pl.hyper, .c_addr = base + pl.ple_val, .d_addr = self.ple.norm_key, .e_addr = self.ple.norm_query, .f_addr = self.ple.norm_conv, .g_addr = base + pl.ple_gated, .h_addr = base + pl.ple_conv_in, .dim = DIM, .S = S, .eps = RMS_EPS, .mode = 0 };
                        b.dispatch(self.pipes.ple_post, &pg_pc, HC_COUNT, S, 1);
                        b.barrier();
                        const pc_pc = PlePostPush{ .a_addr = base + pl.ple_conv_in, .b_addr = base + pl.ple_gated, .c_addr = base + pl.hyper, .d_addr = self.ple.conv1d_w, .e_addr = self.sAddr(self.sl.ple_conv_state), .f_addr = 0, .g_addr = 0, .h_addr = 0, .dim = HC_DIM, .S = S, .eps = RMS_EPS, .mode = 1 };
                        b.dispatch(self.pipes.ple_post, &pc_pc, (HC_DIM + 255) / 256, 1, 1);
                        b.barrier();
                    }
                    self.recordHcMixOn(&b, lw.attn_hc, base, pl, base + pl.hyper, S);
                    try b.submitAndWait();

                    if (bank.has_gdn_qkv) {
                        // Submit A2 (ASYNC): Balanced Dual-ANE (avoids 64 MB dual-die qkv DRAM contention):
                        //   GPU runs qkv[0..383] + a + b (~1.85 ms) ||
                        //   accel0 runs gdn_z[0..255] (~0.70 ms) ||
                        //   accel1 runs gdn_z[256..511] + qkv[384..511] (~1.50 ms)!
                        try b.begin();
                        self.dispatchQmm8(&b, lw.in_proj_qkv, base + pl.mixed, base + pl.gdn_qkv, GDN_CONV_DIM, DIM, 64, 384, 0);
                        self.dispatchQmm8(&b, lw.in_proj_a, base + pl.mixed, base + pl.gdn_a, GDN_NV, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_b, base + pl.mixed, base + pl.gdn_b, GDN_NV, DIM, 64, S, 0);
                        try b.submitAsync();

                        const tz0 = nowNs();
                        try ane_sess.runGdnZ512AndQkv128(l, mixed_host, gdn_z_host, gdn_qkv_host);
                        ane_ns += nowNs() - tz0;

                        try b.wait();

                        try b.begin();
                        const cv3_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = base + pl.gdn_qkv_silu, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
                        b.dispatch(self.pipes.gdn_conv, &cv3_pc, (GDN_CONV_DIM + 127) / 128, (S + 7) / 8, 1);
                        b.barrier();
                        const cv4_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = 0, .out_addr = 0, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 4 };
                        b.dispatch(self.pipes.gdn_conv, &cv4_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                        const cur_st = self.gdnStateAddr(gc);
                        if (S >= 64 and self.pipes.gdn_wy_prep_g13d != null and self.pipes.gdn_chunk_g13d != null) {
                            const wy_pc = GdnWyPrepPush{
                                .qkv_addr = base + pl.gdn_qkv_silu,
                                .a_addr = base + pl.gdn_a,
                                .b_addr = base + pl.gdn_b,
                                .A_log_addr = lw.gdn_A_log,
                                .dt_bias_addr = lw.gdn_dt_bias,
                                .wy_addr = base + pl.moe_down_tmp,
                                .S = S,
                            };
                            b.dispatch(self.pipes.gdn_wy_prep_g13d.?, &wy_pc, (S + 15) / 16, GDN_NV, 1);
                            b.barrier();
                            const ck_pc = GdnChunkXmxPush{
                                .qkv_addr = base + pl.gdn_qkv_silu,
                                .wy_addr = base + pl.moe_down_tmp,
                                .state_addr = cur_st,
                                .state_out_addr = cur_st,
                                .y_addr = base + pl.gdn_y,
                                .S = S,
                                .flags = 3,
                            };
                            b.dispatch(self.pipes.gdn_chunk_g13d.?, &ck_pc, GDN_DV / 16, GDN_NV, 1);
                        } else if (self.ctx.info.is_discrete and !self.store.keep_trunk_moe_in_ram and S >= 64) {
                            const dl_pc = GdnDeltaPush{ .qkv_addr = base + pl.gdn_qkv_silu, .a_addr = base + pl.gdn_a, .b_addr = base + pl.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base + pl.gdn_y, .S = S, .flags = 3 };
                            b.dispatch(self.pipes.gdn_delta_p, &dl_pc, GDN_DV / 4, GDN_NV, 1);
                        } else {
                            const dl_pc = GdnDeltaPush{ .qkv_addr = base + pl.gdn_qkv_silu, .a_addr = base + pl.gdn_a, .b_addr = base + pl.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base + pl.gdn_y, .S = S, .flags = 3 };
                            b.dispatch(self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                        }
                        b.barrier();
                        const ng_pc = RmsNormGatedPush{ .x_addr = base + pl.gdn_y, .z_addr = base + pl.gdn_z, .w_addr = lw.gdn_norm_w, .out_addr = base + pl.gdn_norm_out, .eps = RMS_EPS };
                        b.dispatch(self.pipes.rmsnorm_gated, &ng_pc, GDN_NV, S, 1);
                        if (!bank.has_gdn_out) {
                            b.barrier();
                            self.dispatchQmm8Extra(&b, lw.out_proj_gdn, base + pl.gdn_norm_out, base + pl.hyper, base + pl.hc_inject, DIM, GDN_VAL_DIM, 64, S, 4);
                            b.barrier();
                            self.recordHcMixOn(&b, lw.mlp_hc, base, pl, base + pl.hyper, S);
                        }
                        try b.submitAndWait();
                    } else {
                        // Submit A2 (ASYNC): GPU runs in_proj_qkv + a + b + conv(3,4) + delta || Dual-ANE runs in_proj_z!
                        try b.begin();
                        self.dispatchQmm8(&b, lw.in_proj_qkv, base + pl.mixed, base + pl.gdn_qkv, GDN_CONV_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_a, base + pl.mixed, base + pl.gdn_a, GDN_NV, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_b, base + pl.mixed, base + pl.gdn_b, GDN_NV, DIM, 64, S, 0);
                        b.barrier();
                        const cv3_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = base + pl.gdn_qkv_silu, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
                        b.dispatch(self.pipes.gdn_conv, &cv3_pc, (GDN_CONV_DIM + 127) / 128, (S + 7) / 8, 1);
                        b.barrier();
                        const cv4_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = 0, .out_addr = 0, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 4 };
                        b.dispatch(self.pipes.gdn_conv, &cv4_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                        const cur_st = self.gdnStateAddr(gc);
                        if (S >= 64 and self.pipes.gdn_wy_prep_g13d != null and self.pipes.gdn_chunk_g13d != null) {
                            const wy_pc = GdnWyPrepPush{
                                .qkv_addr = base + pl.gdn_qkv_silu,
                                .a_addr = base + pl.gdn_a,
                                .b_addr = base + pl.gdn_b,
                                .A_log_addr = lw.gdn_A_log,
                                .dt_bias_addr = lw.gdn_dt_bias,
                                .wy_addr = base + pl.moe_down_tmp,
                                .S = S,
                            };
                            b.dispatch(self.pipes.gdn_wy_prep_g13d.?, &wy_pc, (S + 15) / 16, GDN_NV, 1);
                            b.barrier();
                            const ck_pc = GdnChunkXmxPush{
                                .qkv_addr = base + pl.gdn_qkv_silu,
                                .wy_addr = base + pl.moe_down_tmp,
                                .state_addr = cur_st,
                                .state_out_addr = cur_st,
                                .y_addr = base + pl.gdn_y,
                                .S = S,
                                .flags = 3,
                            };
                            b.dispatch(self.pipes.gdn_chunk_g13d.?, &ck_pc, GDN_DV / 16, GDN_NV, 1);
                        } else {
                            const dl_pc = GdnDeltaPush{ .qkv_addr = base + pl.gdn_qkv_silu, .a_addr = base + pl.gdn_a, .b_addr = base + pl.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base + pl.gdn_y, .S = S, .flags = 3 };
                            b.dispatch(self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                        }
                        try b.submitAsync();

                        const tz0 = nowNs();
                        try ane_sess.runGdnZ512(l, mixed_host, gdn_z_host);
                        ane_ns += nowNs() - tz0;

                        try b.wait();

                        // Submit A3: rmsnorm_gated (+ out_proj_gdn + mlp_hc if GPU-only out_proj)
                        try b.begin();
                        const ng_pc = RmsNormGatedPush{ .x_addr = base + pl.gdn_y, .z_addr = base + pl.gdn_z, .w_addr = lw.gdn_norm_w, .out_addr = base + pl.gdn_norm_out, .eps = RMS_EPS };
                        b.dispatch(self.pipes.rmsnorm_gated, &ng_pc, GDN_NV, S, 1);
                        if (!bank.has_gdn_out) {
                            b.barrier();
                            self.dispatchQmm8Extra(&b, lw.out_proj_gdn, base + pl.gdn_norm_out, base + pl.hyper, base + pl.hc_inject, DIM, GDN_VAL_DIM, 64, S, 4);
                            b.barrier();
                            self.recordHcMixOn(&b, lw.mlp_hc, base, pl, base + pl.hyper, S);
                        }
                        try b.submitAndWait();
                    }

                    if (bank.has_gdn_out) {
                        // 50/50 split out_proj_gdn + overlapped mlp_hc[0..255]:
                        // GPU runs out_proj_gdn[0..255] + mlp_hc[0..255] || Dual-ANE runs gdn_out[256..511]!
                        try b.begin();
                        self.dispatchQmm8Extra(&b, lw.out_proj_gdn, base + pl.gdn_norm_out, base + pl.hyper, base + pl.hc_inject, DIM, GDN_VAL_DIM, 64, 256, 4);
                        b.barrier();
                        self.recordHcMixRange(&b, lw.mlp_hc, base, pl, base + pl.hyper, 0, 256);
                        try b.submitAsync();

                        const to0 = nowNs();
                        try ane_sess.runGdnOut256(l, gdn_norm_out_host + 256 * GDN_VAL_DIM, block_out_host + 256 * DIM);
                        ane_ns += nowNs() - to0;

                        try b.wait();

                        try b.begin();
                        const inj_pc = HcFusePush{
                            .a_addr = base + pl.hyper + 256 * HC_DIM * 2,
                            .b_addr = base + pl.block_out + 256 * DIM * 2,
                            .c_addr = base + pl.hc_inject + 256 * HC_COUNT * 4,
                            .d_addr = 0,
                            .e_addr = 0,
                            .f_addr = 0,
                            .dim = DIM,
                            .lowrank = HC_LOWRANK,
                            .eps = RMS_EPS,
                            .mode = 2,
                        };
                        b.dispatch(self.pipes.hc_fuse, &inj_pc, (DIM + 127) / 128, 256, 1);
                        b.barrier();
                        self.recordHcMixRange(&b, lw.mlp_hc, base, pl, base + pl.hyper + 256 * HC_DIM * 2, 256, 256);
                        try b.submitAndWait();
                    }
                    gpu_attn_ns += nowNs() - ta0;
                } else if (bank.has_attn_split and lw.is_full_attn) {
                    // Column-split FullAttention Q ([4096, 2048]) + attn_output_gate ([4096, 2048]):
                    //   - Reuse pl.attn_qg (8 MiB = [512, 8192]) as two packed [512, 4096] halves:
                    //       q_raw  = base + pl.attn_qg                  (bytes 0..4 MiB)
                    //       gate   = base + pl.attn_qg + 512*4096*2     (bytes 4..8 MiB)
                    //   - Pre-FlashAttn: GPU runs K+V+KV-RoPE (+ optional Q[0..255] via out_mode=5) || ANE runs Q!
                    //   - During FlashAttn: GPU runs Q-RoPE + un-gated FlashAttn(qg_addr=0) || ANE runs gate[0..511]!
                    //   - Post-FlashAttn: GPU applies attn_out *= sigmoid(gate) + o_proj + mlp_hc!
                    const ac = self.attn_caches[lw.attn_idx];
                    const q_raw_addr = base + pl.attn_qg;
                    const gate_addr = base + pl.attn_qg + @as(u64, S) * ATTN_Q_DIM * 2;
                    const q_raw_host = attn_qg_host;
                    const gate_host = attn_qg_host + @as(usize, S) * ATTN_Q_DIM;

                    const ta0 = nowNs();
                    try b.begin();
                    if (l > 0) {
                        const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                        b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                        b.barrier();
                    }
                    if (self.dflash_tap_addr != 0) {
                        const tap_slot: ?u32 = switch (l) { 20 => 0, 24 => 1, 28 => 2, 32 => 3, 36 => 4, else => null };
                        if (tap_slot) |slot| {
                            const tap_pc = DflashTapPush{ .hyper_addr = base + pl.hyper, .tap_addr = self.dflash_tap_addr, .dim = DIM, .num_taps = 5, .tap_slot = slot };
                            b.dispatch(self.pipes.dflash_tap, &tap_pc, DIM / 256, S, 1);
                        }
                    }
                    self.recordHcMixOn(&b, lw.attn_hc, base, pl, base + pl.hyper, S);
                    try b.submitAndWait();

                    // Pre-FlashAttn (ASYNC): GPU runs ONLY K + V + KV-RoPE (~0.75 ms) || Dual-ANE runs Q[0..255] on accel0 + Q[256..511] on accel1 (~0.70 ms)!
                    try b.begin();
                    self.dispatchQmm8(&b, lw.k_proj, base + pl.mixed, base + pl.attn_k, ATTN_KV_DIM, DIM, 64, S, 0);
                    self.dispatchQmm8(&b, lw.v_proj, base + pl.mixed, base + pl.attn_v, ATTN_KV_DIM, DIM, 64, S, 0);
                    b.barrier();
                    // Write K/V cache (q_out_addr=0 skips Q!) while Dual-ANE computes Q[0..511]!
                    self.dispatchAttnQkRope(&b, ac, 0, base + pl.attn_k, base + pl.attn_v, lw.q_norm, lw.k_norm, 0, self.pos, S);
                    try b.submitAsync();

                    const tq0 = nowNs();
                    try ane_sess.runAttnQOnly512Dual(l, mixed_host, q_raw_host);
                    ane_ns += nowNs() - tq0;
                    try b.wait();

                    // During FlashAttn (ASYNC): GPU runs packed Q-RoPE + un-gated FlashAttn || Dual-ANE runs gate[0..255] on accel0 + gate[256..511] on accel1 (~0.70 ms)!
                    try b.begin();
                    self.dispatchAttnQkRope(&b, ac, q_raw_addr, 0, 0, lw.q_norm, lw.k_norm, base + pl.attn_q, self.pos, S);
                    b.barrier();
                    self.dispatchAttnFlash(&b, ac, base + pl.attn_q, 0, base + pl.attn_out, self.pos, S);
                    try b.submitAsync();

                    const tg0 = nowNs();
                    try ane_sess.runAttnGate512Dual(l, mixed_host, gate_host);
                    ane_ns += nowNs() - tg0;
                    try b.wait();

                    // Post-FlashAttn: 50/50 GPU + Dual-ANE o_proj (when attn_o bank loaded), else GPU-only!
                    if (bank.has_attn_o) {
                        // GPU runs silu_mul[0..255] + o_proj[0..255](fused hc_inject) + mlp_hc[0..255] ASYNC ||
                        // Dual-ANE runs fused sigmoid(gate)*attn_out + o_proj[256..511] across accel0 + accel1!
                        try b.begin();
                        const gm_pc = SiluMulPush{
                            .gate_addr = gate_addr,
                            .up_addr = base + pl.attn_out,
                            .out_addr = base + pl.attn_out,
                            .N = (256 * ATTN_Q_DIM) | 0x80000000,
                        };
                        b.dispatch(self.pipes.silu_mul, &gm_pc, (256 * ATTN_Q_DIM + 255) / 256, 1, 1);
                        b.barrier();
                        self.dispatchQmm8Extra(&b, lw.o_proj, base + pl.attn_out, base + pl.hyper, base + pl.hc_inject, DIM, ATTN_Q_DIM, 64, 256, 4);
                        b.barrier();
                        self.recordHcMixRange(&b, lw.mlp_hc, base, pl, base + pl.hyper, 0, 256);
                        try b.submitAsync();

                        const to0 = nowNs();
                        try ane_sess.runAttnO256Gated(l, attn_out_host + 256 * ATTN_Q_DIM, gate_host + 256 * ATTN_Q_DIM, block_out_host + 256 * DIM);
                        ane_ns += nowNs() - to0;

                        try b.wait();

                        try b.begin();
                        const inj_pc = HcFusePush{
                            .a_addr = base + pl.hyper + 256 * HC_DIM * 2,
                            .b_addr = base + pl.block_out + 256 * DIM * 2,
                            .c_addr = base + pl.hc_inject + 256 * HC_COUNT * 4,
                            .d_addr = 0,
                            .e_addr = 0,
                            .f_addr = 0,
                            .dim = DIM,
                            .lowrank = HC_LOWRANK,
                            .eps = RMS_EPS,
                            .mode = 2,
                        };
                        b.dispatch(self.pipes.hc_fuse, &inj_pc, (DIM + 127) / 128, 256, 1);
                        b.barrier();
                        self.recordHcMixRange(&b, lw.mlp_hc, base, pl, base + pl.hyper + 256 * HC_DIM * 2, 256, 256);
                        try b.submitAndWait();
                    } else {
                        try b.begin();
                        const gm_pc = SiluMulPush{
                            .gate_addr = gate_addr,
                            .up_addr = base + pl.attn_out,
                            .out_addr = base + pl.attn_out,
                            .N = (S * ATTN_Q_DIM) | 0x80000000,
                        };
                        b.dispatch(self.pipes.silu_mul, &gm_pc, (S * ATTN_Q_DIM + 255) / 256, 1, 1);
                        b.barrier();
                        self.dispatchQmm8Extra(&b, lw.o_proj, base + pl.attn_out, base + pl.hyper, base + pl.hc_inject, DIM, ATTN_Q_DIM, 64, S, 4);
                        b.barrier();
                        self.recordHcMixOn(&b, lw.mlp_hc, base, pl, base + pl.hyper, S);
                        try b.submitAndWait();
                    }
                    gpu_attn_ns += nowNs() - ta0;
                } else if (bank.has_attn_q and lw.is_full_attn) {
                    const ac = self.attn_caches[lw.attn_idx];
                    const ta0 = nowNs();
                    try b.begin();
                    if (l > 0) {
                        const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                        b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                        b.barrier();
                    }
                    if (self.dflash_tap_addr != 0) {
                        const tap_slot: ?u32 = switch (l) { 20 => 0, 24 => 1, 28 => 2, 32 => 3, 36 => 4, else => null };
                        if (tap_slot) |slot| {
                            const tap_pc = DflashTapPush{ .hyper_addr = base + pl.hyper, .tap_addr = self.dflash_tap_addr, .dim = DIM, .num_taps = 5, .tap_slot = slot };
                            b.dispatch(self.pipes.dflash_tap, &tap_pc, DIM / 256, S, 1);
                        }
                    }
                    self.recordHcMixOn(&b, lw.attn_hc, base, pl, base + pl.hyper, S);
                    try b.submitAndWait();

                    // 50/50 Dual-ANE split q_proj: GPU runs q[0..255] + k[0..511] + v[0..511] || Dual-ANE runs q[256..511]!
                    try b.begin();
                    self.dispatchQmm8(&b, lw.q_proj, base + pl.mixed, base + pl.attn_qg, ATTN_QG_DIM, DIM, 64, 256, 0);
                    self.dispatchQmm8(&b, lw.k_proj, base + pl.mixed, base + pl.attn_k, ATTN_KV_DIM, DIM, 64, S, 0);
                    self.dispatchQmm8(&b, lw.v_proj, base + pl.mixed, base + pl.attn_v, ATTN_KV_DIM, DIM, 64, S, 0);
                    try b.submitAsync();

                    const tq0 = nowNs();
                    try ane_sess.runAttnQ256(l, mixed_host + 256 * DIM, attn_qg_host + 256 * ATTN_QG_DIM);
                    ane_ns += nowNs() - tq0;

                    try b.wait();

                    try b.begin();
                    self.dispatchAttnQkRope(&b, ac, base + pl.attn_qg, base + pl.attn_k, base + pl.attn_v, lw.q_norm, lw.k_norm, base + pl.attn_q, self.pos, S);
                    b.barrier();
                    self.dispatchAttnFlash(&b, ac, base + pl.attn_q, base + pl.attn_qg, base + pl.attn_out, self.pos, S);
                    b.barrier();
                    self.dispatchQmm8Extra(&b, lw.o_proj, base + pl.attn_out, base + pl.hyper, base + pl.hc_inject, DIM, ATTN_Q_DIM, 64, S, 4);
                    b.barrier();
                    self.recordHcMixOn(&b, lw.mlp_hc, base, pl, base + pl.hyper, S);
                    try b.submitAndWait();
                    gpu_attn_ns += nowNs() - ta0;
                } else {
                    const ta0 = nowNs();
                    try b.begin();
                    if (l > 0) {
                        const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                        b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                        b.barrier();
                    }
                    recordTokenMixerAndMlpHc(self, &b, l, base, pl, S, tok_ids_addr, ple_emb_addr);
                    try b.submitAndWait();
                    gpu_attn_ns += nowNs() - ta0;
                }

                // Submit B (ASYNC): Borealis GPU runs coopmat router + indirect Routed MoE || Dual-ANE runs Shared Expert!
                const tb0 = nowNs();
                try b.begin();
                if (self.ctx.info.has_apple_frag_rc and self.pipes.moe_router_gemm != null) {
                    const rg_pc = MoeRouterGemmPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .out_addr = base + pl.router_logits, .dim = DIM, .num_experts = NUM_EXPERTS, .S = S };
                    b.dispatch(self.pipes.moe_router_gemm.?, &rg_pc, (NUM_EXPERTS + 31) / 32, (S + 63) / 64, 1);
                } else {
                    const rp0 = MoeRouterPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .idx_out_addr = base + pl.router_logits, .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
                    b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, S, 1);
                }
                self.dispatchQmm8(&b, lw.sh_expert_gate, base + pl.mixed, base + pl.sh_egate, 1, DIM, 64, S, 0);
                b.barrier();

                const rp1 = MoeRouterPush{ .x_addr = base + pl.router_logits, .w_addr = self.expHitsAddr(l), .idx_out_addr = base + pl.top8_idx, .w_out_addr = base + pl.top8_w, .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
                b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
                b.barrier();

                self.recordRoutedMoe(&b, l, lw, ps, pl, S, false);
                try b.submitAsync();

                const tane0 = nowNs();
                try ane_sess.runLayer512(l, mixed_host, sh_out_host);
                ane_ns += nowNs() - tane0;

                try b.wait();
                overlap_ns += nowNs() - tb0;
            }

            // Final layer combine + optional final_mixer + lm_head(last token)
            const tf0 = nowNs();
            try b.begin();
            const dn1 = MoeDownCombinePush{ .mid_addr = base + pl.moe_down_tmp, .w_addr = base + pl.sh_out, .s_addr = base + pl.sh_egate, .b_addr = base + pl.hc_inject, .idx_addr = base + pl.top8_w, .out_addr = base + pl.hyper, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
            b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
            b.barrier();
            if (compute_last_logits) {
                const last_h = base + pl.hyper + @as(u64, S - 1) * HC_DIM * 2;
                self.recordHcMixOn(&b, self.final_mixer, base, pl, last_h, 1);
                const out_base = if (ps.is_host_visible) base else self.scratch.addr;
                const out_l = if (ps.is_host_visible) pl else self.sl;
                const lm_pc = QmmAffine6Push{ .x_addr = base + pl.mixed, .w_addr = self.lm_head.w, .s_addr = self.lm_head.s, .b_addr = self.lm_head.b, .y_addr = base + pl.logits_bf16, .M = VOCAB, .K = DIM, .group_size = 64, .S = 1 };
                b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
                b.barrier();
                self.recordArgmaxFast(&b, base + pl.logits_bf16, out_base, out_l, out_base + out_l.out_tok, out_base + out_l.out_val, 1, write_logits_f32);
            }
            try b.submitAndWait();
            gpu_attn_ns += nowNs() - tf0;
        }

        self.pos += S;
        if (self.gdn_state_override_off == 0) {
            self.slot_pos[0] = self.pos;
            if (self.pos > self.slot_high_water[0]) self.slot_high_water[0] = self.pos;
            self.slot_ple_prev[0] = self.ple_prev_toks;
        }
        const tok_out: [*]const u32 = if (ps.is_host_visible)
            @ptrCast(@alignCast(ps.mapped + @as(usize, @intCast(pl.out_tok))))
        else
            @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.out_tok))));
        return PrefillResult{
            .dispatches = b.dispatches,
            .barriers = b.barriers,
            .next_tok = if (compute_last_logits) tok_out[0] else 0,
            .ple_ms = ple_ms,
            .gpu_attn_ms = @as(f64, @floatFromInt(gpu_attn_ns)) / 1e6,
            .overlap_ms = @as(f64, @floatFromInt(overlap_ns)) / 1e6,
            .ane_wall_ms = @as(f64, @floatFromInt(ane_ns)) / 1e6,
            .total_ms = @as(f64, @floatFromInt(nowNs() - t_all0)) / 1e6,
        };
    }

    pub fn profilePrefill512(self: *Qwen4Model) !void {
        const nowNs = struct {
            fn f() u64 {
                var ts: c_posix.struct_timespec = undefined;
                _ = c_posix.clock_gettime(c_posix.CLOCK_MONOTONIC, &ts);
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
        }.f;

        if (self.prefill_scratch == null) {
            const buf = self.ctx.allocDeviceBuf(self.psl.total_size) catch try self.ctx.allocBuf(self.psl.total_size);
            try self.ctx.zeroBuf(buf, 0, buf.size);
            self.prefill_scratch = buf;
        }
        const ps = self.prefill_scratch.?;
        const pl = self.psl;
        const base = ps.addr;
        const S: u32 = 512;
        var b = self.ctx.batch();

        std.debug.print("\n  [prof] Qwen4 S=512 GPU component breakdown:\n", .{});
        // 1a. 80x HC norm vs down vs inject vs up_proj
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                for ([_]HcWeights{ self.layers[l].attn_hc, self.layers[l].mlp_hc }) |hc| {
                    const norm_pc = HcFusePush{ .a_addr = base + pl.hyper, .b_addr = hc.hc_norm, .c_addr = base + pl.hc_normed, .d_addr = 0, .e_addr = 0, .f_addr = 0, .dim = DIM, .lowrank = HC_LOWRANK, .eps = RMS_EPS, .mode = 0 };
                    b.dispatch(self.pipes.hc_fuse, &norm_pc, HC_COUNT, S, 1);
                    b.barrier();
                }
            }
            try b.submitAndWait();
            std.debug.print("    80x HC group_norm:    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                for ([_]HcWeights{ self.layers[l].attn_hc, self.layers[l].mlp_hc }) |hc| {
                    if (self.pipes.qmm_affine8_gemm) |gemm| {
                        const sk: u32 = 8;
                        const down_pc = QmmAffine8Push{ .x_addr = base + pl.hc_normed, .w_addr = hc.down.w, .s_addr = hc.down.s, .b_addr = hc.down.b, .y_addr = base + pl.hc_down_act, .extra_addr = base + pl.gdn_qkv, .M = HC_LOWRANK, .K = HC_DIM, .group_size = 64, .S = S, .out_mode = 2 };
                        b.dispatch(gemm, &down_pc, (HC_LOWRANK + 63) / 64, (S + 63) / 64, sk);
                        b.barrier();
                        const red_pc = HcFusePush{ .a_addr = base + pl.gdn_qkv, .b_addr = base + pl.hc_down_act, .c_addr = 0, .d_addr = 0, .e_addr = 0, .f_addr = 0, .dim = S * HC_LOWRANK, .lowrank = sk, .eps = 2.0, .mode = 3 };
                        b.dispatch(self.pipes.hc_fuse, &red_pc, (S * HC_LOWRANK + 127) / 128, 1, 1);
                    } else {
                        self.dispatchQmm8(&b, hc.down, base + pl.hc_normed, base + pl.hc_down_act, HC_LOWRANK, HC_DIM, 64, S, 2);
                    }
                    b.barrier();
                }
            }
            try b.submitAndWait();
            std.debug.print("    80x HC down_proj(sk8):{d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                for ([_]HcWeights{ self.layers[l].attn_hc, self.layers[l].mlp_hc }) |hc| {
                    self.dispatchQmm8(&b, hc.inject, base + pl.hc_normed, base + pl.hc_inject, HC_COUNT, HC_DIM, 64, S, 3);
                    b.barrier();
                }
            }
            try b.submitAndWait();
            std.debug.print("    80x HC inject_proj:   {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                for ([_]HcWeights{ self.layers[l].attn_hc, self.layers[l].mlp_hc }) |hc| {
                    if (self.pipes.hc_up_gemm) |up_gemm| {
                        const up_g = HcUpGemmPush{ .down_act_addr = base + pl.hc_down_act, .up_w_addr = hc.up.w, .up_s_addr = hc.up.s, .up_b_addr = hc.up.b, .normed_addr = base + pl.hc_normed, .mixed_addr = base + pl.mixed, .dim = DIM, .S = S, .eps = RMS_EPS };
                        b.dispatch(up_gemm, &up_g, (DIM + 63) / 64, (S + 63) / 64, 1);
                    } else {
                        const up_pc = HcFusePush{ .a_addr = base + pl.hc_down_act, .b_addr = hc.up.w, .c_addr = hc.up.s, .d_addr = hc.up.b, .e_addr = base + pl.hc_normed, .f_addr = base + pl.mixed, .dim = DIM, .lowrank = HC_LOWRANK, .eps = RMS_EPS, .mode = 1 };
                        b.dispatch(self.pipes.hc_fuse, &up_pc, (DIM + 3) / 4, S, 1);
                    }
                    b.barrier();
                }
            }
            try b.submitAndWait();
            std.debug.print("    80x HC up_proj+mix:   {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        // 2. 30x GDN split: in_proj_qkv+a+b, in_proj_z, conv+norm+delta+ng, out_proj
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                self.dispatchQmm8(&b, lw.in_proj_qkv, base + pl.mixed, base + pl.gdn_qkv, GDN_CONV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.in_proj_a, base + pl.mixed, base + pl.gdn_a, GDN_NV, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.in_proj_b, base + pl.mixed, base + pl.gdn_b, GDN_NV, DIM, 64, S, 0);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    30x GDN in_proj_qkv:  {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                self.dispatchQmm8(&b, lw.in_proj_z, base + pl.mixed, base + pl.gdn_z, GDN_VAL_DIM, DIM, 64, S, 0);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    30x GDN in_proj_z:    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_idx];
                const cv3_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = base + pl.gdn_qkv_silu, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
                b.dispatch(self.pipes.gdn_conv, &cv3_pc, (GDN_CONV_DIM + 127) / 128, (S + 7) / 8, 1);
                b.barrier();
                const cv4_pc = GdnConvPush{ .x_addr = base + pl.gdn_qkv, .state_addr = gc.conv_addr, .w_addr = 0, .out_addr = 0, .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 4 };
                b.dispatch(self.pipes.gdn_conv, &cv4_pc, (GDN_CONV_DIM + 127) / 128, 1, 1);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    30x GDN conv+normqk:  {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_idx];
                const cur_st = self.gdnStateAddr(gc);
                if (S >= 64 and self.pipes.gdn_wy_prep_g13d != null and self.pipes.gdn_chunk_g13d != null) {
                    const wy_pc = GdnWyPrepPush{
                        .qkv_addr = base + pl.gdn_qkv_silu,
                        .a_addr = base + pl.gdn_a,
                        .b_addr = base + pl.gdn_b,
                        .A_log_addr = lw.gdn_A_log,
                        .dt_bias_addr = lw.gdn_dt_bias,
                        .wy_addr = base + pl.moe_down_tmp,
                        .S = S,
                    };
                    b.dispatch(self.pipes.gdn_wy_prep_g13d.?, &wy_pc, (S + 15) / 16, GDN_NV, 1);
                    b.barrier();
                    const ck_pc = GdnChunkXmxPush{
                        .qkv_addr = base + pl.gdn_qkv_silu,
                        .wy_addr = base + pl.moe_down_tmp,
                        .state_addr = cur_st,
                        .state_out_addr = cur_st,
                        .y_addr = base + pl.gdn_y,
                        .S = S,
                        .flags = 3,
                    };
                    b.dispatch(self.pipes.gdn_chunk_g13d.?, &ck_pc, GDN_DV / 16, GDN_NV, 1);
                } else if (S >= 64 and self.pipes.gdn_wy_prep_xmx != null and self.pipes.gdn_chunk_xmx != null) {
                    const wy_pc = GdnWyPrepPush{
                        .qkv_addr = base + pl.gdn_qkv_silu,
                        .a_addr = base + pl.gdn_a,
                        .b_addr = base + pl.gdn_b,
                        .A_log_addr = lw.gdn_A_log,
                        .dt_bias_addr = lw.gdn_dt_bias,
                        .wy_addr = base + pl.moe_down_tmp,
                        .S = S,
                    };
                    b.dispatch(self.pipes.gdn_wy_prep_xmx.?, &wy_pc, (S + 31) / 32, GDN_NV, 1);
                    b.barrier();
                    const ck_pc = GdnChunkXmxPush{
                        .qkv_addr = base + pl.gdn_qkv_silu,
                        .wy_addr = base + pl.moe_down_tmp,
                        .state_addr = cur_st,
                        .state_out_addr = cur_st,
                        .y_addr = base + pl.gdn_y,
                        .S = S,
                        .flags = 3,
                    };
                    b.dispatch(self.pipes.gdn_chunk_xmx.?, &ck_pc, GDN_DV / 32, GDN_NV, 1);
                } else if (self.ctx.info.is_discrete and !self.store.keep_trunk_moe_in_ram and S >= 64) {
                    const dl_pc = GdnDeltaPush{ .qkv_addr = base + pl.gdn_qkv_silu, .a_addr = base + pl.gdn_a, .b_addr = base + pl.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base + pl.gdn_y, .S = S, .flags = 3 };
                    b.dispatch(self.pipes.gdn_delta_p, &dl_pc, GDN_DV / 4, GDN_NV, 1);
                } else {
                    const dl_pc = GdnDeltaPush{ .qkv_addr = base + pl.gdn_qkv_silu, .a_addr = base + pl.gdn_a, .b_addr = base + pl.gdn_b, .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = base + pl.gdn_y, .S = S, .flags = 3 };
                    b.dispatch(if (self.pipes.use_alu_gemm) self.pipes.gdn_delta_p else self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                }
                b.barrier();
                const ng_pc = RmsNormGatedPush{ .x_addr = base + pl.gdn_y, .z_addr = base + pl.gdn_z, .w_addr = lw.gdn_norm_w, .out_addr = base + pl.gdn_norm_out, .eps = RMS_EPS };
                b.dispatch(self.pipes.rmsnorm_gated, &ng_pc, GDN_NV, S, 1);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    30x GDN delta+rmsn:   {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                self.dispatchQmm8(&b, lw.out_proj_gdn, base + pl.gdn_norm_out, base + pl.block_out, DIM, GDN_VAL_DIM, 64, S, 0);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    30x GDN out_proj:     {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        // 3. 10x FullAttention
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (!lw.is_full_attn) continue;
                const ac = self.attn_caches[lw.attn_idx];
                self.dispatchQmm8(&b, lw.q_proj, base + pl.mixed, base + pl.attn_qg, ATTN_QG_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.k_proj, base + pl.mixed, base + pl.attn_k, ATTN_KV_DIM, DIM, 64, S, 0);
                self.dispatchQmm8(&b, lw.v_proj, base + pl.mixed, base + pl.attn_v, ATTN_KV_DIM, DIM, 64, S, 0);
                b.barrier();
                self.dispatchAttnQkRope(&b, ac, base + pl.attn_qg, base + pl.attn_k, base + pl.attn_v, lw.q_norm, lw.k_norm, base + pl.attn_q, 0, S);
                b.barrier();
                if (self.pipes.attn_flash != null) {
                    self.dispatchAttnFlash(&b, ac, base + pl.attn_q, base + pl.attn_qg, base + pl.attn_out, 0, S);
                } else {
                    self.dispatchAttnSdpa(&b, ac, base + pl.attn_q, base + pl.attn_qg, base + pl.attn_out, base + pl.attn_split, 0, S);
                }
                b.barrier();
                self.dispatchQmm8(&b, lw.o_proj, base + pl.attn_out, base + pl.block_out, DIM, ATTN_Q_DIM, 64, S, 0);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    10x FullAttention:    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        // 3b. 10x AttnFlash long-ctx probe (pos0=3584, kv=4096, S=512)
        if (self.ctx.info.has_coop_mat and self.max_ctx >= 4096) {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (!lw.is_full_attn) continue;
                const ac = self.attn_caches[lw.attn_idx];
                self.dispatchAttnFlash(&b, ac, base + pl.attn_q, base + pl.attn_qg, base + pl.attn_out, 3584, S);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    10x AttnFlash(4K):    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        // 4. 40x Routed MoE split (router vs gate_up+down) + Shared Expert
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (self.pipes.moe_router_gemm) |rg| {
                    const rg_pc = MoeRouterGemmPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .out_addr = base + pl.router_logits, .dim = DIM, .num_experts = NUM_EXPERTS, .S = S };
                    b.dispatch(rg, &rg_pc, (NUM_EXPERTS + 31) / 32, (S + 63) / 64, 1);
                } else {
                    const rp0 = MoeRouterPush{ .x_addr = base + pl.mixed, .w_addr = lw.router_w, .idx_out_addr = base + pl.router_logits, .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
                    b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, S, 1);
                }
                b.barrier();
                const rp1 = MoeRouterPush{ .x_addr = base + pl.router_logits, .w_addr = 0, .idx_out_addr = base + pl.top8_idx, .w_out_addr = base + pl.top8_w, .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
                b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    40x MoE router:       {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
        {
            const total_pairs = S * TOP_K;
            const max_tiles = @min(total_pairs, NUM_EXPERTS + (total_pairs + 15) / 16);
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (self.pipes.moe_gate_up_gemm != null) {
                    const grp_pc = MoeGroupPush{ .idx_addr = base + pl.top8_idx, .tile_expert_addr = base + pl.moe_tile_expert, .tile_count_addr = base + pl.moe_tile_count, .tile_sk_addr = base + pl.moe_tile_sk, .num_tiles_addr = base + pl.moe_num_tiles, .total_pairs = total_pairs, .max_tiles = max_tiles };
                    b.dispatch(self.pipes.moe_group, &grp_pc, 1, 1, 1);
                    b.barrierIndirect();
                    const gu_b = MoeGateUpBatchedPush{ .x_addr = base + pl.mixed, .gw_addr = lw.sw_gate.w, .gs_addr = lw.sw_gate.s, .gb_addr = lw.sw_gate.b, .uw_addr = lw.sw_up.w, .us_addr = lw.sw_up.s, .ub_addr = lw.sw_up.b, .tile_expert_addr = base + pl.moe_tile_expert, .tile_count_addr = base + pl.moe_tile_count, .tile_sk_addr = base + pl.moe_tile_sk, .num_tiles_addr = base + pl.moe_num_tiles, .out_addr = base + pl.moe_mid, .H = MOE_INTER, .K = DIM, .cache_slot_addr = self.expSlotAddr(l), .cache_pool_addr = self.expPoolAddr(l) };
                    self.pipes.dispatchExperts(&b, true, &gu_b, ps, pl.moe_num_tiles);
                } else {
                    const gu_pc = MoeGateUpPush{ .x_addr = base + pl.mixed, .gw_addr = lw.sw_gate.w, .gs_addr = lw.sw_gate.s, .gb_addr = lw.sw_gate.b, .uw_addr = lw.sw_up.w, .us_addr = lw.sw_up.s, .ub_addr = lw.sw_up.b, .idx_addr = base + pl.top8_idx, .out_addr = base + pl.moe_mid, .H = MOE_INTER, .K = DIM, .top_k = TOP_K, .group_size = 64, .cache_slot_addr = self.expSlotAddr(l), .cache_pool_addr = self.expPoolAddr(l) };
                    b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
                }
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    40x MoE grp+gate_up:  {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});

            const t1 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (self.pipes.moe_down_gemm != null) {
                    const dn_b = MoeDownBatchedPush{ .mid_addr = base + pl.moe_mid, .w_addr = lw.sw_down.w, .s_addr = lw.sw_down.s, .b_addr = lw.sw_down.b, .tile_expert_addr = base + pl.moe_tile_expert, .tile_count_addr = base + pl.moe_tile_count, .tile_sk_addr = base + pl.moe_tile_sk, .num_tiles_addr = base + pl.moe_num_tiles, .out_addr = base + pl.moe_down_tmp, .M = DIM, .K = MOE_INTER, .cache_slot_addr = self.expSlotAddr(l), .cache_pool_addr = self.expPoolAddr(l) };
                    self.pipes.dispatchExperts(&b, false, &dn_b, ps, pl.moe_num_tiles);
                } else {
                    const dn0 = MoeDownCombinePush{ .mid_addr = base + pl.moe_mid, .w_addr = lw.sw_down.w, .s_addr = lw.sw_down.s, .b_addr = lw.sw_down.b, .idx_addr = base + pl.top8_idx, .out_addr = base + pl.moe_down_tmp, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 0 };
                    b.dispatch(self.pipes.moe_down_combine, &dn0, DIM / 4, TOP_K, S);
                }
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    40x MoE down_gemm:    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t1)) / 1e6});
        }
        {
            const t0 = nowNs();
            try b.begin();
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                self.dispatchQmm8(&b, lw.sh_gate, base + pl.mixed, base + pl.sh_gate_out, SHARED_INTER, DIM, 128, S, 0);
                self.dispatchQmm8(&b, lw.sh_up, base + pl.mixed, base + pl.sh_up_out, SHARED_INTER, DIM, 128, S, 0);
                b.barrier();
                const sm_pc = SiluMulPush{ .gate_addr = base + pl.sh_gate_out, .up_addr = base + pl.sh_up_out, .out_addr = base + pl.sh_mid, .N = S * SHARED_INTER };
                b.dispatch(self.pipes.silu_mul, &sm_pc, (S * SHARED_INTER + 255) / 256, 1, 1);
                b.barrier();
                self.dispatchQmm8(&b, lw.sh_down, base + pl.sh_mid, base + pl.sh_out, DIM, SHARED_INTER, 128, S, 0);
                b.barrier();
            }
            try b.submitAndWait();
            std.debug.print("    40x GPU SharedExp:    {d:7.2} ms\n", .{@as(f64, @floatFromInt(nowNs() - t0)) / 1e6});
        }
    }

    pub fn profileVerify(self: *Qwen4Model) !void {
        const nowNs = struct {
            fn f() u64 {
                var ts: c_posix.struct_timespec = undefined;
                _ = c_posix.clock_gettime(c_posix.CLOCK_MONOTONIC, &ts);
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
        }.f;

        const seq = [_]u32{ 248045, 872, 198, 9707, 11, 1879, 0, 248046, 198, 248045, 77091, 198, 100, 200, 300, 400 };
        const iters: usize = 6;
        for ([_]u32{ 1, 2, 3, 4, 8, 16 }) |bs| {
            self.resetCache();
            _ = try self.stepBatch(seq[0..bs], true, false, bs > 1);
            if (bs > 1) try self.commitSpec(0, bs, bs);

            const t0 = nowNs();
            for (0..iters) |_| {
                self.pos = 16;
                _ = try self.stepBatch(seq[0..bs], true, false, bs > 1);
                if (bs > 1) try self.commitSpec(16, bs, @min(bs, 6));
            }
            const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [prof] Qwen4-35B-A3B full 40-layer S={d:2} (incl commit): {d:6.2} ms ({d:.2} ms/tok)\n", .{
                bs,
                ms,
                ms / @as(f64, @floatFromInt(bs)),
            });
        }

        // Fine-grained per-component breakdown at S=1, S=2, S=3, and S=8!
        for ([_]u32{ 1, 2, 3, 8 }) |S| {
            std.debug.print("  [prof] Component breakdown (S={d}):\n", .{S});
            // 1. 81x HC mix + 40x HC inject
            {
                var b = self.ctx.batch();
                const t0 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    for (0..NUM_LAYERS) |l| {
                        self.recordHcMix(&b, self.layers[l].attn_hc, S);
                        self.recordHcMix(&b, self.layers[l].mlp_hc, S);
                    }
                    self.recordHcMix(&b, self.final_mixer, S);
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("    81x HyperConnection:  {d:6.2} ms\n", .{ms});
            }
            // 2. 30x GDN
            {
                var b = self.ctx.batch();
                const t0 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    for (0..NUM_LAYERS) |l| {
                        const lw = self.layers[l];
                        if (lw.is_full_attn) continue;
                        const gc = self.gdn_caches[lw.gdn_idx];
                        self.dispatchQmm8(&b, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), GDN_CONV_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), GDN_VAL_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), GDN_NV, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), GDN_NV, DIM, 64, S, 0);
                        b.barrier();
                        const cv_pc = GdnConvPush{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = gc.conv_addr, .w_addr = lw.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .hist_addr = 0, .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 2 };
                        b.dispatch(self.pipes.gdn_conv, &cv_pc, 64, 1, 1);
                        b.barrier();
                        const cur_st = self.gdnStateAddr(gc);
                        const fuse_gdn_norm = self.ctx.info.is_discrete;
                        const dl_pc = GdnDeltaPush{
                            .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu),
                            .a_addr = self.dAddr(self.sl.gdn_a),
                            .b_addr = self.dAddr(self.sl.gdn_b),
                            .A_log_addr = lw.gdn_A_log,
                            .dt_bias_addr = lw.gdn_dt_bias,
                            .state_addr = cur_st,
                            .state_out_addr = cur_st,
                            .y_addr = self.dAddr(self.sl.gdn_y),
                            .z_addr = self.dAddr(self.sl.gdn_z),
                            .norm_w_addr = lw.gdn_norm_w,
                            .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                            .sync_addr = self.dAddr(self.sl.gdn_sync),
                            .S = S,
                            .flags = if (fuse_gdn_norm) 7 else 3,
                            .eps = RMS_EPS,
                        };
                        b.dispatch(self.pipes.gdn_delta_alu orelse self.pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
                        b.barrier();
                        if (!fuse_gdn_norm) {
                            const rm_pc = RmsNormGatedPush{
                                .x_addr = self.dAddr(self.sl.gdn_y),
                                .z_addr = self.dAddr(self.sl.gdn_z),
                                .w_addr = lw.gdn_norm_w,
                                .out_addr = self.dAddr(self.sl.gdn_norm_out),
                                .eps = RMS_EPS,
                            };
                            b.dispatch(self.pipes.rmsnorm_gated, &rm_pc, GDN_NV, S, 1);
                            b.barrier();
                        }
                        self.dispatchQmm8Extra(&b, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
                        b.barrier();
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("    30x GatedDeltaNet:    {d:6.2} ms\n", .{ms});
            }
            // 3. 10x FullAttention
            {
                var b = self.ctx.batch();
                const t0 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    for (0..NUM_LAYERS) |l| {
                        const lw = self.layers[l];
                        if (!lw.is_full_attn) continue;
                        const ac = self.attn_caches[lw.attn_idx];
                        self.dispatchQmm8(&b, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), ATTN_QG_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), ATTN_KV_DIM, DIM, 64, S, 0);
                        self.dispatchQmm8(&b, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), ATTN_KV_DIM, DIM, 64, S, 0);
                        b.barrier();
                        self.dispatchAttnQkRope(&b, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 16, S);
                        b.barrier();
                        self.dispatchAttnSdpa(&b, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), self.dAddr(self.sl.attn_split), 16, S);
                        b.barrier();
                        self.dispatchQmm8(&b, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.block_out), DIM, ATTN_Q_DIM, 64, S, 0);
                        b.barrier();
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("    10x FullAttention:    {d:6.2} ms\n", .{ms});
            }
            // 4. 40x MoE + Shared Expert
            {
                var b = self.ctx.batch();
                const t0 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    for (0..NUM_LAYERS) |l| {
                        const lw = self.layers[l];
                        const pair_r = (S >= 2 and (S & 1) == 0);
                        const rp0 = MoeRouterPush{ .x_addr = self.dAddr(self.sl.mixed), .w_addr = lw.router_w, .idx_out_addr = self.dAddr(self.sl.router_logits), .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = if (S == 3) 3 else if (pair_r) 2 else 0 };
                        b.dispatch(self.pipes.moe_router, &rp0, NUM_EXPERTS / 4, if (S == 3) 1 else if (pair_r) (S / 2) else S, 1);
                        const sh_gu = ShGateUpPush{ .x_addr = self.dAddr(self.sl.mixed), .gw_addr = lw.sh_gate.w, .gs_addr = lw.sh_gate.s, .gb_addr = lw.sh_gate.b, .uw_addr = lw.sh_up.w, .us_addr = lw.sh_up.s, .ub_addr = lw.sh_up.b, .out_addr = self.dAddr(self.sl.sh_mid), .H = SHARED_INTER, .K = DIM };
                        if (S >= 2 and (S & 1) == 0) {
                            b.dispatch(self.pipes.sh_gate_up_s2, &sh_gu, SHARED_INTER / 4, S / 2, 1);
                        } else if (S == 3) {
                            b.dispatch(self.pipes.sh_gate_up_s3, &sh_gu, SHARED_INTER / 4, 1, 1);
                        } else {
                            b.dispatch(self.pipes.sh_gate_up, &sh_gu, SHARED_INTER / 4, S, 1);
                        }
                        self.dispatchQmm8(&b, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 1, DIM, 64, S, 0);
                        b.barrier();
                        const rp1 = MoeRouterPush{ .x_addr = self.dAddr(self.sl.router_logits), .w_addr = 0, .idx_out_addr = self.dAddr(self.sl.top8_idx), .w_out_addr = self.dAddr(self.sl.top8_w), .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
                        b.dispatch(self.pipes.moe_router, &rp1, (S + 3) / 4, 1, 1);
                        self.dispatchQmm8(&b, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), DIM, SHARED_INTER, 128, S, 0);
                        b.barrier();
                        if (self.pipes.gdn_chunk_xmx != null and S >= 8 and self.pipes.moe_gate_up_gemm != null and self.pipes.moe_down_gemm != null) {
                            const d_buf = self.vram_scratch orelse self.scratch;
                            self.recordRoutedMoe(&b, l, lw, d_buf, self.sl, S, false);
                            b.barrier();
                            const dn1 = MoeDownCombinePush{ .mid_addr = self.dAddr(self.sl.moe_down_tmp), .w_addr = self.dAddr(self.sl.sh_out), .s_addr = self.dAddr(self.sl.sh_egate), .b_addr = self.dAddr(self.sl.hc_inject), .idx_addr = self.dAddr(self.sl.top8_w), .out_addr = self.dAddr(self.sl.hyper), .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 1 };
                            b.dispatch(self.pipes.moe_down_combine, &dn1, DIM / 128, S, 1);
                            b.barrier();
                        } else {
                            const gu_pc = MoeGateUpPush{ .x_addr = self.dAddr(self.sl.mixed), .gw_addr = lw.sw_gate.w, .gs_addr = lw.sw_gate.s, .gb_addr = lw.sw_gate.b, .uw_addr = lw.sw_up.w, .us_addr = lw.sw_up.s, .ub_addr = lw.sw_up.b, .idx_addr = self.dAddr(self.sl.top8_idx), .out_addr = self.dAddr(self.sl.moe_mid), .H = MOE_INTER, .K = DIM, .top_k = TOP_K, .group_size = 64, .cache_slot_addr = self.expSlotAddr(l), .cache_pool_addr = self.expPoolAddr(l) };
                            if ((self.pipes.gdn_chunk_xmx != null and S >= 2 and S <= 7) or (self.pipes.use_alu_gemm and S >= 2 and S <= 8)) {
                                b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 8, S * TOP_K, 1);
                            } else if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                                b.dispatch(self.pipes.moe_gate_up_s2, &gu_pc, MOE_INTER / 4, S * TOP_K, 1);
                            } else {
                                b.dispatch(self.pipes.moe_gate_up, &gu_pc, if (self.pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
                            }
                            b.barrier();
                            const dnf = MoeDownFusedPush{ .mid_addr = self.dAddr(self.sl.moe_mid), .w_addr = lw.sw_down.w, .s_addr = lw.sw_down.s, .b_addr = lw.sw_down.b, .idx_addr = self.dAddr(self.sl.top8_idx), .rw_addr = self.dAddr(self.sl.top8_w), .sh_out_addr = self.dAddr(self.sl.sh_out), .sh_egate_addr = self.dAddr(self.sl.sh_egate), .hc_inject_addr = self.dAddr(self.sl.hc_inject), .hyper_addr = self.dAddr(self.sl.hyper), .M = DIM, .K = MOE_INTER, .S = S, .cache_slot_addr = self.expSlotAddr(l), .cache_pool_addr = self.expPoolAddr(l) };
                            if (self.ctx.info.is_discrete and S >= 2 and S <= 8) {
                                b.dispatch(self.pipes.moe_down_fused_s2, &dnf, DIM / 4, 1, 1);
                            } else {
                                const dn_wgx: u32 = if (self.pipes.use_simd16) (DIM / 8) else (DIM / 4);
                                b.dispatch(self.pipes.moe_down_fused, &dnf, dn_wgx, S, 1);
                            }
                            b.barrier();
                        }
                    }
                    try b.submitAndWait();
                }
                const ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("    40x MoE + Shared:     {d:6.2} ms\n", .{ms});
            }
            // 5. LM Head (affine6) vs Argmax (split!)
            {
                var b = self.ctx.batch();
                const t0 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    const lm_pc = QmmAffine6Push{ .x_addr = self.dAddr(self.sl.mixed), .w_addr = self.lm_head.w, .s_addr = self.lm_head.s, .b_addr = self.lm_head.b, .y_addr = self.dAddr(self.sl.logits_bf16), .M = VOCAB, .K = DIM, .group_size = 64, .S = S };
                    if (S == 1) {
                        b.dispatch(self.pipes.qmm_affine6_s12, &lm_pc, (VOCAB + 3) / 4, 1, 1);
                    } else if (S == 2) {
                        b.dispatch(self.pipes.qmm_affine6_s2, &lm_pc, (VOCAB + 3) / 4, 1, 1);
                    } else if (S == 3) {
                        b.dispatch(self.pipes.qmm_affine6_s3, &lm_pc, (VOCAB + 3) / 4, 1, 1);
                    } else {
                        b.dispatch(self.pipes.qmm_affine6, &lm_pc, if (self.pipes.use_alu_gemm) ((VOCAB + 7) / 8) else ((VOCAB + 3) / 4), (S + 7) / 8, 1);
                    }
                    try b.submitAndWait();
                }
                const lm_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

                const t1 = nowNs();
                for (0..iters) |_| {
                    try b.begin();
                    self.recordArgmaxFast(&b, self.dAddr(self.sl.logits_bf16), self.scratch.addr, self.sl, self.sAddr(self.sl.out_tok), self.sAddr(self.sl.out_val), S, false);
                    try b.submitAndWait();
                }
                const am_ms = @as(f64, @floatFromInt(nowNs() - t1)) / 1e6 / @as(f64, @floatFromInt(iters));
                std.debug.print("    1x LM Head (aff6):    {d:6.2} ms | Argmax: {d:6.2} ms\n", .{ lm_ms, am_ms });
            }
        }
    }
};

fn readAllFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fd = c_posix.open(path_z.ptr, c_posix.O_RDONLY);
    if (fd < 0) return error.FileOpenFailed;
    defer _ = c_posix.close(fd);
    var st: c_posix.struct_stat = undefined;
    if (c_posix.fstat(fd, &st) != 0) return error.StatFailed;
    const len: usize = @intCast(st.st_size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < len) {
        const n = c_posix.read(fd, buf.ptr + off, len - off);
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}

/// Self-contained live-GPU verification of Qwen4 pipelines (including Intel Xe3 8x16x16 BF16 XMX
/// prefill shaders) against their scalar reference kernels — requires no model weights on disk.
pub fn runXmxSelfTest(ctx: *const vk_ctx.VkCtx) !void {
    const pipes = try Pipelines.init(ctx);
    defer pipes.deinit(ctx);
    std.debug.print("Qwen4 pipelines compiled OK on {s} (cm16={}, xmx8x16={}, bf16={}, simd16={}, alu_gemm={})\n", .{
        ctx.info.nameSlice(),
        ctx.info.has_coop_mat_16x16,
        ctx.info.has_coop_mat_8x16,
        ctx.info.has_coop_mat_bf16,
        pipes.use_simd16,
        pipes.use_alu_gemm,
    });
    if (pipes.qmm_affine8_gemm == null) {
        std.debug.print("No coopmat GEMM pipeline active; skipping parity tests.\n", .{});
        return;
    }

    const helper = struct {
        fn lcg(state: *u64) f32 {
            state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
            const bits: i32 = @bitCast(@as(u32, @truncate(state.* >> 33)));
            return (@as(f32, @floatFromInt(bits)) / 2147483648.0) * 0.5;
        }
        fn fillBf16(ptr: [*]u16, n: usize, state: *u64, scale: f32) void {
            for (0..n) |i| ptr[i] = f32ToBf16(lcg(state) * scale);
        }
        fn compareBf16(a: [*]const u16, b: [*]const u16, n: usize) struct { max_err: f32, cos: f64 } {
            var max_err: f32 = 0.0;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..n) |i| {
                const va = bf16ToF32(a[i]);
                const vb = bf16ToF32(b[i]);
                const e = @abs(va - vb);
                if (e > max_err) max_err = e;
                dot += @as(f64, va) * @as(f64, vb);
                na += @as(f64, va) * @as(f64, va);
                nb += @as(f64, vb) * @as(f64, vb);
            }
            const denom = @sqrt(na * nb);
            return .{ .max_err = max_err, .cos = if (denom > 0) dot / denom else 1.0 };
        }
        fn compareF32(a: [*]const f32, b: [*]const f32, n: usize) struct { max_err: f32, cos: f64 } {
            var max_err: f32 = 0.0;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..n) |i| {
                const va = a[i];
                const vb = b[i];
                const e = @abs(va - vb);
                if (e > max_err) max_err = e;
                dot += @as(f64, va) * @as(f64, vb);
                na += @as(f64, va) * @as(f64, va);
                nb += @as(f64, vb) * @as(f64, vb);
            }
            const denom = @sqrt(na * nb);
            return .{ .max_err = max_err, .cos = if (denom > 0) dot / denom else 1.0 };
        }
    };

    var rng: u64 = 0x123456789ABCDEF0;
    var b = ctx.batch();

    if (ctx.info.has_apple_frag_rc and pipes.attn_sdpa_g13d != null and pipes.attn_sdpa_q8_g13d != null) {
        const max_ctx: u32 = 4096;
        const pos0: u32 = 3008;
        const num_splits: u32 = 32;
        const sc: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        const q_buf = try ctx.allocBuf(@as(u64, 16) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(q_buf);
        const qg_buf = try ctx.allocBuf(@as(u64, 16) * ATTN_QG_DIM * 2);
        defer ctx.freeBuf(qg_buf);
        const k_bf16 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * 2);
        defer ctx.freeBuf(k_bf16);
        const v_bf16 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * 2);
        defer ctx.freeBuf(v_bf16);
        const k_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD);
        defer ctx.freeBuf(k_q8);
        const v_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD);
        defer ctx.freeBuf(v_q8);
        const k_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * 4);
        defer ctx.freeBuf(k_sc);
        const v_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * 4);
        defer ctx.freeBuf(v_sc);
        const split_buf = try ctx.allocBuf(@as(u64, 16) * ATTN_NH * num_splits * 260 * 4);
        defer ctx.freeBuf(split_buf);
        const out_ref = try ctx.allocBuf(@as(u64, 16) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(out_ref);
        const out_g13d = try ctx.allocBuf(@as(u64, 16) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(out_g13d);
        const pos_buf = try ctx.allocBuf(16);
        defer ctx.freeBuf(pos_buf);
        pos_buf.asSlice(u32)[0] = pos0;

        helper.fillBf16(q_buf.asSlice(u16).ptr, 16 * ATTN_Q_DIM, &rng, 1.0);
        helper.fillBf16(qg_buf.asSlice(u16).ptr, 16 * ATTN_QG_DIM, &rng, 1.0);
        helper.fillBf16(k_bf16.asSlice(u16).ptr, ATTN_NKV * max_ctx * ATTN_HD, &rng, 1.0);
        helper.fillBf16(v_bf16.asSlice(u16).ptr, ATTN_NKV * max_ctx * ATTN_HD, &rng, 1.0);
        for (k_q8.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        for (v_q8.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        for (k_sc.asSlice(f32)) |*s| s.* = 0.008;
        for (v_sc.asSlice(f32)) |*s| s.* = 0.008;

        inline for (.{ @as(u32, 1), @as(u32, 2), @as(u32, 16) }) |S| {
            const p_addr: u64 = if (S == 16) 0 else pos_buf.addr;
            // BF16 ref vs g13d
            var pc_bf = AttnSdpaPush{
                .q_addr = q_buf.addr, .qg_addr = qg_buf.addr,
                .k_cache_addr = k_bf16.addr, .v_cache_addr = v_bf16.addr,
                .out_addr = out_ref.addr, .split_addr = split_buf.addr,
                .pos0 = pos0, .kv_stride = max_ctx * ATTN_HD, .scale = sc,
                .num_splits = num_splits, .phase = 1, ._pad = S, .pos_addr = p_addr,
            };
            try b.begin();
            b.dispatch(pipes.attn_sdpa, &pc_bf, ATTN_NKV, S, num_splits);
            b.barrier();
            pc_bf.phase = 2;
            b.dispatch(pipes.attn_sdpa, &pc_bf, ATTN_NH, S, 1);
            try b.submitAndWait();

            pc_bf.out_addr = out_g13d.addr;
            pc_bf.phase = 1;
            try b.begin();
            b.dispatch(pipes.attn_sdpa_g13d.?, &pc_bf, ATTN_NKV, (S + 1) / 2, num_splits);
            b.barrier();
            pc_bf.phase = 2;
            b.dispatch(pipes.attn_sdpa, &pc_bf, ATTN_NH, S, 1);
            try b.submitAndWait();
            const cmp_bf = helper.compareBf16(out_ref.asSlice(u16).ptr, out_g13d.asSlice(u16).ptr, S * ATTN_Q_DIM);

            // Q8_0 ref vs g13d
            var pc_q8 = AttnSdpaQ8Push{
                .q_addr = q_buf.addr, .qg_addr = qg_buf.addr,
                .k_cache_addr = k_q8.addr, .v_cache_addr = v_q8.addr,
                .k_scale_addr = k_sc.addr, .v_scale_addr = v_sc.addr,
                .out_addr = out_ref.addr, .split_addr = split_buf.addr,
                .pos0 = pos0, .max_ctx = max_ctx, .scale = sc,
                .num_splits = num_splits, .phase = 1, ._pad = S, .pos_addr = p_addr,
            };
            try b.begin();
            b.dispatch(pipes.attn_sdpa_q8, &pc_q8, ATTN_NKV, S, num_splits);
            b.barrier();
            pc_q8.phase = 2;
            b.dispatch(pipes.attn_sdpa_q8, &pc_q8, ATTN_NH, S, 1);
            try b.submitAndWait();

            pc_q8.out_addr = out_g13d.addr;
            pc_q8.phase = 1;
            try b.begin();
            b.dispatch(pipes.attn_sdpa_q8_g13d.?, &pc_q8, ATTN_NKV, (S + 1) / 2, num_splits);
            b.barrier();
            pc_q8.phase = 2;
            b.dispatch(pipes.attn_sdpa_q8, &pc_q8, ATTN_NH, S, 1);
            try b.submitAndWait();
            const cmp_q8 = helper.compareBf16(out_ref.asSlice(u16).ptr, out_g13d.asSlice(u16).ptr, S * ATTN_Q_DIM);

            std.debug.print("  [Apple G13D SDPA S={d}, pos={d}, sp={d}] BF16 cos={d:.6} max_err={d:.5} | Q8 cos={d:.6} max_err={d:.5}\n", .{
                S, pos0, num_splits, cmp_bf.cos, cmp_bf.max_err, cmp_q8.cos, cmp_q8.max_err,
            });
            if (cmp_bf.cos < 0.9999 or cmp_q8.cos < 0.9999) return error.XmxParityFailed;
        }

        // Exact 10-layer 40K ctx microbench (phase 1 only, num_splits=128)
        {
            const b_ctx: u32 = 40960;
            const b_pos: u32 = 40000;
            const b_sp: u32 = 128;
            const bk_bf = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * ATTN_HD * 2);
            defer ctx.freeBuf(bk_bf);
            const bv_bf = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * ATTN_HD * 2);
            defer ctx.freeBuf(bv_bf);
            const bk_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * ATTN_HD);
            defer ctx.freeBuf(bk_q8);
            const bv_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * ATTN_HD);
            defer ctx.freeBuf(bv_q8);
            const bk_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * 4);
            defer ctx.freeBuf(bk_sc);
            const bv_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * b_ctx * 4);
            defer ctx.freeBuf(bv_sc);
            const b_split = try ctx.allocBuf(@as(u64, 2) * ATTN_NH * b_sp * 260 * 4);
            defer ctx.freeBuf(b_split);
            @memset(bk_bf.slice(), 0);
            @memset(bv_bf.slice(), 0);
            @memset(bk_q8.slice(), 0);
            @memset(bv_q8.slice(), 0);
            @memset(bk_sc.slice(), 0);
            @memset(bv_sc.slice(), 0);
            inline for (.{ @as(u32, 1), @as(u32, 2) }) |S| {
                const pc_bf = AttnSdpaPush{
                    .q_addr = q_buf.addr, .qg_addr = qg_buf.addr,
                    .k_cache_addr = bk_bf.addr, .v_cache_addr = bv_bf.addr,
                    .out_addr = out_ref.addr, .split_addr = b_split.addr,
                    .pos0 = b_pos, .kv_stride = b_ctx * ATTN_HD, .scale = sc,
                    .num_splits = b_sp, .phase = 1, ._pad = S, .pos_addr = 0,
                };
                const pc_q8 = AttnSdpaQ8Push{
                    .q_addr = q_buf.addr, .qg_addr = qg_buf.addr,
                    .k_cache_addr = bk_q8.addr, .v_cache_addr = bv_q8.addr,
                    .k_scale_addr = bk_sc.addr, .v_scale_addr = bv_sc.addr,
                    .out_addr = out_ref.addr, .split_addr = b_split.addr,
                    .pos0 = b_pos, .max_ctx = b_ctx, .scale = sc,
                    .num_splits = b_sp, .phase = 1, ._pad = S, .pos_addr = 0,
                };
                const time10 = struct {
                    fn run(cb: *vk_ctx.VkCtx.CmdBatch, pipe: vk_ctx.ComputePipeline, pc: anytype, gx: u32, gy: u32, gz: u32) !f64 {
                        // Warmup
                        try cb.begin();
                        cb.dispatch(pipe, pc, gx, gy, gz);
                        try cb.submitAndWait();
                        var ts0: std.posix.timespec = undefined;
                        var ts1: std.posix.timespec = undefined;
                        _ = std.c.clock_gettime(.MONOTONIC, &ts0);
                        try cb.begin();
                        for (0..10) |_| {
                            cb.dispatch(pipe, pc, gx, gy, gz);
                            cb.barrier();
                        }
                        try cb.submitAndWait();
                        _ = std.c.clock_gettime(.MONOTONIC, &ts1);
                        const ns = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
                        return @as(f64, @floatFromInt(ns)) / 1e6;
                    }
                }.run;
                const bf_sc_ms = try time10(&b, pipes.attn_sdpa, &pc_bf, ATTN_NKV, S, b_sp);
                const bf_g1_ms = try time10(&b, pipes.attn_sdpa_g13d.?, &pc_bf, ATTN_NKV, (S + 1) / 2, b_sp);
                const q8_sc_ms = try time10(&b, pipes.attn_sdpa_q8, &pc_q8, ATTN_NKV, S, b_sp);
                const q8_g1_ms = try time10(&b, pipes.attn_sdpa_q8_g13d.?, &pc_q8, ATTN_NKV, (S + 1) / 2, b_sp);
                std.debug.print("  [10x SDPA 40K S={d} sp=128] BF16: scalar={d:.2} ms vs g13d={d:.2} ms ({d:.2}x) | Q8: scalar={d:.2} ms vs g13d={d:.2} ms ({d:.2}x)\n", .{
                    S, bf_sc_ms, bf_g1_ms, bf_sc_ms / bf_g1_ms, q8_sc_ms, q8_g1_ms, q8_sc_ms / q8_g1_ms,
                });
            }
        }
        return;
    }

    // 1. qmm_affine8_gemm vs qmm_affine8_s8 (S=64, M=256, K=2048, g=64) + S=512 TFLOPS bench
    {
        const S: u32 = 64;
        const M: u32 = 256;
        const K: u32 = 2048;
        const x_buf = try ctx.allocBuf(@as(u64, S) * K * 2);
        defer ctx.freeBuf(x_buf);
        const w_buf = try ctx.allocBuf(@as(u64, M) * K);
        defer ctx.freeBuf(w_buf);
        const s_buf = try ctx.allocBuf(@as(u64, M) * (K / 64) * 2);
        defer ctx.freeBuf(s_buf);
        const b_buf = try ctx.allocBuf(@as(u64, M) * (K / 64) * 2);
        defer ctx.freeBuf(b_buf);
        const y_ref = try ctx.allocBuf(@as(u64, S) * M * 2);
        defer ctx.freeBuf(y_ref);
        const y_xmx = try ctx.allocBuf(@as(u64, S) * M * 2);
        defer ctx.freeBuf(y_xmx);

        helper.fillBf16(x_buf.asSlice(u16).ptr, S * K, &rng, 1.0);
        for (w_buf.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        helper.fillBf16(s_buf.asSlice(u16).ptr, M * (K / 64), &rng, 0.01);
        helper.fillBf16(b_buf.asSlice(u16).ptr, M * (K / 64), &rng, 0.05);

        const pc_ref = QmmAffine8Push{ .x_addr = x_buf.addr, .w_addr = w_buf.addr, .s_addr = s_buf.addr, .b_addr = b_buf.addr, .y_addr = y_ref.addr, .M = M, .K = K, .group_size = 64, .S = S, .out_mode = 0 };
        const pc_xmx = QmmAffine8Push{ .x_addr = x_buf.addr, .w_addr = w_buf.addr, .s_addr = s_buf.addr, .b_addr = b_buf.addr, .y_addr = y_xmx.addr, .M = M, .K = K, .group_size = 64, .S = S, .out_mode = 0 };
        const rpw_s8: u32 = if (pipes.qmm_affine8_s8_simd16) 8 else 4;
        try b.begin();
        b.dispatch(pipes.qmm_affine8_s8, &pc_ref, (M + rpw_s8 - 1) / rpw_s8, (S + 7) / 8, 1);
        b.dispatch(pipes.qmm_affine8_gemm.?, &pc_xmx, (M + 63) / 64, (S + 63) / 64, 1);
        try b.submitAndWait();
        const cmp = helper.compareBf16(y_ref.asSlice(u16).ptr, y_xmx.asSlice(u16).ptr, S * M);
        std.debug.print("  [1/6] qmm_affine8_gemm (S=64, M=256, K=2048):  cos={d:.6} max_err={d:.5}\n", .{ cmp.cos, cmp.max_err });
        if (cmp.cos < 0.9999) return error.XmxParityFailed;
    }

    // 2. qwen4_hc_up_gemm vs qwen4_hc_fuse (S=64, dim=2048)
    {
        const S: u32 = 64;
        const da_buf = try ctx.allocBuf(@as(u64, S) * HC_LOWRANK * 2);
        defer ctx.freeBuf(da_buf);
        const w_buf = try ctx.allocBuf(@as(u64, HC_DIM) * HC_LOWRANK);
        defer ctx.freeBuf(w_buf);
        const s_buf = try ctx.allocBuf(@as(u64, HC_DIM) * 4 * 2);
        defer ctx.freeBuf(s_buf);
        const b_buf = try ctx.allocBuf(@as(u64, HC_DIM) * 4 * 2);
        defer ctx.freeBuf(b_buf);
        const norm_buf = try ctx.allocBuf(@as(u64, S) * HC_DIM * 2);
        defer ctx.freeBuf(norm_buf);
        const y_ref = try ctx.allocBuf(@as(u64, S) * DIM * 2);
        defer ctx.freeBuf(y_ref);
        const y_xmx = try ctx.allocBuf(@as(u64, S) * DIM * 2);
        defer ctx.freeBuf(y_xmx);

        helper.fillBf16(da_buf.asSlice(u16).ptr, S * HC_LOWRANK, &rng, 1.0);
        for (w_buf.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        helper.fillBf16(s_buf.asSlice(u16).ptr, HC_DIM * 4, &rng, 0.01);
        helper.fillBf16(b_buf.asSlice(u16).ptr, HC_DIM * 4, &rng, 0.05);
        helper.fillBf16(norm_buf.asSlice(u16).ptr, S * HC_DIM, &rng, 1.0);

        const pc_ref = HcFusePush{ .a_addr = da_buf.addr, .b_addr = w_buf.addr, .c_addr = s_buf.addr, .d_addr = b_buf.addr, .e_addr = norm_buf.addr, .f_addr = y_ref.addr, .dim = DIM, .lowrank = HC_LOWRANK, .eps = RMS_EPS, .mode = 1 };
        const pc_xmx = HcUpGemmPush{ .down_act_addr = da_buf.addr, .up_w_addr = w_buf.addr, .up_s_addr = s_buf.addr, .up_b_addr = b_buf.addr, .normed_addr = norm_buf.addr, .mixed_addr = y_xmx.addr, .dim = DIM, .S = S, .eps = RMS_EPS };
        try b.begin();
        b.dispatch(pipes.hc_fuse, &pc_ref, (DIM + 3) / 4, S, 1);
        b.dispatch(pipes.hc_up_gemm.?, &pc_xmx, (DIM + 63) / 64, (S + 63) / 64, 1);
        try b.submitAndWait();
        const cmp = helper.compareBf16(y_ref.asSlice(u16).ptr, y_xmx.asSlice(u16).ptr, S * DIM);
        std.debug.print("  [2/6] qwen4_hc_up_gemm (S=64, dim=2048):       cos={d:.6} max_err={d:.5}\n", .{ cmp.cos, cmp.max_err });
        if (cmp.cos < 0.9999) return error.XmxParityFailed;
    }

    // 3. qwen4_moe_router_gemm vs qwen4_moe_router (S=64, E=256, dim=2048)
    if (pipes.moe_router_gemm != null) {
        const S: u32 = 64;
        const x_buf = try ctx.allocBuf(@as(u64, S) * DIM * 2);
        defer ctx.freeBuf(x_buf);
        const w_buf = try ctx.allocBuf(@as(u64, NUM_EXPERTS) * DIM * 2);
        defer ctx.freeBuf(w_buf);
        const y_ref = try ctx.allocBuf(@as(u64, S) * NUM_EXPERTS * 4);
        defer ctx.freeBuf(y_ref);
        const y_xmx = try ctx.allocBuf(@as(u64, S) * NUM_EXPERTS * 4);
        defer ctx.freeBuf(y_xmx);

        helper.fillBf16(x_buf.asSlice(u16).ptr, S * DIM, &rng, 1.0);
        helper.fillBf16(w_buf.asSlice(u16).ptr, NUM_EXPERTS * DIM, &rng, 0.2);

        const pc_ref = MoeRouterPush{ .x_addr = x_buf.addr, .w_addr = w_buf.addr, .idx_out_addr = y_ref.addr, .w_out_addr = 0, .dim = DIM, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 0 };
        const pc_xmx = MoeRouterGemmPush{ .x_addr = x_buf.addr, .w_addr = w_buf.addr, .out_addr = y_xmx.addr, .dim = DIM, .num_experts = NUM_EXPERTS, .S = S };
        try b.begin();
        b.dispatch(pipes.moe_router, &pc_ref, NUM_EXPERTS / 4, S, 1);
        b.dispatch(pipes.moe_router_gemm.?, &pc_xmx, (NUM_EXPERTS + 31) / 32, (S + 63) / 64, 1);
        try b.submitAndWait();
        const cmp = helper.compareF32(y_ref.asSlice(f32).ptr, y_xmx.asSlice(f32).ptr, S * NUM_EXPERTS);
        std.debug.print("  [3/6] qwen4_moe_router_gemm (S=64, E=256):     cos={d:.6} max_err={d:.5}\n", .{ cmp.cos, cmp.max_err });
        if (cmp.cos < 0.99999) return error.XmxParityFailed;
    }

    // 4 & 5. qwen4_moe_gate_up_gemm + qwen4_moe_down_gemm vs scalar moe_gate_up + moe_down_combine (S=64, 16 active experts)
    {
        const S: u32 = 64;
        const E_ALLOC: u32 = 16; // allocate 16 experts and route all tokens into 0..15
        const x_buf = try ctx.allocBuf(@as(u64, S) * DIM * 2);
        defer ctx.freeBuf(x_buf);
        const gw = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 2));
        defer ctx.freeBuf(gw);
        const gs = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 64) * 2);
        defer ctx.freeBuf(gs);
        const gb = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 64) * 2);
        defer ctx.freeBuf(gb);
        const uw = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 2));
        defer ctx.freeBuf(uw);
        const us = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 64) * 2);
        defer ctx.freeBuf(us);
        const ub = try ctx.allocBuf(@as(u64, E_ALLOC) * MOE_INTER * (DIM / 64) * 2);
        defer ctx.freeBuf(ub);
        const dw = try ctx.allocBuf(@as(u64, E_ALLOC) * DIM * (MOE_INTER / 2));
        defer ctx.freeBuf(dw);
        const ds = try ctx.allocBuf(@as(u64, E_ALLOC) * DIM * (MOE_INTER / 64) * 2);
        defer ctx.freeBuf(ds);
        const db = try ctx.allocBuf(@as(u64, E_ALLOC) * DIM * (MOE_INTER / 64) * 2);
        defer ctx.freeBuf(db);

        const idx_buf = try ctx.allocBuf(@as(u64, S) * TOP_K * 4);
        defer ctx.freeBuf(idx_buf);
        const tile_e = try ctx.allocBuf(512 * 4);
        defer ctx.freeBuf(tile_e);
        const tile_c = try ctx.allocBuf(512 * 4);
        defer ctx.freeBuf(tile_c);
        const tile_sk = try ctx.allocBuf(512 * 32 * 4);
        defer ctx.freeBuf(tile_sk);
        const num_tiles = try ctx.allocBuf(3 * 32);
        defer ctx.freeBuf(num_tiles);
        const mid_ref = try ctx.allocBuf(@as(u64, S) * TOP_K * MOE_INTER * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_xmx = try ctx.allocBuf(@as(u64, S) * TOP_K * MOE_INTER * 2);
        defer ctx.freeBuf(mid_xmx);
        const out_ref = try ctx.allocBuf(@as(u64, S) * TOP_K * DIM * 2);
        defer ctx.freeBuf(out_ref);
        const out_xmx = try ctx.allocBuf(@as(u64, S) * TOP_K * DIM * 2);
        defer ctx.freeBuf(out_xmx);

        helper.fillBf16(x_buf.asSlice(u16).ptr, S * DIM, &rng, 0.8);
        for ([_]vk_ctx.GpuBuf{ gw, uw, dw }) |buf| {
            for (buf.slice()) |*byte| {
                rng = rng *% 6364136223846793005 +% 1;
                byte.* = @truncate(rng >> 24);
            }
        }
        for ([_]vk_ctx.GpuBuf{ gs, us }) |buf| helper.fillBf16(buf.asSlice(u16).ptr, E_ALLOC * MOE_INTER * (DIM / 64), &rng, 0.05);
        for ([_]vk_ctx.GpuBuf{ gb, ub }) |buf| helper.fillBf16(buf.asSlice(u16).ptr, E_ALLOC * MOE_INTER * (DIM / 64), &rng, 0.05);
        helper.fillBf16(ds.asSlice(u16).ptr, E_ALLOC * DIM * (MOE_INTER / 64), &rng, 0.05);
        helper.fillBf16(db.asSlice(u16).ptr, E_ALLOC * DIM * (MOE_INTER / 64), &rng, 0.05);
        const idx_s = idx_buf.asSlice(u32);
        for (0..S) |s| {
            for (0..TOP_K) |k| {
                // Exercise full tiles, both tail sizes and experts spanning tiles.
                idx_s[s * TOP_K + k] = @intCast(if (pipes.moe_tails != null and s >= 12) (s + k) % 12 else (s + k) % E_ALLOC);
            }
        }

        const grp_pc = MoeGroupPush{ .idx_addr = idx_buf.addr, .tile_expert_addr = tile_e.addr, .tile_count_addr = tile_c.addr, .tile_sk_addr = tile_sk.addr, .num_tiles_addr = num_tiles.addr, .total_pairs = S * TOP_K, .max_tiles = 256 };
        const gu_ref = MoeGateUpPush{ .x_addr = x_buf.addr, .gw_addr = gw.addr, .gs_addr = gs.addr, .gb_addr = gb.addr, .uw_addr = uw.addr, .us_addr = us.addr, .ub_addr = ub.addr, .idx_addr = idx_buf.addr, .out_addr = mid_ref.addr, .H = MOE_INTER, .K = DIM, .top_k = TOP_K, .group_size = 64 };
        const gu_xmx = MoeGateUpBatchedPush{ .x_addr = x_buf.addr, .gw_addr = gw.addr, .gs_addr = gs.addr, .gb_addr = gb.addr, .uw_addr = uw.addr, .us_addr = us.addr, .ub_addr = ub.addr, .tile_expert_addr = tile_e.addr, .tile_count_addr = tile_c.addr, .tile_sk_addr = tile_sk.addr, .num_tiles_addr = num_tiles.addr, .out_addr = mid_xmx.addr, .H = MOE_INTER, .K = DIM };
        const dn_ref = MoeDownCombinePush{ .mid_addr = mid_ref.addr, .w_addr = dw.addr, .s_addr = ds.addr, .b_addr = db.addr, .idx_addr = idx_buf.addr, .out_addr = out_ref.addr, .M = DIM, .K = MOE_INTER, .top_k = TOP_K, .group_size = 64, .phase = 0 };
        const dn_xmx = MoeDownBatchedPush{ .mid_addr = mid_ref.addr, .w_addr = dw.addr, .s_addr = ds.addr, .b_addr = db.addr, .tile_expert_addr = tile_e.addr, .tile_count_addr = tile_c.addr, .tile_sk_addr = tile_sk.addr, .num_tiles_addr = num_tiles.addr, .out_addr = out_xmx.addr, .M = DIM, .K = MOE_INTER };

        try b.begin();
        b.dispatch(pipes.moe_group, &grp_pc, 1, 1, 1);
        b.barrierIndirect();
        b.dispatch(pipes.moe_gate_up, &gu_ref, if (pipes.use_simd16) (MOE_INTER / 8) else (MOE_INTER / 4), TOP_K, S);
        pipes.dispatchExperts(&b, true, &gu_xmx, num_tiles, 0);
        b.barrier();
        b.dispatch(pipes.moe_down_combine, &dn_ref, DIM / 4, TOP_K, S);
        pipes.dispatchExperts(&b, false, &dn_xmx, num_tiles, 0);
        try b.submitAndWait();

        if (pipes.moe_tails != null) {
            // Validate every routed slot exactly once, including tail reordering.
            const records = num_tiles.asSlice(u32);
            var seen = [_]bool{false} ** (S * TOP_K);
            var base: usize = 0;
            for ([_]u32{ 32, 16, 8 }, 0..) |width, bin| {
                const record = records[bin * 8 ..][0..8];
                const count = record[2];
                if (record[0] != base or count == 0 or count != record[5] or base + count > grp_pc.max_tiles) return error.InvalidExpertTiles;
                for (base..base + count) |tile| {
                    const len = tile_c.asSlice(u32)[tile];
                    if (len == 0 or len > width or (width > 8 and len <= width / 2)) return error.InvalidExpertTiles;
                    for (tile_sk.asSlice(u32)[tile * 32 ..][0..len]) |slot| {
                        if (slot >= seen.len or seen[slot] or idx_s[slot] != tile_e.asSlice(u32)[tile]) return error.InvalidExpertTiles;
                        seen[slot] = true;
                    }
                }
                base += count;
            }
            if (std.mem.indexOfScalar(bool, &seen, false) != null) return error.InvalidExpertTiles;
        }
        const cmp_gu = helper.compareBf16(mid_ref.asSlice(u16).ptr, mid_xmx.asSlice(u16).ptr, S * TOP_K * MOE_INTER);
        const cmp_dn = helper.compareBf16(out_ref.asSlice(u16).ptr, out_xmx.asSlice(u16).ptr, S * TOP_K * DIM);
        std.debug.print("  [4/6] qwen4_moe_gate_up_gemm (S=64, top8):     cos={d:.6} max_err={d:.5}\n", .{ cmp_gu.cos, cmp_gu.max_err });
        std.debug.print("  [5/6] qwen4_moe_down_gemm (S=64, top8):        cos={d:.6} max_err={d:.5}\n", .{ cmp_dn.cos, cmp_dn.max_err });
        if (cmp_gu.cos < 0.9999 or cmp_dn.cos < 0.9999) return error.XmxParityFailed;
    }

    // 6. qwen4_attn_flash_xmx vs qwen4_attn_sdpa (BF16 KV & Q8_0 KV, S=64)
    {
        const S: u32 = 64;
        const max_ctx: u32 = 128;
        const q_buf = try ctx.allocBuf(@as(u64, S) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(q_buf);
        const qg_buf = try ctx.allocBuf(@as(u64, S) * ATTN_QG_DIM * 2);
        defer ctx.freeBuf(qg_buf);
        const k_bf16 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * 2);
        defer ctx.freeBuf(k_bf16);
        const v_bf16 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * 2);
        defer ctx.freeBuf(v_bf16);
        const k_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD);
        defer ctx.freeBuf(k_q8);
        const v_q8 = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * ATTN_HD);
        defer ctx.freeBuf(v_q8);
        const k_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * 4);
        defer ctx.freeBuf(k_sc);
        const v_sc = try ctx.allocBuf(@as(u64, ATTN_NKV) * max_ctx * 4);
        defer ctx.freeBuf(v_sc);
        const out_ref = try ctx.allocBuf(@as(u64, S) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(out_ref);
        const out_xmx = try ctx.allocBuf(@as(u64, S) * ATTN_Q_DIM * 2);
        defer ctx.freeBuf(out_xmx);

        helper.fillBf16(q_buf.asSlice(u16).ptr, S * ATTN_Q_DIM, &rng, 1.0);
        helper.fillBf16(qg_buf.asSlice(u16).ptr, S * ATTN_QG_DIM, &rng, 1.0);
        helper.fillBf16(k_bf16.asSlice(u16).ptr, ATTN_NKV * max_ctx * ATTN_HD, &rng, 1.0);
        helper.fillBf16(v_bf16.asSlice(u16).ptr, ATTN_NKV * max_ctx * ATTN_HD, &rng, 1.0);
        for (k_q8.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        for (v_q8.slice()) |*byte| {
            rng = rng *% 6364136223846793005 +% 1;
            byte.* = @truncate(rng >> 24);
        }
        for (k_sc.asSlice(f32)) |*sc| sc.* = 0.008;
        for (v_sc.asSlice(f32)) |*sc| sc.* = 0.008;

        const sc: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        const sdpa_bf = AttnSdpaPush{ .q_addr = q_buf.addr, .qg_addr = qg_buf.addr, .k_cache_addr = k_bf16.addr, .v_cache_addr = v_bf16.addr, .out_addr = out_ref.addr, .pos0 = 0, .kv_stride = max_ctx * ATTN_HD, .scale = sc };
        const fl_bf = AttnFlashQ8Push{ .q_addr = q_buf.addr, .qg_addr = qg_buf.addr, .k_cache_addr = k_bf16.addr, .v_cache_addr = v_bf16.addr, .k_scale_addr = 0, .v_scale_addr = 0, .out_addr = out_xmx.addr, .pos0 = 0, .max_ctx = max_ctx, .scale = sc, .S = S };
        const fl_gx: u32 = ATTN_NH / 4;
        const fl_gy: u32 = if (pipes.use_alu_gemm) (S + 3) / 4 else (S + 15) / 16;
        try b.begin();
        b.dispatch(pipes.attn_sdpa, &sdpa_bf, ATTN_NH, S, 1);
        b.dispatch(pipes.attn_flash.?, &fl_bf, fl_gx, fl_gy, 1);
        try b.submitAndWait();
        const cmp_bf = helper.compareBf16(out_ref.asSlice(u16).ptr, out_xmx.asSlice(u16).ptr, S * ATTN_Q_DIM);

        const sdpa_q8 = AttnSdpaQ8Push{ .q_addr = q_buf.addr, .qg_addr = qg_buf.addr, .k_cache_addr = k_q8.addr, .v_cache_addr = v_q8.addr, .k_scale_addr = k_sc.addr, .v_scale_addr = v_sc.addr, .out_addr = out_ref.addr, .pos0 = 0, .max_ctx = max_ctx, .scale = sc };
        const fl_q8 = AttnFlashQ8Push{ .q_addr = q_buf.addr, .qg_addr = qg_buf.addr, .k_cache_addr = k_q8.addr, .v_cache_addr = v_q8.addr, .k_scale_addr = k_sc.addr, .v_scale_addr = v_sc.addr, .out_addr = out_xmx.addr, .pos0 = 0, .max_ctx = max_ctx, .scale = sc, .S = S };
        try b.begin();
        b.dispatch(pipes.attn_sdpa_q8, &sdpa_q8, ATTN_NH, S, 1);
        b.dispatch(pipes.attn_flash_q8.?, &fl_q8, fl_gx, fl_gy, 1);
        try b.submitAndWait();
        const cmp_q8 = helper.compareBf16(out_ref.asSlice(u16).ptr, out_xmx.asSlice(u16).ptr, S * ATTN_Q_DIM);
        std.debug.print("  [6/7] qwen4_attn_flash_xmx (BF16 / Q8_0 KV):   cos={d:.6}/{d:.6} max_err={d:.5}/{d:.5}\n", .{ cmp_bf.cos, cmp_q8.cos, cmp_bf.max_err, cmp_q8.max_err });
        if (cmp_bf.cos < 0.9999 or cmp_q8.cos < 0.9999) return error.XmxParityFailed;
    }

    // 7. Chunkwise WY XMX GatedDeltaNet vs sequential qwen4_gdn_delta (S=512, non-zero initial state!)
    if (pipes.gdn_wy_prep_xmx != null and pipes.gdn_chunk_xmx != null) {
        const S: u32 = 512;
        const qkv_buf = try ctx.allocBuf(@as(u64, S) * GDN_CONV_DIM * 2);
        defer ctx.freeBuf(qkv_buf);
        const a_buf = try ctx.allocBuf(@as(u64, S) * GDN_NV * 2);
        defer ctx.freeBuf(a_buf);
        const b_buf = try ctx.allocBuf(@as(u64, S) * GDN_NV * 2);
        defer ctx.freeBuf(b_buf);
        const alog_buf = try ctx.allocBuf(GDN_NV * 2);
        defer ctx.freeBuf(alog_buf);
        const dtb_buf = try ctx.allocBuf(GDN_NV * 2);
        defer ctx.freeBuf(dtb_buf);
        const st_in = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_in);
        const st_ref = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_ref);
        const st_xmx = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_xmx);
        const y_ref = try ctx.allocBuf(@as(u64, S) * GDN_VAL_DIM * 2);
        defer ctx.freeBuf(y_ref);
        const y_xmx = try ctx.allocBuf(@as(u64, S) * GDN_VAL_DIM * 2);
        defer ctx.freeBuf(y_xmx);
        const wy_buf = try ctx.allocBuf(10 * 1024 * 1024);
        defer ctx.freeBuf(wy_buf);

        // Fill realistic L2-normalized Q/K (norm ~1/sqrt(128) for Q, ~1 for K) & V, realistic gates
        helper.fillBf16(qkv_buf.asSlice(u16).ptr, S * GDN_CONV_DIM, &rng, 0.12);
        helper.fillBf16(a_buf.asSlice(u16).ptr, S * GDN_NV, &rng, 0.5);
        helper.fillBf16(b_buf.asSlice(u16).ptr, S * GDN_NV, &rng, 0.5);
        helper.fillBf16(alog_buf.asSlice(u16).ptr, GDN_NV, &rng, 0.5);
        helper.fillBf16(dtb_buf.asSlice(u16).ptr, GDN_NV, &rng, 0.5);
        for (st_in.asSlice(f32)) |*v| v.* = helper.lcg(&rng) * 0.05;

        const dl_pc = GdnDeltaPush{ .qkv_addr = qkv_buf.addr, .a_addr = a_buf.addr, .b_addr = b_buf.addr, .A_log_addr = alog_buf.addr, .dt_bias_addr = dtb_buf.addr, .state_addr = st_in.addr, .state_out_addr = st_ref.addr, .y_addr = y_ref.addr, .S = S, .flags = 3 };
        const wy_pc = GdnWyPrepPush{ .qkv_addr = qkv_buf.addr, .a_addr = a_buf.addr, .b_addr = b_buf.addr, .A_log_addr = alog_buf.addr, .dt_bias_addr = dtb_buf.addr, .wy_addr = wy_buf.addr, .S = S };
        const ck_pc = GdnChunkXmxPush{ .qkv_addr = qkv_buf.addr, .wy_addr = wy_buf.addr, .state_addr = st_in.addr, .state_out_addr = st_xmx.addr, .y_addr = y_xmx.addr, .S = S, .flags = 3 };

        try b.begin();
        b.dispatch(pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1);
        b.dispatch(pipes.gdn_wy_prep_xmx.?, &wy_pc, (S + 31) / 32, GDN_NV, 1);
        b.barrier();
        b.dispatch(pipes.gdn_chunk_xmx.?, &ck_pc, GDN_DV / 32, GDN_NV, 1);
        try b.submitAndWait();

        const cmp_y = helper.compareBf16(y_ref.asSlice(u16).ptr, y_xmx.asSlice(u16).ptr, S * GDN_VAL_DIM);
        const cmp_s = helper.compareF32(st_ref.asSlice(f32).ptr, st_xmx.asSlice(f32).ptr, GDN_NV * GDN_DV * GDN_DK);

        // Quick 1-layer S=512 timing comparison
        const seq_ns = try ctx.dispatchTimed(pipes.gdn_delta, &dl_pc, GDN_DV / 16, GDN_NV, 1, 3);
        const prep_ns = try ctx.dispatchTimed(pipes.gdn_wy_prep_xmx.?, &wy_pc, (S + 31) / 32, GDN_NV, 1, 3);
        const chk_ns = try ctx.dispatchTimed(pipes.gdn_chunk_xmx.?, &ck_pc, GDN_DV / 32, GDN_NV, 1, 3);
        const seq_ms = seq_ns / 3.0 / 1e6;
        const xmx_ms = (prep_ns + chk_ns) / 3.0 / 1e6;
        std.debug.print("  [7/7] qwen4_gdn_chunk_xmx (S=512 Y / state):   cos={d:.6}/{d:.6} | XMX={d:.2} ms (prep={d:.2}+chk={d:.2}) vs seq={d:.2} ms -> {d:.2}x!\n", .{
            cmp_y.cos, cmp_s.cos, xmx_ms, prep_ns / 3.0 / 1e6, chk_ns / 3.0 / 1e6, seq_ms, seq_ms / xmx_ms,
        });
        if (cmp_y.cos < 0.999 or cmp_s.cos < 0.999) return error.XmxParityFailed;
    } else if (pipes.gdn_delta_alu != null) {
        const S: u32 = 512;
        const qkv_buf = try ctx.allocBuf(@as(u64, S) * GDN_CONV_DIM * 2);
        defer ctx.freeBuf(qkv_buf);
        const a_buf = try ctx.allocBuf(@as(u64, S) * GDN_NV * 2);
        defer ctx.freeBuf(a_buf);
        const b_buf = try ctx.allocBuf(@as(u64, S) * GDN_NV * 2);
        defer ctx.freeBuf(b_buf);
        const alog_buf = try ctx.allocBuf(GDN_NV * 2);
        defer ctx.freeBuf(alog_buf);
        const dtb_buf = try ctx.allocBuf(GDN_NV * 2);
        defer ctx.freeBuf(dtb_buf);
        const st_in = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_in);
        const st_ref = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_ref);
        const st_alu = try ctx.allocBuf(@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        defer ctx.freeBuf(st_alu);
        const y_ref = try ctx.allocBuf(@as(u64, S) * GDN_VAL_DIM * 2);
        defer ctx.freeBuf(y_ref);
        const y_alu = try ctx.allocBuf(@as(u64, S) * GDN_VAL_DIM * 2);
        defer ctx.freeBuf(y_alu);

        helper.fillBf16(qkv_buf.asSlice(u16).ptr, S * GDN_CONV_DIM, &rng, 0.12);
        helper.fillBf16(a_buf.asSlice(u16).ptr, S * GDN_NV, &rng, 0.5);
        helper.fillBf16(b_buf.asSlice(u16).ptr, S * GDN_NV, &rng, 0.5);
        helper.fillBf16(alog_buf.asSlice(u16).ptr, GDN_NV, &rng, 0.5);
        helper.fillBf16(dtb_buf.asSlice(u16).ptr, GDN_NV, &rng, 0.5);
        for (st_in.asSlice(f32)) |*v| v.* = helper.lcg(&rng) * 0.05;

        const dl_ref = GdnDeltaPush{ .qkv_addr = qkv_buf.addr, .a_addr = a_buf.addr, .b_addr = b_buf.addr, .A_log_addr = alog_buf.addr, .dt_bias_addr = dtb_buf.addr, .state_addr = st_in.addr, .state_out_addr = st_ref.addr, .y_addr = y_ref.addr, .S = S, .flags = 3 };
        const dl_alu = GdnDeltaPush{ .qkv_addr = qkv_buf.addr, .a_addr = a_buf.addr, .b_addr = b_buf.addr, .A_log_addr = alog_buf.addr, .dt_bias_addr = dtb_buf.addr, .state_addr = st_in.addr, .state_out_addr = st_alu.addr, .y_addr = y_alu.addr, .S = S, .flags = 3 };

        try b.begin();
        b.dispatch(pipes.gdn_delta, &dl_ref, GDN_DV / 16, GDN_NV, 1);
        b.dispatch(pipes.gdn_delta_p, &dl_alu, GDN_DV / 16, GDN_NV, 1);
        try b.submitAndWait();

        const cmp_y = helper.compareBf16(y_ref.asSlice(u16).ptr, y_alu.asSlice(u16).ptr, S * GDN_VAL_DIM);
        const cmp_s = helper.compareF32(st_ref.asSlice(f32).ptr, st_alu.asSlice(f32).ptr, GDN_NV * GDN_DV * GDN_DK);
        const seq_ns = try ctx.dispatchTimed(pipes.gdn_delta, &dl_ref, GDN_DV / 16, GDN_NV, 1, 3);
        const alu_ns = try ctx.dispatchTimed(pipes.gdn_delta_p, &dl_alu, GDN_DV / 16, GDN_NV, 1, 3);
        const seq_ms = seq_ns / 3.0 / 1e6;
        const alu_ms = alu_ns / 3.0 / 1e6;
        std.debug.print("  [7/7] qwen4_gdn_delta_alu (S=512 Y / state):   cos={d:.6}/{d:.6} | ALU={d:.2} ms vs seq={d:.2} ms -> {d:.2}x!\n", .{
            cmp_y.cos, cmp_s.cos, alu_ms, seq_ms, seq_ms / alu_ms,
        });
        if (cmp_y.cos < 0.9999 or cmp_s.cos < 0.9999) return error.XmxParityFailed;
    }

    // 7. S=512 GEMM throughput comparison: qmm_affine8_gemm (XMX) vs qmm_affine8_s8 (scalar) on M=4096, K=2048
    {
        const S: u32 = 512;
        const M: u32 = 4096;
        const K: u32 = 2048;
        const x_buf = try ctx.allocBuf(@as(u64, S) * K * 2);
        defer ctx.freeBuf(x_buf);
        const w_buf = try ctx.allocBuf(@as(u64, M) * K);
        defer ctx.freeBuf(w_buf);
        const s_buf = try ctx.allocBuf(@as(u64, M) * (K / 64) * 2);
        defer ctx.freeBuf(s_buf);
        const b_buf = try ctx.allocBuf(@as(u64, M) * (K / 64) * 2);
        defer ctx.freeBuf(b_buf);
        const y_buf = try ctx.allocBuf(@as(u64, S) * M * 2);
        defer ctx.freeBuf(y_buf);
        @memset(x_buf.slice(), 0);
        @memset(w_buf.slice(), 0);
        @memset(s_buf.slice(), 0);
        @memset(b_buf.slice(), 0);

        const pc = QmmAffine8Push{ .x_addr = x_buf.addr, .w_addr = w_buf.addr, .s_addr = s_buf.addr, .b_addr = b_buf.addr, .y_addr = y_buf.addr, .M = M, .K = K, .group_size = 64, .S = S, .out_mode = 0 };
        const flops: f64 = 2.0 * @as(f64, S) * @as(f64, M) * @as(f64, K);
        // Warmup
        _ = try ctx.dispatchTimed(pipes.qmm_affine8_gemm.?, &pc, (M + 63) / 64, (S + 63) / 64, 1, 2);
        const xmx_ns = try ctx.dispatchTimed(pipes.qmm_affine8_gemm.?, &pc, (M + 63) / 64, (S + 63) / 64, 1, 5);
        const rpw_s8: u32 = if (pipes.qmm_affine8_s8_simd16) 8 else 4;
        const s8_ns = try ctx.dispatchTimed(pipes.qmm_affine8_s8, &pc, (M + rpw_s8 - 1) / rpw_s8, (S + 7) / 8, 1, 2);
        const xmx_ms = xmx_ns / 5.0 / 1e6;
        const s8_ms = s8_ns / 2.0 / 1e6;
        std.debug.print("  [bench] S=512 M=4096 K=2048 affine8: XMX={d:.2} ms ({d:.2} TFLOPS) vs S8={d:.2} ms ({d:.2} TFLOPS) -> {d:.2}x speedup!\n", .{
            xmx_ms,
            flops / (xmx_ms * 1e9),
            s8_ms,
            flops / (s8_ms * 1e9),
            s8_ms / xmx_ms,
        });
    }
}

test "elastic hot cache hysteresis shrinks immediately and respects grow cooldown and caps" {
    const MiB: u64 = 1024 * 1024;
    const low: u64 = 768 * MiB;
    const high: u64 = 1280 * MiB;
    const slab: u64 = HotExpertCache.ELASTIC_SLAB_BYTES;
    const cd: u64 = HotExpertCache.GROW_COOLDOWN_NS;

    // Below low watermark with slabs -> shrink immediately even inside cooldown
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.shrink,
        HotExpertCache.decideElasticAction(600 * MiB, low, high, 3, 456, 3 * slab, null, slab, 1 * std.time.ns_per_s, 1 * std.time.ns_per_s, cd),
    );
    // Below low watermark with 0 slabs -> none (cannot shrink below 0)
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.none,
        HotExpertCache.decideElasticAction(200 * MiB, low, high, 0, 0, 0, null, slab, 5 * std.time.ns_per_s, 0, cd),
    );
    // Inside deadband [low, high) -> none (no oscillation)
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.none,
        HotExpertCache.decideElasticAction(1000 * MiB, low, high, 3, 456, 3 * slab, null, slab, 20 * std.time.ns_per_s, 1 * std.time.ns_per_s, cd),
    );
    // Above high watermark inside cooldown -> none
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.none,
        HotExpertCache.decideElasticAction(1600 * MiB, low, high, 3, 456, 3 * slab, null, slab, 8 * std.time.ns_per_s, 2 * std.time.ns_per_s, cd),
    );
    // Above high watermark after cooldown -> grow
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.grow,
        HotExpertCache.decideElasticAction(1600 * MiB, low, high, 3, 456, 3 * slab, null, slab, 15 * std.time.ns_per_s, 2 * std.time.ns_per_s, cd),
    );
    // Above high watermark from 0 slabs (startup under heavy load -> later freed) -> grow
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.grow,
        HotExpertCache.decideElasticAction(1600 * MiB, low, high, 0, 0, 0, null, slab, 15 * std.time.ns_per_s, 0, cd),
    );
    // Explicit max_vram cap blocks further growth
    try std.testing.expectEqual(
        HotExpertCache.ElasticAction.none,
        HotExpertCache.decideElasticAction(2000 * MiB, low, high, 3, 456, 3 * slab, 3 * slab + 64 * MiB, slab, 30 * std.time.ns_per_s, 0, cd),
    );
}

test "ArgmaxPush matches inkling_argmax_softcap.comp 72-byte ABI" {
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(ArgmaxPush));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(ArgmaxPush, "logits_bf16"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(ArgmaxPush, "logits_f32"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(ArgmaxPush, "out_tok_addr"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(ArgmaxPush, "out_val_addr"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(ArgmaxPush, "cand_ids_addr"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(ArgmaxPush, "cand_vals_addr"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(ArgmaxPush, "cand_cnt_addr"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(ArgmaxPush, "vocab_size"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(ArgmaxPush, "softcap"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(ArgmaxPush, "cand_window"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(ArgmaxPush, "cand_cap"));

    const pc: ArgmaxPush = .{
        .logits_bf16 = 0x1000,
        .logits_f32 = 0x2000,
        .out_tok_addr = 0x3000,
        .out_val_addr = 0x4000,
        .vocab_size = 248320,
        .softcap = 0.0,
    };
    try std.testing.expectEqual(@as(u64, 0), pc.cand_ids_addr);
    try std.testing.expectEqual(@as(u64, 0), pc.cand_vals_addr);
    try std.testing.expectEqual(@as(u64, 0), pc.cand_cnt_addr);
    try std.testing.expectEqual(@as(f32, 0.0), pc.cand_window);
    try std.testing.expectEqual(@as(u32, 0), pc.cand_cap);
}
