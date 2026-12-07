const std = @import("std");
const vk_ctx = @import("../backend/vk_ctx.zig");
const safetensors = @import("../safetensors.zig");
const qwen4 = @import("qwen4.zig");
const c_madv = @cImport({
    @cInclude("sys/mman.h");
});

const spv_bf16_gemm_s8 align(4) = @embedFile("spv_bf16_gemm_s8").*;
const spv_rms_norm align(4) = @embedFile("spv_rms_norm").*;
const spv_silu_mul_bf16 align(4) = @embedFile("spv_silu_mul_bf16").*;
const spv_dflash2_conv align(4) = @embedFile("spv_dflash2_conv").*;
const spv_dflash2_rope_kv align(4) = @embedFile("spv_dflash2_rope_kv").*;
const spv_dflash2_sdpa align(4) = @embedFile("spv_dflash2_sdpa").*;
const spv_dflash2_topk16 align(4) = @embedFile("spv_dflash2_topk16").*;

pub const NUM_LAYERS: usize = 5;
pub const DIM: u32 = 2048;
pub const INTER: u32 = 6144;
pub const NH: u32 = 16;
pub const NKV: u32 = 2;
pub const HD: u32 = 128;
pub const BLOCK_SIZE: u32 = 8;
pub const N_DRAFT: usize = 7;
pub const MASK_TOKEN_ID: u32 = 248077;
pub const WINDOW: u32 = 2048;
pub const ROPE_THETA: f32 = 10000000.0;
pub const RMS_EPS: f32 = 1e-6;
pub const NUM_TAPS: u32 = 5;
pub const TAP_DIM: u32 = NUM_TAPS * DIM; // 10240
pub const CONV_GROUPS: u32 = 128; // DIM / 16
pub const CONV_PROJ_DIM: u32 = 512; // 2 * 2 * 128
pub const SEL_RANK: u32 = 256;
pub const SEL_TOP_K: usize = 16;
pub const MAX_TAP_S: u32 = 512;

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

const RmsNormPush = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32,
    flags: u32,
};

const SiluMulPush = extern struct {
    gate_addr: u64,
    up_addr: u64,
    out_addr: u64,
    N: u32,
};

const Dflash2ConvPush = extern struct {
    x_addr: u64,
    dyn_addr: u64,
    base_addr: u64,
    res_addr: u64,
    out_addr: u64,
    dim: u32,
    n_groups: u32,
    side: u32,
    _pad: u32 = 0,
};

const Dflash2RopeKvPush = extern struct {
    q_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_out_addr: u64,
    v_out_addr: u64,
    pos0: u32,
    kv_stride: u32,
    nh: u32,
    nkv: u32,
    rope_theta: f32,
    eps: f32,
    mode: u32,
    _pad: u32 = 0,
};

const Dflash2SdpaPush = extern struct {
    q_addr: u64,
    ctx_k_addr: u64,
    ctx_v_addr: u64,
    blk_k_addr: u64,
    blk_v_addr: u64,
    out_addr: u64,
    ctx_len: u32,
    ctx_kv_stride: u32,
    S: u32,
    nh: u32,
    nkv: u32,
    window: u32,
    scale: f32,
    _pad: u32 = 0,
};

const Dflash2Topk16Push = extern struct {
    logits_addr: u64,
    in_ids_addr: u64,
    in_vals_addr: u64,
    out_ids_addr: u64,
    out_vals_addr: u64,
    vocab: u32,
    phase: u32,
};

const LayerWeights = struct {
    input_ln: u64,
    attn_conv_base: u64,
    attn_conv_proj: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    q_norm: u64,
    k_norm: u64,
    post_attn_ln: u64,
    mlp_conv_base: u64,
    mlp_conv_proj: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
};

const KvEntry = struct {
    k_addr: u64,
    v_addr: u64,
    kv_stride: u32,
};

const ScratchLayout = struct {
    tap_buf: u64, // bf16 [MAX_TAP_S, 10240]
    ctx_h: u64, // bf16 [MAX_TAP_S, 2048]
    ctx_h_norm: u64, // bf16 [MAX_TAP_S, 2048]
    ctx_k: u64, // bf16 [MAX_TAP_S, 256]
    ctx_v: u64, // bf16 [MAX_TAP_S, 256]

    tok_ids: u64, // u32 [8]
    hidden_a: u64, // bf16 [8, 2048]
    hidden_b: u64, // bf16 [8, 2048]
    normed: u64, // bf16 [8, 2048]
    conv_out: u64, // bf16 [8, 2048]
    dyn_buf: u64, // bf16 [8, 512]
    q_raw: u64, // bf16 [8, 2048]
    k_raw: u64, // bf16 [8, 256]
    v_raw: u64, // bf16 [8, 256]
    q_rot: u64, // bf16 [8, 2048]
    blk_k: u64, // bf16 [2, 8, 128]
    blk_v: u64, // bf16 [2, 8, 128]
    sdpa_out: u64, // bf16 [8, 2048]
    o_out: u64, // bf16 [8, 2048]
    gate_out: u64, // bf16 [8, 6144]
    up_out: u64, // bf16 [8, 6144]
    mlp_mid: u64, // bf16 [8, 6144]

    logits_bf16: u64, // bf16 [7, VOCAB]
    part_ids: u64, // u32 [7, 2048]
    part_vals: u64, // f32 [7, 2048]
    top_ids: u64, // u32 [7, 16]
    top_vals: u64, // f32 [7, 16]
    sel_gate: u64, // f32 [7, 256]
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
        l.tap_buf = alloc(&off, @as(u64, MAX_TAP_S) * TAP_DIM * 2);
        l.ctx_h = alloc(&off, @as(u64, MAX_TAP_S) * DIM * 2);
        l.ctx_h_norm = alloc(&off, @as(u64, MAX_TAP_S) * DIM * 2);
        l.ctx_k = alloc(&off, NUM_LAYERS * @as(u64, MAX_TAP_S) * NKV * HD * 2);
        l.ctx_v = alloc(&off, NUM_LAYERS * @as(u64, MAX_TAP_S) * NKV * HD * 2);

        l.tok_ids = alloc(&off, BLOCK_SIZE * 4);
        l.hidden_a = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.hidden_b = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.normed = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.conv_out = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.dyn_buf = alloc(&off, BLOCK_SIZE * CONV_PROJ_DIM * 2);
        l.q_raw = alloc(&off, BLOCK_SIZE * NH * HD * 2);
        l.k_raw = alloc(&off, BLOCK_SIZE * NKV * HD * 2);
        l.v_raw = alloc(&off, BLOCK_SIZE * NKV * HD * 2);
        l.q_rot = alloc(&off, BLOCK_SIZE * NH * HD * 2);
        l.blk_k = alloc(&off, NKV * BLOCK_SIZE * HD * 2);
        l.blk_v = alloc(&off, NKV * BLOCK_SIZE * HD * 2);
        l.sdpa_out = alloc(&off, BLOCK_SIZE * NH * HD * 2);
        l.o_out = alloc(&off, BLOCK_SIZE * DIM * 2);
        l.gate_out = alloc(&off, BLOCK_SIZE * INTER * 2);
        l.up_out = alloc(&off, BLOCK_SIZE * INTER * 2);
        l.mlp_mid = alloc(&off, BLOCK_SIZE * INTER * 2);

        l.logits_bf16 = alloc(&off, @as(u64, N_DRAFT) * qwen4.VOCAB * 2);
        l.part_ids = alloc(&off, @as(u64, N_DRAFT) * 2048 * 4);
        l.part_vals = alloc(&off, @as(u64, N_DRAFT) * 2048 * 4);
        l.top_ids = alloc(&off, @as(u64, N_DRAFT) * SEL_TOP_K * 4);
        l.top_vals = alloc(&off, @as(u64, N_DRAFT) * SEL_TOP_K * 4);
        l.sel_gate = alloc(&off, @as(u64, N_DRAFT) * SEL_RANK * 4);
        l.total_size = off;
        return l;
    }
};

const Pipelines = struct {
    bf16_gemm: vk_ctx.ComputePipeline,
    rms_norm: vk_ctx.ComputePipeline,
    silu_mul: vk_ctx.ComputePipeline,
    conv: vk_ctx.ComputePipeline,
    rope_kv: vk_ctx.ComputePipeline,
    sdpa: vk_ctx.ComputePipeline,
    topk16: vk_ctx.ComputePipeline,

    fn init(ctx: *const vk_ctx.VkCtx) !Pipelines {
        return .{
            .bf16_gemm = try ctx.createPipeline(&spv_bf16_gemm_s8, @sizeOf(Bf16GemmPush)),
            .rms_norm = try ctx.createPipeline(&spv_rms_norm, @sizeOf(RmsNormPush)),
            .silu_mul = try ctx.createPipeline(&spv_silu_mul_bf16, @sizeOf(SiluMulPush)),
            .conv = try ctx.createPipeline(&spv_dflash2_conv, @sizeOf(Dflash2ConvPush)),
            .rope_kv = try ctx.createPipeline(&spv_dflash2_rope_kv, @sizeOf(Dflash2RopeKvPush)),
            .sdpa = try ctx.createPipeline(&spv_dflash2_sdpa, @sizeOf(Dflash2SdpaPush)),
            .topk16 = try ctx.createPipeline(&spv_dflash2_topk16, @sizeOf(Dflash2Topk16Push)),
        };
    }

    fn deinit(self: *const Pipelines, ctx: *const vk_ctx.VkCtx) void {
        ctx.destroyPipeline(self.bf16_gemm);
        ctx.destroyPipeline(self.rms_norm);
        ctx.destroyPipeline(self.silu_mul);
        ctx.destroyPipeline(self.conv);
        ctx.destroyPipeline(self.rope_kv);
        ctx.destroyPipeline(self.sdpa);
        ctx.destroyPipeline(self.topk16);
    }
};

pub const DFlash2Drafter = struct {
    allocator: std.mem.Allocator,
    ctx: *const vk_ctx.VkCtx,
    sf: safetensors.SafetensorsFile,
    weight_slab: vk_ctx.GpuBuf,
    kv_slab: vk_ctx.GpuBuf,
    scratch: vk_ctx.GpuBuf,
    sl: ScratchLayout,
    pipes: Pipelines,

    fc_w: u64,
    hidden_norm: u64,
    final_norm: u64,
    sel_hidden_proj: u64,
    layers: [NUM_LAYERS]LayerWeights,
    kv_caches: [NUM_LAYERS]KvEntry,

    // Zero-copy mmap pointers into model.safetensors (keeps 254 MiB out of Vulkan heap!)
    pred_cb_ptr: [*]const u16,
    succ_cb_ptr: [*]const u16,
    max_ctx: u32,

    pub fn load(allocator: std.mem.Allocator, ctx: *const vk_ctx.VkCtx, dflash2_dir: []const u8, max_ctx: u32) !DFlash2Drafter {
        const path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dflash2_dir});
        defer allocator.free(path);

        var sf = try safetensors.SafetensorsFile.open(allocator, path);
        errdefer sf.deinit();

        // Compute GPU slab size (excluding 254 MiB CPU-mmap'd codebooks)
        var total_gpu_bytes: u64 = 0;
        for (sf.tensors) |t| {
            if (isCodebook(t.name)) continue;
            total_gpu_bytes = (total_gpu_bytes + t.byteLen() + 255) & ~@as(u64, 255);
        }

        const weight_slab = try ctx.allocBuf(total_gpu_bytes);
        errdefer ctx.freeBuf(weight_slab);

        var addr_map = std.StringHashMap(u64).init(allocator);
        defer addr_map.deinit();

        var cur_off: u64 = 0;
        var pred_cb_opt: ?[*]const u16 = null;
        var succ_cb_opt: ?[*]const u16 = null;

        for (sf.tensors) |t| {
            const raw = sf.tensorBytes(t);
            if (std.mem.eql(u8, t.name, "candidate_selector.predecessor_codebook")) {
                pred_cb_opt = @ptrCast(@alignCast(raw.ptr));
                continue;
            }
            if (std.mem.eql(u8, t.name, "candidate_selector.successor_codebook")) {
                succ_cb_opt = @ptrCast(@alignCast(raw.ptr));
                continue;
            }
            const dst_off: usize = @intCast(cur_off);
            @memcpy(weight_slab.mapped[dst_off .. dst_off + raw.len], raw);
            try addr_map.put(t.name, weight_slab.addr + cur_off);
            cur_off = (cur_off + raw.len + 255) & ~@as(u64, 255);
        }

        const req = struct {
            fn get(m: *const std.StringHashMap(u64), name: []const u8) !u64 {
                return m.get(name) orelse {
                    std.debug.print("DFlash2 missing tensor: {s}\n", .{name});
                    return error.MissingTensor;
                };
            }
        }.get;

        const fc_w = try req(&addr_map, "fc.weight");
        const hidden_norm = try req(&addr_map, "hidden_norm.weight");
        const final_norm = try req(&addr_map, "norm.weight");
        const sel_hidden_proj = try req(&addr_map, "candidate_selector.hidden_projection.weight");

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var nbuf: [128]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            layers[l] = .{
                .input_ln = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l})),
                .attn_conv_base = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l})),
                .attn_conv_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l})),
                .q_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l})),
                .k_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l})),
                .v_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l})),
                .o_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l})),
                .q_norm = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l})),
                .k_norm = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l})),
                .post_attn_ln = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l})),
                .mlp_conv_base = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l})),
                .mlp_conv_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})),
                .gate_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l})),
                .up_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l})),
                .down_proj = try req(&addr_map, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l})),
            };
        }

        const one_kv_sz: u64 = (@as(u64, NKV) * max_ctx * HD * 2 + 255) & ~@as(u64, 255);
        const kv_slab = try ctx.allocBuf(NUM_LAYERS * 2 * one_kv_sz);
        errdefer ctx.freeBuf(kv_slab);
        @memset(kv_slab.slice(), 0);

        var kv_caches: [NUM_LAYERS]KvEntry = undefined;
        for (0..NUM_LAYERS) |l| {
            kv_caches[l] = .{
                .k_addr = kv_slab.addr + (l * 2) * one_kv_sz,
                .v_addr = kv_slab.addr + (l * 2 + 1) * one_kv_sz,
                .kv_stride = max_ctx * HD,
            };
        }

        const sl = ScratchLayout.compute();
        const scratch = try ctx.allocBuf(sl.total_size);
        errdefer ctx.freeBuf(scratch);
        @memset(scratch.slice(), 0);

        const pipes = try Pipelines.init(ctx);
        errdefer pipes.deinit(ctx);

        // Prefetch mmap'd predecessor/successor codebooks (~254 MiB) so CPU selector walk hits RAM (~0.02 ms/rd vs 0.68 ms!)
        _ = c_madv.madvise(@constCast(@ptrCast(sf.mapped.ptr)), sf.mapped.len, c_madv.MADV_WILLNEED);

        std.debug.print("DFlash2 loaded 5 layers ({d:.1} MiB Vulkan weights, {d:.1} MiB KV, 254 MiB mmap codebooks)\n", .{
            @as(f64, @floatFromInt(total_gpu_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(NUM_LAYERS * 2 * one_kv_sz)) / (1024.0 * 1024.0),
        });

        return DFlash2Drafter{
            .allocator = allocator,
            .ctx = ctx,
            .sf = sf,
            .weight_slab = weight_slab,
            .kv_slab = kv_slab,
            .scratch = scratch,
            .sl = sl,
            .pipes = pipes,
            .fc_w = fc_w,
            .hidden_norm = hidden_norm,
            .final_norm = final_norm,
            .sel_hidden_proj = sel_hidden_proj,
            .layers = layers,
            .kv_caches = kv_caches,
            .pred_cb_ptr = pred_cb_opt orelse return error.MissingTensor,
            .succ_cb_ptr = succ_cb_opt orelse return error.MissingTensor,
            .max_ctx = max_ctx,
        };
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        self.pipes.deinit(self.ctx);
        self.ctx.freeBuf(self.scratch);
        self.ctx.freeBuf(self.kv_slab);
        self.ctx.freeBuf(self.weight_slab);
        self.sf.deinit();
    }

    pub fn resetCache(self: *DFlash2Drafter) void {
        @memset(self.kv_slab.slice(), 0);
    }

    pub fn tapAddr(self: *const DFlash2Drafter) u64 {
        return self.scratch.addr + self.sl.tap_buf;
    }

    fn sAddr(self: *const DFlash2Drafter, off: u64) u64 {
        return self.scratch.addr + off;
    }

    fn isCodebook(name: []const u8) bool {
        return std.mem.eql(u8, name, "candidate_selector.predecessor_codebook") or
            std.mem.eql(u8, name, "candidate_selector.successor_codebook");
    }

    fn dispatchGemm(
        self: *const DFlash2Drafter,
        b: *vk_ctx.VkCtx.CmdBatch,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        K: u32,
        S: u32,
        flags: u32,
    ) void {
        const pc = Bf16GemmPush{
            .x_addr = x_addr,
            .w_addr = w_addr,
            .y_addr = y_addr,
            .add_addr = 0,
            .bias_addr = 0,
            .M = M,
            .K = K,
            .S = S,
            .flags = flags,
        };
        b.dispatch(self.pipes.bf16_gemm, &pc, (M + 3) / 4, (S + 7) / 8, 1);
    }

    /// Encodes `n_tokens` target feature rows from `tap_buf[0..n_tokens]` and injects K/V at `pos0..pos0+n_tokens-1`.
    pub fn recordInject(self: *const DFlash2Drafter, b: *vk_ctx.VkCtx.CmdBatch, pos0: u32, n_tokens: u32) void {
        if (n_tokens == 0) return;
        // 1. fc.weight [2048, 10240]
        self.dispatchGemm(b, self.sAddr(self.sl.tap_buf), self.fc_w, self.sAddr(self.sl.ctx_h), DIM, TAP_DIM, n_tokens, 0);
        b.barrier();

        // 2. hidden_norm
        const hn_pc = RmsNormPush{
            .x_addr = self.sAddr(self.sl.ctx_h),
            .w_addr = self.hidden_norm,
            .out_addr = self.sAddr(self.sl.ctx_h_norm),
            .dim = DIM,
            .eps = RMS_EPS,
            .flags = 0,
        };
        b.dispatch(self.pipes.rms_norm, &hn_pc, n_tokens, 1, 1);
        b.barrier();

        // 3. Project & inject K/V into all 5 draft layers CONCURRENTLY (2 barriers instead of 10!)
        const kv_layer_stride: u64 = @as(u64, MAX_TAP_S) * NKV * HD * 2;
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            const ck = self.sAddr(self.sl.ctx_k) + @as(u64, l) * kv_layer_stride;
            const cv = self.sAddr(self.sl.ctx_v) + @as(u64, l) * kv_layer_stride;
            self.dispatchGemm(b, self.sAddr(self.sl.ctx_h_norm), lw.k_proj, ck, NKV * HD, DIM, n_tokens, 0);
            self.dispatchGemm(b, self.sAddr(self.sl.ctx_h_norm), lw.v_proj, cv, NKV * HD, DIM, n_tokens, 0);
        }
        b.barrier();

        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            const kv = self.kv_caches[l];
            const ck = self.sAddr(self.sl.ctx_k) + @as(u64, l) * kv_layer_stride;
            const cv = self.sAddr(self.sl.ctx_v) + @as(u64, l) * kv_layer_stride;
            const rk_pc = Dflash2RopeKvPush{
                .q_in_addr = 0,
                .k_in_addr = ck,
                .v_in_addr = cv,
                .q_norm_addr = 0,
                .k_norm_addr = lw.k_norm,
                .q_out_addr = 0,
                .k_out_addr = kv.k_addr,
                .v_out_addr = kv.v_addr,
                .pos0 = pos0,
                .kv_stride = kv.kv_stride,
                .nh = NH,
                .nkv = NKV,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .mode = 0,
            };
            b.dispatch(self.pipes.rope_kv, &rk_pc, NKV, n_tokens, 1);
        }
        b.barrier();
    }

    pub fn inject(self: *const DFlash2Drafter, pos0: u32, n_tokens: u32) !void {
        if (n_tokens == 0) return;
        var b = self.ctx.batch();
        try b.begin();
        self.recordInject(&b, pos0, n_tokens);
        try b.submitAndWait();
    }

    /// Writes `[id_last, MASK x 7]` to scratch and records the full 5-layer DFlash2 forward + shared lm_head + topk16 + sel_gate.
    pub fn recordDraft(
        self: *const DFlash2Drafter,
        b: *vk_ctx.VkCtx.CmdBatch,
        target: *const qwen4.Qwen4Model,
        id_last: u32,
        ctx_len: u32,
        max_draft: usize,
    ) void {
        const n_lm: u32 = @intCast(@min(N_DRAFT, @max(1, max_draft)));
        const tok_ptr: [*]u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.tok_ids))));
        tok_ptr[0] = id_last;
        for (1..BLOCK_SIZE) |i| tok_ptr[i] = MASK_TOKEN_ID;

        // 1. Shared Qwen4 affine8 token embeddings -> hidden_a [8, 2048]
        const emb_pc = qwen4.EmbedAffine8Push{
            .w_addr = target.embed_tokens.w,
            .s_addr = target.embed_tokens.s,
            .b_addr = target.embed_tokens.b,
            .out_bf16 = self.sAddr(self.sl.hidden_a),
            .tok_ids_addr = self.sAddr(self.sl.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = 1,
        };
        b.dispatch(target.pipes.embed_affine8, &emb_pc, BLOCK_SIZE, 1, 1);
        b.barrier();

        // 2. 5 DFlash2 layers
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            const kv = self.kv_caches[l];

            // Input RMSNorm
            const ln1 = RmsNormPush{
                .x_addr = self.sAddr(self.sl.hidden_a),
                .w_addr = lw.input_ln,
                .out_addr = self.sAddr(self.sl.normed),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 0,
            };
            b.dispatch(self.pipes.rms_norm, &ln1, BLOCK_SIZE, 1, 1);
            b.barrier();

            // Attention dynamic conv (side=0)
            self.dispatchGemm(b, self.sAddr(self.sl.normed), lw.attn_conv_proj, self.sAddr(self.sl.dyn_buf), CONV_PROJ_DIM, DIM, BLOCK_SIZE, 0);
            b.barrier();

            const ac0 = Dflash2ConvPush{
                .x_addr = self.sAddr(self.sl.normed),
                .dyn_addr = self.sAddr(self.sl.dyn_buf),
                .base_addr = lw.attn_conv_base,
                .res_addr = 0,
                .out_addr = self.sAddr(self.sl.conv_out),
                .dim = DIM,
                .n_groups = CONV_GROUPS,
                .side = 0,
            };
            b.dispatch(self.pipes.conv, &ac0, DIM / 256, BLOCK_SIZE, 1);
            b.barrier();

            // Concurrent Q, K, V projections
            self.dispatchGemm(b, self.sAddr(self.sl.conv_out), lw.q_proj, self.sAddr(self.sl.q_raw), NH * HD, DIM, BLOCK_SIZE, 0);
            self.dispatchGemm(b, self.sAddr(self.sl.conv_out), lw.k_proj, self.sAddr(self.sl.k_raw), NKV * HD, DIM, BLOCK_SIZE, 0);
            self.dispatchGemm(b, self.sAddr(self.sl.conv_out), lw.v_proj, self.sAddr(self.sl.v_raw), NKV * HD, DIM, BLOCK_SIZE, 0);
            b.barrier();

            // Q/K RMSNorm + NeoX RoPE + temp noise KV
            const rk1 = Dflash2RopeKvPush{
                .q_in_addr = self.sAddr(self.sl.q_raw),
                .k_in_addr = self.sAddr(self.sl.k_raw),
                .v_in_addr = self.sAddr(self.sl.v_raw),
                .q_norm_addr = lw.q_norm,
                .k_norm_addr = lw.k_norm,
                .q_out_addr = self.sAddr(self.sl.q_rot),
                .k_out_addr = self.sAddr(self.sl.blk_k),
                .v_out_addr = self.sAddr(self.sl.blk_v),
                .pos0 = ctx_len,
                .kv_stride = BLOCK_SIZE * HD,
                .nh = NH,
                .nkv = NKV,
                .rope_theta = ROPE_THETA,
                .eps = RMS_EPS,
                .mode = 1,
            };
            b.dispatch(self.pipes.rope_kv, &rk1, NH + NKV, BLOCK_SIZE, 1);
            b.barrier();

            // Non-causal sliding-window SDPA
            const sdpa_pc = Dflash2SdpaPush{
                .q_addr = self.sAddr(self.sl.q_rot),
                .ctx_k_addr = kv.k_addr,
                .ctx_v_addr = kv.v_addr,
                .blk_k_addr = self.sAddr(self.sl.blk_k),
                .blk_v_addr = self.sAddr(self.sl.blk_v),
                .out_addr = self.sAddr(self.sl.sdpa_out),
                .ctx_len = ctx_len,
                .ctx_kv_stride = kv.kv_stride,
                .S = BLOCK_SIZE,
                .nh = NH,
                .nkv = NKV,
                .window = WINDOW,
                .scale = 1.0 / @sqrt(@as(f32, HD)),
            };
            b.dispatch(self.pipes.sdpa, &sdpa_pc, NH, BLOCK_SIZE, 1);
            b.barrier();

            // O_proj + post-attention dynamic conv (side=1) + residual -> hidden_b
            self.dispatchGemm(b, self.sAddr(self.sl.sdpa_out), lw.o_proj, self.sAddr(self.sl.o_out), DIM, NH * HD, BLOCK_SIZE, 0);
            b.barrier();

            const ac1 = Dflash2ConvPush{
                .x_addr = self.sAddr(self.sl.o_out),
                .dyn_addr = self.sAddr(self.sl.dyn_buf),
                .base_addr = lw.attn_conv_base,
                .res_addr = self.sAddr(self.sl.hidden_a),
                .out_addr = self.sAddr(self.sl.hidden_b),
                .dim = DIM,
                .n_groups = CONV_GROUPS,
                .side = 1,
            };
            b.dispatch(self.pipes.conv, &ac1, DIM / 256, BLOCK_SIZE, 1);
            b.barrier();

            // Post-attention RMSNorm
            const ln2 = RmsNormPush{
                .x_addr = self.sAddr(self.sl.hidden_b),
                .w_addr = lw.post_attn_ln,
                .out_addr = self.sAddr(self.sl.normed),
                .dim = DIM,
                .eps = RMS_EPS,
                .flags = 0,
            };
            b.dispatch(self.pipes.rms_norm, &ln2, BLOCK_SIZE, 1, 1);
            b.barrier();

            // MLP dynamic conv (side=0)
            self.dispatchGemm(b, self.sAddr(self.sl.normed), lw.mlp_conv_proj, self.sAddr(self.sl.dyn_buf), CONV_PROJ_DIM, DIM, BLOCK_SIZE, 0);
            b.barrier();

            const mc0 = Dflash2ConvPush{
                .x_addr = self.sAddr(self.sl.normed),
                .dyn_addr = self.sAddr(self.sl.dyn_buf),
                .base_addr = lw.mlp_conv_base,
                .res_addr = 0,
                .out_addr = self.sAddr(self.sl.conv_out),
                .dim = DIM,
                .n_groups = CONV_GROUPS,
                .side = 0,
            };
            b.dispatch(self.pipes.conv, &mc0, DIM / 256, BLOCK_SIZE, 1);
            b.barrier();

            // Concurrent gate_proj & up_proj -> SiLU * up -> down_proj
            self.dispatchGemm(b, self.sAddr(self.sl.conv_out), lw.gate_proj, self.sAddr(self.sl.gate_out), INTER, DIM, BLOCK_SIZE, 0);
            self.dispatchGemm(b, self.sAddr(self.sl.conv_out), lw.up_proj, self.sAddr(self.sl.up_out), INTER, DIM, BLOCK_SIZE, 0);
            b.barrier();

            const sm_pc = SiluMulPush{
                .gate_addr = self.sAddr(self.sl.gate_out),
                .up_addr = self.sAddr(self.sl.up_out),
                .out_addr = self.sAddr(self.sl.mlp_mid),
                .N = BLOCK_SIZE * INTER,
            };
            b.dispatch(self.pipes.silu_mul, &sm_pc, (BLOCK_SIZE * INTER + 255) / 256, 1, 1);
            b.barrier();

            self.dispatchGemm(b, self.sAddr(self.sl.mlp_mid), lw.down_proj, self.sAddr(self.sl.o_out), DIM, INTER, BLOCK_SIZE, 0);
            b.barrier();

            // Post-MLP dynamic conv (side=1) + residual -> hidden_a
            const mc1 = Dflash2ConvPush{
                .x_addr = self.sAddr(self.sl.o_out),
                .dyn_addr = self.sAddr(self.sl.dyn_buf),
                .base_addr = lw.mlp_conv_base,
                .res_addr = self.sAddr(self.sl.hidden_b),
                .out_addr = self.sAddr(self.sl.hidden_a),
                .dim = DIM,
                .n_groups = CONV_GROUPS,
                .side = 1,
            };
            b.dispatch(self.pipes.conv, &mc1, DIM / 256, BLOCK_SIZE, 1);
            b.barrier();
        }

        // 3. Final RMSNorm (only rows 1..7 needed, run all 8 in 8 WGs)
        const fn_pc = RmsNormPush{
            .x_addr = self.sAddr(self.sl.hidden_a),
            .w_addr = self.final_norm,
            .out_addr = self.sAddr(self.sl.normed),
            .dim = DIM,
            .eps = RMS_EPS,
            .flags = 0,
        };
        b.dispatch(self.pipes.rms_norm, &fn_pc, BLOCK_SIZE, 1, 1);
        b.barrier();

        // 4. Shared Qwen4 affine6 lm_head on rows 1..n_lm + concurrent selector hidden_projection (f32 [n_lm, 256])!
        const rows1_7_addr = self.sAddr(self.sl.normed) + @as(u64, DIM) * 2;
        const lm_pc = qwen4.QmmAffine6Push{
            .x_addr = rows1_7_addr,
            .w_addr = target.lm_head.w,
            .s_addr = target.lm_head.s,
            .b_addr = target.lm_head.b,
            .y_addr = self.sAddr(self.sl.logits_bf16),
            .M = qwen4.VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = n_lm,
        };
        if (n_lm == 1) {
            b.dispatch(target.pipes.qmm_affine6_s12, &lm_pc, (qwen4.VOCAB + 3) / 4, 1, 1);
        } else if (n_lm == 2) {
            b.dispatch(target.pipes.qmm_affine6_s2, &lm_pc, (qwen4.VOCAB + 3) / 4, 1, 1);
        } else if (n_lm == 3) {
            b.dispatch(target.pipes.qmm_affine6_s3, &lm_pc, (qwen4.VOCAB + 3) / 4, 1, 1);
        } else {
            b.dispatch(target.pipes.qmm_affine6, &lm_pc, (qwen4.VOCAB + 3) / 4, 1, 1);
        }
        self.dispatchGemm(b, rows1_7_addr, self.sel_hidden_proj, self.sAddr(self.sl.sel_gate), SEL_RANK, DIM, n_lm, 1);
        b.barrier();

        // 5. 2-pass exact GPU Top-16 over n_lm rows
        const tk0 = Dflash2Topk16Push{
            .logits_addr = self.sAddr(self.sl.logits_bf16),
            .in_ids_addr = 0,
            .in_vals_addr = 0,
            .out_ids_addr = self.sAddr(self.sl.part_ids),
            .out_vals_addr = self.sAddr(self.sl.part_vals),
            .vocab = qwen4.VOCAB,
            .phase = 0,
        };
        b.dispatch(self.pipes.topk16, &tk0, 128, n_lm, 1);
        b.barrier();

        const tk1 = Dflash2Topk16Push{
            .logits_addr = 0,
            .in_ids_addr = self.sAddr(self.sl.part_ids),
            .in_vals_addr = self.sAddr(self.sl.part_vals),
            .out_ids_addr = self.sAddr(self.sl.top_ids),
            .out_vals_addr = self.sAddr(self.sl.top_vals),
            .vocab = qwen4.VOCAB,
            .phase = 1,
        };
        b.dispatch(self.pipes.topk16, &tk1, 1, n_lm, 1);
    }

    inline fn bf16ToF32(u: u16) f32 {
        return @bitCast(@as(u32, u) << 16);
    }

    pub const DraftSelection = struct {
        toks: [N_DRAFT]u32,
        len: usize,
    };

    /// Runs the exact CPU-side greedy DFlash2 selector walk over the 7 x 16 top-k candidates
    /// using zero-copy mmap'd predecessor/successor codebooks (~0.01 ms!), with optional
    /// adaptive confidence truncation (`p_min`, matching llama.cpp speculative.cpp:1609)
    /// and `max_draft` cap so the 256-expert target only verifies confident draft tokens!
    pub fn selectDraftTokens(self: *const DFlash2Drafter, id_last: u32, p_min: f32, max_draft: usize) DraftSelection {
        const top_ids: [*]const u32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.top_ids))));
        const top_vals: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.top_vals))));
        const sel_gate: [*]const f32 = @ptrCast(@alignCast(self.scratch.mapped + @as(usize, @intCast(self.sl.sel_gate))));

        const limit = @min(N_DRAFT, @max(1, max_draft));
        var out: [N_DRAFT]u32 = [_]u32{0} ** N_DRAFT;
        var cond: [SEL_RANK]f32 = undefined;
        var scores: [SEL_TOP_K]f32 = undefined;
        var prev_tok: u32 = id_last;
        var count: usize = 0;

        for (0..limit) |step| {
            const gate_base = step * SEL_RANK;
            const pred_base = @as(usize, prev_tok) * SEL_RANK;
            for (0..SEL_RANK) |r| {
                cond[r] = bf16ToF32(self.pred_cb_ptr[pred_base + r]) * sel_gate[gate_base + r];
            }

            var best_score: f32 = -1e30;
            var best_tok: u32 = top_ids[step * SEL_TOP_K];
            for (0..SEL_TOP_K) |k| {
                const cand_id = top_ids[step * SEL_TOP_K + k];
                const unary = top_vals[step * SEL_TOP_K + k];
                const succ_base = @as(usize, cand_id) * SEL_RANK;
                var dot: f32 = 0.0;
                var r: usize = 0;
                while (r < SEL_RANK) : (r += 4) {
                    dot += cond[r + 0] * bf16ToF32(self.succ_cb_ptr[succ_base + r + 0]);
                    dot += cond[r + 1] * bf16ToF32(self.succ_cb_ptr[succ_base + r + 1]);
                    dot += cond[r + 2] * bf16ToF32(self.succ_cb_ptr[succ_base + r + 2]);
                    dot += cond[r + 3] * bf16ToF32(self.succ_cb_ptr[succ_base + r + 3]);
                }
                const score = unary + dot;
                scores[k] = score;
                if (score > best_score) {
                    best_score = score;
                    best_tok = cand_id;
                }
            }

            if (p_min > 0.0) {
                var sum_exp: f32 = 0.0;
                for (0..SEL_TOP_K) |k| {
                    sum_exp += @exp(scores[k] - best_score);
                }
                const prob = 1.0 / sum_exp;
                if (prob < p_min and count > 0) break;
            }

            out[count] = best_tok;
            count += 1;
            prev_tok = best_tok;
        }
        return .{ .toks = out, .len = count };
    }

    pub fn draft(self: *const DFlash2Drafter, target: *const qwen4.Qwen4Model, id_last: u32, ctx_len: u32, p_min: f32, max_draft: usize) !DraftSelection {
        var b = self.ctx.batch();
        try b.begin();
        self.recordDraft(&b, target, id_last, ctx_len, max_draft);
        try b.submitAndWait();
        return self.selectDraftTokens(id_last, p_min, max_draft);
    }
};
