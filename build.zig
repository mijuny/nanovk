const std = @import("std");

const shaders = [_]struct {
    name: []const u8,
    src: []const u8,
    define: ?[]const u8 = null,
}{
    .{ .name = "spv_membw", .src = "src/backend/shaders/membw.comp" },
    .{ .name = "spv_rms_norm", .src = "src/backend/shaders/rms_norm.comp" },
    .{ .name = "spv_qmm_affine4", .src = "src/backend/shaders/qmm_affine4.comp" },
    .{ .name = "spv_qmm_affine4_s8", .src = "src/backend/shaders/qmm_affine4_s8.comp" },
    .{ .name = "spv_qmm_nvfp4", .src = "src/backend/shaders/qmm_nvfp4.comp" },
    .{ .name = "spv_embed_affine4", .src = "src/backend/shaders/embed_affine4.comp" },
    .{ .name = "spv_inkling_depth_attn", .src = "src/backend/shaders/inkling_depth_attn.comp" },
    .{ .name = "spv_inkling_msg_down", .src = "src/backend/shaders/inkling_msg_down.comp" },
    .{ .name = "spv_inkling_msg_apply", .src = "src/backend/shaders/inkling_msg_apply.comp" },
    .{ .name = "spv_inkling_sconv", .src = "src/backend/shaders/inkling_sconv.comp" },
    .{ .name = "spv_inkling_qkvr_kv", .src = "src/backend/shaders/inkling_qkvr_kv.comp" },
    .{ .name = "spv_inkling_rel_attn_decode", .src = "src/backend/shaders/inkling_rel_attn_decode.comp" },
    .{ .name = "spv_inkling_moe_router", .src = "src/backend/shaders/inkling_moe_router.comp" },
    .{ .name = "spv_inkling_moe_gate_up", .src = "src/backend/shaders/inkling_moe_gate_up.comp" },
    .{ .name = "spv_inkling_moe_down_combine", .src = "src/backend/shaders/inkling_moe_down_combine.comp" },
    .{ .name = "spv_inkling_moe_group", .src = "src/backend/shaders/inkling_moe_group.comp" },
    .{ .name = "spv_inkling_moe_gate_up_batched", .src = "src/backend/shaders/inkling_moe_gate_up_batched.comp" },
    .{ .name = "spv_inkling_moe_down_batched", .src = "src/backend/shaders/inkling_moe_down_batched.comp" },
    .{ .name = "spv_inkling_argmax_softcap", .src = "src/backend/shaders/inkling_argmax_softcap.comp" },
    .{ .name = "spv_bf16_gemm_s8", .src = "src/backend/shaders/bf16_gemm_s8.comp" },
    .{ .name = "spv_silu_mul_bf16", .src = "src/backend/shaders/silu_mul_bf16.comp" },
    .{ .name = "spv_mtp_mix_norm", .src = "src/backend/shaders/mtp_mix_norm.comp" },
    .{ .name = "spv_mtp_rope_kv", .src = "src/backend/shaders/mtp_rope_kv.comp" },
    .{ .name = "spv_mtp_sdpa", .src = "src/backend/shaders/mtp_sdpa.comp" },
    .{ .name = "spv_mtp_fold_lm_head", .src = "src/backend/shaders/mtp_fold_lm_head.comp" },
    .{ .name = "spv_mtp_markov", .src = "src/backend/shaders/mtp_markov.comp" },
    .{ .name = "spv_qmm_affine8", .src = "src/backend/shaders/qmm_affine8.comp" },
    .{ .name = "spv_qmm_affine8_d", .src = "src/backend/shaders/qmm_affine8_d.comp" },
    .{ .name = "spv_qmm_affine8_s2", .src = "src/backend/shaders/qmm_affine8_s2.comp" },
    .{ .name = "spv_qmm_affine8_s2_d", .src = "src/backend/shaders/qmm_affine8_s2_d.comp" },
    .{ .name = "spv_qmm_affine8_s3", .src = "src/backend/shaders/qmm_affine8_s3.comp" },
    .{ .name = "spv_qmm_affine8_s8", .src = "src/backend/shaders/qmm_affine8_s8.comp" },
    .{ .name = "spv_qmm_affine8_gemm", .src = "src/backend/shaders/qmm_affine8_gemm.comp" },
    .{ .name = "spv_qmm_affine8_gemm_p", .src = "src/backend/shaders/qmm_affine8_gemm_p.comp" },
    .{ .name = "spv_qmm_affine8_gemm_xmx", .src = "src/backend/shaders/qmm_affine8_gemm_xmx.comp" },
    .{ .name = "spv_qmm_affine8_gemm_alu", .src = "src/backend/shaders/qmm_affine8_gemm_alu.comp" },
    .{ .name = "spv_qmm_affine6", .src = "src/backend/shaders/qmm_affine6.comp" },
    .{ .name = "spv_qmm_affine6_alu", .src = "src/backend/shaders/qmm_affine6_alu.comp" },
    .{ .name = "spv_qmm_affine6_s12", .src = "src/backend/shaders/qmm_affine6_s12.comp" },
    .{ .name = "spv_qmm_affine6_s2", .src = "src/backend/shaders/qmm_affine6_s2.comp" },
    .{ .name = "spv_qmm_affine6_s3", .src = "src/backend/shaders/qmm_affine6_s3.comp" },
    .{ .name = "spv_qwen4_argmax_fast", .src = "src/backend/shaders/qwen4_argmax_fast.comp" },
    .{ .name = "spv_qwen4_cand_compact", .src = "src/backend/shaders/qwen4_cand_compact.comp" },
    .{ .name = "spv_embed_affine8", .src = "src/backend/shaders/embed_affine8.comp" },
    .{ .name = "spv_qwen4_hc_fuse", .src = "src/backend/shaders/qwen4_hc_fuse.comp" },
    .{ .name = "spv_qwen4_hc_fuse_d", .src = "src/backend/shaders/qwen4_hc_fuse_d.comp" },
    .{ .name = "spv_qwen4_hc_norm_s3", .src = "src/backend/shaders/qwen4_hc_norm_s3.comp" },
    .{ .name = "spv_qwen4_hc_up_s2", .src = "src/backend/shaders/qwen4_hc_up_s2.comp" },
    .{ .name = "spv_qwen4_hc_up_s2_d", .src = "src/backend/shaders/qwen4_hc_up_s2_d.comp" },
    .{ .name = "spv_qwen4_hc_up_s3", .src = "src/backend/shaders/qwen4_hc_up_s3.comp" },
    .{ .name = "spv_qwen4_hc_norm_down", .src = "src/backend/shaders/qwen4_hc_norm_down.comp" },
    .{ .name = "spv_qwen4_hc_norm_down_d", .src = "src/backend/shaders/qwen4_hc_norm_down_d.comp" },
    .{ .name = "spv_qwen4_hc_norm_down_s2", .src = "src/backend/shaders/qwen4_hc_norm_down_s2.comp" },
    .{ .name = "spv_qwen4_hc_norm_down_s2_d", .src = "src/backend/shaders/qwen4_hc_norm_down_s2_d.comp" },
    .{ .name = "spv_qwen4_hc_up_gemm", .src = "src/backend/shaders/qwen4_hc_up_gemm.comp" },
    .{ .name = "spv_qwen4_hc_up_gemm_p", .src = "src/backend/shaders/qwen4_hc_up_gemm_p.comp" },
    .{ .name = "spv_qwen4_hc_up_gemm_xmx", .src = "src/backend/shaders/qwen4_hc_up_gemm_xmx.comp" },
    .{ .name = "spv_qwen4_hc_up_gemm_alu", .src = "src/backend/shaders/qwen4_hc_up_gemm_alu.comp" },
    .{ .name = "spv_qwen4_ple_post", .src = "src/backend/shaders/qwen4_ple_post.comp" },
    .{ .name = "spv_qwen4_gdn_conv", .src = "src/backend/shaders/qwen4_gdn_conv.comp" },
    .{ .name = "spv_qwen4_gdn_delta", .src = "src/backend/shaders/qwen4_gdn_delta.comp" },
    .{ .name = "spv_qwen4_gdn_delta_p", .src = "src/backend/shaders/qwen4_gdn_delta_p.comp" },
    .{ .name = "spv_qwen4_gdn_delta_alu", .src = "src/backend/shaders/qwen4_gdn_delta_alu.comp" },
    .{ .name = "spv_qwen4_gdn_delta_p_alu", .src = "src/backend/shaders/qwen4_gdn_delta_p_alu.comp" },
    .{ .name = "spv_qwen4_gdn_wy_prep_xmx", .src = "src/backend/shaders/qwen4_gdn_wy_prep_xmx.comp" },
    .{ .name = "spv_qwen4_gdn_chunk_xmx", .src = "src/backend/shaders/qwen4_gdn_chunk_xmx.comp" },
    .{ .name = "spv_qwen4_gdn_wy_prep_g13d", .src = "src/backend/shaders/qwen4_gdn_wy_prep_g13d.comp" },
    .{ .name = "spv_qwen4_gdn_chunk_g13d", .src = "src/backend/shaders/qwen4_gdn_chunk_g13d.comp" },
    .{ .name = "spv_qwen4_rmsnorm_gated", .src = "src/backend/shaders/qwen4_rmsnorm_gated.comp" },
    .{ .name = "spv_qwen4_attn_qk_rope", .src = "src/backend/shaders/qwen4_attn_qk_rope.comp" },
    .{ .name = "spv_qwen4_attn_qk_rope_q8", .src = "src/backend/shaders/qwen4_attn_qk_rope_q8.comp" },
    .{ .name = "spv_qwen4_attn_sdpa", .src = "src/backend/shaders/qwen4_attn_sdpa.comp" },
    .{ .name = "spv_qwen4_attn_sdpa_g13d", .src = "src/backend/shaders/qwen4_attn_sdpa_g13d.comp" },
    .{ .name = "spv_qwen4_attn_sdpa_q8", .src = "src/backend/shaders/qwen4_attn_sdpa_q8.comp" },
    .{ .name = "spv_qwen4_attn_sdpa_q8_g13d", .src = "src/backend/shaders/qwen4_attn_sdpa_q8_g13d.comp" },
    .{ .name = "spv_qwen4_attn_flash", .src = "src/backend/shaders/qwen4_attn_flash.comp" },
    .{ .name = "spv_qwen4_attn_flash_q8", .src = "src/backend/shaders/qwen4_attn_flash_q8.comp" },
    .{ .name = "spv_qwen4_attn_flash_p", .src = "src/backend/shaders/qwen4_attn_flash_p.comp" },
    .{ .name = "spv_qwen4_attn_flash_xmx", .src = "src/backend/shaders/qwen4_attn_flash_xmx.comp" },
    .{ .name = "spv_qwen4_attn_flash_alu", .src = "src/backend/shaders/qwen4_attn_flash_alu.comp" },
    .{ .name = "spv_qwen4_moe_router", .src = "src/backend/shaders/qwen4_moe_router.comp" },
    .{ .name = "spv_qwen4_moe_router_gemm", .src = "src/backend/shaders/qwen4_moe_router_gemm.comp" },
    .{ .name = "spv_qwen4_moe_router_gemm_p", .src = "src/backend/shaders/qwen4_moe_router_gemm_p.comp" },
    .{ .name = "spv_qwen4_moe_router_gemm_xmx", .src = "src/backend/shaders/qwen4_moe_router_gemm_xmx.comp" },
    .{ .name = "spv_qwen4_moe_router_gemm_alu", .src = "src/backend/shaders/qwen4_moe_router_gemm_alu.comp" },
    .{ .name = "spv_qwen4_moe_gate_up", .src = "src/backend/shaders/qwen4_moe_gate_up.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_d", .src = "src/backend/shaders/qwen4_moe_gate_up_d.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_s2", .src = "src/backend/shaders/qwen4_moe_gate_up_s2.comp" },
    .{ .name = "spv_qwen4_moe_down_combine", .src = "src/backend/shaders/qwen4_moe_down_combine.comp" },
    .{ .name = "spv_qwen4_moe_down_fused", .src = "src/backend/shaders/qwen4_moe_down_fused.comp" },
    .{ .name = "spv_qwen4_moe_down_fused_d", .src = "src/backend/shaders/qwen4_moe_down_fused_d.comp" },
    .{ .name = "spv_qwen4_moe_down_fused_s2", .src = "src/backend/shaders/qwen4_moe_down_fused_s2.comp" },
    .{ .name = "spv_qwen4_sh_gate_up", .src = "src/backend/shaders/qwen4_sh_gate_up.comp" },
    .{ .name = "spv_qwen4_sh_gate_up_s2", .src = "src/backend/shaders/qwen4_sh_gate_up_s2.comp" },
    .{ .name = "spv_qwen4_sh_gate_up_s3", .src = "src/backend/shaders/qwen4_sh_gate_up_s3.comp" },
    .{ .name = "spv_qwen4_moe_group", .src = "src/backend/shaders/qwen4_moe_group.comp" },
    .{ .name = "spv_qwen4_moe_group_xmx", .src = "src/backend/shaders/qwen4_moe_group_xmx.comp" },
    .{ .name = "spv_qwen4_moe_group_xmx_adaptive", .src = "src/backend/shaders/qwen4_moe_group_xmx.comp", .define = "-DADAPTIVE_TILES" },
    .{ .name = "spv_qwen4_moe_gate_up_batched", .src = "src/backend/shaders/qwen4_moe_gate_up_batched.comp" },
    .{ .name = "spv_qwen4_moe_down_batched", .src = "src/backend/shaders/qwen4_moe_down_batched.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm.comp" },
    .{ .name = "spv_qwen4_moe_down_gemm", .src = "src/backend/shaders/qwen4_moe_down_gemm.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm_p", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm_p.comp" },
    .{ .name = "spv_qwen4_moe_down_gemm_p", .src = "src/backend/shaders/qwen4_moe_down_gemm_p.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm_xmx", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm_xmx.comp" },
    .{ .name = "spv_qwen4_moe_down_gemm_xmx", .src = "src/backend/shaders/qwen4_moe_down_gemm_xmx.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm_alu", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm_alu.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm_alu_8", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm_alu.comp", .define = "-DTILE_T=8" },
    .{ .name = "spv_qwen4_moe_gate_up_gemm_alu_16", .src = "src/backend/shaders/qwen4_moe_gate_up_gemm_alu.comp", .define = "-DTILE_T=16" },
    .{ .name = "spv_qwen4_moe_down_gemm_alu", .src = "src/backend/shaders/qwen4_moe_down_gemm_alu.comp" },
    .{ .name = "spv_qwen4_moe_down_gemm_alu_8", .src = "src/backend/shaders/qwen4_moe_down_gemm_alu.comp", .define = "-DTILE_T=8" },
    .{ .name = "spv_qwen4_moe_down_gemm_alu_16", .src = "src/backend/shaders/qwen4_moe_down_gemm_alu.comp", .define = "-DTILE_T=16" },
    .{ .name = "spv_qwen4_moe_down_fused_xmx16", .src = "src/backend/shaders/qwen4_moe_down_fused_xmx16.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_xmx16", .src = "src/backend/shaders/qwen4_moe_gate_up_xmx16.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_s2_xmx16", .src = "src/backend/shaders/qwen4_moe_gate_up_s2_xmx16.comp" },
    .{ .name = "spv_qwen4_moe_gate_up_s2_alu", .src = "src/backend/shaders/qwen4_moe_gate_up_s2_alu.comp" },
    .{ .name = "spv_qwen4_hc_norm_down_xmx16", .src = "src/backend/shaders/qwen4_hc_norm_down_xmx16.comp" },
    .{ .name = "spv_qwen4_hc_up_xmx16", .src = "src/backend/shaders/qwen4_hc_up_xmx16.comp" },
    .{ .name = "spv_qwen4_hc_up_s2_xmx16", .src = "src/backend/shaders/qwen4_hc_up_s2_xmx16.comp" },
    .{ .name = "spv_qwen4_hc_up_s3_xmx16", .src = "src/backend/shaders/qwen4_hc_up_s3_xmx16.comp" },
    .{ .name = "spv_qwen4_mtp_prep", .src = "src/backend/shaders/qwen4_mtp_prep.comp" },
    .{ .name = "spv_qwen4_dflash_tap", .src = "src/backend/shaders/qwen4_dflash_tap.comp" },
    .{ .name = "spv_dflash2_conv", .src = "src/backend/shaders/dflash2_conv.comp" },
    .{ .name = "spv_dflash2_rope_kv", .src = "src/backend/shaders/dflash2_rope_kv.comp" },
    .{ .name = "spv_dflash2_sdpa", .src = "src/backend/shaders/dflash2_sdpa.comp" },
    .{ .name = "spv_dflash2_topk16", .src = "src/backend/shaders/dflash2_topk16.comp" },
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const root_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    root_mod.linkSystemLibrary("vulkan", .{});

    // Compile GLSL 460 + BDA compute shaders to SPIR-V 1.6 (Vulkan 1.3) and embed at comptime.
    for (shaders) |sh| {
        const glslc = b.addSystemCommand(&.{
            "glslc",
            "--target-env=vulkan1.3",
            "-O",
            "-fshader-stage=compute",
            "-I",
            "src/backend/shaders",
        });
        if (sh.define) |arg| glslc.addArg(arg);
        glslc.addFileArg(b.path(sh.src));
        glslc.addArg("-o");
        const spv_out = glslc.addOutputFileArg(b.fmt("{s}.spv", .{sh.name}));
        root_mod.addAnonymousImport(sh.name, .{
            .root_source_file = spv_out,
        });
    }

    const exe = b.addExecutable(.{
        .name = "nanovk",
        .root_module = root_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    const run_step = b.step("run", "Run nanovk");
    run_step.dependOn(&run_cmd.step);

    const exe_tests = b.addTest(.{
        .root_module = root_mod,
    });
    const run_tests = b.addRunArtifact(exe_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
