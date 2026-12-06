const std = @import("std");

const shaders = [_]struct {
    name: []const u8,
    src: []const u8,
}{
    .{ .name = "spv_membw", .src = "src/backend/shaders/membw.comp" },
    .{ .name = "spv_rms_norm", .src = "src/backend/shaders/rms_norm.comp" },
    .{ .name = "spv_qmm_affine4", .src = "src/backend/shaders/qmm_affine4.comp" },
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
    .{ .name = "spv_inkling_argmax_softcap", .src = "src/backend/shaders/inkling_argmax_softcap.comp" },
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
        glslc.addFileArg(b.path(sh.src));
        glslc.addArg("-o");
        const spv_out = glslc.addOutputFileArg(b.fmt("{s}.spv", .{sh.name}));
        root_mod.addAnonymousImport(sh.name, .{
            .root_source_file = spv_out,
        });
    }

    const exe = b.addExecutable(.{
        .name = "omarchy-nano",
        .root_module = root_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    const run_step = b.step("run", "Run omarchy-nano");
    run_step.dependOn(&run_cmd.step);

    const exe_tests = b.addTest(.{
        .root_module = root_mod,
    });
    const run_tests = b.addRunArtifact(exe_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
