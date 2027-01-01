const std = @import("std");

const AccelConfig = struct {
    include: std.Build.LazyPath,
    kernels_c: std.Build.LazyPath,
    abi_check_c: std.Build.LazyPath,
    cflags: []const []const u8,
    cuda_prefix: []const u8,
    cuda_sm: ?u16,
    gpu: bool,
    options: *std.Build.Step.Options,
    jaide: *std.Build.Module,
};

fn generateFuthark(
    b: *std.Build,
    sync: *std.Build.Step.Run,
    source: std.Build.LazyPath,
    backend: []const u8,
    output: []const u8,
) std.Build.LazyPath {
    const command = b.addSystemCommand(&.{
        "sh",                                                "-ec",
        "exec futhark \"$2\" --library \"$4\" -o \"$1/$3\"", "generate-futhark",
    });
    const directory = command.addOutputDirectoryArg(output);
    command.addArgs(&.{ backend, output });
    command.addFileArg(source);
    command.addFileInput(b.path("src/hw/accel/graph_encoding.fut"));
    command.addFileInput(b.path("src/hw/accel/sfd_common.fut"));
    command.addFileInput(b.path("src/hw/accel/futhark.pkg"));
    command.step.dependOn(&sync.step);
    return directory;
}

fn linkCudaRuntime(artifact: *std.Build.Step.Compile, cuda_prefix: []const u8, with_nccl: bool) void {
    const b = artifact.step.owner;
    artifact.each_lib_rpath = false;
    artifact.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ cuda_prefix, "include" }) });
    artifact.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ cuda_prefix, "lib64" }) });
    artifact.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ cuda_prefix, "lib64", "stubs" }) });
    artifact.addRPath(.{ .cwd_relative = b.pathJoin(&.{ cuda_prefix, "lib64" }) });
    artifact.linkSystemLibrary("cuda");
    artifact.linkSystemLibrary("cudart");
    artifact.linkSystemLibrary("nvrtc");
    artifact.linkSystemLibrary("cublas");
    artifact.linkSystemLibrary("cublasLt");
    if (with_nccl) artifact.linkSystemLibrary("nccl");
    artifact.linkSystemLibrary("m");
    artifact.linkSystemLibrary("pthread");
    artifact.linkSystemLibrary("dl");
}

fn applyAccel(artifact: *std.Build.Step.Compile, cfg: AccelConfig, with_nccl: bool) void {
    artifact.linkLibC();
    artifact.addIncludePath(cfg.include);
    artifact.addCSourceFile(.{ .file = cfg.kernels_c, .flags = cfg.cflags });
    artifact.addCSourceFile(.{ .file = cfg.abi_check_c, .flags = cfg.cflags });
    if (cfg.gpu) {
        linkCudaRuntime(artifact, cfg.cuda_prefix, with_nccl);
        const b = artifact.step.owner;
        const compile = b.addSystemCommand(&.{ b.pathJoin(&.{ cfg.cuda_prefix, "bin", "nvcc" }), "-std=c++17", "-O3", "-Xcompiler=-fPIC", "-Xcompiler=-fno-exceptions", "-c" });
        if (cfg.cuda_sm) |sm| {
            compile.addArgs(&.{ "-gencode", b.fmt("arch=compute_{d},code=sm_{d}", .{ sm, sm }) });
        } else {
            compile.addArgs(&.{ "-arch=compute_100", "-code=sm_100" });
        }
        compile.addPrefixedDirectoryArg("-I", cfg.include);
        compile.addFileArg(b.path("src/hw/accel/causal_wide.cu"));
        compile.addFileInput(b.path("src/hw/accel/triple_wide.cuh"));
        compile.addArg("-o");
        artifact.addObjectFile(compile.addOutputFileArg("causal_wide.o"));
    }
    artifact.root_module.addOptions("build_options", cfg.options);
    artifact.root_module.addImport("jaide", cfg.jaide);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const gpu_enabled = b.option(bool, "gpu", "Enable GPU/CUDA via the Futhark CUDA backend") orelse false;
    const cuda_prefix = b.option([]const u8, "cuda-prefix", "CUDA toolkit installation prefix") orelse "/usr/local/cuda";
    const cuda_sm = b.option(u16, "cuda-sm", "Also compile the CUDA kernels for this SM");
    const rtl_enabled = b.option(bool, "rtl", "Compile the Clash RTL modules and link the RTL simulator") orelse false;
    const skip_futhark = b.option(bool, "skip-futhark", "Use pre-generated Futhark libraries") orelse false;
    const futhark_dir = b.option([]const u8, "futhark-dir", "Directory containing pre-generated Futhark libraries") orelse b.getInstallPath(.prefix, "futhark");
    const clash_bin = b.option([]const u8, "clash", "Clash compiler executable") orelse "clash";

    const build_options = b.addOptions();
    build_options.addOption(bool, "gpu_acceleration", gpu_enabled);
    build_options.addOption(bool, "rtl_enabled", rtl_enabled);

    const accel_dir = "src/hw/accel";
    const futhark_include = b.path(accel_dir);

    const futhark_sync_step = b.addSystemCommand(&.{ "futhark", "pkg", "sync" });
    futhark_sync_step.setCwd(b.path(accel_dir));

    const main_fut = b.path(accel_dir ++ "/main.fut");
    const kernels_fut = b.path(accel_dir ++ "/futhark_kernels.fut");
    const main_cpu = generateFuthark(b, futhark_sync_step, main_fut, "c", "main_cpu");
    const main_gpu = generateFuthark(b, futhark_sync_step, main_fut, "cuda", "main_gpu");
    const kernels_cpu = generateFuthark(b, futhark_sync_step, kernels_fut, "c", "futhark_kernels");
    const kernels_gpu = generateFuthark(b, futhark_sync_step, kernels_fut, "cuda", "futhark_kernels_cuda");

    const regenerate_futhark_step = b.step("regen-futhark", "Generate and install every Futhark C source");
    for ([_]std.Build.LazyPath{ main_cpu, main_gpu, kernels_cpu, kernels_gpu }) |directory| {
        const install = b.addInstallDirectory(.{
            .source_dir = directory,
            .install_dir = .prefix,
            .install_subdir = "futhark",
        });
        regenerate_futhark_step.dependOn(&install.step);
    }

    const futhark_lint_step = b.step("futhark-check", "Type check every Futhark source");
    for ([_]std.Build.LazyPath{ main_fut, kernels_fut, b.path(accel_dir ++ "/dense_sfd.fut") }) |source| {
        const check = b.addSystemCommand(&.{ "futhark", "check" });
        check.addFileArg(source);
        check.step.dependOn(&futhark_sync_step.step);
        futhark_lint_step.dependOn(&check.step);
    }

    const numerical_tests = b.addSystemCommand(&.{ "python3", "src/tests/futhark_numerics.py" });
    numerical_tests.step.dependOn(&futhark_sync_step.step);
    const numerical_step = b.step("test-futhark-numerics", "Test numerical invariants on compiled Futhark kernels");
    numerical_step.dependOn(&numerical_tests.step);

    const cpu_cflags = [_][]const u8{ "-O2", "-std=c11" };
    const gpu_cflags = [_][]const u8{ "-O3", "-std=c11", "-DJAIDE_FUTHARK_CUDA" };

    const jaide_mod = b.createModule(.{
        .root_source_file = b.path("src/lib_root.zig"),
        .target = target,
        .optimize = optimize,
    });
    jaide_mod.addOptions("build_options", build_options);

    const generated_dir: std.Build.LazyPath = if (skip_futhark)
        .{ .cwd_relative = b.pathFromRoot(futhark_dir) }
    else if (gpu_enabled)
        main_gpu
    else
        main_cpu;
    const accel: AccelConfig = .{
        .include = generated_dir,
        .kernels_c = if (gpu_enabled) b.path(accel_dir ++ "/blackwell_futhark.c") else generated_dir.path(b, "main_cpu.c"),
        .abi_check_c = b.path(accel_dir ++ "/futhark_abi_check.c"),
        .cflags = if (gpu_enabled) &gpu_cflags else &cpu_cflags,
        .cuda_prefix = cuda_prefix,
        .cuda_sm = cuda_sm,
        .gpu = gpu_enabled,
        .options = build_options,
        .jaide = jaide_mod,
    };

    const inference_server_exe = b.addExecutable(.{
        .name = "jaide-inference-server",
        .root_source_file = b.path("src/inference_server_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    applyAccel(inference_server_exe, accel, false);
    const inference_install = b.addInstallArtifact(inference_server_exe, .{});
    b.getInstallStep().dependOn(&inference_install.step);
    const inference_server_step = b.step("inference-server", "Build the inference server");
    inference_server_step.dependOn(&inference_install.step);

    const evaluation = b.addExecutable(.{
        .name = "jaide-evaluate",
        .root_source_file = b.path("src/evaluate.zig"),
        .target = target,
        .optimize = optimize,
    });
    applyAccel(evaluation, accel, false);
    const evaluation_install = b.addInstallArtifact(evaluation, .{});
    b.step("evaluate", "Build the checkpoint validation tool").dependOn(&evaluation_install.step);

    const distributed_futhark_step = b.step("distributed-futhark", "Build the Futhark-accelerated distributed trainer");
    {
        const distributed_futhark_exe = b.addExecutable(.{
            .name = "jaide-distributed-futhark",
            .root_source_file = b.path("src/main_distributed_futhark.zig"),
            .target = target,
            .optimize = optimize,
        });
        applyAccel(distributed_futhark_exe, accel, true);
        const distributed_install = b.addInstallArtifact(distributed_futhark_exe, .{});
        b.getInstallStep().dependOn(&distributed_install.step);
        distributed_futhark_step.dependOn(&distributed_install.step);
    }

    const dialogue_exe = b.addExecutable(.{
        .name = "jaide-dialogue",
        .root_source_file = b.path("src/dialogue_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    dialogue_exe.linkLibC();
    dialogue_exe.root_module.addOptions("build_options", build_options);

    const dialogue_install = b.addInstallArtifact(dialogue_exe, .{});
    b.getInstallStep().dependOn(&dialogue_install.step);
    const dialogue_step = b.step("dialogue", "Encode dialogue prompts and supervised pairs with MGT and SSI");
    dialogue_step.dependOn(&dialogue_install.step);

    const pretokenize_exe = b.addExecutable(.{
        .name = "jaide-pretokenize",
        .root_source_file = b.path("src/pretokenize_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    pretokenize_exe.linkLibC();
    pretokenize_exe.root_module.addOptions("build_options", build_options);

    const pretokenize_install = b.addInstallArtifact(pretokenize_exe, .{});
    b.getInstallStep().dependOn(&pretokenize_install.step);
    const pretokenize_step = b.step("pretokenize", "Build the binary dataset pre-tokenizer");
    pretokenize_step.dependOn(&pretokenize_install.step);

    const vocab_train_exe = b.addExecutable(.{
        .name = "jaide-vocab-train",
        .root_source_file = b.path("src/train_vocab_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    vocab_train_exe.linkLibC();
    vocab_train_exe.root_module.addOptions("build_options", build_options);

    const vocab_train_install = b.addInstallArtifact(vocab_train_exe, .{});
    b.getInstallStep().dependOn(&vocab_train_install.step);
    const vocab_train_step = b.step("vocab-train", "Build the offline vocabulary trainer");
    vocab_train_step.dependOn(&vocab_train_install.step);

    const integration = b.addSystemCommand(&.{ "python3", "src/tests/training_integration.py", b.getInstallPath(.bin, "") });
    integration.step.dependOn(inference_server_step);
    integration.step.dependOn(distributed_futhark_step);
    integration.step.dependOn(&evaluation_install.step);
    integration.step.dependOn(pretokenize_step);
    integration.step.dependOn(vocab_train_step);
    b.step("test-training", "Run checkpoint, training, validation and HTTP integration tests").dependOn(&integration.step);

    const c_api_lib = b.addStaticLibrary(.{
        .name = "jaide",
        .root_source_file = b.path("src/core_relational/c_api.zig"),
        .target = target,
        .optimize = optimize,
    });
    c_api_lib.linkLibC();
    c_api_lib.bundle_compiler_rt = true;
    c_api_lib.root_module.addOptions("build_options", build_options);
    c_api_lib.installHeader(b.path("src/core_relational/jaide.h"), "jaide.h");
    const c_api_install = b.addInstallArtifact(c_api_lib, .{});
    b.getInstallStep().dependOn(&c_api_install.step);
    const c_api_step = b.step("c-api", "Build the JAIDE C API static library");
    c_api_step.dependOn(&c_api_install.step);

    const semantic_check_obj = b.addObject(.{
        .name = "jaide-semantic-check",
        .root_source_file = b.path("src/semantic_check_root.zig"),
        .target = target,
        .optimize = optimize,
    });
    semantic_check_obj.linkLibC();
    semantic_check_obj.addIncludePath(futhark_include);
    semantic_check_obj.root_module.addOptions("build_options", build_options);

    const distributed_check_obj = b.addObject(.{
        .name = "jaide-distributed-check",
        .root_source_file = b.path("src/main_distributed_futhark.zig"),
        .target = target,
        .optimize = optimize,
    });
    distributed_check_obj.linkLibC();
    distributed_check_obj.addIncludePath(futhark_include);
    distributed_check_obj.root_module.addOptions("build_options", build_options);

    const check_step = b.step("check", "Semantically analyse every Zig module without linking");
    check_step.dependOn(&semantic_check_obj.step);
    check_step.dependOn(&distributed_check_obj.step);

    const tensor_tests = b.addTest(.{
        .name = "dense-tensor-tests",
        .root_source_file = b.path("src/dense_tensor.zig"),
        .target = target,
        .optimize = optimize,
    });
    tensor_tests.linkLibC();
    b.step("test-dense-tensor", "Test the dense SFD Tensor bridge").dependOn(&b.addRunArtifact(tensor_tests).step);

    const crev_tests = b.addTest(.{
        .name = "crev-tests",
        .root_source_file = b.path("src/test_root_crev.zig"),
        .target = target,
        .optimize = optimize,
    });
    crev_tests.root_module.addOptions("build_options", build_options);
    const run_crev_tests = b.addRunArtifact(crev_tests);
    const test_crev_step = b.step("test-crev", "Test CREV integration, recovery, and persistence");
    test_crev_step.dependOn(&run_crev_tests.step);

    const rsf_substrate_tests = b.addTest(.{
        .name = "rsf-substrate-tests",
        .root_source_file = b.path("src/tests/rsf_substrate_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    rsf_substrate_tests.root_module.addOptions("build_options", build_options);
    rsf_substrate_tests.root_module.addImport("jaide", jaide_mod);
    const run_rsf_substrate_tests = b.addRunArtifact(rsf_substrate_tests);
    const test_rsf_step = b.step("test-rsf", "Run the RSF tensor, causal, and spectral substrate tests");
    test_rsf_step.dependOn(&run_rsf_substrate_tests.step);

    const tokenizer_tests = b.addTest(.{
        .name = "tokenizer-tests",
        .root_source_file = b.path("src/tests/tokenizer_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    tokenizer_tests.linkLibC();
    tokenizer_tests.root_module.addOptions("build_options", build_options);
    tokenizer_tests.root_module.addImport("jaide", jaide_mod);
    const run_tokenizer_tests = b.addRunArtifact(tokenizer_tests);
    const test_tokenizer_step = b.step("test-tokenizer", "Run the Morpho-Graph Tokenizer invariants");
    test_tokenizer_step.dependOn(&run_tokenizer_tests.step);

    const rsf_native_tests = b.addTest(.{
        .name = "rsf-native-tests",
        .root_source_file = b.path("src/tests/rsf_native_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    rsf_native_tests.linkLibC();
    rsf_native_tests.root_module.addOptions("build_options", build_options);
    rsf_native_tests.root_module.addImport("jaide", jaide_mod);
    const run_rsf_native_tests = b.addRunArtifact(rsf_native_tests);
    const test_rsf_native_step = b.step("test-rsf-native", "Run the accel-free RSF-native cross-module invariant suite");
    test_rsf_native_step.dependOn(&run_rsf_native_tests.step);

    const rsf_native_accel_tests = b.addTest(.{
        .name = "rsf-native-accel-tests",
        .root_source_file = b.path("src/tests/rsf_native_accel_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    applyAccel(rsf_native_accel_tests, accel, false);
    const run_rsf_native_accel_tests = b.addRunArtifact(rsf_native_accel_tests);
    const test_rsf_native_accel_step = b.step("test-rsf-native-accel", "Run the accelerator-backed RSF-native invariants (needs the Futhark-generated C)");
    test_rsf_native_accel_step.dependOn(&run_rsf_native_accel_tests.step);

    if (rtl_enabled) {
        const rtl_verilog_step = b.step("rtl-verilog", "Generate Verilog from the Clash RTL modules");
        for ([_][]const u8{ "MemoryArbiter", "RankerCore", "SSISearch" }) |module_name| {
            const clash_step = b.addSystemCommand(&.{
                clash_bin,                                       "--verilog",                                "-isrc/hw/rtl", "-outputdir",
                b.fmt("src/hw/rtl/verilog/{s}", .{module_name}), b.fmt("src/hw/rtl/{s}.hs", .{module_name}),
            });
            rtl_verilog_step.dependOn(&clash_step.step);
        }

        const ghc_step = b.addSystemCommand(&.{
            "ghc",
            "-O2",
            "-dynamic",
            "-shared",
            "-fPIC",
            "-no-hs-main",
            "-flink-rts",
            "-package",
            "clash-prelude",
            "-package",
            "base",
            "-isrc/hw/rtl",
            "-outputdir",
            "src/hw/rtl/build",
            "-hidir",
            "src/hw/rtl/build",
            "src/hw/rtl/MemoryArbiter.hs",
            "src/hw/rtl/RankerCore.hs",
            "src/hw/rtl/SSISearch.hs",
            "src/hw/rtl/RtlExports.hs",
            "src/hw/rtl/rtl_runtime.c",
            "-o",
            "src/hw/rtl/librtl_sim.so",
        });

        const rtl_exe = b.addExecutable(.{
            .name = "jaide-rtl-sim",
            .root_source_file = b.path("src/hw/rtl/rtl_sim_main.zig"),
            .target = target,
            .optimize = optimize,
        });
        rtl_exe.linkLibC();
        rtl_exe.root_module.addOptions("build_options", build_options);
        rtl_exe.root_module.addImport("jaide", jaide_mod);
        rtl_exe.addLibraryPath(b.path("src/hw/rtl"));
        rtl_exe.linkSystemLibrary("rtl_sim");
        rtl_exe.addRPath(b.path("src/hw/rtl"));
        rtl_exe.step.dependOn(&ghc_step.step);

        const rtl_install = b.addInstallArtifact(rtl_exe, .{});

        const rtl_step = b.step("rtl", "Build the Clash RTL library and the RTL simulator");
        rtl_step.dependOn(&rtl_install.step);
    }

    const bench_deps = b.createModule(.{
        .root_source_file = b.path("src/_bench_deps.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_deps.addOptions("build_options", build_options);
    bench_deps.addImport("jaide", jaide_mod);

    const bench_step = b.step("bench", "Run every benchmark");

    const bench_sources = [_]struct {
        name: []const u8,
        path: []const u8,
    }{
        .{ .name = "bench-rsf", .path = "src/bench/bench_rsf.zig" },
        .{ .name = "bench-matmul", .path = "src/bench/bench_matmul.zig" },
        .{ .name = "bench-tensor-ops", .path = "src/bench/bench_tensor_ops.zig" },
        .{ .name = "bench-sfd", .path = "src/bench/bench_sfd.zig" },
    };

    inline for (bench_sources) |source| {
        const executable = b.addExecutable(.{
            .name = source.name,
            .root_source_file = b.path(source.path),
            .target = target,
            .optimize = optimize,
        });
        applyAccel(executable, accel, gpu_enabled);
        executable.root_module.addImport("deps", bench_deps);
        b.installArtifact(executable);

        const run = b.addRunArtifact(executable);
        bench_step.dependOn(&run.step);
    }
}
