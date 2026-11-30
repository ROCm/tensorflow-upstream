load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//xla/tsl:tsl.bzl", "if_google")
load("//xla/tsl:tsl.default.bzl", "get_compatible_with_portable")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = [
        "//xla/backends/autotuner:__subpackages__",
        "//xla/backends/gpu:__pkg__",
        "//xla/backends/gpu/hlo/transforms:__subpackages__",
        "//xla/service/gpu:__subpackages__",
    ],
    licenses = ["notice"],
)

package_group(
    name = "friends",
    includes = [
        "//xla:friends",
    ],
)

cc_library(
    name = "gpu_codegen_backend",
    hdrs = ["gpu_codegen_backend.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:gpu_codegen_backend"],
)

cc_library(
    name = "block_level_emitter",
    hdrs = ["block_level_emitter.h"],
    tags = [
        "gpu",
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:block_level_emitter"],
)

cc_library(
    name = "tensor_ir",
    hdrs = ["tensor_ir.h"],
    tags = [
        "gpu",
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:tensor_ir"],
)

cc_library(
    name = "cublaslt",
    hdrs = ["cublaslt.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:cublaslt"],
)

cc_library(
    name = "cudnn",
    hdrs = ["cudnn.h"],
    tags = [
        "cuda-only",
        "gpu",
<<<<<<< HEAD
    ],
    deps = [
        ":gpu_codegen_backend",
        "//xla:autotuning_proto_cc",
        "//xla:literal_util",
        "//xla:shape_util",
        "//xla:status_macros",
        "//xla:util",
        "//xla:xla_data_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/autotuner:backends_proto_cc",
        "//xla/backends/autotuner:codegen_backend",
        "//xla/backends/gpu/target_config",
        "//xla/backends/gpu/transforms:block_scaling_rewriter",
        "//xla/backends/gpu/transforms:cudnn_fusion_compiler",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/utils:hlo_query",
        "//xla/service:algorithm_util",
        "//xla/service:compiler",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:cublas_cudnn",
        "//xla/service/gpu:cudnn_support_utils",
        "//xla/service/gpu:gpu_conv_runner",
        "//xla/service/gpu:ir_emission_utils",
        "//xla/service/gpu:stream_executor_util",
        "//xla/stream_executor:device_address",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:dnn",
        "//xla/stream_executor:engine_options",
        "//xla/stream_executor:stream",
        "//xla/stream_executor:stream_executor_address_allocator",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

xla_test(
    name = "cudnn_test",
    srcs = ["cudnn_test.cc"],
    backends = [
        "a100",
        "h100",
        "b200",
    ],
    tags = [
        "cuda-only",
        "no_mac",
    ],
    use_legacy_runtime = True,
    deps = [
        ":cudnn",
        ":fission_backend",
        "//xla:autotuning_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/autotuner:codegen_backend",
        "//xla/backends/gpu/codegen/emitters:mlir_kernel_emitter",
        "//xla/backends/gpu/target_config",
        "//xla/backends/gpu/transforms:block_scaling_rewriter",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/pass:hlo_pass_pipeline",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:platform_util",
        "//xla/service/gpu:alias_info",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:cublas_cudnn",
        "//xla/service/gpu:ir_emission_utils",
        "//xla/service/gpu:mlir_context_pool",
        "//xla/service/gpu:nvptx_compiler_impl",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/stream_executor/cuda:cudnn_plugin",
        "//xla/tsl/protobuf:dnn_proto_cc",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
=======
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:cudnn"],
>>>>>>> upstream/master
)

cc_library(
    name = "triton",
    hdrs = ["triton.h"],
    tags = [
        "gpu",
<<<<<<< HEAD
        "no_mac",
    ],
    use_legacy_runtime = True,
    deps = [
        ":triton",
        "//xla:autotuning_proto_cc",
        "//xla:xla_proto_cc",
        "//xla/backends/autotuner:codegen_backend",
        "//xla/backends/gpu/codegen/emitters:mlir_kernel_emitter",
        "//xla/backends/gpu/target_config",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/service:executable",
        "//xla/service:hlo_module_config",
        "//xla/service:platform_util",
        "//xla/service/gpu:alias_info",
        "//xla/service/gpu:backend_configs_cc",
        "//xla/service/gpu:gpu_device_info_for_tests",
        "//xla/service/gpu:ir_emission_utils",
        "//xla/service/gpu:mlir_context_pool",
        "//xla/stream_executor:device_description",
        "//xla/stream_executor:device_description_proto_cc",
        "//xla/stream_executor:platform",
        "//xla/stream_executor:stream_executor_h",
        "//xla/stream_executor/cuda:cuda_compute_capability",
        "//xla/tsl/platform:env",
        "//xla/tsl/testing:temporary_directory",
        "//xla/tsl/util/proto:proto_matchers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:path",
    ],
=======
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:triton"],
>>>>>>> upstream/master
)

cc_library(
    name = "gpu_profiler",
    hdrs = ["gpu_profiler.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:gpu_profiler"],
)

cc_library(
    name = "native_emitter",
    hdrs = ["native_emitter.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:native_emitter"],
)

cc_library(
    name = "factory_cuda",
    tags = [
        "cuda-only",
        "gpu",
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:factory_cuda"],
)

cc_library(
    name = "hipblaslt",
    hdrs = ["hipblaslt.h"],
    tags = [
        "gpu",
        "rocm-only",
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:hipblaslt"],
)

cc_library(
    name = "factory_rocm",
    tags = [
        "gpu",
        "rocm-only",
    ] + if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:factory_rocm"],
)

cc_library(
    name = "factory",
    hdrs = ["factory.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:factory"],
)

cc_library(
    name = "legacy_cache",
    hdrs = ["legacy_cache.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:legacy_cache"],
)

cc_library(
    name = "fission_backend",
    hdrs = ["fission_backend.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:fission_backend"],
)

cc_library(
    name = "miopen",
    hdrs = ["miopen.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:miopen"],
)

alias(
    name = "autotuner_main",
    actual = "//xla/backends/gpu/core/autotuner:autotuner_main",
    tags = if_google(["avoid_dep"]),
)

cc_library(
    name = "autotuner_status_key",
    hdrs = ["autotuner_status_key.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:autotuner_status_key"],
)

cc_library(
    name = "autotune_cache_key",
    hdrs = ["autotune_cache_key.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:autotune_cache_key"],
)

cc_library(
    name = "autotuner_cache",
    hdrs = ["autotuner_cache.h"],
    compatible_with = get_compatible_with_portable(),
    tags = if_google(["avoid_dep"]),
    visibility = [":friends"],
    deps = ["//xla/backends/gpu/core/autotuner:autotuner_cache"],
)

cc_library(
    name = "redzone_buffers",
    hdrs = ["redzone_buffers.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:redzone_buffers"],
)

cc_library(
    name = "gpu_default_backend_policy",
    hdrs = ["gpu_default_backend_policy.h"],
    tags = if_google(["avoid_dep"]),
    deps = ["//xla/backends/gpu/core/autotuner:gpu_default_backend_policy"],
)
