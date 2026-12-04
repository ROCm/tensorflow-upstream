#!/usr/bin/env bash
# Copyright 2020 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ==============================================================================
set -e
set -x

# TF_GPU_COUNT is set by the CI environment. When it is absent, assume a local
# developer run: detect the GPU count with amd-smi (which replaces the
# deprecated rocm-smi CLI as of ROCm 7.14) and build against the locally
# installed ROCm rather than the hermetic CI toolchain, and skip the CI-only
# remote cache.
if [[ -z "${TF_GPU_COUNT}" ]]; then
    ROCM_CONFIG_FLAGS=(--config=rocm_clang_local)
    ROCM_REPO_ENV_FLAGS=(--repo_env=ROCM_PATH="${ROCM_PATH:-/opt/rocm}")
    TF_GPU_COUNT=$(amd-smi list 2>/dev/null | grep -c '^GPU:') || true
    if [[ -z "${TF_GPU_COUNT}" || "${TF_GPU_COUNT}" -eq 0 ]]; then
        TF_GPU_COUNT=1
    fi
else
    ROCM_CONFIG_FLAGS=(--config=rocm_ci_hermetic --config=rocm_cache)
    ROCM_REPO_ENV_FLAGS=(
        --repo_env=ROCM_DISTRO_URL="${ROCM_DISTRO_URL}"
        --repo_env=ROCM_DISTRO_HASH="${ROCM_DISTRO_HASH}"
        --repo_env=ROCM_PATH=""
    )
fi
export TF_GPU_COUNT

# TARGET_ARCHS is likewise set by the CI environment. When it is absent, fall
# back to the gfx target amd-smi reports for the first GPU on this machine.
# Leaving it empty is safe: the ROCm Bazel rules then detect the target with
# rocm_agent_enumerator, whereas a non-gfx value fails the build outright.
if [[ -z "${TARGET_ARCHS}" ]]; then
    TARGET_ARCHS=$(amd-smi static --gpu 0 2>/dev/null \
        | awk '/TARGET_GRAPHICS_VERSION/ {print $NF}') || true
    if [[ -n "${TARGET_ARCHS}" && "${TARGET_ARCHS}" != gfx* ]]; then
        echo "Ignoring unexpected amd-smi TARGET_GRAPHICS_VERSION" \
             "'${TARGET_ARCHS}'; letting rocm_agent_enumerator detect it."
        TARGET_ARCHS=""
    fi
fi
export TARGET_ARCHS

if [[ $TF_GPU_COUNT -lt 4 ]]; then
    echo "Found only ${TF_GPU_COUNT} gpus, multi-gpu tests need atleast 4 gpus."
    exit
fi

N_BUILD_JOBS=$(grep -c ^processor /proc/cpuinfo)
N_TEST_JOBS=1 # run tests serially

echo ""
echo "Bazel will use ${N_BUILD_JOBS} concurrent build job(s) and ${N_TEST_JOBS} concurrent test job(s)."
echo ""

export TF_NEED_ROCM=1

if [ ! -d /tf ];then
    # The bazelrc files expect /tf to exist
    mkdir /tf
fi

# Failing tests:
# //tensorflow/python/distribute:multi_process_runner_test_2gpu TIMEOUT

bazel --bazelrc=tensorflow/tools/tf_sig_build_dockerfiles/devel.usertools/rocm.bazelrc test \
        -k \
        --local_test_jobs=${N_TEST_JOBS} \
        --jobs=${N_BUILD_JOBS} \
        --local_ram_resources=60000 \
        --local_cpu_resources=15 \
        --verbose_failures \
        "${ROCM_CONFIG_FLAGS[@]}" \
        --config=nonpip_multi_gpu \
        --config=sigbuild_local_cache \
        --repo_env="TF_ROCM_AMDGPU_TARGETS=$TARGET_ARCHS" \
        "${ROCM_REPO_ENV_FLAGS[@]}" \
        --dynamic_mode=off
