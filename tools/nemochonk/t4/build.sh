#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
# Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
if [[ -z ${CUDA_HOME:-} && ! -d /usr/local/cuda && -x $HOME/llm/toolkit/cuda/bin/nvcc ]]; then
    CUDA_HOME=$HOME/llm/toolkit/cuda
fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH:$HOME/llm/toolkit/cmake/bin"
cmake -S . -B build-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75-real -DNC_CUDA_ARCHITECTURES=75-real \
    -DMAYA_ENABLE_CUDA=ON -DMAYA_NEMOCHONK_ONLY=ON \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -march=native" \
    -DCMAKE_CUDA_FLAGS_RELEASE="-O3 -DNDEBUG -Xcompiler=-march=native"
cmake --build build-sm75 -j "${JOBS:-12}" --target maya-nemochonk nc_test_iq_tiers nc_test_iq_gpu nc_test_vision_prefix
build-sm75/nc_test_iq_tiers
build-sm75/nc_test_vision_prefix
