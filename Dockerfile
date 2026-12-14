# syntax=docker/dockerfile:1.7
FROM eugr/spark-vllm:latest

# Bake everything that saves cold-boot time on DGX Spark (GB10 / sm_121a):
#  1. High-throughput download tooling (hf-xet + aria2 + rsync + jq)
#  2. 1-line SmemAllocator fix for Qwen4-35B on cutlass-dsl 4.7.0
#  3. qwen4-dflash-plugin (DFlash2 speculative decoding for Qwen4-35B)
#  4. Unified baked runtime env (AOT compile, Rust frontend, sm_121a)
#  5. Lightweight 575 MB DFlash2 drafter baked in (optional build arg)
#  6. Pre-compiled sm_121a kernel caches from baked-cache/ so the box never
#     JIT-compiles FlashInfer / CuTe-DSL / Triton / torchinductor kernels.

ENV CUTE_DSL_ARCH=sm_121a \
    OMP_NUM_THREADS=4 \
    MAX_JOBS=4 \
    VLLM_USE_RUST_FRONTEND=1 \
    VLLM_USE_AOT_COMPILE=1 \
    VLLM_USE_MEGA_AOT_ARTIFACT=1 \
    VLLM_USE_V1=1 \
    VLLM_DISABLE_COMPILE_CACHE=0 \
    FLASHINFER_DISABLE_VERSION_CHECK=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_XET_NUM_CONCURRENT_RANGE_GETS=32 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends aria2 rsync jq git curl psmisc procps && \
    rm -rf /var/lib/apt/lists/*

# 1-line fix: cutlass.memory.SmemAllocator -> cutlass.utils.SmemAllocator (cutlass-dsl 4.7.0)
RUN sed -i 's/cutlass\.memory\.SmemAllocator/cutlass.utils.SmemAllocator/g' \
      /usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py || true

# Install qwen4-dflash-plugin directly into site-packages
RUN git clone --depth 1 https://github.com/sunshinejnjn/qwen4-sm121a-native.git /opt/qwen4-sm121a-native && \
    pip install --no-cache-dir --no-deps --no-build-isolation /opt/qwen4-sm121a-native/plugin && \
    rm -rf /opt/qwen4-sm121a-native/.git

# Pre-bake the tiny 575 MB DFlash2 drafter so cold boot skips pulling it
ARG BAKE_DRAFTER=1
RUN if [ "$BAKE_DRAFTER" = "1" ]; then \
      mkdir -p /opt/baked-models/qwen4-35b-drafter && \
      hf download jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim \
        --local-dir /opt/baked-models/qwen4-35b-drafter && \
      rm -rf /opt/baked-models/qwen4-35b-drafter/.cache; \
    fi

# Prebaked sm_121a kernel caches (tarball is attached to the cache-v1 release
# and unpacked into baked-cache/ by the workflow before this build).
# Tarball layout mirrors the container root: root/.cache/..., root/.triton/..., root/.nv/ComputeCache/...
COPY baked-cache/ /tmp/baked-cache/
RUN cp -a /tmp/baked-cache/. / && rm -rf /tmp/baked-cache

# Verify imports & plugins at build time
RUN python3 -c "\
import vllm, importlib.metadata as m; \
print('vLLM:', vllm.__version__); \
assert m.distribution('qwen4-dflash-plugin'); \
print('qwen4-dflash-plugin: OK')"
