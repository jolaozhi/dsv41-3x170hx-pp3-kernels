#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Clean-room CPU-only builder for all 5 winning patches against the pinned
# AlexBrandes/cmp170hx-deepseek-v41-flash Docker image.
#
# Output: ./dist/ containing:
#   - _exl3_C.abi3.so          (Patch 01)
#   - exl3_i8_lab.so           (Patch 03)
#   - sparse_mla.so            (Patch 05)
#   - dense_w8.py              (Patch 03)
#   - quant.py                 (Patch 03)
#   - sm80_index_scores.py     (Patch 02)
#   - sm80_attn_core.py        (Patch 04)
#   - sm80_attn_pipeline.py    (Patch 04)
#
# Usage:
#   bash ./scripts/build_all.sh
#   IMAGE=<custom-tag> bash ./scripts/build_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-ghcr.io/alexbrandes/cmp170hx-dsv41-flash-a4nx@sha256:9baebc44b7711c988187b3b6fc85a58a163cfc2b4e547983629dab7342c38a3e}"
DIST="$ROOT/dist"
mkdir -p "$DIST"

echo "=== Building clean-room artifacts from $IMAGE (CPU-only) ==="
docker run --rm --network none \
  -e NVIDIA_VISIBLE_DEVICES=void \
  -e HOME=/tmp \
  -e TORCH_CUDA_ARCH_LIST=8.0 \
  --user "$(id -u):$(id -g)" \
  -v "$ROOT/patches:/patches:ro" \
  -v "$DIST:/dist" \
  --entrypoint= \
  "$IMAGE" bash -euo pipefail -c '
WORK=/tmp/dsv41_pp3_build
rm -rf "$WORK"
mkdir -p "$WORK"
cp -a /opt/vllm-cmp170hx/csrc "$WORK/csrc"
mkdir -p "$WORK/vllm_cmp170hx/kernels/exl3" "$WORK/vllm_cmp170hx/models/deepseek_v41/ops"
V=/opt/venv/lib/python3.12/site-packages/vllm_cmp170hx
cp "$V/kernels/exl3/dense_w8.py" "$V/kernels/exl3/quant.py" "$WORK/vllm_cmp170hx/kernels/exl3/"
cp "$V/models/deepseek_v41/ops/sm80_index_scores.py" \
   "$V/models/deepseek_v41/ops/sm80_attn_core.py" \
   "$V/models/deepseek_v41/ops/sm80_attn_pipeline.py" \
   "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/"

cd "$WORK"
for p in /patches/0*.patch; do
  echo "Applying $(basename "$p")..."
  patch -p1 --batch --forward -r - < "$p"
done

PY=$(command -v python3)
SP=$($PY -c "import site;print(site.getsitepackages()[0])")
TI="$SP/torch/include"
ABI=$($PY -c "import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
echo "Toolchain: $(nvcc --version | tail -1) | torch $($PY -c "import torch;print(torch.__version__)") | ABI=$ABI"

echo "--- [1/4] Python syntax check ---"
$PY -m py_compile \
  "$WORK/vllm_cmp170hx/kernels/exl3/dense_w8.py" \
  "$WORK/vllm_cmp170hx/kernels/exl3/quant.py" \
  "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_index_scores.py" \
  "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_attn_core.py" \
  "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_attn_pipeline.py"
echo "py_compile OK"

echo "--- [2/4] Building _exl3_C.abi3.so (Patch 01) ---"
$PY "$WORK/csrc/exl3/build_standalone.py" --out /dist --build-dir /tmp/build_exl3
if [ ! -s /dist/_exl3_C.abi3.so ]; then
  echo "ERROR: _exl3_C.abi3.so was not produced" >&2
  exit 1
fi
echo "_exl3_C spills (non-zero STACK kernels / total bytes):"
cuobjdump --dump-resource-usage /dist/_exl3_C.abi3.so | grep -cE "STACK:[1-9]" || true
cuobjdump --dump-resource-usage /dist/_exl3_C.abi3.so | grep -oE "STACK:[1-9][0-9]*" | cut -d: -f2 | awk "{s+=\$1} END{print \"  total_stack_bytes=\" s+0}" || true

echo "--- [3/4] Building exl3_i8_lab.so (Patch 03) ---"
nvcc -O3 -std=c++20 -gencode=arch=compute_80,code=sm_80 --expt-relaxed-constexpr -DNDEBUG \
  -Xcompiler -fPIC -shared \
  -isystem "$TI" -isystem "$TI/torch/csrc/api/include" -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  -L"$SP/torch/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch \
  -I"$WORK/csrc/exl3/lab_once" -I"$WORK/csrc/exl3" \
  "$WORK/csrc/exl3/lab_once/exl3_i8_lab.cu" \
  -o /dist/exl3_i8_lab.so
echo "exl3_i8_lab spills (non-zero STACK count):"
cuobjdump --dump-resource-usage /dist/exl3_i8_lab.so | grep -B 1 -E "STACK:[1-9]" || echo "  ALL STACK:0"

echo "--- [4/4] Building sparse_mla.so (Patch 05) ---"
nvcc -O3 -std=c++20 -gencode=arch=compute_80,code=sm_80 --expt-relaxed-constexpr -DNDEBUG \
  -Xcompiler -fPIC -shared \
  -isystem "$TI" -isystem "$TI/torch/csrc/api/include" -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  -L"$SP/torch/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch \
  "$WORK/csrc/dsv41_mla/sparse_mla_sm80.cu" \
  -o /dist/sparse_mla.so
echo "sparse_mla spills (non-zero STACK count):"
cuobjdump --dump-resource-usage /dist/sparse_mla.so | grep -B 1 -E "STACK:[1-9]" || echo "  ALL STACK:0"

# Copy patched Python files to /dist
cp -f "$WORK/vllm_cmp170hx/kernels/exl3/dense_w8.py" /dist/
cp -f "$WORK/vllm_cmp170hx/kernels/exl3/quant.py" /dist/
cp -f "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_index_scores.py" /dist/
cp -f "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_attn_core.py" /dist/
cp -f "$WORK/vllm_cmp170hx/models/deepseek_v41/ops/sm80_attn_pipeline.py" /dist/
chmod 755 /dist/*.so
chmod 644 /dist/*.py

echo "=== Build complete: /dist ==="
ls -lh /dist
sha256sum /dist/*
'
