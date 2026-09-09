#!/usr/bin/env bash
# Minimal CUDA toolkit shim for systems that have the driver + runtime libs
# but not the full CUDA toolkit headers. This is NOT a replacement for CUDA 13.3.
# It only documents what `cuda-bindings` needs to build `cutile`.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHIM="${ROOT}/vendor/cuda-toolkit-shim"

mkdir -p "${SHIM}/include" "${SHIM}/lib64"

# If a real toolkit exists, prefer it.
for p in /usr/local/cuda-13.3 /usr/local/cuda-13 /usr/local/cuda; do
    if [ -d "$p" ]; then
        echo "Real toolkit found at $p; no shim needed."
        exit 0
    fi
done

# System driver provides libcuda.so and sometimes libcudart.so.
# The cutile build expects nvrtc/nvJitLink/cudart headers; we cannot synthesize
# them safely, so this shim just prints a clear diagnostic.
cat > "${SHIM}/README.txt" <<'EOF'
This directory is a placeholder.

A full CUDA 13.3+ toolkit is required to build the tile/simt GPU kernels.
Install it from https://developer.nvidia.com/cuda-downloads and set:

    export CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3

Then re-run scripts/setup.sh.
EOF

echo "No CUDA toolkit detected. Created shim at ${SHIM}/README.txt"
echo "Please install CUDA 13.3+ and set CUDA_TOOLKIT_PATH."
exit 1
