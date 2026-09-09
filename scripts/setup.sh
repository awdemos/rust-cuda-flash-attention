#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

NIGHTLY="nightly-2026-08-28"

echo "=== CUDA Rust demo setup ==="
echo "Detected toolchains:"
rustup toolchain list || true

echo ""
echo "Installing pinned nightly toolchain if missing..."
rustup toolchain install "${NIGHTLY}" --component rust-src,llvm-tools-preview || true

echo ""
echo "Installing cargo-oxide..."
if ! command -v cargo-oxide >/dev/null 2>&1; then
    cargo +"${NIGHTLY}" install --git https://github.com/NVlabs/cuda-oxide.git cargo-oxide
else
    echo "cargo-oxide already installed: $(cargo-oxide --version)"
fi

echo ""
echo "Checking CUDA toolkit..."
if ! "$(dirname "$0")/detect-toolkit.sh"; then
    exit 1
fi

if [ -z "${CUDA_TOOLKIT_PATH:-}" ] && [ -z "${CUDA_HOME:-}" ]; then
    for p in /usr/local/cuda-13.3 /usr/local/cuda-13 /usr/local/cuda; do
        if [ -d "$p" ]; then
            export CUDA_TOOLKIT_PATH="$p"
            echo "Found CUDA toolkit at $p"
            break
        fi
    done
fi

if [ -z "${CUDA_TOOLKIT_PATH:-}${CUDA_HOME:-}" ]; then
    echo "WARNING: no CUDA 13.3+ toolkit found in default locations."
    echo "Install CUDA 13.3 and set CUDA_TOOLKIT_PATH, then re-run."
    exit 1
fi

echo ""
echo "Running cargo oxide doctor..."
cargo +"${NIGHTLY}" oxide doctor

echo ""
echo "Build cutile-rs / tile track on stable Rust:"
cargo build --features tile

echo ""
echo "Build cuda-oxide / simt track on pinned nightly:"
cargo +"${NIGHTLY}" oxide build --manifest-path simt-track/Cargo.toml

echo ""
echo "Run CPU smoke tests:"
cargo test

echo ""
echo "Setup complete. Run:"
echo "  cargo run --features tile"
echo "  cargo +${NIGHTLY} oxide run --manifest-path simt-track/Cargo.toml"
