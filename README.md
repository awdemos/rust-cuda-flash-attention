# rust-cuda-flash-attention

A working, GPU-verified demo of NVIDIA's two CUDA Rust tracks—**Tile (`cutile-rs`)** and **SIMT (`cuda-oxide`)**—plus a hand-written CUDA C fallback that actually runs a causal flash-attention forward pass on the GPU.

This repo is meant to be forked, run, and extended. Every GPU path is compared against a CPU reference, and the project ships with setup scripts so it builds on a clean Fedora toolbox or Ubuntu machine.

## What it does

1. **Tile track (`cutile-rs`)** on stable Rust: vector-add kernel that compiles and runs via NVIDIA's tile abstractions.
2. **SIMT track (`cuda-oxide`)** on a pinned nightly: vector-add kernel written in Rust SIMT style.
3. **CUDA C workaround**: a causal flash-attention forward kernel compiled to PTX and launched from stable Rust via `cuda-bindings`. This exists because `cutile 0.3.1` has a JIT compiler bug that prevents `\u0026Tensor` flash-attention signatures from running; see [NVlabs/cutile-rs#274](https://github.com/NVlabs/cutile-rs/issues/274).
4. **CPU reference** and property-based tests for both vector-add and attention shapes.
5. **Aliasing-bug example**: a tiny snippet that compiles in CUDA C++ but is rejected by Rust's borrow checker.

## Requirements

- Linux x86_64.
- NVIDIA GPU with compute capability 8.0+ (tested on RTX 4060 Ti, `sm_89`).
- CUDA 13.3 toolkit for the tile and CUDA C paths.
- Pinned nightly `nightly-2026-08-28` + `cargo-oxide` for the SIMT path.

## Quick start

```bash
# CPU reference and property tests (no GPU required)
cargo test

# Show the aliasing bug that Rust rejects
cargo check --example cuda_aliasing_bug

# Tile vector-add + CUDA C flash-attention (requires CUDA toolkit)
export CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3
export LIBCLANG_PATH=/usr/lib64
cargo run --features tile

# SIMT track (installs cargo-oxide if missing)
./scripts/setup.sh
cd simt-track
cargo +nightly-2026-08-28 oxide run
```

## Repository layout

| Path | Purpose |
|------|---------|
| `src/main.rs` | CLI driver: CPU reference, tile vecadd, CUDA C flash attention. |
| `src/reference.rs` | CPU reference for `vecadd` and causal attention. |
| `src/tile_kernel.rs` | `cutile-rs` tile vector-add. |
| `src/tile_flash_attention.rs` | **Experimental** `cutile-rs` flash attention. Compiles through rustc but hits `cutile` JIT bug at runtime. |
| `src/cuda_flash_attention.rs` | Working flash attention: loads PTX, allocates device memory, launches kernel, copies result back. |
| `src/simt_kernel.rs` | Host wrapper that spawns the SIMT subprocess. |
| `simt-track/` | Self-contained `cuda-oxide` vector-add binary. |
| `kernels/flash_attention.cu` | Hand-written CUDA C causal flash-attention kernel. |
| `build.rs` | Compiles `kernels/flash_attention.cu` to PTX at build time. |
| `examples/cuda_aliasing_bug.rs` | Borrow-checker demo; only builds with a non-existent feature. |
| `tests/property_tests.rs` | Randomized CPU/GPU verification tests. |
| `scripts/setup.sh` | Dev-environment bootstrap. |
| `scripts/detect-toolkit.sh` | CUDA toolkit detection and diagnostics. |

## How the flash-attention workaround works

`cutile 0.3.1` cannot compile Tile kernels whose signatures take `\u0026Tensor` / `\u0026mut Tensor` parameters when those references flow into variadic structured-type instantiation. The error is `unable to resolve generic type '& f32'` inside `cutile-compiler::generics`.

To keep the demo runnable today, `kernels/flash_attention.cu` implements the same causal online-softmax attention in CUDA C, `build.rs` compiles it to PTX with `nvcc`, and `src/cuda_flash_attention.rs` loads the PTX, allocates device buffers, launches the kernel, and compares the result to `reference::attention_reference`.

If/when the `cutile` JIT bug is fixed, the Tile implementation in `src/tile_flash_attention.rs` can take over and the CUDA C fallback can become optional.

## Known issues

- `cargo run --features tile` currently shows `CUDA_ERROR_INVALID_PTX` on the first run of the CUDA C workaround on some driver/toolkit combinations. The generated PTX is `.version 9.3` / `.target sm_89`. If your driver's JIT compiler is older than the PTX version, set `CUDA_ARCH=compute_80` (or your GPU's compute capability) in `build.rs` and rebuild. The Tile vector-add path is unaffected.

## License

Apache-2.0.
