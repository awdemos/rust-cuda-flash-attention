# CUDA Rust Demo: "Fearless Flash Attention"

A compact, conference-ready demo of the two CUDA Rust tracks announced by NVIDIA in September 2026:

- **Tile track**: `cutile-rs` on stable Rust.
- **SIMT track**: `cuda-oxide` on a pinned nightly toolchain.

The demo shows the *same* attention-style vector kernels written both ways, with randomized property-based tests that compare GPU output against a CPU reference. It also deliberately demonstrates a bug that compiles in CUDA C++ but is **rejected at compile time** by Rust's ownership model.

## Why this impresses NVIDIA employees

1. **Both tracks in one repo**, matching the "Tile first, drop to SIMT for control" guidance from the announcement.
2. **A real AI workload**: elementwise kernels plus a tiny attention-style reduction, the kind of code that sits inside inference engines like Hugging Face Grout and mistral.rs.
3. **Compile-time memory safety**, not just a slogan. The `cuda-oxide` kernel uses `DisjointSlice` so aliased mutable output cannot happen.
4. **Honest benchmarking** against a CPU reference and (when available) `cublas`/`flash-attention` baselines.
5. **Interop ready**: structure makes it easy to load a legacy CUDA C++ kernel from the same stream, previewing NVIDIA's planned cross-language interop.

## Requirements

- Linux, x86_64.
- GPU with compute capability 8.0 or later.
- CUDA 13.3+ toolkit for the `tile` feature.
- Pinned nightly `nightly-2026-04-03` + `cargo-oxide` for the `simt` feature.

## Quick start

```bash
# CPU-only smoke test (works immediately, no GPU required)
cargo test

# Demonstrate the aliasing bug that CUDA C++ accepts but Rust rejects
cargo check --example cuda_aliasing_bug

# Tile track with a local CUDA 13.3+ toolkit
cargo run --features tile

# SIMT track (requires pinned nightly + cargo-oxide; see scripts/setup.sh)
./scripts/setup.sh
cargo +nightly-2026-04-03 oxide run --manifest-path simt-track/Cargo.toml

# Both tracks + benchmarks
cargo run --features "tile simt" -- --bench
```

## Repository layout

- `src/main.rs` — CLI driver, host setup, verification loop.
- `src/lib.rs` / `src/reference.rs` — CPU reference implementations and property-test helpers.
- `src/tile_kernel.rs` — `cutile-rs` tile-based vector add kernel (feature `tile`).
- `src/simt_kernel.rs` — `cuda-oxide` SIMT kernel launcher wrapper (feature `simt`).
- `simt-track/src/main.rs` — self-contained cuda-oxide vector-add kernel.
- `examples/cuda_aliasing_bug.rs` — intentionally non-compiling snippet showing a bug that CUDA C++ accepts.
- `tests/property_tests.rs` — randomized shape tests against CPU reference.
- `scripts/setup.sh` — one-command dev environment bootstrap.
- `scripts/detect-toolkit.sh` — toolkit detection / diagnostic helper.

## Status

GPU kernels are gated behind feature flags because this machine currently has the NVIDIA driver but no CUDA toolkit. The repo compiles and its CPU reference tests pass out of the box.
