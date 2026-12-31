# rust-cuda-flash-attention

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

A Rust demo that runs a causal flash-attention forward pass on an NVIDIA GPU through three routes: NVIDIA's `cutile` tile API on stable Rust, a `cuda-oxide` SIMT binary under a pinned nightly toolchain, and a hand-written CUDA C kernel compiled to PTX and launched from Rust via `cuda-bindings`. Every GPU result is compared against a CPU reference implementation.

Note: the repository is named `rust-cuda-flash-attention`, but the Cargo package and binary are both called `cuda-rust-demo`.

## Terminology

- **SIMT** (single instruction, multiple threads): the per-thread programming model that CUDA C and `cuda-oxide` expose.
- **Tile**: the block-level abstraction in NVIDIA's `cutile-rs` crate, where you describe work over whole tiles rather than individual threads.
- **PTX** (Parallel Thread Execution): NVIDIA's virtual instruction set. `nvcc` compiles CUDA C to PTX, and the driver's JIT (just in time) compiler turns PTX into machine code for your GPU at load time.
- **Compute capability**: the GPU architecture generation number, written as `sm_89` for Ada-class parts. Kernels must be built for a target your driver can JIT.

## What it does

1. **Tile track (`cutile-rs`)** on stable Rust: a vector-add kernel compiled and launched through NVIDIA's tile abstractions.
2. **SIMT track (`cuda-oxide`)** on a pinned nightly: a vector-add kernel written in Rust SIMT style, living in its own crate under `simt-track/`.
3. **CUDA C fallback**: a causal flash-attention forward kernel in `kernels/flash_attention.cu`, compiled to PTX at build time and launched from stable Rust through `cuda-bindings`. This path exists because `cutile 0.3` has a JIT compiler bug that blocks `&Tensor` flash-attention signatures from running; see [NVlabs/cutile-rs#274](https://github.com/NVlabs/cutile-rs/issues/274).
4. **CPU reference** in `src/reference.rs` for both vector-add and causal attention, used to check GPU output.
5. **Property tests** in `tests/property_tests.rs` over randomized inputs.
6. **Aliasing example** in `examples/cuda_aliasing_bug.rs`, a small snippet that shows a borrow-checker rejection on the Rust side.

## Requirements

- Linux on x86_64.
- Rust via rustup. The main crate declares `rust-version = "1.89"` and edition 2024.
- An NVIDIA GPU and driver. The original author reported results on an RTX 4060 Ti (`sm_89`); other compute capabilities should work but are not guaranteed.
- CUDA toolkit with `nvcc` on `PATH`, since `build.rs` invokes it to compile the kernel to PTX. The author used CUDA 13.3.
- `libclang` available to the build. Set `LIBCLANG_PATH` to the directory holding the shared library on your distribution; `/usr/lib64` is a Fedora-style path and will differ elsewhere.
- For the SIMT track only: the nightly toolchain pinned in `simt-track/rust-toolchain.toml` and `cargo-oxide`.

## Quick start

```bash
# Property tests over the CPU reference
cargo test

# Tile vector-add plus the CUDA C flash-attention path (needs the CUDA toolkit)
export CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3
export LIBCLANG_PATH=/usr/lib64   # adjust for your distro
cargo run --features tile

# SIMT track: setup.sh installs cargo-oxide if it is missing
./scripts/setup.sh
cd simt-track
cargo run
```

Inside `simt-track/`, `rust-toolchain.toml` pins the nightly, so plain `cargo` picks it up once rustup has installed it. If you invoke the toolchain explicitly, use the date from that file.

`cargo test` covers `tests/property_tests.rs`, which exercises the CPU reference. `tests/cuda_causal.rs` covers the CUDA path and needs a GPU and toolkit.

The `simt` feature in `Cargo.toml` is an empty marker that keeps SIMT-specific code out of stable builds; it does not enable the `simt-track` crate, which is excluded from the workspace.

## Repository layout

| Path | Purpose |
|------|---------|
| `src/main.rs` | CLI driver: CPU reference, tile vector-add, CUDA C flash attention. |
| `src/reference.rs` | CPU reference for vector-add and causal attention. |
| `src/tile_kernel.rs` | `cutile-rs` tile vector-add. |
| `src/tile_flash_attention.rs` | Experimental `cutile-rs` flash attention. Compiles through rustc but hits the `cutile` JIT bug at runtime. |
| `src/cuda_flash_attention.rs` | Loads the PTX, allocates device memory, launches the kernel, copies the result back. |
| `src/simt_kernel.rs` | Host wrapper that spawns the SIMT subprocess. |
| `simt-track/` | Self-contained `cuda-oxide` vector-add binary with its own toolchain pin. |
| `kernels/flash_attention.cu` | Hand-written CUDA C causal flash-attention kernel. |
| `build.rs` | Compiles `kernels/flash_attention.cu` to PTX with `nvcc` at build time. |
| `examples/cuda_aliasing_bug.rs` | Borrow-checker demo. Declared with `required-features = ["never"]`, a feature that does not exist, so Cargo skips it in normal builds; read the file to see the case. |
| `tests/property_tests.rs` | Randomized verification tests. |
| `tests/cuda_causal.rs` | Causal-attention test against the CUDA path. |
| `scripts/setup.sh` | Development environment bootstrap. |
| `scripts/detect-toolkit.sh` | CUDA toolkit detection and diagnostics. |

## How the flash-attention workaround works

`cutile 0.3` cannot compile tile kernels whose signatures take `&Tensor` or `&mut Tensor` parameters when those references flow into variadic structured-type instantiation. The failure surfaces as `unable to resolve generic type '& f32'` inside `cutile-compiler::generics`.

To keep the demo runnable, `kernels/flash_attention.cu` implements the same causal online-softmax attention in CUDA C, `build.rs` compiles it to PTX with `nvcc`, and `src/cuda_flash_attention.rs` loads that PTX, allocates device buffers, launches the kernel, and compares the output to `reference::attention_reference`.

If the `cutile` JIT bug is fixed upstream, `src/tile_flash_attention.rs` can take over and the CUDA C path can become optional.

## Known issues

- On some driver and toolkit combinations the first run of the CUDA C path reports `CUDA_ERROR_INVALID_PTX`. This is a mismatch between the PTX version baked in at build time and what your driver's JIT compiler accepts. Rebuild the kernel for your GPU's compute capability; `build.rs` is where the `nvcc` target is set. The tile vector-add path is unaffected.

## License

See the `LICENSE` file at the repository root.

---

## Related books

- **[CUDA Rust in Practice](https://leanpub.com/cuda-rust-in-practice)** by Andrew White: safe SIMT and tensor tile programming in Rust with `cuda-oxide` and `cuTile-rs`, from threads, blocks, and shared memory to reductions, softmax, and attention kernels. [Read the free sample](https://leanpub.com/read/cuda-rust-in-practice).
- **[Managing Linux NVIDIA Drivers](https://leanpub.com/managing-linux-nvidia-drivers)** by Andrew White: a practical field guide to Linux NVIDIA driver installation, kernel modules, Secure Boot MOK signing, Wayland and power management, optimization, and GPU diagnostics. [Read the free sample](https://leanpub.com/read/managing-linux-nvidia-drivers).

## Companion book

This project is related to *CUDA Rust in Practice* by Andrew White (Rust GPU kernels with cuda-oxide and cutile-rs):

- Companion repo: https://github.com/awdemos/cuda-rust-in-practice
- Book on Leanpub (free short sample available): https://leanpub.com/cuda-rust-in-practice
