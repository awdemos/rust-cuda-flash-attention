//! Causality regression for the CUDA flash-attention kernel.
//!
//! The kernel masks `j > row` per block; a previous revision gated that mask
//! on `blockIdx.x == 0`, so every block after the first (rows >= 64) attended
//! to future positions. These tests run at seqlen 128 — two 64-row blocks —
//! so the bug would have been caught.
//!
//! Skips gracefully when no CUDA device/toolkit is available.

use cuda_rust_demo::{cuda_flash_attention::run_flash_attention_cuda, reference};

fn gpu_available() -> bool {
    unsafe {
        if cuda_bindings::cuInit(0) != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
            return false;
        }
        let mut dev: cuda_bindings::CUdevice = std::mem::zeroed();
        cuda_bindings::cuDeviceGet(&mut dev, 0) == cuda_bindings::cudaError_enum_CUDA_SUCCESS
    }
}

/// Run the kernel, skipping (not failing) when a co-tenant workload has the
/// shared device out of memory.
fn run_or_skip(q: &[f32], k: &[f32], v: &[f32], n: usize, d: usize) -> Option<Vec<f32>> {
    match run_flash_attention_cuda(q, k, v, n, d) {
        Ok(out) => Some(out),
        Err(e) if e.to_string().contains("OUT_OF_MEMORY") => {
            eprintln!("skip: GPU out of memory (shared device)");
            None
        }
        Err(e) => panic!("kernel run failed: {e}"),
    }
}

#[test]
fn kernel_matches_causal_reference_across_blocks() {
    if !gpu_available() {
        eprintln!("skip: no CUDA device available");
        return;
    }
    let n = 128usize; // two 64-row blocks
    let d = 4usize;
    let q: Vec<f32> = (0..n * d).map(|i| ((i * 37 % 23) as f32 - 11.0) / 11.0).collect();
    let k: Vec<f32> = (0..n * d).map(|i| ((i * 53 % 19) as f32 - 9.0) / 9.0).collect();
    let v: Vec<f32> = (0..n * d).map(|i| ((i * 17 % 29) as f32 - 14.0) / 14.0).collect();

    let gpu = match run_or_skip(&q, &k, &v, n, d) {
        Some(out) => out,
        None => return,
    };
    let cpu = reference::attention_reference(&q, &k, &v, n, d);
    let bad = reference::count_errors(&cpu, &gpu, 1e-2);
    assert_eq!(bad, 0, "kernel disagrees with causal reference at seqlen={n}");
}

#[test]
fn kernel_is_strictly_causal_uniform_scores() {
    if !gpu_available() {
        eprintln!("skip: no CUDA device available");
        return;
    }
    // q = k = 0 -> every allowed score is 0 -> uniform softmax over j <= i.
    // With v[j] = j (per head), row i must equal mean(0..=i) = i/2 exactly.
    // A non-causal kernel would average over all 128 positions instead.
    let n = 128usize;
    let d = 4usize;
    let q = vec![0.0f32; n * d];
    let k = vec![0.0f32; n * d];
    let v: Vec<f32> = (0..n).flat_map(|j| vec![j as f32; d]).collect();

    let out = match run_or_skip(&q, &k, &v, n, d) {
        Some(out) => out,
        None => return,
    };
    for i in 0..n {
        let expect = i as f32 / 2.0;
        for h in 0..d {
            let got = out[i * d + h];
            assert!(
                (got - expect).abs() < 1e-3,
                "row {i} head {h}: got {got}, expected {expect} (causal mean)"
            );
        }
    }
}