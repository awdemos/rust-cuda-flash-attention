mod reference;

#[cfg(feature = "tile")]
mod cuda_flash_attention;

#[cfg(feature = "tile")]
mod tile_flash_attention;

#[cfg(feature = "tile")]
mod tile_kernel;

#[cfg(feature = "simt")]
mod simt_kernel;

use std::time::Instant;

fn flash_attention_gflops(seqlen: usize, d: usize, dt: std::time::Duration) -> f64 {
    if dt.as_secs_f64() == 0.0 {
        return 0.0;
    }
    // Approximate FLOPs for causal attention: 2 * seqlen^2 * d (matmuls) +
    // 5 * seqlen^2 (softmax) + 2 * seqlen^2 * d (output matmul).
    let flops = (4.0 * (seqlen as f64).powi(2) * (d as f64)) + (5.0 * (seqlen as f64).powi(2));
    flops / dt.as_secs_f64() / 1e9
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let bench = args.contains(&"--bench".to_string());

    println!("CUDA Rust demo — Fearless Flash Attention");
    println!(
        "Features enabled: tile={}, simt={}",
        cfg!(feature = "tile"),
        cfg!(feature = "simt")
    );

    // CPU-only reference: always works, even without a GPU.
    let n = 1_024usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();

    let t0 = Instant::now();
    let _c_ref = reference::vecadd(&a, &b);
    let cpu_dt = t0.elapsed();
    println!(
        "CPU reference: {} elems in {:?} ({:.2} GB/s)",
        n,
        cpu_dt,
        reference::bandwidth_gb_s(n, cpu_dt)
    );

    #[cfg(feature = "tile")]
    {
        // Warmup: first launch pays for JIT compilation and runtime init.
        let _ = tile_kernel::run_vecadd(&a, &b)?;

        let t0 = Instant::now();
        let c_gpu = tile_kernel::run_vecadd(&a, &b)?;
        let gpu_dt = t0.elapsed();
        let errors = reference::count_errors(&_c_ref, &c_gpu, 1e-5);
        println!(
            "Tile track (cutile-rs): {} errors in {:?} ({:.2} GB/s)",
            errors,
            gpu_dt,
            reference::bandwidth_gb_s(n, gpu_dt)
        );
    }

    #[cfg(feature = "simt")]
    {
        // The SIMT kernel runs in its own process because cargo-oxide needs a
        // different nightly toolchain than the stable cutile track. The
        // simt-track binary verifies itself and prints its own error count.
        let t0 = Instant::now();
        simt_kernel::run_vecadd(&a, &b)?;
        let gpu_dt = t0.elapsed();
        println!(
            "SIMT track wrapper reported in {:?} ({:.2} GB/s)",
            gpu_dt,
            reference::bandwidth_gb_s(n, gpu_dt)
        );
    }

    if !cfg!(feature = "tile") && !cfg!(feature = "simt") {
        println!("\nNo GPU track enabled. Re-run with --features tile or --features simt.");
        println!("See README.md and scripts/setup.sh for toolkit requirements.");
    }

    #[cfg(feature = "tile")]
    {
        // Flash-attention demo: single-head. SEQLEN 128 spans two 64-row
        // blocks so the demo exercises the causal mask across blocks.
        const SEQLEN: usize = 128;
        const D: usize = 32;
        let q: Vec<f32> = (0..SEQLEN * D).map(|i| ((i % 7) as f32) / 7.0).collect();
        let k: Vec<f32> = (0..SEQLEN * D).map(|i| ((i % 11) as f32) / 11.0).collect();
        let v: Vec<f32> = (0..SEQLEN * D).map(|i| ((i % 5) as f32) / 5.0).collect();

        let t0 = Instant::now();
        let fa_gpu = cuda_flash_attention::run_flash_attention_cuda(&q, &k, &v, SEQLEN, D)?;
        let fa_dt = t0.elapsed();
        let fa_cpu = reference::attention_reference(&q, &k, &v, SEQLEN, D);
        let fa_errors = reference::count_errors(&fa_cpu, &fa_gpu, 1e-2);
        println!(
            "CUDA flash-attention: {} errors in {:?} ({:.2} GFLOP/s)",
            fa_errors,
            fa_dt,
            flash_attention_gflops(SEQLEN, D, fa_dt)
        );
    }

    Ok(())
}
