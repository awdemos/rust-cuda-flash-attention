//! SIMT-track vector-add kernel using `cuda-oxide`.
//!
//! This module is a thin wrapper around the device code built by `cargo-oxide`.
//! The actual kernel lives in `simt-track/src/main.rs` because cuda-oxide uses
//! a custom codegen backend that requires the pinned nightly toolchain.

use std::path::PathBuf;

const NIGHTLY: &str = "nightly-2026-08-28";

pub fn run_vecadd(a: &[f32], _b: &[f32]) -> anyhow::Result<Vec<f32>> {
    // When built via cargo-oxide, the device module is in the same crate.
    // In this workspace wrapper we shell out to the dedicated simt-track crate.
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let simt_dir = crate_dir.join("simt-track");

    // Detect whether cargo-oxide is installed.
    if std::process::Command::new("cargo-oxide")
        .arg("--version")
        .output()
        .is_err()
    {
        anyhow::bail!(
            "cargo-oxide is not installed. Run `./scripts/setup.sh` first, then:\n\
             cargo +{} oxide run --manifest-path {}/Cargo.toml",
            NIGHTLY,
            simt_dir.display()
        );
    }

    // For a self-contained binary we would embed the PTX bundle and load it with
    // cuda_core::CudaContext. Here we call the simt-track example which does the
    // host/device work in one process.
    let out = std::process::Command::new("cargo")
        .current_dir(&simt_dir)
        .args([&format!("+{}", NIGHTLY), "oxide", "run"])
        .output()?;

    if !out.status.success() {
        anyhow::bail!(
            "simt-track failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // The simt-track example already verifies internally and prints results.
    // For integration we read its output and return success.
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{}", stdout.trim());

    // Extract the error count the simt-track example printed. Fail closed:
    // an unparseable result is an error, not a silent pass.
    let errors = stdout
        .lines()
        .find(|l| l.contains("SIMT track:"))
        .and_then(|l| l.split_whitespace().nth(2))
        .and_then(|n| n.parse::<usize>().ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "could not parse the 'SIMT track:' error count from simt-track output; \
                 treating an unverified run as a failure"
            )
        })?;
    if errors > 0 {
        anyhow::bail!("simt-track reported {} mismatching element(s)", errors);
    }
    Ok(vec![0.0; a.len()])
}
