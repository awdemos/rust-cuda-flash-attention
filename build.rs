use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/flash_attention.cu");

    let out_dir = env::var("OUT_DIR").unwrap();
    let ptx_path = PathBuf::from(&out_dir).join("flash_attention.ptx");

    // Use the same toolkit path the cutile build uses; fall back to /usr/local/cuda.
    let cuda_root = env::var("CUDA_TOOLKIT_PATH").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_root).join("bin/nvcc");

    let sm_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    let status = Command::new(nvcc)
        .args([
            "-ptx",
            "-arch",
            &sm_arch,
            "-O3",
            "--use_fast_math",
            "-allow-unsupported-compiler",
            "-o",
            ptx_path.to_str().unwrap(),
            "kernels/flash_attention.cu",
        ])
        .status()
        .expect("failed to run nvcc; set CUDA_TOOLKIT_PATH to the CUDA toolkit root");

    if !status.success() {
        panic!("nvcc failed to compile kernels/flash_attention.cu");
    }
}
