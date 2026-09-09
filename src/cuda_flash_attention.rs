//! Working flash-attention demo using a hand-written CUDA C kernel.
//!
//! This bypasses the cutile 0.3.1 JIT bug that emits
//! `unable to resolve generic type \u0026 f32` for Tile kernels whose signatures
//! use `\u0026Tensor\u003cf32, ...>`. The kernel is compiled to PTX by `build.rs` and
//! launched via `cuda-bindings` from stable Rust.

use std::ffi::CStr;
use std::os::raw::c_void;

// The cuda-bindings crate dynamically loads the CUDA driver API.
// We use the free-function shims it generates.
use cuda_bindings::{
    CUctx_st, CUdevice, CUdeviceptr, CUfunction, CUmodule, CUresult, cuCtxCreate_v4 as cuCtxCreate,
    cuCtxDestroy_v2 as cuCtxDestroy, cuCtxSynchronize, cuDeviceGet, cuInit, cuLaunchKernel,
    cuMemAlloc_v2 as cuMemAlloc, cuMemFree_v2 as cuMemFree, cuMemcpyDtoH_v2 as cuMemcpyDtoH,
    cuMemcpyHtoD_v2 as cuMemcpyHtoD, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
};

fn check(result: CUresult) {
    if result != cuda_bindings::cudaError_enum_CUDA_SUCCESS {
        let mut name_ptr: *const std::os::raw::c_char = std::ptr::null();
        let mut desc_ptr: *const std::os::raw::c_char = std::ptr::null();
        unsafe {
            cuda_bindings::cuGetErrorName(result, &mut name_ptr);
            cuda_bindings::cuGetErrorString(result, &mut desc_ptr);
        }
        let name = unsafe { CStr::from_ptr(name_ptr) }
            .to_string_lossy()
            .into_owned();
        let desc = unsafe { CStr::from_ptr(desc_ptr) }
            .to_string_lossy()
            .into_owned();
        panic!("CUDA driver error: {} ({}) at line {}", name, desc, line!());
    }
}

/// Load the PTX embedded by `build.rs` and launch the causal flash-attention kernel.
/// Shapes: q/k/v/out are all `[seqlen, d]` row-major `f32`.
pub fn run_flash_attention_cuda(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seqlen: usize,
    d: usize,
) -> anyhow::Result<Vec<f32>> {
    let total = seqlen * d;
    anyhow::ensure!(
        q.len() == total && k.len() == total && v.len() == total,
        "input size mismatch"
    );
    anyhow::ensure!(
        d <= 64,
        "d={} exceeds kernel static accumulator limit (64)",
        d
    );

    // PTX produced by build.rs; embedded via include_str! at compile time.
    let ptx = include_str!(concat!(env!("OUT_DIR"), "/flash_attention.ptx"));

    unsafe {
        check(cuInit(0));

        let mut dev: CUdevice = std::mem::zeroed();
        check(cuDeviceGet(&mut dev, 0));

        let mut ctx: *mut CUctx_st = std::ptr::null_mut();
        check(cuCtxCreate(&mut ctx, std::ptr::null_mut(), 0, dev));

        let mut module: CUmodule = std::ptr::null_mut();
        check(cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void));

        let mut func: CUfunction = std::ptr::null_mut();
        let name = CStr::from_bytes_with_nul(b"flash_attention_fwd\0").unwrap();
        check(cuModuleGetFunction(&mut func, module, name.as_ptr()));

        // Allocate device memory.
        let bytes = (total * std::mem::size_of::<f32>()) as usize;
        let mut d_q: CUdeviceptr = 0;
        let mut d_k: CUdeviceptr = 0;
        let mut d_v: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        check(cuMemAlloc(&mut d_q, bytes));
        check(cuMemAlloc(&mut d_k, bytes));
        check(cuMemAlloc(&mut d_v, bytes));
        check(cuMemAlloc(&mut d_out, bytes));

        // Copy inputs.
        check(cuMemcpyHtoD(d_q, q.as_ptr() as *const c_void, bytes));
        check(cuMemcpyHtoD(d_k, k.as_ptr() as *const c_void, bytes));
        check(cuMemcpyHtoD(d_v, v.as_ptr() as *const c_void, bytes));

        // Kernel args.
        let mut qk_scale = 1.0f32 / (d as f32).sqrt();
        let mut seqlen_i = seqlen as i32;
        let mut d_i = d as i32;
        let mut args: [*mut c_void; 7] = [
            &mut d_out as *mut _ as *mut c_void,
            &mut d_q as *mut _ as *mut c_void,
            &mut d_k as *mut _ as *mut c_void,
            &mut d_v as *mut _ as *mut c_void,
            &mut seqlen_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut qk_scale as *mut _ as *mut c_void,
        ];

        let block_size: u32 = 64;
        let grid_size: u32 = ((seqlen as u32 + block_size - 1) / block_size).max(1);

        check(cuLaunchKernel(
            func,
            grid_size,
            1,
            1, // grid
            block_size,
            1,
            1,                    // block
            0,                    // shared mem
            std::ptr::null_mut(), // stream
            args.as_mut_ptr(),
            std::ptr::null_mut(), // extra
        ));

        check(cuCtxSynchronize());

        let mut out = vec![0.0f32; total];
        check(cuMemcpyDtoH(out.as_mut_ptr() as *mut c_void, d_out, bytes));

        check(cuMemFree(d_q));
        check(cuMemFree(d_k));
        check(cuMemFree(d_v));
        check(cuMemFree(d_out));
        check(cuModuleUnload(module));
        check(cuCtxDestroy(ctx));

        Ok(out)
    }
}
