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

fn ok(result: CUresult) -> anyhow::Result<()> {
    if result == cuda_bindings::cudaError_enum_CUDA_SUCCESS {
        return Ok(());
    }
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
    anyhow::bail!("CUDA driver error: {} ({})", name, desc)
}

/// Frees whatever was acquired, on every exit path (Ok, ?, panic). CUDA frees
/// on null/zero handles are ignored — they can only fail, and we are already
/// unwinding.
struct CudaCleanup {
    ctx: *mut CUctx_st,
    module: CUmodule,
    bufs: Vec<CUdeviceptr>,
}

impl Drop for CudaCleanup {
    fn drop(&mut self) {
        unsafe {
            for b in self.bufs.drain(..) {
                let _ = cuMemFree(b);
            }
            if !self.module.is_null() {
                let _ = cuModuleUnload(self.module);
            }
            if !self.ctx.is_null() {
                let _ = cuCtxDestroy(self.ctx);
            }
        }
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
    // cuModuleLoadData wants a NUL-terminated C string for PTX text; Rust
    // string literals are not NUL-terminated, so build an owned copy with the
    // terminator (passing as_ptr() directly reads past the end — UB).
    let ptx = include_str!(concat!(env!("OUT_DIR"), "/flash_attention.ptx"));
    let ptx_c: Vec<std::os::raw::c_char> = ptx
        .bytes()
        .map(|b| b as std::os::raw::c_char)
        .chain(std::iter::once(0))
        .collect();

    // Guard: every resource acquired below is registered here and freed on
    // every exit path — a mid-function CUDA error no longer leaks the ctx,
    // module, or buffers.
    let mut cleanup = CudaCleanup {
        ctx: std::ptr::null_mut(),
        module: std::ptr::null_mut(),
        bufs: Vec::new(),
    };

    unsafe {
        ok(cuInit(0))?;

        let mut dev: CUdevice = std::mem::zeroed();
        ok(cuDeviceGet(&mut dev, 0))?;

        let mut ctx: *mut CUctx_st = std::ptr::null_mut();
        ok(cuCtxCreate(&mut ctx, std::ptr::null_mut(), 0, dev))?;
        cleanup.ctx = ctx;

        let mut module: CUmodule = std::ptr::null_mut();
        ok(cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const c_void))?;
        cleanup.module = module;

        let mut func: CUfunction = std::mem::zeroed();
        let name = CStr::from_bytes_with_nul(b"flash_attention_fwd\0").unwrap();
        ok(cuModuleGetFunction(&mut func, module, name.as_ptr()))?;

        // Allocate device memory.
        let bytes = (total * std::mem::size_of::<f32>()) as usize;
        let mut d_q: CUdeviceptr = 0;
        let mut d_k: CUdeviceptr = 0;
        let mut d_v: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        ok(cuMemAlloc(&mut d_q, bytes))?;
        cleanup.bufs.push(d_q);
        ok(cuMemAlloc(&mut d_k, bytes))?;
        cleanup.bufs.push(d_k);
        ok(cuMemAlloc(&mut d_v, bytes))?;
        cleanup.bufs.push(d_v);
        ok(cuMemAlloc(&mut d_out, bytes))?;
        cleanup.bufs.push(d_out);

        // Copy inputs.
        ok(cuMemcpyHtoD(d_q, q.as_ptr() as *const c_void, bytes))?;
        ok(cuMemcpyHtoD(d_k, k.as_ptr() as *const c_void, bytes))?;
        ok(cuMemcpyHtoD(d_v, v.as_ptr() as *const c_void, bytes))?;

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

        ok(cuLaunchKernel(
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
        ))?;

        ok(cuCtxSynchronize())?;

        let mut out = vec![0.0f32; total];
        ok(cuMemcpyDtoH(out.as_mut_ptr() as *mut c_void, d_out, bytes))?;

        Ok(out)
        // cleanup runs here on every path (success and error alike).
    }
}
