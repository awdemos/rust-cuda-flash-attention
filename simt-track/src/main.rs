use cuda_device::{DisjointSlice, kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let idx_raw = idx.get();
        if let Some(c_elem) = c.get_mut(idx) {
            *c_elem = a[idx_raw] + b[idx_raw];
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cuda_async::simt::device_box::DeviceBox;
    use cuda_async::simt::device_context::init_device_contexts;
    use cuda_async::simt::device_operation::DeviceOperation;
    use cuda_core::simt::{LaunchConfig, memory::{malloc_async, memcpy_dtoh_async, memcpy_htod_async}};
    use std::mem;

    println!("=== SIMT track vector addition (cuda-oxide) ===\n");

    init_device_contexts(0, 1)?;
    let module = kernels::load_async(0)?;

    const N: usize = 1024;
    let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();

    let (a_dev, b_dev, mut c_dev) =
        cuda_async::simt::device_context::with_cuda_context(0, |ctx| {
            let stream = ctx.default_stream();
            let num_bytes = N * mem::size_of::<f32>();

            unsafe {
                let a_dptr = malloc_async(stream.cu_stream(), num_bytes).unwrap();
                let b_dptr = malloc_async(stream.cu_stream(), num_bytes).unwrap();
                let c_dptr = malloc_async(stream.cu_stream(), num_bytes).unwrap();

                memcpy_htod_async(a_dptr, a_host.as_ptr(), num_bytes, stream.cu_stream()).unwrap();
                memcpy_htod_async(b_dptr, b_host.as_ptr(), num_bytes, stream.cu_stream()).unwrap();

                stream.synchronize().unwrap();

                let a_dev = DeviceBox::<[f32]>::from_raw_parts(a_dptr, N, 0);
                let b_dev = DeviceBox::<[f32]>::from_raw_parts(b_dptr, N, 0);
                let c_dev = DeviceBox::<[f32]>::from_raw_parts(c_dptr, N, 0);
                (a_dev, b_dev, c_dev)
            }
        })?;

    unsafe {
        module.vecadd_async(
            LaunchConfig::for_num_elems(N as u32),
            &a_dev,
            &b_dev,
            &mut c_dev,
        )
    }?
    .sync()?;

    let mut c_host = vec![0.0f32; N];
    let start = std::time::Instant::now();
    cuda_async::simt::device_context::with_cuda_context(0, |ctx| {
        let stream = ctx.default_stream();
        unsafe {
            memcpy_dtoh_async(
                c_host.as_mut_ptr(),
                c_dev.cu_deviceptr(),
                N * mem::size_of::<f32>(),
                stream.cu_stream(),
            )
            .unwrap();
            stream.synchronize().unwrap();
        }
    })?;

    let gpu_dt = start.elapsed();

    let errors: usize = c_host
        .iter()
        .zip(a_host.iter().zip(b_host.iter()))
        .filter(|(c, (a, b))| (**c - (*a + *b)).abs() > 1e-5)
        .count();

    println!("SIMT track: {} errors in {:?} ({:.2} GB/s)", errors, gpu_dt, 0.0);
    Ok(())
}
