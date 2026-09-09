//! Tile-track vector-add kernel using `cutile-rs`.
//!
//! This module is enabled by the `tile` feature and requires a CUDA 13.3+
//! toolkit. If no toolkit is present, the build fails with a clear message from
//! `cuda-bindings` rather than a cryptic linker error.

use cutile::prelude::*;

#[cutile::module]
mod cuda {
    use cutile::core::*;

    #[cutile::entry()]
    pub fn vecadd<const S: [i32; 1]>(
        c: &mut Tensor<f32, S>,
        a: &Tensor<f32, { [-1] }>,
        b: &Tensor<f32, { [-1] }>,
    ) {
        let tile_a = load_tile_like(a, c);
        let tile_b = load_tile_like(b, c);
        c.store(tile_a + tile_b);
    }
}

pub fn run_vecadd(a: &[f32], b: &[f32]) -> anyhow::Result<Vec<f32>> {
    let n = a.len();
    if n != b.len() {
        anyhow::bail!("input length mismatch");
    }

    let device = Device::new(0)?;
    let stream = device.new_stream()?;

    let a_vec = Arc::new(a.to_vec());
    let b_vec = Arc::new(b.to_vec());

    // Host setup: allocate tensors and copy inputs.
    let a_t = api::copy_host_vec_to_device::<f32>(&a_vec).sync_on(&stream)?;
    let b_t = api::copy_host_vec_to_device::<f32>(&b_vec).sync_on(&stream)?;
    let mut c_t = api::zeros::<f32>(&[n]).sync_on(&stream)?;

    // Launch the tile kernel; mapping to blocks/threads is handled by cutile.
    cuda::vecadd((&mut c_t).partition([n]), &a_t, &b_t).sync_on(&stream)?;

    // Copy result back to host.
    let c_host: Vec<f32> = c_t.to_host_vec().sync_on(&stream)?;
    Ok(c_host)
}
