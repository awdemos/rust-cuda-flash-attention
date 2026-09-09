//! Tile-track flash-attention kernel using `cutile-rs`.
//!
//! Implements a small single-head, single-batch FMHA forward pass.
//! Close to the NVIDIA cuTile flash_attention_compile example but simplified for
//! demo: out is a rank-3 tensor [B, BM, D], q/k/v rank-4 tensors [B,H,N,D].
//! Host reshapes 2D [seqlen,D] input to 4D with B=1, H=1.
//!
//! Constant generics: BM, BN, D, H, CAUSAL, EVEN_K.
//! Demo specialization: 32, 32, 32, 1, 1, 1.

use cutile::prelude::*;
use std::sync::Arc;

#[cutile::module]
mod fa {
    use cutile::core::*;

    #[cutile::entry(
        print_ir = true,
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    pub fn flash_attention<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const H: i32,
        const CAUSAL: i32,
        const EVEN_K: i32,
    >(
        out: &mut Tensor<f32, { [1, BM, D] }>,
        q: &Tensor<f32, { [-1, -1, -1, -1] }>,
        k: &Tensor<f32, { [-1, -1, -1, -1] }>,
        v: &Tensor<f32, { [-1, -1, -1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let batch_idx = pid.0 / H;
        let q_head_idx = pid.0 % H;
        let q_m_idx = pid.1;

        let log2e: f32 = std::f32::consts::LOG2_E;
        let qk_scale: Tile<f32, { [BM, BN] }> =
            broadcast_scalar((1.0f32 / (D as f32).sqrt()) * log2e, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);

        let q_part: Partition<f32, { [1, 1, BM, D] }> = q.partition(shape![1, 1, BM, D]);
        let tq: Tile<f32, { [BM, D] }> = q_part
            .load([batch_idx, q_head_idx, q_m_idx, 0i32])
            .reshape(shape![BM, D]);

        let k_seqlen: i32 = get_shape_dim(k.shape(), 2i32);
        let tc: i32 = ceil_div(k_seqlen, BN);

        let k_part = k.partition(shape![1, 1, BN, D]);
        let v_part = v.partition(shape![1, 1, BN, D]);

        let offs_n_tile: Tile<i32, { [BN] }> = iota(shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> =
            offs_n_tile.reshape(shape![1, BN]).broadcast(shape![BM, BN]);

        let offs_m_iota: Tile<i32, { [BM] }> = iota(shape![BM]);
        let offs_m_iota = offs_m_iota.reshape(shape![BM, 1]);
        let offs_m: Tile<i32, { [BM, 1] }> =
            broadcast_scalar(q_m_idx * BM, shape![BM, 1]) + offs_m_iota;
        let offs_m: Tile<i32, { [BM, BN] }> = offs_m.broadcast(shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);

        for j in 0i32..tc {
            let k_tile: Tile<f32, { [BN, D] }> = k_part
                .load([batch_idx, q_head_idx, j, 0i32])
                .reshape(shape![BN, D]);
            let k_tile_trans: Tile<f32, { [D, BN] }> = k_tile.transpose();
            let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            qk = mma(tq, k_tile_trans, qk);

            if CAUSAL == 1i32 {
                let offs_n: Tile<i32, { [BM, BN] }> =
                    broadcast_scalar(j * BN, shape![BM, BN]) + offs_n_tile;
                let ge_res: Tile<bool, { [BM, BN] }> = ge_tile(offs_m, offs_n);
                qk = qk + select(ge_res, mask_true, mask_false);
            }

            qk = qk * qk_scale;

            // Online softmax update.
            let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1);
            let qk_max: Tile<f32, { [BM, 1] }> = qk_max.reshape(shape![BM, 1]);
            let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max);

            let qk_shifted: Tile<f32, { [BM, BN] }> = qk - m_ij.broadcast(shape![BM, BN]);
            let p: Tile<f32, { [BM, BN] }> = exp2(qk_shifted, ftz::Disabled);
            let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1);
            let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(shape![BM, 1]);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
            l_i = l_i * alpha + l_ij;
            acc = acc * alpha.broadcast(shape![BM, D]);

            let v_tile: Tile<f32, { [BN, D] }> = v_part
                .load([batch_idx, q_head_idx, j, 0i32])
                .reshape(shape![BN, D]);
            acc = mma(p, v_tile, acc);
            m_i = m_ij;
        }

        out.store(true_div(acc, l_i.broadcast(shape![BM, D])).reshape(shape![1, BM, D]));
    }
}

const BM: i32 = 32;
const BN: i32 = 32;
const D: i32 = 32;
const H: i32 = 1;

/// Run flash-attention for a single (batch=1, head=1) input.
/// Host shapes: q/k/v are [seqlen, D]; we reshape to [B=1, H=1, seqlen, D].
/// Output is rank-3 [B, seqlen, D], which we flatten to [seqlen, D].
pub fn run_flash_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seqlen: usize,
) -> anyhow::Result<Vec<f32>> {
    if seqlen % (BM as usize) != 0 {
        anyhow::bail!("seqlen {} must be divisible by BM {}", seqlen, BM);
    }
    let num_q_tiles = seqlen / (BM as usize);

    let device = Device::new(0)?;
    let stream = device.new_stream()?;

    let q_v = Arc::new(q.to_vec());
    let k_v = Arc::new(k.to_vec());
    let v_v = Arc::new(v.to_vec());

    let q_4d = api::copy_host_vec_to_device::<f32>(&q_v)
        .sync_on(&stream)?
        .reshape(&[1usize, 1usize, seqlen, D as usize])?;
    let k_4d = api::copy_host_vec_to_device::<f32>(&k_v)
        .sync_on(&stream)?
        .reshape(&[1usize, 1usize, seqlen, D as usize])?;
    let v_4d = api::copy_host_vec_to_device::<f32>(&v_v)
        .sync_on(&stream)?
        .reshape(&[1usize, 1usize, seqlen, D as usize])?;

    let out_host: Vec<f32> = fa::flash_attention(
        api::zeros::<f32>(&[1usize, seqlen, D as usize])
            .sync_on(&stream)?
            .partition([1usize, BM as usize, D as usize]),
        &q_4d,
        &k_4d,
        &v_4d,
    )
    .grid((H as u32, num_q_tiles as u32, 1))
    .generics(vec![
        "32".into(),
        "32".into(),
        "32".into(),
        "1".into(),
        "1".into(),
        "1".into(),
    ])
    .first()
    .unpartition()
    .to_host_vec()
    .sync_on(&stream)?;

    Ok(out_host)
}
