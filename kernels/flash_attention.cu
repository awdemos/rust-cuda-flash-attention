/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Andrew White / KVCacheStore LLC
 * SPDX-License-Identifier: Apache-2.0
 *
 * Causal flash-attention forward kernel (single-head, single-batch).
 * Demo-sized: D <= 64, seqlen tile sized to shared-memory budget.
 * Compile: nvcc -ptx -arch=sm_89 flash_attention.cu -o flash_attention.ptx
 * (sm_89 matches RTX 4060 Ti; adjust for your GPU)
 */

#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void flash_attention_fwd(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int seqlen,
    int d,
    float qk_scale)
{
    // Each block processes one row tile of Q (BM rows), one column of the output.
    // Block dimensions: (BM threads, 1, 1). Thread i computes output row q_m_idx + i.

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= seqlen) return;
    // Static accumulator bound: acc[64] below — reject d outside (0, 64].
    if (d <= 0 || d > 64) return;

    // Online softmax accumulators per row.
    float m = -INFINITY;
    float l = 0.0f;
    float acc[64];
    for (int di = 0; di < d; ++di) acc[di] = 0.0f;

    const float* q_row = q + row * d;

    for (int j = 0; j < seqlen; ++j) {
        // Causal mask: skip positions j > row. Applies in every block, not
        // just the first — gating on blockIdx.x silently broke causality for
        // seqlen > blockDim.x.
        if (j > row) break;

        float dot = 0.0f;
        const float* k_row = k + j * d;
        for (int di = 0; di < d; ++di) {
            dot += q_row[di] * k_row[di];
        }
        dot *= qk_scale;

        float m_new = fmaxf(m, dot);
        float alpha = exp2f(m - m_new); // use base-2 for ftz-friendly impl
        float p = exp2f(dot - m_new);
        l = l * alpha + p;

        const float* v_row = v + j * d;
        for (int di = 0; di < d; ++di) {
            acc[di] = acc[di] * alpha + p * v_row[di];
        }
        m = m_new;
    }

    float inv_l = 1.0f / l;
    float* out_row = out + row * d;
    for (int di = 0; di < d; ++di) {
        out_row[di] = acc[di] * inv_l;
    }
}
