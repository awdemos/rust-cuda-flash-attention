//! CPU reference implementations used to validate GPU kernels.

use std::time::Duration;

/// Elementwise addition reference.
pub fn vecadd(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

/// Tiny attention-style reduction reference (B=1, H=1, D=head_dim).
/// Computes `softmax(Q @ K.T) @ V` in a naive O(N^2 D) way for small N.
#[allow(dead_code)]
pub fn attention_reference(q: &[f32], k: &[f32], v: &[f32], n: usize, d: usize) -> Vec<f32> {
    assert_eq!(q.len(), n * d);
    assert_eq!(k.len(), n * d);
    assert_eq!(v.len(), n * d);

    let mut out = vec![0.0f32; n * d];

    for i in 0..n {
        // scores_j = q_i . k_j
        let mut scores = vec![0.0f32; n];
        let mut max_score = f32::NEG_INFINITY;
        for j in 0..n {
            if j > i {
                // Causal mask: row i may only attend to positions j <= i.
                // exp(NEG_INFINITY - max) = 0 keeps softmax well-defined.
                scores[j] = f32::NEG_INFINITY;
                continue;
            }
            let mut dot = 0.0f32;
            for h in 0..d {
                dot += q[i * d + h] * k[j * d + h];
            }
            scores[j] = dot;
            if dot > max_score {
                max_score = dot;
            }
        }

        // stable softmax
        let mut exp_sum = 0.0f32;
        for j in 0..n {
            scores[j] = (scores[j] - max_score).exp();
            exp_sum += scores[j];
        }
        for j in 0..n {
            scores[j] /= exp_sum;
        }

        // out_i = sum_j score_j * v_j
        for h in 0..d {
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += scores[j] * v[j * d + h];
            }
            out[i * d + h] = acc;
        }
    }

    out
}

/// Count elements whose absolute difference exceeds `tol`, and print the
/// first few mismatches for debugging.
#[allow(dead_code)]
pub fn count_errors(a: &[f32], b: &[f32], tol: f32) -> usize {
    assert_eq!(a.len(), b.len());
    let mut bad = 0usize;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (*x - *y).abs();
        if diff > tol {
            bad += 1;
            if bad <= 5 {
                eprintln!(
                    "  mismatch[{}]: ref={:.6} gpu={:.6} diff={:.6}",
                    i, x, y, diff
                );
            }
        }
    }
    bad
}

/// Approximate effective bandwidth in GB/s for a vecadd of N f32 elements.
pub fn bandwidth_gb_s(n: usize, dt: Duration) -> f64 {
    if dt.as_secs_f64() == 0.0 {
        return 0.0;
    }
    // read a, read b, write c = 3 * 4 bytes per element
    let bytes = (n as f64) * 3.0 * 4.0;
    bytes / dt.as_secs_f64() / 1e9
}
