#[cfg(test)]
mod tests {
    use cuda_rust_demo::reference;

    #[test]
    fn vecadd_reference_matches_simple() {
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0, 6.0];
        let c = reference::vecadd(&a, &b);
        assert_eq!(c, vec![5.0f32, 7.0, 9.0]);
    }

    #[test]
    fn attention_reference_runs() {
        let n = 8usize;
        let d = 4usize;
        let q: Vec<f32> = (0..(n * d)).map(|i| (i % 5) as f32).collect();
        let k: Vec<f32> = (0..(n * d)).map(|i| ((i + 1) % 5) as f32).collect();
        let v: Vec<f32> = (0..(n * d)).map(|i| ((i + 2) % 5) as f32).collect();

        let out = reference::attention_reference(&q, &k, &v, n, d);
        assert_eq!(out.len(), n * d);

        // Row sums should be ~1.0 after softmax * V if V is all ones.
        let ones = vec![1.0f32; n * d];
        let out_ones = reference::attention_reference(&q, &k, &ones, n, d);
        for i in 0..n {
            let row_sum: f32 = (0..d).map(|h| out_ones[i * d + h]).sum();
            assert!(
                (row_sum - d as f32).abs() < 1e-5,
                "row {} sum = {}",
                i,
                row_sum
            );
        }
    }

    #[test]
    fn bandwidth_helper_nonzero() {
        let dt = std::time::Duration::from_millis(1);
        let gb_s = reference::bandwidth_gb_s(1_000_000, dt);
        assert!(gb_s > 0.0);
    }
}
