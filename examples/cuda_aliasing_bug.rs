#![allow(dead_code)]

//! This file intentionally does NOT compile when included in a normal build.
//!
//! It demonstrates a bug that is *legal* in CUDA C++ but rejected by Rust:
//! passing the same output slice as two mutable arguments to a kernel.
//!
//! To see the compiler error, run:
//!
//!     cargo check --example cuda_aliasing_bug
//!
//! The error is roughly:
//!     error[E0499]: cannot borrow `c` as mutable more than once at a time
//!
//! In CUDA C++ the equivalent code compiles and silently produces a data race.
//! This is the "fearless concurrency" story for GPUs made concrete.

fn broken_vecadd(
    a: &[f32],
    b: &[f32],
    mut c1: &mut [f32],
    mut c2: &mut [f32],
) {
    for i in 0..a.len() {
        c1[i] = a[i] + b[i];
        c2[i] = a[i] - b[i]; // aliased write to the same memory as c1
    }
}

fn main() {
    let a = vec![1.0f32; 1024];
    let b = vec![2.0f32; 1024];
    let mut c = vec![0.0f32; 1024];

    // ERROR: cannot borrow `c` as mutable twice — Rust catches the aliasing bug.
    broken_vecadd(
        &a,
        &b,
        &mut c,
        &mut c,
    );
}
