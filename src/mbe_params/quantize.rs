//! Quantization primitives shared across codec generations and wire formats.
//!
//! Specific codebooks (scalar bit-prioritized, split VQ, DCT-domain) live
//! in the codec generation that uses them; this module hosts the generic
//! scalar / vector quantizer infrastructure they build on.

/// Bracket a value in a monotone table of `last + 1` levels.
///
/// `at_or_before(i)` says whether level `i` lies at or before the value in
/// table order; it must hold for level 0 and fail for level `last`. Returns
/// the adjacent pair `(lo, lo + 1)` with the value between them, leaving the
/// choice of the nearer one — and the arithmetic that decides it — to the
/// caller.
pub(crate) fn bracket(last: usize, at_or_before: impl Fn(usize) -> bool) -> (usize, usize) {
    let (mut lo, mut hi) = (0, last);
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if at_or_before(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, hi)
}

/// Largest block length either rate's block DCT is run over (Annex N,
/// `L̃ = 56`, `J̃₄ = 17`).
const MAX_DCT_LEN: usize = 17;

/// The DCT kernels of BABA-A Eqs. 60–61 / 69 / 73, generated once per float
/// width: full rate works in `f32`, half rate in `f64`, and the arithmetic
/// must stay in each rate's own type.
macro_rules! dct_kernels {
    ($float:ty, $pi:expr) => {
        /// `cos(π · k · (j + ½) / n)` at `[k * n + j]`, for `n ≤ MAX_DCT_LEN`.
        /// Built on first use; every transform below reads it rather than
        /// calling `cos` per term.
        #[inline]
        pub(crate) fn cos_table(n: usize) -> &'static [$float] {
            use std::sync::OnceLock;
            static TABLES: OnceLock<Vec<Vec<$float>>> = OnceLock::new();
            let tables = TABLES.get_or_init(|| {
                (0..=super::MAX_DCT_LEN)
                    .map(|n| {
                        let mut table = vec![0.0; n * n];
                        for k in 0..n {
                            for j in 0..n {
                                table[k * n + j] =
                                    ($pi * (k as $float) * (j as $float + 0.5) / n as $float).cos();
                            }
                        }
                        table
                    })
                    .collect()
            });
            &tables[n]
        }

        /// Inverse DCT over `n = c.len()` points:
        /// `out[j] = Σ_k α(k) · c[k] · cos(π · k · (j + ½) / n)` with
        /// `α(0) = 1` and `α(k) = 2` otherwise.
        #[inline]
        pub(crate) fn inverse(c: &[$float], out: &mut [$float]) {
            let n = c.len();
            let cos = cos_table(n);
            for (j, out) in out[..n].iter_mut().enumerate() {
                let mut acc = 0.0;
                for (k, &c_k) in c.iter().enumerate() {
                    let alpha = if k == 0 { 1.0 } else { 2.0 };
                    acc += alpha * c_k * cos[k * n + j];
                }
                *out = acc;
            }
        }

        /// Forward DCT sums over `n = x.len()` points, before normalisation:
        /// `out[k] = Σ_j x[j] · cos(π · k · (j + ½) / n)`. The `1/n` factor
        /// is left to the caller, which applies it in its own form.
        #[inline]
        pub(crate) fn forward_sums(x: &[$float], out: &mut [$float]) {
            let n = x.len();
            let cos = cos_table(n);
            for (k, out) in out[..n].iter_mut().enumerate() {
                let mut acc = 0.0;
                for (j, &x_j) in x.iter().enumerate() {
                    acc += x_j * cos[k * n + j];
                }
                *out = acc;
            }
        }
    };
}

/// Single-precision DCT kernels (full rate).
pub(crate) mod dct32 {
    dct_kernels!(f32, core::f32::consts::PI);
}

/// Double-precision DCT kernels (half rate).
pub(crate) mod dct64 {
    dct_kernels!(f64, core::f64::consts::PI);
}
