//! Hand-rolled DFT — convention matches numpy.fft.
//!
//! Forward (matches numpy.fft.fft):
//!     X[k] = Σ_{n=0..N-1} x[n] · exp(-2πi · k · n / N)
//!     No normalization on forward.
//!
//! Inverse evaluator (matches numpy.fft.ifft semantics, but evaluates
//! at an arbitrary t ∈ [0, 1) instead of integer n):
//!     x(t) = Σ_k c_k · exp(+2πi · k · t)
//!     The 1/N factor is assumed to be BAKED INTO c_k by the offline
//!     preprocessor (Phase 3). Phase 1 fixtures are hand-authored with
//!     this convention already applied (see fixtures/circle.csv).
//!
//! Why hand-rolled vs rustfft: readability. At N=2048, evaluated once per
//! render frame, speed is irrelevant. The DFT loop should read as the math.
use num_complex::Complex64;
use std::f64::consts::TAU;

/// Forward DFT — exists for VERIFY-05 cross-check + portfolio. Not on render path.
pub fn forward(samples: &[Complex64]) -> Vec<Complex64> {
    let n = samples.len();
    (0..n)
        .map(|k| {
            samples
                .iter()
                .enumerate()
                .map(|(j, &x)| {
                    let phase = -TAU * (k as f64) * (j as f64) / (n as f64);
                    x * Complex64::from_polar(1.0, phase)
                })
                .sum()
        })
        .collect()
}

/// Evaluate the band-limited inverse signal at parameter t ∈ [0, 1).
/// `coeffs` is `(k, c_k)` pairs — k may be negative (two-sided spectrum).
pub fn evaluate_at(coeffs: &[(i64, Complex64)], t: f64) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    for &(k, c) in coeffs {
        let phase = TAU * (k as f64) * t;
        sum += c * Complex64::from_polar(1.0, phase);
    }
    sum
}
