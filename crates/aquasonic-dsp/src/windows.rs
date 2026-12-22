use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Window functions supported across Triton, Raven Pro, PAMGuard, and Bioacoustics-Suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowKind {
    /// Exact MATLAB `hanning(N)` used in Scripps Triton `mkspecgram.m` & `plot_spectra.m`
    /// (omits endpoint zeros: denominator `N + 1`).
    TritonHanning,
    /// Symmetric Hann (`hann(N)` in MATLAB/SciPy: denominator `N - 1`).
    HannSymmetric,
    /// Periodic Hann (denominator `N`).
    HannPeriodic,
    /// Hamming window.
    Hamming,
    /// 4-term Blackman-Harris window (ultra-low -92 dB sidelobes).
    BlackmanHarris,
    /// Rectangular (unweighted).
    Rectangular,
}

/// Generate an exact double-precision (`f64`) window of length `n` and its power sum `U = sum(w^2)`.
pub fn generate_window(kind: WindowKind, n: usize) -> (Vec<f64>, f64) {
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    if n == 1 {
        return (vec![1.0], 1.0);
    }

    let nf = n as f64;
    let w: Vec<f64> = match kind {
        WindowKind::TritonHanning => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * (i + 1) as f64 / (nf + 1.0)).cos()))
            .collect(),
        WindowKind::HannSymmetric => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (nf - 1.0)).cos()))
            .collect(),
        WindowKind::HannPeriodic => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nf).cos()))
            .collect(),
        WindowKind::Hamming => (0..n)
            .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (nf - 1.0)).cos())
            .collect(),
        WindowKind::BlackmanHarris => (0..n)
            .map(|i| {
                let x = 2.0 * PI * i as f64 / (nf - 1.0);
                0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
            })
            .collect(),
        WindowKind::Rectangular => vec![1.0; n],
    };

    let energy: f64 = w.iter().map(|&v| v * v).sum();
    (w, energy)
}
