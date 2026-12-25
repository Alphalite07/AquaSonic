//! Continuous Morlet Wavelet Scalogram & Power Cepstrogram transforms (Desktop + wasm32).

use crate::windows::{generate_window, WindowKind};
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use soniclet_core::{SonicError, SonicResult};
use std::f64::consts::PI;

/// Configuration for Continuous Morlet Wavelet Transform (CWT) scalogram.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WaveletConfig {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    /// Number of log-spaced frequency voices between `f_min_hz` and `f_max_hz`.
    pub num_voices: usize,
    /// Morlet central angular frequency parameter `omega0` (standard = `6.0`).
    pub omega0: f64,
    /// Output time stride in samples (downsamples the scalogram time axis for fast rendering).
    pub time_stride: usize,
}

impl Default for WaveletConfig {
    fn default() -> Self {
        Self {
            f_min_hz: 50.0,
            f_max_hz: 4_000.0,
            num_voices: 48,
            omega0: 6.0,
            time_stride: 32,
        }
    }
}

/// Column-major Morlet Wavelet Scalogram result (`[col * nfreq + voice]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalogramResult {
    pub freqs_hz: Vec<f64>,
    pub times_sec: Vec<f64>,
    pub nfreq: usize,
    pub ntime: usize,
    /// Magnitude squared in dB (`10 * log10(|W|^2)`), column-major `[t * nfreq + f]`.
    pub magnitude_db_f32: Vec<f32>,
}

/// Compute an exact frequency-domain Continuous Morlet Wavelet Scalogram using FFT convolution.
pub fn compute_morlet_scalogram(
    samples: &[f64],
    sample_rate: f64,
    cfg: &WaveletConfig,
) -> SonicResult<ScalogramResult> {
    if samples.len() < 16 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(SonicError::InvalidDspParam {
            param: "samples/sample_rate".into(),
            reason: "At least 16 samples and sample_rate > 0 are required".into(),
        });
    }
    let nyq = 0.5 * sample_rate;
    let f_min = cfg.f_min_hz.clamp(1.0, nyq * 0.95);
    let f_max = cfg.f_max_hz.clamp(f_min + 1.0, nyq * 0.99);
    let nfreq = cfg.num_voices.clamp(4, 256);
    let omega0 = cfg.omega0.clamp(3.0, 16.0);
    let stride = cfg.time_stride.max(1);

    let freqs_hz: Vec<f64> = (0..nfreq)
        .map(|i| {
            let frac = i as f64 / (nfreq - 1).max(1) as f64;
            f_min * (f_max / f_min).powf(frac)
        })
        .collect();

    let n = samples.len();
    let nfft = n.next_power_of_two().max(64);
    let mean = samples.iter().sum::<f64>() / n as f64;

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let mut sig_in = r2c.make_input_vec();
    for i in 0..n {
        sig_in[i] = samples[i] - mean;
    }
    let mut sig_spec = r2c.make_output_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut sig_in, &mut sig_spec, &mut scratch_f);

    let time_indices: Vec<usize> = (0..n).step_by(stride).collect();
    let ntime = time_indices.len();
    let times_sec: Vec<f64> = time_indices.iter().map(|&i| i as f64 / sample_rate).collect();

    let mut magnitude_db_f32 = vec![0.0_f32; ntime * nfreq];
    let mut filt_spec = r2c.make_output_vec();
    let mut real_out = c2r.make_output_vec();
    let mut imag_out = c2r.make_output_vec();
    let mut scratch_i = c2r.make_scratch_vec();
    let inv_nfft = 1.0 / nfft as f64;

    let nbins = nfft / 2 + 1;
    let df = sample_rate / nfft as f64;

    for (v_idx, &fc) in freqs_hz.iter().enumerate() {
        // Scale s such that wavelet center frequency is fc: omega = 2*pi*f, s = omega0 / (2*pi*fc)
        let s = omega0 / (2.0 * PI * fc);
        let norm = (s * sample_rate).sqrt().max(1e-12);

        // Real part of analytic Morlet CWT via real-valued frequency-domain Gaussian kernel
        for k in 0..nbins {
            let omega = 2.0 * PI * (k as f64) * df;
            let diff = s * omega - omega0;
            let psi_hat = norm * (-0.5 * diff * diff).exp();
            filt_spec[k] = sig_spec[k] * psi_hat;
        }
        filt_spec[0].im = 0.0;
        if let Some(last) = filt_spec.last_mut() {
            last.im = 0.0;
        }
        let _ = c2r.process_with_scratch(&mut filt_spec, &mut real_out, &mut scratch_i);

        // Quadrature (Hilbert -i * sign(omega)) part for exact analytic envelope |W(t, f)|
        for k in 0..nbins {
            let omega = 2.0 * PI * (k as f64) * df;
            let diff = s * omega - omega0;
            let psi_hat = norm * (-0.5 * diff * diff).exp();
            let v = sig_spec[k] * psi_hat;
            // Multiply by -i: (re + i*im) * (-i) = im - i*re
            filt_spec[k] = realfft::num_complex::Complex::new(v.im, -v.re);
        }
        filt_spec[0].re = 0.0;
        filt_spec[0].im = 0.0;
        if let Some(last) = filt_spec.last_mut() {
            last.re = 0.0;
            last.im = 0.0;
        }
        let _ = c2r.process_with_scratch(&mut filt_spec, &mut imag_out, &mut scratch_i);

        for (t_col, &idx) in time_indices.iter().enumerate() {
            let re = real_out[idx] * inv_nfft;
            let im = imag_out[idx] * inv_nfft;
            let mag2 = (re * re + im * im).max(1e-300);
            magnitude_db_f32[t_col * nfreq + v_idx] = (10.0 * mag2.log10()) as f32;
        }
    }

    Ok(ScalogramResult {
        freqs_hz,
        times_sec,
        nfreq,
        ntime,
        magnitude_db_f32,
    })
}

/// Configuration for Short-Time Power Cepstrogram analysis.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CepstrogramConfig {
    pub nfft: usize,
    pub overlap_pct: f64,
    pub min_quefrency_ms: f64,
    pub max_quefrency_ms: f64,
}

impl Default for CepstrogramConfig {
    fn default() -> Self {
        Self {
            nfft: 1024,
            overlap_pct: 50.0,
            min_quefrency_ms: 0.5,
            max_quefrency_ms: 12.0,
        }
    }
}

/// Column-major Short-Time Power Cepstrogram result (`[col * nquef + q_idx]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CepstrogramResult {
    pub quefrencies_ms: Vec<f64>,
    pub times_sec: Vec<f64>,
    pub nquef: usize,
    pub ntime: usize,
    pub cepstrum_f32: Vec<f32>,
}

/// Compute the real power cepstrum `IFFT(ln(|FFT(x)|^2 + eps))` for a single frame.
/// Returns the first `nfft / 2 + 1` quefrency bins (in samples `0..=nfft/2`).
pub fn compute_power_cepstrum(frame: &[f64], nfft: usize) -> Vec<f64> {
    let nfft = nfft.max(16);
    let nfft = if nfft.is_multiple_of(2) { nfft } else { nfft + 1 };
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let mut input = r2c.make_input_vec();
    let take = frame.len().min(nfft);
    let (win, _) = generate_window(WindowKind::HannSymmetric, take);
    let mean = if take > 0 {
        frame[..take].iter().sum::<f64>() / take as f64
    } else {
        0.0
    };
    for i in 0..take {
        input[i] = (frame[i] - mean) * win[i];
    }

    let mut spec = r2c.make_output_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut input, &mut spec, &mut scratch_f);

    // Log power spectrum (purely real, symmetric -> real IFFT yields real cepstrum)
    let mut log_spec = r2c.make_output_vec();
    for k in 0..spec.len() {
        let p = spec[k].norm_sqr().max(1e-24);
        log_spec[k] = realfft::num_complex::Complex::new(p.ln(), 0.0);
    }

    let mut cep = c2r.make_output_vec();
    let mut scratch_i = c2r.make_scratch_vec();
    let _ = c2r.process_with_scratch(&mut log_spec, &mut cep, &mut scratch_i);

    let inv_n = 1.0 / nfft as f64;
    cep.into_iter().take(nfft / 2 + 1).map(|v| v * inv_n).collect()
}

/// Compute a Short-Time Power Cepstrogram across sliding frames.
pub fn compute_cepstrogram(
    samples: &[f64],
    sample_rate: f64,
    cfg: &CepstrogramConfig,
) -> SonicResult<CepstrogramResult> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || cfg.nfft < 16 {
        return Err(SonicError::InvalidDspParam {
            param: "cepstrogram_config".into(),
            reason: "sample_rate > 0 and nfft >= 16 are required".into(),
        });
    }
    let nfft = if cfg.nfft.is_multiple_of(2) {
        cfg.nfft
    } else {
        cfg.nfft + 1
    };
    if samples.len() < nfft {
        return Err(SonicError::InvalidDspParam {
            param: "samples".into(),
            reason: format!("Signal length {} < nfft {}", samples.len(), nfft),
        });
    }

    let overlap_samples =
        ((cfg.overlap_pct.clamp(0.0, 95.0) / 100.0) * nfft as f64).round() as usize;
    let hop = (nfft - overlap_samples).max(1);
    let ntime = (samples.len() - nfft) / hop + 1;

    let q_min = ((cfg.min_quefrency_ms.max(0.0) / 1000.0) * sample_rate).floor() as usize;
    let q_max = (((cfg.max_quefrency_ms.max(cfg.min_quefrency_ms + 0.1) / 1000.0) * sample_rate)
        .ceil() as usize)
        .min(nfft / 2);
    let q_min = q_min.min(q_max);
    let nquef = q_max - q_min + 1;

    let quefrencies_ms: Vec<f64> = (q_min..=q_max)
        .map(|q| (q as f64 / sample_rate) * 1000.0)
        .collect();
    let times_sec: Vec<f64> = (0..ntime)
        .map(|m| ((m * hop) as f64 + 0.5 * nfft as f64) / sample_rate)
        .collect();

    let mut cepstrum_f32 = Vec::with_capacity(ntime * nquef);
    for m in 0..ntime {
        let s0 = m * hop;
        let full = compute_power_cepstrum(&samples[s0..s0 + nfft], nfft);
        for &v in &full[q_min..=q_max] {
            cepstrum_f32.push(v as f32);
        }
    }

    Ok(CepstrogramResult {
        quefrencies_ms,
        times_sec,
        nquef,
        ntime,
        cepstrum_f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morlet_scalogram_resolves_tone_frequency() {
        let fs = 16_000.0;
        let n = 4096;
        let f0 = 1000.0;
        let sig: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * f0 * i as f64 / fs).sin())
            .collect();
        let sc = compute_morlet_scalogram(
            &sig,
            fs,
            &WaveletConfig {
                f_min_hz: 100.0,
                f_max_hz: 4000.0,
                num_voices: 40,
                omega0: 6.0,
                time_stride: 32,
            },
        )
        .unwrap();
        assert_eq!(sc.nfreq, 40);
        assert!(sc.ntime > 0);
        let mid_col = sc.ntime / 2;
        let (best_v, _) = (0..sc.nfreq)
            .map(|v| (v, sc.magnitude_db_f32[mid_col * sc.nfreq + v]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let peak_f = sc.freqs_hz[best_v];
        assert!(
            (peak_f - f0).abs() < 120.0,
            "Expected Morlet peak near 1000 Hz, got {:.1} Hz",
            peak_f
        );
    }

    #[test]
    fn cepstrogram_resolves_echo_quefrency() {
        let fs: f64 = 48_000.0;
        let n = 4096;
        let delay_samps = (0.005 * fs).round() as usize; // 5.0 ms = 240 samples
        let mut sig = vec![0.0_f64; n];
        // Broadband impulse + 5.0 ms echo repeated cleanly
        for base in [400usize, 1800, 3000] {
            for d in 0..16 {
                let v = (-0.3 * d as f64).exp() * (0.9 * d as f64).cos();
                if base + d < n {
                    sig[base + d] += v;
                }
                if base + delay_samps + d < n {
                    sig[base + delay_samps + d] += 0.65 * v;
                }
            }
        }
        let cep = compute_cepstrogram(
            &sig,
            fs,
            &CepstrogramConfig {
                nfft: 1024,
                overlap_pct: 50.0,
                min_quefrency_ms: 2.0,
                max_quefrency_ms: 9.0,
            },
        )
        .unwrap();
        assert!(cep.ntime >= 3);
        // Average across time columns and check peak near 5.0 ms
        let mut avg = vec![0.0_f64; cep.nquef];
        for t in 0..cep.ntime {
            for q in 0..cep.nquef {
                avg[q] += cep.cepstrum_f32[t * cep.nquef + q] as f64;
            }
        }
        let (best_q, _) = avg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let q_ms = cep.quefrencies_ms[best_q];
        assert!(
            (q_ms - 5.0).abs() < 0.1,
            "Expected cepstrogram peak at 5.0 ms, got {:.3} ms",
            q_ms
        );
    }
}
