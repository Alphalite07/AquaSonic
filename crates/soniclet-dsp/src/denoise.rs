//! Spectral gating & Wiener denoising for coastal/noisy bioacoustic recordings.

use crate::windows::{generate_window, WindowKind};
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

/// Configuration for STFT-domain Wiener / spectral gating denoising.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DenoiseConfig {
    /// FFT size (must be even and >= 64).
    pub nfft: usize,
    /// Overlap percentage in `[50.0, 90.0]` (default `75.0` for smooth Hann COLA reconstruction).
    pub overlap_pct: f64,
    /// Quantile across time frames used to estimate stationary background noise PSD per frequency bin.
    pub noise_percentile: f64,
    /// Noise over-subtraction factor `alpha` (typically `1.0..=3.0`, default `1.5`).
    pub oversubtraction: f64,
    /// Minimum spectral gain floor in dB (e.g., `-24.0` dB prevents musical-noise dropouts).
    pub spectral_floor_db: f64,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            nfft: 1024,
            overlap_pct: 75.0,
            noise_percentile: 0.20,
            oversubtraction: 1.5,
            spectral_floor_db: -24.0,
        }
    }
}

/// Apply STFT noise-floor estimation + Wiener / spectral-gating gain + Hann overlap-add reconstruction.
///
/// Works identically on Native Desktop and `wasm32`. Preserves input length and phase.
pub fn spectral_gate_wiener(samples: &[f64], sample_rate: f64, cfg: &DenoiseConfig) -> Vec<f64> {
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return samples.to_vec();
    }
    let nfft = cfg.nfft.clamp(64, 16_384);
    let nfft = if nfft.is_multiple_of(2) { nfft } else { nfft + 1 };
    if samples.len() < nfft {
        return samples.to_vec();
    }

    let overlap_samples =
        ((cfg.overlap_pct.clamp(50.0, 90.0) / 100.0) * nfft as f64).round() as usize;
    let hop = (nfft - overlap_samples).max(1);
    let nfreq = nfft / 2 + 1;
    let (win, _) = generate_window(WindowKind::HannPeriodic, nfft);

    // Pad slightly at the end so the final samples are covered by overlap-add frames
    let mut frame_starts = Vec::new();
    let mut pos = 0usize;
    while pos + nfft <= samples.len() {
        frame_starts.push(pos);
        pos += hop;
    }
    if frame_starts.last().copied().unwrap_or(0) + nfft < samples.len() {
        frame_starts.push(samples.len() - nfft);
    }
    let nframes = frame_starts.len();
    if nframes == 0 {
        return samples.to_vec();
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let mut input = r2c.make_input_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    let mut spectra = Vec::with_capacity(nframes);

    for &start in &frame_starts {
        for i in 0..nfft {
            input[i] = samples[start + i] * win[i];
        }
        let mut spec = r2c.make_output_vec();
        let _ = r2c.process_with_scratch(&mut input, &mut spec, &mut scratch_f);
        spectra.push(spec);
    }

    // Estimate per-bin stationary noise PSD via percentile across frames
    let pct = cfg.noise_percentile.clamp(0.05, 0.50);
    let mut noise_psd = vec![0.0_f64; nfreq];
    let mut col_p = Vec::with_capacity(nframes);
    for k in 0..nfreq {
        col_p.clear();
        for spec in &spectra {
            col_p.push(spec[k].norm_sqr());
        }
        col_p.sort_by(|a, b| a.total_cmp(b));
        let idx = ((nframes - 1) as f64 * pct).round() as usize;
        noise_psd[k] = col_p[idx.min(nframes - 1)].max(1e-30);
    }

    let alpha = cfg.oversubtraction.clamp(0.5, 6.0);
    let min_gain = 10.0_f64.powf(cfg.spectral_floor_db.clamp(-60.0, -3.0) / 20.0);
    let inv_nfft = 1.0 / nfft as f64;

    let mut out = vec![0.0_f64; samples.len()];
    let mut weight = vec![0.0_f64; samples.len()];
    let mut frame_out = c2r.make_output_vec();
    let mut scratch_i = c2r.make_scratch_vec();

    for (f_idx, &start) in frame_starts.iter().enumerate() {
        let mut spec = spectra[f_idx].clone();
        for k in 0..nfreq {
            let p_sig = spec[k].norm_sqr().max(1e-30);
            let p_clean = (p_sig - alpha * noise_psd[k]).max(0.0);
            // Wiener amplitude gain with floor
            let gain = (p_clean / p_sig).clamp(min_gain, 1.0);
            spec[k] *= gain;
        }
        // RealFFT requires DC and Nyquist imaginary parts to be strictly zero
        spec[0].im = 0.0;
        if let Some(last) = spec.last_mut() {
            last.im = 0.0;
        }
        let _ = c2r.process_with_scratch(&mut spec, &mut frame_out, &mut scratch_i);
        for i in 0..nfft {
            let idx = start + i;
            if idx < samples.len() {
                let w = win[i];
                out[idx] += frame_out[i] * inv_nfft * w;
                weight[idx] += w * w;
            }
        }
    }

    for i in 0..samples.len() {
        if weight[i] > 1e-12 {
            out[i] /= weight[i];
        } else {
            out[i] = samples[i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn wiener_spectral_gating_improves_snr_by_at_least_6_db() {
        let fs = 16_000.0;
        let n = 32_768;
        let f0 = 1500.0;
        let mut rng: u64 = 123456789;
        let mut clean = Vec::with_capacity(n);
        let mut noisy = Vec::with_capacity(n);

        for i in 0..n {
            // Box-Muller-like uniform-sum pseudo-Gaussian noise
            let mut u = 0.0;
            for _ in 0..6 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                u += ((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5;
            }
            let noise = u * 0.35;
            let t = i as f64 / fs;
            // Tone burst present in second half so quiet first half gives clean noise estimate
            let s = if (0.8..=1.6).contains(&t) {
                0.8 * (2.0 * PI * f0 * t).sin()
            } else {
                0.0
            };
            clean.push(s);
            noisy.push(s + noise);
        }

        let denoised = spectral_gate_wiener(&noisy, fs, &DenoiseConfig::default());
        assert_eq!(denoised.len(), noisy.len());
        assert!(denoised.iter().all(|v| v.is_finite()));

        // Evaluate SNR over interior region [0.1s .. 1.9s]
        let s0 = (0.1 * fs) as usize;
        let s1 = (1.9 * fs) as usize;
        let sig_p: f64 = clean[s0..s1].iter().map(|v| v * v).sum();
        let err_in: f64 = noisy[s0..s1]
            .iter()
            .zip(&clean[s0..s1])
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let err_out: f64 = denoised[s0..s1]
            .iter()
            .zip(&clean[s0..s1])
            .map(|(a, b)| (a - b).powi(2))
            .sum();

        let snr_in = 10.0 * (sig_p / err_in.max(1e-30)).log10();
        let snr_out = 10.0 * (sig_p / err_out.max(1e-30)).log10();
        let gain_db = snr_out - snr_in;
        assert!(
            gain_db >= 6.0,
            "Expected Wiener SNR gain >= 6.0 dB, got {:.2} dB (in={:.2}, out={:.2})",
            gain_db,
            snr_in,
            snr_out
        );
    }
}
