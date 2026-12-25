//! Snapping-Shrimp & Seismic Impulse Veto pre-detector for tropical coastal PAM soundscapes.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Configuration for irregular broadband reef snapping-shrimp & seismic impulse blanking.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VetoConfig {
    /// Short analysis window duration in milliseconds (default `2.0` ms, matches snapping-shrimp snaps).
    pub window_ms: f64,
    /// MAD threshold multiplier on short-window high-frequency energy (default `6.0`).
    pub mad_multiplier: f64,
    /// Additional crest-factor threshold (peak / RMS) confirming impulsive transient (default `3.2`).
    pub crest_threshold: f64,
    /// Raised-cosine taper duration on each side of a blanked window in milliseconds (default `0.5` ms).
    pub taper_ms: f64,
    /// Attenuation applied inside blanked impulse windows in dB (default `-40.0` dB).
    pub attenuation_db: f64,
    /// Impulse rate (Hz) above which `recommended_shrimp_veto` is flagged `true` (default `5.0` Hz).
    pub shrimp_rate_threshold_hz: f64,
}

impl Default for VetoConfig {
    fn default() -> Self {
        Self {
            window_ms: 2.0,
            mad_multiplier: 6.0,
            crest_threshold: 3.2,
            taper_ms: 0.5,
            attenuation_db: -40.0,
            shrimp_rate_threshold_hz: 5.0,
        }
    }
}

/// Result of running the Snapping-Shrimp & Seismic Impulse Veto stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VetoResult {
    pub cleaned_samples: Vec<f64>,
    pub impulses_blanked: usize,
    pub impulse_rate_hz: f64,
    pub blanked_fraction: f64,
    pub vessel_floor_db: f64,
    pub recommended_shrimp_veto: bool,
}

/// Detect irregular broadband snapping-shrimp pops (2–40 kHz) and seismic blasts via short-window
/// crest/kurtosis/MAD energy spikes, smoothly blanking/attenuating them with raised-cosine tapers.
pub fn detect_and_mask_impulses(
    samples: &[f64],
    sample_rate: f64,
    cfg: &VetoConfig,
) -> VetoResult {
    if samples.len() < 32 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return VetoResult {
            cleaned_samples: samples.to_vec(),
            impulses_blanked: 0,
            impulse_rate_hz: 0.0,
            blanked_fraction: 0.0,
            vessel_floor_db: -120.0,
            recommended_shrimp_veto: false,
        };
    }

    let n = samples.len();
    let dur_sec = (n as f64 / sample_rate).max(1e-6);
    let win = ((cfg.window_ms.clamp(0.25, 25.0) / 1000.0) * sample_rate).round() as usize;
    let win = win.clamp(8, (n / 4).max(8));
    let n_blocks = n.div_ceil(win);

    // Compute per-block high-frequency derivative RMS, crest factor, and kurtosis
    let mut hf_rms = Vec::with_capacity(n_blocks);
    let mut crest = Vec::with_capacity(n_blocks);
    let mut kurtosis = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let s0 = b * win;
        let s1 = (s0 + win).min(n);
        let slice = &samples[s0..s1];
        let m = slice.len() as f64;
        let mean = slice.iter().sum::<f64>() / m;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        let mut peak = 0.0_f64;
        for &v in slice {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
            peak = peak.max(d.abs());
        }
        let rms = (m2 / m).sqrt().max(1e-18);
        let kurt = (m4 / m) / ((m2 / m).powi(2).max(1e-36));
        crest.push(peak / rms);
        kurtosis.push(kurt);

        let mut hf_sum = 0.0_f64;
        for w in slice.windows(2) {
            let diff = w[1] - w[0];
            hf_sum += diff * diff;
        }
        hf_rms.push((hf_sum / (slice.len().saturating_sub(1).max(1)) as f64).sqrt());
    }

    // Robust median + MAD threshold on HF energy
    let mut sorted_hf = hf_rms.clone();
    sorted_hf.sort_by(|a, b| a.total_cmp(b));
    let med = sorted_hf[sorted_hf.len() / 2];
    let mut abs_dev: Vec<f64> = sorted_hf.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad = (abs_dev[abs_dev.len() / 2] * 1.4826).max(1e-12);
    let hf_thresh = med + cfg.mad_multiplier.max(1.0) * mad;

    // Flag impulsive blocks (high HF spike AND impulsive crest or high kurtosis)
    let mut flagged = vec![false; n_blocks];
    for b in 0..n_blocks {
        if hf_rms[b] > hf_thresh && (crest[b] >= cfg.crest_threshold || kurtosis[b] >= 5.0) {
            flagged[b] = true;
        }
    }

    // Count contiguous impulse events and build smooth raised-cosine gain envelope
    let min_gain = 10.0_f64.powf(cfg.attenuation_db.clamp(-80.0, -3.0) / 20.0);
    let taper_samps = ((cfg.taper_ms.clamp(0.1, 10.0) / 1000.0) * sample_rate).round() as usize;
    let taper_samps = taper_samps.clamp(2, win);

    let mut gain = vec![1.0_f64; n];
    let mut impulses_blanked = 0usize;
    let mut blanked_samples = 0usize;

    let mut b = 0usize;
    while b < n_blocks {
        if flagged[b] {
            let b_start = b;
            while b < n_blocks && flagged[b] {
                b += 1;
            }
            let b_end = b;
            impulses_blanked += 1;
            let s0 = b_start * win;
            let s1 = (b_end * win).min(n);
            blanked_samples += s1 - s0;

            for slot in &mut gain[s0..s1] {
                *slot = min_gain;
            }
            // Smooth raised-cosine fade-out before s0
            let fade_in_start = s0.saturating_sub(taper_samps);
            let len_l = s0 - fade_in_start;
            for i in 0..len_l {
                let frac = (i as f64 + 1.0) / (len_l as f64 + 1.0);
                let w = 0.5 * (1.0 + (PI * frac).cos()); // 1 -> 0
                let g = min_gain + (1.0 - min_gain) * w;
                gain[fade_in_start + i] = gain[fade_in_start + i].min(g);
            }
            // Smooth raised-cosine fade-in after s1
            let fade_out_end = (s1 + taper_samps).min(n);
            let len_r = fade_out_end - s1;
            for i in 0..len_r {
                let frac = (i as f64 + 1.0) / (len_r as f64 + 1.0);
                let w = 0.5 * (1.0 - (PI * frac).cos()); // 0 -> 1
                let g = min_gain + (1.0 - min_gain) * w;
                gain[s1 + i] = gain[s1 + i].min(g);
            }
        } else {
            b += 1;
        }
    }

    let cleaned_samples: Vec<f64> = samples
        .iter()
        .zip(gain.iter())
        .map(|(&s, &g)| s * g)
        .collect();

    // Estimate vessel / ambient quiet floor (10th percentile of 100 ms RMS windows)
    let floor_win = ((0.10 * sample_rate).round() as usize).clamp(32, n);
    let mut rms_dbs = Vec::new();
    for chunk in cleaned_samples.chunks_exact(floor_win) {
        let mean = chunk.iter().sum::<f64>() / chunk.len() as f64;
        let ms = chunk.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / chunk.len() as f64;
        rms_dbs.push(10.0 * ms.max(1e-30).log10());
    }
    let vessel_floor_db = if !rms_dbs.is_empty() {
        rms_dbs.sort_by(|a, b| a.total_cmp(b));
        rms_dbs[rms_dbs.len() / 10]
    } else {
        -120.0
    };

    let impulse_rate_hz = impulses_blanked as f64 / dur_sec;
    let blanked_fraction = blanked_samples as f64 / n as f64;
    let recommended_shrimp_veto = impulse_rate_hz >= cfg.shrimp_rate_threshold_hz;

    VetoResult {
        cleaned_samples,
        impulses_blanked,
        impulse_rate_hz,
        blanked_fraction,
        vessel_floor_db,
        recommended_shrimp_veto,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapping_shrimp_veto_rejects_at_least_85_pct_of_impulses_and_preserves_tone() {
        let fs = 48_000.0;
        let n = 48_000; // 1.0 s
        let mut rng: u64 = 42;
        let mut sig: Vec<f64> = (0..n)
            .map(|i| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.05;
                let t = i as f64 / fs;
                // Continuous 4 kHz dolphin whistle tone
                0.2 * (2.0 * PI * 4000.0 * t).sin() + noise
            })
            .collect();

        // Inject 20 sharp tropical snapping-shrimp pops across the 1-second clip
        let n_pops = 20usize;
        for k in 0..n_pops {
            let center = 1500 + k * 2200;
            for d in -4isize..=4 {
                let idx = (center as isize + d) as usize;
                let env = (-0.5 * (d as f64 / 1.2).powi(2)).exp();
                sig[idx] += 8.0 * env * if d % 2 == 0 { 1.0 } else { -1.0 };
            }
        }

        let res = detect_and_mask_impulses(&sig, fs, &VetoConfig::default());
        let detection_frac = res.impulses_blanked as f64 / n_pops as f64;
        assert!(
            detection_frac >= 0.85,
            "Expected >= 85% shrimp pops blanked, got {}/{} ({:.1}%)",
            res.impulses_blanked,
            n_pops,
            detection_frac * 100.0
        );
        assert!(res.recommended_shrimp_veto);
        assert!(res.blanked_fraction < 0.25);

        // Peak amplitude of impulses should drop dramatically
        let peak_before = sig.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let peak_after = res
            .cleaned_samples
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            peak_after < peak_before * 0.25,
            "Expected strong peak attenuation: before={:.2}, after={:.2}",
            peak_before,
            peak_after
        );
    }
}
