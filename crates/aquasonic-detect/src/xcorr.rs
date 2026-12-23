use crate::types::DetectionEvent;
use aquasonic_dsp::SpectrogramResult;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Raven Pro / Bioacoustics-Suite 2D Spectrogram Cross-Correlation (Template Matching) config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateMatchConfig {
    /// Minimum normalized correlation score in `(0.0, 1.0]` (typically 0.55–0.85).
    pub min_score: f64,
    /// Minimum separation between non-maximum suppressed hits (seconds).
    pub min_separation_sec: f64,
    pub label: String,
}

impl Default for TemplateMatchConfig {
    fn default() -> Self {
        Self {
            min_score: 0.65,
            min_separation_sec: 0.25,
            label: "Template_Match".into(),
        }
    }
}

/// Slide a 2D dB spectrogram template (`tpl_cols x tpl_bins`, column-major) over `target`
/// within frequency bin slice `[k_lo .. k_lo + tpl_bins)` using exact Zero-Mean Normalized Cross-Correlation (`ZNCC`).
pub fn run_template_match(
    target: &SpectrogramResult,
    k_lo: usize,
    tpl_cols: usize,
    tpl_bins: usize,
    template_db: &[f32],
    cfg: &TemplateMatchConfig,
) -> Vec<DetectionEvent> {
    if tpl_cols == 0
        || tpl_bins == 0
        || tpl_cols.checked_mul(tpl_bins) != Some(template_db.len())
        || target.ntime < tpl_cols
        || k_lo
            .checked_add(tpl_bins)
            .is_none_or(|end| end > target.nfreq)
        || target.freqs_hz.len() < target.nfreq
        || target.times_sec.len() < target.ntime
        || target.psd_db_f32.len() < target.ntime.saturating_mul(target.nfreq)
        || !cfg.min_score.is_finite()
        || cfg.min_score <= 0.0
        || cfg.min_score > 1.0
        || !cfg.min_separation_sec.is_finite()
        || cfg.min_separation_sec < 0.0
        || template_db.iter().any(|v| !v.is_finite())
    {
        return Vec::new();
    }

    let n_elem = template_db.len() as f64;
    let tpl_mean: f64 = template_db.iter().map(|&v| v as f64).sum::<f64>() / n_elem;
    let tpl_zm: Vec<f64> = template_db.iter().map(|&v| v as f64 - tpl_mean).collect();
    let tpl_norm = tpl_zm.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if tpl_norm < 1e-12 {
        return Vec::new();
    }

    let max_pos = target.ntime - tpl_cols + 1;
    #[cfg(not(target_arch = "wasm32"))]
    let pos_iter = (0..max_pos).into_par_iter();
    #[cfg(target_arch = "wasm32")]
    let pos_iter = 0..max_pos;
    let scores: Vec<f64> = pos_iter
        .map(|t0| {
            let mut patch_sum = 0.0;
            for c in 0..tpl_cols {
                let base = (t0 + c) * target.nfreq + k_lo;
                for b in 0..tpl_bins {
                    patch_sum += target.psd_db_f32[base + b] as f64;
                }
            }
            let patch_mean = patch_sum / n_elem;

            let mut dot = 0.0;
            let mut patch_sq = 0.0;
            for c in 0..tpl_cols {
                let base = (t0 + c) * target.nfreq + k_lo;
                let tbase = c * tpl_bins;
                for b in 0..tpl_bins {
                    let v = target.psd_db_f32[base + b] as f64 - patch_mean;
                    dot += v * tpl_zm[tbase + b];
                    patch_sq += v * v;
                }
            }
            let denom = tpl_norm * patch_sq.sqrt();
            if denom > 1e-12 {
                (dot / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();

    // Non-maximum suppression (greedy descending score)
    let mut candidates: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s >= cfg.min_score)
        .map(|(i, &s)| (i, s))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let dt = if target.times_sec.len() > 1 {
        target.times_sec[1] - target.times_sec[0]
    } else {
        0.01
    };
    if !dt.is_finite() || dt <= 0.0 {
        return Vec::new();
    }
    // Peak frequency from the template's loudest bin, not the band midpoint.
    let peak_bin = template_db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i % tpl_bins)
        .unwrap_or(0);
    let peak_hz = target.freqs_hz[k_lo + peak_bin];
    let dur = (tpl_cols as f64) * dt;
    let low_hz = target.freqs_hz[k_lo];
    let high_hz = target.freqs_hz[k_lo + tpl_bins - 1];

    let mut accepted: Vec<(f64, f64)> = Vec::new(); // (start_sec, score)
    for (idx, score) in candidates {
        let start = target.times_sec[idx];
        let too_close = accepted
            .iter()
            .any(|&(prev, _)| (start - prev).abs() < cfg.min_separation_sec);
        if !too_close {
            accepted.push((start, score));
        }
    }
    accepted.sort_by(|a, b| a.0.total_cmp(&b.0));

    accepted
        .into_iter()
        .map(|(start_sec, score)| DetectionEvent {
            start_sec,
            end_sec: start_sec + dur,
            low_freq_hz: low_hz,
            high_freq_hz: high_hz,
            peak_freq_hz: Some(peak_hz),
            snr_db: score * 20.0,
            confidence: score,
            label: cfg.label.clone(),
            detector: "SpectrogramXCorr".into(),
            notes: format!("ZNCC={:.3}", score),
        })
        .collect()
}
