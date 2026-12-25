use crate::windows::{generate_window, WindowKind};
use soniclet_core::{SonicError, SonicResult, CalibrationMode, SampleRepresentation};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

const PSD_FLOOR: f64 = 1e-300;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpectrogramConfig {
    pub nfft: usize,
    /// Overlap percentage in `[0.0, 99.0]` (e.g., `50.0` or `90.0` matching Triton).
    pub overlap_pct: f64,
    pub window: WindowKind,
    /// Remove DC mean from each frame before windowing (`detrend('constant')`).
    pub detrend_mean: bool,
    /// Optional analysis window length independent of zero-padded `nfft`.
    /// When `None` or `>= nfft`, behaves identically to `nfft` (10^-15 dB parity preserved).
    #[serde(default)]
    pub window_len: Option<usize>,
}

impl Default for SpectrogramConfig {
    fn default() -> Self {
        Self {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        }
    }
}

/// Column-major spectrogram result (`[col * nfreq + bin]`).
#[derive(Debug, Clone)]
pub struct SpectrogramResult {
    pub freqs_hz: Vec<f64>,
    pub times_sec: Vec<f64>,
    pub nfreq: usize,
    pub ntime: usize,
    /// One-sided linear PSD in `[units² / Hz]` (before calibration offset).
    pub psd_linear: Vec<f64>,
    /// One-sided PSD in dB (calibrated if `CalibrationMode` was supplied), stored in `f32` for GPU tiles.
    pub psd_db_f32: Vec<f32>,
}

/// Segment averaging mode for Welch Power Spectral Density estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WelchAveraging {
    /// Classical arithmetic mean across periodograms (matches SciPy & Scripps Triton `plot_spectra.m`).
    #[default]
    Mean,
    /// Unbiased median across periodograms divided by `ln(2)` (+1.591747 dB analytical correction
    /// for $\chi^2_2$ exponential periodograms), immune to impulsive snapping-shrimp transients.
    RobustMedian,
}

/// Welch Power Spectral Density result (Triton `plot_spectra.m` exact parity).
#[derive(Debug, Clone)]
pub struct WelchResult {
    pub freqs_hz: Vec<f64>,
    /// Mean one-sided linear PSD (`units² / Hz`).
    pub psd_linear: Vec<f64>,
    /// Mean one-sided PSD in dB (calibrated if `CalibrationMode` was supplied).
    pub psd_db: Vec<f64>,
    pub num_segments: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LtsaConfig {
    pub tave_sec: f64,
    pub nfft: usize,
    pub window: WindowKind,
    pub detrend_mean: bool,
}

#[derive(Debug, Clone)]
pub struct LtsaResult {
    pub freqs_hz: Vec<f64>,
    pub times_sec: Vec<f64>,
    pub nfreq: usize,
    pub ntime: usize,
    /// Lossless `f32` dB matrix (`[col * nfreq + bin]`).
    pub data_db_f32: Vec<f32>,
    /// Triton v4 compatible `int8` dB matrix (`[col * nfreq + bin]`).
    pub data_db_i8: Vec<i8>,
}

/// Compute exact Parseval-conserving one-sided STFT Spectrogram in parallel using `f64` precision.
pub fn compute_spectrogram(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpectrogramConfig,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
) -> SonicResult<SpectrogramResult> {
    if cfg.nfft < 4 || cfg.nfft > (1 << 24) || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(SonicError::InvalidDspParam {
            param: "nfft/sample_rate".into(),
            reason: "NFFT must be >= 4 and sample_rate > 0".into(),
        });
    }
    let nfft = cfg.nfft;
    let win_len = match cfg.window_len {
        Some(w) if w >= 4 && w < nfft => w,
        Some(w) if w < 4 => {
            return Err(SonicError::InvalidDspParam {
                param: "window_len".into(),
                reason: "window_len must be >= 4 when specified".into(),
            });
        }
        _ => nfft,
    };
    if samples.len() < win_len {
        return Err(SonicError::InvalidDspParam {
            param: "samples".into(),
            reason: format!(
                "Input length ({}) is shorter than window length ({})",
                samples.len(),
                win_len
            ),
        });
    }

    let overlap_samples =
        ((cfg.overlap_pct.clamp(0.0, 99.0) / 100.0) * win_len as f64).round() as usize;
    let hop = (win_len - overlap_samples).max(1);
    let ntime = (samples.len() - win_len) / hop + 1;
    let nfreq = nfft / 2 + 1;

    let (win, win_energy) = generate_window(cfg.window, win_len);
    let scale_base = 1.0 / (sample_rate * win_energy);
    let is_even = nfft.is_multiple_of(2);

    let freqs_hz: Vec<f64> = (0..nfreq)
        .map(|k| (k as f64) * sample_rate / (nfft as f64))
        .collect();
    let cal_offsets: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| calibration.psd_db_offset_at(f, repr))
        .collect();
    let times_sec: Vec<f64> = (0..ntime)
        .map(|m| ((m * hop) as f64 + 0.5 * win_len as f64) / sample_rate)
        .collect();

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);

    // Parallel column computation across CPU cores (single-threaded on wasm32)
    #[cfg(not(target_arch = "wasm32"))]
    let col_iter = (0..ntime).into_par_iter();
    #[cfg(target_arch = "wasm32")]
    let col_iter = 0..ntime;
    let columns: Vec<(Vec<f64>, Vec<f32>)> = col_iter
        .map(|col| {
            let start = col * hop;
            let slice = &samples[start..start + win_len];
            let mean = if cfg.detrend_mean {
                slice.iter().sum::<f64>() / (win_len as f64)
            } else {
                0.0
            };

            let mut input = r2c.make_input_vec();
            let mut spectrum = r2c.make_output_vec();
            let mut scratch = r2c.make_scratch_vec();

            for i in 0..win_len {
                input[i] = (slice[i] - mean) * win[i];
            }
            for slot in &mut input[win_len..nfft] {
                *slot = 0.0;
            }
            let _ = r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch);

            let mut lin = Vec::with_capacity(nfreq);
            let mut db = Vec::with_capacity(nfreq);
            for k in 0..nfreq {
                let mag2 = spectrum[k].norm_sqr();
                let one_sided = if k == 0 || (is_even && k == nfreq - 1) {
                    1.0
                } else {
                    2.0
                };
                let p = one_sided * scale_base * mag2;
                lin.push(p);
                let l_db = 10.0 * p.max(PSD_FLOOR).log10() + cal_offsets[k];
                db.push(l_db as f32);
            }
            (lin, db)
        })
        .collect();

    let mut psd_linear = Vec::with_capacity(ntime * nfreq);
    let mut psd_db_f32 = Vec::with_capacity(ntime * nfreq);
    for (lin, db) in columns {
        psd_linear.extend_from_slice(&lin);
        psd_db_f32.extend_from_slice(&db);
    }

    Ok(SpectrogramResult {
        freqs_hz,
        times_sec,
        nfreq,
        ntime,
        psd_linear,
        psd_db_f32,
    })
}

/// Compute exact Welch Power Spectral Density (averages strictly in linear power before `10*log10`).
/// Matches Scripps Triton `plot_spectra.m` + `pwelch` (delegates to `WelchAveraging::Mean`).
pub fn compute_welch_psd(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpectrogramConfig,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
) -> SonicResult<WelchResult> {
    compute_welch_psd_with_mode(
        samples,
        sample_rate,
        cfg,
        calibration,
        repr,
        WelchAveraging::Mean,
    )
}

/// Compute Welch Power Spectral Density using either classical `Mean` or unbiased `RobustMedian`
/// (`median / ln(2)`, +1.591747 dB analytical correction for exponential $\chi^2_2$ periodograms).
pub fn compute_welch_psd_with_mode(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpectrogramConfig,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
    mode: WelchAveraging,
) -> SonicResult<WelchResult> {
    let spec = compute_spectrogram(
        samples,
        sample_rate,
        cfg,
        &CalibrationMode::Uncalibrated,
        repr,
    )?;
    let nfreq = spec.nfreq;
    let ntime = spec.ntime;
    let mut avg_linear = vec![0.0f64; nfreq];

    match mode {
        WelchAveraging::Mean => {
            for col in 0..ntime {
                let base = col * nfreq;
                for k in 0..nfreq {
                    avg_linear[k] += spec.psd_linear[base + k];
                }
            }
            let inv_m = 1.0 / (ntime as f64);
            for slot in &mut avg_linear {
                *slot *= inv_m;
            }
        }
        WelchAveraging::RobustMedian => {
            let mut vals = vec![0.0f64; ntime];
            for k in 0..nfreq {
                for col in 0..ntime {
                    vals[col] = spec.psd_linear[col * nfreq + k];
                }
                vals.sort_by(|a, b| a.total_cmp(b));
                let med = if ntime % 2 == 1 {
                    vals[ntime / 2]
                } else {
                    0.5 * (vals[ntime / 2 - 1] + vals[ntime / 2])
                };
                avg_linear[k] = med / std::f64::consts::LN_2;
            }
        }
    }

    let mut psd_db = Vec::with_capacity(nfreq);
    for k in 0..nfreq {
        let cal = calibration.psd_db_offset_at(spec.freqs_hz[k], repr);
        psd_db.push(10.0 * avg_linear[k].max(PSD_FLOOR).log10() + cal);
    }

    Ok(WelchResult {
        freqs_hz: spec.freqs_hz,
        psd_linear: avg_linear,
        psd_db,
        num_segments: ntime,
    })
}

/// Multi-core Long-Term Spectral Average (LTSA) generator (Triton `calc_ltsa.m` exact linear-power averaging).
pub fn compute_ltsa_columns(
    samples: &[f64],
    sample_rate: f64,
    cfg: &LtsaConfig,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
) -> SonicResult<LtsaResult> {
    if !cfg.tave_sec.is_finite()
        || cfg.tave_sec <= 0.0
        || cfg.nfft < 4
        || cfg.nfft > (1 << 24)
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
    {
        return Err(SonicError::InvalidDspParam {
            param: "ltsa_config".into(),
            reason: "tave_sec > 0, nfft >= 4, and sample_rate > 0 are required".into(),
        });
    }

    let nfft = cfg.nfft;
    let frames_per_bin = ((cfg.tave_sec * sample_rate) / (nfft as f64))
        .floor()
        .max(1.0) as usize;
    let samples_per_bin =
        frames_per_bin
            .checked_mul(nfft)
            .ok_or_else(|| SonicError::InvalidDspParam {
                param: "ltsa_config".into(),
                reason: "LTSA bin size overflows addressable memory".into(),
            })?;
    let ntime = samples.len() / samples_per_bin;
    if ntime == 0 {
        return Err(SonicError::InvalidDspParam {
            param: "samples".into(),
            reason: format!(
                "Signal too short ({} samples) for one LTSA bin ({} samples)",
                samples.len(),
                samples_per_bin
            ),
        });
    }

    let nfreq = nfft / 2 + 1;
    let (win, win_energy) = generate_window(cfg.window, nfft);
    let scale_base = 1.0 / (sample_rate * win_energy);
    let is_even = nfft.is_multiple_of(2);

    let freqs_hz: Vec<f64> = (0..nfreq)
        .map(|k| (k as f64) * sample_rate / (nfft as f64))
        .collect();
    let cal_offsets: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| calibration.psd_db_offset_at(f, repr))
        .collect();
    let times_sec: Vec<f64> = (0..ntime)
        .map(|col| (col as f64 + 0.5) * (samples_per_bin as f64 / sample_rate))
        .collect();

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);

    #[cfg(not(target_arch = "wasm32"))]
    let bin_iter = (0..ntime).into_par_iter();
    #[cfg(target_arch = "wasm32")]
    let bin_iter = 0..ntime;
    let bins: Vec<(Vec<f32>, Vec<i8>)> = bin_iter
        .map(|col| {
            let bin_start = col * samples_per_bin;
            let mut accum = vec![0.0f64; nfreq];
            let mut input = r2c.make_input_vec();
            let mut spectrum = r2c.make_output_vec();
            let mut scratch = r2c.make_scratch_vec();

            for frame in 0..frames_per_bin {
                let s0 = bin_start + frame * nfft;
                let slice = &samples[s0..s0 + nfft];
                let mean = if cfg.detrend_mean {
                    slice.iter().sum::<f64>() / (nfft as f64)
                } else {
                    0.0
                };
                for i in 0..nfft {
                    input[i] = (slice[i] - mean) * win[i];
                }
                let _ = r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch);
                for k in 0..nfreq {
                    let one_sided = if k == 0 || (is_even && k == nfreq - 1) {
                        1.0
                    } else {
                        2.0
                    };
                    accum[k] += one_sided * scale_base * spectrum[k].norm_sqr();
                }
            }

            let inv = 1.0 / (frames_per_bin as f64);
            let mut f32_col = Vec::with_capacity(nfreq);
            let mut i8_col = Vec::with_capacity(nfreq);
            for k in 0..nfreq {
                let db = 10.0 * (accum[k] * inv).max(PSD_FLOOR).log10() + cal_offsets[k];
                f32_col.push(db as f32);
                i8_col.push(db.round().clamp(-128.0, 127.0) as i8);
            }
            (f32_col, i8_col)
        })
        .collect();

    let mut data_db_f32 = Vec::with_capacity(ntime * nfreq);
    let mut data_db_i8 = Vec::with_capacity(ntime * nfreq);
    for (f32_col, i8_col) in bins {
        data_db_f32.extend_from_slice(&f32_col);
        data_db_i8.extend_from_slice(&i8_col);
    }

    Ok(LtsaResult {
        freqs_hz,
        times_sec,
        nfreq,
        ntime,
        data_db_f32,
        data_db_i8,
    })
}

/// Convert a linear spectrogram into a Slaney-normalized Mel Spectrogram (for Mel view & AI CNN inputs).
pub fn compute_mel_spectrogram(
    spec: &SpectrogramResult,
    n_mels: usize,
    f_min_hz: f64,
    f_max_hz: f64,
) -> Vec<f32> {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0_f64.powf(m / 2595.0) - 1.0);

    let m_min = hz_to_mel(f_min_hz.max(0.0));
    let m_max = hz_to_mel(f_max_hz.max(f_min_hz + 1.0));
    let mel_pts: Vec<f64> = (0..=(n_mels + 1))
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();

    // Build triangular Mel filterbank
    let mut fb = vec![vec![0.0f64; spec.nfreq]; n_mels];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12); // Slaney area normalization
        for (k, &f) in spec.freqs_hz.iter().enumerate() {
            if f >= f_left && f <= f_center && f_center > f_left {
                fb[m][k] = ((f - f_left) / (f_center - f_left)) * enorm;
            } else if f > f_center && f <= f_right && f_right > f_center {
                fb[m][k] = ((f_right - f) / (f_right - f_center)) * enorm;
            }
        }
    }

    if n_mels == 0 || spec.psd_linear.len() < spec.ntime.saturating_mul(spec.nfreq) {
        return Vec::new();
    }
    let mut mel_db = vec![0.0f32; spec.ntime * n_mels];
    for col in 0..spec.ntime {
        let base = col * spec.nfreq;
        for m in 0..n_mels {
            let mut sum = 0.0;
            for k in 0..spec.nfreq {
                let w = fb[m][k];
                if w > 0.0 {
                    sum += w * spec.psd_linear[base + k];
                }
            }
            mel_db[col * n_mels + m] = (10.0 * sum.max(PSD_FLOOR).log10()) as f32;
        }
    }
    mel_db
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_welch_unbiased_on_gaussian_noise_and_immune_to_shrimp_spikes() {
        let fs = 48_000.0;
        let nfft = 512usize;
        // 400 non-overlapping segments = 204,800 samples (~4.27 s) for tight statistical variance
        let n_seg = 400usize;
        let n = n_seg * nfft;
        let mut rng: u64 = 0x5EED_CAFE_BABE;
        let mut next_u = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) / ((1u64 << 53) as f64)
        };

        // Box-Muller unit-variance white Gaussian noise
        let mut clean = Vec::with_capacity(n);
        while clean.len() < n {
            let u1 = next_u().max(1e-12);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            clean.push(r * theta.cos());
            if clean.len() < n {
                clean.push(r * theta.sin());
            }
        }

        let cfg = SpectrogramConfig {
            nfft,
            overlap_pct: 0.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let cal = CalibrationMode::Uncalibrated;
        let repr = SampleRepresentation::NormalizedFullScale;

        let mean_clean =
            compute_welch_psd_with_mode(&clean, fs, &cfg, &cal, repr, WelchAveraging::Mean)
                .unwrap();
        let med_clean = compute_welch_psd_with_mode(
            &clean,
            fs,
            &cfg,
            &cal,
            repr,
            WelchAveraging::RobustMedian,
        )
        .unwrap();

        // (a) On white Gaussian noise, RobustMedian must match Mean within < 0.5 dB across bins
        let interior = 2..(mean_clean.psd_db.len() - 2);
        let mean_abs_diff = interior
            .clone()
            .map(|k| (med_clean.psd_db[k] - mean_clean.psd_db[k]).abs())
            .sum::<f64>()
            / (interior.len() as f64);
        assert!(
            mean_abs_diff < 0.5,
            "Expected RobustMedian to match Mean within < 0.5 dB on Gaussian noise, got {:.3} dB mean abs diff",
            mean_abs_diff
        );

        // (b) Corrupt 10% of segments with massive snapping-shrimp spikes (~ +45 dB impulse power)
        let mut spiked = clean.clone();
        for seg in (0..n_seg).step_by(10) {
            let center = seg * nfft + nfft / 2;
            for d in -4isize..=4 {
                let idx = (center as isize + d) as usize;
                spiked[idx] += 350.0 * if d % 2 == 0 { 1.0 } else { -1.0 };
            }
        }

        let mean_spiked =
            compute_welch_psd_with_mode(&spiked, fs, &cfg, &cal, repr, WelchAveraging::Mean)
                .unwrap();
        let med_spiked = compute_welch_psd_with_mode(
            &spiked,
            fs,
            &cfg,
            &cal,
            repr,
            WelchAveraging::RobustMedian,
        )
        .unwrap();

        let mean_bias = interior
            .clone()
            .map(|k| mean_spiked.psd_db[k] - mean_clean.psd_db[k])
            .sum::<f64>()
            / (interior.len() as f64);
        let med_bias = interior
            .clone()
            .map(|k| (med_spiked.psd_db[k] - mean_clean.psd_db[k]).abs())
            .sum::<f64>()
            / (interior.len() as f64);

        assert!(
            med_bias < 1.5,
            "Expected RobustMedian to stay within < 1.5 dB of clean background, got {:.3} dB",
            med_bias
        );
        assert!(
            mean_bias > 15.0,
            "Expected classical Mean Welch to be biased upward by > 15 dB under 10% shrimp spikes, got {:.2} dB",
            mean_bias
        );
    }
}
