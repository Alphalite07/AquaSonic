use crate::types::DetectionEvent;
use soniclet_core::{SonicError, SonicResult};
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand, SpectrogramConfig,
    WindowKind,
};
use serde::{Deserialize, Serialize};

/// Scripps Triton `SPICE-Detector` inspired impulsive echolocation click detector config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceClickConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Adaptive TKEO threshold multiplier above robust MAD noise floor (default `12.0`).
    pub tkeo_mad_multiplier: f64,
    /// Minimum peak-to-peak amplitude (in raw counts or FS units) to reject tiny transients.
    pub min_pk_pk_amplitude: f64,
    /// Refractory period / minimum Inter-Click Interval (ms).
    pub min_ici_ms: f64,
    /// Click analysis snippet window duration (ms) for spectral peak frequency estimation.
    pub click_window_ms: f64,
    pub label: String,
}

impl Default for SpiceClickConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 10_000.0,
            high_freq_hz: 90_000.0,
            tkeo_mad_multiplier: 12.0,
            min_pk_pk_amplitude: 0.0,
            min_ici_ms: 5.0,
            click_window_ms: 2.0,
            label: "Click".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickDetection {
    pub peak_time_sec: f64,
    pub pk_pk_amplitude: f64,
    pub peak_freq_hz: f64,
    /// Inter-Click Interval from the previous click in milliseconds (`None` for the first click).
    pub ici_ms: Option<f64>,
    pub snr_db: f64,
    pub event: DetectionEvent,
}

/// Detect impulsive clicks via zero-phase bandpass + Teager-Kaiser Energy Operator (TKEO)
/// + robust MAD noise floor + spectral peak frequency + ICI calculation.
pub fn run_spice_click_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpiceClickConfig,
) -> SonicResult<Vec<ClickDetection>> {
    if samples.len() < 32 {
        return Ok(Vec::new());
    }
    // Validate before any clamp/arithmetic: a zero/NaN sample rate or band
    // previously panicked in f64::clamp or silently produced nonsense.
    let invalid = |reason: String| SonicError::InvalidDspParam {
        param: "spice".into(),
        reason,
    };
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(invalid(format!(
            "sample_rate {} must be finite and > 0",
            sample_rate
        )));
    }
    if !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz < 0.0
        || cfg.high_freq_hz <= cfg.low_freq_hz
        || !cfg.tkeo_mad_multiplier.is_finite()
        || cfg.tkeo_mad_multiplier < 0.0
        || !cfg.min_pk_pk_amplitude.is_finite()
        || cfg.min_pk_pk_amplitude < 0.0
        || !cfg.min_ici_ms.is_finite()
        || cfg.min_ici_ms < 0.0
        || !cfg.click_window_ms.is_finite()
        || cfg.click_window_ms <= 0.0
    {
        return Err(invalid(
            "click detector config values must be finite, band low < high, thresholds >= 0".into(),
        ));
    }
    if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
        return Err(invalid(format!(
            "sample {} is not finite ({}); refusing to detect on corrupt audio",
            i, samples[i]
        )));
    }

    let nyq = sample_rate * 0.5;
    let hi = cfg.high_freq_hz.min(nyq * 0.98);
    let lo = cfg.low_freq_hz.clamp(1.0, hi * 0.9);
    let sos = design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sample_rate,
        4,
    )?;
    let filtered = sosfiltfilt(&sos, samples);

    // Teager-Kaiser Energy Operator: Psi[x_n] = x_n^2 - x_{n-1} * x_{n+1}
    let n = filtered.len();
    let mut tkeo = vec![0.0f64; n];
    for i in 1..(n - 1) {
        tkeo[i] = (filtered[i] * filtered[i] - filtered[i - 1] * filtered[i + 1]).abs();
    }

    // Robust Median + MAD noise floor (strided subsample for O(N) speed on massive segments)
    let stride = (n / 16_384).max(1);
    let mut sample_tkeo: Vec<f64> = tkeo.iter().step_by(stride).copied().collect();
    sample_tkeo.sort_by(|a, b| a.total_cmp(b));
    let median = sample_tkeo[sample_tkeo.len() / 2];

    let mut abs_devs: Vec<f64> = sample_tkeo.iter().map(|&v| (v - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad_raw = abs_devs[abs_devs.len() / 2] * 1.4826;
    let max_tkeo = tkeo.iter().copied().fold(0.0f64, f64::max);
    let mad = if mad_raw < 1e-12 {
        (max_tkeo * 1e-5).max(1e-18)
    } else {
        mad_raw
    };
    let threshold = median + cfg.tkeo_mad_multiplier * mad;

    let min_gap_samples =
        (((cfg.min_ici_ms * 1e-3) * sample_rate).round().max(1.0) as usize).min(n);
    let half_win = (((cfg.click_window_ms * 0.5e-3) * sample_rate)
        .round()
        .max(8.0) as usize)
        .min(n);

    // Peak picking with refractory window
    let mut peak_indices: Vec<(usize, f64)> = Vec::new();
    let mut i = 1usize;
    while i < n - 1 {
        if tkeo[i] >= threshold {
            // Find local maximum within the click window
            let search_end = i.saturating_add(min_gap_samples).min(n - 1);
            let mut best_i = i;
            let mut best_val = tkeo[i];
            for (j, &val) in tkeo.iter().enumerate().take(search_end).skip(i + 1) {
                if val > best_val {
                    best_val = val;
                    best_i = j;
                }
            }
            peak_indices.push((best_i, best_val));
            i = best_i.saturating_add(min_gap_samples).max(i + 1);
        } else {
            i += 1;
        }
    }

    let mut clicks = Vec::with_capacity(peak_indices.len());
    let mut prev_time: Option<f64> = None;

    for (idx, tkeo_val) in peak_indices {
        let w0 = idx.saturating_sub(half_win);
        let w1 = idx.saturating_add(half_win).min(n);
        let snip = &filtered[w0..w1];
        let min_v = snip.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = snip.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pk_pk = max_v - min_v;
        if pk_pk < cfg.min_pk_pk_amplitude {
            continue;
        }

        // Estimate click peak frequency from snippet FFT
        let nfft = snip.len().next_power_of_two().clamp(16, 512);
        let mut padded = vec![0.0f64; nfft];
        let copy_n = snip.len().min(nfft);
        // Center the FFT window on the click, not the snippet start.
        let copy_start = (snip.len() - copy_n) / 2;
        padded[..copy_n].copy_from_slice(&snip[copy_start..copy_start + copy_n]);
        let peak_freq_hz = compute_welch_psd(
            &padded,
            sample_rate,
            &SpectrogramConfig {
                nfft,
                overlap_pct: 0.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .ok()
        .and_then(|w| {
            w.psd_linear
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| w.freqs_hz[k])
        })
        .unwrap_or(0.5 * (lo + hi));

        let peak_time_sec = idx as f64 / sample_rate;
        let ici_ms = prev_time.map(|pt| (peak_time_sec - pt) * 1000.0);
        prev_time = Some(peak_time_sec);

        let snr_db = 10.0 * (tkeo_val / (median + mad)).max(1.0).log10();
        let half_sec = (half_win as f64) / sample_rate;
        let event = DetectionEvent {
            start_sec: (peak_time_sec - half_sec).max(0.0),
            end_sec: (peak_time_sec + half_sec).min(n as f64 / sample_rate),
            low_freq_hz: lo,
            high_freq_hz: hi,
            peak_freq_hz: Some(peak_freq_hz),
            snr_db,
            confidence: (snr_db / 25.0).clamp(0.0, 1.0),
            label: cfg.label.clone(),
            detector: "SPICE_Click".into(),
            notes: match ici_ms {
                Some(ici) => format!("ICI={:.2} ms, pk-pk={:.1}", ici, pk_pk),
                None => format!("pk-pk={:.1}", pk_pk),
            },
        };

        clicks.push(ClickDetection {
            peak_time_sec,
            pk_pk_amplitude: pk_pk,
            peak_freq_hz,
            ici_ms,
            snr_db,
            event,
        });
    }

    Ok(clicks)
}
