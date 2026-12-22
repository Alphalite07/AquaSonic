use crate::types::{merge_spans, DetectionEvent};
use aquasonic_dsp::SpectrogramResult;
use serde::{Deserialize, Serialize};

/// Raven Pro Band-Limited Energy Detector (BLED) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BledConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Minimum signal-to-noise ratio (dB above rolling median background) to trigger.
    pub snr_threshold_db: f64,
    /// Rolling background window duration in seconds.
    pub background_window_sec: f64,
    /// Minimum event duration (seconds).
    pub min_duration_sec: f64,
    /// Maximum event duration (seconds).
    pub max_duration_sec: f64,
    /// Merge consecutive triggers separated by <= this gap (seconds).
    pub merge_gap_sec: f64,
    pub label: String,
}

impl Default for BledConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 500.0,
            high_freq_hz: 4000.0,
            snr_threshold_db: 6.0,
            background_window_sec: 10.0,
            min_duration_sec: 0.05,
            max_duration_sec: 30.0,
            merge_gap_sec: 0.15,
            label: "BLED_Event".into(),
        }
    }
}

/// Run Raven-style Band-Limited Energy Detector on a computed spectrogram.
pub fn run_bled(spec: &SpectrogramResult, cfg: &BledConfig) -> Vec<DetectionEvent> {
    if spec.ntime < 2
        || spec.nfreq < 2
        || spec.freqs_hz.len() < spec.nfreq
        || spec.times_sec.len() < spec.ntime
        || spec.psd_linear.len() < spec.ntime.saturating_mul(spec.nfreq)
        || !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz < 0.0
        || cfg.high_freq_hz <= cfg.low_freq_hz
        || !cfg.snr_threshold_db.is_finite()
        || cfg.snr_threshold_db < 0.0
        || !cfg.background_window_sec.is_finite()
        || cfg.background_window_sec <= 0.0
    {
        return Vec::new();
    }

    let k_lo = spec
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(spec.nfreq - 1);
    let k_hi = spec
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, spec.nfreq);

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-6);

    // Integrate linear band power per spectrogram column + track peak frequency bin
    let mut band_db = Vec::with_capacity(spec.ntime);
    let mut col_peak_hz = Vec::with_capacity(spec.ntime);
    for t in 0..spec.ntime {
        let base = t * spec.nfreq;
        let mut p_sum = 0.0;
        let mut best_k = k_lo;
        let mut best_p = -1.0;
        for k in k_lo..k_hi {
            let raw_p = spec.psd_linear[base + k];
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1e300)
            } else if raw_p > 0.0 {
                1e300
            } else {
                0.0 // NaN / -inf -> no power
            };
            p_sum += p;
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        band_db.push(10.0 * p_sum.max(1e-300).log10());
        col_peak_hz.push(spec.freqs_hz[best_k]);
    }

    // Rolling median background tracker (immune to bright signals skewing the mean!)
    let half_win =
        (((cfg.background_window_sec / dt) * 0.5).round().max(2.0) as usize).min(spec.ntime);
    let mut snr_series = Vec::with_capacity(spec.ntime);
    let mut scratch = Vec::with_capacity((2 * half_win + 1).min(spec.ntime));

    for t in 0..spec.ntime {
        let lo = t.saturating_sub(half_win);
        let hi = (t + half_win + 1).min(spec.ntime);
        scratch.clear();
        scratch.extend_from_slice(&band_db[lo..hi]);
        scratch.sort_by(|a, b| a.total_cmp(b));
        let bg_median = scratch[scratch.len() / 2];
        snr_series.push(band_db[t] - bg_median);
    }

    // Extract active spans above SNR threshold
    let mut raw_spans = Vec::new();
    let mut in_event = false;
    let mut start_idx = 0usize;
    let mut peak_snr = 0.0f64;

    for t in 0..spec.ntime {
        if snr_series[t] >= cfg.snr_threshold_db {
            if !in_event {
                in_event = true;
                start_idx = t;
                peak_snr = snr_series[t];
            } else {
                peak_snr = peak_snr.max(snr_series[t]);
            }
        } else if in_event {
            let s = (spec.times_sec[start_idx] - 0.5 * dt).max(0.0);
            let e = spec.times_sec[t - 1] + 0.5 * dt;
            raw_spans.push((s, e, peak_snr));
            in_event = false;
        }
    }
    if in_event {
        let s = (spec.times_sec[start_idx] - 0.5 * dt).max(0.0);
        let e = spec.times_sec[spec.ntime - 1] + 0.5 * dt;
        raw_spans.push((s, e, peak_snr));
    }

    let merged = merge_spans(
        raw_spans,
        cfg.min_duration_sec,
        cfg.max_duration_sec,
        cfg.merge_gap_sec,
    );

    merged
        .into_iter()
        .map(|(start_sec, end_sec, snr_db)| {
            // Find dominant frequency inside the merged detection span
            let t0 = spec
                .times_sec
                .partition_point(|&t| t < start_sec)
                .min(spec.ntime - 1);
            let t1 = spec
                .times_sec
                .partition_point(|&t| t <= end_sec)
                .clamp(t0 + 1, spec.ntime);
            let best_t = (t0..t1)
                .max_by(|&a, &b| snr_series[a].total_cmp(&snr_series[b]))
                .unwrap_or(t0);
            let conf = (snr_db / (cfg.snr_threshold_db + 12.0)).clamp(0.0, 1.0);

            DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: cfg.low_freq_hz,
                high_freq_hz: cfg.high_freq_hz,
                peak_freq_hz: Some(col_peak_hz[best_t]),
                snr_db,
                confidence: conf,
                label: cfg.label.clone(),
                detector: "BLED".into(),
                notes: format!("Band {:.0}-{:.0} Hz", cfg.low_freq_hz, cfg.high_freq_hz),
            }
        })
        .collect()
}
