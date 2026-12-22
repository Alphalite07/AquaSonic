use crate::types::{merge_spans, DetectionEvent};
use aquasonic_dsp::LtsaResult;
use serde::{Deserialize, Serialize};

/// Scripps Triton `Ship-Detector` inspired low-frequency vessel transit detector over LTSA data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShipDetectorConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Minimum dB rise above rolling ambient median in the vessel band.
    pub snr_threshold_db: f64,
    /// Rolling ambient background window (seconds; typically 1800–7200 s for ships).
    pub background_window_sec: f64,
    /// Minimum sustained transit duration (seconds; typically 120–600 s).
    pub min_duration_sec: f64,
    pub max_duration_sec: f64,
    pub merge_gap_sec: f64,
}

impl Default for ShipDetectorConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 20.0,
            high_freq_hz: 500.0,
            snr_threshold_db: 5.0,
            background_window_sec: 3600.0,
            min_duration_sec: 120.0,
            max_duration_sec: 14_400.0,
            merge_gap_sec: 60.0,
        }
    }
}

/// Detect sustained low-frequency vessel/ship transits across an LTSA matrix.
pub fn run_ship_detector(ltsa: &LtsaResult, cfg: &ShipDetectorConfig) -> Vec<DetectionEvent> {
    if ltsa.ntime < 3
        || ltsa.nfreq < 2
        || ltsa.freqs_hz.len() < ltsa.nfreq
        || ltsa.times_sec.len() < ltsa.ntime
        || ltsa.data_db_f32.len() < ltsa.ntime.saturating_mul(ltsa.nfreq)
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

    let k_lo = ltsa
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(ltsa.nfreq - 1);
    let k_hi = ltsa
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, ltsa.nfreq);

    let dt = (ltsa.times_sec[1] - ltsa.times_sec[0]).max(1e-3);

    // Average linear power across the vessel frequency band per LTSA column
    let mut band_db = Vec::with_capacity(ltsa.ntime);
    for t in 0..ltsa.ntime {
        let base = t * ltsa.nfreq;
        let mut p_sum = 0.0;
        for k in k_lo..k_hi {
            let db = ltsa.data_db_f32[base + k] as f64;
            // Non-finite bins (e.g. NaN-masked disk noise upstream) count
            // as silence, never as infinite power.
            p_sum += if db.is_finite() {
                10.0_f64.powf(db.clamp(-300.0, 300.0) / 10.0)
            } else {
                0.0
            };
        }
        band_db.push(10.0 * (p_sum / (k_hi - k_lo) as f64).max(1e-300).log10());
    }

    let half_win =
        (((cfg.background_window_sec / dt) * 0.5).round().max(2.0) as usize).min(ltsa.ntime);
    let mut snr = Vec::with_capacity(ltsa.ntime);
    let mut buf = Vec::with_capacity((2 * half_win + 1).min(ltsa.ntime));

    for t in 0..ltsa.ntime {
        let lo = t.saturating_sub(half_win);
        let hi = (t + half_win + 1).min(ltsa.ntime);
        buf.clear();
        buf.extend_from_slice(&band_db[lo..hi]);
        buf.sort_by(|a, b| a.total_cmp(b));
        let ambient = buf[buf.len() / 2];
        snr.push(band_db[t] - ambient);
    }

    let mut spans = Vec::new();
    let mut active = false;
    let mut s_idx = 0usize;
    let mut peak = 0.0f64;

    for t in 0..ltsa.ntime {
        if snr[t] >= cfg.snr_threshold_db {
            if !active {
                active = true;
                s_idx = t;
                peak = snr[t];
            } else {
                peak = peak.max(snr[t]);
            }
        } else if active {
            spans.push((
                (ltsa.times_sec[s_idx] - 0.5 * dt).max(0.0),
                ltsa.times_sec[t - 1] + 0.5 * dt,
                peak,
            ));
            active = false;
        }
    }
    if active {
        spans.push((
            (ltsa.times_sec[s_idx] - 0.5 * dt).max(0.0),
            ltsa.times_sec[ltsa.ntime - 1] + 0.5 * dt,
            peak,
        ));
    }

    merge_spans(
        spans,
        cfg.min_duration_sec,
        cfg.max_duration_sec,
        cfg.merge_gap_sec,
    )
    .into_iter()
    .map(|(start_sec, end_sec, snr_db)| {
        // Loudest in-band bin inside the span, not the band midpoint.
        let t0 = ltsa
            .times_sec
            .partition_point(|&t| t < start_sec)
            .min(ltsa.ntime - 1);
        let t1 = ltsa
            .times_sec
            .partition_point(|&t| t <= end_sec)
            .clamp(t0 + 1, ltsa.ntime);
        let mut peak_hz = 0.5 * (cfg.low_freq_hz + cfg.high_freq_hz);
        let mut peak_db = f32::NEG_INFINITY;
        for tt in t0..t1 {
            for k in k_lo..k_hi {
                let db = ltsa.data_db_f32[tt * ltsa.nfreq + k];
                if db.is_finite() && db > peak_db {
                    peak_db = db;
                    peak_hz = ltsa.freqs_hz[k];
                }
            }
        }
        DetectionEvent {
            start_sec,
            end_sec,
            low_freq_hz: cfg.low_freq_hz,
            high_freq_hz: cfg.high_freq_hz,
            peak_freq_hz: Some(peak_hz),
            snr_db,
            confidence: (snr_db / (cfg.snr_threshold_db + 10.0)).clamp(0.0, 1.0),
            label: "Vessel_Transit".into(),
            detector: "ShipDetector".into(),
            notes: format!(
                "Duration {:.0} s, +{:.1} dB above ambient",
                end_sec - start_sec,
                snr_db
            ),
        }
    })
    .collect()
}
