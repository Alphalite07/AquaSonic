//! Triton Fish Chorus & Pulse-Train Remora (Sciaenidae / coastal fish chorus detector).

use crate::types::{merge_spans, DetectionEvent};
use serde::{Deserialize, Serialize};
use soniclet_dsp::{design_butterworth_sos, sosfiltfilt, FilterBand};

/// Configuration for band-limited fish chorus & rhythmic pulse-train detection (100–1200 Hz).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FishChorusConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Envelope frame duration in milliseconds (default `20.0` ms).
    pub envelope_window_ms: f64,
    /// SNR threshold above recording median band energy (default `6.0` dB).
    pub snr_threshold_db: f64,
    /// Minimum chorus bout duration in seconds (default `0.5` s).
    pub min_bout_sec: f64,
    /// Minimum rhythmic pulse rate in Hz (default `2.0` Hz).
    pub min_pulse_rate_hz: f64,
    /// Maximum rhythmic pulse rate in Hz (default `25.0` Hz).
    pub max_pulse_rate_hz: f64,
}

impl Default for FishChorusConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 100.0,
            high_freq_hz: 1_200.0,
            envelope_window_ms: 20.0,
            snr_threshold_db: 6.0,
            min_bout_sec: 0.5,
            min_pulse_rate_hz: 2.0,
            max_pulse_rate_hz: 25.0,
        }
    }
}

/// A single detected fish chorus / pulse-train bout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishChorusBout {
    pub start_sec: f64,
    pub end_sec: f64,
    pub mean_snr_db: f64,
    pub pulse_rate_hz: f64,
    pub chorus_energy_index_db: f64,
}

/// Full result of the Fish Chorus & Pulse-Train detector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishChorusResult {
    pub bouts: Vec<FishChorusBout>,
    pub pulse_rate_hz: f64,
    pub chorus_energy_index_db: f64,
    pub events: Vec<DetectionEvent>,
}

/// Detect band-limited rhythmic fish pulse trains (100–1200 Hz) and sustained chorus energy envelopes.
pub fn run_fish_chorus_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &FishChorusConfig,
) -> FishChorusResult {
    if samples.len() < 128 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return FishChorusResult {
            bouts: Vec::new(),
            pulse_rate_hz: 0.0,
            chorus_energy_index_db: 0.0,
            events: Vec::new(),
        };
    }

    let nyq = 0.5 * sample_rate;
    let hi = cfg.high_freq_hz.min(nyq * 0.92);
    let lo = cfg.low_freq_hz.clamp(10.0, (hi - 10.0).max(11.0));
    let filtered = match design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sample_rate,
        4,
    ) {
        Ok(sos) => sosfiltfilt(&sos, samples),
        Err(_) => samples.to_vec(),
    };

    // Short-window RMS envelope (step = window / 2 for 50% overlap)
    let win = ((cfg.envelope_window_ms.clamp(5.0, 100.0) / 1000.0) * sample_rate).round() as usize;
    let win = win.clamp(16, (filtered.len() / 4).max(16));
    let hop = (win / 2).max(1);
    let env_sr = sample_rate / hop as f64;
    let n_frames = (filtered.len().saturating_sub(win)) / hop + 1;
    if n_frames < 4 {
        return FishChorusResult {
            bouts: Vec::new(),
            pulse_rate_hz: 0.0,
            chorus_energy_index_db: 0.0,
            events: Vec::new(),
        };
    }

    let mut env_lin = Vec::with_capacity(n_frames);
    let mut env_db = Vec::with_capacity(n_frames);
    let mut times_sec = Vec::with_capacity(n_frames);
    for m in 0..n_frames {
        let s0 = m * hop;
        let slice = &filtered[s0..s0 + win];
        let ms = slice.iter().map(|&v| v * v).sum::<f64>() / win as f64;
        let rms = ms.sqrt();
        env_lin.push(rms);
        env_db.push(10.0 * ms.max(1e-30).log10());
        times_sec.push((s0 as f64 + 0.5 * win as f64) / sample_rate);
    }

    // Background noise floor = 25th percentile of band envelope dB
    let mut sorted_db = env_db.clone();
    sorted_db.sort_by(|a, b| a.total_cmp(b));
    let bg_db = sorted_db[sorted_db.len() / 4];
    let chorus_energy_index_db = (sorted_db[(sorted_db.len() * 9) / 10] - bg_db).max(0.0);

    // Smooth 5-frame moving average of SNR for bout segmentation
    let dt = hop as f64 / sample_rate;
    let mut spans = Vec::new();
    let mut active = false;
    let mut s0_idx = 0usize;
    let mut peak_snr = 0.0_f64;

    for i in 0..n_frames {
        let a = i.saturating_sub(2);
        let b = (i + 3).min(n_frames);
        let sm_db = env_db[a..b].iter().sum::<f64>() / (b - a) as f64;
        let snr = sm_db - bg_db;
        if snr >= cfg.snr_threshold_db {
            if !active {
                active = true;
                s0_idx = i;
                peak_snr = snr;
            } else {
                peak_snr = peak_snr.max(snr);
            }
        } else if active {
            spans.push((
                (times_sec[s0_idx] - 0.5 * dt).max(0.0),
                times_sec[i - 1] + 0.5 * dt,
                peak_snr,
            ));
            active = false;
        }
    }
    if active {
        spans.push((
            (times_sec[s0_idx] - 0.5 * dt).max(0.0),
            times_sec[n_frames - 1] + 0.5 * dt,
            peak_snr,
        ));
    }

    let merged = merge_spans(spans, cfg.min_bout_sec.max(0.1), 3600.0, 0.4);
    let mut bouts = Vec::with_capacity(merged.len());
    let mut events = Vec::with_capacity(merged.len());

    for (start_sec, end_sec, pk_snr) in merged {
        let f0 = times_sec.partition_point(|&t| t < start_sec);
        let f1 = times_sec.partition_point(|&t| t <= end_sec).max(f0 + 1).min(n_frames);
        let seg_env = &env_lin[f0..f1];
        let seg_db = &env_db[f0..f1];
        let mean_snr = seg_db.iter().map(|&d| d - bg_db).sum::<f64>() / seg_db.len().max(1) as f64;
        let pr = estimate_pulse_rate_hz(seg_env, env_sr, cfg.min_pulse_rate_hz, cfg.max_pulse_rate_hz);

        bouts.push(FishChorusBout {
            start_sec,
            end_sec,
            mean_snr_db: mean_snr,
            pulse_rate_hz: pr,
            chorus_energy_index_db: pk_snr,
        });
        events.push(DetectionEvent {
            start_sec,
            end_sec,
            low_freq_hz: lo,
            high_freq_hz: hi,
            peak_freq_hz: Some(0.5 * (lo + hi)),
            snr_db: mean_snr,
            confidence: (mean_snr / (cfg.snr_threshold_db + 12.0)).clamp(0.0, 1.0),
            label: "Fish_Chorus".into(),
            detector: "Soniclet_FishChorus".into(),
            notes: format!(
                "pulse_rate={:.1} Hz, chorus_idx={:.1} dB",
                pr, pk_snr
            ),
        });
    }

    let pulse_rate_hz = if !bouts.is_empty() {
        bouts.iter().map(|b| b.pulse_rate_hz).sum::<f64>() / bouts.len() as f64
    } else {
        estimate_pulse_rate_hz(&env_lin, env_sr, cfg.min_pulse_rate_hz, cfg.max_pulse_rate_hz)
    };

    FishChorusResult {
        bouts,
        pulse_rate_hz,
        chorus_energy_index_db,
        events,
    }
}

fn estimate_pulse_rate_hz(env: &[f64], env_sr: f64, min_hz: f64, max_hz: f64) -> f64 {
    let n = env.len();
    if n < 8 || env_sr <= 0.0 || max_hz <= min_hz {
        return 0.0;
    }
    let lag_min = (env_sr / max_hz).floor().max(2.0) as usize;
    let lag_max = ((env_sr / min_hz).ceil() as usize).min(n / 2);
    if lag_max <= lag_min {
        return 0.0;
    }

    let mean = env.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = env.iter().map(|&v| v - mean).collect();
    let var: f64 = centered.iter().map(|&v| v * v).sum();
    if var <= 1e-24 {
        return 0.0;
    }

    let mut best_lag = lag_min;
    let mut best_ac = f64::NEG_INFINITY;
    for lag in lag_min..=lag_max {
        let mut s = 0.0_f64;
        for i in 0..(n - lag) {
            s += centered[i] * centered[i + lag];
        }
        let ac = s / var;
        if ac > best_ac {
            best_ac = ac;
            best_lag = lag;
        }
    }
    if best_ac > 0.15 {
        env_sr / best_lag as f64
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn fish_chorus_detector_finds_rhythmic_sciaenid_pulse_train() {
        let fs = 8_000.0;
        let dur = 4.0;
        let n = (fs * dur) as usize;
        let mut rng: u64 = 101;
        let mut sig = vec![0.0_f64; n];

        // Background ambient noise + 1.8 s Sciaenid fish chorus bout with 8 Hz rhythmic pulses @ 420 Hz
        for (i, slot) in sig.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.04;
            let t = i as f64 / fs;
            let mut s = noise;
            if (1.0..=2.8).contains(&t) {
                let pulse_env = (0.5 * (1.0 + (2.0 * PI * 8.0 * t).cos())).powi(4);
                s += 0.8 * pulse_env * (2.0 * PI * 420.0 * t).sin();
            }
            *slot = s;
        }

        let res = run_fish_chorus_detector(&sig, fs, &FishChorusConfig::default());
        assert_eq!(res.bouts.len(), 1, "Expected 1 fish chorus bout, got {:?}", res.bouts);
        assert_eq!(res.events.len(), 1);
        assert!(
            (res.pulse_rate_hz - 8.0).abs() < 1.5,
            "Expected pulse rate ~8.0 Hz, got {:.2} Hz",
            res.pulse_rate_hz
        );
        assert!(res.chorus_energy_index_db > 10.0);
    }
}
