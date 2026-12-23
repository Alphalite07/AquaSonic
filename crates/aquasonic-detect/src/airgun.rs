use crate::types::DetectionEvent;
use aquasonic_core::AquaResult;
use aquasonic_dsp::{design_butterworth_sos, sosfiltfilt, FilterBand};
use serde::{Deserialize, Serialize};

/// Scripps Triton `Airgun-Detector` config: low-frequency broadband pulses + regular IPI cadence check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirgunConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Envelope SNR multiplier above rolling MAD ambient floor.
    pub mad_multiplier: f64,
    /// Expected seismic airgun Inter-Pulse Interval (IPI) range in seconds (typically 5–20 s).
    pub min_ipi_sec: f64,
    pub max_ipi_sec: f64,
    /// Relative IPI regularity tolerance (e.g., 0.25 = ±25% around median shot interval).
    pub ipi_tolerance_frac: f64,
    /// Minimum consecutive regular shots required to confirm an airgun survey line.
    pub min_consecutive_shots: usize,
}

impl Default for AirgunConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 10.0,
            high_freq_hz: 500.0,
            mad_multiplier: 6.0,
            min_ipi_sec: 4.0,
            max_ipi_sec: 25.0,
            ipi_tolerance_frac: 0.25,
            min_consecutive_shots: 3,
        }
    }
}

/// Detect seismic survey airgun shots by combining 10–500 Hz broadband impulsive energy
/// with regular Inter-Pulse Interval (IPI) cadence verification.
pub fn run_airgun_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &AirgunConfig,
) -> AquaResult<Vec<DetectionEvent>> {
    if samples.len() < 256 || sample_rate <= 0.0 {
        return Ok(Vec::new());
    }
    let nyq = sample_rate * 0.5;
    let hi = cfg.high_freq_hz.min(nyq * 0.95);
    let lo = cfg.low_freq_hz.clamp(1.0, hi * 0.8);

    let sos = design_butterworth_sos(
        FilterBand::Bandpass { low_hz: lo, high_hz: hi },
        sample_rate,
        4,
    )?;
    let filt = sosfiltfilt(&sos, samples);

    // 100 ms short-term RMS envelope (50 ms hop)
    let win = (0.10 * sample_rate).round().max(8.0) as usize;
    let hop = (0.05 * sample_rate).round().max(4.0) as usize;
    if filt.len() < win {
        return Ok(Vec::new());
    }
    let nf = (filt.len() - win) / hop + 1;
    let mut env = Vec::with_capacity(nf);
    for f in 0..nf {
        let s0 = f * hop;
        let sq = filt[s0..s0 + win].iter().map(|&v| v * v).sum::<f64>() / win as f64;
        env.push(sq.sqrt());
    }

    // Robust Median + MAD background floor
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad = (devs[devs.len() / 2] * 1.4826).max(1e-12);
    let thresh = median + cfg.mad_multiplier * mad;

    // Pick pulse peaks spaced at least `min_ipi_sec * 0.5` apart
    let min_sep_frames = ((cfg.min_ipi_sec * 0.5) / (hop as f64 / sample_rate)).round().max(2.0) as usize;
    let mut peaks: Vec<(f64, f64)> = Vec::new(); // (time_sec, snr_db)
    let mut i = 0usize;
    while i < nf {
        if env[i] >= thresh {
            let end = (i + min_sep_frames).min(nf);
            let mut best_i = i;
            let mut best_v = env[i];
            for j in (i + 1)..end {
                if env[j] > best_v {
                    best_v = env[j];
                    best_i = j;
                }
            }
            let t = (best_i * hop + win / 2) as f64 / sample_rate;
            let snr_db = 20.0 * (best_v / (median + mad)).max(1.0).log10();
            peaks.push((t, snr_db));
            i = best_i + min_sep_frames;
        } else {
            i += 1;
        }
    }

    if peaks.len() < cfg.min_consecutive_shots {
        return Ok(Vec::new());
    }

    // Validate regular Inter-Pulse Interval (IPI) trains
    let mut confirmed_indices = vec![false; peaks.len()];
    let mut shot_ipis: Vec<Option<f64>> = vec![None; peaks.len()];

    for k in 1..peaks.len() {
        let ipi = peaks[k].0 - peaks[k - 1].0;
        if ipi >= cfg.min_ipi_sec && ipi <= cfg.max_ipi_sec {
            shot_ipis[k] = Some(ipi);
        }
    }

    // Find runs of regular consecutive IPIs
    let mut run_start = 0usize;
    while run_start + 1 < peaks.len() {
        if let Some(ref_ipi) = shot_ipis[run_start + 1] {
            let mut run_end = run_start + 1;
            while run_end + 1 < peaks.len() {
                if let Some(next_ipi) = shot_ipis[run_end + 1] {
                    if (next_ipi - ref_ipi).abs() / ref_ipi <= cfg.ipi_tolerance_frac {
                        run_end += 1;
                        continue;
                    }
                }
                break;
            }
            let count = run_end - run_start + 1;
            if count >= cfg.min_consecutive_shots {
                for idx in run_start..=run_end {
                    confirmed_indices[idx] = true;
                }
            }
            run_start = run_end;
        } else {
            run_start += 1;
        }
    }

    let mut events = Vec::new();
    for (idx, &(t, snr_db)) in peaks.iter().enumerate() {
        if !confirmed_indices[idx] {
            continue;
        }
        let ipi_note = shot_ipis[idx]
            .map(|d| format!("IPI={:.2} s", d))
            .unwrap_or_else(|| "Airgun train start".into());
        events.push(DetectionEvent {
            start_sec: (t - 0.15).max(0.0),
            end_sec: t + 0.35,
            low_freq_hz: lo,
            high_freq_hz: hi,
            peak_freq_hz: Some(0.5 * (lo + hi)),
            snr_db,
            confidence: (snr_db / 24.0).clamp(0.0, 1.0),
            label: "Airgun_Pulse".into(),
            detector: "AirgunDetector".into(),
            notes: ipi_note,
        });
    }
    Ok(events)
}