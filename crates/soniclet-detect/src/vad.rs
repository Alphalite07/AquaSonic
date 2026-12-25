use crate::types::{merge_spans, DetectionEvent};
use serde::{Deserialize, Serialize};

/// Energy-based Voice / Bioacoustic Activity & Syllable Segmenter config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VadConfig {
    pub frame_ms: f64,
    pub hop_ms: f64,
    /// dB above the 20th-percentile background RMS floor.
    pub threshold_db: f64,
    pub min_duration_sec: f64,
    pub max_duration_sec: f64,
    pub merge_gap_sec: f64,
    pub label: String,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 25.0,
            hop_ms: 10.0,
            threshold_db: 8.0,
            min_duration_sec: 0.04,
            max_duration_sec: 20.0,
            merge_gap_sec: 0.12,
            label: "Acoustic_Activity".into(),
        }
    }
}

/// Segment active vocalization bouts / syllables from time-domain audio.
pub fn run_vad_segmenter(
    samples: &[f64],
    sample_rate: f64,
    cfg: &VadConfig,
) -> Vec<DetectionEvent> {
    if !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !cfg.frame_ms.is_finite()
        || cfg.frame_ms <= 0.0
        || !cfg.hop_ms.is_finite()
        || cfg.hop_ms <= 0.0
        || !cfg.threshold_db.is_finite()
        || cfg.threshold_db <= 0.0
    {
        return Vec::new();
    }
    let frame_len = ((cfg.frame_ms * 1e-3) * sample_rate).round().max(16.0) as usize;
    let hop = ((cfg.hop_ms * 1e-3) * sample_rate).round().max(8.0) as usize;
    if samples.len() < frame_len {
        return Vec::new();
    }

    let n_frames = (samples.len() - frame_len) / hop + 1;
    let mut rms_db = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let s0 = f * hop;
        let sl = &samples[s0..s0 + frame_len];
        if sl.iter().any(|v| !v.is_finite()) {
            // Corrupt frame: treat as silence, never as activity.
            rms_db.push(-3000.0);
            continue;
        }
        let mean = sl.iter().sum::<f64>() / frame_len as f64;
        let sq = sl.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / frame_len as f64;
        rms_db.push(10.0 * sq.max(1e-300).log10());
    }

    let mut sorted = rms_db.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let noise_floor = sorted[(sorted.len() as f64 * 0.20) as usize];

    let mut spans = Vec::new();
    let mut active = false;
    let mut start_f = 0usize;
    let mut peak = 0.0f64;

    for (f, &frame_db) in rms_db.iter().enumerate() {
        let snr = frame_db - noise_floor;
        if snr >= cfg.threshold_db {
            if !active {
                active = true;
                start_f = f;
                peak = snr;
            } else {
                peak = peak.max(snr);
            }
        } else if active {
            let s = (start_f * hop) as f64 / sample_rate;
            let e = ((f - 1) * hop + frame_len) as f64 / sample_rate;
            spans.push((s, e, peak));
            active = false;
        }
    }
    if active {
        let s = (start_f * hop) as f64 / sample_rate;
        let e = samples.len() as f64 / sample_rate;
        spans.push((s, e, peak));
    }

    merge_spans(
        spans,
        cfg.min_duration_sec,
        cfg.max_duration_sec,
        cfg.merge_gap_sec,
    )
    .into_iter()
    .map(|(start_sec, end_sec, snr_db)| DetectionEvent {
        start_sec,
        end_sec,
        low_freq_hz: 0.0,
        high_freq_hz: sample_rate * 0.5,
        peak_freq_hz: None,
        snr_db,
        confidence: (snr_db / (cfg.threshold_db + 15.0)).clamp(0.0, 1.0),
        label: cfg.label.clone(),
        detector: "VAD_Segmenter".into(),
        notes: format!("+{:.1} dB above 20th-pct noise floor", snr_db),
    })
    .collect()
}

#[cfg(test)]
mod detector_tests {
    use super::*;
    use crate::bled::{run_bled, BledConfig};
    use crate::ship::{run_ship_detector, ShipDetectorConfig};
    use crate::spice::{run_spice_click_detector, SpiceClickConfig};
    use crate::xcorr::{run_template_match, TemplateMatchConfig};
    use soniclet_core::{CalibrationMode, SampleRepresentation};
    use soniclet_dsp::{
        compute_ltsa_columns, compute_spectrogram, LtsaConfig, SpectrogramConfig, WindowKind,
    };
    use std::f64::consts::PI;

    #[test]
    fn bled_and_xcorr_detect_synthetic_calls() {
        let fs = 16_000.0;
        let dur_sec = 4.0;
        let n = (fs * dur_sec) as usize;
        // Low-level deterministic pseudo-noise + a clean 2000 Hz call between 1.5 s and 2.0 s
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 42;
        for (i, sample) in x.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 10.0;
            let t = i as f64 / fs;
            let call = if (1.5..=2.0).contains(&t) {
                400.0 * (2.0 * PI * 2000.0 * t).sin()
            } else {
                0.0
            };
            *sample = noise + call;
        }

        let spec = compute_spectrogram(
            &x,
            fs,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 50.0,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();

        // 1. BLED check
        let hits = run_bled(
            &spec,
            &BledConfig {
                low_freq_hz: 1500.0,
                high_freq_hz: 2500.0,
                snr_threshold_db: 10.0,
                background_window_sec: 3.0,
                min_duration_sec: 0.2,
                ..Default::default()
            },
        );
        assert_eq!(hits.len(), 1);
        assert!((hits[0].start_sec - 1.5).abs() < 0.1);
        assert!((hits[0].end_sec - 2.0).abs() < 0.1);

        // 2. Spectrogram Cross-Correlation check (extract exact patch around 1.5-2.0s)
        let k_lo = spec.freqs_hz.partition_point(|&f| f < 1600.0);
        let tpl_bins = 24;
        let t_start = spec.times_sec.partition_point(|&t| t < 1.55);
        let tpl_cols = 20;
        let mut tpl = Vec::with_capacity(tpl_cols * tpl_bins);
        for c in 0..tpl_cols {
            let base = (t_start + c) * spec.nfreq + k_lo;
            tpl.extend_from_slice(&spec.psd_db_f32[base..base + tpl_bins]);
        }
        let matches = run_template_match(
            &spec,
            k_lo,
            tpl_cols,
            tpl_bins,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.90,
                min_separation_sec: 0.5,
                label: "Whistle".into(),
            },
        );
        assert!(!matches.is_empty());
        assert!(matches[0].confidence > 0.99);
    }

    #[test]
    fn spice_click_detector_measures_exact_ici() {
        let fs = 100_000.0;
        let n = 50_000; // 0.5 s
        let mut x = vec![0.0f64; n];
        // Tiny ambient floor
        let mut rng: u64 = 1337;
        for s in &mut x {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 2.0;
        }
        // Inject 5 odontocete-like 30 kHz Gaussian-enveloped clicks spaced exactly 50 ms apart!
        for k in 0..5 {
            let center = 10_000 + k * 5_000; // every 50 ms
            for d in -40i32..=40 {
                let idx = (center + d) as usize;
                let env = (-0.5 * (d as f64 / 8.0).powi(2)).exp();
                x[idx] += 2000.0 * env * (2.0 * PI * 30_000.0 * (d as f64) / fs).cos();
            }
        }

        let clicks = run_spice_click_detector(
            &x,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 15_000.0,
                high_freq_hz: 45_000.0,
                tkeo_mad_multiplier: 15.0,
                min_ici_ms: 10.0,
                click_window_ms: 1.5,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(clicks.len(), 5, "Expected 5 clicks, got {}", clicks.len());
        for c in &clicks[1..] {
            let ici = c.ici_ms.unwrap();
            assert!(
                (ici - 50.0).abs() < 1.0,
                "Expected 50 ms ICI, got {:.2} ms",
                ici
            );
            assert!(
                (c.peak_freq_hz - 30_000.0).abs() < 3000.0,
                "Expected ~30 kHz peak freq, got {:.0} Hz",
                c.peak_freq_hz
            );
        }
    }

    #[test]
    fn ship_detector_tracks_sustained_low_freq_transit() {
        let fs = 2_000.0;
        let n = 40_000; // 20 seconds total, 1 s LTSA bins
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 99;
        for (i, sample) in x.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let ambient = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 10.0;
            let t = i as f64 / fs;
            let ship = if (7.0..=13.0).contains(&t) {
                300.0 * (2.0 * PI * 120.0 * t).sin()
            } else {
                0.0
            };
            *sample = ambient + ship;
        }
        let ltsa = compute_ltsa_columns(
            &x,
            fs,
            &LtsaConfig {
                tave_sec: 1.0,
                nfft: 256,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();

        let ships = run_ship_detector(
            &ltsa,
            &ShipDetectorConfig {
                low_freq_hz: 20.0,
                high_freq_hz: 500.0,
                snr_threshold_db: 6.0,
                background_window_sec: 18.0,
                min_duration_sec: 4.0,
                max_duration_sec: 15.0,
                merge_gap_sec: 2.0,
            },
        );
        assert_eq!(ships.len(), 1);
    }

    #[test]
    fn vad_segments_activity_and_silence_controls_stay_quiet() {
        let fs = 16_000.0;
        let n = 64_000; // 4 s
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 7;
        for (i, sample) in x.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 4.0;
            let t = i as f64 / fs;
            let call = if (1.0..=1.6).contains(&t) || (2.5..=3.0).contains(&t) {
                800.0 * (2.0 * PI * 1200.0 * t).sin()
            } else {
                0.0
            };
            *sample = noise + call;
        }
        let hits = run_vad_segmenter(&x, fs, &VadConfig::default());
        assert_eq!(hits.len(), 2, "expected 2 bouts, got {:?}", hits);
        assert!((hits[0].start_sec - 1.0).abs() < 0.1);
        assert!((hits[1].start_sec - 2.5).abs() < 0.1);

        // Silence and steady noise-only controls must not fire.
        assert!(run_vad_segmenter(&vec![0.0; n], fs, &VadConfig::default()).is_empty());
        let mut rng2: u64 = 123;
        let noise_only: Vec<f64> = (0..n)
            .map(|_| {
                rng2 = rng2.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng2 >> 33) as f64 / (u32::MAX as f64) - 0.5) * 4.0
            })
            .collect();
        assert!(run_vad_segmenter(&noise_only, fs, &VadConfig::default()).is_empty());
        // Invalid inputs: empty, never panic.
        assert!(run_vad_segmenter(&x, 0.0, &VadConfig::default()).is_empty());
        assert!(run_vad_segmenter(&[], fs, &VadConfig::default()).is_empty());
        let mut nan_x = x.clone();
        nan_x[100] = f64::NAN;
        let _ = run_vad_segmenter(&nan_x, fs, &VadConfig::default());
    }

    #[test]
    fn detectors_reject_invalid_inputs_without_panicking() {
        // SPICE: zero sample rate and NaN samples are typed errors.
        let x = vec![0.0f64; 10_000];
        assert!(run_spice_click_detector(&x, 0.0, &SpiceClickConfig::default()).is_err());
        let mut nan_x = x.clone();
        nan_x[5] = f64::NAN;
        assert!(run_spice_click_detector(&nan_x, 100_000.0, &SpiceClickConfig::default()).is_err());
        // SPICE silence control: no clicks.
        assert!(run_spice_click_detector(
            &x,
            100_000.0,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 40_000.0,
                ..Default::default()
            }
        )
        .unwrap()
        .is_empty());

        // BLED / XCorr / Ship with inconsistent result shapes: empty, no panic.
        let spec = compute_spectrogram(
            &vec![0.0; 8192],
            16_000.0,
            &SpectrogramConfig::default(),
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        assert!(
            run_bled(&spec, &BledConfig::default()).is_empty(),
            "silence must not trigger BLED"
        );
        assert!(run_template_match(
            &spec,
            usize::MAX - 1,
            4,
            4,
            &[0.0; 16],
            &TemplateMatchConfig::default()
        )
        .is_empty());
        assert!(run_template_match(
            &spec,
            0,
            usize::MAX,
            usize::MAX,
            &[],
            &TemplateMatchConfig::default()
        )
        .is_empty());
    }
}
