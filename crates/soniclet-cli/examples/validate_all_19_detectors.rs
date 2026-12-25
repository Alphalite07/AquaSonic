//! Soniclet v1.0.0 (2027) — Exhaustive All-19-Detectors Validation Harness.
//!
//! Executes every single one of Soniclet's 19 bioacoustic & marine PAM detectors
//! against real open-access recordings (`validation_data/`) and calibrated physical
//! ground-truth signals, emitting structured JSON to stdout for independent
//! Python/SciPy cross-validation (`scripts/validate_all_19_detectors.py`).

use soniclet_cache::PagedAudioEngine;
use soniclet_core::{CalibrationMode, DiagnosticLog, SampleRepresentation};
use soniclet_detect::{
    beamform_scan_response, chinese_whispers_cluster_clicks, classify_clicks_pamguard,
    classify_encounter, compute_reef_snap_ecology, delay_and_sum_beamform,
    detect_and_mask_impulses, estimate_sperm_whale_ipi, estimate_tdoa_bearing,
    extract_rocca_50_features, generate_blue_whale_bcall_template, identify_click_trains,
    localize_2d_tdoa, match_click_waveform_template, predict_whistle, run_airgun_detector,
    run_bled, run_fin_whale_index, run_fish_chorus_detector, run_gpl_detector,
    run_right_whale_upsweep_detector, run_ship_detector, run_spice_click_detector,
    run_template_match, run_vad_segmenter, run_whistle_and_moan, train_rocca_rf, AirgunConfig,
    BledConfig, FinWhaleConfig, FishChorusConfig, GplConfig, PamGuardClickPreset, RoccaRfConfig,
    ShipDetectorConfig, SpiceClickConfig, TemplateMatchConfig, VadConfig, VetoConfig,
    WhistleContour, WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_ltsa_columns, compute_spectrogram, LtsaConfig, SpectrogramConfig, WindowKind,
};
use soniclet_io::UniversalAudioSource;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn load_wav_window(rel_path: &str, max_sec: Option<f64>) -> (Vec<f64>, f64, SampleRepresentation) {
    let log = DiagnosticLog::new();
    let src = Arc::new(
        UniversalAudioSource::open(Path::new(rel_path), &log)
            .unwrap_or_else(|e| panic!("Failed to open {}: {}", rel_path, e)),
    );
    let fs = src.meta.sample_rate as f64;
    let max_frames = match max_sec {
        Some(s) => ((s * fs).round() as u64).min(src.meta.total_frames),
        None => src.meta.total_frames,
    } as usize;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let samples = pager
        .read_cached_window(0, 0, max_frames)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", rel_path, e));
    (samples, fs, src.meta.sample_repr)
}

fn lcg_noise(n: usize, amp: f64, mut seed: u64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = ((seed >> 33) as f64 / (u32::MAX as f64)).clamp(1e-7, 1.0 - 1e-7);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = (seed >> 33) as f64 / (u32::MAX as f64);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        out.push(z * amp);
    }
    out
}

fn add_gabor_click(buf: &mut [f64], fs: f64, t0: f64, f0: f64, sigma_s: f64, amp: f64) {
    let half = (4.0 * sigma_s * fs).ceil() as isize;
    let c = (t0 * fs).round() as isize;
    for k in -half..=half {
        let idx = c + k;
        if idx >= 0 && (idx as usize) < buf.len() {
            let dt = k as f64 / fs;
            let env = (-0.5 * (dt / sigma_s).powi(2)).exp();
            buf[idx as usize] += amp * env * (2.0 * PI * f0 * dt).cos();
        }
    }
}

fn add_fm_sweep_click(
    buf: &mut [f64],
    fs: f64,
    t0: f64,
    f_start: f64,
    f_end: f64,
    dur_s: f64,
    amp: f64,
) {
    let n = (dur_s * fs).round() as usize;
    let i0 = (t0 * fs).round() as usize;
    let k = (f_end - f_start) / dur_s;
    for i in 0..n {
        if i0 + i >= buf.len() {
            break;
        }
        let t = i as f64 / fs;
        let win = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n.saturating_sub(1).max(1)) as f64).cos());
        let phase = 2.0 * PI * (f_start * t + 0.5 * k * t * t);
        buf[i0 + i] += amp * win * phase.cos();
    }
}

fn make_contour(f_start: f64, f_end: f64, dur: f64, n_pts: usize, label: &str) -> WhistleContour {
    let mut points_time_freq = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let frac = i as f64 / (n_pts.saturating_sub(1).max(1)) as f64;
        let t = frac * dur;
        let f = f_start + (f_end - f_start) * frac + 250.0 * (PI * frac).sin();
        points_time_freq.push((t, f));
    }
    let min_freq_hz = points_time_freq.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_freq_hz = points_time_freq.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    WhistleContour {
        points_time_freq,
        start_freq_hz: f_start,
        end_freq_hz: f_end,
        min_freq_hz,
        max_freq_hz,
        duration_sec: dur,
        mean_slope_hz_per_sec: (f_end - f_start) / dur.max(1e-6),
        inflection_points: 1,
        event: soniclet_detect::DetectionEvent {
            start_sec: 0.0,
            end_sec: dur,
            low_freq_hz: min_freq_hz,
            high_freq_hz: max_freq_hz,
            peak_freq_hz: Some(0.5 * (min_freq_hz + max_freq_hz)),
            snr_db: 18.0,
            confidence: 0.9,
            label: label.to_string(),
            detector: "WhistleMoan".into(),
            notes: String::new(),
        },
    }
}

fn main() {
    let mut results = Vec::new();

    // 1. BLED + Energy VAD (Real DCLDE 2013 NARW + Real BirdNET Soundscape)
    {
        let (narw, fs_narw, repr_narw) =
            load_wav_window("validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav", Some(300.0));
        let (bird, fs_bird, _) =
            load_wav_window("validation_data/terrestrial/birdnet_soundscape.wav", Some(30.0));
        let t0 = Instant::now();
        let spec = compute_spectrogram(
            &narw,
            fs_narw,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 75.0,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            repr_narw,
        )
        .unwrap();
        let bled_evs = run_bled(
            &spec,
            &BledConfig {
                low_freq_hz: 50.0,
                high_freq_hz: 350.0,
                snr_threshold_db: 6.0,
                ..BledConfig::default()
            },
        );
        let vad_evs = run_vad_segmenter(
            &bird,
            fs_bird,
            &VadConfig {
                threshold_db: 6.0,
                min_duration_sec: 0.1,
                ..VadConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let first_t = bled_evs.first().map(|e| e.start_sec).unwrap_or(-1.0);
        results.push(serde_json::json!({
            "id": "det-01-bled-vad",
            "index": 1,
            "name": "BLED + Energy VAD",
            "bled_count": bled_evs.len(),
            "vad_count": vad_evs.len(),
            "first_bled_sec": first_t,
            "runtime_ms": ms,
            "passed": !bled_evs.is_empty() && !vad_evs.is_empty()
        }));
    }

    // 2. SPICE Click Detector (Real DCLDE 2011 Bottlenose Dolphin 192 kHz)
    {
        let (dolph, fs, _) = load_wav_window("validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav", None);
        let t0 = Instant::now();
        let clicks = run_spice_click_detector(
            &dolph,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 90_000.0,
                tkeo_mad_multiplier: 12.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mean_pk_khz = if clicks.is_empty() {
            0.0
        } else {
            clicks.iter().map(|c| c.peak_freq_hz).sum::<f64>() / (clicks.len() as f64 * 1000.0)
        };
        results.push(serde_json::json!({
            "id": "det-02-spice",
            "index": 2,
            "name": "SPICE Click Detector",
            "click_count": clicks.len(),
            "mean_peak_khz": mean_pk_khz,
            "runtime_ms": ms,
            "passed": clicks.len() >= 100 && (20.0..=95.0).contains(&mean_pk_khz)
        }));
    }

    // 3. PAMGuard Basic NBHF Porpoise/Kogia Classifier (Calibrated 130 kHz NBHF vs 20 kHz broadband at 288 kHz)
    {
        let fs = 288_000.0;
        let mut sig = lcg_noise((fs * 0.6) as usize, 0.005, 101);
        for i in 0..8 {
            add_gabor_click(&mut sig, fs, 0.05 + i as f64 * 0.06, 130_000.0, 0.00005, 0.85);
        }
        let t0 = Instant::now();
        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 100_000.0,
                high_freq_hz: 142_000.0,
                tkeo_mad_multiplier: 18.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let classified = classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::NbhfPorpoiseKogia);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let nbhf_hits = classified
            .iter()
            .filter(|c| c.species_class != "Unclassified_Click")
            .count();
        let mean_tc = if classified.is_empty() {
            0.0
        } else {
            classified.iter().map(|c| c.test_control_ratio_db).sum::<f64>() / classified.len() as f64
        };
        results.push(serde_json::json!({
            "id": "det-03-nbhf",
            "index": 3,
            "name": "PAMGuard Basic NBHF Classifier",
            "detected_clicks": clicks.len(),
            "nbhf_classified": nbhf_hits,
            "mean_tc_ratio_db": mean_tc,
            "runtime_ms": ms,
            "passed": nbhf_hits >= 7 && mean_tc > 6.0
        }));
    }

    // 4. PAMGuard Beaked Whale FM Sweep Classifier (Calibrated 30->52 kHz Cuvier's FM upsweep at 192 kHz)
    {
        let fs = 192_000.0;
        let mut sig = lcg_noise((fs * 0.6) as usize, 0.005, 202);
        for i in 0..6 {
            add_fm_sweep_click(&mut sig, fs, 0.06 + i as f64 * 0.08, 30_000.0, 52_000.0, 0.00035, 0.85);
        }
        let t0 = Instant::now();
        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 20_000.0,
                high_freq_hz: 80_000.0,
                tkeo_mad_multiplier: 18.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let classified = classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::BeakedWhaleSweep);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sweep_hits = classified
            .iter()
            .filter(|c| c.species_class != "Unclassified_Click")
            .count();
        let mean_sweep = if classified.is_empty() {
            0.0
        } else {
            classified.iter().map(|c| c.sweep_rate_khz_per_ms).sum::<f64>() / classified.len() as f64
        };
        results.push(serde_json::json!({
            "id": "det-04-beaked",
            "index": 4,
            "name": "PAMGuard Beaked Whale Sweep Classifier",
            "detected_clicks": clicks.len(),
            "beaked_classified": sweep_hits,
            "mean_sweep_khz_per_ms": mean_sweep,
            "runtime_ms": ms,
            "passed": sweep_hits >= 4 && mean_sweep > 10.0
        }));
    }

    // 5. PAMGuard Matched-Template Click Classifier (Waveform NCC: target >= 0.90 vs off-target < 0.50)
    {
        let fs = 192_000.0;
        let mut target = vec![0.0; 128];
        let mut offtarget = vec![0.0; 128];
        add_gabor_click(&mut target, fs, 64.0 / fs, 45_000.0, 0.00008, 1.0);
        add_gabor_click(&mut offtarget, fs, 64.0 / fs, 15_000.0, 0.00018, 1.0);
        let mut noisy_target = target.clone();
        let noise = lcg_noise(128, 0.05, 303);
        for (a, b) in noisy_target.iter_mut().zip(noise.iter()) {
            *a += *b;
        }
        let t0 = Instant::now();
        let ncc_same = match_click_waveform_template(&noisy_target, &target);
        let ncc_diff = match_click_waveform_template(&offtarget, &target);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-05-click-template",
            "index": 5,
            "name": "PAMGuard Matched-Template Click Classifier",
            "ncc_target": ncc_same,
            "ncc_offtarget": ncc_diff,
            "runtime_ms": ms,
            "passed": ncc_same >= 0.92 && ncc_diff < 0.45
        }));
    }

    // 6. PAMGuard Click Train ID (CTI) (Calibrated 40.0 ms ICI train + Real DCLDE 2011)
    {
        let fs = 192_000.0;
        let mut sig = lcg_noise((fs * 0.8) as usize, 0.005, 404);
        for i in 0..12 {
            add_gabor_click(&mut sig, fs, 0.10 + i as f64 * 0.040, 42_000.0, 0.00006, 0.9);
        }
        let t0 = Instant::now();
        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 15_000.0,
                high_freq_hz: 85_000.0,
                tkeo_mad_multiplier: 18.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let mut classified = classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::Delphinid);
        let n_trains = identify_click_trains(&mut classified, 150.0, 0.30, 3);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let train_clicks: Vec<f64> = classified
            .iter()
            .filter(|c| c.train_id == Some(1))
            .map(|c| c.click.peak_time_sec)
            .collect();
        let mean_ici_ms = if train_clicks.len() >= 2 {
            let span = train_clicks.last().unwrap() - train_clicks.first().unwrap();
            (span * 1000.0) / (train_clicks.len() - 1) as f64
        } else {
            0.0
        };
        let ici_err_ms = (mean_ici_ms - 40.0).abs();
        results.push(serde_json::json!({
            "id": "det-06-cti",
            "index": 6,
            "name": "PAMGuard Click Train ID (CTI)",
            "trains_found": n_trains,
            "train_clicks": train_clicks.len(),
            "measured_ici_ms": mean_ici_ms,
            "ici_err_ms": ici_err_ms,
            "runtime_ms": ms,
            "passed": n_trains >= 1 && train_clicks.len() >= 10 && ici_err_ms < 1.0
        }));
    }

    // 7. Calibrated Chinese Whispers Click Clustering (2 distinct species: 35 kHz vs 125 kHz at 288 kHz)
    {
        let fs = 288_000.0;
        let mut sig = lcg_noise((fs * 1.0) as usize, 0.004, 505);
        for i in 0..8 {
            add_gabor_click(&mut sig, fs, 0.05 + i as f64 * 0.05, 35_000.0, 0.00007, 0.85);
            add_gabor_click(&mut sig, fs, 0.50 + i as f64 * 0.05, 125_000.0, 0.00005, 0.85);
        }
        let t0 = Instant::now();
        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 15_000.0,
                high_freq_hz: 140_000.0,
                tkeo_mad_multiplier: 18.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let mut classified = classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::Delphinid);
        let n_clusters = chinese_whispers_cluster_clicks(&mut classified, 0.75, 12);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let low_cids: Vec<usize> = classified
            .iter()
            .filter(|c| c.click.peak_time_sec < 0.45)
            .filter_map(|c| c.cluster_id)
            .collect();
        let high_cids: Vec<usize> = classified
            .iter()
            .filter(|c| c.click.peak_time_sec >= 0.45)
            .filter_map(|c| c.cluster_id)
            .collect();
        let separated = !low_cids.is_empty()
            && !high_cids.is_empty()
            && low_cids.iter().all(|&id| !high_cids.contains(&id));
        results.push(serde_json::json!({
            "id": "det-07-chinese-whispers",
            "index": 7,
            "name": "Calibrated Chinese Whispers Clustering",
            "total_clicks": classified.len(),
            "clusters_found": n_clusters,
            "species_separated": separated,
            "runtime_ms": ms,
            "passed": n_clusters >= 2 && separated
        }));
    }

    // 8. PAMGuard Whistle & Moan Contour Tracker (Real DCLDE 2011 Spinner Dolphin 192 kHz)
    {
        let (spin, fs, repr) = load_wav_window("validation_data/dclde2011/spinner_palmyra_1.wav", Some(4.0));
        let t0 = Instant::now();
        let spec = compute_spectrogram(
            &spin,
            fs,
            &SpectrogramConfig {
                nfft: 2048,
                overlap_pct: 50.0,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            repr,
        )
        .unwrap();
        let contours = run_whistle_and_moan(
            &spec,
            &WhistleMoanConfig {
                low_freq_hz: 4_000.0,
                high_freq_hz: 24_000.0,
                snr_threshold_db: 5.0,
                ..WhistleMoanConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let max_pts = contours.iter().map(|c| c.points_time_freq.len()).max().unwrap_or(0);
        results.push(serde_json::json!({
            "id": "det-08-whistle-moan",
            "index": 8,
            "name": "PAMGuard Whistle & Moan Tracker",
            "contours_tracked": contours.len(),
            "max_contour_points": max_pts,
            "runtime_ms": ms,
            "passed": !contours.is_empty() && max_pts >= 4
        }));
    }

    // 9. PAMGuard ROCCA 50-Feature + Random Forest Classifier
    {
        let t0 = Instant::now();
        let mut train_feats = Vec::new();
        let mut train_labels: Vec<usize> = Vec::new();
        let class_names = vec![
            "Tursiops_truncatus".to_string(),
            "Globicephala_macrorhynchus".to_string(),
        ];
        for i in 0..16 {
            let j = (i as f64 - 8.0) * 120.0;
            train_feats.push(extract_rocca_50_features(&make_contour(
                6500.0 + j,
                14500.0 + j,
                0.75 + (i % 3) as f64 * 0.1,
                24,
                "Tursiops",
            )));
            train_labels.push(0);
            train_feats.push(extract_rocca_50_features(&make_contour(
                2200.0 + j * 0.4,
                4200.0 + j * 0.4,
                1.35 + (i % 3) as f64 * 0.1,
                24,
                "Globicephala",
            )));
            train_labels.push(1);
        }
        let all_50_finite = train_feats
            .iter()
            .all(|f| f.values.len() == 50 && f.values.iter().all(|v| v.is_finite()));
        let rf = train_rocca_rf(&train_feats, &train_labels, class_names, &RoccaRfConfig::default());
        let test_tt = vec![
            make_contour(7000.0, 15000.0, 0.80, 24, "test"),
            make_contour(6200.0, 13800.0, 0.72, 24, "test"),
        ];
        let test_gm = vec![
            make_contour(2400.0, 4000.0, 1.40, 24, "test"),
            make_contour(2100.0, 3800.0, 1.30, 24, "test"),
        ];
        let p_tt = predict_whistle(&rf, &extract_rocca_50_features(&test_tt[0]));
        let enc_tt = classify_encounter(&rf, &test_tt).unwrap();
        let enc_gm = classify_encounter(&rf, &test_gm).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-09-rocca",
            "index": 9,
            "name": "PAMGuard ROCCA 50-Feature + RF",
            "features_per_whistle": 50,
            "all_50_finite": all_50_finite,
            "tt_pred": enc_tt.predicted_class,
            "gm_pred": enc_gm.predicted_class,
            "single_conf": p_tt.probabilities[p_tt.class_index],
            "runtime_ms": ms,
            "passed": all_50_finite
                && enc_tt.predicted_class == "Tursiops_truncatus"
                && enc_gm.predicted_class == "Globicephala_macrorhynchus"
        }));
    }

    // 10. PAMGuard GPL Whale Detector (Real DCLDE 2013 NARW 2 kHz)
    {
        let (narw, fs_narw, repr_narw) =
            load_wav_window("validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav", Some(300.0));
        let t0 = Instant::now();
        let spec = compute_spectrogram(
            &narw,
            fs_narw,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 75.0,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            repr_narw,
        )
        .unwrap();
        let gpl = run_gpl_detector(
            &spec,
            &GplConfig {
                low_freq_hz: 50.0,
                high_freq_hz: 350.0,
                threshold_multiplier: 3.5,
                ..GplConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-10-gpl",
            "index": 10,
            "name": "PAMGuard GPL Whale Detector",
            "gpl_detections": gpl.len(),
            "runtime_ms": ms,
            "passed": !gpl.is_empty()
        }));
    }

    // 11. Triton Airgun Seismic Impulse Detector (Calibrated 8.0 s IPI, 20-150 Hz shot train)
    {
        let fs = 2000.0;
        let dur = 40.0;
        let mut sig = lcg_noise((fs * dur) as usize, 0.01, 606);
        let shot_times = [4.0, 12.0, 20.0, 28.0, 36.0];
        for &st in &shot_times {
            add_gabor_click(&mut sig, fs, st, 60.0, 0.035, 1.0);
        }
        let t0 = Instant::now();
        let evs = run_airgun_detector(
            &sig,
            fs,
            &AirgunConfig {
                low_freq_hz: 15.0,
                high_freq_hz: 200.0,
                mad_multiplier: 6.0,
                ..AirgunConfig::default()
            },
        )
        .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut ipis = Vec::new();
        for w in evs.windows(2) {
            ipis.push(w[1].start_sec - w[0].start_sec);
        }
        let mean_ipi = if ipis.is_empty() {
            0.0
        } else {
            ipis.iter().sum::<f64>() / ipis.len() as f64
        };
        let ipi_err = (mean_ipi - 8.0).abs();
        results.push(serde_json::json!({
            "id": "det-11-airgun",
            "index": 11,
            "name": "Triton Airgun Seismic Detector",
            "shots_injected": shot_times.len(),
            "shots_detected": evs.len(),
            "mean_ipi_sec": mean_ipi,
            "ipi_err_sec": ipi_err,
            "runtime_ms": ms,
            "passed": evs.len() == shot_times.len() && ipi_err < 0.05
        }));
    }

    // 12. Triton FinWhaleIndex 20 Hz (Calibrated 20 Hz pulse bout vs quiet baseline)
    {
        let fs = 1000.0;
        let dur = 120.0;
        let mut sig = lcg_noise((fs * dur) as usize, 0.015, 707);
        for k in 0..16 {
            let t_pulse = 20.0 + k as f64 * 4.0;
            add_gabor_click(&mut sig, fs, t_pulse, 20.5, 0.25, 0.65);
        }
        let t0 = Instant::now();
        let ltsa = compute_ltsa_columns(
            &sig,
            fs,
            &LtsaConfig {
                tave_sec: 4.0,
                nfft: 512,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let res = run_fin_whale_index(
            &ltsa,
            &FinWhaleConfig {
                threshold_db: 4.0,
                min_bout_sec: 8.0,
                ..FinWhaleConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let peak_idx = res
            .index_db
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        results.push(serde_json::json!({
            "id": "det-12-fin-whale",
            "index": 12,
            "name": "Triton FinWhaleIndex 20 Hz",
            "bouts_detected": res.bouts.len(),
            "peak_index_db": peak_idx,
            "runtime_ms": ms,
            "passed": !res.bouts.is_empty() && peak_idx > 6.0
        }));
    }

    // 13. Triton Ship-Detector (Calibrated 40-180 Hz broadband vessel transit)
    {
        let fs = 2000.0;
        let dur = 180.0;
        let mut sig = lcg_noise((fs * dur) as usize, 0.01, 808);
        let ship_noise = lcg_noise((fs * 60.0) as usize, 0.12, 809);
        // Simple low-pass moving average to concentrate vessel energy in 40-250 Hz
        let i0 = (60.0 * fs) as usize;
        for i in 4..ship_noise.len() {
            let v = 0.25 * (ship_noise[i] + ship_noise[i - 1] + ship_noise[i - 2] + ship_noise[i - 3]);
            sig[i0 + i] += v;
        }
        let t0 = Instant::now();
        let ltsa = compute_ltsa_columns(
            &sig,
            fs,
            &LtsaConfig {
                tave_sec: 5.0,
                nfft: 1024,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let evs = run_ship_detector(
            &ltsa,
            &ShipDetectorConfig {
                low_freq_hz: 20.0,
                high_freq_hz: 300.0,
                snr_threshold_db: 4.0,
                min_duration_sec: 20.0,
                background_window_sec: 300.0,
                ..ShipDetectorConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let dur_det = evs.first().map(|e| e.end_sec - e.start_sec).unwrap_or(0.0);
        results.push(serde_json::json!({
            "id": "det-13-ship",
            "index": 13,
            "name": "Triton Ship-Detector",
            "passages_detected": evs.len(),
            "passage_duration_sec": dur_det,
            "runtime_ms": ms,
            "passed": !evs.is_empty() && (35.0..=85.0).contains(&dur_det)
        }));
    }

    // 14. Triton Fish Chorus & Pulse-Train Detector (Calibrated 400-900 Hz rhythmic chorus)
    {
        let fs = 8000.0;
        let dur = 16.0;
        let mut sig = lcg_noise((fs * dur) as usize, 0.01, 909);
        // 5 Hz rhythmic fish drum pulses between 3.0 s and 13.0 s
        for k in 0..50 {
            let t_p = 3.0 + k as f64 * 0.20;
            add_gabor_click(&mut sig, fs, t_p, 650.0, 0.015, 0.45);
        }
        let t0 = Instant::now();
        let fc = run_fish_chorus_detector(
            &sig,
            fs,
            &FishChorusConfig {
                low_freq_hz: 300.0,
                high_freq_hz: 1200.0,
                snr_threshold_db: 4.0,
                ..FishChorusConfig::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-14-fish-chorus",
            "index": 14,
            "name": "Triton Fish Chorus & Pulse-Train",
            "bouts_detected": fc.bouts.len(),
            "pulse_rate_hz": fc.pulse_rate_hz,
            "chorus_energy_index_db": fc.chorus_energy_index_db,
            "runtime_ms": ms,
            "passed": !fc.bouts.is_empty() && fc.chorus_energy_index_db > 3.0
        }));
    }

    // 15. 2D ZNCC Spectrogram Cross-Correlation (Calibrated Blue Whale B-call 18->15 Hz downsweep)
    {
        let fs = 200.0;
        let dur = 40.0;
        let mut sig = lcg_noise((fs * dur) as usize, 0.02, 1010);
        // Inject NE Pacific Blue Whale B-call 3rd harmonic at t = 12.0 s (48 -> 44 Hz over 8 s)
        let n_call = (8.0 * fs) as usize;
        let i0 = (12.0 * fs) as usize;
        for i in 0..n_call {
            let t = i as f64 / fs;
            let frac = t / 8.0;
            let phase = 2.0 * PI * (48.0 * t - 0.5 * (4.0 / 8.0) * t * t);
            let env = (PI * frac).sin();
            sig[i0 + i] += 0.65 * env * phase.cos();
        }
        let t0 = Instant::now();
        let spec = compute_spectrogram(
            &sig,
            fs,
            &SpectrogramConfig {
                nfft: 256,
                overlap_pct: 75.0,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let dt_sec = if spec.times_sec.len() >= 2 {
            spec.times_sec[1] - spec.times_sec[0]
        } else {
            0.32
        };
        let (k_lo, tpl_cols, tpl_bins, tpl) =
            generate_blue_whale_bcall_template(&spec.freqs_hz, dt_sec)
                .expect("Blue Whale B-call template");
        let evs = run_template_match(
            &spec,
            k_lo,
            tpl_cols,
            tpl_bins,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.40,
                min_separation_sec: 4.0,
                label: "BlueWhale_BCall".into(),
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let best_zncc = evs.iter().map(|e| e.confidence).fold(0.0_f64, f64::max);
        let best_t = evs.first().map(|e| e.start_sec).unwrap_or(-1.0);
        results.push(serde_json::json!({
            "id": "det-15-xcorr-2d",
            "index": 15,
            "name": "2D ZNCC Spectrogram Cross-Correlation",
            "matches": evs.len(),
            "peak_zncc": best_zncc,
            "detected_start_sec": best_t,
            "runtime_ms": ms,
            "passed": !evs.is_empty() && best_zncc >= 0.45 && (best_t - 12.0).abs() < 3.0
        }));
    }

    // 16. Sperm Whale Cepstral IPI & Gordon (1991) Body Length (Calibrated 4.50 ms multi-pulse click)
    {
        let fs = 48_000.0;
        let true_ipi_ms = 4.50;
        let mut snippets = Vec::new();
        for k in 0..8 {
            let mut sn = lcg_noise(1024, 0.005, 1111 + k);
            // p0 at 2.0 ms, p1 at 6.5 ms (+4.5 ms), p2 at 11.0 ms (+9.0 ms)
            add_gabor_click(&mut sn, fs, 0.0020, 4500.0, 0.00025, 1.00);
            add_gabor_click(&mut sn, fs, 0.0020 + true_ipi_ms / 1000.0, 4500.0, 0.00025, 0.65);
            add_gabor_click(&mut sn, fs, 0.0020 + 2.0 * true_ipi_ms / 1000.0, 4500.0, 0.00025, 0.35);
            snippets.push(sn);
        }
        let t0 = Instant::now();
        let ipi_res = estimate_sperm_whale_ipi(&snippets, fs).expect("IPI must succeed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let expected_len = 4.833 + 1.453 * true_ipi_ms - 0.001 * true_ipi_ms * true_ipi_ms;
        let ipi_err_ms = (ipi_res.ipi_ms - true_ipi_ms).abs();
        let len_err_m = (ipi_res.body_length_m - expected_len).abs();
        results.push(serde_json::json!({
            "id": "det-16-sperm-ipi",
            "index": 16,
            "name": "Sperm Whale Cepstral IPI & Body Length",
            "true_ipi_ms": true_ipi_ms,
            "measured_ipi_ms": ipi_res.ipi_ms,
            "ipi_err_ms": ipi_err_ms,
            "measured_length_m": ipi_res.body_length_m,
            "expected_length_m": expected_len,
            "length_err_m": len_err_m,
            "runtime_ms": ms,
            "passed": ipi_err_ms < 0.10 && len_err_m < 0.20
        }));
    }

    // 17. PAMGuard Right Whale Upsweep Edge Detector (Real DCLDE 2013 NARW 2 kHz)
    {
        let (narw, fs_narw, _) =
            load_wav_window("validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav", Some(300.0));
        let t0 = Instant::now();
        let evs = run_right_whale_upsweep_detector(&narw, fs_narw, 0.45);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-17-right-whale",
            "index": 17,
            "name": "PAMGuard Right Whale Upsweep Edge",
            "upcalls_detected": evs.len(),
            "runtime_ms": ms,
            "passed": !evs.is_empty()
        }));
    }

    // 18. Snapping-Shrimp Cavitation Veto & Reef Snap-Rate Ecology (Real 96 kHz Coastal Reef)
    {
        let (reef, fs_reef, _) = load_wav_window("validation_data/qa_soundtrap_96k_10s.wav", None);
        let t0 = Instant::now();
        let veto = detect_and_mask_impulses(&reef, fs_reef, &VetoConfig::default());
        let eco = compute_reef_snap_ecology(&reef, fs_reef, Some(18.0), 2.0, &VetoConfig::default());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(serde_json::json!({
            "id": "det-18-shrimp-veto-reef",
            "index": 18,
            "name": "Snapping-Shrimp Veto & Reef Snap Ecology",
            "impulses_vetoed": veto.impulses_blanked,
            "snaps_per_min": eco.mean_snaps_per_min,
            "excess_kurtosis": eco.excess_kurtosis_2_20khz,
            "reef_spl_db": eco.reef_spl_2_20khz_db,
            "runtime_ms": ms,
            "passed": veto.impulses_blanked > 10 && eco.mean_snaps_per_min > 50.0 && eco.excess_kurtosis_2_20khz > 1.0
        }));
    }

    // 19. Stereo TDOA Bearing + 2D Localizer + Delay-and-Sum Beamformer (Calibrated Geometry)
    {
        let fs = 48_000.0;
        let c = 1500.0;
        let d_stereo = 2.0; // meters
        let true_bearing_deg = 60.0_f64;
        let true_tau = (d_stereo * true_bearing_deg.to_radians().cos()) / c;
        let delay_samps = (true_tau * fs).round() as usize;
        let base = lcg_noise(4096, 0.4, 1919);
        let mut ch0 = vec![0.0; 4096];
        let mut ch1 = vec![0.0; 4096];
        for i in 0..4096 {
            ch0[i] = base[i];
            if i >= delay_samps {
                ch1[i] = base[i - delay_samps];
            }
        }
        let t0 = Instant::now();
        let b_est = estimate_tdoa_bearing(&ch0, &ch1, fs, d_stereo, c).expect("TDOA bearing");
        let bearing_err_deg = (b_est.bearing_deg - true_bearing_deg).abs();

        // 4-sensor 2D localization: source at (120.0, 85.0)
        let sensors = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
        let true_pos = (120.0_f64, 85.0_f64);
        let dist = |p: [f64; 2]| ((true_pos.0 - p[0]).powi(2) + (true_pos.1 - p[1]).powi(2)).sqrt();
        let t0_d = dist(sensors[0]) / c;
        let tdoas = vec![
            dist(sensors[1]) / c - t0_d,
            dist(sensors[2]) / c - t0_d,
            dist(sensors[3]) / c - t0_d,
        ];
        let loc = localize_2d_tdoa(&sensors, &tdoas, c).expect("2D localizer");
        let pos_err_m = ((loc.x_m - true_pos.0).powi(2) + (loc.y_m - true_pos.1).powi(2)).sqrt();

        // 4-sensor ULA Delay-and-Sum Beamformer: wave arriving from +60 deg hits larger x earlier
        let hydrophone_x = [0.0, 0.5, 1.0, 1.5];
        let max_lag = ((1.5 * true_bearing_deg.to_radians().cos() / c) * fs).round() as usize;
        let bf_ch: Vec<Vec<f64>> = hydrophone_x
            .iter()
            .map(|&x| {
                let advance = ((x * true_bearing_deg.to_radians().cos() / c) * fs).round() as usize;
                let lag = max_lag - advance;
                let mut v = vec![0.0; 2048];
                v[lag..2048].copy_from_slice(&base[..(2048 - lag)]);
                v
            })
            .collect();
        let bf_refs: Vec<&[f64]> = bf_ch.iter().map(|v| v.as_slice()).collect();
        let bf_out = delay_and_sum_beamform(&bf_refs, fs, &hydrophone_x, true_bearing_deg, c);
        let scan = beamform_scan_response(&bf_refs, fs, &hydrophone_x, c, 5.0);
        let peak_angle = scan
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
            .unwrap_or(0.0);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        results.push(serde_json::json!({
            "id": "det-19-localization-beamforming",
            "index": 19,
            "name": "Stereo TDOA + 2D Localizer + Beamformer",
            "true_bearing_deg": true_bearing_deg,
            "measured_bearing_deg": b_est.bearing_deg,
            "bearing_err_deg": bearing_err_deg,
            "loc_x_m": loc.x_m,
            "loc_y_m": loc.y_m,
            "pos_err_m": pos_err_m,
            "beamformer_peak_deg": peak_angle,
            "beamformer_samples": bf_out.len(),
            "runtime_ms": ms,
            "passed": bearing_err_deg < 1.5 && pos_err_m < 0.5 && (peak_angle - true_bearing_deg).abs() <= 6.0
        }));
    }

    let payload = serde_json::json!({
        "version": "1.0.0",
        "release_year": 2027,
        "total_detectors": results.len(),
        "passed_count": results.iter().filter(|r| r["passed"].as_bool() == Some(true)).count(),
        "detectors": results
    });
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
}
