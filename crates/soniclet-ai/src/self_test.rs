use crate::agile::{train_agile_classifier, AgileTrainConfig};
use crate::flowchart::{FlowGraph, FlowNodeKind};
use crate::onnx_export::encode_agile_mlp_to_onnx_bytes;
use crate::onnx_runtime::OnnxSession;
use soniclet_core::{
    utc_timestamp_rfc3339, AcousticMedium, CalibrationMode, SampleRepresentation,
    SelfTestCertificate, SelfTestCheckResult, SensorCalibrationChain, TransferFunction,
};
use soniclet_detect::{
    classify_clicks_pamguard, detect_and_mask_impulses, estimate_sperm_whale_ipi,
    estimate_tdoa_bearing, extract_rocca_50_features, identify_click_trains, localize_2d_tdoa,
    predict_whistle, run_fish_chorus_detector, run_spice_click_detector, train_rocca_rf,
    DetectionEvent, FishChorusConfig, PamGuardClickPreset, RoccaRfConfig, SpiceClickConfig,
    VetoConfig, WhistleContour,
};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, sosfiltfilt,
    spectral_gate_wiener, DenoiseConfig, FilterBand, SpectrogramConfig, WindowKind,
};
use std::f64::consts::PI;
use web_time::Instant;

fn runtime_platform_label() -> String {
    #[cfg(target_arch = "wasm32")]
    {
        "WebAssembly (wasm32-unknown-unknown)".to_string()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        format!(
            "Native Desktop ({}-{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    }
}

/// Execute all 10 live in-memory Gold-Standard scientific verification checks.
/// Runs cleanly and fast (< 500 ms) on BOTH Native Desktop and WebAssembly.
pub fn run_live_gold_standard_self_test() -> SelfTestCertificate {
    let total_t0 = Instant::now();
    let checks = vec![
        check_1_parseval_welch(),
        check_2_triton_tf_interp(),
        check_3_iso18405_sensor_chain(),
        check_4_zero_phase_fir(),
        check_5_extreme_marine_butterworth(),
        check_6_stereo_tdoa_bearing(),
        check_7_spice_beaked_cti_and_dag(),
        check_8_agile_mlp_onnx_roundtrip(),
        check_9_rocca_veto_fish_and_denoise(),
        check_10_sperm_ipi_and_2d_tdoa(),
    ];

    let total_elapsed_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    let passed_count = checks.iter().filter(|c| c.passed).count();
    let total_count = checks.len();
    let all_passed = passed_count == total_count;

    SelfTestCertificate {
        soniclet_version: "1.0.0".into(),
        zenodo_doi: "10.5281/zenodo.25562296".into(),
        author: "Anbu Saravanan".into(),
        orcid: "0009-0009-1770-7700".into(),
        timestamp_utc: utc_timestamp_rfc3339(),
        platform: runtime_platform_label(),
        total_elapsed_ms,
        all_passed,
        passed_count,
        total_count,
        checks,
    }
}

fn check_1_parseval_welch() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let fs = 8000.0;
    let n = 8192;
    let nfft = 1024;
    let amp = 2.0_f64;
    let f0 = 250.0; // Exact bin 32 for NFFT=1024, fs=8000
    let sig: Vec<f64> = (0..n)
        .map(|i| amp * (2.0 * PI * f0 * (i as f64) / fs).sin())
        .collect();
    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 50.0,
        window: WindowKind::HannPeriodic,
        detrend_mean: false,
        window_len: None,
    };

    let (measured, passed, detail) = match compute_welch_psd(
        &sig,
        fs,
        &cfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(res) => {
            let df = fs / nfft as f64;
            let p_welch: f64 = res.psd_linear.iter().sum::<f64>() * df;
            let p_exact = 0.5 * amp * amp;
            let err_db = (10.0 * p_welch.log10() - 10.0 * p_exact.log10()).abs();
            let ok = err_db.is_finite() && err_db < 1e-4;
            (
                format!("{:.3e} dB", err_db),
                ok,
                format!(
                    "Integrated Welch power={:.8} vs exact {:.8} ({} segments)",
                    p_welch, p_exact, res.num_segments
                ),
            )
        }
        Err(e) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 1,
        name: "Parseval Conservation & Welch PSD Precision".into(),
        category: "Spectral Physics".into(),
        measured,
        threshold: "< 1e-4 dB".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_2_triton_tf_interp() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let table = "% freq_Hz  dB_re_uPa2_per_counts2\n100.0  71.00\n1000.0  70.70\n10000.0  73.20\n";
    let (measured, passed, detail) = match TransferFunction::from_str_table("harp_ref.tf", table) {
        Ok(tf) => {
            let mid = tf.interpolate_db(550.0);
            let exp_mid = 70.85;
            let low = tf.interpolate_db(10.0);
            let exp_low = 71.0 + (-0.3 / 900.0) * (10.0 - 100.0);
            let high = tf.interpolate_db(20_000.0);
            let exp_high = 73.2 + (2.5 / 9000.0) * (20_000.0 - 10_000.0);
            let max_err = (mid - exp_mid)
                .abs()
                .max((low - exp_low).abs())
                .max((high - exp_high).abs());
            let flags_ok =
                tf.is_extrapolated(10.0) && !tf.is_extrapolated(550.0) && tf.is_extrapolated(20_000.0);
            let ok = max_err.is_finite() && max_err < 1e-10 && flags_ok;
            (
                format!("{:.3e} dB", max_err),
                ok,
                format!(
                    "550 Hz={:.4} dB, 10 Hz extrap={:.4} dB, 20 kHz extrap={:.4} dB",
                    mid, low, high
                ),
            )
        }
        Err(e) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 2,
        name: "Triton .tf Linear Interpolation & Extrapolation".into(),
        category: "Calibration".into(),
        measured,
        threshold: "< 1e-10 dB".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_3_iso18405_sensor_chain() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let chain = SensorCalibrationChain {
        medium: AcousticMedium::Water,
        sensitivity_db_re_v_per_upa: -175.0,
        preamp_gain_db: 20.0,
        adc_v_peak: 2.5,
    };
    let cal = CalibrationMode::SensorChain(chain);
    let fs = 16_000.0;
    let n = 4096;
    let sig_fs: Vec<f64> = (0..n)
        .map(|i| 0.25 * (2.0 * PI * 1000.0 * (i as f64) / fs).sin())
        .collect();
    let sig_raw: Vec<f64> = sig_fs.iter().map(|&v| v * 32768.0).collect();
    let cfg = SpectrogramConfig {
        nfft: 1024,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };

    let (measured, passed, detail) = match (
        compute_welch_psd(&sig_fs, fs, &cfg, &cal, SampleRepresentation::NormalizedFullScale),
        compute_welch_psd(
            &sig_raw,
            fs,
            &cfg,
            &cal,
            SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
        ),
    ) {
        (Ok(w_fs), Ok(w_raw)) => {
            let max_diff = w_fs
                .psd_db
                .iter()
                .zip(w_raw.psd_db.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let ok = max_diff.is_finite() && max_diff < 1e-9;
            (
                format!("{:.3e} dB", max_diff),
                ok,
                format!(
                    "FS vs 16-bit ADC counts parity across {} bins (offset={:.2} dB)",
                    w_fs.psd_db.len(),
                    chain.psd_offset_db_from_fs()
                ),
            )
        }
        (Err(e), _) | (_, Err(e)) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 3,
        name: "ISO 18405 Sensor Chain Equivalence (FS vs 16-bit ADC)".into(),
        category: "Calibration".into(),
        measured,
        threshold: "< 1e-9 dB".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_4_zero_phase_fir() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let fs = 8000.0;
    let center = 256usize;
    let mut impulse = vec![0.0_f64; 513];
    impulse[center] = 1.0;

    let (measured, passed, detail) = match design_fir_windowed_sinc(
        FilterBand::Bandpass {
            low_hz: 200.0,
            high_hz: 1200.0,
        },
        fs,
        64,
    ) {
        Ok(h) => {
            let y = filtfilt_fir(&h, &impulse);
            let peak_idx = y
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let delay = (peak_idx as isize - center as isize).unsigned_abs();
            let sym_err = (1..=128)
                .map(|k| (y[center - k] - y[center + k]).abs())
                .fold(0.0_f64, f64::max);
            let ok = delay == 0 && sym_err.is_finite() && sym_err < 1e-12;
            (
                format!("delay={} samp, sym={:.2e}", delay, sym_err),
                ok,
                format!(
                    "65-tap 200-1200 Hz FIR filtfilt peak at idx {} (center {})",
                    peak_idx, center
                ),
            )
        }
        Err(e) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 4,
        name: "Zero-Phase FIR filtfilt Group Delay & Impulse Symmetry".into(),
        category: "Digital Filtering".into(),
        measured,
        threshold: "0 samp, sym < 1e-12".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_5_extreme_marine_butterworth() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let fs = 200_000.0;
    let n = 40_000; // 0.2 s at 200 kHz
    let dc_in = 100.0_f64;
    let sig: Vec<f64> = (0..n)
        .map(|i| dc_in + (2.0 * PI * 500.0 * (i as f64) / fs).sin())
        .collect();

    let (measured, passed, detail) =
        match design_butterworth_sos(FilterBand::Highpass { cutoff_hz: 10.0 }, fs, 4) {
            Ok(sos) => {
                let y = sosfiltfilt(&sos, &sig);
                let all_finite = y.iter().all(|v| v.is_finite());
                let interior = &y[10_000..30_000];
                let dc_out =
                    (interior.iter().sum::<f64>() / interior.len() as f64).abs();
                let dc_supp_db = 20.0 * (dc_in / dc_out.max(1e-15)).log10();
                let ac_rms = (interior.iter().map(|v| v * v).sum::<f64>() / interior.len() as f64)
                    .sqrt();
                let ok = all_finite
                    && dc_supp_db > 40.0
                    && (ac_rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.05;
                (
                    format!("DC -{:.1} dB, finite={}", dc_supp_db, all_finite),
                    ok,
                    format!(
                        "10 Hz HP @ 200 kHz (fc/fs=5e-5): residual DC={:.3e}, 500 Hz RMS={:.4}",
                        dc_out, ac_rms
                    ),
                )
            }
            Err(e) => ("ERROR".into(), false, e.to_string()),
        };

    SelfTestCheckResult {
        id: 5,
        name: "Extreme Marine Butterworth SOS sosfiltfilt Stability".into(),
        category: "Digital Filtering".into(),
        measured,
        threshold: "finite & DC > 40 dB".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_6_stereo_tdoa_bearing() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let fs = 100_000.0;
    let spacing_m = 1.5;
    let c_mps = 1500.0;
    let target_deg = 60.0;
    // tau = (spacing / c) * cos(60 deg) = 0.001 * 0.5 = 0.0005 s = 50 samples
    let delay_samples = 50usize;
    let mut ch0 = vec![0.0_f64; 1024];
    let mut ch1 = vec![0.0_f64; 1024];
    for d in -40i32..=40 {
        let t_ms = d as f64 / 100.0;
        let env = (-0.5 * (t_ms / 0.12).powi(2)).exp();
        let val = env * (2.0 * PI * (28.0 * t_ms + 12.0 * t_ms * t_ms)).cos();
        ch0[(450 + d) as usize] = val;
        ch1[(450 + delay_samples as i32 + d) as usize] = val;
    }

    let (measured, passed, detail) =
        match estimate_tdoa_bearing(&ch0, &ch1, fs, spacing_m, c_mps) {
            Some(est) => {
                let err_deg = (est.bearing_deg - target_deg).abs();
                let ok = err_deg.is_finite() && err_deg < 0.5;
                (
                    format!("{:.3} deg (err {:.3} deg)", est.bearing_deg, err_deg),
                    ok,
                    format!(
                        "Target 60.0 deg, TDOA={:.6} s, peak_corr={:.4}",
                        est.tdoa_sec, est.correlation_peak
                    ),
                )
            }
            None => ("None".into(), false, "TDOA estimator returned None".into()),
        };

    SelfTestCheckResult {
        id: 6,
        name: "PAMGuard Stereo TDOA Bearing Localization Physics".into(),
        category: "Localization".into(),
        measured,
        threshold: "< 0.5 deg error".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_7_spice_beaked_cti_and_dag() -> SelfTestCheckResult {
    let t0 = Instant::now();
    // 1. Verify DAG cycle guard rejects cycles
    let mut cyc = FlowGraph::new("Cycle Guard");
    let a = cyc.add_node("A", FlowNodeKind::AudioInput, [0.0, 0.0]);
    let b = cyc.add_node(
        "B",
        FlowNodeKind::BandpassFilter {
            low_hz: 100.0,
            high_hz: 2000.0,
            order: 4,
        },
        [100.0, 0.0],
    );
    cyc.connect(a, b);
    cyc.connect(b, a);
    let cycle_rejected = cyc.topological_order().is_err();

    // 2. Synthesize 4 Beaked Whale upsweep clicks @ 100 kHz with steady ICI = 80 ms
    let fs = 100_000.0;
    let mut sig = vec![0.0_f64; 40_000];
    for k in 0..4 {
        let c = 6_000 + k * 8_000;
        for d in -35i32..=35 {
            let t_ms = d as f64 / 100.0;
            let env = (-0.5 * (t_ms / 0.14).powi(2)).exp();
            sig[(c + d) as usize] =
                1500.0 * env * (2.0 * PI * (36.0 * t_ms + 10.0 * t_ms * t_ms)).cos();
        }
    }

    let cfg = SpiceClickConfig {
        low_freq_hz: 20_000.0,
        high_freq_hz: 48_000.0,
        tkeo_mad_multiplier: 12.0,
        ..Default::default()
    };

    let (measured, passed, detail) = match run_spice_click_detector(&sig, fs, &cfg) {
        Ok(clicks) => {
            let mut classified =
                classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::BeakedWhaleSweep);
            let trains = identify_click_trains(&mut classified, 500.0, 0.25, 3);
            let positive_sweeps = classified
                .iter()
                .filter(|c| c.sweep_rate_khz_per_ms > 0.0)
                .count();
            let ok = cycle_rejected && clicks.len() == 4 && trains >= 1 && positive_sweeps >= 3;
            (
                format!(
                    "{} clicks, {} train(s), cycle_guard={}",
                    clicks.len(),
                    trains,
                    cycle_rejected
                ),
                ok,
                format!(
                    "Positive upsweeps={}/{}, DAG cycle rejected={}",
                    positive_sweeps,
                    classified.len(),
                    cycle_rejected
                ),
            )
        }
        Err(e) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 7,
        name: "SPICE Clicks + Beaked Sweep + CTI + Flowchart DAG Cycle Guard".into(),
        category: "Detectors & Flowchart".into(),
        measured,
        threshold: "4 clicks, >=1 train, cycle rejected".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_8_agile_mlp_onnx_roundtrip() -> SelfTestCheckResult {
    let t0 = Instant::now();
    let in_dim = 16usize;
    let mut x = Vec::with_capacity(24);
    let mut y = Vec::with_capacity(24);
    for k in 0..12 {
        let mut v0 = vec![0.05_f32; in_dim];
        v0[0] = 1.0 + k as f32 * 0.02;
        v0[1] = 0.8 - k as f32 * 0.01;
        x.push(v0);
        y.push(0usize);

        let mut v1 = vec![0.05_f32; in_dim];
        v1[in_dim - 2] = 0.9 - k as f32 * 0.01;
        v1[in_dim - 1] = 1.0 + k as f32 * 0.02;
        x.push(v1);
        y.push(1usize);
    }

    let cfg = AgileTrainConfig {
        hidden_dim: 16,
        epochs: 30,
        learning_rate: 0.01,
        dropout: 0.0,
        ..Default::default()
    };

    let (measured, passed, detail) = match train_agile_classifier(
        &x,
        &y,
        &x,
        &y,
        vec!["ClassA".into(), "ClassB".into()],
        &cfg,
    ) {
        Ok(out) => match encode_agile_mlp_to_onnx_bytes(&out.model) {
            Ok(onnx_bytes) => match OnnxSession::load_from_bytes(&onnx_bytes, Some(&[1, in_dim])) {
                Ok(sess) => {
                    let probe = &x[0];
                    let rust_probs = out.model.predict_probs(probe);
                    match sess.run_f32(&[1, in_dim], probe) {
                        Ok(onnx_probs) => {
                            let max_diff = rust_probs
                                .iter()
                                .zip(onnx_probs.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f32, f32::max);
                            let ok = max_diff.is_finite()
                                && max_diff < 1e-4
                                && rust_probs.len() == onnx_probs.len();
                            (
                                format!("{:.3e} prob diff", max_diff),
                                ok,
                                format!(
                                    "ONNX IR v7 ({} bytes) in tract-onnx: val_acc={:.1}%, p0={:.4}",
                                    onnx_bytes.len(),
                                    out.val_report.accuracy * 100.0,
                                    onnx_probs[0]
                                ),
                            )
                        }
                        Err(e) => ("ERROR".into(), false, e.to_string()),
                    }
                }
                Err(e) => ("ERROR".into(), false, e.to_string()),
            },
            Err(e) => ("ERROR".into(), false, e.to_string()),
        },
        Err(e) => ("ERROR".into(), false, e.to_string()),
    };

    SelfTestCheckResult {
        id: 8,
        name: "Native Rust Agile MLP + ONNX Binary Round-Trip (tract-onnx)".into(),
        category: "AI & ONNX Parity".into(),
        measured,
        threshold: "< 1e-4 prob diff".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

fn check_9_rocca_veto_fish_and_denoise() -> SelfTestCheckResult {
    let t0 = Instant::now();

    // 1. Snapping-Shrimp Veto (>= 85% rejection on 16 impulses)
    let fs_shrimp = 48_000.0;
    let n_shrimp = 24_000usize; // 0.5 s
    let mut rng: u64 = 202_709;
    let mut shrimp_sig: Vec<f64> = (0..n_shrimp)
        .map(|i| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.04;
            0.2 * (2.0 * PI * 4000.0 * (i as f64) / fs_shrimp).sin() + noise
        })
        .collect();
    let n_pops = 16usize;
    for k in 0..n_pops {
        let center = 800 + k * 1400;
        for d in -4isize..=4 {
            let idx = (center as isize + d) as usize;
            let env = (-0.5 * (d as f64 / 1.2).powi(2)).exp();
            shrimp_sig[idx] += 8.0 * env * if d % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let veto = detect_and_mask_impulses(&shrimp_sig, fs_shrimp, &VetoConfig::default());
    let shrimp_rej = (veto.impulses_blanked as f64 / n_pops as f64).min(1.0);

    // 2. Wiener Spectral Gating Denoise (>= 6 dB SNR gain)
    let fs_dn = 16_000.0;
    let n_dn = 16_384usize;
    let mut clean = Vec::with_capacity(n_dn);
    let mut noisy = Vec::with_capacity(n_dn);
    for i in 0..n_dn {
        let mut u = 0.0;
        for _ in 0..6 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            u += ((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5;
        }
        let t = i as f64 / fs_dn;
        let s = if (0.4..=0.85).contains(&t) {
            0.8 * (2.0 * PI * 1500.0 * t).sin()
        } else {
            0.0
        };
        clean.push(s);
        noisy.push(s + u * 0.35);
    }
    let denoised = spectral_gate_wiener(&noisy, fs_dn, &DenoiseConfig::default());
    let s0 = 1600usize;
    let s1 = n_dn - 1600;
    let sig_p: f64 = clean[s0..s1].iter().map(|v| v * v).sum();
    let err_in: f64 = noisy[s0..s1]
        .iter()
        .zip(&clean[s0..s1])
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let err_out: f64 = denoised[s0..s1]
        .iter()
        .zip(&clean[s0..s1])
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let snr_gain_db = 10.0 * (sig_p / err_out.max(1e-30)).log10()
        - 10.0 * (sig_p / err_in.max(1e-30)).log10();

    // 3. Fish Chorus detector sanity
    let fs_fish = 4_000.0;
    let mut fish_sig = vec![0.0_f64; 12_000]; // 3.0 s
    for (i, slot) in fish_sig.iter_mut().enumerate() {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.04;
        let t = i as f64 / fs_fish;
        let mut s = noise;
        if (0.8..=2.2).contains(&t) {
            let env = (0.5 * (1.0 + (2.0 * PI * 8.0 * t).cos())).powi(4);
            s += 0.8 * env * (2.0 * PI * 400.0 * t).sin();
        }
        *slot = s;
    }
    let fish = run_fish_chorus_detector(&fish_sig, fs_fish, &FishChorusConfig::default());

    // 4. ROCCA 50-Feature Random Forest separation (Sousa vs Tursiops)
    let make_c = |pts: Vec<(f64, f64)>| WhistleContour {
        start_freq_hz: pts[0].1,
        end_freq_hz: pts[pts.len() - 1].1,
        min_freq_hz: pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
        max_freq_hz: pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max),
        duration_sec: pts[pts.len() - 1].0 - pts[0].0,
        mean_slope_hz_per_sec: 0.0,
        inflection_points: 0,
        event: DetectionEvent {
            start_sec: pts[0].0,
            end_sec: pts[pts.len() - 1].0,
            low_freq_hz: 1500.0,
            high_freq_hz: 18000.0,
            peak_freq_hz: None,
            snr_db: 15.0,
            confidence: 0.9,
            label: "W".into(),
            detector: "Synth".into(),
            notes: String::new(),
        },
        points_time_freq: pts,
    };
    let mut tx = Vec::new();
    let mut ty = Vec::new();
    let mut vx = Vec::new();
    let mut vy = Vec::new();
    for i in 0..20usize {
        let jit = (i as f64 - 10.0) * 50.0;
        let c0 = make_c(
            (0..20)
                .map(|k| (k as f64 * 0.025, 3600.0 + jit + 2400.0 * (k as f64 / 20.0)))
                .collect(),
        );
        let c1 = make_c(
            (0..24)
                .map(|k| {
                    let t = k as f64 * 0.025;
                    (t, 11_000.0 + jit + 3200.0 * (2.0 * PI * 2.5 * t).sin())
                })
                .collect(),
        );
        if i < 14 {
            tx.push(extract_rocca_50_features(&c0));
            ty.push(0);
            tx.push(extract_rocca_50_features(&c1));
            ty.push(1);
        } else {
            vx.push(extract_rocca_50_features(&c0));
            vy.push(0);
            vx.push(extract_rocca_50_features(&c1));
            vy.push(1);
        }
    }
    let rf = train_rocca_rf(
        &tx,
        &ty,
        vec!["Sousa plumbea".into(), "Tursiops aduncus".into()],
        &RoccaRfConfig::default(),
    );
    let rocca_ok = vx
        .iter()
        .zip(vy.iter())
        .filter(|(f, &lbl)| predict_whistle(&rf, f).class_index == lbl)
        .count();
    let rocca_acc = rocca_ok as f64 / vx.len().max(1) as f64;

    let passed = shrimp_rej >= 0.85 && snr_gain_db >= 6.0 && !fish.bouts.is_empty() && rocca_acc >= 0.90;
    SelfTestCheckResult {
        id: 9,
        name: "ROCCA 50-Feat RF + Shrimp Veto + Fish Chorus + Wiener Denoise".into(),
        category: "Coastal PAM & DSP".into(),
        measured: format!(
            "veto={:.0}%, +{:.1}dB, RF={:.0}%",
            shrimp_rej * 100.0,
            snr_gain_db,
            rocca_acc * 100.0
        ),
        threshold: ">=85% veto, >=6dB, >=90% RF".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail: format!(
            "Shrimp blanked={}/{}, Wiener SNR gain={:.2} dB, Fish bouts={} (PR={:.1} Hz), ROCCA acc={:.1}%",
            veto.impulses_blanked,
            n_pops,
            snr_gain_db,
            fish.bouts.len(),
            fish.pulse_rate_hz,
            rocca_acc * 100.0
        ),
    }
}

fn check_10_sperm_ipi_and_2d_tdoa() -> SelfTestCheckResult {
    let t0 = Instant::now();

    // 1. Sperm Whale Cepstral IPI (5.0 ms -> L = 12.026 m)
    let sr: f64 = 96_000.0;
    let delay = (0.005_f64 * sr).round() as usize;
    let mut clicks = Vec::new();
    for c in 0..6usize {
        let mut w = vec![0.0_f64; 2048];
        let base = 180 + c * 10;
        for (p_idx, &amp) in [1.0, 0.65, 0.35].iter().enumerate() {
            let p0 = base + p_idx * delay;
            for d in 0..64 {
                if p0 + d < w.len() {
                    let t = d as f64 / sr;
                    w[p0 + d] += amp * (-t / 0.00018).exp() * (2.0 * PI * 8500.0 * t).sin();
                }
            }
        }
        clicks.push(w);
    }
    let ipi_res = estimate_sperm_whale_ipi(&clicks, sr);

    // 2. 3-Hydrophone 2D TDOA Localization
    let c_mps = 1500.0;
    let hyds = [[0.0, 0.0], [100.0, 0.0], [50.0, 86.60254037844386]];
    let true_xy = [142.5, 95.0];
    let dist = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let tdoas = [
        (dist(true_xy, hyds[1]) - dist(true_xy, hyds[0])) / c_mps,
        (dist(true_xy, hyds[2]) - dist(true_xy, hyds[0])) / c_mps,
    ];
    let loc_res = localize_2d_tdoa(&hyds, &tdoas, c_mps);

    let (measured, passed, detail) = match (ipi_res, loc_res) {
        (Some(ipi), Some(loc)) => {
            let expected_l = 1.258 * 5.0 + 5.736;
            let ipi_err = (ipi.ipi_ms - 5.0).abs();
            let len_err = (ipi.body_length_m - expected_l).abs();
            let pos_err = dist([loc.x_m, loc.y_m], true_xy);
            let ok = ipi_err < 0.1 && len_err < 0.15 && pos_err < 0.5 && loc.converged;
            (
                format!("IPI={:.3}ms, 2D={:.3}m", ipi.ipi_ms, pos_err),
                ok,
                format!(
                    "IPI={:.4} ms (err {:.4}), L={:.3} m (exp {:.3} m), 2D=({:.2},{:.2}) err={:.4} m",
                    ipi.ipi_ms, ipi_err, ipi.body_length_m, expected_l, loc.x_m, loc.y_m, pos_err
                ),
            )
        }
        _ => ("ERROR".into(), false, "IPI or 2D TDOA solver returned None".into()),
    };

    SelfTestCheckResult {
        id: 10,
        name: "Sperm Whale Cepstral IPI Body-Length & 3-Hyd 2D TDOA".into(),
        category: "Biometrics & 2D Array".into(),
        measured,
        threshold: "<0.1ms IPI, <0.5m 2D".into(),
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_gold_standard_self_test_all_10_checks_pass_fast() {
        let cert = run_live_gold_standard_self_test();
        assert_eq!(cert.soniclet_version, "1.0.0");
        assert_eq!(cert.zenodo_doi, "10.5281/zenodo.25562296");
        assert_eq!(cert.author, "Anbu Saravanan");
        assert_eq!(cert.orcid, "0009-0009-1770-7700");
        assert_eq!(cert.total_count, 10);
        for c in &cert.checks {
            assert!(
                c.passed,
                "Check #{} '{}' failed: measured={}, threshold={}, detail={}",
                c.id, c.name, c.measured, c.threshold, c.detail
            );
        }
        assert!(cert.all_passed);
        assert_eq!(cert.passed_count, 10);
    }
}
