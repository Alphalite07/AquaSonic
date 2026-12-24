use crate::agile::{train_agile_classifier, AgileTrainConfig};
use crate::flowchart::{FlowGraph, FlowNodeKind};
use crate::onnx_export::encode_agile_mlp_to_onnx_bytes;
use crate::onnx_runtime::OnnxSession;
use aquasonic_core::{
    utc_timestamp_rfc3339, AcousticMedium, CalibrationMode, SampleRepresentation,
    SelfTestCertificate, SelfTestCheckResult, SensorCalibrationChain, TransferFunction,
};
use aquasonic_detect::{
    classify_clicks_pamguard, estimate_tdoa_bearing, identify_click_trains,
    run_spice_click_detector, PamGuardClickPreset, SpiceClickConfig,
};
use aquasonic_dsp::{
    compute_welch_psd, design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, sosfiltfilt,
    FilterBand, SpectrogramConfig, WindowKind,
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

/// Execute all 8 live in-memory Gold-Standard scientific verification checks.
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
    ];

    let total_elapsed_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    let passed_count = checks.iter().filter(|c| c.passed).count();
    let total_count = checks.len();
    let all_passed = passed_count == total_count;

    SelfTestCertificate {
        aquasonic_version: "1.0.0".into(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_gold_standard_self_test_all_8_checks_pass_fast() {
        let cert = run_live_gold_standard_self_test();
        assert_eq!(cert.aquasonic_version, "1.0.0");
        assert_eq!(cert.zenodo_doi, "10.5281/zenodo.25562296");
        assert_eq!(cert.author, "Anbu Saravanan");
        assert_eq!(cert.orcid, "0009-0009-1770-7700");
        assert_eq!(cert.total_count, 8);
        for c in &cert.checks {
            assert!(
                c.passed,
                "Check #{} '{}' failed: measured={}, threshold={}, detail={}",
                c.id, c.name, c.measured, c.threshold, c.detail
            );
        }
        assert!(cert.all_passed);
        assert_eq!(cert.passed_count, 8);
    }
}
