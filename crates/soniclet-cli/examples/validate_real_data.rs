//! Soniclet v1.0.0 (2027) — Comprehensive Real-Data Validation Runner
//! Exercises EVERY Soniclet crate on real open-access DCLDE / NOAA / BirdNET / scikit-maad
//! recordings in `validation_data/` and emits `validation_data/soniclet_validation_results.json`
//! for independent cross-validation against SciPy, Triton MATLAB equations, scikit-maad & onnxruntime.

use soniclet_ai::{
    export_agile_mlp_to_onnx, export_pytorch_training_bundle, export_spec_cnn_to_onnx,
    extract_builtin_acoustic_embedding, extract_mel_patch_2d, run_live_gold_standard_self_test,
    train_agile_classifier, train_spec_cnn, AgileTrainConfig, EmbeddingItem, FlowGraph,
    OnnxSession, SimilarityIndex, SpecCnnConfig,
};
use soniclet_cache::PagedAudioEngine;
use soniclet_core::{
    load_gold_standard_provenance, AcousticMedium, CalibrationMode, DiagnosticLog,
    DiagnosticSeverity, TransferFunction,
};
use soniclet_detect::{
    chinese_whispers_cluster_clicks, classify_clicks_pamguard, estimate_tdoa_bearing,
    generate_blue_whale_bcall_template, generate_fish_chorus_template, identify_click_trains,
    run_airgun_detector, run_bled, run_fin_whale_index, run_gpl_detector, run_ship_detector,
    run_spice_click_detector, run_template_match, run_vad_segmenter, run_whistle_and_moan,
    AirgunConfig, BledConfig, FinWhaleConfig, GplConfig, PamGuardClickPreset, ShipDetectorConfig,
    SpiceClickConfig, TemplateMatchConfig, VadConfig, WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_hybrid_millidecades,
    compute_ltsa_columns, compute_selection_metrics, compute_soundscape_percentiles,
    compute_spectrogram, compute_welch_psd, decimate_signal, design_butterworth_sos,
    design_fir_windowed_sinc, export_hybrid_millidecade_csv, filtfilt_fir, sosfiltfilt, FilterBand,
    LtsaConfig, SpectrogramConfig, WindowKind,
};
use soniclet_io::ltsa::Ltsa64Header;
use soniclet_io::xwav::{write_xwav_i16, HarpHeader, HarpRawFileEntry};
use soniclet_io::{
    Ltsa64File, LtsaDirectoryEntry, LtsaFile, LtsaHeader, UniversalAudioSource,
};
use soniclet_store::{
    export_audacity_labels, export_csv, export_excel_xlsx, export_json, export_pdf_report,
    export_raven_tsv, export_reproducibility_pack_zip, export_spectrogram_png, export_tethys_xml,
    import_raven_tsv, AnalysisReportBundle, ImageSetColormap, ProjectDatabase, ReproPackInput,
    SelectionRecord,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn read_channel_samples(
    path: &Path,
    ch: usize,
    max_frames: Option<usize>,
) -> (Arc<UniversalAudioSource>, Vec<f64>, DiagnosticLog) {
    let log = DiagnosticLog::new();
    let src = Arc::new(UniversalAudioSource::open(path, &log).unwrap_or_else(|e| {
        panic!("Failed to open {}: {}", path.display(), e);
    }));
    let total = src.meta.total_frames as usize;
    let take = max_frames.map(|m| m.min(total)).unwrap_or(total);
    let engine = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let samples = engine.read_cached_window(ch, 0, take).unwrap_or_else(|e| {
        panic!("Failed to read {} ch {}: {}", path.display(), ch, e);
    });
    (src, samples, log)
}

fn main() {
    let root = PathBuf::from("validation_data");
    let exports_dir = root.join("exports");
    std::fs::create_dir_all(&exports_dir).unwrap();

    let mut report = serde_json::Map::new();

    // =========================================================================
    // 1. UNIVERSAL AUDIO INGESTION & LOSSY / UNICODE / FLAC / HARP .tf CHECKS
    // =========================================================================
    let files_to_inspect = [
        "dclde2011/bottlenose_Qx_Tt_SC03.wav",
        "dclde2011/bottlenose_palmyra_192k.wav",
        "dclde2011/melonheaded_palmyra_192k.wav",
        "dclde2011/spinner_palmyra_1.wav",
        "dclde2011/spinner_palmyra_192k.wav",
        "dclde2013/NOPP6_EST_20090328_000000_CH10.wav",
        "dclde2027/ccb_multi_20190215_155344Z.flac",
        "dclde2027/ccb_multi_20190215_160000Z.flac",
        "terrestrial/birdnet_soundscape.wav",
        "terrestrial/cold_forest_daylight.wav",
        "terrestrial/spinetail.wav",
        "terrestrial/avian dawn chorus (site α) #1 [48k].ogg",
    ];

    let mut ingestion_results = Vec::new();
    for rel in &files_to_inspect {
        let p = root.join(rel);
        let t0 = Instant::now();
        let log = DiagnosticLog::new();
        let src = UniversalAudioSource::open(&p, &log)
            .unwrap_or_else(|e| panic!("Open failed on {}: {}", rel, e));
        let health = src.inspect_health().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let warnings: Vec<String> = log
            .snapshot()
            .into_iter()
            .filter(|e| e.severity == DiagnosticSeverity::Warning)
            .map(|e| e.message)
            .collect();
        ingestion_results.push(json!({
            "file": rel,
            "container": src.meta.container.display_name(),
            "sample_rate": src.meta.sample_rate,
            "channels": src.meta.num_channels,
            "total_frames": src.meta.total_frames,
            "duration_sec": src.meta.duration_sec,
            "is_lossy": src.meta.is_lossy,
            "calibration_reliable": health.calibration_reliable,
            "warnings": warnings,
            "open_ms": ms,
        }));
    }
    report.insert("ingestion".into(), Value::Array(ingestion_results));

    // Real Scripps HARP .tf files
    let tf_646 = TransferFunction::from_file(&root.join("harp_cal/646_110729_A_HARP.tf"))
        .expect("Parse real DCLDE 2015 HARP .tf");
    let tf_638 = TransferFunction::from_file(&root.join("harp_cal/638_110701_B_HARP.tf"))
        .expect("Parse real DCLDE 2018 HARP .tf");
    report.insert(
        "harp_tf".into(),
        json!({
            "tf_646_points": tf_646.freqs_hz.len(),
            "tf_646_at_100hz": tf_646.interpolate_db(100.0),
            "tf_646_at_1000hz": tf_646.interpolate_db(1000.0),
            "tf_646_at_10000hz": tf_646.interpolate_db(10000.0),
            "tf_638_points": tf_638.freqs_hz.len(),
            "tf_638_at_1000hz": tf_638.interpolate_db(1000.0),
        }),
    );

    // =========================================================================
    // 2. PHYSICS & CALIBRATION PARITY (DCLDE 2013 Real Marine WAV + Real .tf)
    // =========================================================================
    let dclde13_path = root.join("dclde2013/NOPP6_EST_20090328_000000_CH10.wav");
    let (src13, samples13, _) = read_channel_samples(&dclde13_path, 0, Some(65536));
    let sr13 = src13.meta.sample_rate as f64;
    let repr13 = src13.meta.sample_repr;

    let spec_cfg_triton = SpectrogramConfig {
        nfft: 1024,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let spec_cfg_hann = SpectrogramConfig {
        nfft: 1024,
        overlap_pct: 50.0,
        window: WindowKind::HannPeriodic,
        detrend_mean: true,
        window_len: None,
    };

    let welch_uncal = compute_welch_psd(
        &samples13,
        sr13,
        &spec_cfg_triton,
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();
    let cal_tf = CalibrationMode::TritonTf {
        tf: tf_646.clone(),
        medium: AcousticMedium::Water,
    };
    let welch_tf =
        compute_welch_psd(&samples13, sr13, &spec_cfg_triton, &cal_tf, repr13).unwrap();
    let welch_hann = compute_welch_psd(
        &samples13,
        sr13,
        &spec_cfg_hann,
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();

    let spec13 = compute_spectrogram(
        &samples13,
        sr13,
        &spec_cfg_triton,
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();
    let ltsa13 = compute_ltsa_columns(
        &samples13,
        sr13,
        &LtsaConfig {
            tave_sec: 5.0,
            nfft: 512,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
        },
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();

    let metrics13_uncal = compute_selection_metrics(
        &samples13,
        sr13,
        &spec_cfg_triton,
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();
    let metrics13_tf =
        compute_selection_metrics(&samples13, sr13, &spec_cfg_triton, &cal_tf, repr13).unwrap();
    let decidecades13 = compute_decidecade_bands(&welch_tf.freqs_hz, &welch_tf.psd_db);
    let hms13 = compute_hybrid_millidecades(&welch_tf.freqs_hz, &welch_tf.psd_db);
    let pct13 = compute_soundscape_percentiles(&ltsa13);

    // Zero-phase filters (FIR filtfilt + Butterworth sosfiltfilt) on real audio
    let fir_coeffs = design_fir_windowed_sinc(
        FilterBand::Bandpass { low_hz: 80.0, high_hz: 400.0 },
        sr13,
        65,
    )
    .unwrap();
    let fir_out = filtfilt_fir(&fir_coeffs, &samples13[..4096]);
    let sos = design_butterworth_sos(
        FilterBand::Lowpass { cutoff_hz: 400.0 },
        sr13,
        4,
    )
    .unwrap();
    let sos_out = sosfiltfilt(&sos, &samples13[..4096]);
    let (decimated, _dec_sr) = decimate_signal(&samples13[..8192], sr13, 2).unwrap();

    report.insert(
        "physics_dclde2013".into(),
        json!({
            "sample_rate": sr13,
            "n_samples": samples13.len(),
            "freqs_hz": welch_uncal.freqs_hz,
            "welch_triton_uncal_db": welch_uncal.psd_db,
            "welch_triton_tf_db": welch_tf.psd_db,
            "welch_hann_uncal_db": welch_hann.psd_db,
            "spec_col0_db": spec13.psd_db_f32[..spec13.nfreq],
            "spec_ntime": spec13.ntime,
            "spec_nfreq": spec13.nfreq,
            "ltsa_ntime": ltsa13.ntime,
            "ltsa_nfreq": ltsa13.nfreq,
            "ltsa_col0_db": ltsa13.data_db_f32[..ltsa13.nfreq],
            "metrics_uncal": metrics13_uncal,
            "metrics_tf": metrics13_tf,
            "decidecade_count": decidecades13.len(),
            "decidecade_sample": decidecades13.iter().take(6).collect::<Vec<_>>(),
            "hms_count": hms13.len(),
            "hms_sample": hms13.iter().take(6).collect::<Vec<_>>(),
            "percentiles_nfreq": pct13.freqs_hz.len(),
            "fir_coeffs": fir_coeffs,
            "fir_out_first64": &fir_out[..64],
            "fir_out_rms": (fir_out.iter().map(|v| v * v).sum::<f64>() / fir_out.len() as f64).sqrt(),
            "sos_out_rms": (sos_out.iter().map(|v| v * v).sum::<f64>() / sos_out.len() as f64).sqrt(),
            "decimated_len": decimated.len(),
        }),
    );

    // =========================================================================
    // 3. ECOACOUSTIC INDICES ON REAL TERRESTRIAL SOUNDSCAPES (scikit-maad + BirdNET)
    // =========================================================================
    let mut eco_results = Vec::new();
    for rel in &[
        "terrestrial/cold_forest_daylight.wav",
        "terrestrial/spinetail.wav",
        "terrestrial/birdnet_soundscape.wav",
    ] {
        let p = root.join(rel);
        let (src, samps, _) = read_channel_samples(&p, 0, Some(48_000 * 15));
        let sr = src.meta.sample_rate as f64;
        let cfg = SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::HannPeriodic,
            detrend_mean: true,
            window_len: None,
        };
        let sp = compute_spectrogram(
            &samps,
            sr,
            &cfg,
            &CalibrationMode::Uncalibrated,
            src.meta.sample_repr,
        )
        .unwrap();
        let eco = compute_ecoacoustic_indices(&sp, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
        eco_results.push(json!({
            "file": rel,
            "sample_rate": sr,
            "n_samples": samps.len(),
            "indices": eco,
        }));
    }
    report.insert("ecoacoustic".into(), Value::Array(eco_results));

    // =========================================================================
    // 4. ALL DETECTORS & REMORAS ON REAL RECORDINGS
    // =========================================================================
    let (_, dclde13_full, _) = read_channel_samples(&dclde13_path, 0, None);
    let full_spec13 = compute_spectrogram(
        &dclde13_full,
        sr13,
        &SpectrogramConfig {
            nfft: 256,
            overlap_pct: 75.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();
    let full_ltsa13 = compute_ltsa_columns(
        &dclde13_full,
        sr13,
        &LtsaConfig {
            tave_sec: 5.0,
            nfft: 256,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
        },
        &CalibrationMode::Uncalibrated,
        repr13,
    )
    .unwrap();

    // BLED on DCLDE 2013 Right Whale upcall band (70-300 Hz)
    let t0 = Instant::now();
    let bled13 = run_bled(
        &full_spec13,
        &BledConfig {
            low_freq_hz: 70.0,
            high_freq_hz: 300.0,
            snr_threshold_db: 6.0,
            background_window_sec: 15.0,
            min_duration_sec: 0.4,
            max_duration_sec: 4.0,
            merge_gap_sec: 0.3,
            label: "NARW_Upcall".into(),
        },
    );
    let bled13_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // PAMGuard GPL on DCLDE 2013
    let t0 = Instant::now();
    let gpl13 = run_gpl_detector(
        &full_spec13,
        &GplConfig {
            low_freq_hz: 70.0,
            high_freq_hz: 300.0,
            nu: 2.0,
            threshold_multiplier: 3.5,
            min_duration_sec: 0.4,
        },
    );
    let gpl13_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // FinWhale 20 Hz Index on DCLDE 2013
    let t0 = Instant::now();
    let fin13 = run_fin_whale_index(&full_ltsa13, &FinWhaleConfig::default());
    let fin13_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Ship Detector on DCLDE 2013
    let t0 = Instant::now();
    let ship13 = run_ship_detector(&full_ltsa13, &ShipDetectorConfig::default());
    let ship13_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Airgun Detector on DCLDE 2013
    let t0 = Instant::now();
    let airgun13 = run_airgun_detector(&dclde13_full, sr13, &AirgunConfig::default()).unwrap();
    let airgun13_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2D ZNCC XCorr (Blue B-Call + Fish Chorus templates)
    let t0 = Instant::now();
    let dt13 = if full_spec13.times_sec.len() > 1 {
        full_spec13.times_sec[1] - full_spec13.times_sec[0]
    } else {
        0.032
    };
    let xcorr_bcall = if let Some((k_lo, tpl_cols, tpl_rows, tpl)) =
        generate_blue_whale_bcall_template(&full_spec13.freqs_hz, dt13)
    {
        run_template_match(
            &full_spec13,
            k_lo,
            tpl_cols,
            tpl_rows,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.55,
                min_separation_sec: 2.0,
                label: "Blue_BCall".into(),
            },
        )
    } else {
        Vec::new()
    };
    let xcorr_fish = if let Some((k_lo, tpl_cols, tpl_rows, tpl)) =
        generate_fish_chorus_template(&full_spec13.freqs_hz, dt13)
    {
        run_template_match(
            &full_spec13,
            k_lo,
            tpl_cols,
            tpl_rows,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.55,
                min_separation_sec: 2.0,
                label: "Fish_Chorus".into(),
            },
        )
    } else {
        Vec::new()
    };
    let xcorr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // DCLDE 2011 Odontocetes (192 kHz): SPICE + PAMGuard Click Classifiers + CTI + Chinese Whispers + Whistle & Moan
    let bn_path = root.join("dclde2011/bottlenose_Qx_Tt_SC03.wav");
    let (src_bn, samps_bn, _) = read_channel_samples(&bn_path, 0, None);
    let sr_bn = src_bn.meta.sample_rate as f64;

    let t0 = Instant::now();
    let clicks_bn = run_spice_click_detector(
        &samps_bn,
        sr_bn,
        &SpiceClickConfig {
            low_freq_hz: 10_000.0,
            high_freq_hz: (sr_bn * 0.45).min(90_000.0),
            tkeo_mad_multiplier: 10.0,
            min_ici_ms: 2.0,
            click_window_ms: 2.0,
            ..SpiceClickConfig::default()
        },
    )
    .unwrap();
    let spice_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let mut classified_basic =
        classify_clicks_pamguard(&samps_bn, sr_bn, &clicks_bn, PamGuardClickPreset::Delphinid);
    let classified_beaked =
        classify_clicks_pamguard(&samps_bn, sr_bn, &clicks_bn, PamGuardClickPreset::BeakedWhaleSweep);
    let trains_bn = identify_click_trains(&mut classified_basic, 500.0, 0.4, 5);
    let clusters_bn = chinese_whispers_cluster_clicks(&mut classified_basic, 0.75, 10);
    let pg_click_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let spec_bn = compute_spectrogram(
        &samps_bn,
        sr_bn,
        &SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        src_bn.meta.sample_repr,
    )
    .unwrap();
    let t0 = Instant::now();
    let whistles_bn = run_whistle_and_moan(
        &spec_bn,
        &WhistleMoanConfig {
            low_freq_hz: 2_000.0,
            high_freq_hz: 24_000.0,
            snr_threshold_db: 7.0,
            min_duration_sec: 0.08,
            ..WhistleMoanConfig::default()
        },
    );
    let wm_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Stereo TDOA Bearing Localization on real DCLDE 2027 Multi-Channel Cape Cod Bay FLAC!
    let ccb_path = root.join("dclde2027/ccb_multi_20190215_155344Z.flac");
    let (src_ccb, ccb_ch0, _) = read_channel_samples(&ccb_path, 0, Some(2000 * 60));
    let (_, ccb_ch1, _) = read_channel_samples(
        &ccb_path,
        1.min(src_ccb.meta.num_channels as usize - 1),
        Some(2000 * 60),
    );
    let sr_ccb = src_ccb.meta.sample_rate as f64;
    let t0 = Instant::now();
    let bearing_ccb = estimate_tdoa_bearing(&ccb_ch0, &ccb_ch1, sr_ccb, 5.0, 1500.0);
    let tdoa_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // VAD on real BirdNET avian soundscape
    let bird_path = root.join("terrestrial/birdnet_soundscape.wav");
    let (src_bird, samps_bird, _) = read_channel_samples(&bird_path, 0, Some(48_000 * 30));
    let sr_bird = src_bird.meta.sample_rate as f64;
    let t0 = Instant::now();
    let vad_bird = run_vad_segmenter(&samps_bird, sr_bird, &VadConfig::default());
    let vad_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Visual Flowchart DAG execution on real audio
    let t0 = Instant::now();
    let flow = FlowGraph::preset_marine_pam();
    let flow_res = flow.execute(&samps_bn, None, sr_bn, None).unwrap();
    let flow_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let flow_path = exports_dir.join("marine_pam_preset.sletflow.json");
    flow.save_json(&flow_path).unwrap();

    report.insert(
        "detectors".into(),
        json!({
            "bled_dclde2013": {
                "count": bled13.len(),
                "runtime_ms": bled13_ms,
                "events_sec": bled13.iter().map(|e| [e.start_sec, e.end_sec, e.confidence]).collect::<Vec<_>>(),
            },
            "gpl_dclde2013": { "count": gpl13.len(), "runtime_ms": gpl13_ms },
            "finwhale_dclde2013": {
                "calls": fin13.bouts.len(),
                "mean_index_db": fin13.index_db.iter().sum::<f64>() / fin13.index_db.len().max(1) as f64,
                "runtime_ms": fin13_ms
            },
            "ship_dclde2013": { "count": ship13.len(), "runtime_ms": ship13_ms },
            "airgun_dclde2013": { "count": airgun13.len(), "runtime_ms": airgun13_ms },
            "xcorr_dclde2013": { "bcall_hits": xcorr_bcall.len(), "fish_hits": xcorr_fish.len(), "runtime_ms": xcorr_ms },
            "spice_dclde2011": { "clicks": clicks_bn.len(), "runtime_ms": spice_ms },
            "pamguard_clicks_dclde2011": {
                "nbhf_classified": classified_basic.len(),
                "beaked_classified": classified_beaked.len(),
                "cti_trains": trains_bn,
                "cw_clusters": clusters_bn,
                "runtime_ms": pg_click_ms,
            },
            "whistle_moan_dclde2011": {
                "contours": whistles_bn.len(),
                "excerpt_type": "click-bout excerpt",
                "runtime_ms": wm_ms,
            },
            "tdoa_dclde2027": {
                "channels": src_ccb.meta.num_channels,
                "bearing_deg": bearing_ccb.as_ref().map(|b| b.bearing_deg),
                "delay_ms": bearing_ccb.as_ref().map(|b| b.tdoa_sec * 1000.0),
                "corr_peak": bearing_ccb.as_ref().map(|b| b.correlation_peak),
                "runtime_ms": tdoa_ms,
            },
            "vad_birdnet": { "segments": vad_bird.len(), "runtime_ms": vad_ms },
            "flowchart_odontocete": {
                "nodes_run": flow_res.node_reports.len(),
                "total_detections": flow_res.detections.len(),
                "clicks": flow_res.classified_clicks.len(),
                "whistles": flow_res.detections.iter().filter(|d| d.detector.contains("Whistle")).count(),
                "excerpt_type": "click-bout excerpt",
                "runtime_ms": flow_ms,
            },
        }),
    );

    // =========================================================================
    // 5. AI STUDIO END-TO-END REAL-DATA BENCHMARK (Agile MLP + 2D Spec CNN + ONNX + PCA)
    //    6 Real Open-Access Bioacoustic Classes with Strict Contiguous 70/30 Temporal Splits
    //    and Strictly Held-Out Similarity Search (Index = train_embs ONLY, Query = unseen val_embs)
    // =========================================================================
    let class_sources = [
        ("Bottlenose_Dolphin", "dclde2011/bottlenose_palmyra_192k.wav", 2_400_000usize, 1024usize),
        ("MelonHeaded_Whale", "dclde2011/melonheaded_palmyra_192k.wav", 2_400_000usize, 1024usize),
        ("Spinner_Dolphin", "dclde2011/spinner_palmyra_192k.wav", 2_400_000usize, 1024usize),
        ("RightWhale_SBNMS", "dclde2013/NOPP6_EST_20090328_000000_CH10.wav", 480_000usize, 256usize),
        ("BirdNET_Soundscape", "terrestrial/birdnet_soundscape.wav", 2_880_000usize, 1024usize),
        ("ColdForest_Daylight", "terrestrial/cold_forest_daylight.wav", 2_646_000usize, 1024usize),
    ];
    let labels: Vec<String> = class_sources.iter().map(|(l, _, _, _)| (*l).to_string()).collect();

    let mut train_embs = Vec::new();
    let mut train_y = Vec::new();
    let mut val_embs = Vec::new();
    let mut val_y = Vec::new();
    let mut train_patches = Vec::new();
    let mut val_patches = Vec::new();
    let mut sim_index = SimilarityIndex::new();

    // Exact 70% train / 30% val contiguous temporal-block split per class (zero overlap / zero leakage)
    let n_train_per_class = 28usize;
    let n_val_per_class = 12usize;
    for (cls_idx, (label, rel, max_samps, mel_nfft)) in class_sources.iter().enumerate() {
        let p = root.join(rel);
        let (src, samps, _) = read_channel_samples(&p, 0, Some(*max_samps));
        let sr = src.meta.sample_rate as f64;
        let split_idx = (samps.len() * 7) / 10;
        let train_region = &samps[..split_idx];
        let val_region = &samps[split_idx..];

        // Choose a consistent non-overlapping window length that fits cleanly in both splits
        let max_train_win = train_region.len() / n_train_per_class.max(1);
        let max_val_win = val_region.len() / n_val_per_class.max(1);
        let target_win = ((1.0 * sr) as usize).min(max_train_win).min(max_val_win);
        let win_len = target_win.max((*mel_nfft) * 2).min(max_val_win.max(512));

        let f_min_hz = (sr / (*mel_nfft as f64)).max(20.0);
        let f_max_hz = sr * 0.45;

        // First 70%: Training windows (strictly indexed into sim_index)
        let train_stride = (train_region.len().saturating_sub(win_len))
            / n_train_per_class.saturating_sub(1).max(1);
        for w in 0..n_train_per_class {
            let start = w * train_stride;
            let end = (start + win_len).min(train_region.len());
            let slice = &train_region[start..end];
            let emb = extract_builtin_acoustic_embedding(slice, sr);
            let patch = extract_mel_patch_2d(slice, sr, *mel_nfft, 32, f_min_hz, f_max_hz, 32);
            sim_index.add(EmbeddingItem {
                id: 0,
                label: (*label).to_string(),
                source_file: (*rel).to_string(),
                start_sec: start as f64 / sr,
                end_sec: end as f64 / sr,
                low_freq_hz: f_min_hz,
                high_freq_hz: f_max_hz,
                vector: emb.clone(),
            });
            train_embs.push(emb);
            train_y.push(cls_idx);
            train_patches.push(patch);
        }

        // Last 30%: Strictly unseen Validation windows (NEVER added to sim_index!)
        let val_stride = (val_region.len().saturating_sub(win_len))
            / n_val_per_class.saturating_sub(1).max(1);
        for w in 0..n_val_per_class {
            let start = w * val_stride;
            let end = (start + win_len).min(val_region.len());
            let slice = &val_region[start..end];
            let emb = extract_builtin_acoustic_embedding(slice, sr);
            let patch = extract_mel_patch_2d(slice, sr, *mel_nfft, 32, f_min_hz, f_max_hz, 32);
            val_embs.push(emb);
            val_y.push(cls_idx);
            val_patches.push(patch);
        }
    }

    // Train Agile Few-Shot MLP (Deterministic Shuffled Mini-Batch AdamW, batch_size = 16)
    let t0 = Instant::now();
    let agile_out = train_agile_classifier(
        &train_embs,
        &train_y,
        &val_embs,
        &val_y,
        labels.clone(),
        &AgileTrainConfig {
            hidden_dim: 64,
            epochs: 160,
            batch_size: 16,
            learning_rate: 0.015,
            weight_decay: 1e-4,
            label_smoothing: 0.02,
            mixup_alpha: 0.05,
            dropout: 0.05,
            class_weighted: true,
            seed: 42,
        },
    )
    .unwrap();
    let agile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let agile_onnx_path = exports_dir.join("agile_6species.onnx");
    export_agile_mlp_to_onnx(&agile_out.model, &agile_onnx_path).unwrap();
    let agile_sess = OnnxSession::load(&agile_onnx_path, Some(&[1, val_embs[0].len()])).unwrap();
    let mut agile_max_diff = 0.0f32;
    let mut agile_rust_logits_sample = Vec::new();
    let mut agile_val_probs = Vec::with_capacity(val_embs.len());
    for (idx, emb) in val_embs.iter().enumerate() {
        let native = agile_out.model.predict_probs(emb);
        let tract = agile_sess.run_f32(&[1, emb.len()], emb).unwrap();
        for (a, b) in native.iter().zip(tract.iter()) {
            agile_max_diff = agile_max_diff.max((a - b).abs());
        }
        if idx == 0 {
            agile_rust_logits_sample = native.clone();
        }
        agile_val_probs.push(native);
    }

    // Train 2D Spectrogram CNN (Deterministic Shuffled Mini-Batch AdamW, batch_size = 16, Class-Weighted)
    let t0 = Instant::now();
    let cnn_out = train_spec_cnn(
        &train_patches,
        &train_y,
        &val_patches,
        &val_y,
        labels.clone(),
        &SpecCnnConfig {
            in_height: 32,
            in_width: 32,
            c1: 8,
            c2: 16,
            epochs: 35,
            batch_size: 16,
            learning_rate: 0.008,
            weight_decay: 1e-4,
            spec_augment: true,
            noise_std: 0.03,
            seed: 1337,
        },
    )
    .unwrap();
    let cnn_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cnn_onnx_path = exports_dir.join("spec_cnn_6species.onnx");
    export_spec_cnn_to_onnx(&cnn_out.model, &cnn_onnx_path).unwrap();
    let cnn_sess = OnnxSession::load(&cnn_onnx_path, Some(&[1, 1, 32, 32])).unwrap();
    let mut cnn_max_diff = 0.0f32;
    let mut cnn_rust_logits_sample = Vec::new();
    let mut cnn_val_probs = Vec::with_capacity(val_patches.len());
    for (idx, patch) in val_patches.iter().enumerate() {
        let native_probs = cnn_out.model.predict_probs(patch);
        let tract_probs = cnn_sess.run_f32(&[1, 1, 32, 32], patch).unwrap();
        for (a, b) in native_probs.iter().zip(tract_probs.iter()) {
            cnn_max_diff = cnn_max_diff.max((a - b).abs());
        }
        if idx == 0 {
            cnn_rust_logits_sample = native_probs.clone();
        }
        cnn_val_probs.push(native_probs);
    }

    // Strictly Held-Out Similarity Search (Index = train_embs ONLY, Query = every unseen val_embs[i])
    let mut heldout_top1_hits = 0usize;
    let mut heldout_top5_hits = 0usize;
    let mut heldout_top1_cos_sum = 0.0f64;
    let mut first_val_hits = Vec::new();
    for (i, q_emb) in val_embs.iter().enumerate() {
        let hits = sim_index.search_top_k(q_emb, 5);
        let true_label = &labels[val_y[i]];
        if let Some(top1) = hits.first() {
            if top1.item.label == *true_label {
                heldout_top1_hits += 1;
            }
            heldout_top1_cos_sum += top1.cosine_similarity as f64;
        }
        if hits.iter().any(|h| h.item.label == *true_label) {
            heldout_top5_hits += 1;
        }
        if i == 0 {
            first_val_hits = hits;
        }
    }
    let heldout_top1_acc = heldout_top1_hits as f64 / val_embs.len().max(1) as f64;
    let heldout_top5_acc = heldout_top5_hits as f64 / val_embs.len().max(1) as f64;
    let heldout_mean_top1_cos = heldout_top1_cos_sum / val_embs.len().max(1) as f64;
    assert!(
        heldout_mean_top1_cos < 0.9999,
        "Held-out similarity mean top-1 cosine must be strictly < 1.0 (got {})",
        heldout_mean_top1_cos
    );
    let pca_pts = sim_index.project_2d_and_cluster(labels.len());

    // =========================================================================
    // 6. ALL EXPORTS & FORMAT ROUND-TRIP INTEGRITY
    // =========================================================================
    let records: Vec<SelectionRecord> = bled13
        .iter()
        .take(20)
        .map(|e| {
            let mut r = SelectionRecord::from_detection(
                "DCLDE2013_SBNMS",
                "NOPP6_EST_20090328_000000_CH10.wav",
                1,
                e,
            );
            r.label = "Eubalaena glacialis".into();
            r.spl_rms_db = Some(metrics13_tf.spl_rms_db);
            r
        })
        .collect();

    // PyTorch Cloud Recipe Export
    let pytorch_dir = exports_dir.join("pytorch_recipe");
    export_pytorch_training_bundle(&pytorch_dir, &records, &labels, 16_000).unwrap();

    let agile_macro_auc = agile_out.val_report.per_class.iter().map(|c| c.roc_auc).sum::<f32>()
        / agile_out.val_report.per_class.len().max(1) as f32;
    let cnn_macro_auc = cnn_out.val_report.per_class.iter().map(|c| c.roc_auc).sum::<f32>()
        / cnn_out.val_report.per_class.len().max(1) as f32;

    report.insert(
        "ai_studio".into(),
        json!({
            "labels": labels,
            "train_count": train_embs.len(),
            "val_count": val_embs.len(),
            "val_y": val_y,
            "agile_mlp": {
                "train_ms": agile_ms,
                "val_accuracy": agile_out.val_report.accuracy,
                "macro_f1": agile_out.val_report.macro_f1,
                "roc_auc": agile_macro_auc,
                "per_class": agile_out.val_report.per_class,
                "confusion_matrix": agile_out.val_report.confusion_matrix,
                "tract_onnx_max_diff": agile_max_diff,
                "sample_input": val_embs[0],
                "sample_logits": agile_rust_logits_sample,
                "val_probs": agile_val_probs,
            },
            "spec_cnn": {
                "train_ms": cnn_ms,
                "val_accuracy": cnn_out.val_report.accuracy,
                "macro_f1": cnn_out.val_report.macro_f1,
                "roc_auc": cnn_macro_auc,
                "per_class": cnn_out.val_report.per_class,
                "confusion_matrix": cnn_out.val_report.confusion_matrix,
                "tract_onnx_max_diff": cnn_max_diff,
                "sample_input": val_patches[0],
                "sample_logits": cnn_rust_logits_sample,
                "val_probs": cnn_val_probs,
            },
            "heldout_top1_acc": heldout_top1_acc,
            "heldout_top5_acc": heldout_top5_acc,
            "heldout_mean_top1_cos": heldout_mean_top1_cos,
            "similarity_top1_label": first_val_hits.first().map(|h| h.item.label.clone()),
            "similarity_top1_cos": first_val_hits.first().map(|h| h.cosine_similarity),
            "pca_points": pca_pts.len(),
        }),
    );

    let db_path = exports_dir.join("dclde2013_project.sqlite");
    let _ = std::fs::remove_file(&db_path);
    let db = ProjectDatabase::open(&db_path).unwrap();
    for r in &records {
        db.insert_selection(r).unwrap();
    }
    let db_rows = db.query_all().unwrap().len();

    let raven_path = exports_dir.join("dclde2013_raven.txt");
    export_raven_tsv(&records, &raven_path).unwrap();
    let raven_roundtrip = import_raven_tsv(
        &raven_path,
        "DCLDE2013_SBNMS",
        "NOPP6_EST_20090328_000000_CH10.wav",
    )
    .unwrap()
    .len();

    let tethys_path = exports_dir.join("dclde2013_tethys.xml");
    export_tethys_xml(&records, "DCLDE2013_SBNMS", None, &tethys_path).unwrap();

    let aud_path = exports_dir.join("dclde2013_audacity.txt");
    export_audacity_labels(&records, &aud_path).unwrap();

    let csv_path = exports_dir.join("dclde2013_selections.csv");
    export_csv(&records, &csv_path).unwrap();

    let json_exp_path = exports_dir.join("dclde2013_selections.json");
    export_json(&records, &json_exp_path).unwrap();

    let hms_csv_path = exports_dir.join("dclde2013_hms.csv");
    export_hybrid_millidecade_csv(&hms13, &hms_csv_path).unwrap();

    let bundle = AnalysisReportBundle {
        title: "Soniclet v1.0.0 Real-Data Validation Report (DCLDE 2013)".into(),
        source_file: "NOPP6_EST_20090328_000000_CH10.wav".into(),
        container_name: "WAV (PCM)".into(),
        sample_rate: sr13 as u32,
        num_channels: 1,
        duration_sec: src13.meta.duration_sec,
        is_lossy: false,
        unit_label: "dB re 1 uPa".into(),
        overall_metrics: Some(metrics13_tf.clone()),
        eco_indices: None,
        decidecades: decidecades13.clone(),
        selections: records.clone(),
    };
    let xlsx_path = exports_dir.join("dclde2013_report.xlsx");
    export_excel_xlsx(&bundle, &xlsx_path).unwrap();

    let pdf_path = exports_dir.join("dclde2013_report.pdf");
    export_pdf_report(&bundle, &pdf_path).unwrap();

    let png_path = exports_dir.join("dclde2013_imageset.png");
    export_spectrogram_png(&spec13, -80.0, -10.0, ImageSetColormap::Viridis, &png_path).unwrap();

    // LTSA v4 & LTSA64 binary round-trip on real DCLDE 2013 data
    let ltsa_v4_path = exports_dir.join("dclde2013.ltsa");
    let dir_entry = LtsaDirectoryEntry {
        year: 9,
        month: 3,
        day: 28,
        hour: 0,
        minute: 0,
        second: 0,
        ticks_ms: 0,
        byte_loc: 168,
        nave: full_ltsa13.ntime as u32,
        rfile_id: 1,
        filename: "NOPP6_EST_20090328_000000_CH10.wav".into(),
    };
    let ltsa_file = LtsaFile {
        header: LtsaHeader {
            version: 4,
            dir_start_pos: 64,
            data_start_pos: 168,
            tave_sec: 5.0,
            dfreq_hz: sr13 as f32 / 256.0,
            sample_rate: sr13 as u32,
            nfft: 256,
            nrftot: 1,
            nxwav: 1,
            channel: 1,
        },
        directory: vec![dir_entry.clone()],
        data_db_i8: full_ltsa13.data_db_i8.clone(),
    };
    ltsa_file.write_v4(&ltsa_v4_path).unwrap();
    let ltsa_rt = LtsaFile::read(&ltsa_v4_path).unwrap();
    assert_eq!(ltsa_rt.data_db_i8, full_ltsa13.data_db_i8);

    let ltsa64_path = exports_dir.join("dclde2013.ltsa64");
    let ltsa64 = Ltsa64File {
        header: Ltsa64Header {
            tave_sec: 5.0,
            dfreq_hz: sr13 / 256.0,
            sample_rate: sr13 as u32,
            nfft: 256,
            nfreq: full_ltsa13.nfreq as u32,
            channel: 0,
            total_cols: full_ltsa13.ntime as u64,
        },
        directory: vec![dir_entry],
        data_db_f32: full_ltsa13.data_db_f32.clone(),
    };
    ltsa64.write(&ltsa64_path).unwrap();
    let ltsa64_rt = Ltsa64File::read(&ltsa64_path).unwrap();
    assert_eq!(ltsa64_rt.data_db_f32, full_ltsa13.data_db_f32);

    // XWAV HARP chunk round-trip on real DCLDE 2013 samples
    let xwav_path = exports_dir.join("dclde2013_roundtrip.x.wav");
    let i16_samps: Vec<i16> = samples13
        .iter()
        .take(16_000)
        .map(|&v| v.clamp(-32768.0, 32767.0) as i16)
        .collect();
    let harp_hdr = HarpHeader {
        wav_version_number: 1,
        firmware_version: "V2.02Q".into(),
        instrument_id: "HARP".into(),
        site_name: "SBNM".into(),
        experiment_name: "DCLDE13".into(),
        disk_sequence_number: 1,
        disk_serial_number: "00000001".into(),
        longitude_deg: -70.3,
        latitude_deg: 42.3,
        depth_m: 85,
        drate: Vec::new(),
        raw_files: vec![HarpRawFileEntry {
            year: 9,
            month: 3,
            day: 28,
            hour: 0,
            minute: 0,
            second: 0,
            ticks_ms: 0,
            byte_loc: 0,
            byte_length: (i16_samps.len() * 2) as u32,
            write_length: 1,
            sample_rate: sr13 as u32,
            gain: 1,
            dt: Vec::new(),
        }],
    };
    write_xwav_i16(&xwav_path, sr13 as u32, 1, &i16_samps, Some(&harp_hdr)).unwrap();
    let xwav_log = DiagnosticLog::new();
    let xwav_rt = UniversalAudioSource::open(&xwav_path, &xwav_log).unwrap();
    assert!(xwav_rt.meta.harp.is_some());

    // Journal Reproducibility Pack (.zip) export
    let prov = load_gold_standard_provenance();
    let live_cert = run_live_gold_standard_self_test();
    let repro_zip_path = exports_dir.join("dclde2013_reproducibility_pack.zip");
    export_reproducibility_pack_zip(
        &ReproPackInput {
            session_settings_json: json!({
                "nfft": 1024,
                "overlap_pct": 50.0,
                "window": "TritonHanning",
                "calibration": "646_110729_A_HARP.tf",
                "sample_rate_hz": sr13,
            })
            .to_string(),
            selections: records.clone(),
            certificate: live_cert,
            references: prov.references,
        },
        &repro_zip_path,
    )
    .unwrap();

    report.insert(
        "exports".into(),
        json!({
            "sqlite_rows": db_rows,
            "raven_roundtrip_rows": raven_roundtrip,
            "tethys_bytes": std::fs::metadata(&tethys_path).unwrap().len(),
            "audacity_bytes": std::fs::metadata(&aud_path).unwrap().len(),
            "csv_bytes": std::fs::metadata(&csv_path).unwrap().len(),
            "json_bytes": std::fs::metadata(&json_exp_path).unwrap().len(),
            "hms_csv_bytes": std::fs::metadata(&hms_csv_path).unwrap().len(),
            "xlsx_bytes": std::fs::metadata(&xlsx_path).unwrap().len(),
            "pdf_bytes": std::fs::metadata(&pdf_path).unwrap().len(),
            "png_bytes": std::fs::metadata(&png_path).unwrap().len(),
            "repro_pack_zip_bytes": std::fs::metadata(&repro_zip_path).unwrap().len(),
            "ltsa_v4_roundtrip_ok": true,
            "ltsa64_roundtrip_ok": true,
            "xwav_harp_roundtrip_ok": true,
            "sletflow_bytes": std::fs::metadata(&flow_path).unwrap().len(),
        }),
    );

    let out_json = root.join("soniclet_validation_results.json");
    std::fs::write(&out_json, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!(
        "Wrote full real-data validation results to {}",
        out_json.display()
    );
}
