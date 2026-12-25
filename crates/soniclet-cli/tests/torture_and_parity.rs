use soniclet_ai::{
    export_spec_cnn_to_onnx, extract_builtin_acoustic_embedding, extract_mel_patch_2d,
    run_live_gold_standard_self_test, train_agile_classifier, train_spec_cnn, AgileTrainConfig,
    EmbeddingItem, OnnxSession, SimilarityIndex, SpecCnnConfig,
};
use soniclet_cache::{ActiveFilterSpec, PagedAudioEngine};
use soniclet_core::{
    load_gold_standard_provenance, AcousticMedium, SonicError, CalibrationMode, DiagnosticLog,
    DiagnosticSeverity, SampleRepresentation, SelfTestCertificate, SensorCalibrationChain,
};
use soniclet_detect::{run_bled, BledConfig};
use soniclet_dsp::{
    compute_selection_metrics, compute_spectrogram, FilterBand, SpectrogramConfig, WindowKind,
};
use soniclet_io::xwav::write_xwav_i16;
use soniclet_io::{
    sniff_file, ContainerKind, LtsaDirectoryEntry, LtsaFile, LtsaHeader, UniversalAudioSource,
};
use soniclet_store::{
    build_reproducibility_pack_zip_bytes, export_excel_xlsx, export_pdf_report, export_raven_tsv,
    export_reproducibility_pack_zip, export_verification_certificate_json,
    export_verification_certificate_pdf, format_references_bibtex, format_references_markdown,
    format_references_ris, import_raven_tsv, render_verification_certificate_pdf_bytes,
    AnalysisReportBundle, ProjectDatabase, ReproPackInput, ReviewStatus, SelectionRecord,
};
use byteorder::{LittleEndian, WriteBytesExt};
use std::f64::consts::PI;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;

#[test]
fn torture_1_unicode_symbols_and_wrong_extension_always_open() {
    let path = std::env::temp_dir().join("whale call #1 (site α) [final]!!.notwav");
    let sr = 16_000u32;
    let samples: Vec<i16> = (0..16_000)
        .map(|i| (8000.0 * (2.0 * PI * 600.0 * i as f64 / sr as f64).sin()) as i16)
        .collect();
    write_xwav_i16(&path, sr, 1, &samples, None).unwrap();

    let log = DiagnosticLog::new();
    let src = UniversalAudioSource::open(&path, &log).unwrap();
    assert_eq!(src.meta.container, ContainerKind::Wav);
    assert_eq!(src.meta.total_frames, 16_000);
    assert_eq!(log.counts().0, 0, "Arbitrary filename must produce 0 errors");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn torture_2_truncated_wav_recovers_cleanly_with_explicit_console_warning() {
    let path = std::env::temp_dir().join("soniclet_torture_truncated.wav");
    {
        let mut f = File::create(&path).unwrap();
        // RIFF header claiming 100,000 bytes of PCM data, but only writing 4,000 bytes!
        f.write_all(b"RIFF").unwrap();
        f.write_u32::<LittleEndian>(100_036).unwrap();
        f.write_all(b"WAVE").unwrap();
        f.write_all(b"fmt ").unwrap();
        f.write_u32::<LittleEndian>(16).unwrap();
        f.write_u16::<LittleEndian>(1).unwrap(); // PCM
        f.write_u16::<LittleEndian>(1).unwrap(); // mono
        f.write_u32::<LittleEndian>(16_000).unwrap();
        f.write_u32::<LittleEndian>(32_000).unwrap();
        f.write_u16::<LittleEndian>(2).unwrap();
        f.write_u16::<LittleEndian>(16).unwrap();
        f.write_all(b"data").unwrap();
        f.write_u32::<LittleEndian>(100_000).unwrap(); // Lie!
        for i in 0..2_000i16 {
            f.write_i16::<LittleEndian>(i).unwrap(); // Only 4,000 bytes actually written
        }
    }

    let log = DiagnosticLog::new();
    let src = UniversalAudioSource::open(&path, &log).unwrap();
    assert_eq!(src.meta.total_frames, 2_000, "Must recover all 2,000 complete frames");

    let warnings: Vec<_> = log
        .snapshot()
        .into_iter()
        .filter(|e| e.severity == DiagnosticSeverity::Warning)
        .collect();
    assert!(
        !warnings.is_empty(),
        "Truncated WAV MUST emit a visible warning in Diagnostics Console"
    );
    assert!(warnings[0].byte_offset.is_some());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn torture_3_renamed_ltsa_wav_trap_never_misclassified() {
    // Classic Scripps trap: an LTSA file renamed with `.wav` extension!
    let path = std::env::temp_dir().join("tricky_archive.ltsa.wav");
    let ltsa = LtsaFile {
        header: LtsaHeader {
            version: 4,
            dir_start_pos: 64,
            data_start_pos: 168,
            tave_sec: 5.0,
            dfreq_hz: 100.0,
            sample_rate: 20_000,
            nfft: 200,
            nrftot: 1,
            nxwav: 1,
            channel: 1,
        },
        directory: vec![LtsaDirectoryEntry {
            year: 26,
            month: 12,
            day: 23,
            hour: 6,
            minute: 0,
            second: 0,
            ticks_ms: 0,
            byte_loc: 168,
            nave: 2,
            rfile_id: 1,
            filename: "deploy.x.wav".into(),
        }],
        data_db_i8: vec![42i8; 2 * 101],
    };
    ltsa.write_v4(&path).unwrap();

    assert_eq!(sniff_file(&path).unwrap(), ContainerKind::Ltsa);
    let log = DiagnosticLog::new();
    let err = UniversalAudioSource::open(&path, &log).err().unwrap();
    assert!(matches!(err, SonicError::UnsupportedFormat { .. }));
    assert!(err.to_string().contains("LtsaFile::read"));

    let loaded = LtsaFile::read(&path).unwrap();
    assert_eq!(loaded.data_db_i8.len(), 202);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn torture_4_ltsa_v4_overflow_guard_blocks_silent_corruption() {
    let path = std::env::temp_dir().join("should_not_write.ltsa");
    let dummy_entry = LtsaDirectoryEntry {
        year: 26,
        month: 1,
        day: 1,
        hour: 0,
        minute: 0,
        second: 0,
        ticks_ms: 0,
        byte_loc: 0,
        nave: 1,
        rfile_id: 1,
        filename: "f.wav".into(),
    };
    let ltsa = LtsaFile {
        header: LtsaHeader {
            version: 4,
            dir_start_pos: 64,
            data_start_pos: 0,
            tave_sec: 5.0,
            dfreq_hz: 100.0,
            sample_rate: 100_000,
            nfft: 1000,
            nrftot: 0,
            nxwav: 1,
            channel: 1,
        },
        directory: vec![dummy_entry; 65_536], // Exceeds Triton u16 max (65,535)!
        data_db_i8: Vec::new(),
    };
    let res = ltsa.write_v4(&path);
    assert!(matches!(res, Err(SonicError::LtsaOverflow(_))));
    assert!(!path.exists());
}

#[test]
fn torture_5_stereo_24bit_pcm_and_float32_iso18405_exact_parity() {
    let sr = 16_000u32;
    let n = 16_384usize;
    let path_24 = std::env::temp_dir().join("soniclet_stereo_24bit.wav");
    let path_f32 = std::env::temp_dir().join("soniclet_stereo_f32.wav");

    // Write 24-bit signed stereo WAV (ch0 = 500 Hz, ch1 = 2500 Hz at exact 0.25 FS)
    {
        let mut f = File::create(&path_24).unwrap();
        let data_bytes = (n * 2 * 3) as u32;
        f.write_all(b"RIFF").unwrap();
        f.write_u32::<LittleEndian>(36 + data_bytes).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_u32::<LittleEndian>(16).unwrap();
        f.write_u16::<LittleEndian>(1).unwrap(); // PCM
        f.write_u16::<LittleEndian>(2).unwrap(); // stereo
        f.write_u32::<LittleEndian>(sr).unwrap();
        f.write_u32::<LittleEndian>(sr * 6).unwrap();
        f.write_u16::<LittleEndian>(6).unwrap();
        f.write_u16::<LittleEndian>(24).unwrap();
        f.write_all(b"data").unwrap();
        f.write_u32::<LittleEndian>(data_bytes).unwrap();
        let scale = (1u32 << 23) as f64;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let s0 = (0.25 * (2.0 * PI * 500.0 * t).sin() * scale).round() as i32;
            let s1 = (0.25 * (2.0 * PI * 2500.0 * t).sin() * scale).round() as i32;
            for s in [s0, s1] {
                let b = s.to_le_bytes();
                f.write_all(&b[0..3]).unwrap();
            }
        }
    }

    // Write 32-bit IEEE Float stereo WAV of the EXACT same signal
    {
        let mut f = File::create(&path_f32).unwrap();
        let data_bytes = (n * 2 * 4) as u32;
        f.write_all(b"RIFF").unwrap();
        f.write_u32::<LittleEndian>(36 + data_bytes).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_u32::<LittleEndian>(16).unwrap();
        f.write_u16::<LittleEndian>(3).unwrap(); // IEEE Float
        f.write_u16::<LittleEndian>(2).unwrap();
        f.write_u32::<LittleEndian>(sr).unwrap();
        f.write_u32::<LittleEndian>(sr * 8).unwrap();
        f.write_u16::<LittleEndian>(8).unwrap();
        f.write_u16::<LittleEndian>(32).unwrap();
        f.write_all(b"data").unwrap();
        f.write_u32::<LittleEndian>(data_bytes).unwrap();
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let s0 = (0.25 * (2.0 * PI * 500.0 * t).sin()) as f32;
            let s1 = (0.25 * (2.0 * PI * 2500.0 * t).sin()) as f32;
            f.write_f32::<LittleEndian>(s0).unwrap();
            f.write_f32::<LittleEndian>(s1).unwrap();
        }
    }

    let log = DiagnosticLog::new();
    let src24 = UniversalAudioSource::open(&path_24, &log).unwrap();
    let src32 = UniversalAudioSource::open(&path_f32, &log).unwrap();
    assert_eq!(
        src24.meta.sample_repr,
        SampleRepresentation::RawAdcCounts { bits_per_sample: 24 }
    );
    assert_eq!(src32.meta.sample_repr, SampleRepresentation::NormalizedFullScale);

    let ch0_24 = src24.read_channel_page(0, 0, n).unwrap();
    let ch1_24 = src24.read_channel_page(1, 0, n).unwrap();
    let ch0_32 = src32.read_channel_page(0, 0, n).unwrap();

    let cal = CalibrationMode::SensorChain(SensorCalibrationChain {
        medium: AcousticMedium::Water,
        sensitivity_db_re_v_per_upa: -175.0,
        preamp_gain_db: 20.0,
        adc_v_peak: 2.5,
    });
    let cfg = SpectrogramConfig::default();
    let m0_24 = compute_selection_metrics(&ch0_24, sr as f64, &cfg, &cal, src24.meta.sample_repr).unwrap();
    let m1_24 = compute_selection_metrics(&ch1_24, sr as f64, &cfg, &cal, src24.meta.sample_repr).unwrap();
    let m0_32 = compute_selection_metrics(&ch0_32, sr as f64, &cfg, &cal, src32.meta.sample_repr).unwrap();

    assert!((m0_24.spl_rms_db - m0_32.spl_rms_db).abs() < 1e-4);
    assert!((m0_24.peak_freq_hz - 500.0).abs() < 20.0);
    assert!((m1_24.peak_freq_hz - 2500.0).abs() < 20.0);

    let _ = std::fs::remove_file(&path_24);
    let _ = std::fs::remove_file(&path_f32);
}

#[test]
fn torture_6_full_10_crate_end_to_end_scientific_and_ai_pipeline() {
    let dir = std::env::temp_dir();
    let wav_path = dir.join("soniclet_e2e_pipeline.wav");
    let db_path = dir.join("soniclet_e2e.sqlite");
    let raven_path = dir.join("soniclet_e2e_raven.txt");
    let xlsx_path = dir.join("soniclet_e2e.xlsx");
    let pdf_path = dir.join("soniclet_e2e.pdf");
    let onnx_path = dir.join("soniclet_e2e_model.onnx");

    let sr = 16_000u32;
    let dur_s = 6usize;
    let mut raw = vec![0i16; sr as usize * dur_s];
    let mut rng: u64 = 777;
    for (i, slot) in raw.iter_mut().enumerate() {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 40.0;
        let t = i as f64 / sr as f64;
        // Inject 2 low-freq whale calls (500 Hz) & 2 high-freq dolphin whistles (4500 Hz)
        let sig = if (0.5..=1.1).contains(&t) || (2.0..=2.6).contains(&t) {
            4000.0 * (2.0 * PI * 500.0 * t).sin()
        } else if (3.5..=4.1).contains(&t) || (4.8..=5.4).contains(&t) {
            4000.0 * (2.0 * PI * 4500.0 * t).sin()
        } else {
            0.0
        };
        *slot = (noise + sig).round() as i16;
    }
    write_xwav_i16(&wav_path, sr, 1, &raw, None).unwrap();

    // 1. Open -> Paged Halo Filter -> Spectrogram -> BLED
    let log = DiagnosticLog::new();
    let src = Arc::new(UniversalAudioSource::open(&wav_path, &log).unwrap());
    let pager = PagedAudioEngine::with_default_budgets(src.clone());
    let filtered = pager
        .read_filtered_window(
            0,
            0,
            sr as usize * dur_s,
            Some(ActiveFilterSpec::ZeroPhaseFir {
                band: FilterBand::Highpass { cutoff_hz: 150.0 },
                order: 64,
            }),
        )
        .unwrap();

    let spec = compute_spectrogram(
        &filtered,
        sr as f64,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        src.meta.sample_repr,
    )
    .unwrap();

    let low_hits = run_bled(
        &spec,
        &BledConfig {
            low_freq_hz: 300.0,
            high_freq_hz: 800.0,
            snr_threshold_db: 10.0,
            background_window_sec: 4.0,
            label: "Whale".into(),
            ..Default::default()
        },
    );
    let high_hits = run_bled(
        &spec,
        &BledConfig {
            low_freq_hz: 4000.0,
            high_freq_hz: 5000.0,
            snr_threshold_db: 10.0,
            background_window_sec: 4.0,
            label: "Whistle".into(),
            ..Default::default()
        },
    );
    assert_eq!(low_hits.len(), 2);
    assert_eq!(high_hits.len(), 2);

    // 2. Store in SQLite -> Raven TSV round-trip -> Excel & PDF reports
    let mut records: Vec<SelectionRecord> = low_hits
        .iter()
        .chain(high_hits.iter())
        .map(|ev| {
            let mut r = SelectionRecord::from_detection("E2E_SITE", wav_path.display().to_string(), 1, ev);
            r.review_status = ReviewStatus::Confirmed;
            r
        })
        .collect();

    let _ = std::fs::remove_file(&db_path);
    let mut db = ProjectDatabase::open(&db_path).unwrap();
    db.insert_batch(&records).unwrap();
    records = db.query_all().unwrap();

    export_raven_tsv(&records, &raven_path).unwrap();
    let reimported = import_raven_tsv(&raven_path, "E2E_SITE", "e2e.wav").unwrap();
    assert_eq!(reimported.len(), 4);

    let bundle = AnalysisReportBundle {
        title: "E2E Verification".into(),
        source_file: wav_path.display().to_string(),
        container_name: "WAV".into(),
        sample_rate: sr,
        num_channels: 1,
        duration_sec: dur_s as f64,
        is_lossy: false,
        unit_label: "dB re counts²/Hz".into(),
        overall_metrics: None,
        eco_indices: None,
        decidecades: Vec::new(),
        selections: records.clone(),
    };
    export_excel_xlsx(&bundle, &xlsx_path).unwrap();
    export_pdf_report(&bundle, &pdf_path).unwrap();

    // 3. Train Agile AI directly on detected clips -> Export ONNX -> Reload & Run via tract-onnx!
    let mut x = Vec::new();
    let mut y = Vec::new();
    for r in &records {
        let s0 = (r.begin_time_sec * sr as f64).round() as u64;
        let len = ((r.end_time_sec - r.begin_time_sec) * sr as f64).round() as usize;
        let clip = pager.read_cached_window(0, s0, len).unwrap();
        x.push(extract_builtin_acoustic_embedding(&clip, sr as f64));
        y.push(if r.label == "Whale" { 0 } else { 1 });
    }
    let trained = train_agile_classifier(
        &x,
        &y,
        &x,
        &y,
        vec!["Whale".into(), "Whistle".into()],
        &AgileTrainConfig {
            hidden_dim: 16,
            epochs: 50,
            learning_rate: 0.02,
            mixup_alpha: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(trained.val_report.accuracy >= 0.99);

    trained.model.save_onnx(&onnx_path).unwrap();
    let sess = OnnxSession::load(&onnx_path, Some(&[1, x[0].len()])).unwrap();
    let probs = sess.run_f32(&[1, x[0].len()], &x[0]).unwrap();
    assert!(probs[y[0]] > 0.8);

    for p in [wav_path, db_path, raven_path, xlsx_path, pdf_path, onnx_path] {
        let _ = std::fs::remove_file(p);
    }
}


#[test]
fn regression_from_bytes_matches_disk_reader_and_emits_lossy_warning() {
    let path = std::env::temp_dir().join("soniclet_from_bytes_reg.wav");
    let sr = 16_000u32;
    let samples: Vec<i16> = (0..8_000)
        .map(|i| (10_000.0 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin()) as i16)
        .collect();
    write_xwav_i16(&path, sr, 1, &samples, None).unwrap();

    let raw_bytes = std::fs::read(&path).unwrap();
    let log_disk = DiagnosticLog::new();
    let log_mem = DiagnosticLog::new();
    let src_disk = UniversalAudioSource::open(&path, &log_disk).unwrap();
    let src_mem = UniversalAudioSource::from_bytes("memory_clip.wav", raw_bytes, &log_mem).unwrap();

    assert_eq!(src_disk.meta.sample_rate, src_mem.meta.sample_rate);
    assert_eq!(src_disk.meta.total_frames, src_mem.meta.total_frames);
    let a = src_disk.read_channel_page(0, 0, 1024).unwrap();
    let b = src_mem.read_channel_page(0, 0, 1024).unwrap();
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-6, "from_bytes PCM differed from disk reader by {}", max_diff);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn gold_standard_provenance_registry_is_complete_and_valid() {
    use std::collections::HashSet;

    let prov = load_gold_standard_provenance();
    assert_eq!(prov.version, "1.0.0");
    assert_eq!(prov.release_year, 2027);
    assert_eq!(prov.author, "Anbu Saravanan");
    assert_eq!(prov.orcid, "0009-0009-1770-7700");
    assert_eq!(prov.zenodo_doi, "10.5281/zenodo.25562296");

    assert!(
        prov.pillars.len() >= 5,
        "Expected >= 5 metrology pillars, got {}",
        prov.pillars.len()
    );
    assert!(
        prov.datasets.len() >= 10,
        "Expected >= 10 benchmark datasets, got {}",
        prov.datasets.len()
    );
    assert!(
        prov.methodology.len() >= 5,
        "Expected >= 5 methodology steps, got {}",
        prov.methodology.len()
    );
    assert!(
        prov.validation_results.len() >= 15,
        "Expected >= 15 validation metrics, got {}",
        prov.validation_results.len()
    );
    assert!(
        prov.references.len() >= 40,
        "Expected >= 40 references, got {}",
        prov.references.len()
    );

    let categories: HashSet<&str> = prov.references.iter().map(|r| r.category.as_str()).collect();
    for expected in [
        "Soniclet",
        "Standards",
        "Papers",
        "Datasets",
        "Software & Crates",
    ] {
        assert!(
            categories.contains(expected),
            "Missing reference category '{}'",
            expected
        );
    }

    let bib = format_references_bibtex(&prov.references);
    assert!(bib.contains("@software{saravanan2027soniclet"));
    assert!(bib.contains("10.5281/zenodo.25562296"));
    assert!(bib.contains("@techreport{iso18405_2017"));

    let ris = format_references_ris(&prov.references);
    assert!(ris.contains("TY  - COMP"));
    assert!(ris.contains("TY  - STD"));
    assert!(ris.contains("TY  - JOUR"));
    assert!(ris.contains("TY  - DATA"));
    assert!(ris.contains("DO  - 10.5281/zenodo.25562296"));
    assert!(ris.contains("ER  - "));

    let md = format_references_markdown(&prov.references);
    assert!(md.contains("Anbu Saravanan"));
    assert!(md.contains("0009-0009-1770-7700"));
    assert!(md.contains("10.5281/zenodo.25562296"));
    for heading in [
        "## Soniclet",
        "## Standards",
        "## Papers",
        "## Datasets",
        "## Software & Crates",
    ] {
        assert!(md.contains(heading), "Missing Markdown section '{}'", heading);
    }
}

#[test]
fn gold_standard_live_self_test_all_10_checks_pass_and_certificate_pdf_valid() {
    let cert = run_live_gold_standard_self_test();
    assert_eq!(cert.soniclet_version, "1.0.0");
    assert_eq!(cert.author, "Anbu Saravanan");
    assert_eq!(cert.orcid, "0009-0009-1770-7700");
    assert_eq!(cert.zenodo_doi, "10.5281/zenodo.25562296");
    assert_eq!(cert.total_count, 10);
    assert_eq!(cert.passed_count, 10);
    assert!(cert.all_passed, "All 10 live Gold-Standard checks must pass");
    for c in &cert.checks {
        assert!(
            c.passed,
            "Self-test check #{} '{}' failed: measured={}, threshold={}, detail={}",
            c.id, c.name, c.measured, c.threshold, c.detail
        );
    }

    let pdf_bytes = render_verification_certificate_pdf_bytes(&cert);
    assert!(
        pdf_bytes.starts_with(b"%PDF-1.4"),
        "PDF certificate must start with %PDF-1.4 header"
    );
    assert!(
        pdf_bytes.ends_with(b"%%EOF\n"),
        "PDF certificate must end with %%EOF trailer"
    );
    let pdf_text = String::from_utf8_lossy(&pdf_bytes);
    assert!(pdf_text.contains("VERIFIED PASS"));
    assert!(pdf_text.contains("10.5281/zenodo.25562296"));

    let dir = std::env::temp_dir();
    let pdf_path = dir.join("soniclet_test_verification_cert.pdf");
    let json_path = dir.join("soniclet_test_verification_cert.json");

    export_verification_certificate_pdf(&cert, &pdf_path).unwrap();
    export_verification_certificate_json(&cert, &json_path).unwrap();

    let disk_pdf = std::fs::read(&pdf_path).unwrap();
    assert_eq!(disk_pdf, pdf_bytes);

    let json_text = std::fs::read_to_string(&json_path).unwrap();
    assert!(!json_text.trim().is_empty());
    let parsed: SelfTestCertificate = serde_json::from_str(&json_text).unwrap();
    assert!(parsed.all_passed);
    assert_eq!(parsed.passed_count, 10);
    assert_eq!(parsed.total_count, 10);
    assert_eq!(parsed.zenodo_doi, "10.5281/zenodo.25562296");

    let _ = std::fs::remove_file(&pdf_path);
    let _ = std::fs::remove_file(&json_path);
}

#[test]
fn regression_minibatch_agile_cnn_and_heldout_similarity_parity() {
    let fs = 32_000.0;
    let n_samps = 4096usize;
    let labels = vec![
        "LowBand_Whale".to_string(),
        "MidBand_Bird".to_string(),
        "HighBand_Dolphin".to_string(),
    ];

    let synth = |base_hz: f64, phase: f64, seed: u64| -> Vec<f64> {
        let mut s = seed.wrapping_add(1);
        (0..n_samps)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (((s >> 40) as f64) / ((1u32 << 24) as f64) - 0.5) * 0.08;
                let t = i as f64 / fs;
                (2.0 * PI * base_hz * t + phase).sin()
                    + 0.35 * (2.0 * PI * (base_hz * 1.18) * t + phase * 0.5).sin()
                    + noise
            })
            .collect()
    };

    let mut train_embs = Vec::new();
    let mut train_patches = Vec::new();
    let mut train_y = Vec::new();
    let mut val_embs = Vec::new();
    let mut val_patches = Vec::new();
    let mut val_y = Vec::new();
    let mut sim_index = SimilarityIndex::new();

    let class_freqs = [650.0, 3_600.0, 10_500.0];
    for (cls, &f0) in class_freqs.iter().enumerate() {
        for k in 0..18usize {
            let freq = f0 + (k as f64 - 9.0) * (f0 * 0.012);
            let sig = synth(freq, k as f64 * 0.37, (cls as u64) * 1000 + k as u64);
            let emb = extract_builtin_acoustic_embedding(&sig, fs);
            let patch = extract_mel_patch_2d(&sig, fs, 256, 16, 80.0, 15_000.0, 16);
            if k < 12 {
                sim_index.add(EmbeddingItem {
                    id: 0,
                    label: labels[cls].clone(),
                    source_file: format!("synth_{cls}_{k}.wav"),
                    start_sec: 0.0,
                    end_sec: n_samps as f64 / fs,
                    low_freq_hz: 80.0,
                    high_freq_hz: 15_000.0,
                    vector: emb.clone(),
                });
                train_embs.push(emb);
                train_patches.push(patch);
                train_y.push(cls);
            } else {
                val_embs.push(emb);
                val_patches.push(patch);
                val_y.push(cls);
            }
        }
    }

    // 1. Shuffled Mini-Batch Agile MLP convergence + ONNX round-trip
    let agile_out = train_agile_classifier(
        &train_embs,
        &train_y,
        &val_embs,
        &val_y,
        labels.clone(),
        &AgileTrainConfig {
            hidden_dim: 32,
            epochs: 60,
            batch_size: 16,
            learning_rate: 0.015,
            mixup_alpha: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        agile_out.val_report.accuracy >= 0.95,
        "Mini-batch Agile MLP val accuracy too low: {}",
        agile_out.val_report.accuracy
    );

    let agile_onnx = std::env::temp_dir().join("soniclet_reg_minibatch_agile.onnx");
    agile_out.model.save_onnx(&agile_onnx).unwrap();
    let agile_sess = OnnxSession::load(&agile_onnx, Some(&[1, val_embs[0].len()])).unwrap();
    let agile_native = agile_out.model.predict_probs(&val_embs[0]);
    let agile_tract = agile_sess
        .run_f32(&[1, val_embs[0].len()], &val_embs[0])
        .unwrap();
    for (a, b) in agile_native.iter().zip(agile_tract.iter()) {
        assert!((a - b).abs() < 1e-4, "Agile ONNX diff: {} vs {}", a, b);
    }

    // 2. Shuffled Mini-Batch Class-Weighted 2D SpecCNN convergence + ONNX round-trip
    let cnn_out = train_spec_cnn(
        &train_patches,
        &train_y,
        &val_patches,
        &val_y,
        labels.clone(),
        &SpecCnnConfig {
            in_height: 16,
            in_width: 16,
            c1: 4,
            c2: 8,
            epochs: 25,
            batch_size: 16,
            learning_rate: 0.012,
            spec_augment: false,
            noise_std: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        cnn_out.val_report.accuracy >= 0.95,
        "Mini-batch SpecCNN val accuracy too low: {}",
        cnn_out.val_report.accuracy
    );

    let cnn_onnx = std::env::temp_dir().join("soniclet_reg_minibatch_cnn.onnx");
    export_spec_cnn_to_onnx(&cnn_out.model, &cnn_onnx).unwrap();
    let cnn_sess = OnnxSession::load(&cnn_onnx, Some(&[1, 1, 16, 16])).unwrap();
    let cnn_native = cnn_out.model.predict_probs(&val_patches[0]);
    let cnn_tract = cnn_sess
        .run_f32(&[1, 1, 16, 16], &val_patches[0])
        .unwrap();
    for (a, b) in cnn_native.iter().zip(cnn_tract.iter()) {
        assert!((a - b).abs() < 1e-4, "CNN ONNX diff: {} vs {}", a, b);
    }

    // 3. Strictly Held-Out Similarity Search (Index = train_embs ONLY, Query = unseen val_embs)
    let mut top1_ok = 0usize;
    let mut cos_sum = 0.0f64;
    for (i, q) in val_embs.iter().enumerate() {
        let hits = sim_index.search_top_k(q, 5);
        assert!(!hits.is_empty());
        assert!(
            hits[0].cosine_similarity < 0.99999,
            "Held-out query must not self-match (cos = {})",
            hits[0].cosine_similarity
        );
        cos_sum += hits[0].cosine_similarity as f64;
        if hits[0].item.label == labels[val_y[i]] {
            top1_ok += 1;
        }
    }
    let top1_acc = top1_ok as f64 / val_embs.len() as f64;
    let mean_cos = cos_sum / val_embs.len() as f64;
    assert!(top1_acc >= 0.95, "Held-out Top-1 acc too low: {}", top1_acc);
    assert!(mean_cos < 1.0, "Mean held-out cos must be < 1.0: {}", mean_cos);

    let _ = std::fs::remove_file(&agile_onnx);
    let _ = std::fs::remove_file(&cnn_onnx);
}

#[test]
fn regression_reproducibility_pack_zip_valid_headers_and_all_seven_files() {
    let prov = load_gold_standard_provenance();
    let cert = run_live_gold_standard_self_test();
    let input = ReproPackInput {
        session_settings_json: r#"{"nfft":1024,"overlap_pct":50.0,"window":"TritonHanning"}"#
            .to_string(),
        selections: vec![SelectionRecord {
            id: 1,
            deployment_id: "SBNMS_TEST".into(),
            source_file: "NOPP6_EST_20090328_000000_CH10.wav".into(),
            channel: 1,
            begin_time_sec: 12.5,
            end_time_sec: 13.8,
            low_freq_hz: 80.0,
            high_freq_hz: 240.0,
            label: "Eubalaena glacialis".into(),
            confidence: 0.96,
            detector_source: "BLED".into(),
            review_status: ReviewStatus::Confirmed,
            spl_rms_db: Some(112.4),
            peak_freq_hz: Some(145.0),
            notes: "Verified upcall".into(),
            created_utc: chrono::Utc::now(),
        }],
        certificate: cert,
        references: prov.references,
    };

    let bytes = build_reproducibility_pack_zip_bytes(&input).unwrap();
    assert!(
        bytes.starts_with(b"PK\x03\x04"),
        "ZIP must start with PK\\x03\\x04 Local File Header magic"
    );
    assert!(
        bytes.windows(4).any(|w| w == b"PK\x01\x02"),
        "ZIP must contain PK\\x01\\x02 Central Directory Header"
    );
    assert!(
        bytes.windows(4).any(|w| w == b"PK\x05\x06"),
        "ZIP must contain PK\\x05\\x06 End of Central Directory record"
    );

    let text = String::from_utf8_lossy(&bytes);
    for fname in [
        "selections_raven.txt",
        "selections.csv",
        "session_settings.json",
        "verification_certificate.pdf",
        "verification_certificate.json",
        "REFERENCES.bib",
        "README_REPRODUCIBILITY.txt",
    ] {
        assert!(text.contains(fname), "ZIP missing required file '{}'", fname);
    }

    let zip_path = std::env::temp_dir().join("soniclet_test_repro_pack.zip");
    export_reproducibility_pack_zip(&input, &zip_path).unwrap();
    assert_eq!(std::fs::read(&zip_path).unwrap(), bytes);
    let _ = std::fs::remove_file(&zip_path);
}

#[test]
fn regression_soundtrap_12digit_filename_utc_parsing() {
    let path = std::env::temp_dir().join("9775.260410180001.wav");
    let sr = 48_000u32;
    let samples: Vec<i16> = (0..4_800).map(|i| (i % 128) as i16).collect();
    write_xwav_i16(&path, sr, 1, &samples, None).unwrap();

    let log = DiagnosticLog::new();
    let src = UniversalAudioSource::open(&path, &log).unwrap();
    let utc = src
        .meta
        .start_utc
        .expect("SoundTrap 12-digit YYMMDDHHMMSS filename must parse UTC");
    assert_eq!(utc.to_rfc3339(), "2026-04-10T18:00:01+00:00");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn regression_median_welch_unbiased_and_shrimp_spike_immune() {
    use soniclet_dsp::{compute_welch_psd_with_mode, WelchAveraging};

    let fs = 48_000.0;
    let nfft = 512usize;
    let n_seg = 300usize;
    let n = n_seg * nfft;
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut clean = Vec::with_capacity(n);
    while clean.len() < n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        clean.push(r * theta.cos());
        if clean.len() < n {
            clean.push(r * theta.sin());
        }
    }
    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 0.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let cal = CalibrationMode::Uncalibrated;
    let repr = SampleRepresentation::NormalizedFullScale;

    let mean_clean =
        compute_welch_psd_with_mode(&clean, fs, &cfg, &cal, repr, WelchAveraging::Mean).unwrap();
    let med_clean =
        compute_welch_psd_with_mode(&clean, fs, &cfg, &cal, repr, WelchAveraging::RobustMedian)
            .unwrap();
    let interior = 2..(mean_clean.psd_db.len() - 2);
    let diff = interior
        .clone()
        .map(|k| (med_clean.psd_db[k] - mean_clean.psd_db[k]).abs())
        .sum::<f64>()
        / interior.len() as f64;
    assert!(diff < 0.5, "Median-Welch Gaussian diff = {:.3} dB", diff);

    let mut spiked = clean.clone();
    for seg in (0..n_seg).step_by(10) {
        let c = seg * nfft + nfft / 2;
        for d in -4isize..=4 {
            spiked[(c as isize + d) as usize] += 400.0 * if d % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mean_spiked =
        compute_welch_psd_with_mode(&spiked, fs, &cfg, &cal, repr, WelchAveraging::Mean).unwrap();
    let med_spiked =
        compute_welch_psd_with_mode(&spiked, fs, &cfg, &cal, repr, WelchAveraging::RobustMedian)
            .unwrap();
    let mean_bias = interior
        .clone()
        .map(|k| mean_spiked.psd_db[k] - mean_clean.psd_db[k])
        .sum::<f64>()
        / interior.len() as f64;
    let med_bias = interior
        .clone()
        .map(|k| (med_spiked.psd_db[k] - mean_clean.psd_db[k]).abs())
        .sum::<f64>()
        / interior.len() as f64;
    assert!(med_bias < 1.5, "Median bias = {:.3} dB", med_bias);
    assert!(mean_bias > 15.0, "Mean bias = {:.2} dB", mean_bias);
}

#[test]
fn regression_cavitation_lf_anchor_preserves_nbhf_and_reef_ecology() {
    use soniclet_detect::{
        compute_reef_snap_ecology, detect_and_mask_impulses, reef_ecology_to_csv, VetoConfig,
    };

    let fs = 300_000.0_f64;
    let n = 300_000;
    let mut rng: u64 = 555_1212;
    let mut sig: Vec<f64> = (0..n)
        .map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.02
        })
        .collect();

    // 16 broadband shrimp snaps with 2-10 kHz LF anchor + 250 us precursor
    let pre_shift = (250e-6 * fs).round() as isize;
    for k in 0..16usize {
        let c = 8_000 + k * 17_000;
        let pc = (c as isize - pre_shift) as usize;
        for d in -20isize..=20 {
            let t = d as f64 / fs;
            let env = (-0.5 * (t / 25e-6).powi(2)).exp();
            sig[(pc as isize + d) as usize] += 1.5 * env * (2.0 * PI * 6_000.0 * t).cos();
        }
        for d in -40isize..=40 {
            let t = d as f64 / fs;
            let env = (-0.5 * (t / 30e-6).powi(2)).exp();
            sig[(c as isize + d) as usize] += 6.0 * env * (2.0 * PI * 5_500.0 * t).cos()
                + 2.5 * env * (2.0 * PI * 90_000.0 * t).cos();
        }
    }
    // 8 narrowband 130 kHz NBHF porpoise clicks
    let mut nbhf_centers = Vec::new();
    for k in 0..8usize {
        let c = 16_000 + k * 34_000;
        nbhf_centers.push(c);
        for d in -60isize..=60 {
            let t = d as f64 / fs;
            let env = (-0.5 * (t / 45e-6).powi(2)).exp();
            sig[(c as isize + d) as usize] += 5.0 * env * (2.0 * PI * 130_000.0 * t).cos();
        }
    }

    let res = detect_and_mask_impulses(&sig, fs, &VetoConfig::default());
    assert!(res.impulses_blanked >= 14, "blanked={}", res.impulses_blanked);
    assert!(res.precursor_doublets_detected >= 12);
    assert!(res.excess_kurtosis_2_20khz > 5.0);

    let preserved = nbhf_centers
        .iter()
        .filter(|&&c| {
            let p0 = sig[c - 40..=c + 40].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let p1 = res.cleaned_samples[c - 40..=c + 40]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            p1 >= 0.90 * p0
        })
        .count();
    assert!(preserved >= 7, "NBHF preserved={}/8", preserved);

    let eco = compute_reef_snap_ecology(&sig, fs, Some(18.5), 0.5, &VetoConfig::default());
    assert!(eco.mean_snaps_per_min > 500.0);
    assert!(eco.excess_kurtosis_2_20khz > 5.0);
    let csv = reef_ecology_to_csv(&eco);
    assert!(csv.contains("timestamp_sec,snaps_per_min"));
}
