use aquasonic_ai::{
    extract_builtin_acoustic_embedding, run_live_gold_standard_self_test, train_agile_classifier,
    AgileTrainConfig, OnnxSession,
};
use aquasonic_cache::{ActiveFilterSpec, PagedAudioEngine};
use aquasonic_core::{
    load_gold_standard_provenance, AcousticMedium, AquaError, CalibrationMode, DiagnosticLog,
    DiagnosticSeverity, SampleRepresentation, SelfTestCertificate, SensorCalibrationChain,
};
use aquasonic_detect::{run_bled, BledConfig};
use aquasonic_dsp::{
    compute_selection_metrics, compute_spectrogram, FilterBand, SpectrogramConfig, WindowKind,
};
use aquasonic_io::xwav::write_xwav_i16;
use aquasonic_io::{
    sniff_file, ContainerKind, LtsaDirectoryEntry, LtsaFile, LtsaHeader, UniversalAudioSource,
};
use aquasonic_store::{
    export_excel_xlsx, export_pdf_report, export_raven_tsv, export_verification_certificate_json,
    export_verification_certificate_pdf, format_references_bibtex, format_references_markdown,
    format_references_ris, import_raven_tsv, render_verification_certificate_pdf_bytes,
    AnalysisReportBundle, ProjectDatabase, ReviewStatus, SelectionRecord,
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
    let path = std::env::temp_dir().join("aquasonic_torture_truncated.wav");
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
    assert!(matches!(err, AquaError::UnsupportedFormat { .. }));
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
    assert!(matches!(res, Err(AquaError::LtsaOverflow(_))));
    assert!(!path.exists());
}

#[test]
fn torture_5_stereo_24bit_pcm_and_float32_iso18405_exact_parity() {
    let sr = 16_000u32;
    let n = 16_384usize;
    let path_24 = std::env::temp_dir().join("aquasonic_stereo_24bit.wav");
    let path_f32 = std::env::temp_dir().join("aquasonic_stereo_f32.wav");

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
    let wav_path = dir.join("aquasonic_e2e_pipeline.wav");
    let db_path = dir.join("aquasonic_e2e.sqlite");
    let raven_path = dir.join("aquasonic_e2e_raven.txt");
    let xlsx_path = dir.join("aquasonic_e2e.xlsx");
    let pdf_path = dir.join("aquasonic_e2e.pdf");
    let onnx_path = dir.join("aquasonic_e2e_model.onnx");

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
            let mut r = SelectionRecord::from_detection("E2E_SITE", &wav_path.display().to_string(), 1, ev);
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
    let path = std::env::temp_dir().join("aquasonic_from_bytes_reg.wav");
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
        "AquaSonic",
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
    assert!(bib.contains("@software{saravanan2027aquasonic"));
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
        "## AquaSonic",
        "## Standards",
        "## Papers",
        "## Datasets",
        "## Software & Crates",
    ] {
        assert!(md.contains(heading), "Missing Markdown section '{}'", heading);
    }
}

#[test]
fn gold_standard_live_self_test_all_8_checks_pass_and_certificate_pdf_valid() {
    let cert = run_live_gold_standard_self_test();
    assert_eq!(cert.aquasonic_version, "1.0.0");
    assert_eq!(cert.author, "Anbu Saravanan");
    assert_eq!(cert.orcid, "0009-0009-1770-7700");
    assert_eq!(cert.zenodo_doi, "10.5281/zenodo.25562296");
    assert_eq!(cert.total_count, 8);
    assert_eq!(cert.passed_count, 8);
    assert!(cert.all_passed, "All 8 live Gold-Standard checks must pass");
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
    let pdf_path = dir.join("aquasonic_test_verification_cert.pdf");
    let json_path = dir.join("aquasonic_test_verification_cert.json");

    export_verification_certificate_pdf(&cert, &pdf_path).unwrap();
    export_verification_certificate_json(&cert, &json_path).unwrap();

    let disk_pdf = std::fs::read(&pdf_path).unwrap();
    assert_eq!(disk_pdf, pdf_bytes);

    let json_text = std::fs::read_to_string(&json_path).unwrap();
    assert!(!json_text.trim().is_empty());
    let parsed: SelfTestCertificate = serde_json::from_str(&json_text).unwrap();
    assert!(parsed.all_passed);
    assert_eq!(parsed.passed_count, 8);
    assert_eq!(parsed.total_count, 8);
    assert_eq!(parsed.zenodo_doi, "10.5281/zenodo.25562296");

    let _ = std::fs::remove_file(&pdf_path);
    let _ = std::fs::remove_file(&json_path);
}
