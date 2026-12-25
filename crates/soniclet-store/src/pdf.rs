use crate::error::{StoreError, StoreResult};
use crate::exporters::{validate_bundle, AnalysisReportBundle};
use chrono::Utc;
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// Pure-Rust, zero-external-font PDF 1.4 Scientific Report Generator.
/// Opens cleanly on Windows, macOS, and Linux with zero `.ttf` font-path breakage!
pub fn export_pdf_report(bundle: &AnalysisReportBundle, path: &Path) -> StoreResult<()> {
    // Non-finite metrics would emit literal "NaN" operators into the
    // content stream and corrupt the PDF; reject them up front.
    validate_bundle(bundle)?;
    let mut pages_content: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut y: f64;

    // Page 1: Header Banner + Metadata + Calibration Integrity + ISO Metrics + Ecoacoustic Indices
    // Deep Navy Header Banner (612 x 792 pt US Letter)
    cur.push_str("0.07 0.16 0.29 rg 0 725 612 67 re f\n");
    push_text(
        &mut cur,
        "F2",
        18.0,
        42.0,
        756.0,
        "1 1 1 rg",
        "Soniclet v1.0.0 — Scientific Acoustics Report (DOI: 10.5281/zenodo.25562296)",
    );
    push_text(
        &mut cur,
        "F1",
        9.5,
        42.0,
        738.0,
        "0.78 0.88 0.98 rg",
        &format!(
            "Generated {} UTC | {}",
            Utc::now().format("%Y-%m-%d %H:%M:%S"),
            truncate_ascii(&bundle.title, 72)
        ),
    );
    y = 702.0;

    // Calibration Integrity Banner if Lossy
    if bundle.is_lossy {
        cur.push_str("0.98 0.90 0.85 rg 42 668 528 24 re f\n");
        cur.push_str("0.75 0.18 0.10 RG 1 w 42 668 528 24 re S\n");
        push_text(
            &mut cur,
            "F2",
            9.0,
            50.0,
            677.0,
            "0.72 0.12 0.08 rg",
            "CALIBRATION WARNING: Lossy audio codec detected. Levels are relative dB re FS only (do not cite as ISO 18405 SPL).",
        );
        y = 650.0;
    }

    // Recording Metadata Section
    push_text(
        &mut cur,
        "F2",
        12.0,
        42.0,
        y,
        "0.07 0.16 0.29 rg",
        "1. Recording Metadata",
    );
    y -= 6.0;
    cur.push_str(&format!(
        "0.8 0.84 0.90 RG 0.8 w 42 {:.1} m 570 {:.1} l S\n",
        y, y
    ));
    y -= 16.0;

    let meta_rows = [
        ("Source File:", &truncate_ascii(&bundle.source_file, 78)),
        ("Container:", &truncate_ascii(&bundle.container_name, 78)),
        ("Sample Rate:", &format!("{} Hz", bundle.sample_rate)),
        ("Channels:", &format!("{}", bundle.num_channels)),
        ("Duration:", &format!("{:.3} s", bundle.duration_sec)),
        ("Acoustic Units:", &truncate_ascii(&bundle.unit_label, 78)),
    ];
    for (k, v) in meta_rows {
        push_text(&mut cur, "F2", 9.5, 46.0, y, "0.15 0.15 0.15 rg", k);
        push_text(&mut cur, "F1", 9.5, 165.0, y, "0.20 0.20 0.20 rg", v);
        y -= 14.0;
    }

    // ISO 18405 Acoustic Metrics Section
    if let Some(m) = &bundle.overall_metrics {
        y -= 10.0;
        push_text(
            &mut cur,
            "F2",
            12.0,
            42.0,
            y,
            "0.07 0.16 0.29 rg",
            "2. ISO 18405 / Broadband Acoustic Metrics",
        );
        y -= 6.0;
        cur.push_str(&format!(
            "0.8 0.84 0.90 RG 0.8 w 42 {:.1} m 570 {:.1} l S\n",
            y, y
        ));
        y -= 16.0;

        let metric_rows = [
            (
                "SPL RMS:",
                format!("{:.2} dB", m.spl_rms_db),
                "Peak Frequency:",
                format!("{:.1} Hz", m.peak_freq_hz),
            ),
            (
                "SPL Peak (0-pk):",
                format!("{:.2} dB", m.spl_peak_db),
                "Center Frequency:",
                format!("{:.1} Hz", m.center_freq_hz),
            ),
            (
                "SPL Peak-to-Peak:",
                format!("{:.2} dB", m.spl_pk_pk_db),
                "90% Energy BW:",
                format!("{:.1} Hz", m.bw_90_hz),
            ),
            (
                "SEL (1 s ref):",
                format!("{:.2} dB", m.sel_db),
                "Spectral Centroid:",
                format!("{:.1} Hz", m.spectral_centroid_hz),
            ),
            (
                "Crest Factor:",
                format!("{:.2} dB", m.crest_factor_db),
                "Spectral Entropy:",
                format!("{:.3} bits", m.spectral_entropy_bits),
            ),
        ];
        for (k1, v1, k2, v2) in metric_rows {
            push_text(&mut cur, "F2", 9.5, 46.0, y, "0.15 0.15 0.15 rg", k1);
            push_text(&mut cur, "F1", 9.5, 150.0, y, "0.15 0.15 0.15 rg", &v1);
            push_text(&mut cur, "F2", 9.5, 310.0, y, "0.15 0.15 0.15 rg", k2);
            push_text(&mut cur, "F1", 9.5, 435.0, y, "0.15 0.15 0.15 rg", &v2);
            y -= 14.0;
        }
    }

    // Ecoacoustic Biodiversity Indices with inline vector bars
    if let Some(eco) = &bundle.eco_indices {
        y -= 10.0;
        push_text(
            &mut cur,
            "F2",
            12.0,
            42.0,
            y,
            "0.07 0.16 0.29 rg",
            "3. Ecoacoustic Biodiversity Indices",
        );
        y -= 6.0;
        cur.push_str(&format!(
            "0.8 0.84 0.90 RG 0.8 w 42 {:.1} m 570 {:.1} l S\n",
            y, y
        ));
        y -= 16.0;

        let eco_rows = [
            (
                "ACI (Complexity)",
                eco.aci,
                (eco.aci / 500.0).clamp(0.0, 1.0),
            ),
            (
                "ADI (Diversity H')",
                eco.adi,
                (eco.adi / 3.0).clamp(0.0, 1.0),
            ),
            ("AEI (Evenness Gini)", eco.aei, eco.aei.clamp(0.0, 1.0)),
            ("BI (Bioacoustic)", eco.bi, (eco.bi / 50.0).clamp(0.0, 1.0)),
            (
                "NDSI (-1..+1)",
                eco.ndsi,
                ((eco.ndsi + 1.0) * 0.5).clamp(0.0, 1.0),
            ),
        ];
        for (name, val, norm) in eco_rows {
            push_text(&mut cur, "F2", 9.5, 46.0, y, "0.15 0.15 0.15 rg", name);
            push_text(
                &mut cur,
                "F1",
                9.5,
                190.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{:.4}", val),
            );
            // Vector bar track + filled bar
            cur.push_str(&format!(
                "0.91 0.93 0.96 rg 280 {:.1} 260 8 re f\n",
                y - 1.0
            ));
            cur.push_str(&format!(
                "0.12 0.45 0.72 rg 280 {:.1} {:.1} 8 re f\n",
                y - 1.0,
                (norm * 260.0).max(2.0)
            ));
            y -= 16.0;
        }
    }

    // Selections / Detections Table (paginates automatically!)
    if !bundle.selections.is_empty() {
        y -= 12.0;
        if y < 140.0 {
            pages_content.push(cur);
            cur = String::new();
            y = 750.0;
        }
        push_text(
            &mut cur,
            "F2",
            12.0,
            42.0,
            y,
            "0.07 0.16 0.29 rg",
            &format!(
                "4. Detections & Selections ({} total)",
                bundle.selections.len()
            ),
        );
        y -= 16.0;

        let draw_table_header = |buf: &mut String, yy: f64| {
            buf.push_str(&format!(
                "0.90 0.93 0.97 rg 42 {:.1} 528 14 re f\n",
                yy - 3.0
            ));
            push_text(buf, "F2", 8.5, 46.0, yy, "0.07 0.16 0.29 rg", "#");
            push_text(buf, "F2", 8.5, 72.0, yy, "0.07 0.16 0.29 rg", "Begin (s)");
            push_text(buf, "F2", 8.5, 134.0, yy, "0.07 0.16 0.29 rg", "End (s)");
            push_text(buf, "F2", 8.5, 196.0, yy, "0.07 0.16 0.29 rg", "Band (Hz)");
            push_text(buf, "F2", 8.5, 290.0, yy, "0.07 0.16 0.29 rg", "Label");
            push_text(buf, "F2", 8.5, 405.0, yy, "0.07 0.16 0.29 rg", "Conf");
            push_text(buf, "F2", 8.5, 455.0, yy, "0.07 0.16 0.29 rg", "Detector");
        };
        draw_table_header(&mut cur, y);
        y -= 15.0;

        for (i, r) in bundle.selections.iter().enumerate() {
            if y < 56.0 {
                pages_content.push(cur);
                cur = String::new();
                y = 750.0;
                draw_table_header(&mut cur, y);
                y -= 15.0;
            }
            push_text(
                &mut cur,
                "F1",
                8.5,
                46.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{}", i + 1),
            );
            push_text(
                &mut cur,
                "F1",
                8.5,
                72.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{:.3}", r.begin_time_sec),
            );
            push_text(
                &mut cur,
                "F1",
                8.5,
                134.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{:.3}", r.end_time_sec),
            );
            push_text(
                &mut cur,
                "F1",
                8.5,
                196.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{:.0}-{:.0}", r.low_freq_hz, r.high_freq_hz),
            );
            let lbl = truncate_ascii(&r.label, 20);
            push_text(&mut cur, "F1", 8.5, 290.0, y, "0.15 0.15 0.15 rg", &lbl);
            push_text(
                &mut cur,
                "F1",
                8.5,
                405.0,
                y,
                "0.15 0.15 0.15 rg",
                &format!("{:.2}", r.confidence),
            );
            let det = truncate_ascii(&r.detector_source, 18);
            push_text(&mut cur, "F1", 8.5, 455.0, y, "0.15 0.15 0.15 rg", &det);
            y -= 12.5;
        }
    }

    pages_content.push(cur);

    // Assemble valid PDF 1.4 binary with Helvetica (F1) & Helvetica-Bold (F2) standard Type1 fonts
    let mut pdf_bytes: Vec<u8> = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    pdf_bytes.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let num_pages = pages_content.len();
    // Object IDs:
    // 1 = Catalog, 2 = Pages, 3 = Font Helvetica, 4 = Font Helvetica-Bold
    // For each page i: (5 + 2*i) = Page object, (6 + 2*i) = Content stream object
    let mut add_obj = |id: usize, body: &[u8]| {
        if offsets.len() <= id {
            offsets.resize(id + 1, 0);
        }
        offsets[id] = pdf_bytes.len();
        pdf_bytes.extend_from_slice(format!("{} 0 obj\n", id).as_bytes());
        pdf_bytes.extend_from_slice(body);
        pdf_bytes.extend_from_slice(b"\nendobj\n");
    };

    add_obj(1, b"<< /Type /Catalog /Pages 2 0 R >>");

    let kids: Vec<String> = (0..num_pages)
        .map(|i| format!("{} 0 R", 5 + 2 * i))
        .collect();
    add_obj(
        2,
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            num_pages
        )
        .as_bytes(),
    );
    add_obj(3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    add_obj(
        4,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    );

    for (i, content) in pages_content.iter().enumerate() {
        let page_id = 5 + 2 * i;
        let stream_id = 6 + 2 * i;
        add_obj(
            page_id,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {} 0 R >>",
                stream_id
            )
            .as_bytes(),
        );
        let stream_obj = format!(
            "<< /Length {} >>\nstream\n{}endstream",
            content.len(),
            content
        );
        add_obj(stream_id, stream_obj.as_bytes());
    }

    let xref_offset = pdf_bytes.len();
    let total_objs = 5 + 2 * num_pages;
    pdf_bytes
        .extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", total_objs).as_bytes());
    for &offset in offsets.iter().take(total_objs).skip(1) {
        pdf_bytes.extend_from_slice(format!("{:010} 00000 n \n", offset).as_bytes());
    }
    pdf_bytes.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            total_objs, xref_offset
        )
        .as_bytes(),
    );

    let mut f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    f.write_all(&pdf_bytes).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn push_text(buf: &mut String, font: &str, size: f64, x: f64, y: f64, color: &str, text: &str) {
    let escaped = escape_pdf_ascii(text);
    buf.push_str(&format!(
        "BT /{} {:.1} Tf {} 1 0 0 1 {:.1} {:.1} Tm ({}) Tj ET\n",
        font, size, color, x, y, escaped
    ));
}

fn escape_pdf_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            'µ' => out.push('u'),
            '²' => out.push_str("^2"),
            '—' | '–' => out.push('-'),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

fn truncate_ascii(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max_len.saturating_sub(2)).collect();
        t.push_str("..");
        t
    }
}

#[cfg(test)]
mod store_tests {
    use super::*;
    use crate::exporters::{
        export_audacity_labels, export_csv, export_excel_xlsx, export_raven_tsv, import_raven_tsv,
    };
    use crate::model::{ReviewStatus, SelectionRecord};
    use crate::sqlite::ProjectDatabase;
    use soniclet_dsp::{EcoacousticIndices, SelectionMetrics};

    #[test]
    fn sqlite_raven_audacity_excel_and_pdf_end_to_end() {
        let mut db = ProjectDatabase::open_in_memory().unwrap();
        let records = vec![
            SelectionRecord {
                id: 0,
                deployment_id: "SITE_A".into(),
                source_file: "deployA_01.x.wav".into(),
                channel: 1,
                begin_time_sec: 1.25,
                end_time_sec: 2.50,
                low_freq_hz: 15.0,
                high_freq_hz: 90.0,
                label: "BlueWhale_B".into(),
                confidence: 0.94,
                detector_source: "BLED".into(),
                review_status: ReviewStatus::Confirmed,
                spl_rms_db: Some(112.4),
                peak_freq_hz: Some(46.0),
                notes: "Clean tonal harmonic".into(),
                created_utc: Utc::now(),
            },
            SelectionRecord {
                id: 0,
                deployment_id: "SITE_B".into(),
                source_file: "deployB_01.x.wav".into(),
                channel: 1,
                begin_time_sec: 10.0,
                end_time_sec: 11.2,
                low_freq_hz: 1800.0,
                high_freq_hz: 4200.0,
                label: "Humpback_Song".into(),
                confidence: 0.88,
                detector_source: "SpectrogramXCorr".into(),
                review_status: ReviewStatus::Confirmed,
                spl_rms_db: Some(108.1),
                peak_freq_hz: Some(2600.0),
                notes: "Upsweep".into(),
                created_utc: Utc::now(),
            },
        ];

        assert_eq!(db.insert_batch(&records).unwrap(), 2);
        let loaded = db.query_all().unwrap();
        assert_eq!(loaded.len(), 2);

        // Verify zero-leakage deployment-grouped AI split!
        let split = db.deployment_grouped_split(0.5).unwrap();
        assert_eq!(split.train.len(), 1);
        assert_eq!(split.val.len(), 1);
        assert_ne!(split.train[0].deployment_id, split.val[0].deployment_id);

        let dir = std::env::temp_dir();
        let raven_path = dir.join("soniclet_test_raven.txt");
        let aud_path = dir.join("soniclet_test_audacity.txt");
        let csv_path = dir.join("soniclet_test.csv");
        let xlsx_path = dir.join("soniclet_test.xlsx");
        let pdf_path = dir.join("soniclet_test.pdf");

        export_raven_tsv(&loaded, &raven_path).unwrap();
        let imported = import_raven_tsv(&raven_path, "SITE_A", "deployA_01.x.wav").unwrap();
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].label, "BlueWhale_B");

        export_audacity_labels(&loaded, &aud_path).unwrap();
        export_csv(&loaded, &csv_path).unwrap();

        let bundle = AnalysisReportBundle {
            title: "Phase 2 Verification Report".into(),
            source_file: "deployA_01.x.wav".into(),
            container_name: "XWAV (Scripps HARP)".into(),
            sample_rate: 200_000,
            num_channels: 1,
            duration_sec: 3600.0,
            is_lossy: false,
            unit_label: "dB re 1 µPa²/Hz".into(),
            overall_metrics: Some(SelectionMetrics {
                duration_sec: 3600.0,
                spl_rms_db: 104.2,
                spl_peak_db: 126.5,
                spl_pk_pk_db: 132.1,
                sel_db: 139.8,
                crest_factor_db: 22.3,
                peak_freq_hz: 46.0,
                center_freq_hz: 112.0,
                q1_freq_hz: 40.0,
                q3_freq_hz: 410.0,
                bw_90_hz: 1200.0,
                spectral_centroid_hz: 220.0,
                spectral_entropy_bits: 5.12,
                zero_crossing_rate: 840.0,
                excess_kurtosis_2_20khz: 0.0,
                pfc: None,
            }),
            eco_indices: Some(EcoacousticIndices {
                aci: 214.5,
                adi: 1.85,
                aei: 0.34,
                bi: 19.2,
                ndsi: 0.62,
            }),
            decidecades: Vec::new(),
            selections: loaded,
        };

        export_excel_xlsx(&bundle, &xlsx_path).unwrap();
        let xlsx_bytes = std::fs::read(&xlsx_path).unwrap();
        assert_eq!(&xlsx_bytes[0..4], b"PK\x03\x04"); // Valid OOXML ZIP archive

        export_pdf_report(&bundle, &pdf_path).unwrap();
        let pdf_bytes = std::fs::read(&pdf_path).unwrap();
        assert!(pdf_bytes.starts_with(b"%PDF-1.4"));
        assert!(pdf_bytes.ends_with(b"%%EOF\n"));

        for p in [raven_path, aud_path, csv_path, xlsx_path, pdf_path] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn invalid_records_and_missing_ids_error_visibly() {
        let db = ProjectDatabase::open_in_memory().unwrap();
        let mut rec = SelectionRecord {
            id: 0,
            deployment_id: "SITE_A".into(),
            source_file: "a.wav".into(),
            channel: 1,
            begin_time_sec: 1.0,
            end_time_sec: 2.0,
            low_freq_hz: 100.0,
            high_freq_hz: 200.0,
            label: "x".into(),
            confidence: f64::NAN,
            detector_source: "BLED".into(),
            review_status: ReviewStatus::Unreviewed,
            spl_rms_db: None,
            peak_freq_hz: None,
            notes: String::new(),
            created_utc: Utc::now(),
        };
        assert!(
            db.insert_selection(&rec).is_err(),
            "NaN confidence must be rejected"
        );
        rec.confidence = 0.5;
        rec.end_time_sec = 0.5;
        assert!(
            db.insert_selection(&rec).is_err(),
            "inverted times must be rejected"
        );
        rec.end_time_sec = 2.0;
        let id = db.insert_selection(&rec).unwrap();
        assert!(db
            .update_review(id + 999, ReviewStatus::Confirmed, None)
            .is_err());
        assert!(db.delete_selection(id + 999).is_err());
        assert!(db.deployment_grouped_split(f64::NAN).is_err());
    }

    #[test]
    fn raven_roundtrip_preserves_fields_and_pdf_escapes() {
        let dir = std::env::temp_dir();
        let raven_path = dir.join("soniclet_test_raven_roundtrip.txt");
        let pdf_path = dir.join("soniclet_test_escape.pdf");
        let csv_path = dir.join("soniclet_test_formula.csv");
        let rec = SelectionRecord {
            id: 7,
            deployment_id: "SITE_A".into(),
            source_file: "a.wav".into(),
            channel: 2,
            begin_time_sec: 1.25,
            end_time_sec: 2.5,
            low_freq_hz: 15.0,
            high_freq_hz: 90.0,
            label: "=BlueWhale (B) \\ call".into(),
            confidence: 0.94,
            detector_source: "BLED".into(),
            review_status: ReviewStatus::Confirmed,
            spl_rms_db: Some(112.4),
            peak_freq_hz: Some(46.0),
            notes: "tab\there".into(),
            created_utc: Utc::now(),
        };
        export_raven_tsv(std::slice::from_ref(&rec), &raven_path).unwrap();
        let imported = import_raven_tsv(&raven_path, "SITE_A", "a.wav").unwrap();
        assert_eq!(imported.len(), 1);
        let imp = &imported[0];
        assert_eq!(imp.channel, 2);
        assert_eq!(imp.detector_source, "BLED");
        assert_eq!(imp.spl_rms_db, Some(112.4));
        assert_eq!(imp.peak_freq_hz, Some(46.0));
        assert_eq!(imp.review_status, ReviewStatus::Confirmed);
        assert!((imp.confidence - 0.94).abs() < 1e-9);

        export_csv(std::slice::from_ref(&rec), &csv_path).unwrap();
        let csv = std::fs::read_to_string(&csv_path).unwrap();
        assert!(
            csv.contains("'=BlueWhale"),
            "CSV formula guard missing: {}",
            csv
        );

        let bundle = AnalysisReportBundle {
            title: "Report (draft) \\ v1".into(),
            source_file: "a.wav".into(),
            container_name: "WAV".into(),
            sample_rate: 16_000,
            num_channels: 1,
            duration_sec: 4.0,
            is_lossy: false,
            unit_label: "dB".into(),
            overall_metrics: None,
            eco_indices: None,
            decidecades: Vec::new(),
            selections: vec![rec],
        };
        export_pdf_report(&bundle, &pdf_path).unwrap();
        let pdf = String::from_utf8_lossy(&std::fs::read(&pdf_path).unwrap()).into_owned();
        assert!(pdf.contains("\\(draft\\)"), "PDF parens not escaped");
        assert!(pdf.contains("xref"), "PDF xref missing");
        for p in [raven_path, pdf_path, csv_path] {
            let _ = std::fs::remove_file(p);
        }
    }
}
