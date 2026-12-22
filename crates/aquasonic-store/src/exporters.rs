use crate::error::{StoreError, StoreResult};
use crate::model::{ReviewStatus, SelectionRecord};
use aquasonic_dsp::{DecidecadeBand, EcoacousticIndices, SelectionMetrics};
use chrono::Utc;
use rust_xlsxwriter::{Format, Workbook};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Full analysis bundle passed to Excel (`.xlsx`) and PDF (`.pdf`) report generators.
#[derive(Debug, Clone)]
pub struct AnalysisReportBundle {
    pub title: String,
    pub source_file: String,
    pub container_name: String,
    pub sample_rate: u32,
    pub num_channels: u16,
    pub duration_sec: f64,
    pub is_lossy: bool,
    pub unit_label: String,
    pub overall_metrics: Option<SelectionMetrics>,
    pub eco_indices: Option<EcoacousticIndices>,
    pub decidecades: Vec<DecidecadeBand>,
    pub selections: Vec<SelectionRecord>,
}

pub(crate) fn validate_records(records: &[SelectionRecord]) -> StoreResult<()> {
    for r in records {
        r.validate().map_err(StoreError::InvalidRecord)?;
    }
    Ok(())
}

pub(crate) fn validate_bundle(bundle: &AnalysisReportBundle) -> StoreResult<()> {
    validate_records(&bundle.selections)?;
    if !bundle.duration_sec.is_finite() || bundle.duration_sec < 0.0 {
        return Err(StoreError::InvalidRecord(format!(
            "bundle duration_sec must be finite and >= 0, got {}",
            bundle.duration_sec
        )));
    }
    if let Some(m) = &bundle.overall_metrics {
        for (name, v) in [
            ("spl_rms_db", m.spl_rms_db),
            ("spl_peak_db", m.spl_peak_db),
            ("spl_pk_pk_db", m.spl_pk_pk_db),
            ("sel_db", m.sel_db),
            ("crest_factor_db", m.crest_factor_db),
            ("peak_freq_hz", m.peak_freq_hz),
            ("center_freq_hz", m.center_freq_hz),
            ("bw_90_hz", m.bw_90_hz),
            ("spectral_centroid_hz", m.spectral_centroid_hz),
            ("spectral_entropy_bits", m.spectral_entropy_bits),
        ] {
            if !v.is_finite() {
                return Err(StoreError::InvalidRecord(format!(
                    "metric {} must be finite, got {}",
                    name, v
                )));
            }
        }
    }
    if let Some(e) = &bundle.eco_indices {
        for (name, v) in [
            ("aci", e.aci),
            ("adi", e.adi),
            ("aei", e.aei),
            ("bi", e.bi),
            ("ndsi", e.ndsi),
        ] {
            if !v.is_finite() {
                return Err(StoreError::InvalidRecord(format!(
                    "ecoacoustic index {} must be finite, got {}",
                    name, v
                )));
            }
        }
    }
    for b in &bundle.decidecades {
        if !b.center_hz.is_finite()
            || !b.low_hz.is_finite()
            || !b.high_hz.is_finite()
            || !b.level_db.is_finite()
        {
            return Err(StoreError::InvalidRecord(
                "decidecade band values must be finite".into(),
            ));
        }
    }
    Ok(())
}

fn flush_writer(w: &mut BufWriter<File>, path: &Path) -> StoreResult<()> {
    // BufWriter drop ignores flush errors; surface them (disk-full must
    // not look like a successful export).
    w.flush().map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Export selections to Cornell Raven Pro compatible Selection Table (`.txt` TSV).
pub fn export_raven_tsv(records: &[SelectionRecord], path: &Path) -> StoreResult<()> {
    validate_records(records)?;
    let f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tSPL RMS (dB)\tPeak Freq (Hz)\tDetector\tReview\tNotes"
    )
    .map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    for (idx, r) in records.iter().enumerate() {
        let spl = r
            .spl_rms_db
            .map(|v| format!("{:.2}", v))
            .unwrap_or_default();
        let pf = r
            .peak_freq_hz
            .map(|v| format!("{:.1}", v))
            .unwrap_or_default();
        let clean_notes = r.notes.replace(['\t', '\n', '\r'], " ");
        writeln!(
            w,
            "{}\tSpectrogram 1\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}",
            idx + 1,
            r.channel,
            r.begin_time_sec,
            r.end_time_sec,
            r.low_freq_hz,
            r.high_freq_hz,
            r.label.replace(['\t', '\n', '\r'], " "),
            r.confidence,
            spl,
            pf,
            r.detector_source.replace(['\t', '\n', '\r'], " "),
            r.review_status.as_str(),
            clean_notes
        )
        .map_err(|source| StoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    flush_writer(&mut w, path)
}

/// Import an existing Cornell Raven Pro Selection Table (`.txt` TSV) cleanly into AquaSonic.
pub fn import_raven_tsv(
    path: &Path,
    deployment_id: &str,
    source_file: &str,
) -> StoreResult<Vec<SelectionRecord>> {
    let text = std::fs::read_to_string(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut lines = text.lines();
    let header_line = lines.next().ok_or_else(|| StoreError::ImportParse {
        path: path.to_path_buf(),
        line: 1,
        reason: "Empty Raven TSV file".into(),
    })?;

    let cols: Vec<String> = header_line
        .split('\t')
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let col_idx = |names: &[&str]| -> Option<usize> {
        names.iter().find_map(|&n| cols.iter().position(|c| c == n))
    };

    let i_ch = col_idx(&["channel"]);
    let i_begin =
        col_idx(&["begin time (s)", "begin time"]).ok_or_else(|| StoreError::ImportParse {
            path: path.to_path_buf(),
            line: 1,
            reason: "Missing 'Begin Time (s)' column".into(),
        })?;
    let i_end = col_idx(&["end time (s)", "end time"]).ok_or_else(|| StoreError::ImportParse {
        path: path.to_path_buf(),
        line: 1,
        reason: "Missing 'End Time (s)' column".into(),
    })?;
    let i_lo = col_idx(&["low freq (hz)", "low freq"]);
    let i_hi = col_idx(&["high freq (hz)", "high freq"]);
    let i_lbl = col_idx(&["label", "species", "annotation", "tag"]);
    let i_conf = col_idx(&["confidence", "score"]);
    let i_notes = col_idx(&["notes", "comment"]);
    let i_review = col_idx(&["review", "review status"]);
    let i_spl = col_idx(&["spl rms (db)", "spl rms", "spl"]);
    let i_peak = col_idx(&["peak freq (hz)", "peak freq", "peak frequency (hz)"]);
    let i_detector = col_idx(&["detector", "detector source"]);

    let mut out = Vec::new();
    for (line_no, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let get = |opt: Option<usize>| -> &str {
            opt.and_then(|i| fields.get(i).copied())
                .unwrap_or("")
                .trim()
        };

        let parse_err = |reason: &str| StoreError::ImportParse {
            path: path.to_path_buf(),
            line: line_no + 2,
            reason: reason.to_string(),
        };
        // Required numeric fields: present-but-invalid is an error, never a
        // silent default (the founding AquaSonic complaint).
        let req_f64 = |idx: usize, name: &str| -> StoreResult<f64> {
            let v: f64 = get(Some(idx))
                .parse()
                .map_err(|_| parse_err(&format!("Invalid {}", name)))?;
            if !v.is_finite() {
                return Err(parse_err(&format!("{} must be finite", name)));
            }
            Ok(v)
        };
        let opt_f64 = |idx: Option<usize>, name: &str| -> StoreResult<Option<f64>> {
            let raw = get(idx);
            if raw.is_empty() {
                return Ok(None);
            }
            let v: f64 = raw
                .parse()
                .map_err(|_| parse_err(&format!("Invalid {}", name)))?;
            if !v.is_finite() {
                return Err(parse_err(&format!("{} must be finite", name)));
            }
            Ok(Some(v))
        };

        let begin_time_sec = req_f64(i_begin, "Begin Time")?;
        let end_time_sec = req_f64(i_end, "End Time")?;
        let channel = {
            let raw = get(i_ch);
            if raw.is_empty() {
                1
            } else {
                raw.parse::<u16>()
                    .map_err(|_| parse_err("Invalid Channel"))?
            }
        };
        let detector = get(i_detector);
        let rec = SelectionRecord {
            id: 0,
            deployment_id: deployment_id.to_string(),
            source_file: source_file.to_string(),
            channel,
            begin_time_sec,
            end_time_sec,
            low_freq_hz: opt_f64(i_lo, "Low Freq")?.unwrap_or(0.0),
            high_freq_hz: opt_f64(i_hi, "High Freq")?.unwrap_or(0.0),
            label: {
                let l = get(i_lbl);
                if l.is_empty() {
                    "RavenSelection".into()
                } else {
                    l.to_string()
                }
            },
            confidence: opt_f64(i_conf, "Confidence")?.unwrap_or(1.0),
            detector_source: if detector.is_empty() {
                "RavenImport".into()
            } else {
                detector.to_string()
            },
            review_status: if i_review.is_some() {
                ReviewStatus::from_str_lossy(get(i_review))
            } else {
                ReviewStatus::Confirmed
            },
            spl_rms_db: opt_f64(i_spl, "SPL RMS")?,
            peak_freq_hz: opt_f64(i_peak, "Peak Freq")?,
            notes: get(i_notes).to_string(),
            created_utc: Utc::now(),
        };
        rec.validate().map_err(|reason| parse_err(&reason))?;
        out.push(rec);
    }
    Ok(out)
}

/// Export Audacity Label Track (`.txt`: `start_sec\tend_sec\tlabel`).
pub fn export_audacity_labels(records: &[SelectionRecord], path: &Path) -> StoreResult<()> {
    validate_records(records)?;
    let f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::new(f);
    for r in records {
        writeln!(
            w,
            "{:.6}\t{:.6}\t{}",
            r.begin_time_sec,
            r.end_time_sec,
            r.label.replace(['\t', '\n', '\r'], " ")
        )
        .map_err(|source| StoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    flush_writer(&mut w, path)
}

/// Export standard RFC 4180 CSV.
pub fn export_csv(records: &[SelectionRecord], path: &Path) -> StoreResult<()> {
    validate_records(records)?;
    let f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "id,deployment_id,source_file,channel,begin_time_sec,end_time_sec,low_freq_hz,high_freq_hz,label,confidence,detector_source,review_status,spl_rms_db,peak_freq_hz,notes"
    )
    .map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    for r in records {
        writeln!(
            w,
            "{},{},{},{},{:.6},{:.6},{:.2},{:.2},{},{:.4},{},{},{},{},{}",
            r.id,
            csv_escape(&r.deployment_id),
            csv_escape(&r.source_file),
            r.channel,
            r.begin_time_sec,
            r.end_time_sec,
            r.low_freq_hz,
            r.high_freq_hz,
            csv_escape(&r.label),
            r.confidence,
            csv_escape(&r.detector_source),
            r.review_status.as_str(),
            r.spl_rms_db
                .map(|v| format!("{:.3}", v))
                .unwrap_or_default(),
            r.peak_freq_hz
                .map(|v| format!("{:.2}", v))
                .unwrap_or_default(),
            csv_escape(&r.notes),
        )
        .map_err(|source| StoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    flush_writer(&mut w, path)
}

fn csv_escape(s: &str) -> String {
    // Spreadsheet formula-injection guard for label-like fields.
    let s_owned;
    let s = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        s_owned = format!("'{}", s);
        &s_owned
    } else {
        s
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Export pretty JSON.
pub fn export_json(records: &[SelectionRecord], path: &Path) -> StoreResult<()> {
    validate_records(records)?;
    let text = serde_json::to_string_pretty(records)?;
    std::fs::write(path, text).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Export multi-sheet publication Excel Workbook (`.xlsx`) via pure-Rust `rust_xlsxwriter`.
pub fn export_excel_xlsx(bundle: &AnalysisReportBundle, path: &Path) -> StoreResult<()> {
    validate_bundle(bundle)?;
    if bundle.selections.len() > 1_000_000 || bundle.decidecades.len() > 1_000_000 {
        return Err(StoreError::InvalidRecord(
            "selection/decidecade rows exceed Excel worksheet limits".into(),
        ));
    }
    let mut wb = Workbook::new();
    let bold = Format::new().set_bold();

    // Sheet 1: Summary & ISO 18405 Metrics
    {
        let ws = wb.add_worksheet();
        ws.set_name("Summary")?;
        ws.set_column_width(0, 28)?;
        ws.set_column_width(1, 44)?;

        ws.write_string_with_format(0, 0, "AquaSonic Acoustics Report", &bold)?;
        ws.write_string(1, 0, "Title")?;
        ws.write_string(1, 1, &bundle.title)?;
        ws.write_string(2, 0, "Source File")?;
        ws.write_string(2, 1, &bundle.source_file)?;
        ws.write_string(3, 0, "Container")?;
        ws.write_string(3, 1, &bundle.container_name)?;
        ws.write_string(4, 0, "Sample Rate (Hz)")?;
        ws.write_number(4, 1, bundle.sample_rate as f64)?;
        ws.write_string(5, 0, "Channels")?;
        ws.write_number(5, 1, bundle.num_channels as f64)?;
        ws.write_string(6, 0, "Duration (s)")?;
        ws.write_number(6, 1, bundle.duration_sec)?;
        ws.write_string(7, 0, "Units")?;
        ws.write_string(7, 1, &bundle.unit_label)?;
        ws.write_string(8, 0, "Calibration Reliability")?;
        ws.write_string(
            8,
            1,
            if bundle.is_lossy {
                "WARNING: Lossy codec — relative dB FS only"
            } else {
                "Lossless PCM/FLAC — valid for ISO 18405 calibration"
            },
        )?;

        let mut row = 10u32;
        if let Some(m) = &bundle.overall_metrics {
            ws.write_string_with_format(row, 0, "ISO 18405 / Acoustic Metrics", &bold)?;
            row += 1;
            let pairs = [
                ("SPL RMS (dB)", m.spl_rms_db),
                ("SPL Peak (dB)", m.spl_peak_db),
                ("SPL Peak-to-Peak (dB)", m.spl_pk_pk_db),
                ("SEL (dB)", m.sel_db),
                ("Crest Factor (dB)", m.crest_factor_db),
                ("Peak Frequency (Hz)", m.peak_freq_hz),
                ("Center Frequency (Hz)", m.center_freq_hz),
                ("90% Bandwidth (Hz)", m.bw_90_hz),
                ("Spectral Centroid (Hz)", m.spectral_centroid_hz),
                ("Spectral Entropy (bits)", m.spectral_entropy_bits),
            ];
            for (name, val) in pairs {
                ws.write_string(row, 0, name)?;
                ws.write_number(row, 1, val)?;
                row += 1;
            }
        }

        if let Some(eco) = &bundle.eco_indices {
            row += 1;
            ws.write_string_with_format(row, 0, "Ecoacoustic Indices", &bold)?;
            row += 1;
            for (name, val) in [
                ("ACI (Acoustic Complexity)", eco.aci),
                ("ADI (Acoustic Diversity)", eco.adi),
                ("AEI (Acoustic Evenness)", eco.aei),
                ("BI (Bioacoustic Index)", eco.bi),
                ("NDSI (Normalized Difference)", eco.ndsi),
            ] {
                ws.write_string(row, 0, name)?;
                ws.write_number(row, 1, val)?;
                row += 1;
            }
        }
    }

    // Sheet 2: Selections / Detections
    {
        let ws = wb.add_worksheet();
        ws.set_name("Selections")?;
        let headers = [
            "Selection",
            "Channel",
            "Begin (s)",
            "End (s)",
            "Low Freq (Hz)",
            "High Freq (Hz)",
            "Label",
            "Confidence",
            "Detector",
            "Review",
            "Peak Freq (Hz)",
            "Notes",
        ];
        for (c, &h) in headers.iter().enumerate() {
            ws.write_string_with_format(0, c as u16, h, &bold)?;
            ws.set_column_width(c as u16, 15)?;
        }
        for (idx, r) in bundle.selections.iter().enumerate() {
            let row = (idx + 1) as u32;
            ws.write_number(row, 0, (idx + 1) as f64)?;
            ws.write_number(row, 1, r.channel as f64)?;
            ws.write_number(row, 2, r.begin_time_sec)?;
            ws.write_number(row, 3, r.end_time_sec)?;
            ws.write_number(row, 4, r.low_freq_hz)?;
            ws.write_number(row, 5, r.high_freq_hz)?;
            ws.write_string(row, 6, &r.label)?;
            ws.write_number(row, 7, r.confidence)?;
            ws.write_string(row, 8, &r.detector_source)?;
            ws.write_string(row, 9, r.review_status.as_str())?;
            if let Some(pf) = r.peak_freq_hz {
                ws.write_number(row, 10, pf)?;
            }
            ws.write_string(row, 11, &r.notes)?;
        }
    }

    // Sheet 3: Decidecade (1/3-Octave ISO 18405) Bands
    if !bundle.decidecades.is_empty() {
        let ws = wb.add_worksheet();
        ws.set_name("Decidecade_Bands")?;
        for (c, &h) in [
            "Index m",
            "Center (Hz)",
            "Low (Hz)",
            "High (Hz)",
            "Band Level (dB)",
        ]
        .iter()
        .enumerate()
        {
            ws.write_string_with_format(0, c as u16, h, &bold)?;
            ws.set_column_width(c as u16, 16)?;
        }
        for (idx, b) in bundle.decidecades.iter().enumerate() {
            let row = (idx + 1) as u32;
            ws.write_number(row, 0, b.index_m as f64)?;
            ws.write_number(row, 1, b.center_hz)?;
            ws.write_number(row, 2, b.low_hz)?;
            ws.write_number(row, 3, b.high_hz)?;
            ws.write_number(row, 4, b.level_db)?;
        }
    }

    wb.save(path)?;
    Ok(())
}
