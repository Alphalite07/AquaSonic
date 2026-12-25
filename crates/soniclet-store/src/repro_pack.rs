//! Pure-Rust Zero-Dependency Journal Reproducibility Pack Exporter (PKZIP 2.0 STORE).
//!
//! Bundles all seven archival verification artifacts into a single standards-compliant
//! `.zip` archive with exact IEEE 802.3 CRC-32 (`0xEDB88320`), Local File Headers (`PK\x03\x04`),
//! Central Directory Headers (`PK\x01\x02`), and End of Central Directory record (`PK\x05\x06`).

use crate::certificate::{format_references_bibtex, render_verification_certificate_pdf_bytes};
use crate::error::{StoreError, StoreResult};
use crate::exporters::validate_records;
use crate::model::SelectionRecord;
use soniclet_core::{ReferenceEntry, SelfTestCertificate};
use std::path::Path;

/// Canonical filename for the journal-ready Soniclet Reproducibility Pack archive.
pub const DEFAULT_REPRO_PACK_FILENAME: &str = "soniclet_reproducibility_pack.zip";

/// Input payload for generating a journal-ready Soniclet Reproducibility Pack (`.zip`).
#[derive(Debug, Clone)]
pub struct ReproPackInput {
    pub session_settings_json: String,
    pub selections: Vec<SelectionRecord>,
    pub certificate: SelfTestCertificate,
    pub references: Vec<ReferenceEntry>,
}

/// Exact IEEE 802.3 CRC-32 (`0xEDB88320` reflected polynomial).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn format_raven_tsv_string(records: &[SelectionRecord]) -> String {
    let mut out = String::from(
        "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tSPL RMS (dB)\tPeak Freq (Hz)\tDetector\tReview\tNotes\n",
    );
    for (idx, r) in records.iter().enumerate() {
        let spl = r
            .spl_rms_db
            .map(|v| format!("{:.2}", v))
            .unwrap_or_default();
        let pf = r
            .peak_freq_hz
            .map(|v| format!("{:.1}", v))
            .unwrap_or_default();
        let clean_label = r.label.replace(['\t', '\n', '\r'], " ");
        let clean_detector = r.detector_source.replace(['\t', '\n', '\r'], " ");
        let clean_notes = r.notes.replace(['\t', '\n', '\r'], " ");
        out.push_str(&format!(
            "{}\tSpectrogram 1\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}\n",
            idx + 1,
            r.channel,
            r.begin_time_sec,
            r.end_time_sec,
            r.low_freq_hz,
            r.high_freq_hz,
            clean_label,
            r.confidence,
            spl,
            pf,
            clean_detector,
            r.review_status.as_str(),
            clean_notes
        ));
    }
    out
}

fn csv_escape(s: &str) -> String {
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

fn format_csv_string(records: &[SelectionRecord]) -> String {
    let mut out = String::from(
        "id,deployment_id,source_file,channel,begin_time_sec,end_time_sec,low_freq_hz,high_freq_hz,label,confidence,detector_source,review_status,spl_rms_db,peak_freq_hz,notes\n",
    );
    for r in records {
        out.push_str(&format!(
            "{},{},{},{},{:.6},{:.6},{:.2},{:.2},{},{:.4},{},{},{},{},{}\n",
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
        ));
    }
    out
}

fn build_session_settings_json(raw_settings: &str, cert: &SelfTestCertificate) -> String {
    let parsed_active = serde_json::from_str::<serde_json::Value>(raw_settings)
        .unwrap_or_else(|_| serde_json::Value::String(raw_settings.to_string()));
    let envelope = serde_json::json!({
        "software": "Soniclet",
        "version": "1.0.0",
        "release_year": 2027,
        "author": "Anbu Saravanan",
        "orcid": "0009-0009-1770-7700",
        "zenodo_doi": "10.5281/zenodo.25562296",
        "repository": "https://github.com/Alphalite07/Soniclet",
        "exported_utc": cert.timestamp_utc,
        "platform": cert.platform,
        "active_settings": parsed_active,
    });
    serde_json::to_string_pretty(&envelope).unwrap_or_else(|_| raw_settings.to_string())
}

fn build_readme_text(input: &ReproPackInput) -> String {
    let status = if input.certificate.all_passed {
        "VERIFIED PASS"
    } else {
        "ATTENTION REQUIRED"
    };
    format!(
        "Soniclet v1.0.0 (2027) — Journal Reproducibility Pack\n\
         ======================================================\n\
         \n\
         This archive was generated by Soniclet v1.0.0 (Pure-Rust Bioacoustics Workbench)\n\
         to provide a self-contained, peer-review-ready reproducibility supplement.\n\
         \n\
         Contents (7 Archival Files):\n\
           1. selections_raven.txt         - Cornell Raven Pro compatible selection table (TSV)\n\
           2. selections.csv               - RFC 4180 CSV selection table ({n_sel} records)\n\
           3. session_settings.json        - Active DSP, filter, and calibration configuration\n\
           4. verification_certificate.pdf - Printable Gold-Standard self-test certificate ({passed}/{total} {status})\n\
           5. verification_certificate.json- Machine-readable self-test certificate\n\
           6. REFERENCES.bib               - Complete BibTeX bibliography ({n_ref} citations)\n\
           7. README_REPRODUCIBILITY.txt   - This reproducibility manifest & citation guide\n\
         \n\
         Verification Summary:\n\
           Timestamp (UTC): {ts}\n\
           Platform:        {plat}\n\
           Checks Passed:   {passed} / {total} ({status})\n\
         \n\
         How to Cite Soniclet:\n\
           Saravanan, A. (2027). Soniclet v1.0.0: High-Precision Pure-Rust Underwater &\n\
           Terrestrial Bioacoustics Workbench [Computer software]. Zenodo.\n\
           https://doi.org/10.5281/zenodo.25562296\n\
         \n\
         Author:     Anbu Saravanan (ORCID: 0009-0009-1770-7700)\n\
         Zenodo DOI: 10.5281/zenodo.25562296\n\
         Repository: https://github.com/Alphalite07/Soniclet\n",
        n_sel = input.selections.len(),
        passed = input.certificate.passed_count,
        total = input.certificate.total_count,
        status = status,
        n_ref = input.references.len(),
        ts = input.certificate.timestamp_utc,
        plat = input.certificate.platform,
    )
}

/// Write a standards-compliant PKZIP 2.0 STORE archive in pure Rust with zero external crates.
fn write_pkzip_store(entries: &[(&str, &[u8])]) -> StoreResult<Vec<u8>> {
    // DOS date 2027-01-01: ((2027 - 1980) << 9) | (1 << 5) | 1 = 0x5E21
    const DOS_TIME: u16 = 0x0000;
    const DOS_DATE: u16 = 0x5E21;

    struct CentralEntry<'a> {
        name: &'a [u8],
        crc: u32,
        size: u32,
        local_offset: u32,
    }

    let mut buf = Vec::new();
    let mut central = Vec::with_capacity(entries.len());

    for &(name_str, data) in entries {
        let name = name_str.as_bytes();
        let size = u32::try_from(data.len()).map_err(|_| {
            StoreError::InvalidRecord(format!("ZIP entry '{}' exceeds 4 GiB PKZIP 2.0 limit", name_str))
        })?;
        let name_len = u16::try_from(name.len()).map_err(|_| {
            StoreError::InvalidRecord(format!("ZIP entry filename '{}' too long", name_str))
        })?;
        let local_offset = u32::try_from(buf.len()).map_err(|_| {
            StoreError::InvalidRecord("ZIP archive exceeds 4 GiB PKZIP 2.0 limit".into())
        })?;
        let crc = crc32_ieee(data);

        // Local File Header (PK\x03\x04)
        buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        buf.extend_from_slice(&0u16.to_le_bytes()); // general purpose bit flag
        buf.extend_from_slice(&0u16.to_le_bytes()); // compression method: 0 (STORE)
        buf.extend_from_slice(&DOS_TIME.to_le_bytes());
        buf.extend_from_slice(&DOS_DATE.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes()); // compressed size
        buf.extend_from_slice(&size.to_le_bytes()); // uncompressed size
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        buf.extend_from_slice(name);
        buf.extend_from_slice(data);

        central.push(CentralEntry {
            name,
            crc,
            size,
            local_offset,
        });
    }

    let cd_offset = u32::try_from(buf.len()).map_err(|_| {
        StoreError::InvalidRecord("ZIP central directory offset exceeds 4 GiB".into())
    })?;

    // Central Directory File Headers (PK\x01\x02)
    for entry in &central {
        let name_len = entry.name.len() as u16;
        buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes()); // version made by: 2.0
        buf.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        buf.extend_from_slice(&0u16.to_le_bytes()); // general purpose bit flag
        buf.extend_from_slice(&0u16.to_le_bytes()); // compression method: 0 (STORE)
        buf.extend_from_slice(&DOS_TIME.to_le_bytes());
        buf.extend_from_slice(&DOS_DATE.to_le_bytes());
        buf.extend_from_slice(&entry.crc.to_le_bytes());
        buf.extend_from_slice(&entry.size.to_le_bytes());
        buf.extend_from_slice(&entry.size.to_le_bytes());
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        buf.extend_from_slice(&0u16.to_le_bytes()); // file comment length
        buf.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        buf.extend_from_slice(&0u16.to_le_bytes()); // internal file attributes
        buf.extend_from_slice(&0u32.to_le_bytes()); // external file attributes
        buf.extend_from_slice(&entry.local_offset.to_le_bytes());
        buf.extend_from_slice(entry.name);
    }

    let cd_size = u32::try_from(buf.len() - cd_offset as usize).map_err(|_| {
        StoreError::InvalidRecord("ZIP central directory size exceeds 4 GiB".into())
    })?;
    let count = u16::try_from(central.len()).map_err(|_| {
        StoreError::InvalidRecord("ZIP entry count exceeds 65535".into())
    })?;

    // End of Central Directory Record (PK\x05\x06)
    buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // number of this disk
    buf.extend_from_slice(&0u16.to_le_bytes()); // disk where CD starts
    buf.extend_from_slice(&count.to_le_bytes()); // entries on this disk
    buf.extend_from_slice(&count.to_le_bytes()); // total entries
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // comment length

    Ok(buf)
}

/// Build an in-memory Journal Reproducibility Pack `.zip` (Desktop + WASM safe).
pub fn build_reproducibility_pack_zip_bytes(input: &ReproPackInput) -> StoreResult<Vec<u8>> {
    validate_records(&input.selections)?;

    let raven_txt = format_raven_tsv_string(&input.selections);
    let selections_csv = format_csv_string(&input.selections);
    let session_settings = build_session_settings_json(&input.session_settings_json, &input.certificate);
    let cert_pdf = render_verification_certificate_pdf_bytes(&input.certificate);
    let cert_json = serde_json::to_string_pretty(&input.certificate)?;
    let refs_bib = format_references_bibtex(&input.references);
    let readme_txt = build_readme_text(input);

    let files: [(&str, &[u8]); 7] = [
        ("selections_raven.txt", raven_txt.as_bytes()),
        ("selections.csv", selections_csv.as_bytes()),
        ("session_settings.json", session_settings.as_bytes()),
        ("verification_certificate.pdf", cert_pdf.as_slice()),
        ("verification_certificate.json", cert_json.as_bytes()),
        ("REFERENCES.bib", refs_bib.as_bytes()),
        ("README_REPRODUCIBILITY.txt", readme_txt.as_bytes()),
    ];

    write_pkzip_store(&files)
}

/// Write a Journal Reproducibility Pack `.zip` to disk.
pub fn export_reproducibility_pack_zip(input: &ReproPackInput, path: &Path) -> StoreResult<()> {
    let bytes = build_reproducibility_pack_zip_bytes(input)?;
    std::fs::write(path, bytes).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use soniclet_core::{load_gold_standard_provenance, SelfTestCheckResult};

    #[test]
    fn crc32_ieee_matches_standard_check_vector() {
        // Canonical IEEE 802.3 CRC-32 check value for ASCII "123456789" is 0xCBF43926.
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn repro_pack_zip_contains_all_seven_files_and_valid_headers() {
        let prov = load_gold_standard_provenance();
        let cert = SelfTestCertificate {
            soniclet_version: "1.0.0".into(),
            zenodo_doi: "10.5281/zenodo.25562296".into(),
            author: "Anbu Saravanan".into(),
            orcid: "0009-0009-1770-7700".into(),
            timestamp_utc: "2027-01-01T00:00:00Z".into(),
            platform: "test-host".into(),
            total_elapsed_ms: 12.5,
            all_passed: true,
            passed_count: 1,
            total_count: 1,
            checks: vec![SelfTestCheckResult {
                id: 1,
                name: "Parseval".into(),
                category: "DSP".into(),
                measured: "0.0 dB".into(),
                threshold: "< 1e-6 dB".into(),
                passed: true,
                elapsed_ms: 1.0,
                detail: "ok".into(),
            }],
        };
        let input = ReproPackInput {
            session_settings_json: r#"{"nfft":1024,"window":"TritonHanning"}"#.into(),
            selections: Vec::new(),
            certificate: cert,
            references: prov.references,
        };
        let bytes = build_reproducibility_pack_zip_bytes(&input).unwrap();
        assert!(bytes.starts_with(b"PK\x03\x04"));
        assert!(bytes.windows(4).any(|w| w == b"PK\x01\x02"));
        assert!(bytes.windows(4).any(|w| w == b"PK\x05\x06"));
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
            assert!(text.contains(fname), "ZIP missing {}", fname);
        }
    }
}
