use crate::error::{StoreError, StoreResult};
use aquasonic_core::{ReferenceEntry, SelfTestCertificate};
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// Pure-Rust, zero-external-font PDF 1.4 Gold-Standard Verification Certificate generator.
/// Works on both Native Desktop and WebAssembly (returns raw `%PDF-1.4` bytes).
pub fn render_verification_certificate_pdf_bytes(cert: &SelfTestCertificate) -> Vec<u8> {
    let mut pages_content: Vec<String> = Vec::new();
    let mut cur = String::new();

    // Deep Navy Header Banner (612 x 792 pt US Letter)
    cur.push_str("0.06 0.14 0.26 rg 0 718 612 74 re f\n");
    push_text(
        &mut cur,
        "F2",
        16.0,
        42.0,
        758.0,
        "1 1 1 rg",
        "AquaSonic v1.0.0 - Gold-Standard Verification Certificate",
    );
    push_text(
        &mut cur,
        "F1",
        9.5,
        42.0,
        738.0,
        "0.76 0.88 0.98 rg",
        &format!(
            "Author: {} (ORCID: {}) | Zenodo DOI: {}",
            truncate_ascii(&cert.author, 28),
            truncate_ascii(&cert.orcid, 24),
            truncate_ascii(&cert.zenodo_doi, 32)
        ),
    );
    push_text(
        &mut cur,
        "F1",
        8.5,
        42.0,
        725.0,
        "0.72 0.84 0.95 rg",
        &format!(
            "Issued: {} | Platform: {}",
            truncate_ascii(&cert.timestamp_utc, 30),
            truncate_ascii(&cert.platform, 48)
        ),
    );

    // Overall Status Banner
    let mut y = 676.0;
    if cert.all_passed {
        cur.push_str("0.88 0.96 0.90 rg 42 668 528 32 re f\n");
        cur.push_str("0.12 0.56 0.28 RG 1.2 w 42 668 528 32 re S\n");
        push_text(
            &mut cur,
            "F2",
            12.0,
            54.0,
            680.0,
            "0.08 0.44 0.20 rg",
            &format!(
                "VERIFIED PASS: {}/{} Live Scientific Checks Passed in {:.2} ms",
                cert.passed_count, cert.total_count, cert.total_elapsed_ms
            ),
        );
    } else {
        cur.push_str("0.98 0.90 0.88 rg 42 668 528 32 re f\n");
        cur.push_str("0.75 0.16 0.12 RG 1.2 w 42 668 528 32 re S\n");
        push_text(
            &mut cur,
            "F2",
            12.0,
            54.0,
            680.0,
            "0.70 0.12 0.08 rg",
            &format!(
                "VERIFICATION ATTENTION: {}/{} Checks Passed in {:.2} ms",
                cert.passed_count, cert.total_count, cert.total_elapsed_ms
            ),
        );
    }

    y -= 28.0;
    push_text(
        &mut cur,
        "F2",
        11.5,
        42.0,
        y,
        "0.06 0.14 0.26 rg",
        "Live In-Memory Metrology, DSP, Detector & ONNX Parity Audit",
    );
    y -= 6.0;
    cur.push_str(&format!(
        "0.78 0.84 0.90 RG 0.8 w 42 {:.1} m 570 {:.1} l S\n",
        y, y
    ));
    y -= 16.0;

    let draw_header = |buf: &mut String, yy: f64| {
        buf.push_str(&format!(
            "0.90 0.93 0.97 rg 42 {:.1} 528 15 re f\n",
            yy - 4.0
        ));
        push_text(buf, "F2", 8.5, 46.0, yy, "0.06 0.14 0.26 rg", "#");
        push_text(buf, "F2", 8.5, 64.0, yy, "0.06 0.14 0.26 rg", "Check Name");
        push_text(buf, "F2", 8.5, 290.0, yy, "0.06 0.14 0.26 rg", "Measured");
        push_text(buf, "F2", 8.5, 405.0, yy, "0.06 0.14 0.26 rg", "Threshold");
        push_text(buf, "F2", 8.5, 502.0, yy, "0.06 0.14 0.26 rg", "Time");
        push_text(buf, "F2", 8.5, 540.0, yy, "0.06 0.14 0.26 rg", "Status");
    };
    draw_header(&mut cur, y);
    y -= 18.0;

    for check in &cert.checks {
        if y < 78.0 {
            pages_content.push(cur);
            cur = String::new();
            y = 750.0;
            draw_header(&mut cur, y);
            y -= 18.0;
        }
        push_text(
            &mut cur,
            "F2",
            8.5,
            46.0,
            y,
            "0.15 0.15 0.15 rg",
            &format!("{}", check.id),
        );
        push_text(
            &mut cur,
            "F2",
            8.5,
            64.0,
            y,
            "0.10 0.14 0.22 rg",
            &truncate_ascii(&check.name, 42),
        );
        push_text(
            &mut cur,
            "F1",
            8.2,
            290.0,
            y,
            "0.15 0.15 0.15 rg",
            &truncate_ascii(&check.measured, 22),
        );
        push_text(
            &mut cur,
            "F1",
            8.2,
            405.0,
            y,
            "0.25 0.25 0.25 rg",
            &truncate_ascii(&check.threshold, 18),
        );
        push_text(
            &mut cur,
            "F1",
            8.2,
            502.0,
            y,
            "0.25 0.25 0.25 rg",
            &format!("{:.1}ms", check.elapsed_ms),
        );
        let (st_color, st_lbl) = if check.passed {
            ("0.08 0.48 0.20 rg", "PASS")
        } else {
            ("0.75 0.12 0.08 rg", "FAIL")
        };
        push_text(&mut cur, "F2", 8.5, 540.0, y, st_color, st_lbl);
        y -= 12.0;

        // Detail sub-line
        push_text(
            &mut cur,
            "F1",
            7.8,
            64.0,
            y,
            "0.40 0.44 0.50 rg",
            &format!(
                "[{}] {}",
                truncate_ascii(&check.category, 20),
                truncate_ascii(&check.detail, 84)
            ),
        );
        y -= 8.0;
        cur.push_str(&format!(
            "0.90 0.92 0.95 RG 0.5 w 42 {:.1} m 570 {:.1} l S\n",
            y, y
        ));
        y -= 13.0;
    }

    // Footer provenance note
    if y < 60.0 {
        pages_content.push(cur);
        cur = String::new();
    }
    push_text(
        &mut cur,
        "F1",
        8.0,
        42.0,
        36.0,
        "0.42 0.46 0.52 rg",
        "AquaSonic v1.0.0 (2027) | https://github.com/Alphalite07/AquaSonic | https://alphalite07.github.io/AquaSonic/",
    );
    pages_content.push(cur);

    assemble_pdf_14(&pages_content)
}

/// Export a Gold-Standard Verification Certificate to a PDF 1.4 file on disk.
pub fn export_verification_certificate_pdf(
    cert: &SelfTestCertificate,
    path: &Path,
) -> StoreResult<()> {
    let bytes = render_verification_certificate_pdf_bytes(cert);
    let mut f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    f.write_all(&bytes).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Export a Gold-Standard Verification Certificate to pretty-printed JSON on disk.
pub fn export_verification_certificate_json(
    cert: &SelfTestCertificate,
    path: &Path,
) -> StoreResult<()> {
    let json = serde_json::to_string_pretty(cert)?;
    std::fs::write(path, json).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Format all reference entries as a complete, valid BibTeX (`.bib`) bibliography.
pub fn format_references_bibtex(refs: &[ReferenceEntry]) -> String {
    let mut out = String::from(
        "% AquaSonic v1.0.0 (2027) — Authoritative Scientific References & Open-Source Credits\n\
         % Author: Anbu Saravanan (ORCID: 0009-0009-1770-7700)\n\
         % Zenodo DOI: https://doi.org/10.5281/zenodo.25562296\n\n",
    );
    for (idx, r) in refs.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(r.bibtex.trim());
        out.push('\n');
    }
    out
}

/// Format all reference entries in standard RIS (`.ris`) citation manager format (Zotero / EndNote / Mendeley).
pub fn format_references_ris(refs: &[ReferenceEntry]) -> String {
    let mut out = String::new();
    for r in refs {
        let ty = match r.category.as_str() {
            "Standards" => "STD",
            "Papers" => "JOUR",
            "Datasets" => "DATA",
            _ => "COMP",
        };
        out.push_str(&format!("TY  - {}\n", ty));
        out.push_str(&format!("ID  - {}\n", r.id));
        out.push_str(&format!("TI  - {}\n", r.title));
        out.push_str(&format!("AU  - {}\n", r.authors));
        out.push_str(&format!("PY  - {}\n", r.year));
        out.push_str(&format!("PB  - {}\n", r.venue_or_publisher));
        if r.doi_or_url.contains("doi.org/") {
            if let Some((_, doi)) = r.doi_or_url.split_once("doi.org/") {
                out.push_str(&format!("DO  - {}\n", doi));
            }
        }
        out.push_str(&format!("UR  - {}\n", r.doi_or_url));
        out.push_str(&format!("N1  - Category: {} | License: {}\n", r.category, r.license));
        out.push_str("ER  - \n\n");
    }
    out
}

/// Format all reference entries as structured Markdown grouped by category.
pub fn format_references_markdown(refs: &[ReferenceEntry]) -> String {
    let mut out = String::from(
        "# AquaSonic v1.0.0 (2027) — Scientific References & Open-Source Credits\n\n\
         **Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  \n\
         **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)\n\n",
    );
    let categories = [
        "AquaSonic",
        "Standards",
        "Papers",
        "Datasets",
        "Software & Crates",
    ];
    for cat in categories {
        let items: Vec<&ReferenceEntry> = refs.iter().filter(|r| r.category == cat).collect();
        if items.is_empty() {
            continue;
        }
        out.push_str(&format!("## {}\n\n", cat));
        for r in items {
            out.push_str(&format!(
                "- **[`{}`]** {} ({}) — *{}* ({})\n",
                r.id, r.apa_citation, r.license, r.venue_or_publisher, r.doi_or_url
            ));
        }
        out.push('\n');
    }
    out
}

/// Write a formatted reference library string (`.bib`, `.ris`, or `.md`) to disk.
pub fn export_references_file(content: &str, path: &Path) -> StoreResult<()> {
    std::fs::write(path, content).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn assemble_pdf_14(pages_content: &[String]) -> Vec<u8> {
    let mut pdf_bytes: Vec<u8> = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    pdf_bytes.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let num_pages = pages_content.len();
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
    pdf_bytes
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
mod tests {
    use super::*;
    use aquasonic_core::{load_gold_standard_provenance, SelfTestCheckResult};

    #[test]
    fn verification_certificate_pdf_and_reference_exporters_work() {
        let cert = SelfTestCertificate {
            aquasonic_version: "1.0.0".into(),
            zenodo_doi: "10.5281/zenodo.25562296".into(),
            author: "Anbu Saravanan".into(),
            orcid: "0009-0009-1770-7700".into(),
            timestamp_utc: "2027-01-01T00:00:00Z".into(),
            platform: "Native Desktop (test)".into(),
            total_elapsed_ms: 42.5,
            all_passed: true,
            passed_count: 1,
            total_count: 1,
            checks: vec![SelfTestCheckResult {
                id: 1,
                name: "Parseval Conservation & Welch PSD Precision".into(),
                category: "Spectral Physics".into(),
                measured: "1.23e-15 dB".into(),
                threshold: "< 1e-4 dB".into(),
                passed: true,
                elapsed_ms: 1.5,
                detail: "Exact bin-centered sine wave".into(),
            }],
        };

        let pdf = render_verification_certificate_pdf_bytes(&cert);
        assert!(pdf.starts_with(b"%PDF-1.4"));
        assert!(pdf.ends_with(b"%%EOF\n"));
        let pdf_str = String::from_utf8_lossy(&pdf);
        assert!(pdf_str.contains("10.5281/zenodo.25562296"));
        assert!(pdf_str.contains("VERIFIED PASS"));

        let prov = load_gold_standard_provenance();
        let bib = format_references_bibtex(&prov.references);
        assert!(bib.contains("@software{saravanan2027aquasonic"));
        assert!(bib.contains("@techreport{iso18405_2017"));

        let ris = format_references_ris(&prov.references);
        assert!(ris.contains("TY  - JOUR"));
        assert!(ris.contains("DO  - 10.5281/zenodo.25562296"));
        assert!(ris.contains("ER  - "));

        let md = format_references_markdown(&prov.references);
        assert!(md.contains("## Standards"));
        assert!(md.contains("## Datasets"));
        assert!(md.contains("## Software & Crates"));
    }
}
