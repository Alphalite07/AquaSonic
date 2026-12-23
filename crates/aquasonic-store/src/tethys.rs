use crate::error::{StoreError, StoreResult};
use crate::model::SelectionRecord;
use chrono::{DateTime, Duration, Utc};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Map common marine mammal / anthropogenic labels to official ITIS Taxonomic Serial Numbers (TSN)
/// (PAMGuard ITIS Species Code -> NOAA/SDSU Tethys Schema parity).
pub fn lookup_itis_tsn(label: &str) -> (u32, &'static str) {
    let l = label.to_ascii_lowercase();
    if l.contains("blue") || l.contains("bcall") {
        (180528, "Balaenoptera musculus")
    } else if l.contains("fin") {
        (180527, "Balaenoptera physalus")
    } else if l.contains("humpback") {
        (180530, "Megaptera novaeangliae")
    } else if l.contains("minke") {
        (180524, "Balaenoptera acutorostrata")
    } else if l.contains("right") {
        (180537, "Eubalaena glacialis")
    } else if l.contains("sperm") {
        (180488, "Physeter macrocephalus")
    } else if l.contains("cuvier") || l.contains("beaked") {
        (180498, "Ziphius cavirostris")
    } else if l.contains("porpoise") || l.contains("nbhf") {
        (180473, "Phocoena phocoena")
    } else if l.contains("orca") || l.contains("killer") {
        (180469, "Orcinus orca")
    } else if l.contains("dolphin") || l.contains("delphin") || l.contains("whistle") {
        (180415, "Delphinidae")
    } else if l.contains("ship") || l.contains("vessel") {
        (999001, "Anthropogenic: Vessel")
    } else if l.contains("airgun") || l.contains("seismic") {
        (999002, "Anthropogenic: Airgun")
    } else {
        (180403, "Cetacea / Unspecified")
    }
}

/// Export selections to NOAA/SDSU Tethys Detection XML (`tethys.sdsu.edu` standard).
pub fn export_tethys_xml(
    records: &[SelectionRecord],
    deployment_id: &str,
    anchor_utc: Option<DateTime<Utc>>,
    path: &Path,
) -> StoreResult<()> {
    let f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::new(f);
    let base_utc = anchor_utc.unwrap_or_else(Utc::now);

    let io_err = |source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    };

    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#).map_err(io_err)?;
    writeln!(
        w,
        r#"<ty:Detections xmlns:ty="http://tethys.sdsu.edu/schema/1.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">"#
    )
    .map_err(io_err)?;
    writeln!(w, "  <Id>{}</Id>", xml_esc(deployment_id)).map_err(io_err)?;
    writeln!(w, "  <Algorithm>").map_err(io_err)?;
    writeln!(w, "    <Software>AquaSonic</Software>").map_err(io_err)?;
    writeln!(w, "    <Version>1.0.0</Version>").map_err(io_err)?;
    writeln!(w, "    <Reference>https://doi.org/10.5281/zenodo.25562296</Reference>").map_err(io_err)?;
    writeln!(w, "  </Algorithm>").map_err(io_err)?;
    writeln!(w, "  <OnEffort>").map_err(io_err)?;

    for r in records {
        let (tsn, sci) = lookup_itis_tsn(&r.label);
        let t_start = base_utc + Duration::microseconds((r.begin_time_sec * 1_000_000.0).round() as i64);
        let t_end = base_utc + Duration::microseconds((r.end_time_sec * 1_000_000.0).round() as i64);
        writeln!(w, "    <Detection>").map_err(io_err)?;
        writeln!(w, "      <Start>{}</Start>", t_start.to_rfc3339()).map_err(io_err)?;
        writeln!(w, "      <End>{}</End>", t_end.to_rfc3339()).map_err(io_err)?;
        writeln!(w, "      <Channel>{}</Channel>", r.channel).map_err(io_err)?;
        writeln!(w, "      <SpeciesId Group=\"{}\">{}</SpeciesId>", xml_esc(sci), tsn).map_err(io_err)?;
        writeln!(w, "      <Call>{}</Call>", xml_esc(&r.label)).map_err(io_err)?;
        writeln!(w, "      <Parameters>").map_err(io_err)?;
        writeln!(w, "        <LowFreqHz>{:.2}</LowFreqHz>", r.low_freq_hz).map_err(io_err)?;
        writeln!(w, "        <HighFreqHz>{:.2}</HighFreqHz>", r.high_freq_hz).map_err(io_err)?;
        writeln!(w, "        <Confidence>{:.4}</Confidence>", r.confidence).map_err(io_err)?;
        writeln!(w, "        <Detector>{}</Detector>", xml_esc(&r.detector_source)).map_err(io_err)?;
        writeln!(w, "        <ReviewStatus>{}</ReviewStatus>", r.review_status.as_str()).map_err(io_err)?;
        writeln!(w, "      </Parameters>").map_err(io_err)?;
        writeln!(w, "    </Detection>").map_err(io_err)?;
    }

    writeln!(w, "  </OnEffort>").map_err(io_err)?;
    writeln!(w, "</ty:Detections>").map_err(io_err)?;
    Ok(())
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}