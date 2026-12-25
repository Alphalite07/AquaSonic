use serde::{Deserialize, Serialize};

/// Canonical embedded Gold-Standard Provenance JSON (Single Source of Truth).
pub const GOLD_STANDARD_PROVENANCE_JSON: &str =
    include_str!("../data/gold_standard_provenance.json");

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldStandardProvenance {
    pub version: String,
    pub release_year: u16,
    pub author: String,
    pub orcid: String,
    pub zenodo_doi: String,
    pub repo_url: String,
    pub web_app_url: String,
    pub pillars: Vec<MetrologyPillar>,
    pub datasets: Vec<DatasetRecord>,
    pub methodology: Vec<MethodologyStep>,
    pub validation_results: Vec<ValidationMetric>,
    pub references: Vec<ReferenceEntry>,
    #[serde(default)]
    pub detector_validations: Vec<DetectorValidationEntry>,
    #[serde(default)]
    pub cross_tool_proof: Vec<CrossToolProofEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossToolProofEntry {
    pub id: String,
    pub tool_group: String,
    pub benchmark: String,
    pub tier: String,
    pub dataset: String,
    #[serde(default)]
    pub tp: Option<usize>,
    #[serde(default)]
    pub fp: Option<usize>,
    #[serde(default, rename = "fn")]
    pub fn_count: Option<usize>,
    #[serde(default)]
    pub precision: Option<f64>,
    #[serde(default)]
    pub recall: Option<f64>,
    #[serde(default)]
    pub f1: Option<f64>,
    pub primary_metric: String,
    pub proof_detail: String,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorValidationEntry {
    pub id: String,
    pub index: usize,
    pub detector_name: String,
    pub ecosystem_basis: String,
    pub dataset_or_signal: String,
    pub dataset_kind: String,
    pub independent_reference: String,
    pub measured_result: String,
    pub pass_criterion: String,
    pub proof_rationale: String,
    pub runtime_ms: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetrologyPillar {
    pub id: String,
    pub title: String,
    pub metric_badge: String,
    pub summary: String,
    pub standard_or_basis: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetRecord {
    pub id: String,
    pub name: String,
    pub source: String,
    pub url: String,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub duration_sec: f64,
    pub format: String,
    pub species_or_content: String,
    pub calibration_file: String,
    pub license: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MethodologyStep {
    pub step_number: usize,
    pub title: String,
    pub objective: String,
    pub protocol: String,
    pub pass_criterion: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationMetric {
    pub id: String,
    pub category: String,
    pub metric: String,
    pub reference_tool: String,
    pub dataset: String,
    pub measured_value: String,
    pub tolerance: String,
    pub runtime_ms: String,
    pub status: String,
    #[serde(default)]
    pub why_chosen: String,
    #[serde(default)]
    pub reference_authority: String,
    #[serde(default)]
    pub researcher_guarantee: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceEntry {
    pub id: String,
    pub category: String,
    pub authors: String,
    pub year: String,
    pub title: String,
    pub venue_or_publisher: String,
    pub doi_or_url: String,
    pub license: String,
    pub apa_citation: String,
    pub bibtex: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfTestCheckResult {
    pub id: usize,
    pub name: String,
    pub category: String,
    pub measured: String,
    pub threshold: String,
    pub passed: bool,
    pub elapsed_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfTestCertificate {
    pub soniclet_version: String,
    pub zenodo_doi: String,
    pub author: String,
    pub orcid: String,
    pub timestamp_utc: String,
    pub platform: String,
    pub total_elapsed_ms: f64,
    pub all_passed: bool,
    pub passed_count: usize,
    pub total_count: usize,
    pub checks: Vec<SelfTestCheckResult>,
}

/// Load the embedded Gold-Standard Provenance Single Source of Truth.
pub fn load_gold_standard_provenance() -> GoldStandardProvenance {
    serde_json::from_str(GOLD_STANDARD_PROVENANCE_JSON)
        .expect("Embedded gold_standard_provenance.json must be valid JSON")
}

/// Return current UTC timestamp formatted as RFC 3339 (Desktop + WASM safe).
pub fn utc_timestamp_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn embedded_provenance_parses_and_preserves_invariants() {
        let prov = load_gold_standard_provenance();
        assert_eq!(prov.version, "1.0.0");
        assert_eq!(prov.release_year, 2027);
        assert_eq!(prov.author, "Anbu Saravanan");
        assert_eq!(prov.orcid, "0009-0009-1770-7700");
        assert_eq!(prov.zenodo_doi, "10.5281/zenodo.25562296");
        assert_eq!(prov.web_app_url, "https://alphalite07.github.io/Soniclet/");
        assert!(!prov.pillars.is_empty());
        assert!(!prov.datasets.is_empty());
        assert!(!prov.methodology.is_empty());
        assert!(!prov.validation_results.is_empty());
        assert!(
            prov.detector_validations.len() == 19,
            "Expected 19 cross-validated detectors, found {}",
            prov.detector_validations.len()
        );
        assert!(
            prov.detector_validations.iter().all(|d| d.passed),
            "All 19 cross-validated detectors must pass"
        );
        assert!(
            prov.cross_tool_proof.len() == 12,
            "Expected 12 1-to-1 cross-tool proof entries, found {}",
            prov.cross_tool_proof.len()
        );
        assert!(
            prov.cross_tool_proof.iter().all(|c| c.passed),
            "All 12 1-to-1 cross-tool proof entries must pass"
        );
        for vm in &prov.validation_results {
            assert!(
                !vm.why_chosen.trim().is_empty(),
                "ValidationMetric '{}' missing why_chosen",
                vm.id
            );
            assert!(
                !vm.reference_authority.trim().is_empty(),
                "ValidationMetric '{}' missing reference_authority",
                vm.id
            );
            assert!(
                !vm.researcher_guarantee.trim().is_empty(),
                "ValidationMetric '{}' missing researcher_guarantee",
                vm.id
            );
        }
        assert!(prov.references.len() >= 45);

        let mut ref_ids = HashSet::new();
        for r in &prov.references {
            assert!(ref_ids.insert(r.id.as_str()), "Duplicate ref id: {}", r.id);
            assert!(
                matches!(
                    r.category.as_str(),
                    "Soniclet" | "Standards" | "Papers" | "Datasets" | "Software & Crates"
                ),
                "Unexpected category '{}' for {}",
                r.category,
                r.id
            );
            assert!(
                r.bibtex.trim_start().starts_with('@'),
                "Invalid bibtex for {}",
                r.id
            );
        }
    }
}
