use aquasonic_detect::DetectionEvent;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Human-in-the-loop Active Learning verification state (Raven Intelligence paradigm).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReviewStatus {
    Unreviewed,
    Confirmed,
    Rejected,
    Relabeled,
}

impl ReviewStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ReviewStatus::Unreviewed => "Unreviewed",
            ReviewStatus::Confirmed => "Confirmed",
            ReviewStatus::Rejected => "Rejected",
            ReviewStatus::Relabeled => "Relabeled",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "confirmed" | "yes" | "true" => ReviewStatus::Confirmed,
            "rejected" | "no" | "false" => ReviewStatus::Rejected,
            "relabeled" => ReviewStatus::Relabeled,
            _ => ReviewStatus::Unreviewed,
        }
    }
}

/// Unified Selection / Annotation / Detection row stored in SQLite & exported to Raven/Audacity/Excel/PDF.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionRecord {
    pub id: i64,
    /// Deployment/site grouping key (enforces zero-leakage grouped Train/Val splits for AI!).
    pub deployment_id: String,
    pub source_file: String,
    /// 1-based channel index (matches Raven Pro `Channel` column).
    pub channel: u16,
    pub begin_time_sec: f64,
    pub end_time_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub label: String,
    pub confidence: f64,
    pub detector_source: String,
    pub review_status: ReviewStatus,
    pub spl_rms_db: Option<f64>,
    pub peak_freq_hz: Option<f64>,
    pub notes: String,
    pub created_utc: DateTime<Utc>,
}

impl SelectionRecord {
    pub fn from_detection(
        deployment_id: impl Into<String>,
        source_file: impl Into<String>,
        channel_1based: u16,
        ev: &DetectionEvent,
    ) -> Self {
        Self {
            id: 0,
            deployment_id: deployment_id.into(),
            source_file: source_file.into(),
            channel: channel_1based,
            begin_time_sec: ev.start_sec,
            end_time_sec: ev.end_sec,
            low_freq_hz: ev.low_freq_hz,
            high_freq_hz: ev.high_freq_hz,
            label: ev.label.clone(),
            confidence: ev.confidence,
            detector_source: ev.detector.clone(),
            review_status: ReviewStatus::Unreviewed,
            spl_rms_db: None,
            peak_freq_hz: ev.peak_freq_hz,
            notes: ev.notes.clone(),
            created_utc: Utc::now(),
        }
    }
}

impl SelectionRecord {
    /// Reject records that would corrupt the DB or exports: SQLite stores
    /// NaN as NULL (breaking later reads), and Raven/Excel/PDF cannot
    /// represent non-finite or inverted selections.
    pub fn validate(&self) -> Result<(), String> {
        let finite = [
            ("begin_time_sec", self.begin_time_sec),
            ("end_time_sec", self.end_time_sec),
            ("low_freq_hz", self.low_freq_hz),
            ("high_freq_hz", self.high_freq_hz),
            ("confidence", self.confidence),
        ];
        for (name, v) in finite {
            if !v.is_finite() {
                return Err(format!("{} must be finite, got {}", name, v));
            }
        }
        if self.channel == 0 {
            return Err("channel is 1-based and must be >= 1".into());
        }
        if self.begin_time_sec < 0.0 || self.end_time_sec < self.begin_time_sec {
            return Err(format!(
                "selection times must satisfy 0 <= begin <= end, got {}..{}",
                self.begin_time_sec, self.end_time_sec
            ));
        }
        if self.low_freq_hz < 0.0 || self.high_freq_hz < self.low_freq_hz {
            return Err(format!(
                "frequency band must satisfy 0 <= low <= high, got {}..{} Hz",
                self.low_freq_hz, self.high_freq_hz
            ));
        }
        if !(0.0..=1.0).contains(&self.confidence) {
            return Err(format!(
                "confidence must lie in [0, 1], got {}",
                self.confidence
            ));
        }
        for (name, v) in [
            ("spl_rms_db", self.spl_rms_db),
            ("peak_freq_hz", self.peak_freq_hz),
        ] {
            if let Some(v) = v {
                if !v.is_finite() {
                    return Err(format!("{} must be finite, got {}", name, v));
                }
            }
        }
        Ok(())
    }
}
