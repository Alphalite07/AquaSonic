use serde::{Deserialize, Serialize};

/// Unified detection output produced by BLED, Cross-Correlation, SPICE, Ship, VAD, or AI models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub peak_freq_hz: Option<f64>,
    pub snr_db: f64,
    pub confidence: f64,
    pub label: String,
    pub detector: String,
    pub notes: String,
}

impl DetectionEvent {
    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

/// Helper: merge adjacent active frame spans closer than `merge_gap_sec` and filter by `[min_dur, max_dur]`.
pub fn merge_spans(
    mut spans: Vec<(f64, f64, f64)>, // (start_sec, end_sec, peak_snr_db)
    min_dur_sec: f64,
    max_dur_sec: f64,
    merge_gap_sec: f64,
) -> Vec<(f64, f64, f64)> {
    // Reject non-finite / inverted spans and nonsensical duration bounds
    // instead of letting NaNs silently swallow or invent events.
    if !min_dur_sec.is_finite()
        || !max_dur_sec.is_finite()
        || min_dur_sec < 0.0
        || max_dur_sec < min_dur_sec
    {
        return Vec::new();
    }
    let merge_gap_sec = if merge_gap_sec.is_finite() {
        merge_gap_sec.max(0.0)
    } else {
        0.0
    };
    spans.retain(|(s, e, snr)| s.is_finite() && e.is_finite() && snr.is_finite() && e > s);
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut merged: Vec<(f64, f64, f64)> = Vec::new();
    for (s, e, snr) in spans {
        if let Some(last) = merged.last_mut() {
            if s - last.1 <= merge_gap_sec {
                last.1 = last.1.max(e);
                last.2 = last.2.max(snr);
                continue;
            }
        }
        merged.push((s, e, snr));
    }

    merged
        .into_iter()
        .filter(|(s, e, _)| {
            let d = e - s;
            d >= min_dur_sec && d <= max_dur_sec
        })
        .collect()
}
