use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// How the timeline start time was determined (arbitrary filenames never error).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeOrigin {
    /// Embedded binary scientific header (XWAV `harp`, XFLAC, GUANO, BWF `bext`).
    EmbeddedHeader,
    /// Optional non-fatal timestamp detected in filename.
    FilenameHeuristic,
    /// Manually entered by user.
    UserOverride,
    /// Relative elapsed clock starting at 00:00:00.000 (fallback for any arbitrary filename).
    RelativeOnly,
}

/// One contiguous audio segment (e.g., one HARP raw file or one WAV/MP3 file in a folder).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineSegment {
    pub file_path: PathBuf,
    pub raw_file_index: usize,
    /// Sample start index within the source file (0-based, per channel).
    pub source_start_frame: u64,
    /// Number of valid frames in this segment.
    pub frame_count: u64,
    pub sample_rate: u32,
    /// Elapsed start time in seconds on the virtual timeline (including real recording gaps).
    pub timeline_start_sec: f64,
    /// Optional absolute UTC start time if known.
    pub start_utc: Option<DateTime<Utc>>,
}

impl TimelineSegment {
    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frame_count as f64 / self.sample_rate as f64
        }
    }

    pub fn timeline_end_sec(&self) -> f64 {
        self.timeline_start_sec + self.duration_sec()
    }
}

/// A real recording gap (e.g., duty-cycled HARP/SoundTrap schedule) tracked without allocating silence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GapSegment {
    pub start_sec: f64,
    pub end_sec: f64,
}

impl GapSegment {
    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

/// PAMGuard-inspired OfflineDataMap + Triton gap-aware virtual timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualTimeline {
    pub origin: TimeOrigin,
    pub anchor_utc: Option<DateTime<Utc>>,
    pub segments: Vec<TimelineSegment>,
    pub gaps: Vec<GapSegment>,
    pub total_duration_sec: f64,
}

impl VirtualTimeline {
    /// Build a gap-aware timeline from ordered segments.
    /// Gaps exceeding `gap_threshold_sec` (default ~0.05 s) between UTC timestamps are preserved explicitly.
    pub fn from_segments(
        mut segments: Vec<TimelineSegment>,
        origin: TimeOrigin,
        gap_threshold_sec: f64,
    ) -> Self {
        if segments.is_empty() {
            return Self {
                origin,
                anchor_utc: None,
                segments: Vec::new(),
                gaps: Vec::new(),
                total_duration_sec: 0.0,
            };
        }

        let anchor_utc = segments[0].start_utc;
        let mut gaps = Vec::new();
        let mut cursor_sec = 0.0;

        for i in 0..segments.len() {
            if i == 0 {
                segments[0].timeline_start_sec = 0.0;
                cursor_sec = segments[0].duration_sec();
            } else {
                let target_start = match (anchor_utc, segments[i].start_utc) {
                    (Some(t0), Some(ti)) => {
                        let dt = (ti - t0).num_microseconds().unwrap_or(0) as f64 / 1_000_000.0;
                        if dt >= cursor_sec {
                            dt
                        } else {
                            // Overlapping or non-monotonic clock — stay contiguous without crashing
                            cursor_sec
                        }
                    }
                    _ => cursor_sec,
                };
                if target_start - cursor_sec > gap_threshold_sec {
                    gaps.push(GapSegment {
                        start_sec: cursor_sec,
                        end_sec: target_start,
                    });
                }
                segments[i].timeline_start_sec = target_start;
                cursor_sec = segments[i].timeline_end_sec();
            }
        }

        Self {
            origin,
            anchor_utc,
            segments,
            gaps,
            total_duration_sec: cursor_sec,
        }
    }

    /// Format a timeline offset (seconds) as UTC if anchored, otherwise `HH:MM:SS.mmm`.
    pub fn format_time(&self, sec: f64) -> String {
        if let Some(t0) = self.anchor_utc {
            let micros = (sec * 1_000_000.0).round() as i64;
            let dt = t0 + Duration::microseconds(micros);
            dt.format("%Y-%m-%d %H:%M:%S%.3f UTC").to_string()
        } else {
            let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
            let ms = total_ms % 1000;
            let total_s = total_ms / 1000;
            let s = total_s % 60;
            let m = (total_s / 60) % 60;
            let h = total_s / 3600;
            format!("{:02}:{:02}:{:02}.{:03}", h, m, s, ms)
        }
    }
}
