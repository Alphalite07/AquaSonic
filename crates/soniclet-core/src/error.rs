use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Subsystem tag displayed in the docked Soniclet Diagnostics Console.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Subsystem {
    Io,
    Dsp,
    Detect,
    Ai,
    Audio,
    Store,
    Ui,
    System,
}

impl std::fmt::Display for Subsystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Subsystem::Io => write!(f, "IO"),
            Subsystem::Dsp => write!(f, "DSP"),
            Subsystem::Detect => write!(f, "DETECT"),
            Subsystem::Ai => write!(f, "AI"),
            Subsystem::Audio => write!(f, "AUDIO"),
            Subsystem::Store => write!(f, "STORE"),
            Subsystem::Ui => write!(f, "UI"),
            Subsystem::System => write!(f, "SYS"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

impl std::fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DiagnosticSeverity::Info => write!(f, "INFO"),
            DiagnosticSeverity::Warning => write!(f, "WARN"),
            DiagnosticSeverity::Error => write!(f, "ERROR"),
        }
    }
}

/// Structured console diagnostic entry — guarantees colleagues never face silent errors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticEntry {
    pub timestamp: DateTime<Utc>,
    pub severity: DiagnosticSeverity,
    pub subsystem: Subsystem,
    pub file: Option<PathBuf>,
    pub byte_offset: Option<u64>,
    pub message: String,
    pub hint: Option<String>,
}

impl DiagnosticEntry {
    pub fn format_line(&self) -> String {
        let loc = match (&self.file, self.byte_offset) {
            (Some(p), Some(off)) => format!(" {} (byte 0x{:X})", p.display(), off),
            (Some(p), None) => format!(" {}", p.display()),
            (None, Some(off)) => format!(" (byte 0x{:X})", off),
            (None, None) => String::new(),
        };
        let hint = self
            .hint
            .as_ref()
            .map(|h| format!(" | Hint: {}", h))
            .unwrap_or_default();
        format!(
            "[{}][{}][{}]{}: {}{}",
            self.timestamp.format("%H:%M:%S%.3f"),
            self.severity,
            self.subsystem,
            loc,
            self.message,
            hint
        )
    }
}

/// Thread-safe diagnostics log backing the always-visible GUI Console and file logger.
#[derive(Debug, Clone, Default)]
pub struct DiagnosticLog {
    entries: Arc<Mutex<Vec<DiagnosticEntry>>>,
}

impl DiagnosticLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, entry: DiagnosticEntry) {
        match entry.severity {
            DiagnosticSeverity::Info => tracing::info!("{}", entry.format_line()),
            DiagnosticSeverity::Warning => tracing::warn!("{}", entry.format_line()),
            DiagnosticSeverity::Error => tracing::error!("{}", entry.format_line()),
        }
        if let Ok(mut guard) = self.entries.lock() {
            guard.push(entry);
        }
    }

    pub fn info(&self, subsystem: Subsystem, message: impl Into<String>) {
        self.push(DiagnosticEntry {
            timestamp: Utc::now(),
            severity: DiagnosticSeverity::Info,
            subsystem,
            file: None,
            byte_offset: None,
            message: message.into(),
            hint: None,
        });
    }

    pub fn warn(
        &self,
        subsystem: Subsystem,
        file: Option<PathBuf>,
        byte_offset: Option<u64>,
        message: impl Into<String>,
        hint: Option<String>,
    ) {
        self.push(DiagnosticEntry {
            timestamp: Utc::now(),
            severity: DiagnosticSeverity::Warning,
            subsystem,
            file,
            byte_offset,
            message: message.into(),
            hint,
        });
    }

    pub fn error(
        &self,
        subsystem: Subsystem,
        file: Option<PathBuf>,
        byte_offset: Option<u64>,
        message: impl Into<String>,
        hint: Option<String>,
    ) {
        self.push(DiagnosticEntry {
            timestamp: Utc::now(),
            severity: DiagnosticSeverity::Error,
            subsystem,
            file,
            byte_offset,
            message: message.into(),
            hint,
        });
    }

    pub fn snapshot(&self) -> Vec<DiagnosticEntry> {
        self.entries.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn counts(&self) -> (usize, usize) {
        let entries = self.snapshot();
        let errors = entries
            .iter()
            .filter(|e| e.severity == DiagnosticSeverity::Error)
            .count();
        let warnings = entries
            .iter()
            .filter(|e| e.severity == DiagnosticSeverity::Warning)
            .count();
        (errors, warnings)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.clear();
        }
    }
}

/// Typed, byte-accurate errors across all Soniclet crates.
#[derive(Debug, Error)]
pub enum SonicError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Header parse error in '{path}' at byte 0x{offset:X}: {reason}")]
    HeaderParse {
        path: PathBuf,
        offset: u64,
        reason: String,
    },

    #[error("Unsupported or unrecognized audio container in '{path}': {detail}")]
    UnsupportedFormat { path: PathBuf, detail: String },

    #[error("Audio decode failure in '{path}': {detail}")]
    DecodeFailure { path: PathBuf, detail: String },

    #[error("Invalid DSP parameter '{param}': {reason}")]
    InvalidDspParam { param: String, reason: String },

    #[error("Calibration error: {0}")]
    Calibration(String),

    #[error("LTSA format overflow: {0}")]
    LtsaOverflow(String),
}

pub type SonicResult<T> = Result<T, SonicError>;
