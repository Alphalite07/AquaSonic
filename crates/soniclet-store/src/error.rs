use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[cfg(not(target_arch = "wasm32"))]
    #[error("SQLite database error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("Excel export error: {0}")]
    Excel(#[from] rust_xlsxwriter::XlsxError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid selection record: {0}")]
    InvalidRecord(String),

    #[error("No selection with id {0} exists")]
    NotFound(i64),

    #[error("Parse error in '{path}' at line {line}: {reason}")]
    ImportParse {
        path: PathBuf,
        line: usize,
        reason: String,
    },
}

pub type StoreResult<T> = Result<T, StoreError>;
