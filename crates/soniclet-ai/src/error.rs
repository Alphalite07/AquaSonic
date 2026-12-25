use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AiError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("ONNX model error: {0}")]
    Onnx(String),

    #[error("Training error: {0}")]
    Training(String),

    #[error("Invalid AI input: {0}")]
    InvalidInput(String),

    #[error("JSON manifest error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type AiResult<T> = Result<T, AiError>;
