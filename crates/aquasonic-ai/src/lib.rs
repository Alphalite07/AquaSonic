// Matrix/conv code indexes several flat buffers by computed offsets;
// iterator rewrites would obscure the index arithmetic being audited.
#![allow(clippy::needless_range_loop)]

pub mod agile;
pub mod birdnet;
pub mod cnn;
pub mod error;
pub mod eval;
pub mod features;
pub mod manifest;
pub mod onnx_export;
pub mod onnx_runtime;
pub mod similarity;

pub use agile::{
    train_agile_classifier, AgileModel, AgileTrainConfig, AgileTrainOutput, EpochMetrics,
};
pub use birdnet::{scan_audio_with_onnx, BirdNetScanConfig, GeoTemporalFilter};
pub use cnn::{train_spec_cnn, SpecCnnConfig, SpecCnnModel, SpecCnnOutput};
pub use error::{AiError, AiResult};
pub use eval::{
    evaluate_predictions, export_pytorch_training_bundle, ClassMetrics, ClassificationReport,
};
pub use features::{
    extract_builtin_acoustic_embedding, extract_mel_patch_2d, resample_linear,
    BUILTIN_EMBEDDING_DIM,
};
pub use manifest::{ModelInputKind, ModelManifest};
pub use onnx_export::{export_agile_mlp_to_onnx, export_spec_cnn_to_onnx};
pub use onnx_runtime::{sigmoid, softmax, OnnxSession};
pub use similarity::{ClusterPoint2D, EmbeddingItem, SimilarityHit, SimilarityIndex};
