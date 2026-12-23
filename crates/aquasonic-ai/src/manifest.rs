use crate::error::{AiError, AiResult};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Describes how raw audio is transformed into the input tensor expected by an ONNX bioacoustics model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ModelInputKind {
    /// Raw 1D mono waveform `[1, num_samples]` (exact Cornell BirdNET v2.4 ONNX format: 48 kHz x 3 s = 144,000).
    Waveform1D { sample_rate: u32, window_sec: f64 },
    /// 2D Mel Spectrogram `[1, 1, n_mels, width]` (works for ANY frequency band: 10 Hz whales to 250 kHz dolphins/bats).
    MelSpectrogram2D {
        sample_rate: u32,
        window_sec: f64,
        nfft: usize,
        n_mels: usize,
        f_min_hz: f64,
        f_max_hz: f64,
        target_width: usize,
    },
    /// Pre-extracted 1D acoustic embedding `[1, dim]` (Raven-Intelligence-style Agile MLP classifiers).
    AcousticEmbedding1D {
        dim: usize,
        window_sec: f64,
        sample_rate: u32,
    },
}

/// Standardized sidecar `model.json` manifest enabling plug-and-play BirdNET, Perch, Triton NNet,
/// Animal_Classifier, and AquaSonic-trained `.onnx` models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    pub architecture: String,
    pub onnx_file: String,
    pub labels: Vec<String>,
    pub input_kind: ModelInputKind,
    /// Apply sigmoid to raw logits (BirdNET multi-label); false if model already ends in Softmax.
    pub apply_sigmoid: bool,
    pub default_threshold: f32,
    pub description: String,
}

impl ModelManifest {
    pub fn validate(&self) -> AiResult<()> {
        let bad = |m: &str| AiError::InvalidInput(format!("Model manifest '{}': {}", self.name, m));
        if self.name.trim().is_empty() || self.onnx_file.trim().is_empty() {
            return Err(bad("name and onnx_file must be non-empty"));
        }
        if self.labels.is_empty() {
            return Err(bad(
                "labels must be non-empty (label count must match model outputs)",
            ));
        }
        let mut seen = std::collections::HashSet::new();
        if self
            .labels
            .iter()
            .any(|l| l.trim().is_empty() || !seen.insert(l))
        {
            return Err(bad("labels must be non-empty and unique"));
        }
        if !self.default_threshold.is_finite() || !(0.0..=1.0).contains(&self.default_threshold) {
            return Err(bad("default_threshold must be in 0..=1"));
        }
        match self.input_kind {
            ModelInputKind::Waveform1D {
                sample_rate,
                window_sec,
            } => {
                if sample_rate == 0 || !window_sec.is_finite() || window_sec <= 0.0 {
                    return Err(bad("waveform sample_rate/window_sec must be positive"));
                }
            }
            ModelInputKind::MelSpectrogram2D {
                sample_rate,
                window_sec,
                nfft,
                n_mels,
                f_min_hz,
                f_max_hz,
                target_width,
            } => {
                if sample_rate == 0
                    || !window_sec.is_finite()
                    || window_sec <= 0.0
                    || nfft < 32
                    || n_mels == 0
                    || target_width == 0
                    || !f_min_hz.is_finite()
                    || !f_max_hz.is_finite()
                    || f_min_hz < 0.0
                    || f_max_hz <= f_min_hz
                    || f_max_hz > sample_rate as f64 * 0.5
                {
                    return Err(bad("invalid mel input geometry/frequency band"));
                }
            }
            ModelInputKind::AcousticEmbedding1D {
                dim,
                window_sec,
                sample_rate,
            } => {
                if dim == 0 || sample_rate == 0 || !window_sec.is_finite() || window_sec <= 0.0 {
                    return Err(bad("embedding dim/sample_rate/window_sec must be positive"));
                }
            }
        }
        Ok(())
    }

    pub fn birdnet_v24_default(onnx_file: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            name: "BirdNET v2.4".into(),
            architecture: "EfficientNet-BirdNET".into(),
            onnx_file: onnx_file.into(),
            labels,
            input_kind: ModelInputKind::Waveform1D {
                sample_rate: 48_000,
                window_sec: 3.0,
            },
            apply_sigmoid: true,
            default_threshold: 0.25,
            description: "Cornell BirdNET v2.4 ONNX (48 kHz, 3 s window, 6000+ species)".into(),
        }
    }

    pub fn load(path: &Path) -> AiResult<Self> {
        let txt = std::fs::read_to_string(path).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let man: Self = serde_json::from_str(&txt)?;
        man.validate()?;
        Ok(man)
    }

    pub fn save(&self, path: &Path) -> AiResult<()> {
        self.validate()?;
        let txt = serde_json::to_string_pretty(self)?;
        std::fs::write(path, txt).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Load a plain newline-separated BirdNET `labels.txt` file (supports `Scientific_Common` format).
    pub fn load_labels_txt(path: &Path) -> AiResult<Vec<String>> {
        let txt = std::fs::read_to_string(path).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let labels: Vec<String> = txt
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|l| l.to_string())
            .collect();
        if labels.is_empty() {
            return Err(AiError::InvalidInput(format!(
                "Labels file '{}' contains no labels",
                path.display()
            )));
        }
        Ok(labels)
    }
}
