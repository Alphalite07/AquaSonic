use crate::error::{AiError, AiResult};
use std::path::Path;
use tract_onnx::prelude::*;

type RunnablePlan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

/// Pure-Rust, zero-DLL cross-platform ONNX Runtime powered by Sonos `tract-onnx`.
/// Runs BirdNET v2.4, Perch, Triton NNet, Animal_Classifier, and AquaSonic-exported `.onnx` models.
pub struct OnnxSession {
    plan: RunnablePlan,
}

impl OnnxSession {
    /// Load and optimize an `.onnx` model from disk. Optionally pin input 0's concrete `f32` shape.
    pub fn load(path: &Path, input_shape: Option<&[usize]>) -> AiResult<Self> {
        let mut model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| AiError::Onnx(format!("Failed to load '{}': {}", path.display(), e)))?;

        if let Some(shape) = input_shape {
            model = model
                .with_input_fact(0, f32::fact(shape).into())
                .map_err(|e| {
                    AiError::Onnx(format!("Failed to set input shape {:?}: {}", shape, e))
                })?;
        }

        let plan = model
            .into_optimized()
            .map_err(|e| AiError::Onnx(format!("ONNX optimization failed: {}", e)))?
            .into_runnable()
            .map_err(|e| AiError::Onnx(format!("ONNX plan compile failed: {}", e)))?;

        Ok(Self { plan })
    }

    /// Load and optimize an `.onnx` model directly from in-memory bytes (Desktop + WASM).
    pub fn load_from_bytes(bytes: &[u8], input_shape: Option<&[usize]>) -> AiResult<Self> {
        let mut cursor = std::io::Cursor::new(bytes);
        let mut model = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| AiError::Onnx(format!("Failed to parse ONNX bytes: {}", e)))?;

        if let Some(shape) = input_shape {
            model = model
                .with_input_fact(0, f32::fact(shape).into())
                .map_err(|e| {
                    AiError::Onnx(format!("Failed to set input shape {:?}: {}", shape, e))
                })?;
        }

        let plan = model
            .into_optimized()
            .map_err(|e| AiError::Onnx(format!("ONNX optimization failed: {}", e)))?
            .into_runnable()
            .map_err(|e| AiError::Onnx(format!("ONNX plan compile failed: {}", e)))?;

        Ok(Self { plan })
    }

    /// Execute single-input, single-output `f32` forward pass.
    pub fn run_f32(&self, shape: &[usize], input: &[f32]) -> AiResult<Vec<f32>> {
        let outs = self.run_multi_output_f32(shape, input)?;
        outs.into_iter()
            .next()
            .ok_or_else(|| AiError::Onnx("Model returned zero output tensors".into()))
    }

    /// Execute single-input, multi-output `f32` forward pass (supports dual-head BirdNET logits + embeddings!).
    pub fn run_multi_output_f32(&self, shape: &[usize], input: &[f32]) -> AiResult<Vec<Vec<f32>>> {
        let expected: usize = shape.iter().product();
        if shape.is_empty() || shape.contains(&0) || expected != input.len() {
            return Err(AiError::InvalidInput(format!(
                "Tensor shape {:?} needs {} values, got {}",
                shape,
                expected,
                input.len()
            )));
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err(AiError::InvalidInput(
                "Input tensor contains NaN/inf values".into(),
            ));
        }
        let arr =
            tract_ndarray::ArrayD::from_shape_vec(tract_ndarray::IxDyn(shape), input.to_vec())
                .map_err(|e| {
                    AiError::InvalidInput(format!("Tensor shape {:?} mismatch: {}", shape, e))
                })?;
        let tensor: Tensor = arr.into();

        let outputs = self
            .plan
            .run(tvec!(tensor.into()))
            .map_err(|e| AiError::Onnx(format!("Inference execution failed: {}", e)))?;

        let mut results = Vec::with_capacity(outputs.len());
        for out in outputs {
            let view = out
                .to_array_view::<f32>()
                .map_err(|e| AiError::Onnx(format!("Output tensor is not f32: {}", e)))?;
            let vals: Vec<f32> = view.iter().copied().collect();
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(AiError::Onnx("Model output contains NaN/inf values".into()));
            }
            results.push(vals);
        }
        Ok(results)
    }
}

#[inline]
pub fn sigmoid(x: f32, sensitivity: f32) -> f32 {
    1.0 / (1.0 + (-x * sensitivity).exp())
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    // NaN logits are treated as -inf (zero probability) rather than
    // poisoning every output; +inf keeps only the infinite entries.
    let clean: Vec<f32> = logits
        .iter()
        .map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v })
        .collect();
    let mx = clean.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        let n_inf = clean.iter().filter(|v| **v == f32::INFINITY).count();
        if n_inf > 0 {
            return clean
                .iter()
                .map(|&v| {
                    if v == f32::INFINITY {
                        1.0 / n_inf as f32
                    } else {
                        0.0
                    }
                })
                .collect();
        }
        return vec![1.0 / clean.len() as f32; clean.len()];
    }
    let logits = &clean[..];
    let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}
