use crate::error::{AiError, AiResult};
use crate::features::{extract_builtin_acoustic_embedding, extract_mel_patch_2d, resample_linear};
use crate::manifest::{ModelInputKind, ModelManifest};
use crate::onnx_runtime::{sigmoid, OnnxSession};
use aquasonic_detect::DetectionEvent;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f32::consts::PI;

/// Cornell BirdNET Geo-Temporal Species Range Filter (Lat, Lon, Week-of-Year + optional Species Checklist).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoTemporalFilter {
    pub latitude_deg: f32,
    pub longitude_deg: f32,
    /// Week of year in `1..=48` (BirdNET convention: 4 weeks per month).
    pub week: u8,
    pub min_species_occurrence_prob: f32,
    /// Optional explicit checklist of allowed species labels (e.g., regional marine/bird fauna list).
    pub allowed_species: Option<HashSet<String>>,
}

impl GeoTemporalFilter {
    /// Compute BirdNET meta-model 4D input vector `[lat, lon, cos(week), sin(week)]` if a meta `.onnx` is supplied.
    pub fn meta_input_vec(&self) -> [f32; 4] {
        let w = (self.week.clamp(1, 48) as f32) / 48.0 * 2.0 * PI;
        [self.latitude_deg, self.longitude_deg, w.cos(), w.sin()]
    }

    pub fn validate(&self) -> AiResult<()> {
        if !self.latitude_deg.is_finite()
            || !(-90.0..=90.0).contains(&self.latitude_deg)
            || !self.longitude_deg.is_finite()
            || !(-180.0..=180.0).contains(&self.longitude_deg)
            || !(1..=48).contains(&self.week)
            || !self.min_species_occurrence_prob.is_finite()
            || !(0.0..=1.0).contains(&self.min_species_occurrence_prob)
        {
            return Err(AiError::InvalidInput(
                "Geo-temporal filter: lat/lon/week/min_prob out of range".into(),
            ));
        }
        Ok(())
    }

    pub fn allows_label(&self, label: &str, meta_probs: Option<&[f32]>, class_idx: usize) -> bool {
        if let Some(ref set) = self.allowed_species {
            if !set.contains(label) {
                return false;
            }
        }
        if let Some(mp) = meta_probs {
            match mp.get(class_idx) {
                Some(&p) if p >= self.min_species_occurrence_prob => {}
                // Missing/out-of-range meta probability must not silently allow.
                _ => return false,
            }
        }
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BirdNetScanConfig {
    pub overlap_sec: f64,
    pub min_confidence: f32,
    pub top_k_per_window: usize,
    pub sigmoid_sensitivity: f32,
    pub geo_filter: Option<GeoTemporalFilter>,
}

impl Default for BirdNetScanConfig {
    fn default() -> Self {
        Self {
            overlap_sec: 0.5,
            min_confidence: 0.25,
            top_k_per_window: 3,
            sigmoid_sensitivity: 1.0,
            geo_filter: None,
        }
    }
}

/// Slide any ONNX bioacoustics model (BirdNET v2.4, Perch, Animal_Classifier, Triton NNet, or AquaSonic-trained)
/// across an audio buffer and return standardized detections + optional extracted embeddings!
pub fn scan_audio_with_onnx(
    samples: &[f64],
    sample_rate: f64,
    session: &OnnxSession,
    manifest: &ModelManifest,
    cfg: &BirdNetScanConfig,
    meta_session: Option<&OnnxSession>,
) -> AiResult<(Vec<DetectionEvent>, Vec<Vec<f32>>)> {
    manifest.validate()?;
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(AiError::InvalidInput(
            "Scan: empty audio or invalid sample rate".into(),
        ));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(AiError::InvalidInput(
            "Scan: audio contains NaN/inf samples".into(),
        ));
    }
    if !cfg.min_confidence.is_finite()
        || !(0.0..=1.0).contains(&cfg.min_confidence)
        || cfg.top_k_per_window == 0
        || !cfg.sigmoid_sensitivity.is_finite()
        || cfg.sigmoid_sensitivity <= 0.0
        || !cfg.overlap_sec.is_finite()
        || cfg.overlap_sec < 0.0
    {
        return Err(AiError::InvalidInput(
            "Scan: invalid confidence/top_k/sensitivity/overlap".into(),
        ));
    }
    if let Some(gf) = &cfg.geo_filter {
        gf.validate()?;
        if meta_session.is_none() && gf.allowed_species.is_none() {
            return Err(AiError::InvalidInput(
                "Geo-temporal filter set but no meta-model session or checklist supplied: it would silently filter nothing".into(),
            ));
        }
    }
    let (win_sec, low_f, high_f) = match manifest.input_kind {
        ModelInputKind::Waveform1D {
            sample_rate: sr,
            window_sec,
        } => (window_sec, 0.0, (sr as f64 * 0.5).min(15_000.0)),
        ModelInputKind::MelSpectrogram2D {
            window_sec,
            f_min_hz,
            f_max_hz,
            ..
        } => (window_sec, f_min_hz, f_max_hz),
        ModelInputKind::AcousticEmbedding1D { window_sec, .. } => {
            (window_sec, 0.0, sample_rate * 0.5)
        }
    };

    let win_samples = (win_sec * sample_rate).round().max(64.0) as usize;
    if cfg.overlap_sec >= win_sec {
        return Err(AiError::InvalidInput(format!(
            "Scan: overlap {}s must be < window {}s",
            cfg.overlap_sec, win_sec
        )));
    }
    let hop_sec = win_sec - cfg.overlap_sec;
    let hop_samples = (hop_sec * sample_rate).round().max(32.0) as usize;

    // Optional BirdNET Geo-Temporal meta-model precomputation
    let meta_probs: Option<Vec<f32>> = match (&cfg.geo_filter, meta_session) {
        (Some(gf), Some(ms)) => {
            let inp = gf.meta_input_vec();
            Some(
                ms.run_f32(&[1, 4], &inp)
                    .map_err(|e| AiError::Onnx(format!("Geo-temporal meta-model failed: {}", e)))?,
            )
        }
        _ => None,
    };

    let mut events = Vec::new();
    let mut embeddings = Vec::new();
    let mut pos = 0usize;

    while pos < samples.len() {
        let end = (pos + win_samples).min(samples.len());
        let mut chunk = samples[pos..end].to_vec();
        if chunk.len() < win_samples {
            if chunk.len() < win_samples / 3 {
                break;
            }
            chunk.resize(win_samples, 0.0);
        }

        let (shape, tensor_data) = match manifest.input_kind {
            ModelInputKind::Waveform1D {
                sample_rate: target_sr,
                window_sec,
            } => {
                let target_len = (target_sr as f64 * window_sec).round() as usize;
                let mut resampled = resample_linear(&chunk, sample_rate, target_sr as f64);
                resampled.resize(target_len, 0.0);
                (vec![1usize, target_len], resampled)
            }
            ModelInputKind::MelSpectrogram2D {
                sample_rate: target_sr,
                nfft,
                n_mels,
                f_min_hz,
                f_max_hz,
                target_width,
                ..
            } => {
                let eff_sr = if target_sr > 0 {
                    target_sr as f64
                } else {
                    sample_rate
                };
                let resampled_f64: Vec<f64> = if (eff_sr - sample_rate).abs() > 1.0 {
                    resample_linear(&chunk, sample_rate, eff_sr)
                        .into_iter()
                        .map(|v| v as f64)
                        .collect()
                } else {
                    chunk.clone()
                };
                let patch = extract_mel_patch_2d(
                    &resampled_f64,
                    eff_sr,
                    nfft,
                    n_mels,
                    f_min_hz,
                    f_max_hz,
                    target_width,
                );
                (vec![1usize, 1, n_mels, target_width], patch)
            }
            ModelInputKind::AcousticEmbedding1D { dim, .. } => {
                if dim != crate::features::BUILTIN_EMBEDDING_DIM {
                    return Err(AiError::InvalidInput(format!(
                        "Embedding model expects dim {}, built-in extractor provides {}: refusing to silently pad/truncate",
                        dim,
                        crate::features::BUILTIN_EMBEDDING_DIM
                    )));
                }
                let e = extract_builtin_acoustic_embedding(&chunk, sample_rate);
                (vec![1usize, dim], e)
            }
        };

        let outs = session.run_multi_output_f32(&shape, &tensor_data)?;
        let raw_scores = outs
            .first()
            .ok_or_else(|| AiError::Onnx("Model returned zero output tensors".into()))?;
        if raw_scores.len() != manifest.labels.len() {
            return Err(AiError::Onnx(format!(
                "Model output has {} scores but manifest has {} labels: refusing to fabricate class names",
                raw_scores.len(),
                manifest.labels.len()
            )));
        }
        if outs.len() > 1 {
            embeddings.push(outs[1].clone());
        } else {
            embeddings.push(extract_builtin_acoustic_embedding(&chunk, sample_rate));
        }

        let mut ranked: Vec<(usize, f32)> = raw_scores
            .iter()
            .enumerate()
            .map(|(idx, &val)| {
                let p = if manifest.apply_sigmoid {
                    sigmoid(val, cfg.sigmoid_sensitivity)
                } else {
                    val
                };
                (idx, p)
            })
            .filter(|&(_, p)| p >= cfg.min_confidence)
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let start_sec = pos as f64 / sample_rate;
        let end_sec = (pos + win_samples).min(samples.len()) as f64 / sample_rate;

        for (idx, prob) in ranked.into_iter().take(cfg.top_k_per_window) {
            let label = manifest.labels[idx].clone();
            if let Some(ref gf) = cfg.geo_filter {
                if !gf.allows_label(&label, meta_probs.as_deref(), idx) {
                    continue;
                }
            }
            events.push(DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: low_f,
                high_freq_hz: high_f,
                peak_freq_hz: None,
                snr_db: 0.0,
                confidence: prob as f64,
                label,
                detector: format!("ONNX:{}", manifest.name),
                notes: format!("p={:.3}", prob),
            });
        }

        pos += hop_samples;
    }

    Ok((events, embeddings))
}

#[cfg(test)]
mod scan_tests {
    use super::*;
    use crate::agile::{train_agile_classifier, AgileModel, AgileTrainConfig};
    use crate::features::BUILTIN_EMBEDDING_DIM;
    fn tiny_model() -> (OnnxSession, ModelManifest, std::path::PathBuf) {
        // Train a real Agile model on synthetic embeddings, export ONNX,
        // scan with it: exercises the full pipeline without BirdNET weights.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for k in 0..10 {
            let mut a = vec![0.0f32; BUILTIN_EMBEDDING_DIM];
            a[0] = 1.0 + k as f32 * 0.01;
            let mut b = vec![0.0f32; BUILTIN_EMBEDDING_DIM];
            b[1] = 1.0 + k as f32 * 0.01;
            x.push(a);
            y.push(0);
            x.push(b);
            y.push(1);
        }
        let out = train_agile_classifier(
            &x,
            &y,
            &x,
            &y,
            vec!["Low".into(), "High".into()],
            &AgileTrainConfig {
                hidden_dim: 0,
                epochs: 40,
                mixup_alpha: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let path = std::env::temp_dir().join("aquasonic_scan_test.onnx");
        out.model.save_onnx(&path).unwrap();
        let sess = OnnxSession::load(&path, Some(&[1, BUILTIN_EMBEDDING_DIM])).unwrap();
        let man = ModelManifest {
            name: "tiny".into(),
            architecture: "Agile".into(),
            onnx_file: "tiny.onnx".into(),
            labels: vec!["Low".into(), "High".into()],
            input_kind: ModelInputKind::AcousticEmbedding1D {
                dim: BUILTIN_EMBEDDING_DIM,
                window_sec: 1.0,
                sample_rate: 16_000,
            },
            apply_sigmoid: false,
            default_threshold: 0.5,
            description: String::new(),
        };
        (sess, man, path)
    }
    #[test]
    fn scan_pipeline_and_validation() {
        let (sess, man, path) = tiny_model();
        let fs = 16_000.0;
        let tone: Vec<f64> = (0..32_000)
            .map(|i| (2.0 * std::f64::consts::PI * 500.0 * i as f64 / fs).sin())
            .collect();
        let cfg = BirdNetScanConfig {
            overlap_sec: 0.0,
            min_confidence: 0.0,
            ..Default::default()
        };
        let (events, embs) = scan_audio_with_onnx(&tone, fs, &sess, &man, &cfg, None).unwrap();
        assert_eq!(embs.len(), 2);
        assert!(!events.is_empty());
        assert!(events.iter().all(|e| e.label == "Low" || e.label == "High"));
        // label-count mismatch must error, not fabricate
        let mut bad = man.clone();
        bad.labels.push("Extra".into());
        assert!(scan_audio_with_onnx(&tone, fs, &sess, &bad, &cfg, None).is_err());
        // geo filter without meta/checklist must error, not silently pass
        let mut gcfg = cfg.clone();
        gcfg.geo_filter = Some(GeoTemporalFilter {
            latitude_deg: 13.0,
            longitude_deg: 80.0,
            week: 24,
            min_species_occurrence_prob: 0.03,
            allowed_species: None,
        });
        assert!(scan_audio_with_onnx(&tone, fs, &sess, &man, &gcfg, None).is_err());
        // checklist filter works without meta model
        gcfg.geo_filter.as_mut().unwrap().allowed_species =
            Some(["Low".to_string()].into_iter().collect());
        let (ev2, _) = scan_audio_with_onnx(&tone, fs, &sess, &man, &gcfg, None).unwrap();
        assert!(ev2.iter().all(|e| e.label == "Low"));
        let _ = std::fs::remove_file(path);
        let _ = AgileModel {
            input_dim: 1,
            labels: vec![],
            w1: None,
            b1: None,
            w_out: vec![],
            b_out: vec![],
        };
    }
}
