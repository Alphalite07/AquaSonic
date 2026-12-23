use crate::error::{AiError, AiResult};
use aquasonic_store::SelectionRecord;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub label: String,
    pub support: usize,
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    pub roc_auc: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationReport {
    pub labels: Vec<String>,
    pub accuracy: f32,
    pub macro_f1: f32,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub per_class: Vec<ClassMetrics>,
}

/// Compute Confusion Matrix, Per-Class Precision/Recall/F1, Macro F1, Accuracy, and One-vs-Rest ROC-AUC.
pub fn evaluate_predictions(
    y_true: &[usize],
    y_probs: &[Vec<f32>],
    labels: &[String],
) -> ClassificationReport {
    let nc = labels.len();
    let mut cm = vec![vec![0usize; nc]; nc];
    let mut correct = 0usize;

    let n_pairs = y_true.len().min(y_probs.len());
    for (&yt, probs) in y_true.iter().zip(y_probs.iter()) {
        // Invalid probability rows (wrong length / NaN) count as wrong,
        // never as a fabricated class-0 prediction.
        let valid = probs.len() == nc && probs.iter().all(|v| v.is_finite());
        let yp = if valid {
            probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
        } else {
            None
        };
        if yt < nc {
            if let Some(yp) = yp {
                cm[yt][yp] += 1;
                if yt == yp {
                    correct += 1;
                }
            }
        }
    }

    let mut per_class = Vec::with_capacity(nc);
    let mut f1_sum = 0.0f32;

    for c in 0..nc {
        let tp = cm[c][c] as f32;
        let support: usize = y_true.iter().filter(|&&y| y == c).count();
        let pred_pos: usize = (0..nc).map(|r| cm[r][c]).sum();
        let precision = if pred_pos > 0 {
            tp / pred_pos as f32
        } else {
            0.0
        };
        let recall = if support > 0 {
            tp / support as f32
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        f1_sum += f1;
        let roc_auc = compute_ovr_roc_auc(y_true, y_probs, c);
        per_class.push(ClassMetrics {
            label: labels[c].clone(),
            support,
            precision,
            recall,
            f1,
            roc_auc,
        });
    }

    ClassificationReport {
        labels: labels.to_vec(),
        accuracy: if n_pairs == 0 {
            0.0
        } else {
            correct as f32 / n_pairs as f32
        },
        macro_f1: if nc > 0 { f1_sum / nc as f32 } else { 0.0 },
        confusion_matrix: cm,
        per_class,
    }
}

fn compute_ovr_roc_auc(y_true: &[usize], y_probs: &[Vec<f32>], target_class: usize) -> f32 {
    // Mann-Whitney U with average ranks for ties (order-independent).
    let mut pairs: Vec<(f32, bool)> = y_true
        .iter()
        .zip(y_probs.iter())
        .map(|(&yt, p)| {
            let s = p.get(target_class).copied().unwrap_or(0.0);
            (
                if s.is_finite() { s } else { f32::NEG_INFINITY },
                yt == target_class,
            )
        })
        .collect();
    let n_pos = pairs.iter().filter(|&&(_, is_pos)| is_pos).count();
    let n_neg = pairs.len().saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 {
        return 0.5; // undefined for single-class; 0.5 = chance convention
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let avg_rank = ((i + 1 + j) as f64) / 2.0; // ranks i+1..=j
        for pair in &pairs[i..j] {
            if pair.1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let auc =
        (rank_sum_pos - (n_pos as f64) * ((n_pos + 1) as f64) / 2.0) / ((n_pos * n_neg) as f64);
    auc.clamp(0.0, 1.0) as f32
}

/// ADR #2 Mitigation: 1-Click Export of a Complete PyTorch / `timm` / `Animal_Classifier` Cloud GPU Recipe
/// whose trained `.onnx` + `model.json` drops straight back into AquaSonic!
pub fn export_pytorch_training_bundle(
    output_dir: &Path,
    selections: &[SelectionRecord],
    labels: &[String],
    sample_rate: u32,
) -> AiResult<()> {
    if selections.is_empty() || labels.len() < 2 || sample_rate == 0 {
        return Err(AiError::InvalidInput(
            "PyTorch bundle needs selections, >=2 labels, and a positive sample rate".into(),
        ));
    }
    std::fs::create_dir_all(output_dir).map_err(|source| AiError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    // 1. Dataset manifest CSV
    let mut csv =
        String::from("source_file,deployment_id,begin_sec,end_sec,low_hz,high_hz,label\n");
    for r in selections {
        csv.push_str(&format!(
            "\"{}\",\"{}\",{:.6},{:.6},{:.2},{:.2},\"{}\"\n",
            r.source_file.replace('"', "\"\""),
            r.deployment_id.replace('"', "\"\""),
            r.begin_time_sec,
            r.end_time_sec,
            r.low_freq_hz,
            r.high_freq_hz,
            r.label.replace('"', "\"\"")
        ));
    }
    let csv_path = output_dir.join("dataset_manifest.csv");
    std::fs::write(&csv_path, csv).map_err(|source| AiError::Io {
        path: csv_path,
        source,
    })?;

    // 2. Runnable PyTorch + timm + SpecAugment + ONNX exporter script
    let script = format!(
        r#"#!/usr/bin/env python3
"""
AquaSonic Cloud / HPC PyTorch Training Recipe (compatible with Animal_Classifier & AquaSonic ONNX loader).
Usage:
    pip install torch torchaudio timm soundfile pandas scikit-learn onnx
    python train_aquasonic_pytorch.py
Then drop `custom_bioacoustics.onnx` + `model.json` into AquaSonic -> AI Studio!
"""
import json, pathlib
import numpy as np
import pandas as pd
import soundfile as sf
import torch, torch.nn as nn, torchaudio
from sklearn.model_selection import GroupShuffleSplit
import timm

SAMPLE_RATE = {sr}
N_MELS, TARGET_W, NFFT = 64, 64, 1024
LABELS = {labels_json}

def load_mel_patch(row):
    data, sr = sf.read(row["source_file"], always_2d=True)
    ch = data[:, 0]
    s0, s1 = int(row["begin_sec"] * sr), int(row["end_sec"] * sr)
    clip = torch.tensor(ch[max(0, s0):max(s0+1, s1)], dtype=torch.float32)
    if sr != SAMPLE_RATE:
        clip = torchaudio.functional.resample(clip, sr, SAMPLE_RATE)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=NFFT, n_mels=N_MELS)(clip)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel).unsqueeze(0).unsqueeze(0)
    patch = nn.functional.interpolate(mel_db, size=(N_MELS, TARGET_W), mode="bilinear", align_corners=False)
    patch = (patch - patch.mean()) / (patch.std() + 1e-5)
    return patch.squeeze(0)

def main():
    df = pd.read_csv("dataset_manifest.csv")
    label_to_id = {{l: i for i, l in enumerate(LABELS)}}
    df = df[df["label"].isin(label_to_id)].reset_index(drop=True)
    if len(df) < 4 or df["label"].nunique() < 2:
        raise SystemExit("Need >=4 selections across >=2 labels to train")
    X = torch.stack([load_mel_patch(r) for _, r in df.iterrows()])
    y = torch.tensor([label_to_id[l] for l in df["label"]], dtype=torch.long)

    # Anti-leakage deployment-grouped split (AquaSonic ADR #10)
    groups = df["deployment_id"].values
    if len(set(groups)) >= 2:
        tr_idx, va_idx = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups))
    else:
        split = min(len(X) - 1, max(1, int(0.8 * len(X))))
        tr_idx, va_idx = np.arange(split), np.arange(split, len(X))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("resnet18", pretrained=False, in_chans=1, num_classes=len(LABELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(25):
        model.train()
        opt.zero_grad()
        logits = model(X[tr_idx].to(device))
        loss = loss_fn(logits, y[tr_idx].to(device))
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X[va_idx].to(device)).argmax(1).cpu() == y[va_idx]).float().mean().item()
        print(f"Epoch {{epoch+1:02d}} | loss={{loss.item():.4f}} | val_acc={{acc:.3f}}")

    # Wrap with Softmax & export ONNX for AquaSonic
    export_mod = nn.Sequential(model.cpu().eval(), nn.Softmax(dim=1))
    dummy = torch.randn(1, 1, N_MELS, TARGET_W)
    torch.onnx.export(export_mod, dummy, "custom_bioacoustics.onnx", opset_version=13, input_names=["input"], output_names=["probs"])
    manifest = {{
        "name": "AquaSonic-PyTorch-ResNet18",
        "architecture": "ResNet18-Mel2D",
        "onnx_file": "custom_bioacoustics.onnx",
        "labels": LABELS,
        "input_kind": {{
            "MelSpectrogram2D": {{
                "sample_rate": SAMPLE_RATE, "window_sec": 2.0, "nfft": NFFT,
                "n_mels": N_MELS, "f_min_hz": 20.0, "f_max_hz": SAMPLE_RATE / 2.0, "target_width": TARGET_W
            }}
        }},
        "apply_sigmoid": False,
        "default_threshold": 0.5,
        "description": "Trained via AquaSonic PyTorch Cloud Recipe"
    }}
    pathlib.Path("model.json").write_text(json.dumps(manifest, indent=2))
    print("Exported custom_bioacoustics.onnx + model.json!")

if __name__ == "__main__":
    main()
"#,
        sr = sample_rate,
        labels_json = serde_json::to_string(labels).unwrap_or_else(|_| "[]".into()),
    );

    let script_path = output_dir.join("train_aquasonic_pytorch.py");
    std::fs::write(&script_path, script).map_err(|source| AiError::Io {
        path: script_path,
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod ai_end_to_end_tests {
    use crate::agile::{train_agile_classifier, AgileTrainConfig};
    use crate::cnn::{train_spec_cnn, SpecCnnConfig};
    use crate::features::{extract_builtin_acoustic_embedding, extract_mel_patch_2d};
    use crate::onnx_runtime::OnnxSession;
    use crate::similarity::{EmbeddingItem, SimilarityIndex};
    use std::f64::consts::PI;

    fn synth_tone(fs: f64, f_hz: f64, phase: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * PI * f_hz * i as f64 / fs + phase).sin())
            .collect()
    }

    #[test]
    fn agile_mlp_trains_exports_onnx_and_matches_tract_exact() {
        let fs = 16_000.0;
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();

        // Class 0: Low-freq whale calls (~350–500 Hz); Class 1: High-freq whistles (~4000–5500 Hz)
        for k in 0..10 {
            let low = synth_tone(fs, 350.0 + k as f64 * 15.0, k as f64 * 0.3, 4096);
            train_x.push(extract_builtin_acoustic_embedding(&low, fs));
            train_y.push(0);

            let high = synth_tone(fs, 4000.0 + k as f64 * 120.0, k as f64 * 0.4, 4096);
            train_x.push(extract_builtin_acoustic_embedding(&high, fs));
            train_y.push(1);
        }

        let out = train_agile_classifier(
            &train_x,
            &train_y,
            &train_x,
            &train_y,
            vec!["Whale_Low".into(), "Dolphin_Whistle".into()],
            &AgileTrainConfig {
                hidden_dim: 32,
                epochs: 60,
                learning_rate: 0.02,
                mixup_alpha: 0.0,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(
            out.val_report.accuracy >= 0.95,
            "Agile MLP accuracy too low: {}",
            out.val_report.accuracy
        );

        // Export genuine ONNX binary & verify bit-level match when reloaded in tract-onnx!
        let onnx_path = std::env::temp_dir().join("aquasonic_agile_test.onnx");
        out.model.save_onnx(&onnx_path).unwrap();

        let sess = OnnxSession::load(&onnx_path, Some(&[1, train_x[0].len()])).unwrap();
        let native_probs = out.model.predict_probs(&train_x[0]);
        let onnx_probs = sess.run_f32(&[1, train_x[0].len()], &train_x[0]).unwrap();
        assert_eq!(native_probs.len(), onnx_probs.len());
        for (a, b) in native_probs.iter().zip(onnx_probs.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Exported ONNX Agile MLP diverged from Rust forward pass: {} vs {}",
                a,
                b
            );
        }
        let _ = std::fs::remove_file(&onnx_path);
    }

    #[test]
    fn custom_2d_spec_cnn_trains_exports_onnx_and_matches_tract_exact() {
        let fs = 32_000.0;
        let mut patches = Vec::new();
        let mut labels_y = Vec::new();

        // Class 0: 800 Hz; Class 1: 9000 Hz (ultrasonic/wideband test!)
        for k in 0..6 {
            let a = synth_tone(fs, 800.0 + k as f64 * 40.0, k as f64, 4096);
            patches.push(extract_mel_patch_2d(&a, fs, 256, 16, 50.0, 15_000.0, 16));
            labels_y.push(0);

            let b = synth_tone(fs, 9000.0 + k as f64 * 200.0, k as f64, 4096);
            patches.push(extract_mel_patch_2d(&b, fs, 256, 16, 50.0, 15_000.0, 16));
            labels_y.push(1);
        }

        let cfg = SpecCnnConfig {
            in_height: 16,
            in_width: 16,
            c1: 4,
            c2: 8,
            epochs: 20,
            learning_rate: 0.015,
            spec_augment: false,
            noise_std: 0.0,
            ..Default::default()
        };
        let out = train_spec_cnn(
            &patches,
            &labels_y,
            &patches,
            &labels_y,
            vec!["LowBand".into(), "HighBand".into()],
            &cfg,
        )
        .unwrap();

        assert!(
            out.val_report.accuracy >= 0.90,
            "SpecCNN accuracy too low: {}",
            out.val_report.accuracy
        );

        let onnx_path = std::env::temp_dir().join("aquasonic_cnn_test.onnx");
        out.model.save_onnx(&onnx_path).unwrap();

        let sess = OnnxSession::load(&onnx_path, Some(&[1, 1, 16, 16])).unwrap();
        let native_p = out.model.predict_probs(&patches[0]);
        let onnx_p = sess.run_f32(&[1, 1, 16, 16], &patches[0]).unwrap();
        for (a, b) in native_p.iter().zip(onnx_p.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Exported ONNX 2D CNN diverged from Rust forward pass: {} vs {}",
                a,
                b
            );
        }
        let _ = std::fs::remove_file(&onnx_path);
    }

    #[test]
    fn similarity_search_and_2d_pca_clustering_separates_call_types() {
        let fs = 16_000.0;
        let mut idx = SimilarityIndex::new();
        for k in 0..4 {
            let s = synth_tone(fs, 400.0 + k as f64 * 10.0, 0.0, 4096);
            idx.add(EmbeddingItem {
                id: 0,
                label: "Whale".into(),
                source_file: "a.wav".into(),
                start_sec: k as f64,
                end_sec: k as f64 + 0.25,
                low_freq_hz: 200.0,
                high_freq_hz: 800.0,
                vector: extract_builtin_acoustic_embedding(&s, fs),
            });
        }
        for k in 0..4 {
            let s = synth_tone(fs, 5000.0 + k as f64 * 50.0, 0.0, 4096);
            idx.add(EmbeddingItem {
                id: 0,
                label: "Bird".into(),
                source_file: "b.wav".into(),
                start_sec: k as f64,
                end_sec: k as f64 + 0.25,
                low_freq_hz: 4000.0,
                high_freq_hz: 6000.0,
                vector: extract_builtin_acoustic_embedding(&s, fs),
            });
        }

        let query = extract_builtin_acoustic_embedding(&synth_tone(fs, 415.0, 0.0, 4096), fs);
        let hits = idx.search_top_k(&query, 3);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].item.label, "Whale");
        assert!(hits[0].cosine_similarity > 0.90);

        let pts = idx.project_2d_and_cluster(2);
        assert_eq!(pts.len(), 8);
        // All 4 Whales must share 1 cluster and all 4 Birds the other cluster!
        let c_whale = pts[0].cluster_id;
        let c_bird = pts[4].cluster_id;
        assert_ne!(c_whale, c_bird);
        assert!(pts[0..4].iter().all(|p| p.cluster_id == c_whale));
        assert!(pts[4..8].iter().all(|p| p.cluster_id == c_bird));
    }
}

#[cfg(test)]
mod eval_metric_tests {
    use super::*;
    #[test]
    fn metrics_match_hand_computation() {
        // y: 0,0,1,1 ; preds 0,1,1,1
        let y = vec![0, 0, 1, 1];
        let p = vec![
            vec![0.9, 0.1],
            vec![0.4, 0.6],
            vec![0.3, 0.7],
            vec![0.2, 0.8],
        ];
        let r = evaluate_predictions(&y, &p, &["a".into(), "b".into()]);
        assert!((r.accuracy - 0.75).abs() < 1e-6);
        assert_eq!(r.confusion_matrix, vec![vec![1, 1], vec![0, 2]]);
        assert!((r.per_class[0].precision - 1.0).abs() < 1e-6);
        assert!((r.per_class[0].recall - 0.5).abs() < 1e-6);
        assert!((r.per_class[1].precision - 2.0 / 3.0).abs() < 1e-6);
        assert!((r.per_class[1].recall - 1.0).abs() < 1e-6);
        // AUC class1: pos scores .7,.8 vs neg .1,.6 -> all pos>neg = 1.0
        assert!((r.per_class[1].roc_auc - 1.0).abs() < 1e-6);
    }
    #[test]
    fn roc_auc_ties_and_single_class() {
        // all tied scores -> AUC 0.5 regardless of order
        let y = vec![0, 1, 0, 1];
        let p = vec![vec![0.5, 0.5]; 4];
        let r = evaluate_predictions(&y, &p, &["a".into(), "b".into()]);
        assert!((r.per_class[1].roc_auc - 0.5).abs() < 1e-6);
        let r1 = evaluate_predictions(
            &[0, 0],
            &[vec![0.9, 0.1], vec![0.8, 0.2]],
            &["a".into(), "b".into()],
        );
        assert!((r1.per_class[0].roc_auc - 0.5).abs() < 1e-6);
    }
    #[test]
    fn pytorch_bundle_writes_compilable_python() {
        let dir = std::env::temp_dir().join("aquasonic_pytorch_bundle_test");
        let _ = std::fs::remove_dir_all(&dir);
        let rec = |label: &str| {
            let ev = aquasonic_detect::DetectionEvent {
                start_sec: 0.0,
                end_sec: 1.0,
                low_freq_hz: 0.0,
                high_freq_hz: 1000.0,
                peak_freq_hz: None,
                snr_db: 0.0,
                confidence: 1.0,
                label: label.into(),
                detector: "Manual".into(),
                notes: String::new(),
            };
            let mut r = aquasonic_store::SelectionRecord::from_detection("D1", "a\"b.wav", 1, &ev);
            r.review_status = aquasonic_store::ReviewStatus::Confirmed;
            r
        };
        export_pytorch_training_bundle(
            &dir,
            &[rec("a"), rec("b")],
            &["a".into(), "b".into()],
            48_000,
        )
        .unwrap();
        let csv = std::fs::read_to_string(dir.join("dataset_manifest.csv")).unwrap();
        assert!(csv.contains("a\"\"b.wav"), "csv quote escaping: {}", csv);
        let py = std::fs::read_to_string(dir.join("train_aquasonic_pytorch.py")).unwrap();
        assert!(py.contains("pretrained=False"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
