use crate::error::{AiError, AiResult};
use crate::eval::{evaluate_predictions, ClassificationReport};
use crate::onnx_export::export_agile_mlp_to_onnx;
use crate::onnx_runtime::softmax;
use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_batch_size() -> usize {
    16
}

/// Raven-Intelligence-style Few-Shot "Agile Modeling" configuration (trains in < 1 s on CPU!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgileTrainConfig {
    /// Hidden layer width (`0` = Linear Probe; `64` or `128` = 2-Layer ReLU MLP).
    pub hidden_dim: usize,
    pub epochs: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub label_smoothing: f32,
    pub mixup_alpha: f32,
    /// Inverted dropout rate on hidden activations (0 = off).
    #[serde(default)]
    pub dropout: f32,
    pub class_weighted: bool,
    pub seed: u64,
}

impl Default for AgileTrainConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 64,
            epochs: 80,
            batch_size: default_batch_size(),
            learning_rate: 0.008,
            weight_decay: 1e-3,
            label_smoothing: 0.05,
            mixup_alpha: 0.2,
            dropout: 0.0,
            class_weighted: true,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_loss: f32,
    pub train_acc: f32,
    pub val_acc: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgileModel {
    pub input_dim: usize,
    pub labels: Vec<String>,
    /// Optional hidden layer weights `[input_dim, hidden_dim]` (row-major).
    pub w1: Option<Vec<f32>>,
    pub b1: Option<Vec<f32>>,
    /// Output layer weights `[prev_dim, num_classes]` (row-major).
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

impl AgileModel {
    pub fn predict_logits(&self, emb: &[f32]) -> Vec<f32> {
        let nc = self.labels.len();
        if let (Some(ref w1), Some(ref b1)) = (&self.w1, &self.b1) {
            let hid = b1.len();
            let mut h = b1.clone();
            for (i, &val) in emb.iter().enumerate().take(self.input_dim.min(emb.len())) {
                let xi = if val.is_finite() { val } else { 0.0 };
                let row = i * hid;
                for (j, hj) in h.iter_mut().enumerate().take(hid) {
                    *hj += xi * w1.get(row + j).copied().unwrap_or(0.0);
                }
            }
            for v in &mut h {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            let mut out = self.b_out.clone();
            for (j, &hj) in h.iter().enumerate().take(hid) {
                let row = j * nc;
                for (c, out_c) in out.iter_mut().enumerate().take(nc) {
                    *out_c += hj * self.w_out.get(row + c).copied().unwrap_or(0.0);
                }
            }
            out
        } else {
            let mut out = self.b_out.clone();
            for (i, &val) in emb.iter().enumerate().take(self.input_dim.min(emb.len())) {
                let xi = if val.is_finite() { val } else { 0.0 };
                let row = i * nc;
                for (c, out_c) in out.iter_mut().enumerate().take(nc) {
                    *out_c += xi * self.w_out.get(row + c).copied().unwrap_or(0.0);
                }
            }
            out
        }
    }

    pub fn predict_probs(&self, emb: &[f32]) -> Vec<f32> {
        softmax(&self.predict_logits(emb))
    }

    pub fn save_onnx(&self, path: &Path) -> AiResult<()> {
        export_agile_mlp_to_onnx(self, path)
    }
}

#[derive(Debug, Clone)]
pub struct AgileTrainOutput {
    pub model: AgileModel,
    pub history: Vec<EpochMetrics>,
    pub val_report: ClassificationReport,
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    fn next_gamma(&mut self, shape: f32) -> f32 {
        // Marsaglia-Tsang
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0);
            return g * self.next_f32().max(1e-9).powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.next_f32().max(1e-9);
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }
    fn next_beta(&mut self, alpha: f32) -> f32 {
        let a = self.next_gamma(alpha);
        let b = self.next_gamma(alpha);
        if a + b <= 0.0 {
            0.5
        } else {
            a / (a + b)
        }
    }
    fn next_usize(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n.max(1)
    }
}

struct AdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

impl AdamW {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32, wd: f32) {
        self.t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bias1 = 1.0 - b1.powi(self.t as i32);
        let bias2 = 1.0 - b2.powi(self.t as i32);

        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bias1;
            let v_hat = self.v[i] / bias2;
            params[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * params[i]);
        }
    }
}

/// Train a Raven-Intelligence-style Few-Shot Agile Classifier (Linear Probe or 2-Layer ReLU MLP)
/// directly on acoustic or BirdNET embeddings using AdamW + Cosine LR + Mixup + Class Weighting.
pub fn train_agile_classifier(
    train_x: &[Vec<f32>],
    train_y: &[usize],
    val_x: &[Vec<f32>],
    val_y: &[usize],
    labels: Vec<String>,
    cfg: &AgileTrainConfig,
) -> AiResult<AgileTrainOutput> {
    if train_x.is_empty() || train_x.len() != train_y.len() || labels.len() < 2 {
        return Err(AiError::Training(
            "Need at least 2 classes and non-empty matching train_x / train_y samples".into(),
        ));
    }
    if val_x.len() != val_y.len() {
        return Err(AiError::Training("val_x / val_y length mismatch".into()));
    }
    if cfg.epochs == 0
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || !cfg.label_smoothing.is_finite()
        || !(0.0..1.0).contains(&cfg.label_smoothing)
        || !cfg.mixup_alpha.is_finite()
        || cfg.mixup_alpha < 0.0
        || !cfg.dropout.is_finite()
        || !(0.0..1.0).contains(&cfg.dropout)
    {
        return Err(AiError::Training(format!(
            "Invalid Agile config: {:?}",
            cfg
        )));
    }
    let in_dim = train_x[0].len();
    if in_dim == 0
        || train_x
            .iter()
            .chain(val_x.iter())
            .any(|x| x.len() != in_dim || x.iter().any(|v| !v.is_finite()))
        || train_y
            .iter()
            .chain(val_y.iter())
            .any(|&y| y >= labels.len())
    {
        return Err(AiError::Training(
            "Ragged/non-finite embeddings or label index out of range".into(),
        ));
    }
    {
        let mut present = vec![false; labels.len()];
        for &y in train_y {
            present[y] = true;
        }
        if present.iter().filter(|&&p| p).count() < 2 {
            return Err(AiError::Training(
                "Training data contains a single class: classifier cannot learn a boundary".into(),
            ));
        }
    }
    let nc = labels.len();
    let mut rng = Rng(cfg.seed);

    // Inverse-frequency class weighting for imbalanced rare-species datasets
    let mut counts = vec![0usize; nc];
    for &y in train_y {
        if y < nc {
            counts[y] += 1;
        }
    }
    let total_f = train_y.len() as f32;
    let class_weights: Vec<f32> = (0..nc)
        .map(|c| {
            if cfg.class_weighted && counts[c] > 0 {
                (total_f / (nc as f32 * counts[c] as f32)).clamp(0.25, 4.0)
            } else {
                1.0
            }
        })
        .collect();

    // He/Xavier weight initialization
    let (mut w1, mut b1, prev_dim) = if cfg.hidden_dim > 0 {
        let scale = (2.0 / in_dim as f32).sqrt();
        let w: Vec<f32> = (0..(in_dim * cfg.hidden_dim))
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect();
        (Some(w), Some(vec![0.0f32; cfg.hidden_dim]), cfg.hidden_dim)
    } else {
        (None, None, in_dim)
    };

    let out_scale = (1.0 / prev_dim as f32).sqrt();
    let mut w_out: Vec<f32> = (0..(prev_dim * nc))
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
        .collect();
    let mut b_out = vec![0.0f32; nc];

    let mut opt_w1 = w1.as_ref().map(|w| AdamW::new(w.len()));
    let mut opt_b1 = b1.as_ref().map(|b| AdamW::new(b.len()));
    let mut opt_w_out = AdamW::new(w_out.len());
    let mut opt_b_out = AdamW::new(b_out.len());

    let mut history = Vec::with_capacity(cfg.epochs);
    let eval_x = if val_x.is_empty() { train_x } else { val_x };
    let eval_y = if val_y.is_empty() { train_y } else { val_y };

    let n_train = train_x.len();
    let batch_size = cfg.batch_size.clamp(1, n_train);
    let inv_n = 1.0 / n_train as f32;

    for epoch in 0..cfg.epochs {
        // Cosine annealing LR schedule
        let prog = epoch as f32 / cfg.epochs.max(1) as f32;
        let lr =
            cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

        // Deterministic per-epoch Fisher-Yates shuffle
        let mut indices: Vec<usize> = (0..n_train).collect();
        let mut shuf_rng = Rng(cfg.seed ^ (epoch as u64));
        for i in (1..n_train).rev() {
            let j = shuf_rng.next_usize(i + 1);
            indices.swap(i, j);
        }

        let mut train_loss = 0.0f32;
        let mut train_ok = 0usize;

        for batch in indices.chunks(batch_size) {
            let mut dw1 = w1.as_ref().map(|w| vec![0.0f32; w.len()]);
            let mut db1 = b1.as_ref().map(|b| vec![0.0f32; b.len()]);
            let mut dw_out = vec![0.0f32; w_out.len()];
            let mut db_out = vec![0.0f32; b_out.len()];
            let inv_b = 1.0 / batch.len() as f32;

            for &idx in batch {
                // Optional Mixup augmentation
                let (x_sample, target_probs, sample_w) =
                    if cfg.mixup_alpha > 0.0 && n_train > 2 && rng.next_f32() < 0.5 {
                        let j = rng.next_usize(n_train);
                        // True Mixup: lambda ~ Beta(alpha, alpha), folded to >= 0.5
                        let lam = rng.next_beta(cfg.mixup_alpha).max(0.5);
                        let mut x_mix = vec![0.0f32; in_dim];
                        for d in 0..in_dim {
                            x_mix[d] = lam * train_x[idx][d] + (1.0 - lam) * train_x[j][d];
                        }
                        let smooth = cfg.label_smoothing;
                        let mut tgt = vec![smooth / nc as f32; nc];
                        tgt[train_y[idx]] += lam * (1.0 - smooth);
                        tgt[train_y[j]] += (1.0 - lam) * (1.0 - smooth);
                        let w = lam * class_weights[train_y[idx]]
                            + (1.0 - lam) * class_weights[train_y[j]];
                        (x_mix, tgt, w)
                    } else {
                        let smooth = cfg.label_smoothing;
                        let mut tgt = vec![smooth / nc as f32; nc];
                        tgt[train_y[idx]] += 1.0 - smooth;
                        (train_x[idx].clone(), tgt, class_weights[train_y[idx]])
                    };

                // Forward
                let (hid_pre, hid_act, drop_mask, logits) =
                    if let (Some(ref mw1), Some(ref mb1)) = (&w1, &b1) {
                        let hid = mb1.len();
                        let mut pre = mb1.clone();
                        for (i, &xi) in x_sample.iter().enumerate().take(in_dim) {
                            let r = i * hid;
                            for (j, pre_j) in pre.iter_mut().enumerate().take(hid) {
                                *pre_j += xi * mw1[r + j];
                            }
                        }
                        let mut act: Vec<f32> = pre.iter().map(|&v| v.max(0.0)).collect();
                        let mut drop_mask = vec![1.0f32; act.len()];
                        if cfg.dropout > 0.0 {
                            let keep = 1.0 - cfg.dropout;
                            for (v, m) in act.iter_mut().zip(drop_mask.iter_mut()) {
                                if rng.next_f32() < keep {
                                    *v /= keep;
                                    *m = 1.0 / keep;
                                } else {
                                    *v = 0.0;
                                    *m = 0.0;
                                }
                            }
                        }
                        let mut out = b_out.clone();
                        for (j, &aj) in act.iter().enumerate().take(hid) {
                            let r = j * nc;
                            for (c, out_c) in out.iter_mut().enumerate().take(nc) {
                                *out_c += aj * w_out[r + c];
                            }
                        }
                        (Some(pre), Some(act), Some(drop_mask), out)
                    } else {
                        let mut out = b_out.clone();
                        for (i, &xi) in x_sample.iter().enumerate().take(in_dim) {
                            let r = i * nc;
                            for (c, out_c) in out.iter_mut().enumerate().take(nc) {
                                *out_c += xi * w_out[r + c];
                            }
                        }
                        (None, None, None, out)
                    };

                let probs = softmax(&logits);
                let mut loss = 0.0f32;
                for c in 0..nc {
                    loss -= target_probs[c] * probs[c].max(1e-12).ln();
                }
                train_loss += loss * sample_w * inv_n;

                let pred_cls = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, _)| k)
                    .unwrap_or(0);
                if pred_cls == train_y[idx] {
                    train_ok += 1;
                }

                // Backward: d_logits = sample_w * (probs - target_probs) / B
                let d_logits: Vec<f32> = (0..nc)
                    .map(|c| (probs[c] - target_probs[c]) * sample_w * inv_b)
                    .collect();

                if let (Some(ref pre), Some(ref act), Some(ref mut g_w1), Some(ref mut g_b1)) =
                    (&hid_pre, &hid_act, &mut dw1, &mut db1)
                {
                    let hid = pre.len();
                    let mut d_act = vec![0.0f32; hid];
                    for j in 0..hid {
                        let aj = act[j];
                        let r = j * nc;
                        let mut back = 0.0;
                        for c in 0..nc {
                            dw_out[r + c] += aj * d_logits[c];
                            back += w_out[r + c] * d_logits[c];
                        }
                        let mask = drop_mask.as_ref().map(|m| m[j]).unwrap_or(1.0);
                        d_act[j] = if pre[j] > 0.0 { back * mask } else { 0.0 };
                    }
                    for c in 0..nc {
                        db_out[c] += d_logits[c];
                    }
                    for j in 0..hid {
                        g_b1[j] += d_act[j];
                    }
                    for (i, &xi) in x_sample.iter().enumerate().take(in_dim) {
                        let r = i * hid;
                        for (j, &da) in d_act.iter().enumerate().take(hid) {
                            g_w1[r + j] += xi * da;
                        }
                    }
                } else {
                    for c in 0..nc {
                        db_out[c] += d_logits[c];
                    }
                    for (i, &xi) in x_sample.iter().enumerate().take(in_dim) {
                        let r = i * nc;
                        for (c, &dl) in d_logits.iter().enumerate().take(nc) {
                            dw_out[r + c] += xi * dl;
                        }
                    }
                }
            }

            // AdamW parameter update per mini-batch
            if let (Some(ref mut mw1), Some(ref g), Some(ref mut opt)) =
                (&mut w1, &dw1, &mut opt_w1)
            {
                opt.step(mw1, g, lr, cfg.weight_decay);
            }
            if let (Some(ref mut mb1), Some(ref g), Some(ref mut opt)) =
                (&mut b1, &db1, &mut opt_b1)
            {
                opt.step(mb1, g, lr, 0.0);
            }
            opt_w_out.step(&mut w_out, &dw_out, lr, cfg.weight_decay);
            opt_b_out.step(&mut b_out, &db_out, lr, 0.0);
        }

        // Quick validation check
        let snapshot = AgileModel {
            input_dim: in_dim,
            labels: labels.clone(),
            w1: w1.clone(),
            b1: b1.clone(),
            w_out: w_out.clone(),
            b_out: b_out.clone(),
        };
        let mut val_loss = 0.0f32;
        let mut val_ok = 0usize;
        for (x, &y) in eval_x.iter().zip(eval_y.iter()) {
            let p = snapshot.predict_probs(x);
            val_loss -= p[y].max(1e-12).ln() / eval_x.len() as f32;
            let pred = p
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
                .unwrap_or(0);
            if pred == y {
                val_ok += 1;
            }
        }

        history.push(EpochMetrics {
            epoch: epoch + 1,
            train_loss,
            val_loss,
            train_acc: train_ok as f32 / train_x.len() as f32,
            val_acc: val_ok as f32 / eval_x.len().max(1) as f32,
        });
    }

    let model = AgileModel {
        input_dim: in_dim,
        labels: labels.clone(),
        w1,
        b1,
        w_out,
        b_out,
    };

    let val_probs: Vec<Vec<f32>> = eval_x.iter().map(|x| model.predict_probs(x)).collect();
    let val_report = evaluate_predictions(eval_y, &val_probs, &labels);

    Ok(AgileTrainOutput {
        model,
        history,
        val_report,
    })
}

#[cfg(test)]
mod agile_tests {
    use super::*;
    fn data() -> (Vec<Vec<f32>>, Vec<usize>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for k in 0..20 {
            x.push(vec![1.0 + k as f32 * 0.01, 0.0, 0.1]);
            y.push(0);
            x.push(vec![0.0, 1.0 + k as f32 * 0.01, 0.1]);
            y.push(1);
        }
        (x, y)
    }
    #[test]
    fn agile_learns_deterministic_and_fast() {
        let (x, y) = data();
        let cfg = AgileTrainConfig {
            hidden_dim: 16,
            epochs: 60,
            dropout: 0.1,
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let a = train_agile_classifier(&x, &y, &x, &y, vec!["a".into(), "b".into()], &cfg).unwrap();
        let elapsed = t0.elapsed();
        println!("agile 40x3 hidden16 60ep: {:?}", elapsed);
        let b = train_agile_classifier(&x, &y, &x, &y, vec!["a".into(), "b".into()], &cfg).unwrap();
        assert_eq!(
            a.model.w_out, b.model.w_out,
            "same seed must be deterministic"
        );
        assert!(a.val_report.accuracy >= 0.95);
        assert!(a.history.last().unwrap().train_loss < a.history.first().unwrap().train_loss);
    }
    #[test]
    fn agile_rejects_bad_inputs() {
        let (x, y) = data();
        let cfg = AgileTrainConfig::default();
        assert!(train_agile_classifier(
            &x,
            &vec![0; y.len()],
            &x,
            &y,
            vec!["a".into(), "b".into()],
            &cfg
        )
        .is_err());
        let mut bad = x.clone();
        bad[0][0] = f32::NAN;
        assert!(
            train_agile_classifier(&bad, &y, &x, &y, vec!["a".into(), "b".into()], &cfg).is_err()
        );
        let mut badcfg = cfg.clone();
        badcfg.epochs = 0;
        assert!(
            train_agile_classifier(&x, &y, &x, &y, vec!["a".into(), "b".into()], &badcfg).is_err()
        );
    }
}
