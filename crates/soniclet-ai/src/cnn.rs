use crate::agile::EpochMetrics;
use crate::error::{AiError, AiResult};
use crate::eval::{evaluate_predictions, ClassificationReport};
use crate::onnx_export::export_spec_cnn_to_onnx;
use crate::onnx_runtime::softmax;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_batch_size() -> usize {
    16
}

/// Full Multi-Band 2D Spectrogram CNN Trainer config (supports 10 Hz blue whales to 250 kHz dolphins/bats!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecCnnConfig {
    pub in_height: usize, // n_mels (e.g. 32 or 64)
    pub in_width: usize,  // time frames (e.g. 32 or 64)
    pub c1: usize,        // conv1 output channels (e.g. 8 or 16)
    pub c2: usize,        // conv2 output channels (e.g. 16 or 32)
    pub epochs: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub spec_augment: bool,
    pub noise_std: f32,
    pub seed: u64,
}

impl Default for SpecCnnConfig {
    fn default() -> Self {
        Self {
            in_height: 32,
            in_width: 32,
            c1: 8,
            c2: 16,
            epochs: 25,
            batch_size: default_batch_size(),
            learning_rate: 0.006,
            weight_decay: 1e-4,
            spec_augment: true,
            noise_std: 0.05,
            seed: 1337,
        }
    }
}

/// Native Rust 2D Spectrogram CNN:
/// `Conv3x3(1->c1, pad=1) -> ReLU -> MaxPool2x2 -> Conv3x3(c1->c2, pad=1) -> ReLU -> GlobalAvgPool -> Linear -> Softmax`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecCnnModel {
    pub in_height: usize,
    pub in_width: usize,
    pub c1: usize,
    pub c2: usize,
    pub labels: Vec<String>,
    pub conv1_w: Vec<f32>, // [c1, 1, 3, 3]
    pub conv1_b: Vec<f32>, // [c1]
    pub conv2_w: Vec<f32>, // [c2, c1, 3, 3]
    pub conv2_b: Vec<f32>, // [c2]
    pub fc_w: Vec<f32>,    // [c2, nc]
    pub fc_b: Vec<f32>,    // [nc]
}

struct ForwardCache {
    c1_pre: Vec<f32>,
    p1_out: Vec<f32>,
    p1_argmax: Vec<usize>,
    c2_pre: Vec<f32>,
    gap: Vec<f32>,
    probs: Vec<f32>,
}

impl SpecCnnModel {
    fn forward_with_cache(&self, patch: &[f32]) -> ForwardCache {
        let h = self.in_height;
        let w = self.in_width;
        let ph = h / 2;
        let pw = w / 2;
        let nc = self.labels.len();

        // 1. Conv1 (1 -> c1, 3x3, pad=1) + ReLU
        let mut c1_pre = vec![0.0f32; self.c1 * h * w];
        for oc in 0..self.c1 {
            let b = self.conv1_b[oc];
            let wbase = oc * 9;
            for y in 0..h {
                for x in 0..w {
                    let mut sum = b;
                    for ky in 0..3 {
                        let iy = y as isize + ky as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..3 {
                            let ix = x as isize + kx as isize - 1;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            sum += self.conv1_w[wbase + ky * 3 + kx]
                                * patch[iy as usize * w + ix as usize];
                        }
                    }
                    c1_pre[oc * h * w + y * w + x] = sum;
                }
            }
        }
        let c1_act: Vec<f32> = c1_pre.iter().map(|&v| v.max(0.0)).collect();

        // 2. MaxPool 2x2
        let mut p1_out = vec![0.0f32; self.c1 * ph * pw];
        let mut p1_argmax = vec![0usize; self.c1 * ph * pw];
        for c in 0..self.c1 {
            let in_base = c * h * w;
            let out_base = c * ph * pw;
            for oy in 0..ph {
                for ox in 0..pw {
                    let mut best = f32::NEG_INFINITY;
                    let mut best_idx = 0usize;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let idx = in_base + (oy * 2 + dy) * w + (ox * 2 + dx);
                            if c1_act[idx] > best {
                                best = c1_act[idx];
                                best_idx = idx;
                            }
                        }
                    }
                    p1_out[out_base + oy * pw + ox] = best;
                    p1_argmax[out_base + oy * pw + ox] = best_idx;
                }
            }
        }

        // 3. Conv2 (c1 -> c2, 3x3, pad=1) + ReLU
        let mut c2_pre = vec![0.0f32; self.c2 * ph * pw];
        for oc in 0..self.c2 {
            let b = self.conv2_b[oc];
            for y in 0..ph {
                for x in 0..pw {
                    let mut sum = b;
                    for ic in 0..self.c1 {
                        let wbase = (oc * self.c1 + ic) * 9;
                        let ibase = ic * ph * pw;
                        for ky in 0..3 {
                            let iy = y as isize + ky as isize - 1;
                            if iy < 0 || iy >= ph as isize {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = x as isize + kx as isize - 1;
                                if ix < 0 || ix >= pw as isize {
                                    continue;
                                }
                                sum += self.conv2_w[wbase + ky * 3 + kx]
                                    * p1_out[ibase + iy as usize * pw + ix as usize];
                            }
                        }
                    }
                    c2_pre[oc * ph * pw + y * pw + x] = sum;
                }
            }
        }
        let c2_act: Vec<f32> = c2_pre.iter().map(|&v| v.max(0.0)).collect();

        // 4. Global Average Pooling
        let spatial = (ph * pw).max(1) as f32;
        let mut gap = vec![0.0f32; self.c2];
        for (oc, g_slot) in gap.iter_mut().enumerate().take(self.c2) {
            let base = oc * ph * pw;
            let s: f32 = c2_act[base..base + ph * pw].iter().sum();
            *g_slot = s / spatial;
        }

        // 5. Linear + Softmax
        let mut logits = self.fc_b.clone();
        for (c, &gc) in gap.iter().enumerate().take(self.c2) {
            let r = c * nc;
            for (k, logit) in logits.iter_mut().enumerate().take(nc) {
                *logit += gc * self.fc_w[r + k];
            }
        }
        let probs = softmax(&logits);

        ForwardCache {
            c1_pre,
            p1_out,
            p1_argmax,
            c2_pre,
            gap,
            probs,
        }
    }

    pub fn predict_probs(&self, patch: &[f32]) -> Vec<f32> {
        // Never panic on a wrong-length patch: zero-pad/truncate to the
        // model's geometry (training/scan paths validate strictly).
        let expected = self.in_height * self.in_width;
        if patch.len() == expected && patch.iter().all(|v| v.is_finite()) {
            return self.forward_with_cache(patch).probs;
        }
        let mut fixed = vec![0.0f32; expected];
        for (d, &s) in fixed.iter_mut().zip(patch.iter()) {
            *d = if s.is_finite() { s } else { 0.0 };
        }
        self.forward_with_cache(&fixed).probs
    }

    pub fn save_onnx(&self, path: &Path) -> AiResult<()> {
        export_spec_cnn_to_onnx(self, path)
    }
}

#[derive(Debug, Clone)]
pub struct SpecCnnOutput {
    pub model: SpecCnnModel,
    pub history: Vec<EpochMetrics>,
    pub val_report: ClassificationReport,
}

struct Grads {
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    loss: f32,
    correct: usize,
}

struct AdamBuf {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

impl AdamBuf {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32, wd: f32) {
        self.t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let c1 = 1.0 - b1.powi(self.t as i32);
        let c2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = self.m[i] / c1;
            let vh = self.v[i] / c2;
            p[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * p[i]);
        }
    }
}

/// Apply SpecAugment (random frequency & time masking) + Gaussian noise jitter to a spectrogram patch.
fn augment_patch(
    patch: &[f32],
    h: usize,
    w: usize,
    seed: u64,
    spec_aug: bool,
    noise_std: f32,
) -> Vec<f32> {
    let mut out = patch.to_vec();
    let mut s = seed.wrapping_add(1);
    let mut next_f = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 40) as f32) / ((1u32 << 24) as f32)
    };

    if noise_std > 0.0 {
        // True Gaussian noise (Box-Muller), std = noise_std.
        for v in &mut out {
            let u1 = next_f().max(1e-9);
            let u2 = next_f();
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            *v += g * noise_std;
        }
    }
    if spec_aug && h >= 8 && w >= 8 {
        // Frequency mask (up to 15% of Mel rows)
        let f_width = ((h / 7).max(1) as f32 * next_f()).round() as usize;
        let f0 = ((h - f_width) as f32 * next_f()) as usize;
        for m in f0..(f0 + f_width).min(h) {
            for x in 0..w {
                out[m * w + x] = 0.0;
            }
        }
        // Time mask (up to 15% of columns)
        let t_width = ((w / 7).max(1) as f32 * next_f()).round() as usize;
        let t0 = ((w - t_width) as f32 * next_f()) as usize;
        for m in 0..h {
            for x in t0..(t0 + t_width).min(w) {
                out[m * w + x] = 0.0;
            }
        }
    }
    out
}

fn sample_grads(model: &SpecCnnModel, patch: &[f32], target: usize, sample_weight: f32) -> Grads {
    let h = model.in_height;
    let w = model.in_width;
    let ph = h / 2;
    let pw = w / 2;
    let nc = model.labels.len();
    let cache = model.forward_with_cache(patch);

    let loss = -cache.probs[target].max(1e-12).ln() * sample_weight;
    let pred = cache
        .probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(k, _)| k)
        .unwrap_or(0);

    // 1. d_logits & FC backward (class-weighted cross-entropy)
    let mut d_logits: Vec<f32> = cache.probs.iter().map(|&p| p * sample_weight).collect();
    d_logits[target] -= sample_weight;

    let mut g_fc_w = vec![0.0f32; model.fc_w.len()];
    let mut g_fc_b = vec![0.0f32; nc];
    let mut d_gap = vec![0.0f32; model.c2];
    g_fc_b[..nc].copy_from_slice(&d_logits[..nc]);
    for c in 0..model.c2 {
        let r = c * nc;
        let mut back = 0.0;
        for k in 0..nc {
            g_fc_w[r + k] = cache.gap[c] * d_logits[k];
            back += model.fc_w[r + k] * d_logits[k];
        }
        d_gap[c] = back;
    }

    // 2. GlobalAvgPool + ReLU2 backward
    let inv_sp = 1.0 / (ph * pw).max(1) as f32;
    let mut d_c2 = vec![0.0f32; model.c2 * ph * pw];
    for (oc, &dg) in d_gap.iter().enumerate().take(model.c2) {
        let g = dg * inv_sp;
        let base = oc * ph * pw;
        for i in base..base + ph * pw {
            if cache.c2_pre[i] > 0.0 {
                d_c2[i] = g;
            }
        }
    }

    // 3. Conv2 backward
    let mut g_c2_w = vec![0.0f32; model.conv2_w.len()];
    let mut g_c2_b = vec![0.0f32; model.c2];
    let mut d_p1 = vec![0.0f32; model.c1 * ph * pw];
    for (oc, g_b) in g_c2_b.iter_mut().enumerate().take(model.c2) {
        let obase = oc * ph * pw;
        for y in 0..ph {
            for x in 0..pw {
                let go = d_c2[obase + y * pw + x];
                if go == 0.0 {
                    continue;
                }
                *g_b += go;
                for ic in 0..model.c1 {
                    let wbase = (oc * model.c1 + ic) * 9;
                    let ibase = ic * ph * pw;
                    for ky in 0..3 {
                        let iy = y as isize + ky as isize - 1;
                        if iy < 0 || iy >= ph as isize {
                            continue;
                        }
                        for kx in 0..3 {
                            let ix = x as isize + kx as isize - 1;
                            if ix < 0 || ix >= pw as isize {
                                continue;
                            }
                            let iidx = ibase + iy as usize * pw + ix as usize;
                            let widx = wbase + ky * 3 + kx;
                            g_c2_w[widx] += go * cache.p1_out[iidx];
                            d_p1[iidx] += go * model.conv2_w[widx];
                        }
                    }
                }
            }
        }
    }

    // 4. MaxPool + ReLU1 backward
    let mut d_c1 = vec![0.0f32; model.c1 * h * w];
    for i in 0..d_p1.len() {
        let src_idx = cache.p1_argmax[i];
        if cache.c1_pre[src_idx] > 0.0 {
            d_c1[src_idx] += d_p1[i];
        }
    }

    // 5. Conv1 backward
    let mut g_c1_w = vec![0.0f32; model.conv1_w.len()];
    let mut g_c1_b = vec![0.0f32; model.c1];
    for (oc, g_b) in g_c1_b.iter_mut().enumerate().take(model.c1) {
        let obase = oc * h * w;
        let wbase = oc * 9;
        for y in 0..h {
            for x in 0..w {
                let go = d_c1[obase + y * w + x];
                if go == 0.0 {
                    continue;
                }
                *g_b += go;
                for ky in 0..3 {
                    let iy = y as isize + ky as isize - 1;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = x as isize + kx as isize - 1;
                        if ix < 0 || ix >= w as isize {
                            continue;
                        }
                        g_c1_w[wbase + ky * 3 + kx] += go * patch[iy as usize * w + ix as usize];
                    }
                }
            }
        }
    }

    Grads {
        conv1_w: g_c1_w,
        conv1_b: g_c1_b,
        conv2_w: g_c2_w,
        conv2_b: g_c2_b,
        fc_w: g_fc_w,
        fc_b: g_fc_b,
        loss,
        correct: usize::from(pred == target),
    }
}

/// Train a full 2D Spectrogram CNN natively in parallel Rust (Rayon + exact backprop + AdamW + SpecAugment).
pub fn train_spec_cnn(
    train_patches: &[Vec<f32>],
    train_y: &[usize],
    val_patches: &[Vec<f32>],
    val_y: &[usize],
    labels: Vec<String>,
    cfg: &SpecCnnConfig,
) -> AiResult<SpecCnnOutput> {
    let expected_len = cfg.in_height.checked_mul(cfg.in_width).unwrap_or(0);
    if train_patches.is_empty()
        || train_patches.len() != train_y.len()
        || val_patches.len() != val_y.len()
        || labels.len() < 2
        || cfg.in_height < 2
        || cfg.in_width < 2
        || cfg.c1 == 0
        || cfg.c2 == 0
        || cfg.epochs == 0
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || !cfg.noise_std.is_finite()
        || cfg.noise_std < 0.0
        || train_patches
            .iter()
            .chain(val_patches.iter())
            .any(|p| p.len() != expected_len || p.iter().any(|v| !v.is_finite()))
        || train_y
            .iter()
            .chain(val_y.iter())
            .any(|&y| y >= labels.len())
    {
        return Err(AiError::Training(format!(
            "Invalid CNN training input: need >=2 classes, valid config, and patches of length {} ({}x{})",
            expected_len, cfg.in_height, cfg.in_width
        )));
    }
    {
        let mut present = vec![false; labels.len()];
        for &y in train_y {
            present[y] = true;
        }
        if present.iter().filter(|&&p| p).count() < 2 {
            return Err(AiError::Training(
                "CNN training data contains a single class".into(),
            ));
        }
    }

    let mut seed = cfg.seed;
    let mut rand_w = |fan_in: usize, n: usize| -> Vec<f32> {
        let scale = (2.0 / fan_in.max(1) as f32).sqrt();
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };

    let nc = labels.len();
    let mut model = SpecCnnModel {
        in_height: cfg.in_height,
        in_width: cfg.in_width,
        c1: cfg.c1,
        c2: cfg.c2,
        labels: labels.clone(),
        conv1_w: rand_w(9, cfg.c1 * 9),
        conv1_b: vec![0.0; cfg.c1],
        conv2_w: rand_w(cfg.c1 * 9, cfg.c2 * cfg.c1 * 9),
        conv2_b: vec![0.0; cfg.c2],
        fc_w: rand_w(cfg.c2, cfg.c2 * nc),
        fc_b: vec![0.0; nc],
    };

    let mut opt_c1w = AdamBuf::new(model.conv1_w.len());
    let mut opt_c1b = AdamBuf::new(model.conv1_b.len());
    let mut opt_c2w = AdamBuf::new(model.conv2_w.len());
    let mut opt_c2b = AdamBuf::new(model.conv2_b.len());
    let mut opt_fcw = AdamBuf::new(model.fc_w.len());
    let mut opt_fcb = AdamBuf::new(model.fc_b.len());

    let h = cfg.in_height;
    let w = cfg.in_width;
    let eval_x = if val_patches.is_empty() {
        train_patches
    } else {
        val_patches
    };
    let eval_y = if val_y.is_empty() { train_y } else { val_y };
    let mut history = Vec::with_capacity(cfg.epochs);

    // Inverse-frequency class weights for imbalanced bioacoustic species
    let mut counts = vec![0usize; nc];
    for &y in train_y {
        if y < nc {
            counts[y] += 1;
        }
    }
    let n_train = train_patches.len();
    let n_f = n_train as f32;
    let class_weights: Vec<f32> = (0..nc)
        .map(|c| {
            if counts[c] > 0 {
                (n_f / (nc as f32 * counts[c] as f32)).clamp(0.25, 4.0)
            } else {
                1.0
            }
        })
        .collect();
    let batch_size = cfg.batch_size.clamp(1, n_train);

    for epoch in 0..cfg.epochs {
        let prog = epoch as f32 / cfg.epochs.max(1) as f32;
        let lr =
            cfg.learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

        // Deterministic per-epoch Fisher-Yates shuffle
        let mut indices: Vec<usize> = (0..n_train).collect();
        let mut shuf_state = cfg.seed ^ (epoch as u64);
        for i in (1..n_train).rev() {
            shuf_state = shuf_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((shuf_state >> 33) as usize) % (i + 1);
            indices.swap(i, j);
        }

        let mut t_loss = 0.0f32;
        let mut t_ok = 0usize;

        for batch in indices.chunks(batch_size) {
            // Parallel forward + exact backprop across mini-batch samples using Rayon (sequential on wasm32)
            #[cfg(not(target_arch = "wasm32"))]
            let batch_iter = batch.par_iter().copied();
            #[cfg(target_arch = "wasm32")]
            let batch_iter = batch.iter().copied();

            let per_sample: Vec<Grads> = batch_iter
                .map(|idx| {
                    let sample_seed = cfg.seed.wrapping_add((epoch as u64) * 9973 + idx as u64);
                    let patch = augment_patch(
                        &train_patches[idx],
                        h,
                        w,
                        sample_seed,
                        cfg.spec_augment,
                        cfg.noise_std,
                    );
                    let target = train_y[idx];
                    sample_grads(&model, &patch, target, class_weights[target])
                })
                .collect();

            // Average gradients over mini-batch & update via AdamW
            let b_f = batch.len() as f32;
            let mut c1w = vec![0.0f32; model.conv1_w.len()];
            let mut c1b = vec![0.0f32; model.conv1_b.len()];
            let mut c2w = vec![0.0f32; model.conv2_w.len()];
            let mut c2b = vec![0.0f32; model.conv2_b.len()];
            let mut fcw = vec![0.0f32; model.fc_w.len()];
            let mut fcb = vec![0.0f32; model.fc_b.len()];

            for g in per_sample {
                t_loss += g.loss / n_f;
                t_ok += g.correct;
                for (a, b) in c1w.iter_mut().zip(g.conv1_w) {
                    *a += b / b_f;
                }
                for (a, b) in c1b.iter_mut().zip(g.conv1_b) {
                    *a += b / b_f;
                }
                for (a, b) in c2w.iter_mut().zip(g.conv2_w) {
                    *a += b / b_f;
                }
                for (a, b) in c2b.iter_mut().zip(g.conv2_b) {
                    *a += b / b_f;
                }
                for (a, b) in fcw.iter_mut().zip(g.fc_w) {
                    *a += b / b_f;
                }
                for (a, b) in fcb.iter_mut().zip(g.fc_b) {
                    *a += b / b_f;
                }
            }

            opt_c1w.step(&mut model.conv1_w, &c1w, lr, cfg.weight_decay);
            opt_c1b.step(&mut model.conv1_b, &c1b, lr, 0.0);
            opt_c2w.step(&mut model.conv2_w, &c2w, lr, cfg.weight_decay);
            opt_c2b.step(&mut model.conv2_b, &c2b, lr, 0.0);
            opt_fcw.step(&mut model.fc_w, &fcw, lr, cfg.weight_decay);
            opt_fcb.step(&mut model.fc_b, &fcb, lr, 0.0);
        }

        // Validation evaluation
        let mut v_loss = 0.0f32;
        let mut v_ok = 0usize;
        for (p, &y) in eval_x.iter().zip(eval_y.iter()) {
            let probs = model.predict_probs(p);
            v_loss -= probs[y].max(1e-12).ln() / eval_x.len() as f32;
            let pred = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
                .unwrap_or(0);
            if pred == y {
                v_ok += 1;
            }
        }

        history.push(EpochMetrics {
            epoch: epoch + 1,
            train_loss: t_loss,
            val_loss: v_loss,
            train_acc: t_ok as f32 / n_f,
            val_acc: v_ok as f32 / eval_x.len().max(1) as f32,
        });
    }

    let val_probs: Vec<Vec<f32>> = eval_x.iter().map(|x| model.predict_probs(x)).collect();
    let val_report = evaluate_predictions(eval_y, &val_probs, &labels);

    Ok(SpecCnnOutput {
        model,
        history,
        val_report,
    })
}

#[cfg(test)]
mod grad_tests {
    use super::*;
    #[test]
    fn cnn_backprop_matches_finite_differences() {
        let cfg = SpecCnnConfig {
            in_height: 8,
            in_width: 8,
            c1: 2,
            c2: 3,
            epochs: 1,
            ..Default::default()
        };
        let patches: Vec<Vec<f32>> = (0..4)
            .map(|k| {
                (0..64)
                    .map(|i| ((i * 7 + k * 13) % 17) as f32 / 17.0 - 0.5)
                    .collect()
            })
            .collect();
        let y = vec![0, 1, 0, 1];
        let out = train_spec_cnn(
            &patches,
            &y,
            &patches,
            &y,
            vec!["a".into(), "b".into()],
            &cfg,
        )
        .unwrap();
        let mut model = out.model;
        let patch = &patches[1];
        let target = 1usize;
        let loss = |m: &SpecCnnModel| -m.predict_probs(patch)[target].max(1e-12).ln();
        let grads = sample_grads(&model, patch, target, 1.0);
        let eps = 1e-3f32;
        // conv1_w[0], conv2_w[5], fc_w[0]
        for (name, analytic, getset) in [
            ("conv1_w", grads.conv1_w[0], 0usize),
            ("conv2_w", grads.conv2_w[5], 1usize),
            ("fc_w", grads.fc_w[0], 2usize),
        ] {
            let orig = match getset {
                0 => model.conv1_w[0],
                1 => model.conv2_w[5],
                _ => model.fc_w[0],
            };
            match getset {
                0 => model.conv1_w[0] = orig + eps,
                1 => model.conv2_w[5] = orig + eps,
                _ => model.fc_w[0] = orig + eps,
            }
            let lp = loss(&model);
            match getset {
                0 => model.conv1_w[0] = orig - eps,
                1 => model.conv2_w[5] = orig - eps,
                _ => model.fc_w[0] = orig - eps,
            }
            let lm = loss(&model);
            match getset {
                0 => model.conv1_w[0] = orig,
                1 => model.conv2_w[5] = orig,
                _ => model.fc_w[0] = orig,
            }
            let numeric = (lp - lm) / (2.0 * eps);
            assert!(
                (analytic - numeric).abs() < 5e-3,
                "{} analytic {} numeric {}",
                name,
                analytic,
                numeric
            );
        }
    }
    #[test]
    fn cnn_rejects_single_class_and_ragged() {
        let cfg = SpecCnnConfig {
            in_height: 4,
            in_width: 4,
            ..Default::default()
        };
        let p = vec![vec![0.0; 16], vec![0.0; 16]];
        assert!(
            train_spec_cnn(&p, &[0, 0], &p, &[0, 0], vec!["a".into(), "b".into()], &cfg).is_err()
        );
        let ragged = vec![vec![0.0; 16], vec![0.0; 3]];
        assert!(train_spec_cnn(
            &ragged,
            &[0, 1],
            &ragged,
            &[0, 1],
            vec!["a".into(), "b".into()],
            &cfg
        )
        .is_err());
    }
    #[test]
    fn spec_augment_masks_stay_in_bounds() {
        let patch = vec![1.0f32; 64];
        for seed in 0..50u64 {
            let out = augment_patch(&patch, 8, 8, seed, true, 0.0);
            assert_eq!(out.len(), 64);
            assert!(out.iter().all(|v| *v == 0.0 || *v == 1.0));
        }
    }
}
