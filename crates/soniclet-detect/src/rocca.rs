//! PAMGuard ROCCA (Real-time Odontocete Call Classification Algorithm — Oswald et al. 2007/2013).
//!
//! Extracts 50 standardized frequency-contour measurements from `WhistleContour` and provides a
//! deterministic pure-Rust Random Forest classifier for whistle- and encounter-level odontocete ID.

use crate::pamguard::WhistleContour;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Standardized 50 ROCCA contour feature names (Oswald et al., 2007, 2013).
pub const FEATURE_NAMES: [&str; 50] = [
    "freq_beg_hz",
    "freq_end_hz",
    "freq_min_hz",
    "freq_max_hz",
    "freq_mean_hz",
    "freq_median_hz",
    "freq_std_hz",
    "freq_q1_hz",
    "freq_q2_hz",
    "freq_q3_hz",
    "freq_iqr_hz",
    "freq_range_hz",
    "freq_max_min_ratio",
    "freq_beg_end_ratio",
    "freq_beg_min_ratio",
    "freq_end_min_ratio",
    "freq_max_beg_ratio",
    "freq_max_end_ratio",
    "duration_sec",
    "slope_mean_hz_s",
    "slope_abs_mean_hz_s",
    "slope_pos_mean_hz_s",
    "slope_neg_mean_hz_s",
    "slope_pos_neg_ratio",
    "slope_max_hz_s",
    "slope_min_hz_s",
    "slope_std_hz_s",
    "slope_beg_hz_s",
    "slope_end_hz_s",
    "slope_q1_hz_s",
    "slope_q2_hz_s",
    "slope_q3_hz_s",
    "slope_q4_hz_s",
    "pct_sweep_up",
    "pct_sweep_down",
    "pct_sweep_flat",
    "inflection_count",
    "inflection_rate_per_s",
    "infl_dt_min_s",
    "infl_dt_max_s",
    "infl_dt_mean_s",
    "infl_dt_std_s",
    "infl_dt_median_s",
    "step_up_count",
    "step_down_count",
    "step_total_count",
    "step_up_dur_frac",
    "step_down_dur_frac",
    "freq_rel_pos_min",
    "freq_rel_pos_max",
];

/// 50 standardized ROCCA whistle contour features.
#[derive(Debug, Clone, PartialEq)]
pub struct RoccaFeatures {
    pub values: [f64; 50],
}

impl Serialize for RoccaFeatures {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.values.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for RoccaFeatures {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Vec::<f64>::deserialize(deserializer)?;
        if v.len() != 50 {
            return Err(serde::de::Error::invalid_length(v.len(), &"50 ROCCA features"));
        }
        let mut values = [0.0_f64; 50];
        values.copy_from_slice(&v);
        Ok(Self { values })
    }
}

/// Extract all 50 standardized ROCCA features from a `WhistleContour`.
pub fn extract_rocca_50_features(contour: &WhistleContour) -> RoccaFeatures {
    let mut vals = [0.0_f64; 50];
    let pts = &contour.points_time_freq;
    if pts.is_empty() {
        return RoccaFeatures { values: vals };
    }

    let n = pts.len();
    let t0 = pts.first().map(|p| p.0).unwrap_or(0.0);
    let t1 = pts.last().map(|p| p.0).unwrap_or(t0);
    let dur = (t1 - t0).max(1e-6);

    let freqs: Vec<f64> = pts.iter().map(|p| p.1).collect();
    let f_beg = freqs[0];
    let f_end = freqs[n - 1];

    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut f_min = f64::INFINITY;
    let mut f_max = f64::NEG_INFINITY;
    for (i, &f) in freqs.iter().enumerate() {
        if f < f_min {
            f_min = f;
            min_idx = i;
        }
        if f > f_max {
            f_max = f;
            max_idx = i;
        }
    }
    let f_mean = freqs.iter().sum::<f64>() / n as f64;
    let f_var = freqs.iter().map(|&f| (f - f_mean).powi(2)).sum::<f64>() / n as f64;
    let f_std = f_var.sqrt();

    let mut sorted_f = freqs.clone();
    sorted_f.sort_by(|a, b| a.total_cmp(b));
    let q1 = quantile_sorted(&sorted_f, 0.25);
    let q2 = quantile_sorted(&sorted_f, 0.50);
    let q3 = quantile_sorted(&sorted_f, 0.75);
    let f_range = (f_max - f_min).max(0.0);

    // Local slopes, sweeps, steps, and inflections
    let mut slopes = Vec::with_capacity(n.saturating_sub(1));
    let mut pos_slopes = Vec::new();
    let mut neg_slopes = Vec::new();
    let mut n_up = 0usize;
    let mut n_down = 0usize;
    let mut n_flat = 0usize;
    let mut step_up = 0usize;
    let mut step_down = 0usize;
    let mut step_up_dur = 0.0_f64;
    let mut step_down_dur = 0.0_f64;
    let mut infl_times = Vec::new();
    let mut prev_sign = 0i8;

    let flat_thresh = 100.0; // Hz/s
    let step_thresh = 5_000.0; // Hz/s sudden frequency step

    for i in 1..n {
        let dt = (pts[i].0 - pts[i - 1].0).max(1e-6);
        let df = pts[i].1 - pts[i - 1].1;
        let sl = df / dt;
        slopes.push(sl);

        if sl > flat_thresh {
            n_up += 1;
            pos_slopes.push(sl);
        } else if sl < -flat_thresh {
            n_down += 1;
            neg_slopes.push(sl);
        } else {
            n_flat += 1;
        }

        if sl > step_thresh {
            step_up += 1;
            step_up_dur += dt;
        } else if sl < -step_thresh {
            step_down += 1;
            step_down_dur += dt;
        }

        let sign = if sl > flat_thresh {
            1
        } else if sl < -flat_thresh {
            -1
        } else {
            0
        };
        if sign != 0 && prev_sign != 0 && sign != prev_sign {
            infl_times.push(pts[i - 1].0);
        }
        if sign != 0 {
            prev_sign = sign;
        }
    }

    let ns = slopes.len().max(1) as f64;
    let slope_mean = slopes.iter().sum::<f64>() / ns;
    let slope_abs_mean = slopes.iter().map(|s| s.abs()).sum::<f64>() / ns;
    let slope_pos_mean = if pos_slopes.is_empty() {
        0.0
    } else {
        pos_slopes.iter().sum::<f64>() / pos_slopes.len() as f64
    };
    let slope_neg_mean = if neg_slopes.is_empty() {
        0.0
    } else {
        neg_slopes.iter().sum::<f64>() / neg_slopes.len() as f64
    };
    let slope_pos_neg_ratio = if slope_neg_mean.abs() > 1e-6 {
        slope_pos_mean / slope_neg_mean.abs()
    } else if slope_pos_mean > 0.0 {
        10.0
    } else {
        0.0
    };
    let slope_max = slopes.iter().copied().fold(0.0_f64, f64::max);
    let slope_min = slopes.iter().copied().fold(0.0_f64, f64::min);
    let slope_std = (slopes
        .iter()
        .map(|s| (s - slope_mean).powi(2))
        .sum::<f64>()
        / ns)
        .sqrt();
    let slope_beg = slopes.first().copied().unwrap_or(0.0);
    let slope_end = slopes.last().copied().unwrap_or(0.0);

    let quarter_slope = |q_idx: usize| -> f64 {
        if slopes.is_empty() {
            return 0.0;
        }
        let a = (q_idx * slopes.len()) / 4;
        let b = (((q_idx + 1) * slopes.len()) / 4).max(a + 1).min(slopes.len());
        slopes[a..b].iter().sum::<f64>() / (b - a) as f64
    };

    // Inter-inflection intervals
    let mut infl_dts = Vec::new();
    for w in infl_times.windows(2) {
        infl_dts.push((w[1] - w[0]).max(0.0));
    }
    let (infl_dt_min, infl_dt_max, infl_dt_mean, infl_dt_std, infl_dt_med) = if infl_dts.is_empty() {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let mut sd = infl_dts.clone();
        sd.sort_by(|a, b| a.total_cmp(b));
        let mean = sd.iter().sum::<f64>() / sd.len() as f64;
        let std = (sd.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sd.len() as f64).sqrt();
        (sd[0], sd[sd.len() - 1], mean, std, quantile_sorted(&sd, 0.5))
    };

    let safe_div = |a: f64, b: f64| -> f64 {
        if b.abs() > 1e-6 {
            a / b
        } else {
            0.0
        }
    };

    vals[0] = f_beg;
    vals[1] = f_end;
    vals[2] = f_min;
    vals[3] = f_max;
    vals[4] = f_mean;
    vals[5] = q2;
    vals[6] = f_std;
    vals[7] = q1;
    vals[8] = q2;
    vals[9] = q3;
    vals[10] = (q3 - q1).max(0.0);
    vals[11] = f_range;
    vals[12] = safe_div(f_max, f_min);
    vals[13] = safe_div(f_beg, f_end);
    vals[14] = safe_div(f_beg, f_min);
    vals[15] = safe_div(f_end, f_min);
    vals[16] = safe_div(f_max, f_beg);
    vals[17] = safe_div(f_max, f_end);
    vals[18] = dur;
    vals[19] = slope_mean;
    vals[20] = slope_abs_mean;
    vals[21] = slope_pos_mean;
    vals[22] = slope_neg_mean;
    vals[23] = slope_pos_neg_ratio;
    vals[24] = slope_max;
    vals[25] = slope_min;
    vals[26] = slope_std;
    vals[27] = slope_beg;
    vals[28] = slope_end;
    vals[29] = quarter_slope(0);
    vals[30] = quarter_slope(1);
    vals[31] = quarter_slope(2);
    vals[32] = quarter_slope(3);
    vals[33] = 100.0 * (n_up as f64 / ns);
    vals[34] = 100.0 * (n_down as f64 / ns);
    vals[35] = 100.0 * (n_flat as f64 / ns);
    vals[36] = infl_times.len() as f64;
    vals[37] = infl_times.len() as f64 / dur;
    vals[38] = infl_dt_min;
    vals[39] = infl_dt_max;
    vals[40] = infl_dt_mean;
    vals[41] = infl_dt_std;
    vals[42] = infl_dt_med;
    vals[43] = step_up as f64;
    vals[44] = step_down as f64;
    vals[45] = (step_up + step_down) as f64;
    vals[46] = (step_up_dur / dur).clamp(0.0, 1.0);
    vals[47] = (step_down_dur / dur).clamp(0.0, 1.0);
    vals[48] = ((pts[min_idx].0 - t0) / dur).clamp(0.0, 1.0);
    vals[49] = ((pts[max_idx].0 - t0) / dur).clamp(0.0, 1.0);

    RoccaFeatures { values: vals }
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let i0 = idx.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let frac = idx - i0 as f64;
    sorted[i0] + (sorted[i1] - sorted[i0]) * frac
}

/// Hyperparameters for deterministic pure-Rust ROCCA Random Forest training.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RoccaRfConfig {
    pub num_trees: usize,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub features_per_split: usize,
    pub seed: u64,
}

impl Default for RoccaRfConfig {
    fn default() -> Self {
        Self {
            num_trees: 31,
            max_depth: 6,
            min_samples_leaf: 2,
            features_per_split: 7, // sqrt(50) ~ 7
            seed: 2027_0101,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum DecisionNode {
    Leaf {
        probs: Vec<f64>,
    },
    Split {
        feature_idx: usize,
        threshold: f64,
        left: Box<DecisionNode>,
        right: Box<DecisionNode>,
    },
}

/// Deterministic pure-Rust Random Forest classifier over 50 ROCCA contour features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoccaRandomForest {
    pub class_names: Vec<String>,
    trees: Vec<DecisionNode>,
}

/// Single-whistle ROCCA prediction result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoccaPrediction {
    pub predicted_class: String,
    pub class_index: usize,
    pub probabilities: Vec<f64>,
}

/// Encounter-level ROCCA aggregation (majority vote + mean posterior probabilities).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoccaEncounterResult {
    pub predicted_class: String,
    pub class_index: usize,
    pub vote_counts: Vec<usize>,
    pub mean_probabilities: Vec<f64>,
    pub whistle_predictions: Vec<RoccaPrediction>,
}

/// Train a deterministic pure-Rust ROCCA Random Forest on extracted 50-feature vectors.
pub fn train_rocca_rf(
    features: &[RoccaFeatures],
    labels: &[usize],
    class_names: Vec<String>,
    cfg: &RoccaRfConfig,
) -> RoccaRandomForest {
    let n_classes = class_names.len().max(1);
    let n = features.len().min(labels.len());
    if n == 0 {
        return RoccaRandomForest {
            class_names,
            trees: vec![DecisionNode::Leaf {
                probs: vec![1.0 / n_classes as f64; n_classes],
            }],
        };
    }

    let mut rng = LcgRng::new(cfg.seed);
    let num_trees = cfg.num_trees.clamp(1, 200);
    let max_depth = cfg.max_depth.clamp(1, 16);
    let min_leaf = cfg.min_samples_leaf.max(1);
    let mtry = cfg.features_per_split.clamp(1, 50);

    let mut trees = Vec::with_capacity(num_trees);
    for _ in 0..num_trees {
        // Bootstrap sample with replacement
        let mut bag = Vec::with_capacity(n);
        for _ in 0..n {
            bag.push(rng.next_usize(n));
        }
        let tree = build_tree(
            features,
            labels,
            &bag,
            n_classes,
            0,
            max_depth,
            min_leaf,
            mtry,
            &mut rng,
        );
        trees.push(tree);
    }

    RoccaRandomForest { class_names, trees }
}

/// Predict class and posterior probabilities for a single whistle's 50 ROCCA features.
pub fn predict_whistle(rf: &RoccaRandomForest, feat: &RoccaFeatures) -> RoccaPrediction {
    rf.predict_whistle(feat)
}

/// Classify an encounter (multiple whistles) via majority vote + mean posterior probabilities.
pub fn classify_encounter(
    rf: &RoccaRandomForest,
    contours: &[WhistleContour],
) -> Option<RoccaEncounterResult> {
    rf.classify_encounter(contours)
}

impl RoccaRandomForest {
    /// Predict class and posterior probabilities for a single whistle.
    pub fn predict_whistle(&self, feat: &RoccaFeatures) -> RoccaPrediction {
        let nc = self.class_names.len().max(1);
        let mut probs = vec![0.0_f64; nc];
        if !self.trees.is_empty() {
            for tree in &self.trees {
                let lp = eval_tree(tree, &feat.values);
                for (dst, &src) in probs.iter_mut().zip(lp.iter()) {
                    *dst += src;
                }
            }
            let inv = 1.0 / self.trees.len() as f64;
            for p in &mut probs {
                *p *= inv;
            }
        }
        let (class_index, _) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        let predicted_class = self
            .class_names
            .get(class_index)
            .cloned()
            .unwrap_or_else(|| format!("Class_{}", class_index));
        RoccaPrediction {
            predicted_class,
            class_index,
            probabilities: probs,
        }
    }

    /// Classify a multi-whistle encounter via majority vote with mean-posterior tie breaking.
    pub fn classify_encounter(&self, contours: &[WhistleContour]) -> Option<RoccaEncounterResult> {
        if contours.is_empty() || self.class_names.is_empty() {
            return None;
        }
        let nc = self.class_names.len();
        let mut vote_counts = vec![0usize; nc];
        let mut mean_probs = vec![0.0_f64; nc];
        let mut whistle_predictions = Vec::with_capacity(contours.len());

        for c in contours {
            let feat = extract_rocca_50_features(c);
            let pred = self.predict_whistle(&feat);
            if pred.class_index < nc {
                vote_counts[pred.class_index] += 1;
            }
            for (dst, &p) in mean_probs.iter_mut().zip(pred.probabilities.iter()) {
                *dst += p;
            }
            whistle_predictions.push(pred);
        }
        let inv = 1.0 / contours.len() as f64;
        for p in &mut mean_probs {
            *p *= inv;
        }
        let (class_index, _) = (0..nc)
            .map(|c| (c, (vote_counts[c], mean_probs[c])))
            .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then_with(|| a.1 .1.total_cmp(&b.1 .1)))
            .unwrap_or((0, (0, 0.0)));
        Some(RoccaEncounterResult {
            predicted_class: self.class_names[class_index].clone(),
            class_index,
            vote_counts,
            mean_probabilities: mean_probs,
            whistle_predictions,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tree(
    features: &[RoccaFeatures],
    labels: &[usize],
    indices: &[usize],
    n_classes: usize,
    depth: usize,
    max_depth: usize,
    min_leaf: usize,
    mtry: usize,
    rng: &mut LcgRng,
) -> DecisionNode {
    let probs = class_probs(labels, indices, n_classes);
    let pure = probs.iter().any(|&p| p >= 0.999999);
    if depth >= max_depth || indices.len() <= min_leaf * 2 || pure {
        return DecisionNode::Leaf { probs };
    }

    // Sample `mtry` candidate feature indices without replacement
    let mut feat_pool: Vec<usize> = (0..50).collect();
    for i in 0..mtry.min(50) {
        let j = i + rng.next_usize(50 - i);
        feat_pool.swap(i, j);
    }

    let parent_gini = gini_from_probs(&probs);
    let mut best_gain = 0.0_f64;
    let mut best_feat = 0usize;
    let mut best_thresh = 0.0_f64;

    for &f_idx in &feat_pool[..mtry.min(50)] {
        let mut vals: Vec<f64> = indices.iter().map(|&idx| features[idx].values[f_idx]).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        if vals.last().copied().unwrap_or(0.0) - vals.first().copied().unwrap_or(0.0) < 1e-12 {
            continue;
        }
        // Test up to 8 quantile thresholds for fast deterministic splitting
        for q in 1..=8 {
            let thresh = quantile_sorted(&vals, q as f64 / 9.0);
            let mut l_counts = vec![0usize; n_classes];
            let mut r_counts = vec![0usize; n_classes];
            let mut n_l = 0usize;
            let mut n_r = 0usize;
            for &idx in indices {
                let c = labels[idx].min(n_classes - 1);
                if features[idx].values[f_idx] <= thresh {
                    l_counts[c] += 1;
                    n_l += 1;
                } else {
                    r_counts[c] += 1;
                    n_r += 1;
                }
            }
            if n_l < min_leaf || n_r < min_leaf {
                continue;
            }
            let g_l = gini_from_counts(&l_counts, n_l);
            let g_r = gini_from_counts(&r_counts, n_r);
            let weighted = (n_l as f64 * g_l + n_r as f64 * g_r) / indices.len() as f64;
            let gain = parent_gini - weighted;
            if gain > best_gain {
                best_gain = gain;
                best_feat = f_idx;
                best_thresh = thresh;
            }
        }
    }

    if best_gain <= 1e-9 {
        return DecisionNode::Leaf { probs };
    }

    let mut left_idx = Vec::new();
    let mut right_idx = Vec::new();
    for &idx in indices {
        if features[idx].values[best_feat] <= best_thresh {
            left_idx.push(idx);
        } else {
            right_idx.push(idx);
        }
    }
    if left_idx.is_empty() || right_idx.is_empty() {
        return DecisionNode::Leaf { probs };
    }

    DecisionNode::Split {
        feature_idx: best_feat,
        threshold: best_thresh,
        left: Box::new(build_tree(
            features, labels, &left_idx, n_classes, depth + 1, max_depth, min_leaf, mtry, rng,
        )),
        right: Box::new(build_tree(
            features, labels, &right_idx, n_classes, depth + 1, max_depth, min_leaf, mtry, rng,
        )),
    }
}

fn eval_tree<'a>(node: &'a DecisionNode, x: &[f64; 50]) -> &'a [f64] {
    match node {
        DecisionNode::Leaf { probs } => probs,
        DecisionNode::Split {
            feature_idx,
            threshold,
            left,
            right,
        } => {
            if x[*feature_idx] <= *threshold {
                eval_tree(left, x)
            } else {
                eval_tree(right, x)
            }
        }
    }
}

fn class_probs(labels: &[usize], indices: &[usize], n_classes: usize) -> Vec<f64> {
    let mut counts = vec![0usize; n_classes];
    for &idx in indices {
        counts[labels[idx].min(n_classes - 1)] += 1;
    }
    let inv = 1.0 / indices.len().max(1) as f64;
    counts.into_iter().map(|c| c as f64 * inv).collect()
}

fn gini_from_probs(probs: &[f64]) -> f64 {
    1.0 - probs.iter().map(|&p| p * p).sum::<f64>()
}

fn gini_from_counts(counts: &[usize], total: usize) -> f64 {
    let inv = 1.0 / total.max(1) as f64;
    1.0 - counts.iter().map(|&c| (c as f64 * inv).powi(2)).sum::<f64>()
}

struct LcgRng(u64);
impl LcgRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        ((self.next_u64() >> 16) as usize) % bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DetectionEvent;
    use std::f64::consts::PI;

    fn make_contour(pts: Vec<(f64, f64)>) -> WhistleContour {
        let start_f = pts.first().unwrap().1;
        let end_f = pts.last().unwrap().1;
        let min_f = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_f = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let dur = pts.last().unwrap().0 - pts.first().unwrap().0;
        WhistleContour {
            points_time_freq: pts.clone(),
            start_freq_hz: start_f,
            end_freq_hz: end_f,
            min_freq_hz: min_f,
            max_freq_hz: max_f,
            duration_sec: dur,
            mean_slope_hz_per_sec: (end_f - start_f) / dur.max(1e-6),
            inflection_points: 0,
            event: DetectionEvent {
                start_sec: pts.first().unwrap().0,
                end_sec: pts.last().unwrap().0,
                low_freq_hz: min_f,
                high_freq_hz: max_f,
                peak_freq_hz: Some(0.5 * (min_f + max_f)),
                snr_db: 15.0,
                confidence: 0.9,
                label: "Whistle".into(),
                detector: "Synth".into(),
                notes: String::new(),
            },
        }
    }

    #[test]
    fn rocca_50_features_and_rf_separate_sousa_vs_tursiops_above_90_pct() {
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();
        let mut test_sousa = Vec::new();
        let mut test_tursiops = Vec::new();

        for i in 0..30usize {
            let jitter = (i as f64 - 15.0) * 60.0;
            // Sousa plumbea: lower frequency (3-7 kHz), gentle rising/flat contour, few inflections
            let sousa_pts: Vec<(f64, f64)> = (0..25)
                .map(|k| {
                    let t = k as f64 * 0.025;
                    let f = 3500.0 + jitter + 2600.0 * (t / 0.6);
                    (t, f)
                })
                .collect();
            let c_sousa = make_contour(sousa_pts);

            // Tursiops aduncus: higher frequency (7-16 kHz), strong sinusoidal FM with 3+ inflections
            let turs_pts: Vec<(f64, f64)> = (0..30)
                .map(|k| {
                    let t = k as f64 * 0.025;
                    let f = 11_000.0 + jitter + 3500.0 * (2.0 * PI * 2.5 * t).sin();
                    (t, f)
                })
                .collect();
            let c_turs = make_contour(turs_pts);

            if i < 20 {
                train_x.push(extract_rocca_50_features(&c_sousa));
                train_y.push(0usize);
                train_x.push(extract_rocca_50_features(&c_turs));
                train_y.push(1usize);
            } else {
                test_sousa.push(c_sousa);
                test_tursiops.push(c_turs);
            }
        }

        let rf = train_rocca_rf(
            &train_x,
            &train_y,
            vec!["Sousa plumbea".into(), "Tursiops aduncus".into()],
            &RoccaRfConfig::default(),
        );

        let mut correct = 0usize;
        let total = test_sousa.len() + test_tursiops.len();
        for c in &test_sousa {
            let pred = predict_whistle(&rf, &extract_rocca_50_features(c));
            if pred.class_index == 0 {
                correct += 1;
            }
        }
        for c in &test_tursiops {
            let pred = predict_whistle(&rf, &extract_rocca_50_features(c));
            if pred.class_index == 1 {
                correct += 1;
            }
        }
        let acc = correct as f64 / total as f64;
        assert!(acc >= 0.90, "Expected ROCCA RF accuracy >= 90%, got {:.1}%", acc * 100.0);

        let enc_s = classify_encounter(&rf, &test_sousa).unwrap();
        assert_eq!(enc_s.predicted_class, "Sousa plumbea");
        let enc_t = classify_encounter(&rf, &test_tursiops).unwrap();
        assert_eq!(enc_t.predicted_class, "Tursiops aduncus");

        // Verify all 50 features are finite
        assert_eq!(FEATURE_NAMES.len(), 50);
        assert!(train_x[0].values.iter().all(|v| v.is_finite()));
    }
}
