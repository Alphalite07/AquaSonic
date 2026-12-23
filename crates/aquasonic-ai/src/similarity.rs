use crate::error::{AiError, AiResult};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingItem {
    pub id: usize,
    pub label: String,
    pub source_file: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarityHit {
    pub index: usize,
    pub cosine_similarity: f32,
    pub item: EmbeddingItem,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPoint2D {
    pub index: usize,
    pub x: f32,
    pub y: f32,
    pub cluster_id: usize,
    pub label: String,
    pub start_sec: f64,
}

/// Raven-Intelligence Similarity Search + Triton `ClusterTool` Unsupervised 2D PCA & K-Means++ Index.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimilarityIndex {
    pub items: Vec<EmbeddingItem>,
}

impl SimilarityIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, mut item: EmbeddingItem) {
        for v in &mut item.vector {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        normalize_l2(&mut item.vector);
        item.id = self.items.len();
        self.items.push(item);
    }

    /// Parallel cosine-similarity vector search returning top-K closest acoustic events.
    pub fn search_top_k(&self, query: &[f32], top_k: usize) -> Vec<SimilarityHit> {
        if self.items.is_empty() || query.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut q: Vec<f32> = query
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        normalize_l2(&mut q);
        if q.iter().all(|&v| v == 0.0) {
            return Vec::new();
        }

        #[cfg(not(target_arch = "wasm32"))]
        let item_iter = self.items.par_iter().enumerate();
        #[cfg(target_arch = "wasm32")]
        let item_iter = self.items.iter().enumerate();
        let mut scored: Vec<(usize, f32)> = item_iter
            .map(|(idx, item)| (idx, dot(&q, &item.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        scored
            .into_iter()
            .take(top_k)
            .map(|(idx, sim)| SimilarityHit {
                index: idx,
                cosine_similarity: sim,
                item: self.items[idx].clone(),
            })
            .collect()
    }

    /// Project all indexed embeddings to 2D via exact Power-Iteration PCA + K-Means++ clustering.
    pub fn project_2d_and_cluster(&self, num_clusters: usize) -> Vec<ClusterPoint2D> {
        let n = self.items.len();
        if n == 0 {
            return Vec::new();
        }
        let d = self.items[0].vector.len();
        if d == 0 {
            return Vec::new();
        }

        // Mean-center data matrix X [n x d]
        let mut mean = vec![0.0f64; d];
        for it in &self.items {
            for j in 0..d.min(it.vector.len()) {
                mean[j] += it.vector[j] as f64 / n as f64;
            }
        }
        let centered: Vec<Vec<f64>> = self
            .items
            .iter()
            .map(|it| {
                (0..d)
                    .map(|j| it.vector.get(j).copied().unwrap_or(0.0) as f64 - mean[j])
                    .collect()
            })
            .collect();

        // Top-2 Principal Components via Power Iteration + Hotelling Deflation
        let pc1 = power_iteration_pc(&centered, d, None, 25);
        let pc2 = power_iteration_pc(&centered, d, Some(&pc1), 25);

        let clusters = kmeans_plus_plus(&self.items, num_clusters.clamp(1, n));

        (0..n)
            .map(|i| {
                let x = centered[i]
                    .iter()
                    .zip(&pc1)
                    .map(|(a, b)| a * b)
                    .sum::<f64>() as f32;
                let y = centered[i]
                    .iter()
                    .zip(&pc2)
                    .map(|(a, b)| a * b)
                    .sum::<f64>() as f32;
                ClusterPoint2D {
                    index: i,
                    x,
                    y,
                    cluster_id: clusters[i],
                    label: self.items[i].label.clone(),
                    start_sec: self.items[i].start_sec,
                }
            })
            .collect()
    }

    pub fn save_json(&self, path: &Path) -> AiResult<()> {
        let s = serde_json::to_string(self)?;
        std::fs::write(path, s).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    pub fn load_json(path: &Path) -> AiResult<Self> {
        let s = std::fs::read_to_string(path).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(serde_json::from_str(&s)?)
    }
}

fn normalize_l2(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Dimension mismatch is not a partial cosine: score 0, never truncate.
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn power_iteration_pc(
    centered: &[Vec<f64>],
    d: usize,
    deflate_vec: Option<&[f64]>,
    iters: usize,
) -> Vec<f64> {
    let mut v: Vec<f64> = (0..d)
        .map(|i| ((i as f64 * std::f64::consts::GOLDEN_RATIO).sin() + 0.13) / (d as f64).sqrt())
        .collect();
    for _ in 0..iters {
        // Compute w = X^T (X v)
        let mut w = vec![0.0f64; d];
        for row in centered {
            let proj: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            for j in 0..d {
                w[j] += proj * row[j];
            }
        }
        if let Some(prev) = deflate_vec {
            let overlap: f64 = w.iter().zip(prev).map(|(a, b)| a * b).sum();
            for j in 0..d {
                w[j] -= overlap * prev[j];
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-12 {
            break;
        }
        for x in &mut w {
            *x /= norm;
        }
        v = w;
    }
    v
}

fn kmeans_plus_plus(items: &[EmbeddingItem], k: usize) -> Vec<usize> {
    let n = items.len();
    if k <= 1 || n <= 1 {
        return vec![0; n];
    }
    let d = items[0].vector.len();
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    centroids.push(items[0].vector.clone());

    // Deterministic farthest-first K-Means++ seeding
    while centroids.len() < k {
        let mut best_i = 0usize;
        let mut best_dist = -1.0f32;
        for (i, it) in items.iter().enumerate() {
            let min_d = centroids
                .iter()
                .map(|c| 1.0 - dot(&it.vector, c))
                .fold(f32::INFINITY, f32::min);
            if min_d > best_dist {
                best_dist = min_d;
                best_i = i;
            }
        }
        centroids.push(items[best_i].vector.clone());
    }

    let mut assign = vec![0usize; n];
    for _ in 0..15 {
        let mut changed = false;
        for (i, it) in items.iter().enumerate() {
            let best_c = centroids
                .iter()
                .enumerate()
                .max_by(|a, b| dot(&it.vector, a.1).total_cmp(&dot(&it.vector, b.1)))
                .map(|(c, _)| c)
                .unwrap_or(0);
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut sums = vec![vec![0.0f32; d]; k];
        let mut counts = vec![0usize; k];
        for (i, &c) in assign.iter().enumerate() {
            counts[c] += 1;
            for j in 0..d.min(items[i].vector.len()) {
                sums[c][j] += items[i].vector[j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                normalize_l2(&mut sums[c]);
                centroids[c] = sums[c].clone();
            } else {
                // Re-seed an empty cluster at the worst-served point
                // instead of leaving a stale centroid forever.
                let mut worst_i = 0usize;
                let mut worst_sim = f32::INFINITY;
                for (i, it) in items.iter().enumerate() {
                    let s = dot(&it.vector, &centroids[assign[i]]);
                    if s < worst_sim {
                        worst_sim = s;
                        worst_i = i;
                    }
                }
                centroids[c] = items[worst_i].vector.clone();
            }
        }
    }
    assign
}

#[cfg(test)]
mod sim_tests {
    use super::*;
    fn item(label: &str, v: Vec<f32>) -> EmbeddingItem {
        EmbeddingItem {
            id: 0,
            label: label.into(),
            source_file: "a.wav".into(),
            start_sec: 0.0,
            end_sec: 1.0,
            low_freq_hz: 0.0,
            high_freq_hz: 1.0,
            vector: v,
        }
    }
    #[test]
    fn similarity_edge_cases() {
        let mut idx = SimilarityIndex::new();
        assert!(idx.search_top_k(&[1.0, 0.0], 3).is_empty());
        idx.add(item("x", vec![1.0, 0.0]));
        idx.add(item("dup", vec![1.0, 0.0]));
        idx.add(item("nan", vec![f32::NAN, 0.0]));
        let hits = idx.search_top_k(&[1.0, 0.0], 3);
        assert!((hits[0].cosine_similarity - 1.0).abs() < 1e-6);
        assert!(idx.search_top_k(&[0.0, 0.0], 3).is_empty(), "zero query");
        assert!(
            idx.search_top_k(&[1.0, 0.0, 0.0], 3)
                .iter()
                .all(|h| h.cosine_similarity == 0.0),
            "dim mismatch scores 0"
        );
        let pts = idx.project_2d_and_cluster(2);
        assert_eq!(pts.len(), 3);
        assert!(pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }
}
