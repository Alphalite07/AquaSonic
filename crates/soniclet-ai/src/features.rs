use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{compute_mel_spectrogram, compute_spectrogram, SpectrogramConfig, WindowKind};

/// Dimension of Soniclet's built-in zero-download multi-scale acoustic embedding.
pub const BUILTIN_EMBEDDING_DIM: usize = 128;

/// High-speed linear resampler (converts arbitrary audio rates to 48 kHz for BirdNET or target SR for CNNs).
/// Linear resampler with area-average anti-aliasing when downsampling
/// (point sampling would alias e.g. 40 kHz energy to 8 kHz at full
/// amplitude). Output is DC-removed and peak-normalized to [-1, 1]:
/// callers feeding BirdNET must know absolute level is not preserved.
pub fn resample_linear(samples: &[f64], src_sr: f64, dst_sr: f64) -> Vec<f32> {
    if samples.is_empty()
        || !src_sr.is_finite()
        || !dst_sr.is_finite()
        || src_sr <= 0.0
        || dst_sr <= 0.0
    {
        return Vec::new();
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    if (src_sr - dst_sr).abs() < 1e-6 {
        return normalize_peak_f32(samples);
    }
    let ratio = src_sr / dst_sr;
    let out_len_f = ((samples.len() as f64) / ratio).round().max(1.0);
    if !out_len_f.is_finite() || out_len_f > 200_000_000.0 {
        return Vec::new();
    }
    let out_len = out_len_f as usize;
    let mut out = Vec::with_capacity(out_len);
    if ratio > 1.0 {
        // Downsample: average each output sample's source span.
        for i in 0..out_len {
            let a = i as f64 * ratio;
            let b = ((i + 1) as f64 * ratio).min(samples.len() as f64);
            let (ia, ib) = (a.floor() as usize, b.ceil() as usize);
            let mut sum = 0.0;
            let mut wsum = 0.0;
            for (j, &s) in samples.iter().enumerate().take(ib.min(samples.len())).skip(ia) {
                let lo = (j as f64).max(a);
                let hi = ((j + 1) as f64).min(b);
                if hi > lo {
                    sum += s * (hi - lo);
                    wsum += hi - lo;
                }
            }
            out.push(if wsum > 0.0 { sum / wsum } else { 0.0 });
        }
    } else {
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = pos - idx as f64;
            let s0 = samples.get(idx).copied().unwrap_or(0.0);
            let s1 = samples.get(idx + 1).copied().unwrap_or(s0);
            out.push(s0 + (s1 - s0) * frac);
        }
    }
    normalize_peak_f32(&out)
}

fn normalize_peak_f32(samples: &[f64]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let peak = samples
        .iter()
        .map(|&s| (s - mean).abs())
        .fold(0.0f64, f64::max)
        .max(1e-12);
    samples
        .iter()
        .map(|&s| ((s - mean) / peak) as f32)
        .collect()
}

/// Extract a Z-score normalized 2D Mel Spectrogram patch `[n_mels * target_width]` (row-major `[m * target_width + t]`)
/// for arbitrary frequency bands (10 Hz whales up to 250 kHz dolphins/bats!).
pub fn extract_mel_patch_2d(
    samples: &[f64],
    sample_rate: f64,
    nfft: usize,
    n_mels: usize,
    f_min_hz: f64,
    f_max_hz: f64,
    target_width: usize,
) -> Vec<f32> {
    if !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !f_min_hz.is_finite()
        || !f_max_hz.is_finite()
        || f_min_hz < 0.0
        || f_max_hz <= f_min_hz
        || samples.iter().any(|v| !v.is_finite())
    {
        return vec![0.0; n_mels.max(4) * target_width.max(4)];
    }
    let n_mels = n_mels.max(4);
    let target_width = target_width.max(4);
    let effective_nfft = nfft.min(samples.len().next_power_of_two()).clamp(32, 4096);

    if samples.len() < effective_nfft {
        return vec![0.0; n_mels * target_width];
    }

    let spec = match compute_spectrogram(
        samples,
        sample_rate,
        &SpectrogramConfig {
            nfft: effective_nfft,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(s) => s,
        Err(_) => return vec![0.0; n_mels * target_width],
    };

    let mel = compute_mel_spectrogram(
        &spec,
        n_mels,
        f_min_hz.max(1.0),
        f_max_hz.min(sample_rate * 0.5),
    );
    let ntime = spec.ntime.max(1);

    // Resize columns smoothly to `target_width` in NCHW row-major layout `[mel_bin * target_width + tx]`
    let mut patch = vec![0.0f32; n_mels * target_width];
    for m in 0..n_mels {
        for tx in 0..target_width {
            let src_t = (tx as f64 / target_width.saturating_sub(1).max(1) as f64)
                * (ntime.saturating_sub(1) as f64);
            let t0 = src_t.floor() as usize;
            let t1 = (t0 + 1).min(ntime - 1);
            let frac = (src_t - t0 as f64) as f32;
            let v0 = mel[t0 * n_mels + m];
            let v1 = mel[t1 * n_mels + m];
            patch[m * target_width + tx] = v0 + (v1 - v0) * frac;
        }
    }

    // Per-patch Z-score standardization (makes CNN invariant to recording gain!)
    let n = patch.len() as f64;
    let mean = patch.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = patch
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / var.sqrt().max(1e-5);
    for v in &mut patch {
        *v = (((*v as f64) - mean) * inv_std).clamp(-6.0, 6.0) as f32;
    }
    patch
}

/// Zero-download, L2-normalized 128-dim Multi-Scale Acoustic Embedding Extractor.
/// Enables offline Agile Modeling, Similarity Search, and Call Clustering even without BirdNET weights!
/// Layout: [32 Mel Means | 32 Mel Stds | 32 Temporal Delta-Mel Means | 32 Spectral/Temporal Shape Descriptors]
pub fn extract_builtin_acoustic_embedding(samples: &[f64], sample_rate: f64) -> Vec<f32> {
    let mut emb = vec![0.0f32; BUILTIN_EMBEDDING_DIM];
    if samples.len() < 64
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
        || samples.iter().any(|v| !v.is_finite())
    {
        return emb;
    }

    let nfft = 512usize.min(samples.len().next_power_of_two()).max(64);
    let spec = match compute_spectrogram(
        samples,
        sample_rate,
        &SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(s) => s,
        Err(_) => return emb,
    };

    let n_mels = 32usize;
    let mel = compute_mel_spectrogram(&spec, n_mels, 20.0, sample_rate * 0.5);
    let ntime = spec.ntime.max(1);

    // 1. 32 Mel band means (0..32) + 32 Mel band stds (32..64) + 32 Delta-Mel activity (64..96)
    for m in 0..n_mels {
        let mut sum = 0.0;
        let mut delta_sum = 0.0;
        for t in 0..ntime {
            let v = mel[t * n_mels + m] as f64;
            sum += v;
            if t > 0 {
                delta_sum += (v - mel[(t - 1) * n_mels + m] as f64).abs();
            }
        }
        let mean = sum / ntime as f64;
        let mut var = 0.0;
        for t in 0..ntime {
            let d = mel[t * n_mels + m] as f64 - mean;
            var += d * d;
        }
        emb[m] = mean as f32;
        emb[32 + m] = (var / ntime as f64).sqrt() as f32;
        emb[64 + m] = (delta_sum / ntime.saturating_sub(1).max(1) as f64) as f32;
    }

    // Standardize the first 32 Mel means relative to mean level (gain-invariant spectral shape!)
    let mel_avg = emb[0..32].iter().sum::<f32>() / 32.0;
    for v in &mut emb[0..32] {
        *v -= mel_avg;
    }

    // 2. 32 Rich Spectral/Temporal Shape Features (96..128)
    let nyq = (sample_rate * 0.5).max(1.0);
    let mut centroids = Vec::with_capacity(ntime);
    let mut bandwidths = Vec::with_capacity(ntime);
    let mut flatnesses = Vec::with_capacity(ntime);
    let mut peak_freqs = Vec::with_capacity(ntime);
    let mut fluxes = Vec::with_capacity(ntime);

    for t in 0..ntime {
        let base = t * spec.nfreq;
        let mut sum_p = 0.0;
        let mut sum_fp = 0.0;
        let mut sum_log = 0.0;
        let mut best_k = 0usize;
        let mut best_p = -1.0;

        for k in 0..spec.nfreq {
            let p = spec.psd_linear[base + k].max(1e-30);
            sum_p += p;
            sum_fp += spec.freqs_hz[k] * p;
            sum_log += p.ln();
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        let c = (sum_fp / sum_p.max(1e-30)) / nyq;
        let mut bw_acc = 0.0;
        for k in 0..spec.nfreq {
            let d = spec.freqs_hz[k] / nyq - c;
            bw_acc += d * d * spec.psd_linear[base + k].max(1e-30);
        }
        let bw = (bw_acc / sum_p.max(1e-30)).sqrt();
        let geom = (sum_log / spec.nfreq as f64).exp();
        let arith = (sum_p / spec.nfreq as f64).max(1e-30);
        let flat = (geom / arith).clamp(0.0, 1.0);

        centroids.push(c);
        bandwidths.push(bw);
        flatnesses.push(flat);
        peak_freqs.push(spec.freqs_hz[best_k] / nyq);

        if t > 0 {
            let prev = (t - 1) * spec.nfreq;
            let mut fsum = 0.0;
            for k in 0..spec.nfreq {
                let d = spec.psd_db_f32[base + k] - spec.psd_db_f32[prev + k];
                if d > 0.0 {
                    fsum += d as f64;
                }
            }
            fluxes.push(fsum / spec.nfreq as f64);
        }
    }

    let stats4 = |v: &[f64]| -> [f32; 4] {
        if v.is_empty() {
            return [0.0; 4];
        }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let s = (v.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt();
        let mut sorted = v.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let q10 = sorted[(sorted.len() as f64 * 0.1) as usize];
        let q90 = sorted[((sorted.len() as f64 * 0.9) as usize).min(sorted.len() - 1)];
        [m as f32, s as f32, q10 as f32, q90 as f32]
    };

    emb[96..100].copy_from_slice(&stats4(&centroids));
    emb[100..104].copy_from_slice(&stats4(&bandwidths));
    emb[104..108].copy_from_slice(&stats4(&flatnesses));
    emb[108..112].copy_from_slice(&stats4(&peak_freqs));
    emb[112..116].copy_from_slice(&stats4(&fluxes));

    // Temporal envelope shape across 12 equal time slices covering the
    // whole clip (captures syllable rhythm & click cadence!)
    let seg_len = (samples.len() / 12).max(1);
    let mut env_vals = [0.0f64; 12];
    for (i, slot) in env_vals.iter_mut().enumerate() {
        let s0 = i * seg_len;
        let s1 = ((i + 1) * seg_len).min(samples.len());
        if s0 < s1 {
            let sq = samples[s0..s1].iter().map(|&v| v * v).sum::<f64>() / (s1 - s0) as f64;
            *slot = sq.sqrt();
        }
    }
    let env_max = env_vals.iter().copied().fold(0.0f64, f64::max).max(1e-12);
    for i in 0..12 {
        emb[116 + i] = (env_vals[i] / env_max) as f32;
    }

    // L2 normalize to unit hypersphere (exact cosine similarity = dot product!)
    let norm = emb
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for v in &mut emb {
            *v *= inv;
        }
    }
    emb
}

#[cfg(test)]
mod feature_tests {
    use super::*;
    #[test]
    fn downsample_antialiases() {
        // Equal 1 kHz + 40 kHz tones at 200 kHz SR -> 48 kHz. Point
        // sampling aliases 40 kHz to 8 kHz at full amplitude; area
        // averaging attenuates it to ~19% (sinc). Peak normalization
        // makes RMS useless, so compare Goertzel magnitudes.
        let fs = 200_000.0;
        let x: Vec<f64> = (0..20_000)
            .map(|i| {
                let t = i as f64 / fs;
                (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()
                    + (2.0 * std::f64::consts::PI * 40_000.0 * t).sin()
            })
            .collect();
        let y = resample_linear(&x, fs, 48_000.0);
        assert_eq!(y.len(), 4800);
        let goertzel = |f: f64| -> f64 {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &v) in y.iter().enumerate() {
                let ph = 2.0 * std::f64::consts::PI * f * i as f64 / 48_000.0;
                re += v as f64 * ph.cos();
                im -= v as f64 * ph.sin();
            }
            (re * re + im * im).sqrt()
        };
        let ratio = goertzel(8_000.0) / goertzel(1_000.0).max(1e-9);
        assert!(ratio < 0.4, "alias ratio {} suggests point sampling", ratio);
        assert!(resample_linear(&[f64::NAN], 48_000.0, 16_000.0).is_empty());
    }
    #[test]
    fn embedding_finite_and_unit_norm() {
        let fs = 16_000.0;
        let x: Vec<f64> = (0..8192)
            .map(|i| (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs).sin())
            .collect();
        let e = extract_builtin_acoustic_embedding(&x, fs);
        assert_eq!(e.len(), BUILTIN_EMBEDDING_DIM);
        let norm: f32 = e.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm {}", norm);
        assert!(extract_builtin_acoustic_embedding(&[f64::NAN; 8192], fs)
            .iter()
            .all(|v| *v == 0.0));
    }
}
