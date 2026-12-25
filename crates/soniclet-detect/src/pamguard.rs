use crate::spice::ClickDetection;
use crate::types::DetectionEvent;
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{
    compute_welch_psd, SpectrogramConfig, SpectrogramResult, WindowKind,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

// ============================================================================
// 1. PAMGUARD CLICK CLASSIFIERS (BASIC / RAINBOWCLICK + BEAKED WHALE SWEEP)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PamGuardClickPreset {
    /// Narrow-Band High-Frequency clicks (Harbour Porpoise / Kogia: 110–150 kHz vs. 40–90 kHz control).
    NbhfPorpoiseKogia,
    /// Beaked Whale upsweep FM clicks (Cuvier's Zc / Blainville's Md: 25–55 kHz, positive sweep rate).
    BeakedWhaleSweep,
    /// Sperm Whale regular clicks (2–15 kHz, 0.4–2.0 s ICI).
    SpermWhale,
    /// General Delphinid echolocation clicks (15–80 kHz broadband).
    Delphinid,
}

impl PamGuardClickPreset {
    pub fn name(self) -> &'static str {
        match self {
            PamGuardClickPreset::NbhfPorpoiseKogia => "NBHF Porpoise / Kogia (110-150 kHz)",
            PamGuardClickPreset::BeakedWhaleSweep => "Beaked Whale FM Sweep (25-55 kHz)",
            PamGuardClickPreset::SpermWhale => "Sperm Whale (2-15 kHz)",
            PamGuardClickPreset::Delphinid => "Delphinid Broadband (15-80 kHz)",
        }
    }
}

/// Full classified click record matching PAMGuard Click Classifier + Triton `LabelVis`/`DetEdit` (`MSN`/`MSP`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifiedClick {
    pub click: ClickDetection,
    pub species_class: String,
    /// PAMGuard Basic Classifier: energy ratio (dB) of Test Band vs. Control Band.
    pub test_control_ratio_db: f64,
    /// PAMGuard Sweep Classifier: zero-crossing instantaneous frequency sweep rate (kHz / ms).
    pub sweep_rate_khz_per_ms: f64,
    /// Captured normalized click waveform snippet (`MSN`) for LabelVis / DetEdit QA.
    pub waveform_snippet: Vec<f32>,
    /// Captured click spectrum in dB (`MSP`) for concatenated click spectrogram & clustering.
    pub spectrum_db: Vec<f32>,
    /// PAMGuard Click Train Identification (CTI) group ID.
    pub train_id: Option<usize>,
    /// Unsupervised cluster ID (Chinese Whispers / ClusterTool).
    pub cluster_id: Option<usize>,
    /// Optional acoustic bearing (0–180 deg) from stereo TDOA localizer.
    pub bearing_deg: Option<f64>,
}

/// Run PAMGuard's Basic (Test-vs-Control Band) AND Frequency-Sweep Click Classifiers on detected clicks,
/// extracting `MSN` waveforms and `MSP` spectra for LabelVis / DetEdit & ClusterTool.
pub fn classify_clicks_pamguard(
    samples: &[f64],
    sample_rate: f64,
    clicks: &[ClickDetection],
    preset: PamGuardClickPreset,
) -> Vec<ClassifiedClick> {
    let half_w = ((0.0012 * sample_rate).round() as usize).clamp(16, 256);
    let nfft = (half_w * 2).next_power_of_two().clamp(64, 512);

    let (test_band, ctrl_band, min_ratio_db, min_sweep) = match preset {
        PamGuardClickPreset::NbhfPorpoiseKogia => ((110_000.0, 150_000.0), (40_000.0, 90_000.0), 6.0, -999.0),
        PamGuardClickPreset::BeakedWhaleSweep => ((25_000.0, 55_000.0), (5_000.0, 20_000.0), 4.0, 2.0),
        PamGuardClickPreset::SpermWhale => ((2_000.0, 15_000.0), (20_000.0, 40_000.0), 4.0, -999.0),
        PamGuardClickPreset::Delphinid => ((15_000.0, 80_000.0), (1_000.0, 10_000.0), 3.0, -999.0),
    };

    clicks
        .iter()
        .map(|clk| {
            let center = (clk.peak_time_sec * sample_rate).round() as usize;
            let s0 = center.saturating_sub(half_w);
            let s1 = (center + half_w).min(samples.len());
            let raw = &samples[s0..s1];

            // Normalize waveform snippet (`MSN`)
            let peak = raw.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-12);
            let waveform_snippet: Vec<f32> = raw.iter().map(|&v| (v / peak) as f32).collect();

            // Zero-crossing instantaneous frequency sweep rate (kHz / ms) — PAMGuard Sweep Classifier!
            let sweep_rate_khz_per_ms = compute_zero_crossing_sweep_khz_per_ms(raw, sample_rate);

            // Compute click spectrum (`MSP`)
            let mut padded = vec![0.0f64; nfft];
            let take = raw.len().min(nfft);
            padded[..take].copy_from_slice(&raw[..take]);
            let (spectrum_db, test_control_ratio_db) = compute_welch_psd(
                &padded,
                sample_rate,
                &SpectrogramConfig {
                    nfft,
                    overlap_pct: 0.0,
                    window: WindowKind::HannSymmetric,
                    detrend_mean: true,
                    window_len: None,
                },
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
            )
            .map(|w| {
                let band_p = |lo: f64, hi: f64| -> f64 {
                    let mut s = 0.0;
                    let mut c = 0usize;
                    for (k, &f) in w.freqs_hz.iter().enumerate() {
                        if f >= lo && f <= hi {
                            s += w.psd_linear[k];
                            c += 1;
                        }
                    }
                    if c > 0 { s / c as f64 } else { 1e-300 }
                };
                let p_test = band_p(test_band.0, test_band.1);
                let p_ctrl = band_p(ctrl_band.0, ctrl_band.1);
                let ratio_db = 10.0 * (p_test.max(1e-300) / p_ctrl.max(1e-300)).log10();
                let spec_f32 = w.psd_db.into_iter().map(|v| v as f32).collect();
                (spec_f32, ratio_db)
            })
            .unwrap_or_else(|_| (vec![0.0; nfft / 2 + 1], 0.0));

            let matched = test_control_ratio_db >= min_ratio_db
                && sweep_rate_khz_per_ms >= min_sweep;
            let species_class = if matched {
                match preset {
                    PamGuardClickPreset::NbhfPorpoiseKogia => "NBHF_Porpoise_Kogia".into(),
                    PamGuardClickPreset::BeakedWhaleSweep => "BeakedWhale_FM".into(),
                    PamGuardClickPreset::SpermWhale => "SpermWhale_Click".into(),
                    PamGuardClickPreset::Delphinid => "Delphinid_Click".into(),
                }
            } else {
                "Unclassified_Click".into()
            };

            ClassifiedClick {
                click: clk.clone(),
                species_class,
                test_control_ratio_db,
                sweep_rate_khz_per_ms,
                waveform_snippet,
                spectrum_db,
                train_id: None,
                cluster_id: None,
                bearing_deg: None,
            }
        })
        .collect()
}

fn compute_zero_crossing_sweep_khz_per_ms(x: &[f64], sr: f64) -> f64 {
    if x.len() < 8 {
        return 0.0;
    }
    let mut zc_times_ms = Vec::new();
    for i in 1..x.len() {
        if (x[i - 1] <= 0.0 && x[i] > 0.0) || (x[i - 1] >= 0.0 && x[i] < 0.0) {
            let frac = x[i - 1].abs() / (x[i - 1].abs() + x[i].abs()).max(1e-12);
            zc_times_ms.push(((i as f64 - 1.0 + frac) / sr) * 1000.0);
        }
    }
    if zc_times_ms.len() < 4 {
        return 0.0;
    }
    // Instantaneous frequency at half-cycle midpoints: f_inst (kHz) = 1 / (2 * dt_ms)
    let mut pts = Vec::with_capacity(zc_times_ms.len() - 1);
    for w in zc_times_ms.windows(2) {
        let dt_ms = (w[1] - w[0]).max(1e-4);
        let t_mid = 0.5 * (w[0] + w[1]);
        let f_khz = 0.5 / dt_ms;
        pts.push((t_mid, f_khz));
    }
    // Ordinary least-squares linear regression slope (kHz / ms)
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if den > 1e-12 { num / den } else { 0.0 }
}

/// PAMGuard Click Train Identification (CTI): groups clicks sharing consistent ICI into numbered trains.
pub fn identify_click_trains(
    clicks: &mut [ClassifiedClick],
    max_ici_ms: f64,
    ici_tolerance_frac: f64,
    min_train_clicks: usize,
) -> usize {
    if clicks.len() < min_train_clicks {
        return 0;
    }
    let mut next_train = 1usize;
    let mut i = 0usize;
    while i + 1 < clicks.len() {
        let ici0 = (clicks[i + 1].click.peak_time_sec - clicks[i].click.peak_time_sec) * 1000.0;
        if ici0 > 0.0 && ici0 <= max_ici_ms {
            let mut j = i + 1;
            let mut running_ici = ici0;
            while j + 1 < clicks.len() {
                let next_ici = (clicks[j + 1].click.peak_time_sec - clicks[j].click.peak_time_sec) * 1000.0;
                if (next_ici - running_ici).abs() / running_ici.max(1e-3) <= ici_tolerance_frac {
                    running_ici = 0.7 * running_ici + 0.3 * next_ici;
                    j += 1;
                } else {
                    break;
                }
            }
            if j - i + 1 >= min_train_clicks {
                for slot in &mut clicks[i..=j] {
                    slot.train_id = Some(next_train);
                }
                next_train += 1;
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    next_train - 1
}

/// Scripps Triton `ClusterTool` Chinese Whispers graph clustering over normalized click spectra (`MSP`).
///
/// Applies DC-bin exclusion (bin 0 is dominated by `detrend_mean` cancellation noise) and two passes
/// of a 3-bin triangular smoothing kernel (`[0.25, 0.5, 0.25]`, equivalent to a 5-bin binomial
/// spectral envelope filter) prior to Z-score + L2 normalization. This suppresses the ~5.57 dB
/// single-periodogram bin-to-bin Rayleigh variance while preserving narrowband and broadband click
/// spectral shapes (`MSP`) so acoustically similar clicks merge and distinct species stay separate.
pub fn chinese_whispers_cluster_clicks(
    clicks: &mut [ClassifiedClick],
    cosine_threshold: f32,
    max_iters: usize,
) -> usize {
    let n = clicks.len();
    if n == 0 {
        return 0;
    }
    // Spectral envelope smoothing (skip DC bin 0 when len > 4, 2x [0.25, 0.5, 0.25]) + Z-score + L2
    let norms: Vec<Vec<f32>> = clicks
        .iter()
        .map(|c| {
            let src = if c.spectrum_db.len() > 4 {
                &c.spectrum_db[1..]
            } else {
                &c.spectrum_db[..]
            };
            let mut cur: Vec<f32> = src.to_vec();
            if cur.len() >= 3 {
                let mut tmp = cur.clone();
                for _ in 0..2 {
                    tmp[0] = cur[0];
                    tmp[cur.len() - 1] = cur[cur.len() - 1];
                    for k in 1..(cur.len() - 1) {
                        tmp[k] = 0.25 * cur[k - 1] + 0.5 * cur[k] + 0.25 * cur[k + 1];
                    }
                    std::mem::swap(&mut cur, &mut tmp);
                }
            }
            let m = cur.iter().sum::<f32>() / cur.len().max(1) as f32;
            for x in &mut cur {
                *x -= m;
            }
            let norm = cur.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
            for x in &mut cur {
                *x /= norm;
            }
            cur
        })
        .collect();

    // Build similarity adjacency graph
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let sim: f32 = norms[i].iter().zip(&norms[j]).map(|(&a, &b)| a * b).sum();
            if sim >= cosine_threshold {
                adj[i].push((j, sim));
                adj[j].push((i, sim));
            }
        }
    }

    // Chinese Whispers iterative majority weighted label propagation (deterministic tie-breaking)
    let mut labels: Vec<usize> = (0..n).collect();
    for _ in 0..max_iters.max(1) {
        let mut changed = false;
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mut weights: HashMap<usize, f32> = HashMap::new();
            for &(nbr, w) in &adj[i] {
                *weights.entry(labels[nbr]).or_insert(0.0) += w;
            }
            if let Some((&best_lbl, _)) = weights
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
            {
                if labels[i] != best_lbl {
                    labels[i] = best_lbl;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Re-index cluster IDs compactly (0, 1, 2, ...)
    let mut remap: HashMap<usize, usize> = HashMap::new();
    for (i, &lbl) in labels.iter().enumerate() {
        let next = remap.len();
        let cid = *remap.entry(lbl).or_insert(next);
        clicks[i].cluster_id = Some(cid);
    }
    remap.len()
}

// ============================================================================
// 2. PAMGUARD WHISTLE & MOAN DETECTOR (DUAL-ALPHA NOISE + RIDGE CONTOUR TRACKER)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhistleMoanConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// SNR threshold (dB above dual-time-constant adaptive background floor).
    pub snr_threshold_db: f64,
    pub min_duration_sec: f64,
    pub min_contour_bins: usize,
}

impl Default for WhistleMoanConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 1500.0,
            high_freq_hz: 20_000.0,
            snr_threshold_db: 8.0,
            min_duration_sec: 0.08,
            min_contour_bins: 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhistleContour {
    pub points_time_freq: Vec<(f64, f64)>,
    pub start_freq_hz: f64,
    pub end_freq_hz: f64,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    pub duration_sec: f64,
    pub mean_slope_hz_per_sec: f64,
    pub inflection_points: usize,
    pub event: DetectionEvent,
}

/// PAMGuard Whistle & Moan Detector:
/// Dual-time-constant adaptive spectral background subtraction (fast below threshold, slow above)
/// + 8-connected spectral ridge extraction producing complete FM whistle/moan contours!
pub fn run_whistle_and_moan(
    spec: &SpectrogramResult,
    cfg: &WhistleMoanConfig,
) -> Vec<WhistleContour> {
    if spec.ntime < 3 || spec.nfreq < 4 {
        return Vec::new();
    }
    let k_lo = spec.freqs_hz.partition_point(|&f| f < cfg.low_freq_hz).min(spec.nfreq - 1);
    let k_hi = spec.freqs_hz.partition_point(|&f| f <= cfg.high_freq_hz).clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;

    // 1. Dual-time-constant adaptive background noise estimator initialized with per-frequency median
    //    + 3-frame temporal smoothing (PAMGuard noise suppression stage)
    let mut bg = vec![0.0f64; nb];
    let mut col_buf = Vec::with_capacity(spec.ntime);
    for b in 0..nb {
        col_buf.clear();
        for t in 0..spec.ntime {
            col_buf.push(spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64);
        }
        col_buf.sort_by(|a, c| a.total_cmp(c));
        bg[b] = col_buf[col_buf.len() / 2];
    }

    let mut mask = vec![false; spec.ntime * nb];
    let mut snr_grid = vec![0.0f32; spec.ntime * nb];
    let alpha_below = 0.15f64; // tracks background rapidly when no whistle is present
    let alpha_above = 0.01f64; // freezes background slowly during whistle so tonal energy stays bright

    for t in 0..spec.ntime {
        let t_prev = t.saturating_sub(1);
        let t_next = (t + 1).min(spec.ntime - 1);
        for b in 0..nb {
            let val = (spec.psd_db_f32[t_prev * spec.nfreq + k_lo + b] as f64
                + spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64
                + spec.psd_db_f32[t_next * spec.nfreq + k_lo + b] as f64)
                / 3.0;
            let snr = val - bg[b];
            snr_grid[t * nb + b] = snr as f32;
            if snr >= cfg.snr_threshold_db {
                mask[t * nb + b] = true;
                bg[b] += alpha_above * (val - bg[b]);
            } else {
                bg[b] += alpha_below * (val - bg[b]);
            }
        }
    }

    // 2. Connected-component ridge extraction (8-neighborhood BFS)
    let mut visited = vec![false; spec.ntime * nb];
    let mut contours = Vec::new();

    for t0 in 0..spec.ntime {
        for b0 in 0..nb {
            let start = t0 * nb + b0;
            if !mask[start] || visited[start] {
                continue;
            }
            let mut queue = VecDeque::new();
            queue.push_back((t0, b0));
            visited[start] = true;
            let mut cells = Vec::new();

            while let Some((t, b)) = queue.pop_front() {
                cells.push((t, b, snr_grid[t * nb + b] as f64));
                for dt in -1isize..=1 {
                    for db in -3isize..=3 {
                        if dt == 0 && db == 0 {
                            continue;
                        }
                        let nt = t as isize + dt;
                        let nb_i = b as isize + db;
                        if nt >= 0 && nt < spec.ntime as isize && nb_i >= 0 && nb_i < nb as isize {
                            let idx = nt as usize * nb + nb_i as usize;
                            if mask[idx] && !visited[idx] {
                                visited[idx] = true;
                                queue.push_back((nt as usize, nb_i as usize));
                            }
                        }
                    }
                }
            }

            if cells.len() < cfg.min_contour_bins {
                continue;
            }

            // Collapse each time column to its peak SNR frequency bin (the true FM ridge!)
            let mut by_t: HashMap<usize, (usize, f64)> = HashMap::new();
            let mut max_snr = 0.0f64;
            for (t, b, snr) in cells {
                max_snr = max_snr.max(snr);
                by_t.entry(t)
                    .and_modify(|e| {
                        if snr > e.1 {
                            *e = (b, snr);
                        }
                    })
                    .or_insert((b, snr));
            }
            let mut ridge_t: Vec<usize> = by_t.keys().copied().collect();
            ridge_t.sort_unstable();
            if ridge_t.len() < 3 {
                continue;
            }

            let pts: Vec<(f64, f64)> = ridge_t
                .iter()
                .map(|&t| (spec.times_sec[t], spec.freqs_hz[k_lo + by_t[&t].0]))
                .collect();
            let dur = pts.last().unwrap().0 - pts.first().unwrap().0;
            if dur < cfg.min_duration_sec {
                continue;
            }

            let start_f = pts.first().unwrap().1;
            let end_f = pts.last().unwrap().1;
            let min_f = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            let max_f = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let slope = (end_f - start_f) / dur.max(1e-6);

            // Count frequency inflection points (sign changes in slope)
            let mut inflections = 0usize;
            let mut prev_sign = 0i8;
            for w in pts.windows(2) {
                let df = w[1].1 - w[0].1;
                let s = if df > 20.0 { 1 } else if df < -20.0 { -1 } else { 0 };
                if s != 0 && prev_sign != 0 && s != prev_sign {
                    inflections += 1;
                }
                if s != 0 {
                    prev_sign = s;
                }
            }

            let event = DetectionEvent {
                start_sec: pts.first().unwrap().0,
                end_sec: pts.last().unwrap().0,
                low_freq_hz: min_f,
                high_freq_hz: max_f,
                peak_freq_hz: Some(0.5 * (min_f + max_f)),
                snr_db: max_snr,
                confidence: (max_snr / (cfg.snr_threshold_db + 12.0)).clamp(0.0, 1.0),
                label: "Whistle_Contour".into(),
                detector: "PAMGuard_WhistleMoan".into(),
                notes: format!(
                    "{:.0}->{:.0} Hz, slope={:.0} Hz/s, infl={}",
                    start_f, end_f, slope, inflections
                ),
            };

            contours.push(WhistleContour {
                points_time_freq: pts,
                start_freq_hz: start_f,
                end_freq_hz: end_f,
                min_freq_hz: min_f,
                max_freq_hz: max_f,
                duration_sec: dur,
                mean_slope_hz_per_sec: slope,
                inflection_points: inflections,
                event,
            });
        }
    }

    contours.sort_by(|a, b| a.event.start_sec.total_cmp(&b.event.start_sec));
    contours
}

// ============================================================================
// 3. PAMGUARD GENERALIZED POWER LAW (GPL) DETECTOR (HELBLE ET AL., 2012)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GplConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Power-law exponent `nu` (Helble et al. standard = `2.0` or `3.0`).
    pub nu: f64,
    /// Detection threshold multiplier above median whitened GPL statistic.
    pub threshold_multiplier: f64,
    pub min_duration_sec: f64,
}

impl Default for GplConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 15.0,
            high_freq_hz: 400.0,
            nu: 2.0,
            threshold_multiplier: 6.0,
            min_duration_sec: 0.4,
        }
    }
}

/// Helble et al. (2012) Generalized Power Law (GPL) detector used in PAMGuard for noisy-ocean whales.
/// Whitens the spectrogram across both frequency and time, then integrates `norm_mag^(2*nu)`.
pub fn run_gpl_detector(spec: &SpectrogramResult, cfg: &GplConfig) -> Vec<DetectionEvent> {
    if spec.ntime < 4 || spec.nfreq < 4 {
        return Vec::new();
    }
    let k_lo = spec.freqs_hz.partition_point(|&f| f < cfg.low_freq_hz).min(spec.nfreq - 1);
    let k_hi = spec.freqs_hz.partition_point(|&f| f <= cfg.high_freq_hz).clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;

    // 1. Per-frequency median noise whitening (removes stationary ship/flow noise lines)
    let mut freq_med = vec![1e-12; nb];
    let mut buf = Vec::with_capacity(spec.ntime);
    for b in 0..nb {
        buf.clear();
        for t in 0..spec.ntime {
            buf.push(spec.psd_linear[t * spec.nfreq + k_lo + b].sqrt());
        }
        buf.sort_by(|a, b| a.total_cmp(b));
        freq_med[b] = buf[buf.len() / 2].max(1e-12);
    }

    // 2. Whitened normalized matrix & GPL statistic per column
    let mut gpl_stat = Vec::with_capacity(spec.ntime);
    for t in 0..spec.ntime {
        let base = t * spec.nfreq + k_lo;
        let mut white = Vec::with_capacity(nb);
        let mut col_sum_sq = 0.0;
        for b in 0..nb {
            let w = (spec.psd_linear[base + b].sqrt() - freq_med[b]).max(0.0) / freq_med[b];
            col_sum_sq += w * w;
            white.push(w);
        }
        let col_norm = col_sum_sq.sqrt().max(1e-12);
        // GPL energy concentration: sum( (w / ||w||)^(2*nu) ) * ||w||^2
        let pow_exp = 2.0 * cfg.nu;
        let concentrated: f64 = white
            .iter()
            .map(|&w| (w / col_norm).powf(pow_exp))
            .sum::<f64>()
            * col_sum_sq;
        gpl_stat.push(concentrated);
    }

    let mut sorted = gpl_stat.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2].max(1e-9);
    let thresh = med * cfg.threshold_multiplier;

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-4);
    let mut spans = Vec::new();
    let mut active = false;
    let mut s0 = 0usize;
    let mut peak = 0.0f64;
    for t in 0..spec.ntime {
        if gpl_stat[t] >= thresh {
            if !active {
                active = true;
                s0 = t;
                peak = gpl_stat[t];
            } else {
                peak = peak.max(gpl_stat[t]);
            }
        } else if active {
            spans.push(((spec.times_sec[s0] - 0.5 * dt).max(0.0), spec.times_sec[t - 1] + 0.5 * dt, peak));
            active = false;
        }
    }
    if active {
        spans.push(((spec.times_sec[s0] - 0.5 * dt).max(0.0), spec.times_sec[spec.ntime - 1] + 0.5 * dt, peak));
    }

    crate::types::merge_spans(spans, cfg.min_duration_sec, 60.0, dt * 3.0)
        .into_iter()
        .map(|(start_sec, end_sec, pk)| {
            let snr = 10.0 * (pk / med).max(1.0).log10();
            DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: cfg.low_freq_hz,
                high_freq_hz: cfg.high_freq_hz,
                peak_freq_hz: Some(0.5 * (cfg.low_freq_hz + cfg.high_freq_hz)),
                snr_db: snr,
                confidence: (snr / 20.0).clamp(0.0, 1.0),
                label: "GPL_Whale_Call".into(),
                detector: "PAMGuard_GPL".into(),
                notes: format!("GPL nu={:.1}, stat={:.1}x med", cfg.nu, pk / med),
            }
        })
        .collect()
}

// ============================================================================
// 4. PAMGUARD MULTI-CHANNEL TDOA BEARING LOCALIZER (0° - 180° BEARING-TIME!)
// ============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BearingEstimate {
    /// Time Difference of Arrival in seconds (ch1 relative to ch0).
    pub tdoa_sec: f64,
    /// Acoustic bearing in degrees `[0.0, 180.0]` relative to hydrophone array axis (`90°` = broadside).
    pub bearing_deg: f64,
    /// Normalized cross-correlation peak confidence in `[0.0, 1.0]`.
    pub correlation_peak: f64,
}

/// PAMGuard Stereo / Hydrophone-Pair TDOA Cross-Correlation Bearing Estimator.
/// Computes sub-sample parabolic lag `dt` and solves `theta = arccos(c * dt / d)`.
pub fn estimate_tdoa_bearing(
    ch0: &[f64],
    ch1: &[f64],
    sample_rate: f64,
    hydrophone_spacing_m: f64,
    sound_speed_mps: f64,
) -> Option<BearingEstimate> {
    let n = ch0.len().min(ch1.len());
    if n < 16 || sample_rate <= 0.0 || hydrophone_spacing_m <= 0.0 || sound_speed_mps <= 0.0 {
        return None;
    }
    let max_delay_sec = hydrophone_spacing_m / sound_speed_mps;
    let max_lag = ((max_delay_sec * sample_rate).ceil() as isize).clamp(1, (n / 3) as isize);

    let m0 = ch0[..n].iter().sum::<f64>() / n as f64;
    let m1 = ch1[..n].iter().sum::<f64>() / n as f64;
    let norm0 = ch0[..n].iter().map(|&v| (v - m0).powi(2)).sum::<f64>().sqrt();
    let norm1 = ch1[..n].iter().map(|&v| (v - m1).powi(2)).sum::<f64>().sqrt();
    let denom = (norm0 * norm1).max(1e-18);

    let mut xcorr = Vec::with_capacity((2 * max_lag + 1) as usize);
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;

    for (idx, lag) in (-max_lag..=max_lag).enumerate() {
        let mut dot = 0.0;
        for (i, &v0) in ch0.iter().enumerate().take(n) {
            let j = i as isize + lag;
            if j >= 0 && j < n as isize {
                dot += (v0 - m0) * (ch1[j as usize] - m1);
            }
        }
        let r = dot / denom;
        if r > best_val {
            best_val = r;
            best_idx = idx;
        }
        xcorr.push(r);
    }

    // Parabolic sub-sample refinement for exact microsecond TDOA precision
    let refined_offset = if best_idx > 0 && best_idx + 1 < xcorr.len() {
        let y_l = xcorr[best_idx - 1];
        let y_c = xcorr[best_idx];
        let y_r = xcorr[best_idx + 1];
        let d = 2.0 * (y_l - 2.0 * y_c + y_r);
        if d.abs() > 1e-12 {
            ((y_l - y_r) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let best_lag = (-max_lag as f64) + (best_idx as f64) + refined_offset;
    let tdoa_sec = best_lag / sample_rate;
    let cos_theta = ((sound_speed_mps * tdoa_sec) / hydrophone_spacing_m).clamp(-1.0, 1.0);
    let bearing_deg = cos_theta.acos().to_degrees();

    Some(BearingEstimate {
        tdoa_sec,
        bearing_deg,
        correlation_peak: best_val.clamp(0.0, 1.0),
    })
}

// ============================================================================
// 5. BUILT-IN TRITON KERNEL PRESETS (BLUE WHALE B-CALL & FISH CHORUS)
// ============================================================================

/// Generate a synthetic 2D spectrogram kernel for NE Pacific Blue Whale B-call 3rd harmonic (~48 -> 44 Hz downsweep)
/// ready to run directly inside `run_template_match` (`xcorr.rs`).
pub fn generate_blue_whale_bcall_template(
    freqs_hz: &[f64],
    dt_sec: f64,
) -> Option<(usize, usize, usize, Vec<f32>)> {
    let k_lo = freqs_hz.partition_point(|&f| f < 38.0);
    let k_hi = freqs_hz.partition_point(|&f| f <= 54.0);
    let bins = k_hi.saturating_sub(k_lo);
    let cols = ((8.0 / dt_sec.max(0.05)).round() as usize).clamp(6, 80);
    if bins < 3 {
        return None;
    }
    let mut tpl = vec![-20.0f32; cols * bins];
    for c in 0..cols {
        let frac = c as f64 / (cols - 1) as f64;
        let f_center = 48.0 - 4.0 * frac; // classic 48 -> 44 Hz downsweep
        for b in 0..bins {
            let df = freqs_hz[k_lo + b] - f_center;
            let amp = (-0.5 * (df / 1.5).powi(2)).exp();
            tpl[c * bins + b] = (-20.0 + 35.0 * amp) as f32;
        }
    }
    Some((k_lo, cols, bins, tpl))
}

/// Generate a synthetic low-frequency Fish Pulse / Chorus kernel (100–400 Hz short harmonic pulse).
pub fn generate_fish_chorus_template(
    freqs_hz: &[f64],
    dt_sec: f64,
) -> Option<(usize, usize, usize, Vec<f32>)> {
    let k_lo = freqs_hz.partition_point(|&f| f < 100.0);
    let k_hi = freqs_hz.partition_point(|&f| f <= 450.0);
    let bins = k_hi.saturating_sub(k_lo);
    let cols = ((0.6 / dt_sec.max(0.01)).round() as usize).clamp(4, 40);
    if bins < 3 {
        return None;
    }
    let mut tpl = vec![-15.0f32; cols * bins];
    for c in 0..cols {
        let env = (-0.5 * ((c as f64 - cols as f64 * 0.5) / (cols as f64 * 0.25)).powi(2)).exp();
        for b in 0..bins {
            let f = freqs_hz[k_lo + b];
            let f_env = (-0.5 * ((f - 250.0) / 70.0).powi(2)).exp();
            tpl[c * bins + b] = (-15.0 + 30.0 * env * f_env) as f32;
        }
    }
    Some((k_lo, cols, bins, tpl))
}

// ============================================================================
// 6. RIGHT WHALE UPSWEEP EDGE DETECTOR & CLICK WAVEFORM TEMPLATE MATCHING
// ============================================================================

/// PAMGuard / Gillespie (2004) North Atlantic Right Whale 50–250 Hz arched upsweep edge-kernel detector.
///
/// Computes a low-frequency spectrogram, applies background normalization, and correlates an arched
/// upsweep kernel (~70 -> 200 Hz over ~1.0 s) across time to flag contact upcalls scoring >= `min_score`.
pub fn run_right_whale_upsweep_detector(
    samples: &[f64],
    sr: f64,
    min_score: f64,
) -> Vec<DetectionEvent> {
    if samples.len() < 256 || !sr.is_finite() || sr < 600.0 {
        return Vec::new();
    }
    let nfft = ((sr * 0.128).round() as usize).next_power_of_two().clamp(128, 4096);
    let spec = match soniclet_dsp::compute_spectrogram(
        samples,
        sr,
        &SpectrogramConfig {
            nfft,
            overlap_pct: 75.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };

    let k_lo = spec.freqs_hz.partition_point(|&f| f < 50.0).min(spec.nfreq.saturating_sub(1));
    let k_hi = spec.freqs_hz.partition_point(|&f| f <= 250.0).clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;
    if nb < 3 || spec.ntime < 8 {
        return Vec::new();
    }

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-4);
    let tpl_cols = ((1.0 / dt).round() as usize).clamp(6, spec.ntime);

    // Build zero-mean arched upsweep edge kernel: f(u) = 75 + 125 * u^1.3 (50-250 Hz)
    let mut kernel = vec![0.0_f64; tpl_cols * nb];
    let mut k_sum = 0.0;
    for c in 0..tpl_cols {
        let u = c as f64 / (tpl_cols - 1).max(1) as f64;
        let f_track = 75.0 + 125.0 * u.powf(1.3);
        for b in 0..nb {
            let f = spec.freqs_hz[k_lo + b];
            let df = (f - f_track).abs();
            // Positive ridge along upsweep, negative Mexican-hat flanks for edge contrast
            let val = (-0.5 * (df / 16.0).powi(2)).exp()
                - 0.45 * (-0.5 * ((df - 32.0) / 18.0).powi(2)).exp();
            kernel[c * nb + b] = val;
            k_sum += val;
        }
    }
    let k_mean = k_sum / kernel.len() as f64;
    let mut k_norm2 = 0.0;
    for v in &mut kernel {
        *v -= k_mean;
        k_norm2 += *v * *v;
    }
    let k_norm = k_norm2.sqrt().max(1e-12);

    // Per-frequency median subtraction to suppress stationary ship lines
    let mut bg = vec![0.0_f64; nb];
    let mut col_buf = Vec::with_capacity(spec.ntime);
    for b in 0..nb {
        col_buf.clear();
        for t in 0..spec.ntime {
            col_buf.push(spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64);
        }
        col_buf.sort_by(|a, c| a.total_cmp(c));
        bg[b] = col_buf[col_buf.len() / 2];
    }

    let n_pos = spec.ntime.saturating_sub(tpl_cols) + 1;
    let mut scores = Vec::with_capacity(n_pos);
    let mut snrs = Vec::with_capacity(n_pos);
    for t0 in 0..n_pos {
        let mut patch_sum = 0.0;
        let mut max_snr = 0.0_f64;
        for c in 0..tpl_cols {
            let base = (t0 + c) * spec.nfreq + k_lo;
            for b in 0..nb {
                let v = (spec.psd_db_f32[base + b] as f64 - bg[b]).max(0.0);
                patch_sum += v;
                max_snr = max_snr.max(v);
            }
        }
        let p_mean = patch_sum / (tpl_cols * nb) as f64;
        let mut dot = 0.0;
        let mut p_norm2 = 0.0;
        for c in 0..tpl_cols {
            let base = (t0 + c) * spec.nfreq + k_lo;
            for b in 0..nb {
                let v = (spec.psd_db_f32[base + b] as f64 - bg[b]).max(0.0) - p_mean;
                dot += v * kernel[c * nb + b];
                p_norm2 += v * v;
            }
        }
        let corr = if p_norm2 > 1e-9 && max_snr >= 6.0 {
            (dot / (p_norm2.sqrt() * k_norm)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        scores.push(corr);
        snrs.push(max_snr);
    }

    // Non-maximum suppression over local windows of length `tpl_cols`
    let thresh = min_score.clamp(0.05, 0.99);
    let mut events = Vec::new();
    let mut t = 0usize;
    while t < n_pos {
        if scores[t] >= thresh {
            let mut best_t = t;
            let mut best_sc = scores[t];
            let end_win = (t + tpl_cols).min(n_pos);
            for (idx, &sc) in scores.iter().enumerate().take(end_win).skip(t + 1) {
                if sc > best_sc {
                    best_sc = sc;
                    best_t = idx;
                }
            }
            let start_sec = (spec.times_sec[best_t] - 0.5 * dt).max(0.0);
            let end_sec = spec.times_sec[(best_t + tpl_cols - 1).min(spec.ntime - 1)] + 0.5 * dt;
            events.push(DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: 50.0,
                high_freq_hz: 250.0,
                peak_freq_hz: Some(135.0),
                snr_db: snrs[best_t],
                confidence: best_sc,
                label: "RightWhale_Upcall".into(),
                detector: "PAMGuard_RightWhaleUpsweep".into(),
                notes: format!("upsweep_score={:.3}, peak_snr={:.1} dB", best_sc, snrs[best_t]),
            });
            t = best_t + tpl_cols;
        } else {
            t += 1;
        }
    }
    events
}

/// Time-domain normalized cross-correlation peak between a click waveform and a reference template
/// across small lags (`-max_lag..=+max_lag`), returning peak similarity in `[-1.0, 1.0]`.
pub fn match_click_waveform_template(click_waveform: &[f64], template: &[f64]) -> f64 {
    let n = click_waveform.len().min(template.len());
    if n < 4 {
        return 0.0;
    }
    let x = &click_waveform[..n];
    let y = &template[..n];
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let nx = x.iter().map(|&v| (v - mx).powi(2)).sum::<f64>().sqrt();
    let ny = y.iter().map(|&v| (v - my).powi(2)).sum::<f64>().sqrt();
    let denom = nx * ny;
    if denom <= 1e-18 {
        return 0.0;
    }

    let max_lag = (n / 4).clamp(1, 32) as isize;
    let mut best = f64::NEG_INFINITY;
    for lag in -max_lag..=max_lag {
        let mut dot = 0.0_f64;
        for (i, &xv) in x.iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && j < n as isize {
                dot += (xv - mx) * (y[j as usize] - my);
            }
        }
        best = best.max((dot / denom).clamp(-1.0, 1.0));
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

#[cfg(test)]
mod pamguard_and_triton_remora_tests {
    use super::*;
    use crate::airgun::{run_airgun_detector, AirgunConfig};
    use crate::fin_whale::{run_fin_whale_index, FinWhaleConfig};
    use crate::spice::{run_spice_click_detector, SpiceClickConfig};
    use soniclet_dsp::{compute_ltsa_columns, compute_spectrogram, LtsaConfig};
    use std::f64::consts::PI;

    #[test]
    fn airgun_detector_verifies_regular_ipi_survey_line() {
        let fs = 2_000.0;
        let dur = 35usize;
        let mut x = vec![0.0f64; fs as usize * dur];
        let mut rng: u64 = 101;
        for s in &mut x {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 5.0;
        }
        // Inject 4 regular seismic airgun shots spaced exactly 8.0 seconds apart (at 4, 12, 20, 28 s)
        for &t_shot in &[4.0, 12.0, 20.0, 28.0] {
            let c = (t_shot * fs) as usize;
            for d in 0..400 {
                let env = (-(d as f64) / 80.0).exp();
                x[c + d] += 800.0 * env * (2.0 * PI * 90.0 * (d as f64) / fs).sin();
            }
        }
        let hits = run_airgun_detector(&x, fs, &AirgunConfig::default()).unwrap();
        assert_eq!(hits.len(), 4, "Expected 4 confirmed airgun pulses, got {}", hits.len());
    }

    #[test]
    fn fin_whale_20hz_index_detects_chorus_bout() {
        let fs = 200.0;
        let n = (fs * 30.0) as usize;
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 55;
        for (i, sample) in x.iter_mut().enumerate().take(n) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 20.0;
            let t = i as f64 / fs;
            let call = if (5.0..=25.0).contains(&t) {
                120.0 * (2.0 * PI * 21.0 * t).sin()
            } else {
                0.0
            };
            *sample = noise + call;
        }
        let ltsa = compute_ltsa_columns(
            &x,
            fs,
            &LtsaConfig {
                tave_sec: 2.0,
                nfft: 100,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
        )
        .unwrap();
        let res = run_fin_whale_index(
            &ltsa,
            &FinWhaleConfig {
                min_bout_sec: 10.0,
                ..Default::default()
            },
        );
        assert_eq!(res.bouts.len(), 1);
    }

    #[test]
    fn pamguard_whistle_moan_gpl_sweep_classifier_and_tdoa_bearing_all_work() {
        // 1. PAMGuard Whistle & Moan + GPL on an FM upsweep whistle (2 kHz -> 5 kHz)
        let fs = 16_000.0;
        let n = 32_000usize;
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 2027;
        for (i, sample) in x.iter_mut().enumerate().take(n) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 10.0;
            let t = i as f64 / fs;
            let sig = if (0.5..=1.2).contains(&t) {
                let f_t = 2000.0 + 3000.0 * ((t - 0.5) / 0.7);
                let phase = 2.0 * PI * (2000.0 * (t - 0.5) + 0.5 * (3000.0 / 0.7) * (t - 0.5).powi(2));
                let _ = f_t;
                500.0 * phase.sin()
            } else {
                0.0
            };
            *sample = noise + sig;
        }
        let spec = compute_spectrogram(
            &x,
            fs,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 50.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
        )
        .unwrap();

        let contours = run_whistle_and_moan(
            &spec,
            &WhistleMoanConfig {
                low_freq_hz: 1500.0,
                high_freq_hz: 6000.0,
                snr_threshold_db: 8.0,
                min_duration_sec: 0.2,
                min_contour_bins: 6,
            },
        );
        assert_eq!(contours.len(), 1);
        assert!(contours[0].mean_slope_hz_per_sec > 2000.0);

        let gpl_hits = run_gpl_detector(
            &spec,
            &GplConfig {
                low_freq_hz: 1500.0,
                high_freq_hz: 6000.0,
                nu: 2.0,
                threshold_multiplier: 5.0,
                min_duration_sec: 0.2,
            },
        );
        assert!(!gpl_hits.is_empty());

        // 2. Stereo TDOA Bearing Localizer exact physics check!
        // Sound speed c = 1500 m/s, spacing d = 1.5 m => max delay = 1.0 ms.
        // For bearing 60 deg => cos(60) = 0.5 => true TDOA = 0.5 ms = 50 samples @ 100 kHz!
        let fs_b = 100_000.0;
        let mut ch0 = vec![0.0f64; 2000];
        let mut ch1 = vec![0.0f64; 2000];
        for i in 500..600 {
            let env = (-0.5 * ((i as f64 - 550.0) / 10.0).powi(2)).exp();
            let val = env * (2.0 * PI * 15_000.0 * (i as f64) / fs_b).sin();
            ch0[i] = val;
            ch1[i + 50] = val; // delayed by exactly 0.5 ms!
        }
        let bearing = estimate_tdoa_bearing(&ch0, &ch1, fs_b, 1.5, 1500.0).unwrap();
        assert!(
            (bearing.bearing_deg - 60.0).abs() < 1.0,
            "Expected 60 deg bearing, got {:.2} deg",
            bearing.bearing_deg
        );

        // 3. Beaked Whale Upsweep Click Classifier + CTI + Chinese Whispers
        let mut bw = vec![0.0f64; 50_000];
        for k in 0..4 {
            let c = 8_000 + k * 10_000; // 100 ms ICI
            for d in -40i32..=40 {
                let t_ms = d as f64 / 100.0; // -0.4 .. +0.4 ms
                let env = (-0.5 * (t_ms / 0.14).powi(2)).exp();
                // Upsweep from 30 kHz to 46 kHz across 0.8 ms (+20 kHz/ms!)
                let phase = 2.0 * PI * (38.0 * t_ms + 0.5 * 20.0 * t_ms * t_ms);
                bw[(c + d) as usize] = 1500.0 * env * phase.cos();
            }
        }
        let clicks = run_spice_click_detector(
            &bw,
            fs_b,
            &SpiceClickConfig {
                low_freq_hz: 20_000.0,
                high_freq_hz: 49_000.0,
                tkeo_mad_multiplier: 10.0,
                min_ici_ms: 20.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut classified = classify_clicks_pamguard(&bw, fs_b, &clicks, PamGuardClickPreset::BeakedWhaleSweep);
        assert_eq!(classified.len(), 4);
        assert!(classified[0].sweep_rate_khz_per_ms > 5.0);
        assert_eq!(classified[0].species_class, "BeakedWhale_FM");
        let trains = identify_click_trains(&mut classified, 300.0, 0.2, 3);
        assert_eq!(trains, 1);
        let n_clusters = chinese_whispers_cluster_clicks(&mut classified, 0.7, 10);
        assert_eq!(n_clusters, 1);
    }

    #[test]
    fn chinese_whispers_separates_two_distinct_species_with_realistic_spectral_jitter() {
        // Synthesize 10 clicks @ 30 kHz + 10 clicks @ 65 kHz (192 kHz sample rate)
        // embedded in broadband background noise so each single-frame FFT has realistic
        // bin-to-bin Rayleigh/exponential spectral jitter (~5 dB).
        let fs = 192_000.0;
        let total_samples = (fs * 0.5) as usize; // 0.5 s -> 96,000 samples
        let mut sig = vec![0.0f64; total_samples];
        let mut rng: u64 = 0x000D_C1DE_2027_u64;
        for s in &mut sig {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5;
            *s = u * 8.0;
        }

        for k in 0..20usize {
            let center = 4_000 + k * 4_400; // ~22.9 ms spacing
            let f0 = if k < 10 { 30_000.0 } else { 65_000.0 };
            // Slight realistic per-click center-frequency jitter (+/- 1.5 kHz)
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let jitter_hz = (((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5) * 3_000.0;
            let fc = f0 + jitter_hz;
            for d in -50i32..=50 {
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 0.00009).powi(2)).exp();
                sig[(center as i32 + d) as usize] += 1200.0 * env * (2.0 * PI * fc * t).cos();
            }
        }

        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 15_000.0,
                high_freq_hz: 85_000.0,
                tkeo_mad_multiplier: 10.0,
                min_ici_ms: 10.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(clicks.len(), 20, "Expected 20 detected clicks, got {}", clicks.len());

        let mut classified =
            classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::Delphinid);
        assert_eq!(classified.len(), 20);

        let n_clusters = chinese_whispers_cluster_clicks(&mut classified, 0.75, 12);
        assert_eq!(
            n_clusters, 2,
            "Expected 10 clicks @ 30 kHz and 10 clicks @ 65 kHz to form exactly 2 clusters, got {}",
            n_clusters
        );

        let c0 = classified[0].cluster_id.unwrap();
        let c1 = classified[10].cluster_id.unwrap();
        assert_ne!(c0, c1, "30 kHz and 65 kHz species must receive distinct cluster IDs");
        for (idx, item) in classified.iter().enumerate() {
            let expected = if idx < 10 { c0 } else { c1 };
            assert_eq!(
                item.cluster_id,
                Some(expected),
                "Click {} assigned to wrong cluster",
                idx
            );
        }
    }

    #[test]
    fn right_whale_upsweep_and_click_waveform_template_match_work() {
        // 1. Synthesize a 4 s clip @ 2000 Hz containing a 1.0 s Right Whale upcall (75 -> 200 Hz)
        let sr = 2_000.0;
        let n = (sr * 4.0) as usize;
        let mut rng: u64 = 55;
        let mut sig = vec![0.0_f64; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.05;
            let t = i as f64 / sr;
            let mut s = noise;
            if (1.2..=2.2).contains(&t) {
                let u = t - 1.2;
                // Instantaneous frequency ~ 75 + 125 * u^1.3 -> integrate phase
                let phase = 2.0 * PI * (75.0 * u + (125.0 / 2.3) * u.powf(2.3));
                let env = (PI * u).sin().max(0.0);
                s += 1.2 * env * phase.sin();
            }
            *slot = s;
        }
        let hits = run_right_whale_upsweep_detector(&sig, sr, 0.35);
        assert_eq!(hits.len(), 1, "Expected 1 Right Whale upcall, got {:?}", hits);
        assert!(hits[0].start_sec >= 0.8 && hits[0].start_sec <= 1.6);

        // 2. Click waveform template matching with 3-sample lag
        let tpl: Vec<f64> = (0..64)
            .map(|i| {
                let x = (i as f64 - 32.0) / 5.0;
                (-0.5 * x * x).exp() * (2.0 * PI * 0.18 * i as f64).cos()
            })
            .collect();
        let mut shifted = vec![0.0_f64; 64];
        shifted[3..64].copy_from_slice(&tpl[..(64 - 3)]);
        let score = match_click_waveform_template(&shifted, &tpl);
        assert!(score > 0.95, "Expected template match > 0.95, got {:.3}", score);
    }
}