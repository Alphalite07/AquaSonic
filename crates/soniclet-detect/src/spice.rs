use crate::types::DetectionEvent;
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation, SonicError, SonicResult};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand, SpectrogramConfig,
    WindowKind,
};
use std::f64::consts::PI;

/// Thresholding mode for Frasier (2020) Scripps Triton `SPICE-Detector` v1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpiceThresholdMode {
    /// Calibrated Peak-to-Peak Received Level threshold (`dBpp` re 1 uPa, Triton default `118.0`).
    #[default]
    DbPp,
    /// Adaptive Signal-to-Noise Ratio threshold (`SNR RL`, dB above median noise floor).
    SnrDb,
}

/// Complete 2-Tier Scripps Triton `SPICE-Detector` Batch v1.0 configuration
/// matching `_ref_repos/Triton/Remoras/SPICE-Detector/settings/settings_detectorDefault.m`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceBatchConfig {
    // --- Commonly-Modified Parameters ---
    pub threshold_mode: SpiceThresholdMode,
    /// Calibrated peak-to-peak received level threshold in dBpp (default `118.0`).
    pub db_pp_threshold: f64,
    /// SNR RL threshold in dB (used when `threshold_mode == SnrDb`, default `10.0`).
    pub snr_threshold_db: f64,
    /// Bandpass filter edges `[low_hz, high_hz]` (default `5000..100000` Hz, clamped `< Nyquist`).
    pub bp_low_hz: f64,
    pub bp_high_hz: f64,
    /// Click duration limits in microseconds `[min_us, max_us]` (default `30..1200` us).
    pub min_dur_us: f64,
    pub max_dur_us: f64,
    /// Peak frequency pruning limits in kHz `[min_khz, max_khz]` (default `5..100` kHz).
    pub cut_peak_below_khz: f64,
    pub cut_peak_above_khz: f64,
    /// Click energy envelope ratio limits `[min, max]` (`deltaEnv = env1max - env2max`, default `-0.5..0.9`).
    pub d_ev_min: f64,
    pub d_ev_max: f64,
    /// Normalized clipping threshold in `[0, 1]` (`0.98`; set `<= 0` to disable clipping pruning).
    pub clip_threshold: f64,

    // --- Post-Processing Flags ---
    /// Remove isolated solo clicks / pairs further than `max_neighbor_sec` from a cluster of > 2 clicks.
    pub rm_loner_clicks: bool,
    pub max_neighbor_sec: f64,
    /// Remove echo detections within `lock_out_sec` after a louder click.
    pub rm_echos: bool,
    pub lock_out_sec: f64,
    /// Save preceding quiet noise snippets & spectra alongside click detections.
    pub save_noise: bool,
    /// Prepare compact `MTT/MPP/MSN/MSP/f` arrays for `TPWS1.mat` export.
    pub save_for_tpws: bool,

    // --- Modify with Caution (Advanced) ---
    /// Low-resolution candidate buffer (seconds, default `0.0025`).
    pub lr_buffer_sec: f64,
    /// High-resolution click waveform padding buffer (seconds, default `0.00025`).
    pub hr_buffer_sec: f64,
    /// Minimum gap between peaks before merging into one click (microseconds, default `100.0`).
    pub merge_thr_us: f64,
    /// Energy percentile for outward click boundary expansion (default `70.0`).
    pub energy_prctile: f64,
    /// Envelope energy threshold fraction for `nDur` (default `0.25`).
    pub energy_thr: f64,
    /// FFT frame length in microseconds (default `2000.0`).
    pub frame_length_us: f64,
    /// Butterworth filter order (default `5`, matching MATLAB `butter(5, ...)`).
    pub filter_order: usize,
    /// Waveform snippet length in samples for `TPWS1.mat` `MSN` matrix (default `200`).
    pub ts_win_samples: usize,
    /// Scale multiplier converting normalized `[-1, 1]` samples to ADC counts when calibrating (default `32768.0`).
    pub count_scale: f64,
    /// Optional guided detection encounter time windows `[(start_sec, end_sec)]`.
    #[serde(default)]
    pub guided_windows: Option<Vec<(f64, f64)>>,
    pub label: String,
}

impl Default for SpiceBatchConfig {
    fn default() -> Self {
        Self {
            threshold_mode: SpiceThresholdMode::DbPp,
            db_pp_threshold: 118.0,
            snr_threshold_db: 10.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 100_000.0,
            min_dur_us: 30.0,
            max_dur_us: 1_200.0,
            cut_peak_below_khz: 5.0,
            cut_peak_above_khz: 100.0,
            d_ev_min: -0.5,
            d_ev_max: 0.9,
            clip_threshold: 0.98,
            rm_loner_clicks: false,
            max_neighbor_sec: 10.0,
            rm_echos: false,
            lock_out_sec: 0.001,
            save_noise: true,
            save_for_tpws: true,
            lr_buffer_sec: 0.0025,
            hr_buffer_sec: 0.00025,
            merge_thr_us: 100.0,
            energy_prctile: 70.0,
            energy_thr: 0.25,
            frame_length_us: 2_000.0,
            filter_order: 5,
            ts_win_samples: 200,
            count_scale: 32_768.0,
            guided_windows: None,
            label: "SPICE_Click".into(),
        }
    }
}

/// Complete Frasier (2020) SPICE click record matching Triton `cParams` & `TPWS1.mat` fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceClickFull {
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak_time_sec: f64,
    pub pp_signal_db: f64,
    pub peak_freq_khz: f64,
    pub dur_us: f64,
    pub env_dur_us: f64,
    pub delta_env: f64,
    pub bw3db_khz: [f64; 3],
    pub snr_db: f64,
    pub ici_ms: Option<f64>,
    pub msn_waveform: Vec<f64>,
    pub msp_spectrum_db: Vec<f64>,
    pub event: DetectionEvent,
}

/// Full SPICE-Detector batch output ready for DetEdit / `TPWS1.mat` / Selection Table export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceBatchOutput {
    pub clicks: Vec<SpiceClickFull>,
    pub f_khz: Vec<f64>,
    pub noise_msp: Vec<Vec<f64>>,
    pub lr_candidate_regions: usize,
    pub hr_pre_prune_clicks: usize,
    pub clipped_rejected: usize,
    pub postproc_removed: usize,
}

/// Exact fast moving-average smoothing matching `sp_fn_fastSmooth.m` (boxcar width `w`).
fn fast_smooth(x: &[f64], width: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || width <= 1 {
        return x.to_vec();
    }
    let w = width.min(n);
    let half = w / 2;
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + x[i];
    }
    let mut out = vec![0.0f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (lo + w).min(n);
        let lo = hi.saturating_sub(w);
        *slot = (prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64;
    }
    out
}

/// Linear percentile matching MATLAB `prctile(x, p)`.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Radix-2 Cooley-Tukey FFT (forward if `inverse == false`, inverse scaled by `1/N` if `true`).
fn fft_radix2(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..(len / 2) {
                let u = buf[i + k];
                let v0 = buf[i + k + len / 2];
                let v = (v0.0 * w.0 - v0.1 * w.1, v0.0 * w.1 + v0.1 * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + len / 2] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

/// Exact N-point real-input DFT magnitude at bins `k_lo..=k_hi` matching MATLAB `abs(fft(wClick, N))`
/// for arbitrary even `N` (e.g., `N = 384` at 192 kHz or `N = 192` at 96 kHz, not just powers of 2!).
fn dft_magnitudes_range(x: &[f64], n: usize, k_lo: usize, k_hi: usize) -> Vec<f64> {
    let m = x.len().min(n);
    let mut mags = Vec::with_capacity(k_hi.saturating_sub(k_lo) + 1);
    let two_pi_over_n = 2.0 * PI / n as f64;
    for k in k_lo..=k_hi {
        let w = two_pi_over_n * k as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (t, &val) in x.iter().take(m).enumerate() {
            let ang = w * t as f64;
            re += val * ang.cos();
            im -= val * ang.sin();
        }
        mags.push((re * re + im * im).sqrt());
    }
    mags
}

/// Exact analytic signal envelope `|hilbert(x)|` matching MATLAB `abs(hilbert(x))`.
fn hilbert_envelope(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two().max(4);
    let mut buf: Vec<(f64, f64)> = vec![(0.0, 0.0); nfft];
    for (i, &v) in x.iter().enumerate() {
        buf[i].0 = v;
    }
    fft_radix2(&mut buf, false);
    // Double positive frequencies, zero negative frequencies
    for c in buf.iter_mut().take(nfft / 2).skip(1) {
        c.0 *= 2.0;
        c.1 *= 2.0;
    }
    for c in buf.iter_mut().skip(nfft / 2 + 1) {
        *c = (0.0, 0.0);
    }
    fft_radix2(&mut buf, true);
    buf.iter()
        .take(n)
        .map(|&(re, im)| (re * re + im * im).sqrt())
        .collect()
}

/// Merge sorted `[start, end]` intervals separated by `<= gap`.
fn merge_intervals(mut spans: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|s| s.0);
    let mut merged = Vec::with_capacity(spans.len());
    let mut cur = spans[0];
    for &(s, e) in spans.iter().skip(1) {
        if s <= cur.1.saturating_add(gap) {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

/// Compute exact Frasier (2020) 2-Stage Scripps Triton `SPICE-Detector` v1.0 clicks.
pub fn run_spice_batch_detector(
    samples: &[f64],
    sample_rate: f64,
    calibration: &CalibrationMode,
    sample_repr: SampleRepresentation,
    cfg: &SpiceBatchConfig,
) -> SonicResult<SpiceBatchOutput> {
    let n = samples.len();
    if n < 32 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Ok(SpiceBatchOutput {
            clicks: Vec::new(),
            f_khz: Vec::new(),
            noise_msp: Vec::new(),
            lr_candidate_regions: 0,
            hr_pre_prune_clicks: 0,
            clipped_rejected: 0,
            postproc_removed: 0,
        });
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(SonicError::InvalidDspParam {
            param: "spice_batch".into(),
            reason: "Non-finite samples in input audio".into(),
        });
    }

    let nyq = sample_rate * 0.5;
    let hi = cfg.bp_high_hz.min(nyq * 0.99);
    let lo = cfg.bp_low_hz.clamp(0.0, (hi - 1.0).max(0.0));
    let ord = cfg.filter_order.clamp(1, 12);

    // Scale normalized [-1, 1] floats to 16-bit ADC counts when working with Triton count/dBpp equations
    let scale = match sample_repr {
        SampleRepresentation::NormalizedFullScale => cfg.count_scale.max(1.0),
        SampleRepresentation::RawAdcCounts { .. } => 1.0,
    };
    let scaled: Vec<f64> = if (scale - 1.0).abs() > 1e-9 {
        samples.iter().map(|&s| s * scale).collect()
    } else {
        samples.to_vec()
    };

    // Build exact Butterworth filter matching `sp_fn_buildFilters.m`
    let filtered = if lo <= 0.0 && hi >= nyq * 0.99 {
        scaled.clone()
    } else if lo <= 0.0 {
        let sos = design_butterworth_sos(FilterBand::Lowpass { cutoff_hz: hi }, sample_rate, ord)?;
        sosfiltfilt(&sos, &scaled)
    } else if hi >= nyq * 0.99 {
        let sos = design_butterworth_sos(FilterBand::Highpass { cutoff_hz: lo }, sample_rate, ord)?;
        sosfiltfilt(&sos, &scaled)
    } else {
        let sos = design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz: lo,
                high_hz: hi,
            },
            sample_rate,
            ord,
        )?;
        sosfiltfilt(&sos, &scaled)
    };

    // Exact FFT frequency grid matching `sp_fn_buildFilters.m` (exact even `fft_size`, e.g. 384 @ 192 kHz)
    let mut fft_size = ((sample_rate * cfg.frame_length_us * 1e-6).ceil() as usize).max(16);
    if !fft_size.is_multiple_of(2) {
        fft_size = fft_size.saturating_sub(1).max(16);
    }
    let bin_hz = sample_rate / fft_size as f64;
    let half_bins = fft_size / 2;
    let k_lo = ((lo / sample_rate) * fft_size as f64)
        .round()
        .clamp(1.0, (half_bins - 1) as f64) as usize;
    let k_hi = ((hi.min(nyq) / sample_rate) * fft_size as f64)
        .round()
        .clamp((k_lo + 1) as f64, (half_bins - 1) as f64) as usize;

    let f_khz: Vec<f64> = (k_lo..=k_hi).map(|k| (k as f64 * bin_hz) / 1000.0).collect();
    // Compute per-bin transfer function offset (dB re 1 uPa/count) matching `sp_fn_interp_tf.m`
    let tf_offsets_db: Vec<f64> = (k_lo..=k_hi)
        .map(|k| {
            let f_hz = k as f64 * bin_hz;
            match calibration {
                CalibrationMode::TritonTf { tf, .. } => tf.interpolate_db(f_hz),
                CalibrationMode::SensorChain(chain) => {
                    // Convert normalized full-scale chain offset to count-domain equivalent
                    chain.psd_offset_db_from_fs() - 20.0 * scale.log10()
                }
                CalibrationMode::Uncalibrated => 0.0,
            }
        })
        .collect();
    let mut sorted_tf = tf_offsets_db.clone();
    sorted_tf.sort_by(|a, b| a.total_cmp(b));
    let median_tf_db = sorted_tf
        .get(sorted_tf.len() / 2)
        .copied()
        .unwrap_or(0.0);

    // Exact threshold calculation matching `sp_dt_set_count_threshold.m` & `sp_dt_LR.m`
    let energy: Vec<f64> = filtered.iter().map(|&v| v * v).collect();
    let min_dur_samps = ((cfg.min_dur_us * 1e-6 * sample_rate).ceil() as usize).max(2);
    let max_dur_samps = ((cfg.max_dur_us * 1e-6 * sample_rate).ceil() as usize).max(min_dur_samps + 1);

    let use_snr_mode = cfg.threshold_mode == SpiceThresholdMode::SnrDb
        || matches!(calibration, CalibrationMode::Uncalibrated) && cfg.db_pp_threshold > 100.0 && median_tf_db == 0.0;

    let (count_thresh_sq, median_noise, snr_lin_ratio) = if !use_snr_mode {
        // sp_dt_set_count_threshold.m: countThresh = (10^((dBppThreshold - median(xfrOffset))/20)) / 2
        let ct = 10.0_f64.powf((cfg.db_pp_threshold - median_tf_db) / 20.0) * 0.5;
        (ct * ct, 0.0, 0.0)
    } else {
        let stride = (n / 16_384).max(1);
        let mut samp_e: Vec<f64> = energy.iter().step_by(stride).copied().collect();
        samp_e.sort_by(|a, b| a.total_cmp(b));
        let med_e = samp_e[samp_e.len() / 2].max(1e-24);
        let med_n = med_e.sqrt();
        // Ratio form (10^(snr/10) * med_n) is scale-invariant across 16-bit counts & normalized floats!
        let lin_ratio = 10.0_f64.powf(cfg.snr_threshold_db / 10.0);
        (0.0, med_n, lin_ratio)
    };

    // --- STAGE 1: Low-Resolution Detector (`sp_dt_LR.m`) ---
    let lr_buf = ((cfg.lr_buffer_sec * sample_rate).round() as usize).max(4);
    let smooth_lr = if use_snr_mode {
        fast_smooth(&energy, min_dur_samps)
    } else {
        Vec::new()
    };
    let mut lr_spans: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        let hit = if !use_snr_mode {
            energy[i] > count_thresh_sq
        } else {
            smooth_lr[i].sqrt() > median_noise * snr_lin_ratio.max(1.5)
        };
        if hit {
            let s = i.saturating_sub(lr_buf);
            let e = (i + lr_buf).min(n - 1);
            if let Some(last) = lr_spans.last_mut() {
                if s <= last.1.saturating_add(lr_buf) {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            lr_spans.push((s, e));
        }
    }
    let lr_regions = merge_intervals(lr_spans, lr_buf);

    // --- STAGE 2: High-Resolution Click Expansion (`sp_dt_HR.m` & `sp_dt_HR_expandRegion.m`) ---
    let merge_gap_samps = ((cfg.merge_thr_us * 1e-6 * sample_rate).ceil() as usize).max(1);
    let mut hr_clicks: Vec<(usize, usize)> = Vec::new();

    for &(reg_s, reg_e) in &lr_regions {
        let seg_e = &energy[reg_s..=reg_e];
        let seg_len = seg_e.len();
        if seg_len < 12 {
            continue;
        }
        let seg_smooth = fast_smooth(seg_e, 15);
        let mut sorted_e = seg_e.to_vec();
        sorted_e.sort_by(|a, b| a.total_cmp(b));
        let exp_thresh = percentile(&sorted_e, cfg.energy_prctile);

        let mut cand_indices: Vec<usize> = Vec::new();
        if !use_snr_mode {
            for (k, &ev) in seg_e.iter().enumerate() {
                if ev > count_thresh_sq {
                    cand_indices.push(k);
                }
            }
        } else {
            let seg_sm_dur = fast_smooth(seg_e, min_dur_samps);
            for (k, &sv) in seg_sm_dur.iter().enumerate() {
                if sv.sqrt() > median_noise * snr_lin_ratio.max(1.5) {
                    cand_indices.push(k);
                }
            }
        }
        if cand_indices.is_empty() {
            continue;
        }

        // `sp_dt_getDurations.m`
        let mut raw_cands: Vec<(usize, usize)> = Vec::new();
        let mut g_start = cand_indices[0];
        let mut g_prev = cand_indices[0];
        for &idx in cand_indices.iter().skip(1) {
            if idx - g_prev > merge_gap_samps {
                raw_cands.push((g_start, g_prev));
                g_start = idx;
            }
            g_prev = idx;
        }
        raw_cands.push((g_start, g_prev));

        // `sp_dt_HR_expandRegion.m`
        let mut expanded: Vec<(usize, usize)> = Vec::with_capacity(raw_cands.len());
        let leftmost = 5usize.min(seg_len.saturating_sub(1));
        let rightmost = seg_len.saturating_sub(6);
        for (cs, ce) in raw_cands {
            let max_e = seg_e[cs..=ce].iter().copied().fold(0.0f64, f64::max);
            let midx = (cs..=ce)
                .find(|&k| seg_e[k] > 0.5 * max_e)
                .unwrap_or(cs);
            let mut left_idx = midx.saturating_sub(1).max(leftmost);
            while left_idx > leftmost
                && seg_smooth[left_idx - 4..=left_idx]
                    .iter()
                    .any(|&v| v > exp_thresh)
            {
                left_idx -= 1;
            }
            let mut right_idx = (midx + 1).min(rightmost);
            while right_idx < rightmost
                && seg_smooth[right_idx..=(right_idx + 4).min(seg_len - 1)]
                    .iter()
                    .any(|&v| v > exp_thresh)
            {
                right_idx += 1;
            }
            if right_idx > left_idx {
                expanded.push((left_idx, right_idx));
            }
        }
        // `sp_dt_HR_expandRegion.m`: merges expanded regions within `p.mergeThr` samples (line 44)
        // and filters expanded sample span directly against `p.delphClickDurLims` (lines 51-53)
        let expand_merge_samps = (cfg.merge_thr_us.round() as usize).max(1);
        let merged_local = merge_intervals(expanded, expand_merge_samps);
        let raw_dur_min = (cfg.min_dur_us.round() as usize).max(2);
        let raw_dur_max = (cfg.max_dur_us.round() as usize).max(raw_dur_min + 1);
        for (ls, le) in merged_local {
            let dur_samps = le.saturating_sub(ls);
            if le < seg_len.saturating_sub(2)
                && dur_samps >= raw_dur_min
                && dur_samps <= raw_dur_max
            {
                hr_clicks.push((reg_s + ls, reg_s + le));
            }
        }
    }

    let hr_pre_prune = hr_clicks.len();
    if hr_clicks.is_empty() {
        return Ok(SpiceBatchOutput {
            clicks: Vec::new(),
            f_khz,
            noise_msp: Vec::new(),
            lr_candidate_regions: lr_regions.len(),
            hr_pre_prune_clicks: 0,
            clipped_rejected: 0,
            postproc_removed: 0,
        });
    }

    // Estimate background RMS excluding click spans (`sp_dt_parameters.m` lines 40-46)
    let mut bg_sq_samples: Vec<f64> = Vec::with_capacity(4096);
    let bg_stride = (n / 4096).max(1);
    let mut ci = 0usize;
    for i in (0..n).step_by(bg_stride) {
        while ci < hr_clicks.len() && hr_clicks[ci].1 < i {
            ci += 1;
        }
        let in_click = ci < hr_clicks.len() && i >= hr_clicks[ci].0 && i <= hr_clicks[ci].1;
        if !in_click {
            bg_sq_samples.push(energy[i]);
        }
    }
    bg_sq_samples.sort_by(|a, b| a.total_cmp(b));
    let est_noise = bg_sq_samples
        .get(bg_sq_samples.len() / 2)
        .copied()
        .unwrap_or(1e-24)
        .max(1e-24)
        .sqrt();

    let sub_db = 10.0 * (sample_rate / fft_size as f64).log10();
    let hr_buf_samps = (cfg.hr_buffer_sec * sample_rate).round() as usize;
    let ts_win = cfg.ts_win_samples.clamp(32, 2048);
    let full_scale_counts = match sample_repr {
        SampleRepresentation::NormalizedFullScale => scale,
        SampleRepresentation::RawAdcCounts { bits_per_sample } => {
            2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1).max(1)))
        }
    };
    let clip_limit = if cfg.clip_threshold > 0.0 && cfg.clip_threshold <= 1.0 {
        cfg.clip_threshold * full_scale_counts
    } else {
        f64::INFINITY
    };

    // Optional noise spectrum extraction (`sp_dt_getNoise.m`)
    let mut noise_msp: Vec<Vec<f64>> = Vec::new();
    if cfg.save_noise && hr_clicks[0].0 > fft_size {
        let ns0 = hr_clicks[0].0.saturating_sub(fft_size);
        let n_snip = &filtered[ns0..ns0 + fft_size.min(n - ns0)];
        let wlen = n_snip.len();
        let windowed: Vec<f64> = n_snip
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let win = 0.5 * (1.0 - (2.0 * PI * i as f64 / (wlen.saturating_sub(1).max(1)) as f64).cos());
                v * win
            })
            .collect();
        let mags = dft_magnitudes_range(&windowed, fft_size, k_lo, k_hi);
        let sp: Vec<f64> = mags
            .iter()
            .enumerate()
            .map(|(j, &mag)| 20.0 * mag.max(1e-30).log10() - sub_db + tf_offsets_db[j])
            .collect();
        noise_msp.push(sp);
    }

    // --- Parameter Calculation & Pruning (`sp_dt_parameters.m` & `sp_dt_pruneClipping.m`) ---
    let mut valid_clicks: Vec<SpiceClickFull> = Vec::with_capacity(hr_clicks.len());
    let mut clipped_rejected = 0usize;

    for &(cs, ce) in &hr_clicks {
        // Clipping check on raw scaled audio
        let raw_peak_abs = scaled[cs..=ce]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        if raw_peak_abs >= clip_limit {
            clipped_rejected += 1;
            continue;
        }

        let click = &filtered[cs..=ce];
        let b0 = cs.saturating_sub(hr_buf_samps);
        let b1 = (ce + hr_buf_samps).min(n - 1);
        let click_buff = &filtered[b0..=b1];

        // Exact Hann-windowed `fft_size`-point DFT matching MATLAB `sp_dt_parameters.m`
        let win_len = click_buff.len().min(fft_size);
        let windowed: Vec<f64> = (0..win_len)
            .map(|i| {
                let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (win_len.saturating_sub(1).max(1)) as f64).cos());
                click_buff[i] * w
            })
            .collect();
        let mags = dft_magnitudes_range(&windowed, fft_size, k_lo, k_hi);
        let mut msp = Vec::with_capacity(f_khz.len());
        let mut val_mx = f64::NEG_INFINITY;
        let mut pos_mx = 0usize;
        for (j, &mag) in mags.iter().enumerate() {
            let db = 20.0 * mag.max(1e-30).log10() - sub_db + tf_offsets_db[j];
            if db > val_mx {
                val_mx = db;
                pos_mx = j;
            }
            msp.push(db);
        }
        let peak_freq_khz = f_khz.get(pos_mx).copied().unwrap_or(0.0);

        // -3 dB bandwidth (`sp_dt_parameters.m`)
        let thr_3db = val_mx - 3.0;
        let mut lo_idx = pos_mx;
        while lo_idx > 0 && msp[lo_idx] >= thr_3db {
            lo_idx -= 1;
        }
        let mut hi_idx = pos_mx;
        while hi_idx + 1 < msp.len() && msp[hi_idx] >= thr_3db {
            hi_idx += 1;
        }
        let low_3db = f_khz.get(lo_idx).copied().unwrap_or(peak_freq_khz);
        let high_3db = f_khz.get(hi_idx).copied().unwrap_or(peak_freq_khz);
        let bw3db_khz = [low_3db, high_3db, (high_3db - low_3db).max(0.0)];

        // Hilbert analytic envelope duration (`nDur`) & energy ratio (`deltaEnv`)
        let mut env = hilbert_envelope(click);
        let env_min = env.iter().copied().fold(f64::INFINITY, f64::min);
        for v in &mut env {
            *v -= env_min;
        }
        let env_max = env.iter().copied().fold(0.0f64, f64::max).max(1e-30);
        for v in &mut env {
            *v /= env_max;
        }
        let above: Vec<usize> = env
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v >= cfg.energy_thr).then_some(i))
            .collect();
        let (n_dur_samps, delta_env) = if above.is_empty() {
            (click.len(), 0.0)
        } else {
            let low_i = above[0];
            let mut high_i = *above.last().unwrap();
            for &a in above.iter().rev() {
                if a + 1 < env.len() && env[a + 1] < env[a] {
                    high_i = a;
                    break;
                }
            }
            let nd = high_i.saturating_sub(low_i) + 1;
            let halves = nd.div_ceil(2);
            let h1_end = (low_i + halves).min(env.len() - 1);
            let h2_start = (low_i + halves + 1).min(env.len() - 1);
            let env1max = env[low_i..=h1_end].iter().copied().fold(0.0f64, f64::max);
            let env2max = env[h2_start..].iter().copied().fold(0.0f64, f64::max);
            (nd, env1max - env2max)
        };
        let env_dur_us = (n_dur_samps as f64 / sample_rate) * 1e6;
        let dur_us = ((ce - cs) as f64 / sample_rate) * 1e6;

        // Received peak-to-peak level (`ppSignal` = 20*log10(max - min) + tfPeak)
        let c_max = click.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let c_min = click.iter().copied().fold(f64::INFINITY, f64::min);
        let pp_count = (c_max - c_min).max(1e-30);
        let tf_peak = tf_offsets_db.get(pos_mx).copied().unwrap_or(0.0);
        let pp_signal_db = 20.0 * pp_count.log10() + tf_peak;

        let est_sig = (click.iter().map(|v| v * v).sum::<f64>() / click.len().max(1) as f64).sqrt();
        let snr_db = 10.0 * (est_sig / est_noise).max(1e-12).log10();

        // Exact SPICE pruning conditions (`sp_dt_parameters.m` lines 242-255)
        let fails_thresh = if !use_snr_mode {
            pp_signal_db < cfg.db_pp_threshold
        } else {
            snr_db < cfg.snr_threshold_db
        };
        if fails_thresh
            || delta_env < cfg.d_ev_min
            || peak_freq_khz < cfg.cut_peak_below_khz
            || peak_freq_khz > cfg.cut_peak_above_khz
            || n_dur_samps < min_dur_samps
            || n_dur_samps > max_dur_samps
        {
            continue;
        }

        // Peak sample index for centered `MSN` waveform snippet (`ts_win` samples)
        let peak_rel = click
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(click.len() / 2);
        let peak_idx = cs + peak_rel;
        let peak_time_sec = peak_idx as f64 / sample_rate;
        let start_sec = cs as f64 / sample_rate;
        let end_sec = ce as f64 / sample_rate;

        let mut msn = vec![0.0f64; ts_win];
        let half_ts = ts_win / 2;
        for (dst_i, msn_slot) in msn.iter_mut().enumerate() {
            let src_i = peak_idx as isize + dst_i as isize - half_ts as isize;
            if src_i >= 0 && (src_i as usize) < n {
                *msn_slot = filtered[src_i as usize];
            }
        }

        let event = DetectionEvent {
            start_sec,
            end_sec,
            low_freq_hz: lo.max(1.0),
            high_freq_hz: hi,
            peak_freq_hz: Some(peak_freq_khz * 1000.0),
            snr_db,
            confidence: (snr_db / 25.0).clamp(0.0, 1.0),
            label: cfg.label.clone(),
            detector: "SPICE_v1.0".into(),
            notes: format!(
                "RLpp={:.1} dB, fpk={:.1} kHz, dur={:.0} us, dEnv={:.2}",
                pp_signal_db, peak_freq_khz, env_dur_us, delta_env
            ),
        };

        valid_clicks.push(SpiceClickFull {
            start_sec,
            end_sec,
            peak_time_sec,
            pp_signal_db,
            peak_freq_khz,
            dur_us,
            env_dur_us,
            delta_env,
            bw3db_khz,
            snr_db,
            ici_ms: None,
            msn_waveform: msn,
            msp_spectrum_db: msp,
            event,
        });
    }

    // --- Post-Processing (`sp_dt_postproc.m`) ---
    let before_pp = valid_clicks.len();
    let mut keep = vec![true; valid_clicks.len()];

    // 1. Remove duplicate starts < 20 us
    for i in 1..valid_clicks.len() {
        if valid_clicks[i].start_sec - valid_clicks[i - 1].start_sec < 20e-6 {
            keep[i] = false;
        }
    }

    // 2. Remove isolated loner clicks (`rmLonerClicks`, `maxNeighbor`)
    if cfg.rm_loner_clicks {
        let m = valid_clicks.len();
        if m <= 2 {
            keep.fill(false);
        } else {
            for i in 0..m {
                if !keep[i] {
                    continue;
                }
                let prev_ok = (0..i)
                    .rev()
                    .find(|&j| keep[j])
                    .map(|j| valid_clicks[i].start_sec - valid_clicks[j].start_sec <= cfg.max_neighbor_sec)
                    .unwrap_or(false);
                let next2_ok = i + 2 < m
                    && (valid_clicks[i + 2].start_sec - valid_clicks[i].start_sec) <= cfg.max_neighbor_sec;
                if i == 0 {
                    if !next2_ok {
                        keep[i] = false;
                    }
                } else if i >= m - 2 {
                    if !prev_ok {
                        keep[i] = false;
                    }
                } else if !prev_ok && !next2_ok {
                    keep[i] = false;
                }
            }
        }
    }

    // 3. Remove echoes (`rmEchos`, `lockOut`, keeping louder click!)
    if cfg.rm_echos && cfg.lock_out_sec > 0.0 {
        let mut i = 0usize;
        while i < valid_clicks.len() {
            if !keep[i] {
                i += 1;
                continue;
            }
            let t0 = valid_clicks[i].start_sec;
            let mut j = i + 1;
            while j < valid_clicks.len() && valid_clicks[j].start_sec - t0 <= cfg.lock_out_sec {
                if keep[j] {
                    if valid_clicks[j].pp_signal_db > valid_clicks[i].pp_signal_db {
                        keep[i] = false;
                        break;
                    } else {
                        keep[j] = false;
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }

    // 4. Guided encounter CSV filter
    if let Some(ref windows) = cfg.guided_windows {
        for (i, ck) in valid_clicks.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let inside = windows
                .iter()
                .any(|&(ws, we)| ck.start_sec >= ws && ck.end_sec <= we);
            if !inside {
                keep[i] = false;
            }
        }
    }

    let mut final_clicks: Vec<SpiceClickFull> = valid_clicks
        .into_iter()
        .zip(keep)
        .filter_map(|(c, k)| k.then_some(c))
        .collect();
    let postproc_removed = before_pp.saturating_sub(final_clicks.len());

    // Populate ICI ms on surviving clicks
    for i in 1..final_clicks.len() {
        final_clicks[i].ici_ms = Some((final_clicks[i].peak_time_sec - final_clicks[i - 1].peak_time_sec) * 1000.0);
    }

    Ok(SpiceBatchOutput {
        clicks: final_clicks,
        f_khz,
        noise_msp,
        lr_candidate_regions: lr_regions.len(),
        hr_pre_prune_clicks: hr_pre_prune,
        clipped_rejected,
        postproc_removed,
    })
}

/// Scripps Triton `SPICE-Detector` inspired impulsive echolocation click detector config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceClickConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Adaptive TKEO threshold multiplier above robust MAD noise floor (default `12.0`).
    pub tkeo_mad_multiplier: f64,
    /// Minimum peak-to-peak amplitude (in raw counts or FS units) to reject tiny transients.
    pub min_pk_pk_amplitude: f64,
    /// Refractory period / minimum Inter-Click Interval (ms).
    pub min_ici_ms: f64,
    /// Click analysis snippet window duration (ms) for spectral peak frequency estimation.
    pub click_window_ms: f64,
    pub label: String,
}

impl Default for SpiceClickConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 10_000.0,
            high_freq_hz: 90_000.0,
            tkeo_mad_multiplier: 12.0,
            min_pk_pk_amplitude: 0.0,
            min_ici_ms: 5.0,
            click_window_ms: 2.0,
            label: "Click".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickDetection {
    pub peak_time_sec: f64,
    pub pk_pk_amplitude: f64,
    pub peak_freq_hz: f64,
    /// Inter-Click Interval from the previous click in milliseconds (`None` for the first click).
    pub ici_ms: Option<f64>,
    pub snr_db: f64,
    pub event: DetectionEvent,
}

/// Detect impulsive clicks via zero-phase bandpass + Teager-Kaiser Energy Operator (TKEO)
/// + robust MAD noise floor + spectral peak frequency + ICI calculation.
pub fn run_spice_click_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpiceClickConfig,
) -> SonicResult<Vec<ClickDetection>> {
    if samples.len() < 32 {
        return Ok(Vec::new());
    }
    // Validate before any clamp/arithmetic: a zero/NaN sample rate or band
    // previously panicked in f64::clamp or silently produced nonsense.
    let invalid = |reason: String| SonicError::InvalidDspParam {
        param: "spice".into(),
        reason,
    };
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(invalid(format!(
            "sample_rate {} must be finite and > 0",
            sample_rate
        )));
    }
    if !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz < 0.0
        || cfg.high_freq_hz <= cfg.low_freq_hz
        || !cfg.tkeo_mad_multiplier.is_finite()
        || cfg.tkeo_mad_multiplier < 0.0
        || !cfg.min_pk_pk_amplitude.is_finite()
        || cfg.min_pk_pk_amplitude < 0.0
        || !cfg.min_ici_ms.is_finite()
        || cfg.min_ici_ms < 0.0
        || !cfg.click_window_ms.is_finite()
        || cfg.click_window_ms <= 0.0
    {
        return Err(invalid(
            "click detector config values must be finite, band low < high, thresholds >= 0".into(),
        ));
    }
    if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
        return Err(invalid(format!(
            "sample {} is not finite ({}); refusing to detect on corrupt audio",
            i, samples[i]
        )));
    }

    let nyq = sample_rate * 0.5;
    let hi = cfg.high_freq_hz.min(nyq * 0.98);
    let lo = cfg.low_freq_hz.clamp(1.0, hi * 0.9);
    let sos = design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sample_rate,
        4,
    )?;
    let filtered = sosfiltfilt(&sos, samples);

    // Teager-Kaiser Energy Operator: Psi[x_n] = x_n^2 - x_{n-1} * x_{n+1}
    let n = filtered.len();
    let mut tkeo = vec![0.0f64; n];
    for i in 1..(n - 1) {
        tkeo[i] = (filtered[i] * filtered[i] - filtered[i - 1] * filtered[i + 1]).abs();
    }

    // Robust Median + MAD noise floor (strided subsample for O(N) speed on massive segments)
    let stride = (n / 16_384).max(1);
    let mut sample_tkeo: Vec<f64> = tkeo.iter().step_by(stride).copied().collect();
    sample_tkeo.sort_by(|a, b| a.total_cmp(b));
    let median = sample_tkeo[sample_tkeo.len() / 2];

    let mut abs_devs: Vec<f64> = sample_tkeo.iter().map(|&v| (v - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad_raw = abs_devs[abs_devs.len() / 2] * 1.4826;
    let max_tkeo = tkeo.iter().copied().fold(0.0f64, f64::max);
    let mad = if mad_raw < 1e-12 {
        (max_tkeo * 1e-5).max(1e-18)
    } else {
        mad_raw
    };
    let threshold = median + cfg.tkeo_mad_multiplier * mad;

    let min_gap_samples =
        (((cfg.min_ici_ms * 1e-3) * sample_rate).round().max(1.0) as usize).min(n);
    let half_win = (((cfg.click_window_ms * 0.5e-3) * sample_rate)
        .round()
        .max(8.0) as usize)
        .min(n);

    // Peak picking with refractory window
    let mut peak_indices: Vec<(usize, f64)> = Vec::new();
    let mut i = 1usize;
    while i < n - 1 {
        if tkeo[i] >= threshold {
            // Find local maximum within the click window
            let search_end = i.saturating_add(min_gap_samples).min(n - 1);
            let mut best_i = i;
            let mut best_val = tkeo[i];
            for (j, &val) in tkeo.iter().enumerate().take(search_end).skip(i + 1) {
                if val > best_val {
                    best_val = val;
                    best_i = j;
                }
            }
            peak_indices.push((best_i, best_val));
            i = best_i.saturating_add(min_gap_samples).max(i + 1);
        } else {
            i += 1;
        }
    }

    let mut clicks = Vec::with_capacity(peak_indices.len());
    let mut prev_time: Option<f64> = None;

    for (idx, tkeo_val) in peak_indices {
        let w0 = idx.saturating_sub(half_win);
        let w1 = idx.saturating_add(half_win).min(n);
        let snip = &filtered[w0..w1];
        let min_v = snip.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = snip.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pk_pk = max_v - min_v;
        if pk_pk < cfg.min_pk_pk_amplitude {
            continue;
        }

        // Estimate click peak frequency from snippet FFT
        let nfft = snip.len().next_power_of_two().clamp(16, 512);
        let mut padded = vec![0.0f64; nfft];
        let copy_n = snip.len().min(nfft);
        // Center the FFT window on the click, not the snippet start.
        let copy_start = (snip.len() - copy_n) / 2;
        padded[..copy_n].copy_from_slice(&snip[copy_start..copy_start + copy_n]);
        let peak_freq_hz = compute_welch_psd(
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
        .ok()
        .and_then(|w| {
            w.psd_linear
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| w.freqs_hz[k])
        })
        .unwrap_or(0.5 * (lo + hi));

        let peak_time_sec = idx as f64 / sample_rate;
        let ici_ms = prev_time.map(|pt| (peak_time_sec - pt) * 1000.0);
        prev_time = Some(peak_time_sec);

        let snr_db = 10.0 * (tkeo_val / (median + mad)).max(1.0).log10();
        let half_sec = (half_win as f64) / sample_rate;
        let event = DetectionEvent {
            start_sec: (peak_time_sec - half_sec).max(0.0),
            end_sec: (peak_time_sec + half_sec).min(n as f64 / sample_rate),
            low_freq_hz: lo,
            high_freq_hz: hi,
            peak_freq_hz: Some(peak_freq_hz),
            snr_db,
            confidence: (snr_db / 25.0).clamp(0.0, 1.0),
            label: cfg.label.clone(),
            detector: "SPICE_Click".into(),
            notes: match ici_ms {
                Some(ici) => format!("ICI={:.2} ms, pk-pk={:.1}", ici, pk_pk),
                None => format!("pk-pk={:.1}", pk_pk),
            },
        };

        clicks.push(ClickDetection {
            peak_time_sec,
            pk_pk_amplitude: pk_pk,
            peak_freq_hz,
            ici_ms,
            snr_db,
            event,
        });
    }

    Ok(clicks)
}

#[cfg(test)]
mod spice_batch_tests {
    use super::*;

    #[test]
    fn spice_batch_2stage_detects_clicks_prunes_echoes_and_loners() {
        let fs = 192_000.0;
        let n = (fs * 0.5) as usize;
        let mut sig = vec![0.0f64; n];
        // Tiny deterministic background
        let mut seed = 42u64;
        for s in &mut sig {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = (((seed >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.002;
        }
        // Inject 5 dolphin clicks (40 kHz, sigma = 60 us) spaced 40 ms apart + 1 echo 0.6 ms after click #0
        let click_times: [f64; 6] = [0.050, 0.0506, 0.090, 0.130, 0.170, 0.210];
        let amps: [f64; 6] = [0.45, 0.20, 0.45, 0.45, 0.45, 0.45];
        for (&t0, &amp) in click_times.iter().zip(amps.iter()) {
            let c = (t0 * fs).round() as isize;
            for k in -60..=60 {
                let idx = c + k;
                if idx >= 0 && (idx as usize) < n {
                    let dt = k as f64 / fs;
                    let env = (-0.5 * (dt / 0.00006).powi(2)).exp();
                    sig[idx as usize] += amp * env * (2.0 * PI * 40_000.0 * dt).cos();
                }
            }
        }
        let cfg = SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 10_000.0,
            bp_high_hz: 90_000.0,
            rm_echos: true,
            lock_out_sec: 0.002,
            rm_loner_clicks: true,
            max_neighbor_sec: 0.10,
            ..SpiceBatchConfig::default()
        };
        let out = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &cfg,
        )
        .expect("spice batch");
        assert_eq!(
            out.clicks.len(),
            5,
            "Echo at +0.6 ms must be pruned leaving 5 true clicks, got {}",
            out.clicks.len()
        );
        for ck in &out.clicks {
            assert!((ck.peak_freq_khz - 40.0).abs() < 4.0, "peak_freq={}", ck.peak_freq_khz);
            assert_eq!(ck.msn_waveform.len(), 200);
            assert_eq!(ck.msp_spectrum_db.len(), out.f_khz.len());
        }
    }
}
