use crate::spectral::{compute_welch_psd, SpectrogramConfig, SpectrogramResult};
use soniclet_core::{SonicResult, CalibrationMode, SampleRepresentation};
use serde::{Deserialize, Serialize};

/// Raven Pro Peak Frequency Contour (PFC) & Cortopassi (2006) robust 5%/95% energy bounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PfcMetrics {
    pub pfc_min_hz: f64,
    pub pfc_max_hz: f64,
    pub pfc_mean_slope_hz_per_s: f64,
    pub pfc_inflections: usize,
    pub aggregate_entropy_bits: f64,
    pub average_entropy_bits: f64,
    pub time_5_pct_sec: f64,
    pub time_95_pct_sec: f64,
    pub dur_90_pct_sec: f64,
    pub freq_5_pct_hz: f64,
    pub freq_95_pct_hz: f64,
}

/// ISO 18405 / Raven Pro quantitative acoustic selection measurements.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionMetrics {
    pub duration_sec: f64,
    /// Broadband RMS Sound Pressure Level (or dB re counts/FS if uncalibrated).
    pub spl_rms_db: f64,
    /// Zero-to-Peak SPL (`20*log10(max(|x|))`).
    pub spl_peak_db: f64,
    /// Peak-to-Peak SPL (`20*log10(max(x) - min(x))`).
    pub spl_pk_pk_db: f64,
    /// Sound Exposure Level (`SEL = SPL_rms + 10*log10(T / 1 s)`).
    pub sel_db: f64,
    /// Crest Factor in dB (`SPL_peak - SPL_rms`).
    pub crest_factor_db: f64,
    pub peak_freq_hz: f64,
    pub center_freq_hz: f64,
    pub q1_freq_hz: f64,
    pub q3_freq_hz: f64,
    pub bw_90_hz: f64,
    pub spectral_centroid_hz: f64,
    pub spectral_entropy_bits: f64,
    pub zero_crossing_rate: f64,
    /// Time-domain excess kurtosis in the `2–20 kHz` reef cavitation band (Gaussian = 0, shrimp reef > 5).
    #[serde(default)]
    pub excess_kurtosis_2_20khz: f64,
    /// Raven Pro Peak Frequency Contour & Cortopassi (2006) 5%/95% robust energy bounds.
    #[serde(default)]
    pub pfc: Option<PfcMetrics>,
}

/// One IEC 61260 / ISO 18405 Decidecade (1/3-octave base-10) band level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecidecadeBand {
    pub index_m: i32,
    pub center_hz: f64,
    pub low_hz: f64,
    pub high_hz: f64,
    pub level_db: f64,
}

/// Ecoacoustic biodiversity & soundscape indices (Bioacoustics-Suite parity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcoacousticIndices {
    /// Acoustic Complexity Index (Pieretti et al., 2011).
    pub aci: f64,
    /// Acoustic Diversity Index (Shannon H' across frequency bands).
    pub adi: f64,
    /// Acoustic Evenness Index (Gini coefficient across frequency bands).
    pub aei: f64,
    /// Bioacoustic Index (area under dB spectrum in biophony band).
    pub bi: f64,
    /// Normalized Difference Soundscape Index: (biophony - anthropophony) / (biophony + anthropophony).
    pub ndsi: f64,
}

/// Compute ISO 18405 + Raven Pro measurements on an audio selection slice.
pub fn compute_selection_metrics(
    samples: &[f64],
    sample_rate: f64,
    spec_cfg: &SpectrogramConfig,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
) -> SonicResult<SelectionMetrics> {
    let n = samples.len().max(1);
    let duration_sec = samples.len() as f64 / sample_rate;
    let mean = samples.iter().sum::<f64>() / (n as f64);

    let mut sum_sq = 0.0;
    let mut max_abs = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut zcr_count = 0usize;

    for i in 0..samples.len() {
        let v = samples[i] - mean;
        sum_sq += v * v;
        max_abs = max_abs.max(v.abs());
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        if i > 0 && ((samples[i - 1] - mean) >= 0.0) != (v >= 0.0) {
            zcr_count += 1;
        }
    }

    let rms_sq = (sum_sq / (n as f64)).max(1e-300);
    let pk = max_abs.max(1e-150);
    let pk_pk = (max_v - min_v).max(1e-150);

    // Spectral metrics via Welch PSD (exact Parseval integration across calibrated bins!)
    let welch = compute_welch_psd(samples, sample_rate, spec_cfg, calibration, repr)?;
    let df = if welch.freqs_hz.len() > 1 {
        welch.freqs_hz[1] - welch.freqs_hz[0]
    } else {
        1.0
    };

    // Convert calibrated dB PSD back to linear physical power for exact frequency-weighted SPL & percentiles
    let cal_lin: Vec<f64> = welch
        .psd_db
        .iter()
        .map(|&db| 10.0_f64.powf(db / 10.0))
        .collect();
    let total_power_cal: f64 = cal_lin.iter().sum::<f64>() * df;

    // For flat calibrations (Uncalibrated / SensorChain), time-domain RMS and Parseval PSD match to <1e-5 dB;
    // for frequency-dependent Triton `.tf` curves, Parseval integration gives the true calibrated broadband SPL!
    let (spl_rms_db, broadband_cal_shift_db) = match calibration {
        CalibrationMode::TritonTf { .. } => {
            let spl_cal = 10.0 * total_power_cal.max(1e-300).log10();
            let raw_rms_db = 10.0 * rms_sq.log10();
            (spl_cal, spl_cal - raw_rms_db)
        }
        _ => {
            let offset = calibration.psd_db_offset_at(1000.0, repr);
            (10.0 * rms_sq.log10() + offset, offset)
        }
    };

    let spl_peak_db = 20.0 * pk.log10() + broadband_cal_shift_db;
    let spl_pk_pk_db = 20.0 * pk_pk.log10() + broadband_cal_shift_db;
    let sel_db = spl_rms_db + 10.0 * duration_sec.max(1e-12).log10();
    let crest_factor_db = spl_peak_db - spl_rms_db;

    // Peak frequency, centroid, quantiles (5%, 25%, 50%, 75%, 95%), and spectral entropy
    let mut peak_idx = 0usize;
    let mut peak_val = f64::NEG_INFINITY;
    let mut sum_p = 0.0;
    let mut sum_fp = 0.0;
    for (k, &p) in cal_lin.iter().enumerate() {
        if p > peak_val {
            peak_val = p;
            peak_idx = k;
        }
        sum_p += p;
        sum_fp += welch.freqs_hz[k] * p;
    }

    let inv_sum = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };
    let spectral_centroid_hz = sum_fp * inv_sum;

    let mut entropy = 0.0;
    let mut cdf = 0.0;
    let (mut f05, mut q1, mut center, mut q3, mut f95) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s05, mut s25, mut s50, mut s75, mut s95) = (false, false, false, false, false);

    for (k, &p) in cal_lin.iter().enumerate() {
        let prob = p * inv_sum;
        if prob > 1e-30 {
            entropy -= prob * prob.log2();
        }
        cdf += prob;
        let f = welch.freqs_hz[k];
        if !s05 && cdf >= 0.05 {
            f05 = f;
            s05 = true;
        }
        if !s25 && cdf >= 0.25 {
            q1 = f;
            s25 = true;
        }
        if !s50 && cdf >= 0.50 {
            center = f;
            s50 = true;
        }
        if !s75 && cdf >= 0.75 {
            q3 = f;
            s75 = true;
        }
        if !s95 && cdf >= 0.95 {
            f95 = f;
            s95 = true;
        }
    }

    // Compute time-domain 2-20 kHz excess kurtosis (reef cavitation impulsiveness indicator)
    let excess_kurtosis_2_20khz = compute_excess_kurtosis_2_20khz(samples, sample_rate);

    // Compute Raven Pro Peak Frequency Contour (PFC) & Cortopassi (2006) 5%/95% time-frequency energy bounds
    let pfc = crate::spectral::compute_spectrogram(
        samples,
        sample_rate,
        spec_cfg,
        &CalibrationMode::Uncalibrated,
        repr,
    )
    .ok()
    .map(|spec| compute_pfc_metrics(&spec, entropy, f05, f95));

    Ok(SelectionMetrics {
        duration_sec,
        spl_rms_db,
        spl_peak_db,
        spl_pk_pk_db,
        sel_db,
        crest_factor_db,
        peak_freq_hz: welch.freqs_hz[peak_idx],
        center_freq_hz: center,
        q1_freq_hz: q1,
        q3_freq_hz: q3,
        bw_90_hz: (f95 - f05).max(0.0),
        spectral_centroid_hz,
        spectral_entropy_bits: entropy,
        zero_crossing_rate: zcr_count as f64 / duration_sec.max(1e-12),
        excess_kurtosis_2_20khz,
        pfc,
    })
}

/// Compute time-domain excess kurtosis `(mu_4 / mu_2^2) - 3.0` in the `2–20 kHz` reef band
/// using a lightweight 2nd-order Butterworth biquad HP (2 kHz) + LP (min(20 kHz, 0.45*sr)).
fn compute_excess_kurtosis_2_20khz(samples: &[f64], sample_rate: f64) -> f64 {
    if samples.len() < 16 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 0.0;
    }
    let biquad_pass = |input: &[f64], cutoff_hz: f64, is_hp: bool| -> Vec<f64> {
        let fc = cutoff_hz.clamp(1.0, 0.49 * sample_rate);
        let w0 = 2.0 * std::f64::consts::PI * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f64::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = if is_hp {
            (
                ((1.0 + cos_w0) * 0.5) / a0,
                -(1.0 + cos_w0) / a0,
                ((1.0 + cos_w0) * 0.5) / a0,
            )
        } else {
            (
                ((1.0 - cos_w0) * 0.5) / a0,
                (1.0 - cos_w0) / a0,
                ((1.0 - cos_w0) * 0.5) / a0,
            )
        };
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
        let mut out = Vec::with_capacity(input.len());
        for &x in input {
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            out.push(y);
        }
        out
    };

    let lp_cut = 20_000.0_f64.min(0.45 * sample_rate);
    let filtered = if 2_000.0 < 0.42 * sample_rate {
        let hp = biquad_pass(samples, 2_000.0, true);
        if lp_cut > 2_300.0 && lp_cut < 0.48 * sample_rate {
            biquad_pass(&hp, lp_cut, false)
        } else {
            hp
        }
    } else {
        samples.to_vec()
    };

    let n = filtered.len() as f64;
    let mean = filtered.iter().sum::<f64>() / n;
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &v in &filtered {
        let d = v - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    let var = m2 / n;
    if var <= 1e-30 {
        return 0.0;
    }
    let kurt = (m4 / n) / (var * var) - 3.0;
    if kurt.is_finite() {
        kurt
    } else {
        0.0
    }
}

fn compute_pfc_metrics(
    spec: &SpectrogramResult,
    aggregate_entropy_bits: f64,
    freq_5_pct_hz: f64,
    freq_95_pct_hz: f64,
) -> PfcMetrics {
    let ntime = spec.ntime;
    let nfreq = spec.nfreq;
    if ntime == 0 || nfreq == 0 {
        return PfcMetrics {
            pfc_min_hz: 0.0,
            pfc_max_hz: 0.0,
            pfc_mean_slope_hz_per_s: 0.0,
            pfc_inflections: 0,
            aggregate_entropy_bits,
            average_entropy_bits: 0.0,
            time_5_pct_sec: 0.0,
            time_95_pct_sec: 0.0,
            dur_90_pct_sec: 0.0,
            freq_5_pct_hz,
            freq_95_pct_hz,
        };
    }

    let mut pfc_freqs = Vec::with_capacity(ntime);
    let mut col_energies = Vec::with_capacity(ntime);
    let mut entropy_sum = 0.0_f64;

    for t in 0..ntime {
        let base = t * nfreq;
        let mut best_k = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        let mut col_sum = 0.0_f64;
        for k in 0..nfreq {
            let p = spec.psd_linear[base + k].max(0.0);
            col_sum += p;
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        pfc_freqs.push(spec.freqs_hz[best_k]);
        col_energies.push(col_sum);

        if col_sum > 0.0 {
            let inv = 1.0 / col_sum;
            let mut h_col = 0.0;
            for k in 0..nfreq {
                let prob = spec.psd_linear[base + k].max(0.0) * inv;
                if prob > 1e-30 {
                    h_col -= prob * prob.log2();
                }
            }
            entropy_sum += h_col;
        }
    }

    let pfc_min_hz = pfc_freqs.iter().copied().fold(f64::INFINITY, f64::min);
    let pfc_max_hz = pfc_freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let average_entropy_bits = entropy_sum / ntime as f64;

    let mut slope_sum = 0.0_f64;
    let mut slope_count = 0usize;
    let mut pfc_inflections = 0usize;
    let mut prev_sign = 0i8;
    for t in 1..ntime {
        let dt = (spec.times_sec[t] - spec.times_sec[t - 1]).max(1e-9);
        let df = pfc_freqs[t] - pfc_freqs[t - 1];
        slope_sum += df / dt;
        slope_count += 1;
        let sign = if df > 1e-6 {
            1
        } else if df < -1e-6 {
            -1
        } else {
            0
        };
        if sign != 0 && prev_sign != 0 && sign != prev_sign {
            pfc_inflections += 1;
        }
        if sign != 0 {
            prev_sign = sign;
        }
    }
    let pfc_mean_slope_hz_per_s = if slope_count > 0 {
        slope_sum / slope_count as f64
    } else {
        0.0
    };

    // Cortopassi (2006) 5% and 95% cumulative temporal energy bounds
    let total_e: f64 = col_energies.iter().sum();
    let mut time_5_pct_sec = spec.times_sec[0];
    let mut time_95_pct_sec = *spec.times_sec.last().unwrap_or(&0.0);
    if total_e > 0.0 {
        let inv_e = 1.0 / total_e;
        let mut cdf = 0.0;
        let (mut got_05, mut got_95) = (false, false);
        for (t, &e) in col_energies.iter().enumerate() {
            cdf += e * inv_e;
            if !got_05 && cdf >= 0.05 {
                time_5_pct_sec = spec.times_sec[t];
                got_05 = true;
            }
            if !got_95 && cdf >= 0.95 {
                time_95_pct_sec = spec.times_sec[t];
                got_95 = true;
            }
        }
    }
    let dur_90_pct_sec = (time_95_pct_sec - time_5_pct_sec).max(0.0);

    PfcMetrics {
        pfc_min_hz,
        pfc_max_hz,
        pfc_mean_slope_hz_per_s,
        pfc_inflections,
        aggregate_entropy_bits,
        average_entropy_bits,
        time_5_pct_sec,
        time_95_pct_sec,
        dur_90_pct_sec,
        freq_5_pct_hz,
        freq_95_pct_hz,
    }
}

/// Compute ISO 18405 / IEC 61260 Decidecade (1/3-octave base-10) band levels from calibrated PSD.
pub fn compute_decidecade_bands(freqs_hz: &[f64], psd_db: &[f64]) -> Vec<DecidecadeBand> {
    if freqs_hz.len() < 2 || psd_db.len() < freqs_hz.len() {
        return Vec::new();
    }
    let df = freqs_hz[1] - freqs_hz[0];
    if !df.is_finite() || df <= 0.0 {
        return Vec::new();
    }
    let Some(&f_max) = freqs_hz.last() else {
        return Vec::new();
    };
    if !f_max.is_finite() || f_max <= 0.0 {
        return Vec::new();
    }
    let mut bands = Vec::new();

    // Cover standard marine & terrestrial range from ~10 Hz (m = -20) up to Nyquist
    for m in -20..=30 {
        let center_hz = 1000.0 * 10.0_f64.powf(m as f64 / 10.0);
        let low_hz = center_hz * 10.0_f64.powf(-0.05);
        let high_hz = center_hz * 10.0_f64.powf(0.05);
        if high_hz > f_max {
            break;
        }
        if low_hz < df {
            continue;
        }
        // Integrate linear PSD across bins overlapping [low_hz, high_hz)
        let mut band_power = 0.0;
        for (k, &f) in freqs_hz.iter().enumerate() {
            let bin_lo = (f - 0.5 * df).max(0.0);
            let bin_hi = f + 0.5 * df;
            let overlap = (bin_hi.min(high_hz) - bin_lo.max(low_hz)).max(0.0);
            if overlap > 0.0 {
                let lin = 10.0_f64.powf(psd_db[k] / 10.0);
                band_power += lin * overlap;
            }
        }
        if band_power > 0.0 {
            bands.push(DecidecadeBand {
                index_m: m,
                center_hz,
                low_hz,
                high_hz,
                level_db: 10.0 * band_power.log10(),
            });
        }
    }
    bands
}

/// Compute Ecoacoustic Biodiversity Indices (ACI, ADI, AEI, BI, NDSI) from a spectrogram.
/// `anthro_band_hz` defaults e.g. `(1000.0, 2000.0)` terrestrial or `(20.0, 500.0)` marine shipping;
/// `bio_band_hz` defaults e.g. `(2000.0, 8000.0)`.
pub fn compute_ecoacoustic_indices(
    spec: &SpectrogramResult,
    anthro_band_hz: (f64, f64),
    bio_band_hz: (f64, f64),
    adi_db_threshold_rel_max: f64,
    adi_num_bands: usize,
) -> EcoacousticIndices {
    let nfreq = spec.nfreq;
    let ntime = spec.ntime;
    if nfreq == 0
        || spec.freqs_hz.len() < nfreq
        || spec.psd_linear.len() < ntime.saturating_mul(nfreq)
        || spec.psd_db_f32.len() < ntime.saturating_mul(nfreq)
    {
        return EcoacousticIndices {
            aci: 0.0,
            adi: 0.0,
            aei: 0.0,
            bi: 0.0,
            ndsi: 0.0,
        };
    }

    // 1. ACI (Acoustic Complexity Index) on linear amplitude `sqrt(PSD)`
    let mut aci = 0.0;
    if ntime >= 2 {
        for k in 0..nfreq {
            let mut num = 0.0;
            let mut den = 0.0;
            let mut prev = spec.psd_linear[k].sqrt();
            den += prev;
            for t in 1..ntime {
                let curr = spec.psd_linear[t * nfreq + k].sqrt();
                num += (curr - prev).abs();
                den += curr;
                prev = curr;
            }
            if den > 1e-30 {
                aci += num / den;
            }
        }
    }

    // 2. ADI & AEI across `adi_num_bands` equal-width frequency slices
    let max_db = spec
        .psd_db_f32
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let thresh = max_db + adi_db_threshold_rel_max; // e.g., max_db - 50 dB
    let nb = adi_num_bands.max(2);
    let f_top = spec
        .freqs_hz
        .last()
        .copied()
        .unwrap_or(10_000.0)
        .min(10_000.0);
    let band_w = f_top / (nb as f64);
    let mut props = vec![0.0f64; nb];

    for (b, prop) in props.iter_mut().enumerate() {
        let flo = b as f64 * band_w;
        let fhi = (b + 1) as f64 * band_w;
        let mut total = 0usize;
        let mut above = 0usize;
        for (k, &f) in spec.freqs_hz.iter().enumerate() {
            if f >= flo && f < fhi {
                for t in 0..ntime {
                    total += 1;
                    if (spec.psd_db_f32[t * nfreq + k] as f64) > thresh {
                        above += 1;
                    }
                }
            }
        }
        *prop = if total > 0 {
            above as f64 / total as f64
        } else {
            0.0
        };
    }

    let p_sum: f64 = props.iter().sum();
    let adi = if p_sum > 0.0 {
        props
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| {
                let q = p / p_sum;
                -q * q.ln()
            })
            .sum()
    } else {
        0.0
    };

    // Gini coefficient for AEI
    let mut sorted = props.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let aei = if p_sum > 0.0 {
        let n_f = nb as f64;
        let weighted: f64 = sorted
            .iter()
            .enumerate()
            .map(|(i, &val)| (2.0 * (i as f64 + 1.0) - n_f - 1.0) * val)
            .sum();
        (weighted / (n_f * p_sum)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 3. Mean dB spectrum for BI & linear power for NDSI
    let df = if nfreq > 1 {
        spec.freqs_hz[1] - spec.freqs_hz[0]
    } else {
        1.0
    };
    let mut mean_lin = vec![0.0f64; nfreq];
    for t in 0..ntime {
        for k in 0..nfreq {
            mean_lin[k] += spec.psd_linear[t * nfreq + k];
        }
    }
    let inv_t = 1.0 / (ntime.max(1) as f64);
    for v in &mut mean_lin {
        *v *= inv_t;
    }

    let mut bio_dbs = Vec::new();
    let mut alpha_power = 0.0;
    let mut beta_power = 0.0;
    for (k, &f) in spec.freqs_hz.iter().enumerate() {
        if f >= anthro_band_hz.0 && f <= anthro_band_hz.1 {
            alpha_power += mean_lin[k] * df;
        }
        if f >= bio_band_hz.0 && f <= bio_band_hz.1 {
            beta_power += mean_lin[k] * df;
            bio_dbs.push(10.0 * mean_lin[k].max(1e-300).log10());
        }
    }

    let bi = if !bio_dbs.is_empty() {
        let min_bio = bio_dbs.iter().copied().fold(f64::INFINITY, f64::min);
        bio_dbs
            .iter()
            .map(|&db| (db - min_bio) * (df / 1000.0))
            .sum()
    } else {
        0.0
    };

    let ndsi = if (alpha_power + beta_power) > 0.0 {
        (beta_power - alpha_power) / (beta_power + alpha_power)
    } else {
        0.0
    };

    EcoacousticIndices {
        aci,
        adi,
        aei,
        bi,
        ndsi,
    }
}

#[cfg(test)]
mod physics_tests {
    use super::*;
    use crate::filter::{
        design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, sosfiltfilt, FilterBand,
    };
    use crate::spectral::{compute_ltsa_columns, compute_spectrogram, LtsaConfig};
    use crate::windows::WindowKind;
    use soniclet_core::{AcousticMedium, SensorCalibrationChain, TransferFunction};
    use std::f64::consts::PI;

    #[test]
    fn pure_sine_parseval_and_iso18405_exact_spl() {
        // Synthetic 1000 Hz sine wave with peak amplitude A = 1000.0 raw counts at fs = 16,000 Hz
        let fs = 16_000.0;
        let f0 = 1000.0;
        let amp = 1000.0;
        let n = 32_768;
        let x: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).sin())
            .collect();

        let cfg = SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let repr = SampleRepresentation::RawAdcCounts {
            bits_per_sample: 16,
        };
        let welch = compute_welch_psd(&x, fs, &cfg, &CalibrationMode::Uncalibrated, repr).unwrap();

        // Parseval check: integral(P_xx * df) MUST equal A^2 / 2 = 500,000 counts^2
        let df = fs / cfg.nfft as f64;
        let integrated_power: f64 = welch.psd_linear.iter().sum::<f64>() * df;
        let expected_power = 0.5 * amp * amp;
        let err_db = (10.0 * (integrated_power / expected_power).log10()).abs();
        assert!(
            err_db < 1e-4,
            "Parseval error too large: {:.6} dB (got {}, expected {})",
            err_db,
            integrated_power,
            expected_power
        );

        // Flat Triton .tf offset (+60.0 dB) check
        let tf = TransferFunction::from_str_table("flat.tf", "10 60.0\n8000 60.0\n").unwrap();
        let cal = CalibrationMode::TritonTf {
            tf,
            medium: AcousticMedium::Water,
        };
        let m = compute_selection_metrics(&x, fs, &cfg, &cal, repr).unwrap();
        let expected_rms_db = 10.0 * expected_power.log10() + 60.0;
        assert!((m.spl_rms_db - expected_rms_db).abs() < 1e-3);
        assert!((m.peak_freq_hz - f0).abs() < df);
        assert!((m.crest_factor_db - 3.0103).abs() < 0.02); // Exact sine crest factor = 10*log10(2)
    }

    #[test]
    fn zero_phase_fir_and_sos_have_strictly_zero_group_delay() {
        let fs = 10_000.0;
        let n = 2048;
        let center = 1024;
        // Unit impulse at exact index 1024
        let mut impulse = vec![0.0; n];
        impulse[center] = 1.0;

        let b = design_fir_windowed_sinc(
            FilterBand::Bandpass {
                low_hz: 500.0,
                high_hz: 2000.0,
            },
            fs,
            64,
        )
        .unwrap();
        let y_fir = filtfilt_fir(&b, &impulse);
        let peak_fir = y_fir
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(
            peak_fir, center,
            "FIR filtfilt must have exact 0-sample phase delay"
        );
        // Verify exact symmetry around impulse center
        for d in 1..100 {
            assert!((y_fir[center - d] - y_fir[center + d]).abs() < 1e-12);
        }

        // Verify extreme marine ratio stability: 10 Hz highpass @ 200 kHz sample rate!
        let sos =
            design_butterworth_sos(FilterBand::Highpass { cutoff_hz: 10.0 }, 200_000.0, 4).unwrap();
        let dc_plus_tone: Vec<f64> = (0..40_000)
            .map(|i| 500.0 + (2.0 * PI * 1000.0 * i as f64 / 200_000.0).sin())
            .collect();
        let y_sos = sosfiltfilt(&sos, &dc_plus_tone);
        assert!(y_sos.iter().all(|v| v.is_finite()));
        // Verify 500-count DC offset was completely removed in steady middle
        let mid_mean: f64 = y_sos[10_000..30_000].iter().sum::<f64>() / 20_000.0;
        assert!(mid_mean.abs() < 0.05);
    }

    #[test]
    fn ltsa_and_ecoacoustic_indices_sanity() {
        let fs = 20_000.0;
        // 4 seconds of 3000 Hz biological tone (inside biophony band 2-8 kHz, outside anthro 1-2 kHz)
        let x: Vec<f64> = (0..80_000)
            .map(|i| 100.0 * (2.0 * PI * 3000.0 * i as f64 / fs).sin())
            .collect();

        let ltsa = compute_ltsa_columns(
            &x,
            fs,
            &LtsaConfig {
                tave_sec: 1.0,
                nfft: 1000,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();
        assert_eq!(ltsa.ntime, 4);
        assert_eq!(ltsa.nfreq, 501);

        let spec = compute_spectrogram(
            &x[..20_000],
            fs,
            &SpectrogramConfig::default(),
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();
        let idx = compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
        // Pure 3 kHz tone => NDSI must be strongly positive (~ +1.0)!
        assert!(idx.ndsi > 0.95, "Expected NDSI > 0.95, got {}", idx.ndsi);
    }

    #[test]
    fn iso18405_normalized_vs_raw_counts_equivalence() {
        let fs = 16_000.0;
        let chain = SensorCalibrationChain {
            medium: AcousticMedium::Water,
            sensitivity_db_re_v_per_upa: -170.0,
            preamp_gain_db: 10.0,
            adc_v_peak: 2.0,
        };
        let cal = CalibrationMode::SensorChain(chain);
        let x_fs: Vec<f64> = (0..16_384)
            .map(|i| 0.25 * (2.0 * PI * 500.0 * i as f64 / fs).sin())
            .collect();
        let x_raw: Vec<f64> = x_fs.iter().map(|&v| v * 32768.0).collect();

        let cfg = SpectrogramConfig::default();
        let m_fs = compute_selection_metrics(
            &x_fs,
            fs,
            &cfg,
            &cal,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let m_raw = compute_selection_metrics(
            &x_raw,
            fs,
            &cfg,
            &cal,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();

        assert!(
            (m_fs.spl_rms_db - m_raw.spl_rms_db).abs() < 1e-9,
            "Normalized FS and Raw 16-bit counts must yield identical calibrated SPL"
        );
    }
    #[test]
    fn decidecade_and_mel_sanity() {
        let fs = 16_000.0;
        let x: Vec<f64> = (0..32_768)
            .map(|i| 1000.0 * (2.0 * PI * 1000.0 * i as f64 / fs).sin())
            .collect();
        let cfg = SpectrogramConfig::default();
        let repr = SampleRepresentation::RawAdcCounts {
            bits_per_sample: 16,
        };
        let welch = compute_welch_psd(&x, fs, &cfg, &CalibrationMode::Uncalibrated, repr).unwrap();
        let bands = super::compute_decidecade_bands(&welch.freqs_hz, &welch.psd_db);
        assert!(!bands.is_empty());
        let peak_band = bands
            .iter()
            .max_by(|a, b| a.level_db.total_cmp(&b.level_db))
            .unwrap();
        assert!(
            (peak_band.center_hz - 1000.0).abs() < 1.0,
            "1 kHz tone must peak in the 1 kHz decidecade band, got {} Hz",
            peak_band.center_hz
        );
        // Band level of a pure tone ~= total power A^2/2.
        let expected = 10.0 * (0.5 * 1000.0f64 * 1000.0).log10();
        assert!((peak_band.level_db - expected).abs() < 0.5);

        let spec = compute_spectrogram(&x, fs, &cfg, &CalibrationMode::Uncalibrated, repr).unwrap();
        let mel = crate::spectral::compute_mel_spectrogram(&spec, 40, 20.0, 8000.0);
        assert_eq!(mel.len(), spec.ntime * 40);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pfc_cortopassi_and_zero_padded_window_len_work() {
        let fs = 16_000.0;
        let n = 16_000;
        // 0.6s linear upsweep from 1000 Hz -> 3000 Hz centered in 1.0s clip
        let mut x = vec![0.0_f64; n];
        for (i, slot) in x.iter_mut().enumerate().take(12_800).skip(3200) {
            let t = (i - 3200) as f64 / fs;
            let phase = 2.0 * PI * (1000.0 * t + 0.5 * (2000.0 / 0.6) * t * t);
            *slot = 500.0 * phase.sin();
        }
        let cfg = SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: Some(512),
        };
        let m = compute_selection_metrics(
            &x,
            fs,
            &cfg,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
        )
        .unwrap();
        let pfc = m.pfc.expect("PFC metrics should be computed");
        assert!(pfc.pfc_max_hz > 2500.0);
        assert!(pfc.dur_90_pct_sec > 0.3 && pfc.dur_90_pct_sec < 0.75);
        assert!(pfc.time_95_pct_sec > pfc.time_5_pct_sec);
        assert!(pfc.freq_95_pct_hz > pfc.freq_5_pct_hz);
    }
}
