use crate::filter::{design_fir_windowed_sinc, filtfilt_fir, FilterBand};
use crate::spectral::LtsaResult;
use soniclet_core::{SonicError, SonicResult};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Full Scripps Triton `Soundscape-Metrics` empirical percentiles (L5, L10, L50, L90, L95 & RMS mean)
/// plus Spectral Probability Density (SPD) across an LTSA or multi-file deployment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundscapePercentiles {
    pub freqs_hz: Vec<f64>,
    pub l05_db: Vec<f64>, // 95th percentile (loudest 5% exceedance level)
    pub l10_db: Vec<f64>, // 90th percentile
    pub l50_db: Vec<f64>, // Median (50th percentile)
    pub l90_db: Vec<f64>, // 10th percentile (quiet ambient floor)
    pub l95_db: Vec<f64>, // 5th percentile
    pub rms_mean_db: Vec<f64>,
    pub num_columns: usize,
}

/// One Martin et al. (2021) / MANTA / NCEI Hybrid Millidecade Spectra (HMS) frequency band.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridMillidecadeBin {
    pub center_hz: f64,
    pub low_hz: f64,
    pub high_hz: f64,
    pub level_db: f64,
}

/// Compute exact empirical exceedance levels (L5, L10, L50, L90, L95) and linear-power RMS mean
/// across all time columns of an LTSA (matches Scripps `Soundscape-Metrics` remora).
pub fn compute_soundscape_percentiles(ltsa: &LtsaResult) -> SoundscapePercentiles {
    let nf = ltsa.nfreq;
    let nt = ltsa.ntime;
    if nf == 0 || nt == 0 {
        return SoundscapePercentiles {
            freqs_hz: Vec::new(),
            l05_db: Vec::new(),
            l10_db: Vec::new(),
            l50_db: Vec::new(),
            l90_db: Vec::new(),
            l95_db: Vec::new(),
            rms_mean_db: Vec::new(),
            num_columns: 0,
        };
    }

    let mut l05 = Vec::with_capacity(nf);
    let mut l10 = Vec::with_capacity(nf);
    let mut l50 = Vec::with_capacity(nf);
    let mut l90 = Vec::with_capacity(nf);
    let mut l95 = Vec::with_capacity(nf);
    let mut rms = Vec::with_capacity(nf);
    let mut col_vals = Vec::with_capacity(nt);

    for k in 0..nf {
        col_vals.clear();
        let mut lin_sum = 0.0f64;
        for t in 0..nt {
            let db = ltsa.data_db_f32[t * nf + k] as f64;
            col_vals.push(db);
            lin_sum += 10.0_f64.powf(db / 10.0);
        }
        col_vals.sort_by(|a, b| a.total_cmp(b));

        // Exceedance level L_x = (100 - x)th percentile of sorted ascending dB values
        l95.push(percentile_sorted(&col_vals, 0.05));
        l90.push(percentile_sorted(&col_vals, 0.10));
        l50.push(percentile_sorted(&col_vals, 0.50));
        l10.push(percentile_sorted(&col_vals, 0.90));
        l05.push(percentile_sorted(&col_vals, 0.95));
        rms.push(10.0 * (lin_sum / nt as f64).max(1e-300).log10());
    }

    SoundscapePercentiles {
        freqs_hz: ltsa.freqs_hz.clone(),
        l05_db: l05,
        l10_db: l10,
        l50_db: l50,
        l90_db: l90,
        l95_db: l95,
        rms_mean_db: rms,
        num_columns: nt,
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx_f = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let i0 = idx_f.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let frac = idx_f - i0 as f64;
    sorted[i0] + (sorted[i1] - sorted[i0]) * frac
}

/// Compute Martin et al. (2021) / MANTA / SanctSound Hybrid Millidecade Spectra (HMS):
/// 1 Hz linear bands below 435 Hz, logarithmic millidecade bands (`10^(m/1000)`) above 435 Hz.
pub fn compute_hybrid_millidecades(freqs_hz: &[f64], psd_db: &[f64]) -> Vec<HybridMillidecadeBin> {
    if freqs_hz.len() < 2 || psd_db.len() < freqs_hz.len() {
        return Vec::new();
    }
    let df = (freqs_hz[1] - freqs_hz[0]).max(1e-6);
    let Some(&f_max) = freqs_hz.last() else {
        return Vec::new();
    };
    if !f_max.is_finite() || f_max <= 0.0 {
        return Vec::new();
    }
    let mut edges: Vec<(f64, f64, f64)> = Vec::new();

    // Linear 1 Hz bands up to 435 Hz (or Nyquist)
    let lin_top = f_max.min(435.0).floor() as usize;
    for hz in 1..=lin_top {
        edges.push((hz as f64, (hz as f64 - 0.5).max(0.0), hz as f64 + 0.5));
    }

    // Logarithmic millidecade bands above 435 Hz
    if f_max > 435.0 {
        let mut m = (435.0_f64.log10() * 1000.0).ceil() as i32;
        loop {
            let fc = 10.0_f64.powf(m as f64 / 1000.0);
            let flo = 10.0_f64.powf((m as f64 - 0.5) / 1000.0);
            let fhi = 10.0_f64.powf((m as f64 + 0.5) / 1000.0);
            if fhi > f_max {
                break;
            }
            edges.push((fc, flo, fhi));
            m += 1;
        }
    }

    let mut out = Vec::with_capacity(edges.len());
    for (center_hz, low_hz, high_hz) in edges {
        let k0 = freqs_hz.partition_point(|&f| f + 0.5 * df < low_hz);
        let mut power = 0.0;
        let mut k = k0;
        while k < freqs_hz.len() {
            let b_lo = (freqs_hz[k] - 0.5 * df).max(0.0);
            let b_hi = freqs_hz[k] + 0.5 * df;
            if b_lo >= high_hz {
                break;
            }
            let overlap = (b_hi.min(high_hz) - b_lo.max(low_hz)).max(0.0);
            if overlap > 0.0 {
                power += 10.0_f64.powf(psd_db[k] / 10.0) * overlap;
            }
            k += 1;
        }
        if power > 0.0 {
            out.push(HybridMillidecadeBin {
                center_hz,
                low_hz,
                high_hz,
                level_db: 10.0 * power.log10(),
            });
        }
    }
    out
}

/// Export Hybrid Millidecade Spectra to MANTA/NCEI archival CSV format.
pub fn export_hybrid_millidecade_csv(bins: &[HybridMillidecadeBin], path: &Path) -> SonicResult<()> {
    let mut csv = String::from("center_hz,low_hz,high_hz,level_db\n");
    for b in bins {
        csv.push_str(&format!(
            "{:.3},{:.3},{:.3},{:.4}\n",
            b.center_hz, b.low_hz, b.high_hz, b.level_db
        ));
    }
    std::fs::write(path, csv).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// One row of a TriHyb / MANTA batch Hybrid Millidecade Spectra (HMS) table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriHybRow {
    pub label: String,
    pub bins: Vec<HybridMillidecadeBin>,
}

/// Batch-compute MANTA / TriHyb Hybrid Millidecade Spectra across labeled PSD slices `(label, freqs_hz, psd_db)`.
pub fn compute_trihyb_hms_batch(labeled_psds: &[(String, Vec<f64>, Vec<f64>)]) -> Vec<TriHybRow> {
    labeled_psds
        .iter()
        .map(|(label, freqs, psd_db)| TriHybRow {
            label: label.clone(),
            bins: compute_hybrid_millidecades(freqs, psd_db),
        })
        .collect()
}

/// Export a TriHyb batch HMS matrix to MANTA/NCEI-compatible wide CSV (`label,f_1.000,f_2.000,...`).
pub fn export_trihyb_csv(rows: &[TriHybRow], path: &Path) -> SonicResult<()> {
    let mut csv = String::from("label");
    if let Some(first) = rows.first() {
        for b in &first.bins {
            csv.push_str(&format!(",{:.3}", b.center_hz));
        }
    }
    csv.push('\n');
    for row in rows {
        let clean_label = row.label.replace([',', '\n', '\r'], " ");
        csv.push_str(&clean_label);
        for b in &row.bins {
            csv.push_str(&format!(",{:.4}", b.level_db));
        }
        csv.push('\n');
    }
    std::fs::write(path, csv).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Anti-aliased zero-phase audio decimator (Scripps Triton `decimatewav.m` / `decimateX.m` parity).
/// Applies a zero-phase lowpass filter at `0.45 * (src_sr / factor)` before downsampling by `factor`.
pub fn decimate_signal(samples: &[f64], src_sr: f64, factor: usize) -> SonicResult<(Vec<f64>, f64)> {
    if factor <= 1 {
        return Ok((samples.to_vec(), src_sr));
    }
    let new_sr = src_sr / (factor as f64);
    let cutoff = 0.44 * new_sr;
    let order = (factor * 12).clamp(32, 256);
    let b = design_fir_windowed_sinc(FilterBand::Lowpass { cutoff_hz: cutoff }, src_sr, order)?;
    let filtered = filtfilt_fir(&b, samples);
    let decimated: Vec<f64> = filtered.into_iter().step_by(factor).collect();
    Ok((decimated, new_sr))
}

#[cfg(test)]
mod soundscape_tests {
    use super::*;
    use crate::spectral::{compute_ltsa_columns, LtsaConfig};
    use crate::windows::WindowKind;
    use soniclet_core::{CalibrationMode, SampleRepresentation};
    use std::f64::consts::PI;

    #[test]
    fn soundscape_percentiles_hms_and_anti_aliased_decimation_work() {
        let fs = 20_000.0;
        let x: Vec<f64> = (0..100_000)
            .map(|i| {
                let t = i as f64 / fs;
                // Keep 500 Hz tone + add 8000 Hz aliasing tone that decimate(factor=4) must kill!
                200.0 * (2.0 * PI * 500.0 * t).sin() + 200.0 * (2.0 * PI * 8000.0 * t).sin()
            })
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
            SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
        )
        .unwrap();

        let pct = compute_soundscape_percentiles(&ltsa);
        assert_eq!(pct.num_columns, 5);
        assert!(pct.l05_db[25] >= pct.l50_db[25] - 1e-6);
        assert!(pct.l50_db[25] >= pct.l95_db[25] - 1e-6);

        let hms = compute_hybrid_millidecades(&pct.freqs_hz, &pct.l50_db);
        assert!(!hms.is_empty());

        // Decimate by 4x: 20 kHz -> 5 kHz (Nyquist 2.5 kHz). 8 kHz tone must be suppressed cleanly!
        let (dec, new_sr) = decimate_signal(&x[..20_000], fs, 4).unwrap();
        assert!((new_sr - 5000.0).abs() < 1e-6);
        assert_eq!(dec.len(), 5000);
        // RMS of surviving 500 Hz tone alone should be ~200/sqrt(2) = 141.4 (not 200 if 8 kHz aliased!)
        let rms = (dec[500..4500].iter().map(|&v| v * v).sum::<f64>() / 4000.0).sqrt();
        assert!((rms - 141.42).abs() < 3.0, "Anti-aliasing check failed: rms={}", rms);

        // TriHyb batch HMS + CSV export
        let rows = compute_trihyb_hms_batch(&[
            ("file_A.wav".into(), pct.freqs_hz.clone(), pct.l50_db.clone()),
            ("file_B.wav".into(), pct.freqs_hz.clone(), pct.l10_db.clone()),
        ]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].bins.len(), hms.len());
        let csv_path = std::env::temp_dir().join("soniclet_trihyb_test.csv");
        export_trihyb_csv(&rows, &csv_path).unwrap();
        let text = std::fs::read_to_string(&csv_path).unwrap();
        assert!(text.contains("file_A.wav"));
        assert!(text.contains("file_B.wav"));
        let _ = std::fs::remove_file(&csv_path);
    }
}