use crate::error::{SonicError, SonicResult};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Acoustic medium reference pressure per ISO 18405:2017 (water) and ISO 1683 (air).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AcousticMedium {
    /// Underwater acoustics: p_0 = 1 µPa (ISO 18405:2017).
    Water,
    /// In-air acoustics: p_0 = 20 µPa (ISO 1683).
    Air,
}

impl AcousticMedium {
    /// Reference pressure in micropascals (µPa).
    pub fn ref_pressure_upa(self) -> f64 {
        match self {
            AcousticMedium::Water => 1.0,
            AcousticMedium::Air => 20.0,
        }
    }

    pub fn psd_unit_label(self) -> &'static str {
        match self {
            AcousticMedium::Water => "dB re 1 µPa²/Hz",
            AcousticMedium::Air => "dB re (20 µPa)²/Hz",
        }
    }

    pub fn spl_unit_label(self) -> &'static str {
        match self {
            AcousticMedium::Water => "dB re 1 µPa",
            AcousticMedium::Air => "dB re 20 µPa",
        }
    }

    pub fn sel_unit_label(self) -> &'static str {
        match self {
            AcousticMedium::Water => "dB re 1 µPa²·s",
            AcousticMedium::Air => "dB re (20 µPa)²·s",
        }
    }
}

/// Distinguishes raw integer ADC counts (Triton parity) from normalized float full-scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SampleRepresentation {
    /// Raw signed integer ADC counts (e.g., 16-bit [-32768, 32767]).
    /// Required for exact Scripps Triton `.tf` calibration parity.
    RawAdcCounts { bits_per_sample: u16 },
    /// Normalized full-scale floating-point samples in [-1.0, 1.0].
    NormalizedFullScale,
}

/// Standard manufacturer calibration chain (Hydrophone/Microphone + Preamp + ADC).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorCalibrationChain {
    pub medium: AcousticMedium,
    /// Sensor open-circuit sensitivity in dB re 1 V/µPa (typically negative, e.g. -175.0 for hydrophones).
    pub sensitivity_db_re_v_per_upa: f64,
    /// Preamp + system electronic gain in dB (e.g., +20.0 dB).
    pub preamp_gain_db: f64,
    /// ADC peak full-scale voltage in Volts (e.g., 2.5 V for 5 Vpp ADC).
    pub adc_v_peak: f64,
}

impl SensorCalibrationChain {
    /// Converts a normalized full-scale sample x_fs in [-1, 1] to instantaneous pressure in µPa:
    /// p(t) = x_fs * V_peak * 10^(-(S_h + G)/20).
    pub fn sample_fs_to_upa(&self, x_fs: f64) -> f64 {
        let scale_upa_per_fs = self.pressure_scale_upa_per_fs();
        x_fs * scale_upa_per_fs
    }

    /// Pressure scale factor in µPa per full-scale unit (FS = 1.0).
    pub fn pressure_scale_upa_per_fs(&self) -> f64 {
        self.adc_v_peak
            * 10.0_f64.powf(-(self.sensitivity_db_re_v_per_upa + self.preamp_gain_db) / 20.0)
    }

    /// Additive calibration offset in dB to convert `10*log10(PSD_FS)` into calibrated `dB re p_0²/Hz`.
    pub fn psd_offset_db_from_fs(&self) -> f64 {
        let ratio = self.pressure_scale_upa_per_fs() / self.medium.ref_pressure_upa();
        20.0 * ratio.log10()
    }
}

/// Scripps Triton `.tf` frequency-dependent transfer function table.
/// Columns: `(freq_hz, inv_sens_db_re_upa2_per_counts2)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferFunction {
    pub name: String,
    pub freqs_hz: Vec<f64>,
    pub db_offsets: Vec<f64>,
}

impl TransferFunction {
    /// Parse a Triton ASCII `.tf` file (whitespace- or comma-separated 2-column table).
    /// Matches Triton `loadTF.m`: skips comments/headers, sorts by frequency, and deduplicates.
    pub fn from_str_table(name: impl Into<String>, text: &str) -> SonicResult<Self> {
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('%') || line.starts_with('#') {
                continue;
            }
            let tokens: Vec<&str> = line
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .collect();
            if tokens.len() < 2 {
                continue;
            }
            if let (Ok(f), Ok(db)) = (tokens[0].parse::<f64>(), tokens[1].parse::<f64>()) {
                if f.is_finite() && db.is_finite() {
                    pairs.push((f, db));
                }
            } else if line_idx > 2 {
                return Err(SonicError::Calibration(format!(
                    "Malformed numeric row at line {} in transfer function: '{}'",
                    line_idx + 1,
                    line
                )));
            }
        }

        if pairs.len() < 2 {
            return Err(SonicError::Calibration(
                "Transfer function must contain at least 2 valid (frequency_Hz, dB) points".into(),
            ));
        }

        // Sort ascending by frequency and average duplicate frequency entries.
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut freqs_hz = Vec::with_capacity(pairs.len());
        let mut db_offsets = Vec::with_capacity(pairs.len());
        let mut i = 0;
        while i < pairs.len() {
            let f0 = pairs[i].0;
            let mut sum_db = pairs[i].1;
            let mut count = 1.0;
            while i + 1 < pairs.len() && (pairs[i + 1].0 - f0).abs() <= 1e-12 {
                i += 1;
                sum_db += pairs[i].1;
                count += 1.0;
            }
            freqs_hz.push(f0);
            db_offsets.push(sum_db / count);
            i += 1;
        }

        if freqs_hz.len() < 2 {
            return Err(SonicError::Calibration(
                "Transfer function has fewer than 2 distinct frequency points".into(),
            ));
        }

        Ok(Self {
            name: name.into(),
            freqs_hz,
            db_offsets,
        })
    }

    pub fn from_file(path: &Path) -> SonicResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| SonicError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "transfer_function.tf".into());
        Self::from_str_table(name, &text)
    }

    /// Linear interpolation with linear extrapolation, matching MATLAB:
    /// `interp1(freq, uppc, F, 'linear', 'extrap')` in Triton `plot_spectra.m`.
    pub fn interpolate_db(&self, freq_hz: f64) -> f64 {
        let n = self.freqs_hz.len().min(self.db_offsets.len());
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.db_offsets[0];
        }
        if freq_hz <= self.freqs_hz[0] {
            return Self::lerp(
                self.freqs_hz[0],
                self.db_offsets[0],
                self.freqs_hz[1],
                self.db_offsets[1],
                freq_hz,
            );
        }
        if freq_hz >= self.freqs_hz[n - 1] {
            return Self::lerp(
                self.freqs_hz[n - 2],
                self.db_offsets[n - 2],
                self.freqs_hz[n - 1],
                self.db_offsets[n - 1],
                freq_hz,
            );
        }
        let idx = self
            .freqs_hz
            .partition_point(|&f| f < freq_hz)
            .clamp(1, n - 1);
        Self::lerp(
            self.freqs_hz[idx - 1],
            self.db_offsets[idx - 1],
            self.freqs_hz[idx],
            self.db_offsets[idx],
            freq_hz,
        )
    }

    /// True if `freq_hz` lies outside the calibrated frequency range (triggers UI/Console note).
    pub fn is_extrapolated(&self, freq_hz: f64) -> bool {
        match (self.freqs_hz.first(), self.freqs_hz.last()) {
            (Some(&lo), Some(&hi)) => freq_hz < lo || freq_hz > hi,
            _ => true,
        }
    }

    #[inline]
    fn lerp(x0: f64, y0: f64, x1: f64, y1: f64, x: f64) -> f64 {
        let dx = x1 - x0;
        if dx.abs() < 1e-18 {
            return y0;
        }
        y0 + (y1 - y0) * ((x - x0) / dx)
    }
}

/// Active physical calibration mode for spectra, spectrograms, and selection metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CalibrationMode {
    /// Uncalibrated relative display (`dB re counts²/Hz` or `dB re FS²/Hz`).
    Uncalibrated,
    /// Exact Scripps Triton `.tf` calibration (expects raw ADC counts).
    TritonTf {
        tf: TransferFunction,
        medium: AcousticMedium,
    },
    /// ISO 18405 / ISO 1683 standard sensitivity chain (expects normalized FS or converts from raw counts).
    SensorChain(SensorCalibrationChain),
}

impl CalibrationMode {
    pub fn psd_unit_label(&self, repr: SampleRepresentation) -> &'static str {
        match self {
            CalibrationMode::Uncalibrated => match repr {
                SampleRepresentation::RawAdcCounts { .. } => "dB re counts²/Hz",
                SampleRepresentation::NormalizedFullScale => "dB re FS²/Hz",
            },
            CalibrationMode::TritonTf { medium, .. } => medium.psd_unit_label(),
            CalibrationMode::SensorChain(chain) => chain.medium.psd_unit_label(),
        }
    }

    /// Returns the additive dB calibration term at frequency `freq_hz` given the sample representation.
    pub fn psd_db_offset_at(&self, freq_hz: f64, repr: SampleRepresentation) -> f64 {
        match self {
            CalibrationMode::Uncalibrated => 0.0,
            CalibrationMode::TritonTf { tf, .. } => tf.interpolate_db(freq_hz),
            CalibrationMode::SensorChain(chain) => {
                let fs_offset = chain.psd_offset_db_from_fs();
                match repr {
                    SampleRepresentation::NormalizedFullScale => fs_offset,
                    SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                        let full_scale = 2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1)));
                        fs_offset - 20.0 * full_scale.log10()
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triton_tf_interpolation_and_extrapolation() {
        let table = "% freq_Hz  dB_re_uPa2_per_counts2\n100.0  70.0\n1000.0  60.0\n10000.0 65.0\n";
        let tf = TransferFunction::from_str_table("test.tf", table).unwrap();
        assert!((tf.interpolate_db(550.0) - 65.0).abs() < 1e-12);
        // Linear extrapolation below 100 Hz: slope = -10 / 900 dB/Hz
        let expected_10 = 70.0 + (-10.0 / 900.0) * (10.0 - 100.0);
        assert!((tf.interpolate_db(10.0) - expected_10).abs() < 1e-12);
        assert!(tf.is_extrapolated(10.0));
        assert!(!tf.is_extrapolated(550.0));
    }

    #[test]
    fn iso18405_sensor_chain_math() {
        // Hydrophone S_h = -180 dB re 1 V/uPa, Gain = 20 dB, ADC V_peak = 1.0 V
        // Net sensitivity = -160 dB => 1 V = 1e8 uPa => 160 dB re 1 uPa!
        let chain = SensorCalibrationChain {
            medium: AcousticMedium::Water,
            sensitivity_db_re_v_per_upa: -180.0,
            preamp_gain_db: 20.0,
            adc_v_peak: 1.0,
        };
        assert!((chain.sample_fs_to_upa(1.0) - 1e8).abs() < 1e-3);
        assert!((chain.psd_offset_db_from_fs() - 160.0).abs() < 1e-12);
    }
    #[test]
    fn triton_tf_rejects_malformed_and_deduplicates() {
        assert!(TransferFunction::from_str_table("bad.tf", "100 60\n").is_err());
        let tf =
            TransferFunction::from_str_table("dup.tf", "1000 60.0\n100 70.0\n1000 62.0\n").unwrap();
        assert_eq!(tf.freqs_hz, vec![100.0, 1000.0]);
        assert!((tf.interpolate_db(1000.0) - 61.0).abs() < 1e-12);
    }
}
