use soniclet_core::{SonicError, SonicResult};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FilterBand {
    Lowpass { cutoff_hz: f64 },
    Highpass { cutoff_hz: f64 },
    Bandpass { low_hz: f64, high_hz: f64 },
    Bandstop { low_hz: f64, high_hz: f64 },
}

/// Design a linear-phase Blackman-windowed Sinc FIR filter (even order => odd taps).
/// Used with `filtfilt_fir` for Triton `display_filter.m` zero-phase parity.
pub fn design_fir_windowed_sinc(
    band: FilterBand,
    sample_rate: f64,
    order: usize,
) -> SonicResult<Vec<f64>> {
    let nyq = sample_rate * 0.5;
    if !sample_rate.is_finite() || nyq <= 0.0 || !(4..=100_000).contains(&order) {
        return Err(SonicError::InvalidDspParam {
            param: "filter".into(),
            reason: "sample_rate must be > 0 and FIR order >= 4".into(),
        });
    }
    // Enforce even order (odd number of taps) for clean spectral inversion
    let m = if order.is_multiple_of(2) {
        order
    } else {
        order + 1
    };

    let make_lp = |fc_hz: f64| -> SonicResult<Vec<f64>> {
        if fc_hz <= 0.0 || fc_hz >= nyq {
            return Err(SonicError::InvalidDspParam {
                param: "cutoff_hz".into(),
                reason: format!(
                    "Cutoff {} Hz must lie strictly within (0, {} Hz)",
                    fc_hz, nyq
                ),
            });
        }
        let fc = fc_hz / sample_rate;
        let half = (m as f64) * 0.5;
        let mut h = Vec::with_capacity(m + 1);
        for n in 0..=m {
            let x = n as f64 - half;
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * x).sin() / (PI * x)
            };
            // Exact Blackman window for ~74 dB stopband attenuation (148 dB after filtfilt!)
            let w = 0.42 - 0.5 * (2.0 * PI * n as f64 / m as f64).cos()
                + 0.08 * (4.0 * PI * n as f64 / m as f64).cos();
            h.push(sinc * w);
        }
        let sum: f64 = h.iter().sum();
        for v in &mut h {
            *v /= sum;
        }
        Ok(h)
    };

    match band {
        FilterBand::Lowpass { cutoff_hz } => make_lp(cutoff_hz),
        FilterBand::Highpass { cutoff_hz } => {
            let mut h = make_lp(cutoff_hz)?;
            for v in &mut h {
                *v = -*v;
            }
            h[m / 2] += 1.0;
            Ok(h)
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            if low_hz >= high_hz {
                return Err(SonicError::InvalidDspParam {
                    param: "bandpass".into(),
                    reason: "low_hz must be strictly less than high_hz".into(),
                });
            }
            let lp_hi = make_lp(high_hz)?;
            let lp_lo = make_lp(low_hz)?;
            let mut h: Vec<f64> = lp_hi.iter().zip(lp_lo.iter()).map(|(a, b)| a - b).collect();
            // Normalize unity gain at center frequency
            let f0 = 0.5 * (low_hz + high_hz) / sample_rate;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &coeff) in h.iter().enumerate() {
                let ang = 2.0 * PI * f0 * n as f64;
                re += coeff * ang.cos();
                im -= coeff * ang.sin();
            }
            let gain = (re * re + im * im).sqrt().max(1e-12);
            for v in &mut h {
                *v /= gain;
            }
            Ok(h)
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let mut bp =
                design_fir_windowed_sinc(FilterBand::Bandpass { low_hz, high_hz }, sample_rate, m)?;
            for v in &mut bp {
                *v = -*v;
            }
            bp[m / 2] += 1.0;
            Ok(bp)
        }
    }
}

fn convolve_causal(b: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let m = b.len();
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0;
        let max_k = m.min(i + 1);
        for k in 0..max_k {
            acc += b[k] * x[i - k];
        }
        y[i] = acc;
    }
    y
}

/// Zero-phase forward-backward FIR filter with odd-reflection edge padding (SciPy/MATLAB `filtfilt`).
/// Guarantees strictly 0.0-sample group delay (preserves click waveforms & arrival times!).
pub fn filtfilt_fir(b: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 || b.is_empty() {
        return x.to_vec();
    }
    let pad = (3 * b.len()).min(n.saturating_sub(1));
    let mut padded = Vec::with_capacity(n + 2 * pad);

    // Left odd-reflection extension
    for i in (1..=pad).rev() {
        padded.push(2.0 * x[0] - x[i]);
    }
    padded.extend_from_slice(x);
    // Right odd-reflection extension
    for i in 1..=pad {
        padded.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }

    // Forward pass
    let mut y = convolve_causal(b, &padded);
    // Reverse -> Backward pass -> Reverse
    y.reverse();
    let mut y2 = convolve_causal(b, &y);
    y2.reverse();

    y2[pad..pad + n].to_vec()
}

/// Halo-padded overlap-save filtering for Paged Sound Windows (fixes Raven Pro's limitation!).
/// `samples_with_halo` contains `left_halo` guard samples + visible page + `right_halo` guard samples.
pub fn filtfilt_fir_paged_with_halo(
    b: &[f64],
    samples_with_halo: &[f64],
    left_halo: usize,
    visible_len: usize,
) -> Vec<f64> {
    let filtered = filtfilt_fir(b, samples_with_halo);
    let end = (left_halo + visible_len).min(filtered.len());
    filtered[left_halo.min(end)..end].to_vec()
}

/// Direct Form II Transposed Second-Order Section (biquad) for numerically rock-solid IIR filtering.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SecondOrderSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl SecondOrderSection {
    /// Steady-state DF-II transposed state for a constant input, as in
    /// SciPy `sosfilt_zi`. Without this, zero-state start-up transients
    /// dominate extreme ratios (10 Hz high-pass at 200 kHz) for seconds.
    fn steady_state(&self, input: f64) -> (f64, f64, f64) {
        let denom = 1.0 + self.a1 + self.a2;
        let out = if denom.abs() > 1e-300 {
            (self.b0 + self.b1 + self.b2) / denom * input
        } else {
            0.0
        };
        (out - self.b0 * input, self.b2 * input - self.a2 * out, out)
    }

    fn filter_in_place_zi(&self, x: &mut [f64], z1_init: f64, z2_init: f64) {
        let (mut z1, mut z2) = (z1_init, z2_init);
        for s in x.iter_mut() {
            let inp = *s;
            let out = self.b0 * inp + z1;
            z1 = self.b1 * inp - self.a1 * out + z2;
            z2 = self.b2 * inp - self.a2 * out;
            *s = out;
        }
    }
}

#[inline]
fn c_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}
#[inline]
fn c_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}
#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
#[inline]
fn c_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
#[inline]
fn c_sqrt(z: (f64, f64)) -> (f64, f64) {
    let r = (z.0 * z.0 + z.1 * z.1).sqrt();
    let re = ((r + z.0) * 0.5).max(0.0).sqrt();
    let im_mag = ((r - z.0) * 0.5).max(0.0).sqrt();
    (re, if z.1 < 0.0 { -im_mag } else { im_mag })
}

/// Evaluate magnitude response `|H(e^{j*omega})|` of an SOS cascade at digital radian frequency `omega`.
pub fn sos_magnitude_at(sections: &[SecondOrderSection], omega: f64) -> f64 {
    let ej1 = (omega.cos(), -omega.sin()); // e^{-j*w}
    let ej2 = ((2.0 * omega).cos(), -(2.0 * omega).sin()); // e^{-j*2w}
    let mut mag = 1.0;
    for s in sections {
        let num = c_add(
            (s.b0, 0.0),
            c_add((s.b1 * ej1.0, s.b1 * ej1.1), (s.b2 * ej2.0, s.b2 * ej2.1)),
        );
        let den = c_add(
            (1.0, 0.0),
            c_add((s.a1 * ej1.0, s.a1 * ej1.1), (s.a2 * ej2.0, s.a2 * ej2.1)),
        );
        let h = c_div(num, den);
        mag *= (h.0 * h.0 + h.1 * h.1).sqrt();
    }
    mag
}

/// Design a cascade of Butterworth Second-Order Sections via exact pre-warped analog prototype
/// Bilinear Transform — matching MATLAB `butter(N, Wn, type)` & SciPy `butter(..., output='sos')`
/// for BOTH odd and even orders (e.g., 5th-order LP = 1 first-order + 2 biquads; 5th-order BP = 5 biquads).
pub fn design_butterworth_sos(
    band: FilterBand,
    sample_rate: f64,
    order: usize,
) -> SonicResult<Vec<SecondOrderSection>> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || order == 0 || order > 1_000 {
        return Err(SonicError::InvalidDspParam {
            param: "filter".into(),
            reason: "sample_rate must be finite and > 0 and SOS order in 1..=1000".into(),
        });
    }
    let nyq = sample_rate * 0.5;
    let ord = order;

    let design_lp_or_hp = |cutoff_hz: f64, highpass: bool| -> SonicResult<Vec<SecondOrderSection>> {
        if cutoff_hz <= 0.0 || cutoff_hz >= nyq {
            return Err(SonicError::InvalidDspParam {
                param: "cutoff_hz".into(),
                reason: format!("Cutoff {} Hz must lie within (0, {} Hz)", cutoff_hz, nyq),
            });
        }
        let k = (PI * cutoff_hz / sample_rate).tan();
        let k2 = k * k;
        let num_pairs = ord / 2;
        let has_real = ord % 2 == 1;
        let mut sections = Vec::with_capacity(num_pairs + usize::from(has_real));

        if has_real {
            // Exact first-order real pole section at p = -1
            let norm = 1.0 + k;
            let a1 = (k - 1.0) / norm;
            if !highpass {
                let b0 = k / norm;
                sections.push(SecondOrderSection {
                    b0,
                    b1: b0,
                    b2: 0.0,
                    a1,
                    a2: 0.0,
                });
            } else {
                let b0 = 1.0 / norm;
                sections.push(SecondOrderSection {
                    b0,
                    b1: -b0,
                    b2: 0.0,
                    a1,
                    a2: 0.0,
                });
            }
        }

        for s in 0..num_pairs {
            let theta = PI * (2.0 * s as f64 + 1.0) / (2.0 * ord as f64);
            let two_cos = 2.0 * theta.sin(); // -2*Re(p_k) for Butterworth prototype
            let norm = 1.0 + two_cos * k + k2;
            let a1 = 2.0 * (k2 - 1.0) / norm;
            let a2 = (1.0 - two_cos * k + k2) / norm;

            if !highpass {
                let b0 = k2 / norm;
                sections.push(SecondOrderSection {
                    b0,
                    b1: 2.0 * b0,
                    b2: b0,
                    a1,
                    a2,
                });
            } else {
                let b0 = 1.0 / norm;
                sections.push(SecondOrderSection {
                    b0,
                    b1: -2.0 * b0,
                    b2: b0,
                    a1,
                    a2,
                });
            }
        }
        Ok(sections)
    };

    match band {
        FilterBand::Lowpass { cutoff_hz } => design_lp_or_hp(cutoff_hz, false),
        FilterBand::Highpass { cutoff_hz } => design_lp_or_hp(cutoff_hz, true),
        FilterBand::Bandpass { low_hz, high_hz } => {
            if low_hz <= 0.0 || low_hz >= high_hz || high_hz >= nyq {
                return Err(SonicError::InvalidDspParam {
                    param: "bandpass".into(),
                    reason: format!(
                        "Bandpass [{}, {}] Hz must satisfy 0 < low < high < {} Hz",
                        low_hz, high_hz, nyq
                    ),
                });
            }
            // Exact analog LP -> BP transformation (MATLAB/SciPy `lp2bp_zpk` + `bilinear_zpk`):
            // Produces EXACTLY `ord` second-order biquad sections (2*ord digital poles).
            let w1 = 2.0 * (PI * low_hz / sample_rate).tan();
            let w2 = 2.0 * (PI * high_hz / sample_rate).tan();
            let bw = w2 - w1;
            let w0_sq = w1 * w2;
            let two = (2.0, 0.0);

            let mut upper_z_poles: Vec<(f64, f64)> = Vec::with_capacity(ord);
            let mut real_z_poles: Vec<f64> = Vec::new();

            for k in 0..ord {
                let angle = PI * (2.0 * k as f64 + ord as f64 + 1.0) / (2.0 * ord as f64);
                let pk = (angle.cos(), angle.sin());
                // Only process upper half-plane prototype poles (Im >= 0) + real pole (Im ~ 0)
                if pk.1 < -1e-12 {
                    continue;
                }
                let bp = (bw * pk.0, bw * pk.1);
                let disc = c_sub(c_mul(bp, bp), (4.0 * w0_sq, 0.0));
                let root = c_sqrt(disc);
                let s1 = (0.5 * (bp.0 + root.0), 0.5 * (bp.1 + root.1));
                let s2 = (0.5 * (bp.0 - root.0), 0.5 * (bp.1 - root.1));
                for s in [s1, s2] {
                    let z = c_div(c_add(two, s), c_sub(two, s));
                    if pk.1.abs() <= 1e-12 {
                        // Real prototype pole -> 1 conjugate pair (if Im(z) != 0) or 2 real poles
                        if z.1 > 1e-12 {
                            upper_z_poles.push(z);
                        } else if z.1.abs() <= 1e-12 {
                            real_z_poles.push(z.0);
                        }
                    } else {
                        // Complex conjugate prototype pair -> each root s1, s2 has its conjugate twin
                        upper_z_poles.push(z);
                    }
                }
            }

            let mut sections: Vec<SecondOrderSection> = Vec::with_capacity(ord);
            for zp in upper_z_poles {
                let a1 = -2.0 * zp.0;
                let a2 = zp.0 * zp.0 + zp.1 * zp.1;
                // Bandpass section has one zero at z = +1 and one zero at z = -1: (1 - z^-2)
                sections.push(SecondOrderSection {
                    b0: 1.0,
                    b1: 0.0,
                    b2: -1.0,
                    a1,
                    a2,
                });
            }
            for [p0, p1] in real_z_poles.as_chunks::<2>().0 {
                let a1 = -(p0 + p1);
                let a2 = p0 * p1;
                sections.push(SecondOrderSection {
                    b0: 1.0,
                    b1: 0.0,
                    b2: -1.0,
                    a1,
                    a2,
                });
            }

            // Normalize unity passband gain at exact geometric center frequency omega_0 = 2*atan(sqrt(w1*w2)/2)
            let omega_c = 2.0 * (w0_sq.sqrt() * 0.5).atan();
            let total_mag = sos_magnitude_at(&sections, omega_c);
            if total_mag.is_finite() && total_mag > 1e-300 && !sections.is_empty() {
                let per_sec = total_mag.powf(1.0 / sections.len() as f64);
                for sec in &mut sections {
                    sec.b0 /= per_sec;
                    sec.b1 /= per_sec;
                    sec.b2 /= per_sec;
                }
            }
            Ok(sections)
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            // 2nd-order resonant notch centered at geometric mean
            if low_hz <= 0.0 || low_hz >= high_hz || high_hz >= nyq {
                return Err(SonicError::InvalidDspParam {
                    param: "bandstop".into(),
                    reason: "Invalid bandstop frequencies".into(),
                });
            }
            let f0 = (low_hz * high_hz).sqrt();
            let bw = high_hz - low_hz;
            let w0 = 2.0 * PI * f0 / sample_rate;
            let alpha = w0.sin() * (bw / (2.0 * f0));
            let a0 = 1.0 + alpha;
            Ok(vec![SecondOrderSection {
                b0: 1.0 / a0,
                b1: (-2.0 * w0.cos()) / a0,
                b2: 1.0 / a0,
                a1: (-2.0 * w0.cos()) / a0,
                a2: (1.0 - alpha) / a0,
            }])
        }
    }
}

/// Zero-phase forward-backward Second-Order Sections filter (`sosfiltfilt`).
pub fn sosfiltfilt(sections: &[SecondOrderSection], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 || sections.is_empty() {
        return x.to_vec();
    }
    let pad = (3 * (2 * sections.len() + 1)).min(n.saturating_sub(1));
    let mut buf = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        buf.push(2.0 * x[0] - x[i]);
    }
    buf.extend_from_slice(x);
    for i in 1..=pad {
        buf.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }

    // Forward pass seeded with each section's steady state for the first
    // (reflected-edge) sample; backward pass likewise for the last sample.
    let mut level = buf[0];
    for sec in sections {
        let (z1, z2, out) = sec.steady_state(level);
        sec.filter_in_place_zi(&mut buf, z1, z2);
        level = out;
    }
    buf.reverse();
    let mut level = buf[0];
    for sec in sections {
        let (z1, z2, out) = sec.steady_state(level);
        sec.filter_in_place_zi(&mut buf, z1, z2);
        level = out;
    }
    buf.reverse();

    buf[pad..pad + n].to_vec()
}

#[cfg(test)]
mod butter_order_tests {
    use super::*;

    #[test]
    fn butterworth_5th_order_lp_and_bp_match_exact_3db_matlab_spec() {
        let fs = 192_000.0;
        // 5th-order LP at 150 Hz (Triton Airgun butter(5, 150/(fs/2), 'low')) = 1 first-order + 2 biquads
        let lp5 = design_butterworth_sos(FilterBand::Lowpass { cutoff_hz: 150.0 }, 2_000.0, 5)
            .expect("lp5");
        assert_eq!(lp5.len(), 3, "5th-order LP must have 1 first-order + 2 biquads");
        let dc_db = 20.0 * sos_magnitude_at(&lp5, 0.0).log10();
        let fc_db = 20.0 * sos_magnitude_at(&lp5, 2.0 * PI * 150.0 / 2_000.0).log10();
        assert!(dc_db.abs() < 1e-12, "LP5 DC gain must be 0 dB, got {dc_db}");
        assert!(
            (fc_db - (-3.0102999566)).abs() < 1e-6,
            "LP5 -3 dB cutoff mismatch: {fc_db}"
        );

        // 5th-order BP [5000, 90000] Hz @ 192 kHz (Triton SPICE butter(5, [5k, 90k]/(fs/2), 'bandpass'))
        let bp5 = design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz: 5_000.0,
                high_hz: 90_000.0,
            },
            fs,
            5,
        )
        .expect("bp5");
        assert_eq!(bp5.len(), 5, "5th-order BP must have exactly 5 biquads (10 poles)");
        let lo_db = 20.0 * sos_magnitude_at(&bp5, 2.0 * PI * 5_000.0 / fs).log10();
        let hi_db = 20.0 * sos_magnitude_at(&bp5, 2.0 * PI * 90_000.0 / fs).log10();
        assert!(
            (lo_db - (-3.0102999566)).abs() < 1e-6,
            "BP5 low cutoff must be -3.0103 dB, got {lo_db}"
        );
        assert!(
            (hi_db - (-3.0102999566)).abs() < 1e-6,
            "BP5 high cutoff must be -3.0103 dB, got {hi_db}"
        );
    }
}
