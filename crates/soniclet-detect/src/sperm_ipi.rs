//! Sperm Whale Cepstral Inter-Pulse Interval (IPI) & Acoustic Body-Length Estimator.
//!
//! References:
//! - Gordon, J. C. D. (1991). *Journal of Zoology*, 224(2), 301-314.
//! - Growcott, A., Miller, B., Sirguey, P., Slooten, E., & Dawson, S. (2011). *JASA*, 130(1), 568-574.
//! - Miller, B. S., Growcott, A., Slooten, E., & Dawson, S. M. (2013). *JASA*, 134(3), 2438-2447.

use serde::{Deserialize, Serialize};
use soniclet_dsp::compute_power_cepstrum;

/// Result of Sperm Whale cepstral IPI & acoustic body-length estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpermIpiResult {
    /// Estimated Inter-Pulse Interval in milliseconds (typically `2.0..=9.0` ms).
    pub ipi_ms: f64,
    /// Estimated whale body length in meters (`L = 1.258 * ipi_ms + 5.736`, Growcott et al. 2011).
    pub body_length_m: f64,
    /// Peak-to-background prominence confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Number of clicks averaged into the ensemble cepstrum.
    pub click_count: usize,
    /// Quefrency axis in milliseconds over the biological search window `[2.0, 9.0] ms`.
    pub cepstrum_quefrency_ms: Vec<f64>,
    /// Ensemble-averaged power cepstrum values over `cepstrum_quefrency_ms`.
    pub cepstrum_values: Vec<f64>,
}

/// Estimate Sperm Whale Inter-Pulse Interval (IPI) and body length from a collection of click waveforms.
///
/// Computes the power cepstrum `IFFT(ln(|FFT(x)|^2 + eps))` per click, averages across clicks,
/// locates the peak in `[2.0, 9.0] ms` with parabolic sub-sample refinement, and computes
/// `L = 1.258 * ipi_ms + 5.736` (Growcott et al. 2011).
pub fn estimate_sperm_whale_ipi(clicks: &[Vec<f64>], sr: f64) -> Option<SpermIpiResult> {
    if clicks.is_empty() || !sr.is_finite() || sr < 4_000.0 {
        return None;
    }
    let valid_clicks: Vec<&Vec<f64>> = clicks.iter().filter(|c| c.len() >= 16).collect();
    if valid_clicks.is_empty() {
        return None;
    }

    // Ensure FFT is long enough to resolve up to >= 12 ms quefrency without wrap-around aliasing
    let min_samples_for_q = ((0.025 * sr).ceil() as usize).max(256);
    let max_click_len = valid_clicks.iter().map(|c| c.len()).max().unwrap_or(256);
    let nfft = max_click_len
        .max(min_samples_for_q)
        .next_power_of_two()
        .clamp(256, 32_768);

    let half_len = nfft / 2 + 1;
    let mut avg_cep = vec![0.0_f64; half_len];
    for clk in &valid_clicks {
        let cep = compute_power_cepstrum(clk, nfft);
        for (dst, &src) in avg_cep.iter_mut().zip(cep.iter()) {
            *dst += src;
        }
    }
    let inv_n = 1.0 / valid_clicks.len() as f64;
    for v in &mut avg_cep {
        *v *= inv_n;
    }

    let q_min = ((0.002 * sr).floor() as usize).clamp(1, half_len.saturating_sub(2));
    let q_max = ((0.009 * sr).ceil() as usize).clamp(q_min + 1, half_len - 1);

    let slice = &avg_cep[q_min..=q_max];
    let (rel_best, &peak_val) = slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let best_q = q_min + rel_best;

    // Parabolic sub-sample interpolation around peak quefrency bin
    let sub_offset = if best_q > q_min && best_q < q_max {
        let y_l = avg_cep[best_q - 1];
        let y_c = avg_cep[best_q];
        let y_r = avg_cep[best_q + 1];
        let denom = 2.0 * (y_l - 2.0 * y_c + y_r);
        if denom.abs() > 1e-12 {
            ((y_l - y_r) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let ipi_ms = ((best_q as f64 + sub_offset) / sr) * 1000.0;
    let body_length_m = 1.258 * ipi_ms + 5.736;

    // Compute peak prominence above median/MAD of search band as confidence
    let mut sorted = slice.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let mut abs_dev: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad = (abs_dev[abs_dev.len() / 2] * 1.4826).max(1e-9);
    let z_score = ((peak_val - med) / mad).max(0.0);
    let confidence = (z_score / (z_score + 4.0)).clamp(0.0, 1.0);

    let cepstrum_quefrency_ms: Vec<f64> = (q_min..=q_max)
        .map(|q| (q as f64 / sr) * 1000.0)
        .collect();

    Some(SpermIpiResult {
        ipi_ms,
        body_length_m,
        confidence,
        click_count: valid_clicks.len(),
        cepstrum_quefrency_ms,
        cepstrum_values: slice.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn sperm_whale_cepstral_ipi_recovers_5ms_and_body_length_accurately() {
        let sr: f64 = 96_000.0;
        let ipi_sec: f64 = 0.005; // 5.0 ms exact IPI -> L = 1.258 * 5.0 + 5.736 = 12.026 m
        let delay = (ipi_sec * sr).round() as usize; // 480 samples
        let click_len = 2048usize;

        let mut clicks = Vec::new();
        let mut rng: u64 = 999;
        for c in 0..8usize {
            let mut w = vec![0.0_f64; click_len];
            // Add slight ambient noise
            for slot in &mut w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.02;
            }
            // Synthesize multi-pulsed sperm whale click (p0 + p1 @ +5ms + p2 @ +10ms)
            let t0 = 200 + (c % 3) * 15;
            for (pulse_idx, &amp) in [1.0, 0.65, 0.35].iter().enumerate() {
                let p_start = t0 + pulse_idx * delay;
                for d in 0..64 {
                    if p_start + d < click_len {
                        let t = d as f64 / sr;
                        let env = (-t / 0.00018).exp();
                        w[p_start + d] += amp * env * (2.0 * PI * 8500.0 * t).sin();
                    }
                }
            }
            clicks.push(w);
        }

        let res = estimate_sperm_whale_ipi(&clicks, sr).expect("IPI estimation failed");
        let expected_l = 1.258 * 5.0 + 5.736;
        assert!(
            (res.ipi_ms - 5.0).abs() < 0.08,
            "Expected IPI ~5.0 ms, got {:.4} ms",
            res.ipi_ms
        );
        assert!(
            (res.body_length_m - expected_l).abs() < 0.1,
            "Expected body length {:.3} m, got {:.3} m",
            expected_l,
            res.body_length_m
        );
        assert_eq!(res.click_count, 8);
        assert!(res.confidence > 0.5);
    }
}
