//! Multi-Hydrophone 2D TDOA Nonlinear Least-Squares Localization & Delay-and-Sum Beamforming
//! (`Wheres-Whaledo` & PAMGuard Array Localization parity).

use serde::{Deserialize, Serialize};

/// 2D acoustic source localization solution from >= 3 hydrophones via TDOA Gauss-Newton solver.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Localization2D {
    pub x_m: f64,
    pub y_m: f64,
    /// Root-mean-square TDOA residual in milliseconds.
    pub residual_ms: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Solve 2D acoustic source position `(x, y)` from >= 3 hydrophones using damped Gauss-Newton
/// nonlinear least-squares over Time Differences of Arrival (`tdoas_sec`).
///
/// `tdoas_sec` contains `N - 1` arrival-time differences `t_i - t_0` for `i = 1..N-1` (in seconds).
/// If `tdoas_sec.len() == N`, `tdoas_sec[i] - tdoas_sec[0]` is used for `i = 1..N-1`.
pub fn localize_2d_tdoa(
    hydrophone_xy: &[[f64; 2]],
    tdoas_sec: &[f64],
    sound_speed_mps: f64,
) -> Option<Localization2D> {
    let n = hydrophone_xy.len();
    if n < 3 || !sound_speed_mps.is_finite() || sound_speed_mps <= 0.0 {
        return None;
    }

    let dt_rel: Vec<f64> = if tdoas_sec.len() == n - 1 {
        tdoas_sec.to_vec()
    } else if tdoas_sec.len() == n {
        (1..n).map(|i| tdoas_sec[i] - tdoas_sec[0]).collect()
    } else {
        return None;
    };
    if dt_rel.iter().any(|v| !v.is_finite()) {
        return None;
    }

    // Compute array centroid and characteristic baseline radius for multi-start seeding
    let cx = hydrophone_xy.iter().map(|p| p[0]).sum::<f64>() / n as f64;
    let cy = hydrophone_xy.iter().map(|p| p[1]).sum::<f64>() / n as f64;
    let radius = hydrophone_xy
        .iter()
        .map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt())
        .fold(1.0_f64, f64::max);

    // Multi-start initial guesses: centroid + 8 compass points at 2x and 6x baseline radius
    let mut seeds = vec![[cx, cy]];
    for &scale in &[2.0, 6.0] {
        for k in 0..8 {
            let ang = (k as f64) * std::f64::consts::TAU / 8.0;
            seeds.push([cx + scale * radius * ang.cos(), cy + scale * radius * ang.sin()]);
        }
    }

    let mut best: Option<Localization2D> = None;
    for seed in seeds {
        let sol = gauss_newton_2d(hydrophone_xy, &dt_rel, sound_speed_mps, seed);
        if best.is_none() || sol.residual_ms < best.unwrap().residual_ms {
            best = Some(sol);
        }
    }
    best
}

fn gauss_newton_2d(
    xy: &[[f64; 2]],
    dt_rel: &[f64],
    c: f64,
    init: [f64; 2],
) -> Localization2D {
    let m = dt_rel.len();
    let mut x = init[0];
    let mut y = init[1];
    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    let eval_cost = |px: f64, py: f64| -> (f64, Vec<f64>) {
        let d0 = ((px - xy[0][0]).powi(2) + (py - xy[0][1]).powi(2))
            .sqrt()
            .max(1e-9);
        let mut r = Vec::with_capacity(m);
        let mut cost = 0.0;
        for i in 0..m {
            let hi = xy[i + 1];
            let di = ((px - hi[0]).powi(2) + (py - hi[1]).powi(2))
                .sqrt()
                .max(1e-9);
            let res = (di - d0) / c - dt_rel[i];
            cost += res * res;
            r.push(res);
        }
        (cost, r)
    };

    let (mut cur_cost, mut residuals) = eval_cost(x, y);

    for iter in 1..=80 {
        iterations = iter;
        let d0 = ((x - xy[0][0]).powi(2) + (y - xy[0][1]).powi(2))
            .sqrt()
            .max(1e-9);
        let g0x = (x - xy[0][0]) / (c * d0);
        let g0y = (y - xy[0][1]) / (c * d0);

        // Normal equations (J^T J + lambda I) delta = -J^T r (2x2 system)
        let mut jtj00 = 0.0_f64;
        let mut jtj01 = 0.0_f64;
        let mut jtj11 = 0.0_f64;
        let mut jtr0 = 0.0_f64;
        let mut jtr1 = 0.0_f64;

        for i in 0..m {
            let hi = xy[i + 1];
            let di = ((x - hi[0]).powi(2) + (y - hi[1]).powi(2))
                .sqrt()
                .max(1e-9);
            let jx = (x - hi[0]) / (c * di) - g0x;
            let jy = (y - hi[1]) / (c * di) - g0y;
            jtj00 += jx * jx;
            jtj01 += jx * jy;
            jtj11 += jy * jy;
            jtr0 += jx * residuals[i];
            jtr1 += jy * residuals[i];
        }

        let a00 = jtj00 + lambda * (jtj00.max(1e-12));
        let a11 = jtj11 + lambda * (jtj11.max(1e-12));
        let a01 = jtj01;
        let det = a00 * a11 - a01 * a01;
        if det.abs() < 1e-30 {
            lambda *= 10.0;
            continue;
        }
        let dx = -(a11 * jtr0 - a01 * jtr1) / det;
        let dy = -(-a01 * jtr0 + a00 * jtr1) / det;
        let step = (dx * dx + dy * dy).sqrt();

        let (next_cost, next_res) = eval_cost(x + dx, y + dy);
        if next_cost < cur_cost {
            x += dx;
            y += dy;
            cur_cost = next_cost;
            residuals = next_res;
            lambda = (lambda * 0.3).max(1e-10);
            if step < 1e-6 {
                converged = true;
                break;
            }
        } else {
            lambda = (lambda * 10.0).min(1e8);
            if lambda >= 1e8 {
                break;
            }
        }
    }

    let rms_sec = (cur_cost / m.max(1) as f64).sqrt();
    Localization2D {
        x_m: x,
        y_m: y,
        residual_ms: rms_sec * 1000.0,
        converged: converged || rms_sec * 1000.0 < 0.05,
        iterations,
    }
}

/// Time-domain fractional-delay Delay-and-Sum Beamformer for a linear hydrophone array.
///
/// `hydrophone_x_m`: 1D coordinates along the array axis (meters).
/// `steering_deg`: steering angle in `[0.0, 180.0]` degrees (`90°` = broadside, `0°` = +x endfire).
pub fn delay_and_sum_beamform(
    channels: &[&[f64]],
    sr: f64,
    hydrophone_x_m: &[f64],
    steering_deg: f64,
    sound_speed_mps: f64,
) -> Vec<f64> {
    let n_ch = channels.len().min(hydrophone_x_m.len());
    if n_ch == 0 || !sr.is_finite() || sr <= 0.0 || !sound_speed_mps.is_finite() || sound_speed_mps <= 0.0 {
        return Vec::new();
    }
    let n_samps = channels.iter().take(n_ch).map(|c| c.len()).min().unwrap_or(0);
    if n_samps == 0 {
        return Vec::new();
    }

    let cos_theta = steering_deg.to_radians().cos();
    let x0 = hydrophone_x_m[0];
    let inv_ch = 1.0 / n_ch as f64;
    // Relative propagation delay tau_i = -(x_i - x_0) * cos(theta) / c
    // To align a wave arriving at angle `steering_deg`, sample channel i at `t + tau_i`.
    let shift_samps: Vec<f64> = (0..n_ch)
        .map(|i| -((hydrophone_x_m[i] - x0) * cos_theta / sound_speed_mps) * sr)
        .collect();

    let mut out = vec![0.0_f64; n_samps];
    for (t, dst) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for ch_idx in 0..n_ch {
            let pos = t as f64 + shift_samps[ch_idx];
            if pos >= 0.0 && pos < (n_samps - 1) as f64 {
                let i0 = pos.floor() as usize;
                let frac = pos - i0 as f64;
                let s0 = channels[ch_idx][i0];
                let s1 = channels[ch_idx][i0 + 1];
                sum += s0 + (s1 - s0) * frac;
            }
        }
        *dst = sum * inv_ch;
    }
    out
}

/// Scan Delay-and-Sum beamformer output RMS power (dB) across steering angles `0°..=180°`.
pub fn beamform_scan_response(
    channels: &[&[f64]],
    sr: f64,
    hydrophone_x_m: &[f64],
    sound_speed_mps: f64,
    step_deg: f64,
) -> Vec<(f64, f64)> {
    let step = step_deg.clamp(0.5, 45.0);
    let mut response = Vec::new();
    let mut deg = 0.0_f64;
    while deg <= 180.0 + 1e-9 {
        let clamped = deg.min(180.0);
        let bf = delay_and_sum_beamform(channels, sr, hydrophone_x_m, clamped, sound_speed_mps);
        let ms = if bf.is_empty() {
            1e-30
        } else {
            (bf.iter().map(|v| v * v).sum::<f64>() / bf.len() as f64).max(1e-30)
        };
        response.push((clamped, 10.0 * ms.log10()));
        deg += step;
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn tdoa_2d_triangle_recovers_source_within_20cm() {
        let c: f64 = 1500.0;
        let hyds: [[f64; 2]; 3] = [[0.0, 0.0], [100.0, 0.0], [50.0, 86.60254037844386]];
        let true_src: [f64; 2] = [142.5, 95.0];
        let d0 = ((true_src[0] - hyds[0][0]).powi(2) + (true_src[1] - hyds[0][1]).powi(2)).sqrt();
        let d1 = ((true_src[0] - hyds[1][0]).powi(2) + (true_src[1] - hyds[1][1]).powi(2)).sqrt();
        let d2 = ((true_src[0] - hyds[2][0]).powi(2) + (true_src[1] - hyds[2][1]).powi(2)).sqrt();
        let tdoas = [(d1 - d0) / c, (d2 - d0) / c];

        let sol = localize_2d_tdoa(&hyds, &tdoas, c).expect("2D localization failed");
        let err_m = ((sol.x_m - true_src[0]).powi(2) + (sol.y_m - true_src[1]).powi(2)).sqrt();
        assert!(
            err_m < 0.2,
            "Expected 2D localization error < 0.2 m, got {:.4} m (sol={:?})",
            err_m,
            sol
        );
        assert!(sol.converged);
        assert!(sol.residual_ms < 0.01);
    }

    #[test]
    fn delay_and_sum_beamform_peaks_at_true_arrival_angle() {
        let sr = 48_000.0;
        let c = 1500.0;
        let hyd_x = [0.0, 0.5, 1.0, 1.5];
        let true_deg = 60.0_f64;
        let n = 2048usize;

        // Plane wave arriving from 60 deg: reaches hydrophone i at delay -(x_i - x_0)*cos(60)/c
        let mut chs: Vec<Vec<f64>> = Vec::new();
        for &xi in &hyd_x {
            let tau = -(xi * true_deg.to_radians().cos()) / c;
            let sig: Vec<f64> = (0..n)
                .map(|k| {
                    let t = k as f64 / sr - tau;
                    // Broadband FM pulse centered at t = 0.02 s
                    let dt = t - 0.02;
                    let env = (-0.5 * (dt / 0.002).powi(2)).exp();
                    env * (2.0 * PI * (3000.0 * dt + 400_000.0 * dt * dt)).cos()
                })
                .collect();
            chs.push(sig);
        }
        let refs: Vec<&[f64]> = chs.iter().map(|v| v.as_slice()).collect();
        let scan = beamform_scan_response(&refs, sr, &hyd_x, c, 2.0);
        let (best_deg, _) = scan
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(
            (best_deg - true_deg).abs() <= 4.0,
            "Expected beamformer peak near 60 deg, got {:.1} deg",
            best_deg
        );
    }
}
