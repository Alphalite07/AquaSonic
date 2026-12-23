use egui::{Color32, ColorImage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colormap {
    Viridis,
    Inferno,
    Magma,
    Cividis,
    Grayscale,
    InvGrayscale,
    TritonJet,
}

impl Colormap {
    pub const ALL: [Colormap; 7] = [
        Colormap::Viridis,
        Colormap::Inferno,
        Colormap::Magma,
        Colormap::Cividis,
        Colormap::Grayscale,
        Colormap::InvGrayscale,
        Colormap::TritonJet,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Colormap::Viridis => "Viridis (Perceptual)",
            Colormap::Inferno => "Inferno (High Contrast)",
            Colormap::Magma => "Magma",
            Colormap::Cividis => "Cividis (Colorblind-Safe)",
            Colormap::Grayscale => "Grayscale",
            Colormap::InvGrayscale => "Inverted Grayscale (Print)",
            Colormap::TritonJet => "Triton Jet (Classic)",
        }
    }

    pub fn lut(self) -> [Color32; 256] {
        let mut out = [Color32::BLACK; 256];
        for (i, slot) in out.iter_mut().enumerate() {
            let t = i as f32 / 255.0;
            *slot = self.sample(t);
        }
        out
    }

    pub fn sample(self, t: f32) -> Color32 {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self {
            Colormap::Viridis => lerp_stops(
                t,
                &[
                    (0.00, [68, 1, 84]),
                    (0.25, [59, 82, 139]),
                    (0.50, [33, 145, 140]),
                    (0.75, [94, 201, 98]),
                    (1.00, [253, 231, 37]),
                ],
            ),
            Colormap::Inferno => lerp_stops(
                t,
                &[
                    (0.00, [0, 0, 4]),
                    (0.25, [87, 16, 110]),
                    (0.50, [188, 55, 84]),
                    (0.75, [249, 142, 9]),
                    (1.00, [252, 255, 164]),
                ],
            ),
            Colormap::Magma => lerp_stops(
                t,
                &[
                    (0.00, [0, 0, 4]),
                    (0.25, [81, 18, 124]),
                    (0.50, [183, 55, 121]),
                    (0.75, [252, 137, 97]),
                    (1.00, [252, 253, 191]),
                ],
            ),
            Colormap::Cividis => lerp_stops(
                t,
                &[
                    (0.00, [0, 32, 76]),
                    (0.25, [65, 77, 107]),
                    (0.50, [124, 123, 120]),
                    (0.75, [188, 175, 111]),
                    (1.00, [253, 234, 69]),
                ],
            ),
            Colormap::Grayscale => {
                let v = (t * 255.0).round() as u8;
                Color32::from_rgb(v, v, v)
            }
            Colormap::InvGrayscale => {
                let v = ((1.0 - t) * 255.0).round() as u8;
                Color32::from_rgb(v, v, v)
            }
            Colormap::TritonJet => lerp_stops(
                t,
                &[
                    (0.00, [0, 0, 128]),
                    (0.15, [0, 0, 255]),
                    (0.38, [0, 255, 255]),
                    (0.62, [255, 255, 0]),
                    (0.85, [255, 0, 0]),
                    (1.00, [128, 0, 0]),
                ],
            ),
        }
    }
}

fn lerp_stops(t: f32, stops: &[(f32, [u8; 3])]) -> Color32 {
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = ((t - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            let r = (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f).round() as u8;
            let g = (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f).round() as u8;
            let b = (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f).round() as u8;
            return Color32::from_rgb(r, g, b);
        }
    }
    let last = stops.last().unwrap().1;
    Color32::from_rgb(last[0], last[1], last[2])
}

/// Fast LUT rasterizer: converts column-major dB matrix (`[col * nfreq + bin]`) to an egui GPU `ColorImage`
/// with Triton Brightness/Contrast + Min/Max dB windowing + optional Log-Frequency vertical axis.
/// Runs in <1 ms on cached `f32` tiles — zero FFT recomputation when dragging sliders!
#[allow(clippy::too_many_arguments)]
pub fn render_db_matrix_to_image(
    data_db: &[f32],
    ntime: usize,
    nfreq: usize,
    min_db: f32,
    max_db: f32,
    brightness_db: f32,
    contrast_pct: f32,
    log_freq: bool,
    nyquist_hz: f64,
    colormap: Colormap,
) -> ColorImage {
    let Some(cells) = ntime.checked_mul(nfreq) else {
        return ColorImage::new([1, 1], Color32::BLACK);
    };
    if ntime == 0 || nfreq == 0 || data_db.len() < cells {
        return ColorImage::new([1, 1], Color32::BLACK);
    }

    // Cap texture dimensions cleanly to GPU max-texture-size friendly bounds while staying crisp
    let w = ntime.min(2048);
    let h = nfreq.min(512);
    let lut = colormap.lut();
    let span = (max_db - min_db).max(1.0);
    let contrast = (contrast_pct / 100.0).clamp(0.1, 5.0);

    let mut rgba = vec![0u8; w * h * 4];

    for py in 0..h {
        // py = 0 is top of image (Nyquist), py = h-1 is bottom (DC / 0 Hz).
        // Log mode uses the same log1p frequency mapping as the canvas
        // selection-box transforms, so boxes align with the texture
        // (the draft used log(bin) here and ln(freq) there — misaligned).
        let frac_up = 1.0 - (py as f32 / (h.saturating_sub(1).max(1) as f32)) as f64;
        let bin = if log_freq && nyquist_hz > 1.0 {
            let f_hz = (frac_up * nyquist_hz.ln_1p()).exp_m1();
            ((f_hz / nyquist_hz) * (nfreq - 1) as f64).round() as usize
        } else {
            (frac_up * (nfreq - 1) as f64).round() as usize
        }
        .min(nfreq - 1);
        // Source rows/cols folded into this pixel. Max-pooling (below)
        // keeps narrowband/short events visible when downsampling;
        // nearest-neighbour sampling silently dropped them.
        let bin_span = (nfreq / h).max(1);
        let bin_lo = bin.saturating_sub(bin_span / 2);
        let bin_hi = (bin_lo + bin_span).min(nfreq);

        for px in 0..w {
            let col_lo = (px * ntime) / w;
            let col_hi = (((px + 1) * ntime) / w).max(col_lo + 1).min(ntime);
            let mut raw_db = f32::NEG_INFINITY;
            for col in col_lo..col_hi {
                for b in bin_lo..bin_hi {
                    let v = data_db[col * nfreq + b];
                    if v.is_finite() && v > raw_db {
                        raw_db = v;
                    }
                }
            }
            if !raw_db.is_finite() {
                raw_db = min_db;
            }
            // Apply Triton contrast + brightness offset inside [min_db, max_db]
            let norm = ((raw_db - min_db) / span - 0.5) * contrast + 0.5 + (brightness_db / span);
            let idx = (norm.clamp(0.0, 1.0) * 255.0).round() as usize;
            let c = lut[idx];
            let off = (py * w + px) * 4;
            rgba[off] = c.r();
            rgba[off + 1] = c.g();
            rgba[off + 2] = c.b();
            rgba[off + 3] = 255;
        }
    }

    ColorImage::from_rgba_unmultiplied([w, h], &rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormap_endpoints_and_grayscale() {
        assert_eq!(Colormap::ALL.len(), 7);
        assert_eq!(Colormap::Grayscale.sample(0.0), Color32::BLACK);
        assert_eq!(Colormap::Grayscale.sample(1.0), Color32::WHITE);
        assert_eq!(Colormap::InvGrayscale.sample(0.0), Color32::WHITE);
        assert_eq!(
            Colormap::Viridis.sample(f32::NAN),
            Colormap::Viridis.sample(0.0)
        );
        for cm in Colormap::ALL {
            let lut = cm.lut();
            assert_eq!(lut[0], cm.sample(0.0));
            assert_eq!(lut[255], cm.sample(1.0));
        }
    }

    #[test]
    fn render_max_pools_spike_and_survives_nan() {
        // 4096 cols x 1024 bins downsampled to 2048x512: a single hot
        // cell at an odd column must survive (nearest sampling dropped it).
        let (ntime, nfreq) = (4096usize, 1024usize);
        let mut data = vec![-80.0f32; ntime * nfreq];
        data[3001 * nfreq + 501] = 60.0;
        data[0] = f32::NAN;
        let img = render_db_matrix_to_image(
            &data,
            ntime,
            nfreq,
            -80.0,
            60.0,
            0.0,
            100.0,
            false,
            24_000.0,
            Colormap::Grayscale,
        );
        assert_eq!(img.size, [2048, 512]);
        assert!(img.pixels.contains(&Color32::WHITE));
        // Degenerate shapes never panic.
        let _ = render_db_matrix_to_image(
            &[],
            0,
            0,
            0.0,
            1.0,
            0.0,
            100.0,
            true,
            0.0,
            Colormap::Viridis,
        );
        let _ = render_db_matrix_to_image(
            &[0.0],
            usize::MAX,
            usize::MAX,
            0.0,
            1.0,
            0.0,
            100.0,
            false,
            1.0,
            Colormap::Viridis,
        );
    }
}
