use crate::error::{StoreError, StoreResult};
use aquasonic_dsp::SpectrogramResult;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub enum ImageSetColormap {
    Viridis,
    Inferno,
    Grayscale,
}

/// Pure-Rust PNG Spectrogram Exporter (Scripps Triton `ImageSet` Remora parity — zero C libraries!).
pub fn export_spectrogram_png(
    spec: &SpectrogramResult,
    min_db: f32,
    max_db: f32,
    cmap: ImageSetColormap,
    path: &Path,
) -> StoreResult<()> {
    let w = spec.ntime.clamp(1, 2048);
    let h = spec.nfreq.clamp(1, 1024);
    let span = (max_db - min_db).max(1.0);
    let mut rgba = vec![0u8; w * h * 4];

    for py in 0..h {
        let bin = (((h - 1 - py) as f64 / (h.saturating_sub(1).max(1) as f64))
            * (spec.nfreq.saturating_sub(1) as f64))
            .round() as usize;
        for px in 0..w {
            let col = ((px as f64 / w as f64) * spec.ntime as f64)
                .floor()
                .min(spec.ntime.saturating_sub(1) as f64) as usize;
            let db = spec.psd_db_f32[col * spec.nfreq + bin];
            let t = ((db - min_db) / span).clamp(0.0, 1.0);
            let [r, g, b] = sample_rgb(cmap, t);
            let off = (py * w + px) * 4;
            rgba[off] = r;
            rgba[off + 1] = g;
            rgba[off + 2] = b;
            rgba[off + 3] = 255;
        }
    }

    let file = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| StoreError::ImportParse {
        path: path.to_path_buf(),
        line: 0,
        reason: e.to_string(),
    })?;
    writer.write_image_data(&rgba).map_err(|e| StoreError::ImportParse {
        path: path.to_path_buf(),
        line: 0,
        reason: e.to_string(),
    })?;
    Ok(())
}

fn sample_rgb(cmap: ImageSetColormap, t: f32) -> [u8; 3] {
    match cmap {
        ImageSetColormap::Grayscale => {
            let v = (t * 255.0).round() as u8;
            [v, v, v]
        }
        ImageSetColormap::Viridis => lerp_rgb(
            t,
            &[(0.0, [68, 1, 84]), (0.33, [59, 82, 139]), (0.66, [33, 145, 140]), (1.0, [253, 231, 37])],
        ),
        ImageSetColormap::Inferno => lerp_rgb(
            t,
            &[(0.0, [0, 0, 4]), (0.33, [120, 28, 109]), (0.66, [237, 105, 37]), (1.0, [252, 255, 164])],
        ),
    }
}

fn lerp_rgb(t: f32, stops: &[(f32, [u8; 3])]) -> [u8; 3] {
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let f = ((t - w[0].0) / (w[1].0 - w[0].0).max(1e-6)).clamp(0.0, 1.0);
            return [
                (w[0].1[0] as f32 + (w[1].1[0] as f32 - w[0].1[0] as f32) * f) as u8,
                (w[0].1[1] as f32 + (w[1].1[1] as f32 - w[0].1[1] as f32) * f) as u8,
                (w[0].1[2] as f32 + (w[1].1[2] as f32 - w[0].1[2] as f32) * f) as u8,
            ];
        }
    }
    stops.last().map(|s| s.1).unwrap_or([0, 0, 0])
}