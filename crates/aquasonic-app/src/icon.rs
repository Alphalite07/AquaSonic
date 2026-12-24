#[cfg(not(target_arch = "wasm32"))]
use egui::IconData;
use egui::{Color32, Pos2, Rect, Stroke, Ui};
use std::f32::consts::PI;

/// Generate a crisp 64x64 RGBA native OS window & taskbar icon matching `assets/logo.svg`.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_app_icon() -> IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];
    let s = size as f32;

    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 + 0.5) / s; // 0..1
            let ny = (y as f32 + 0.5) / s; // 0..1

            // Rounded squircle SDF
            let rx = (nx - 0.5).abs() - 0.30;
            let ry = (ny - 0.5).abs() - 0.30;
            let dist = (rx.max(0.0).hypot(ry.max(0.0)) + rx.max(ry).min(0.0)) - 0.16;

            if dist > 0.015 {
                continue; // Transparent outside rounded corners
            }
            let alpha = ((0.015 - dist) / 0.025).clamp(0.0, 1.0);

            // Base obsidian ocean gradient
            let mut r = 11.0 - 4.0 * ny;
            let mut g = 19.0 + 8.0 * ny;
            let mut b = 34.0 + 12.0 * ny;

            // Rim border highlight
            if dist > -0.025 {
                r = 30.0;
                g = 62.0;
                b = 98.0;
            }

            // Subtle sonar ring
            let ring_d = ((nx - 0.5).hypot(ny - 0.5) - 0.31).abs();
            if ring_d < 0.014 {
                let k = (1.0 - ring_d / 0.014) * 0.24;
                r += (56.0 - r) * k;
                g += (189.0 - g) * k;
                b += (248.0 - b) * k;
            }

            // Primary resonant acoustic wave curve across x in [0.16..0.84]
            if (0.14..=0.86).contains(&nx) {
                let t = (nx - 0.14) / 0.72;
                let env = (PI * t).sin().powf(1.3);
                let wave_y = 0.52 - 0.28 * env * (2.0 * PI * t).sin();
                let d_wave = (ny - wave_y).abs();
                let thickness = 0.052;
                if d_wave < thickness {
                    let k = (1.0 - d_wave / thickness).powf(0.55);
                    // Gradient cyan (#38BDF8) -> teal (#2DD4BF)
                    let wr = 14.0 + (45.0 - 14.0) * t;
                    let wg = 165.0 + (212.0 - 165.0) * t;
                    let wb = 233.0 + (191.0 - 233.0) * t;
                    r = r + (wr - r) * k;
                    g = g + (wg - g) * k;
                    b = b + (wb - b) * k;
                }
            }

            // Crisp glowing sonar pulse dot at crest (~0.32, 0.27)
            let dot_d = (nx - 0.32).hypot(ny - 0.28);
            if dot_d < 0.048 {
                let k = (1.0 - dot_d / 0.048).clamp(0.0, 1.0);
                r += (235.0 - r) * k;
                g += (248.0 - g) * k;
                b += (255.0 - b) * k;
            }

            let idx = (y * size + x) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (alpha * 255.0).round() as u8;
        }
    }

    IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

/// Draw the crisp vector AquaSonic emblem inline inside the Top Studio Toolbar (zero font glyph issues!).
pub fn draw_toolbar_logo(ui: &mut Ui, accent: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(22.0, 22.0), egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, egui::CornerRadius::same(5), Color32::from_rgb(9, 20, 34));
    p.rect_stroke(
        rect,
        egui::CornerRadius::same(5),
        Stroke::new(1.0_f32, Color32::from_rgb(30, 62, 98)),
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink(3.5);
    let pts: Vec<Pos2> = (0..=16)
        .map(|i| {
            let t = i as f32 / 16.0;
            let env = (PI * t).sin();
            let x = inner.left() + t * inner.width();
            let y = inner.center().y - 0.42 * inner.height() * env * (2.0 * PI * t).sin();
            Pos2::new(x, y)
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, accent)));
    let crest = Pos2::new(inner.left() + 0.25 * inner.width(), inner.top() + 0.16 * inner.height());
    let _ = Rect::NOTHING;
    p.circle_filled(crest, 1.8, Color32::from_rgb(224, 242, 254));
}