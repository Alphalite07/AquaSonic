use crate::colormap::Colormap;
use aquasonic_cache::PeakBucket;
use aquasonic_dsp::{LtsaResult, SpectrogramResult, WelchResult};
use aquasonic_store::{ReviewStatus, SelectionRecord};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind,
    TextureHandle, Ui,
};

/// Action returned from interactive Spectrogram/LTSA canvases to the main app state.
#[derive(Debug, Clone)]
pub enum CanvasAction {
    None,
    /// User clicked on the LTSA to jump the high-resolution view to `center_sec`.
    JumpToTime(f64),
    /// User dragged a new selection box on the spectrogram.
    NewSelection {
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    },
    /// User scrolled mouse wheel over spectrogram to zoom time window.
    ZoomTime {
        factor: f64,
        anchor_sec: f64,
    },
}

/// Persistent drag state for drawing Raven/Triton selection boxes.
#[derive(Debug, Default, Clone, Copy)]
pub struct SelectionDragState {
    pub active: bool,
    pub start_pos: Pos2,
    pub current_pos: Pos2,
}

/// Draw the Scripps Triton / Raven Expedition Long-Term Spectral Average (LTSA) overview panel.
#[allow(clippy::too_many_arguments)]
pub fn draw_ltsa_canvas(
    ui: &mut Ui,
    height: f32,
    tex: Option<&TextureHandle>,
    ltsa: Option<&LtsaResult>,
    total_duration_sec: f64,
    view_start_sec: f64,
    view_end_sec: f64,
    min_db: f32,
    max_db: f32,
    colormap: Colormap,
    hover_time: &mut Option<f64>,
) -> CanvasAction {
    let mut action = CanvasAction::None;
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(14, 18, 26));

    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 18.0),
        pos2(rect.right() - 48.0, rect.bottom() - 22.0),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return action;
    }

    painter.text(
        pos2(plot.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        "LTSA Overview (Click to jump Spectrogram)",
        FontId::proportional(11.5),
        Color32::from_rgb(180, 210, 240),
    );

    if let (Some(t), Some(data)) = (tex, ltsa) {
        painter.image(
            t.id(),
            plot,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let f_max = data.freqs_hz.last().copied().unwrap_or(1.0);
        draw_y_freq_ticks(&painter, plot, f_max, false);
        draw_x_time_ticks(&painter, plot, 0.0, total_duration_sec.max(1e-3));
        draw_colorbar(&painter, plot, min_db, max_db, colormap);

        // Highlight active Spectrogram viewport bracket inside the LTSA
        if total_duration_sec > 0.0 {
            let x0 = plot.left()
                + ((view_start_sec / total_duration_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let x1 = plot.left()
                + ((view_end_sec / total_duration_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let bracket =
                Rect::from_min_max(pos2(x0, plot.top()), pos2(x1.max(x0 + 3.0), plot.bottom()));
            painter.rect_filled(
                bracket,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(255, 255, 255, 28),
            );
            painter.rect_stroke(
                bracket,
                CornerRadius::ZERO,
                Stroke::new(1.5_f32, Color32::from_rgb(255, 215, 70)),
                StrokeKind::Inside,
            );
        }

        // Click or drag to jump Spectrogram center time
        if let Some(pos) = resp.interact_pointer_pos() {
            if plot.contains(pos) && (resp.clicked() || resp.dragged()) {
                let frac = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                action = CanvasAction::JumpToTime(frac * total_duration_sec);
            }
        }

        // Synchronized cursor & dB readout
        if let Some(pos) = resp.hover_pos() {
            if plot.contains(pos) {
                let fx = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                let fy = (1.0 - (pos.y - plot.top()) / plot.height()).clamp(0.0, 1.0) as f64;
                let t_sec = fx * total_duration_sec;
                let f_hz = fy * f_max;
                *hover_time = Some(t_sec);
                painter.line_segment(
                    [pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 130)),
                );
                let col = ((fx * data.ntime as f64) as usize).min(data.ntime.saturating_sub(1));
                let bin = ((fy * data.nfreq as f64) as usize).min(data.nfreq.saturating_sub(1));
                let db = data
                    .data_db_f32
                    .get(col * data.nfreq + bin)
                    .copied()
                    .unwrap_or(0.0);
                painter.text(
                    pos2(plot.right() - 4.0, rect.top() + 3.0),
                    Align2::RIGHT_TOP,
                    format!("t={:.2}s | f={:.0} Hz | {:.1} dB", t_sec, f_hz, db),
                    FontId::monospace(11.0),
                    Color32::from_rgb(245, 230, 150),
                );
            }
        }
    } else {
        painter.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "Open any audio or .ltsa file (File > Open or Drag & Drop)",
            FontId::proportional(13.0),
            Color32::from_rgb(130, 145, 165),
        );
    }

    painter.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
    action
}

/// Draw the primary interactive Spectrogram (Linear, Mel, or Log-Freq) with selection boxes & playhead.
#[allow(clippy::too_many_arguments)]
pub fn draw_spectrogram_canvas(
    ui: &mut Ui,
    height: f32,
    title: &str,
    tex: Option<&TextureHandle>,
    spec: Option<&SpectrogramResult>,
    view_start_sec: f64,
    view_end_sec: f64,
    nyquist_hz: f64,
    log_freq: bool,
    min_db: f32,
    max_db: f32,
    colormap: Colormap,
    selections: &[SelectionRecord],
    playhead_sec: Option<f64>,
    hover_time: &mut Option<f64>,
    drag: &mut SelectionDragState,
) -> CanvasAction {
    let mut action = CanvasAction::None;
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(12, 16, 23));

    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 18.0),
        pos2(rect.right() - 48.0, rect.bottom() - 22.0),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return action;
    }

    painter.text(
        pos2(plot.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        title,
        FontId::proportional(11.5),
        Color32::from_rgb(180, 215, 245),
    );

    let span_sec = (view_end_sec - view_start_sec).max(1e-6);

    if let Some(t) = tex {
        painter.image(
            t.id(),
            plot,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        draw_y_freq_ticks(&painter, plot, nyquist_hz, log_freq);
        draw_x_time_ticks(&painter, plot, view_start_sec, view_end_sec);
        draw_colorbar(&painter, plot, min_db, max_db, colormap);

        // Overlay saved/detected Selection Boxes
        for sel in selections {
            if sel.end_time_sec < view_start_sec || sel.begin_time_sec > view_end_sec {
                continue;
            }
            let x0 = plot.left()
                + (((sel.begin_time_sec - view_start_sec) / span_sec) as f32).clamp(0.0, 1.0)
                    * plot.width();
            let x1 = plot.left()
                + (((sel.end_time_sec - view_start_sec) / span_sec) as f32).clamp(0.0, 1.0)
                    * plot.width();
            let y_top = freq_to_y(sel.high_freq_hz, nyquist_hz, plot, log_freq);
            let y_bot = freq_to_y(sel.low_freq_hz, nyquist_hz, plot, log_freq);
            let box_rect = Rect::from_min_max(
                pos2(x0, y_top.min(y_bot)),
                pos2(x1.max(x0 + 2.0), y_top.max(y_bot)),
            );

            let col = match sel.review_status {
                ReviewStatus::Confirmed => Color32::from_rgb(70, 230, 130),
                ReviewStatus::Rejected => Color32::from_rgb(235, 80, 80),
                ReviewStatus::Relabeled => Color32::from_rgb(90, 195, 255),
                ReviewStatus::Unreviewed => Color32::from_rgb(255, 200, 60),
            };
            painter.rect_filled(
                box_rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28),
            );
            painter.rect_stroke(
                box_rect,
                CornerRadius::ZERO,
                Stroke::new(1.4_f32, col),
                StrokeKind::Inside,
            );
            painter.text(
                pos2(box_rect.left() + 3.0, box_rect.top() + 2.0),
                Align2::LEFT_TOP,
                &sel.label,
                FontId::proportional(10.0),
                col,
            );
        }

        // Moving Playhead Line
        if let Some(ph) = playhead_sec {
            if ph >= view_start_sec && ph <= view_end_sec {
                let x = plot.left() + ((ph - view_start_sec) / span_sec) as f32 * plot.width();
                painter.line_segment(
                    [pos2(x, plot.top()), pos2(x, plot.bottom())],
                    Stroke::new(2.0_f32, Color32::from_rgb(255, 90, 90)),
                );
            }
        }

        // Scroll-wheel zoom over spectrogram
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 1.0 {
                let anchor = resp
                    .hover_pos()
                    .map(|p| {
                        view_start_sec
                            + (((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64)
                                * span_sec
                    })
                    .unwrap_or(view_start_sec + 0.5 * span_sec);
                let factor = if scroll > 0.0 { 0.8 } else { 1.25 };
                action = CanvasAction::ZoomTime {
                    factor,
                    anchor_sec: anchor,
                };
            }
        }

        // Click-and-Drag Selection Box Creation
        if resp.drag_started() {
            if let Some(p) = resp.interact_pointer_pos() {
                if plot.contains(p) {
                    drag.active = true;
                    drag.start_pos = p;
                    drag.current_pos = p;
                }
            }
        }
        if drag.active && resp.dragged() {
            if let Some(p) = resp.interact_pointer_pos() {
                drag.current_pos = pos2(
                    p.x.clamp(plot.left(), plot.right()),
                    p.y.clamp(plot.top(), plot.bottom()),
                );
            }
        }
        if drag.active {
            let r = Rect::from_two_pos(drag.start_pos, drag.current_pos);
            painter.rect_filled(
                r,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(100, 220, 255, 45),
            );
            painter.rect_stroke(
                r,
                CornerRadius::ZERO,
                Stroke::new(1.5_f32, Color32::from_rgb(100, 220, 255)),
                StrokeKind::Inside,
            );
        }
        if drag.active && resp.drag_stopped() {
            drag.active = false;
            let r = Rect::from_two_pos(drag.start_pos, drag.current_pos);
            if r.width() > 6.0 && r.height() > 6.0 {
                let t0 =
                    view_start_sec + ((r.left() - plot.left()) / plot.width()) as f64 * span_sec;
                let t1 =
                    view_start_sec + ((r.right() - plot.left()) / plot.width()) as f64 * span_sec;
                let f_hi = y_to_freq(r.top(), nyquist_hz, plot, log_freq);
                let f_lo = y_to_freq(r.bottom(), nyquist_hz, plot, log_freq);
                action = CanvasAction::NewSelection {
                    start_sec: t0.min(t1),
                    end_sec: t0.max(t1),
                    low_hz: f_lo.min(f_hi),
                    high_hz: f_lo.max(f_hi),
                };
            }
        }

        // Live Crosshair + Exact dB Readout
        if let Some(pos) = resp.hover_pos() {
            if plot.contains(pos) {
                let fx = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                let t_sec = view_start_sec + fx * span_sec;
                let f_hz = y_to_freq(pos.y, nyquist_hz, plot, log_freq);
                *hover_time = Some(t_sec);
                let cross =
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110));
                painter.line_segment([pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())], cross);
                painter.line_segment([pos2(plot.left(), pos.y), pos2(plot.right(), pos.y)], cross);

                let db_str = if let Some(sp) = spec.filter(|sp| sp.ntime > 0 && sp.nfreq > 0) {
                    let col = ((fx * sp.ntime as f64) as usize).min(sp.ntime - 1);
                    let bin = ((f_hz / nyquist_hz.max(1.0) * (sp.nfreq - 1) as f64).round()
                        as usize)
                        .min(sp.nfreq - 1);
                    let db = sp
                        .psd_db_f32
                        .get(col * sp.nfreq + bin)
                        .copied()
                        .unwrap_or(0.0);
                    format!(" | {:.1} dB", db)
                } else {
                    String::new()
                };
                painter.text(
                    pos2(plot.right() - 4.0, rect.top() + 3.0),
                    Align2::RIGHT_TOP,
                    format!("t={:.3}s | f={:.1} Hz{}", t_sec, f_hz, db_str),
                    FontId::monospace(11.0),
                    Color32::from_rgb(140, 240, 210),
                );
            }
        }
    }

    painter.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
    action
}

/// Draw the low-RAM Waveform Min/Max/RMS Mipmap panel (renders 10+ hour files in <1 ms!).
#[allow(clippy::too_many_arguments)]
pub fn draw_waveform_canvas(
    ui: &mut Ui,
    height: f32,
    buckets: &[PeakBucket],
    view_start_sec: f64,
    view_end_sec: f64,
    playhead_sec: Option<f64>,
    hover_time: Option<f64>,
) {
    let avail = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(avail, height), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(13, 17, 24));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 16.0),
        pos2(rect.right() - 48.0, rect.bottom() - 20.0),
    );
    if plot.width() < 20.0 || plot.height() < 15.0 {
        return;
    }

    painter.text(
        pos2(plot.left() + 4.0, rect.top() + 2.0),
        Align2::LEFT_TOP,
        "Time Series Waveform (Mipmap Min/Max + RMS)",
        FontId::proportional(11.0),
        Color32::from_rgb(165, 200, 235),
    );

    let mid_y = plot.center().y;
    painter.line_segment(
        [pos2(plot.left(), mid_y), pos2(plot.right(), mid_y)],
        Stroke::new(1.0_f32, Color32::from_rgb(40, 52, 68)),
    );

    if !buckets.is_empty() {
        let max_amp = buckets
            .iter()
            .map(|b| b.min.abs().max(b.max.abs()))
            .fold(0.0f32, f32::max)
            .max(1e-9);
        let half_h = plot.height() * 0.46;

        // Y-axis peak amplitude ticks
        painter.text(
            pos2(plot.left() - 4.0, plot.top() + 2.0),
            Align2::RIGHT_TOP,
            format!("+{:.0}", max_amp),
            FontId::monospace(9.5),
            Color32::from_rgb(155, 168, 185),
        );
        painter.text(
            pos2(plot.left() - 4.0, plot.bottom() - 2.0),
            Align2::RIGHT_BOTTOM,
            format!("-{:.0}", max_amp),
            FontId::monospace(9.5),
            Color32::from_rgb(155, 168, 185),
        );

        let n = buckets.len();
        let peak_col = Color32::from_rgb(72, 168, 245);
        let rms_col = Color32::from_rgb(140, 225, 255);

        for (i, b) in buckets.iter().enumerate() {
            let x = plot.left() + (i as f32 / n.max(1) as f32) * plot.width();
            let y_max = mid_y - (b.max / max_amp) * half_h;
            let y_min = mid_y - (b.min / max_amp) * half_h;
            painter.line_segment(
                [pos2(x, y_max), pos2(x, y_min)],
                Stroke::new(1.0_f32, peak_col),
            );

            let rms_h = (b.rms / max_amp) * half_h;
            painter.line_segment(
                [pos2(x, mid_y - rms_h), pos2(x, mid_y + rms_h)],
                Stroke::new(1.0_f32, rms_col),
            );
        }

        draw_x_time_ticks(&painter, plot, view_start_sec, view_end_sec);

        let span = (view_end_sec - view_start_sec).max(1e-6);
        if let Some(ht) = hover_time {
            if ht >= view_start_sec && ht <= view_end_sec {
                let x = plot.left() + ((ht - view_start_sec) / span) as f32 * plot.width();
                painter.line_segment(
                    [pos2(x, plot.top()), pos2(x, plot.bottom())],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
                );
            }
        }
        if let Some(ph) = playhead_sec {
            if ph >= view_start_sec && ph <= view_end_sec {
                let x = plot.left() + ((ph - view_start_sec) / span) as f32 * plot.width();
                painter.line_segment(
                    [pos2(x, plot.top()), pos2(x, plot.bottom())],
                    Stroke::new(2.0_f32, Color32::from_rgb(255, 90, 90)),
                );
            }
        }
    }

    painter.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
}

/// Draw the calibrated Welch Power Spectral Density panel (Triton `plot_spectra.m` parity).
pub fn draw_welch_spectrum_canvas(
    ui: &mut Ui,
    height: f32,
    welch: Option<&WelchResult>,
    unit_label: &str,
) {
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(13, 17, 24));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 18.0),
        pos2(rect.right() - 20.0, rect.bottom() - 22.0),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return;
    }

    painter.text(
        pos2(plot.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        format!("Welch Power Spectrum ({})", unit_label),
        FontId::proportional(11.5),
        Color32::from_rgb(180, 215, 245),
    );

    if let Some(w) = welch {
        let n = w.freqs_hz.len().min(w.psd_db.len());
        if n >= 2 {
            let f_max = w.freqs_hz[n - 1];
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            let mut peak_idx = 0usize;
            for (k, &db) in w.psd_db.iter().take(n).enumerate() {
                if db.is_finite() {
                    if db > y_max {
                        y_max = db;
                        peak_idx = k;
                    }
                    y_min = y_min.min(db);
                }
            }
            if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min) < 1.0 {
                y_min = -100.0;
                y_max = 100.0;
            }
            let pad = (y_max - y_min) * 0.08;
            y_min -= pad;
            y_max += pad;

            // Grid lines + Y dB ticks
            for i in 0..=4 {
                let frac = i as f32 / 4.0;
                let y = plot.bottom() - frac * plot.height();
                let val = y_min + (y_max - y_min) * frac as f64;
                painter.line_segment(
                    [pos2(plot.left(), y), pos2(plot.right(), y)],
                    Stroke::new(0.7_f32, Color32::from_rgb(30, 40, 55)),
                );
                painter.text(
                    pos2(plot.left() - 4.0, y),
                    Align2::RIGHT_CENTER,
                    format!("{:.0}", val),
                    FontId::monospace(9.5),
                    Color32::from_rgb(155, 168, 185),
                );
            }

            // PSD Polyline
            let pts: Vec<Pos2> = w
                .freqs_hz
                .iter()
                .take(n)
                .zip(w.psd_db.iter().take(n))
                .map(|(&f, &db)| {
                    let x = plot.left() + ((f / f_max.max(1.0)) as f32) * plot.width();
                    let y = plot.bottom()
                        - (((db - y_min) / (y_max - y_min)) as f32).clamp(0.0, 1.0) * plot.height();
                    pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(
                pts,
                Stroke::new(1.5_f32, Color32::from_rgb(90, 230, 175)),
            ));

            // Peak frequency indicator
            let pf = w.freqs_hz[peak_idx];
            let pdb = w.psd_db[peak_idx];
            let px = plot.left() + ((pf / f_max.max(1.0)) as f32) * plot.width();
            let py = plot.bottom()
                - (((pdb - y_min) / (y_max - y_min)) as f32).clamp(0.0, 1.0) * plot.height();
            painter.circle_filled(pos2(px, py), 3.5, Color32::from_rgb(255, 210, 70));
            painter.text(
                pos2(plot.right() - 4.0, rect.top() + 3.0),
                Align2::RIGHT_TOP,
                format!(
                    "Peak: {:.1} Hz ({:.1} dB) | {} Welch segs",
                    pf, pdb, w.num_segments
                ),
                FontId::monospace(10.5),
                Color32::from_rgb(255, 220, 110),
            );

            // X Frequency ticks
            for i in 0..=4 {
                let frac = i as f32 / 4.0;
                let x = plot.left() + frac * plot.width();
                let f = f_max * frac as f64;
                painter.text(
                    pos2(x, plot.bottom() + 4.0),
                    Align2::CENTER_TOP,
                    format_freq(f),
                    FontId::monospace(9.5),
                    Color32::from_rgb(155, 168, 185),
                );
            }

            if let Some(pos) = resp.hover_pos() {
                if plot.contains(pos) {
                    let f = ((pos.x - plot.left()) / plot.width()) as f64 * f_max;
                    let k = w.freqs_hz[..n].partition_point(|&v| v < f).min(n - 1);
                    painter.line_segment(
                        [pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())],
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 90)),
                    );
                    painter.text(
                        pos2(pos.x + 6.0, plot.top() + 6.0),
                        Align2::LEFT_TOP,
                        format!("{:.1} Hz: {:.2} dB", w.freqs_hz[k], w.psd_db[k]),
                        FontId::monospace(10.0),
                        Color32::WHITE,
                    );
                }
            }
        }
    }

    painter.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
}

/// Interactive 3D Surface / Waterfall Spectrogram (drag to orbit azimuth & elevation — Bioacoustics-Suite parity!).
#[allow(clippy::too_many_arguments)]
pub fn draw_3d_waterfall_canvas(
    ui: &mut Ui,
    height: f32,
    spec: Option<&SpectrogramResult>,
    min_db: f32,
    max_db: f32,
    colormap: Colormap,
    yaw_rad: &mut f32,
    pitch_rad: &mut f32,
) {
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
    painter.text(
        pos2(rect.left() + 10.0, rect.top() + 8.0),
        Align2::LEFT_TOP,
        "3D Surface Spectrogram (Drag mouse to rotate)",
        FontId::proportional(12.0),
        Color32::from_rgb(185, 220, 250),
    );

    if resp.dragged() {
        let d = resp.drag_delta();
        *yaw_rad += d.x * 0.01;
        *pitch_rad = (*pitch_rad + d.y * 0.01).clamp(0.15, 1.35);
    }

    let Some(sp) = spec else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Open an audio file to inspect the 3D Spectrogram surface",
            FontId::proportional(13.0),
            Color32::from_rgb(130, 145, 165),
        );
        return;
    };

    // Downsample to crisp 64 x 48 3D grid for effortless 120 FPS interactive rotation on all GPUs
    let nx = sp.ntime.min(64);
    let ny = sp.nfreq.min(48);
    if nx < 2
        || ny < 2
        || sp
            .ntime
            .checked_mul(sp.nfreq)
            .is_none_or(|cells| sp.psd_db_f32.len() < cells)
    {
        return;
    }

    let lut = colormap.lut();
    let span = (max_db - min_db).max(1.0);
    let (cy, sy) = (yaw_rad.cos(), yaw_rad.sin());
    let (cp, sp_ang) = (pitch_rad.cos(), pitch_rad.sin());
    let scale = rect.width().min(rect.height()) * 0.42;
    let center = pos2(rect.center().x, rect.center().y + rect.height() * 0.08);

    let project = |gx: f32, gy: f32, gz: f32| -> (Pos2, f32) {
        // Rotate around vertical Z axis (yaw), then tilt (pitch)
        let rx = gx * cy - gy * sy;
        let ry = gx * sy + gy * cy;
        let depth = ry * cp - gz * sp_ang;
        let sy_2d = ry * sp_ang + gz * cp;
        let persp = 2.6 / (2.6 + depth * 0.45);
        (
            pos2(
                center.x + rx * scale * persp,
                center.y - sy_2d * scale * persp,
            ),
            depth,
        )
    };

    // Sample grid vertices
    let mut grid = vec![vec![(Pos2::ZERO, 0.0f32, 0.0f32); ny]; nx];
    for (ix, grid_col) in grid.iter_mut().enumerate() {
        let col = (ix * sp.ntime) / nx;
        let gx = (ix as f32 / (nx - 1) as f32) * 2.0 - 1.0;
        for (iy, cell) in grid_col.iter_mut().enumerate() {
            let bin = (iy * sp.nfreq) / ny;
            let gy = (iy as f32 / (ny - 1) as f32) * 2.0 - 1.0;
            let db = sp.psd_db_f32[col * sp.nfreq + bin];
            let norm = if db.is_finite() {
                ((db - min_db) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let gz = norm * 0.95 - 0.35;
            let (p2, depth) = project(gx, gy, gz);
            *cell = (p2, depth, norm);
        }
    }

    // Painter's algorithm back-to-front quad sorting
    let mut quads: Vec<(f32, [Pos2; 4], Color32)> = Vec::with_capacity((nx - 1) * (ny - 1));
    for ix in 0..(nx - 1) {
        for iy in 0..(ny - 1) {
            let (p00, d00, n00) = grid[ix][iy];
            let (p10, d10, n10) = grid[ix + 1][iy];
            let (p11, d11, n11) = grid[ix + 1][iy + 1];
            let (p01, d01, n01) = grid[ix][iy + 1];
            let avg_d = 0.25 * (d00 + d10 + d11 + d01);
            let avg_n = 0.25 * (n00 + n10 + n11 + n01);
            let c = lut[(avg_n * 255.0).round() as usize];
            quads.push((avg_d, [p00, p10, p11, p01], c));
        }
    }
    quads.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, pts, fill) in quads {
        painter.add(egui::Shape::convex_polygon(
            pts.to_vec(),
            fill,
            Stroke::new(0.4_f32, Color32::from_rgba_unmultiplied(0, 0, 0, 55)),
        ));
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
}

/// Frequency <-> vertical position. Log mode is log1p-scaled so 0 Hz is
/// representable and the mapping matches the texture rasterizer exactly
/// (the draft's ln(freq)/ln(nyquist) disagreed with the texture's
/// log(bin) mapping, misaligning selection boxes in log mode).
fn freq_to_y(freq_hz: f64, nyquist_hz: f64, plot: Rect, log_freq: bool) -> f32 {
    let nyq = nyquist_hz.max(1.0);
    let frac = if log_freq {
        (freq_hz.max(0.0).ln_1p() / nyq.ln_1p()).clamp(0.0, 1.0)
    } else {
        (freq_hz / nyq).clamp(0.0, 1.0)
    };
    plot.bottom() - (frac as f32) * plot.height()
}

fn y_to_freq(y: f32, nyquist_hz: f64, plot: Rect, log_freq: bool) -> f64 {
    let nyq = nyquist_hz.max(1.0);
    let frac = (1.0 - (y - plot.top()) / plot.height()).clamp(0.0, 1.0) as f64;
    if log_freq {
        (frac * nyq.ln_1p()).exp_m1().min(nyq)
    } else {
        frac * nyq
    }
}

fn draw_y_freq_ticks(painter: &egui::Painter, plot: Rect, nyquist_hz: f64, log_freq: bool) {
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let y = plot.bottom() - frac * plot.height();
        let f = y_to_freq(y, nyquist_hz, plot, log_freq);
        painter.text(
            pos2(plot.left() - 4.0, y),
            Align2::RIGHT_CENTER,
            format_freq(f),
            FontId::monospace(9.5),
            Color32::from_rgb(160, 174, 192),
        );
    }
}

fn draw_x_time_ticks(painter: &egui::Painter, plot: Rect, t0: f64, t1: f64) {
    for i in 0..=5 {
        let frac = i as f32 / 5.0;
        let x = plot.left() + frac * plot.width();
        let t = t0 + (t1 - t0) * frac as f64;
        painter.text(
            pos2(x, plot.bottom() + 4.0),
            Align2::CENTER_TOP,
            format!("{:.2}s", t),
            FontId::monospace(9.5),
            Color32::from_rgb(160, 174, 192),
        );
    }
}

fn draw_colorbar(
    painter: &egui::Painter,
    plot: Rect,
    min_db: f32,
    max_db: f32,
    colormap: Colormap,
) {
    let bar_x0 = plot.right() + 6.0;
    let bar_w = 10.0;
    let steps = 32;
    let step_h = plot.height() / steps as f32;
    for s in 0..steps {
        let t = 1.0 - (s as f32 / (steps - 1) as f32);
        let y = plot.top() + s as f32 * step_h;
        painter.rect_filled(
            Rect::from_min_size(pos2(bar_x0, y), vec2(bar_w, step_h + 0.5)),
            CornerRadius::ZERO,
            colormap.sample(t),
        );
    }
    painter.text(
        pos2(bar_x0 + bar_w + 3.0, plot.top()),
        Align2::LEFT_TOP,
        format!("{:.0}", max_db),
        FontId::monospace(9.0),
        Color32::from_rgb(165, 180, 195),
    );
    painter.text(
        pos2(bar_x0 + bar_w + 3.0, plot.bottom()),
        Align2::LEFT_BOTTOM,
        format!("{:.0}", min_db),
        FontId::monospace(9.0),
        Color32::from_rgb(165, 180, 195),
    );
}

fn format_freq(hz: f64) -> String {
    if hz >= 1000.0 {
        format!("{:.1}k", hz / 1000.0)
    } else {
        format!("{:.0}", hz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freq_y_roundtrip_linear_and_log() {
        let plot = Rect::from_min_max(pos2(0.0, 0.0), pos2(800.0, 400.0));
        for log in [false, true] {
            for f in [0.0, 10.0, 100.0, 1_000.0, 12_000.0, 24_000.0] {
                let y = freq_to_y(f, 24_000.0, plot, log);
                let back = y_to_freq(y, 24_000.0, plot, log);
                assert!(
                    (back - f).abs() <= (f * 0.01).max(1.0),
                    "log={log} f={f} back={back}"
                );
            }
            assert_eq!(y_to_freq(plot.bottom(), 24_000.0, plot, log), 0.0);
            assert!((y_to_freq(plot.top(), 24_000.0, plot, log) - 24_000.0).abs() < 1.0);
        }
    }
}
