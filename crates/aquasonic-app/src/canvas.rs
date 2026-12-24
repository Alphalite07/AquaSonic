use crate::colormap::Colormap;
use aquasonic_cache::PeakBucket;
use aquasonic_detect::{ClassifiedClick, FinWhaleIndexResult};
use aquasonic_dsp::{LtsaResult, SoundscapePercentiles, SpectrogramResult, WelchResult};
use aquasonic_store::{ReviewStatus, SelectionRecord};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind,
    TextureHandle, Ui,
};

/// Right-click context menu actions on the spectrogram canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectrogramContextAction {
    PlayWindow,
    ShowIsoMetrics,
    XCorrTemplate,
    ConfirmSelected,
    RejectSelected,
    ExportReproPack,
}

/// Action returned from interactive scientific canvases.
#[derive(Debug, Clone)]
pub enum CanvasAction {
    None,
    JumpToTime(f64),
    NewSelection {
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    },
    ZoomTime {
        factor: f64,
        anchor_sec: f64,
    },
    AdjustDbRange {
        delta_min: f32,
        delta_max: f32,
    },
    ContextAction(SpectrogramContextAction),
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SelectionDragState {
    pub active: bool,
    pub start_pos: Pos2,
    pub current_pos: Pos2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface3dMode {
    ShadedSolid,
    WireframeMesh,
    WaterfallSlices,
}

/// Overview Minimap Scrubber (iZotope RX / Adobe Audition style) for instant gliding across hours of audio.
pub fn draw_minimap_scrubber(
    ui: &mut Ui,
    buckets: &[PeakBucket],
    total_dur: f64,
    view_start: f64,
    view_end: f64,
    playhead: Option<f64>,
) -> Option<f64> {
    let mut jump = None;
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, 34.0), Sense::click_and_drag());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(11, 15, 22));
    let plot = rect.shrink2(vec2(4.0, 3.0));
    let mid_y = plot.center().y;

    if !buckets.is_empty() {
        let max_a = buckets
            .iter()
            .map(|b| b.min.abs().max(b.max.abs()))
            .fold(0.0f32, f32::max)
            .max(1e-9);
        let hh = plot.height() * 0.45;
        let n = buckets.len();
        for (i, b) in buckets.iter().enumerate() {
            let x = plot.left() + (i as f32 / n.max(1) as f32) * plot.width();
            p.line_segment(
                [pos2(x, mid_y - (b.max / max_a) * hh), pos2(x, mid_y - (b.min / max_a) * hh)],
                Stroke::new(1.0_f32, Color32::from_rgb(56, 125, 190)),
            );
        }
    }

    if total_dur > 0.0 {
        let x0 = plot.left() + ((view_start / total_dur) as f32).clamp(0.0, 1.0) * plot.width();
        let x1 = plot.left() + ((view_end / total_dur) as f32).clamp(0.0, 1.0) * plot.width();
        let win_rect = Rect::from_min_max(pos2(x0, plot.top()), pos2(x1.max(x0 + 6.0), plot.bottom()));
        p.rect_filled(win_rect, CornerRadius::same(2), Color32::from_rgba_unmultiplied(56, 189, 248, 48));
        p.rect_stroke(win_rect, CornerRadius::same(2), Stroke::new(1.5_f32, Color32::from_rgb(56, 189, 248)), StrokeKind::Inside);

        if let Some(ph) = playhead {
            let px = plot.left() + ((ph / total_dur) as f32).clamp(0.0, 1.0) * plot.width();
            p.line_segment([pos2(px, plot.top()), pos2(px, plot.bottom())], Stroke::new(1.5_f32, Color32::from_rgb(255, 85, 85)));
        }

        if let Some(pos) = resp.interact_pointer_pos() {
            if resp.clicked() || resp.dragged() {
                let frac = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                jump = Some(frac * total_dur);
            }
        }
    }

    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(44, 58, 82)), StrokeKind::Inside);
    jump
}

/// Scripps Triton / Raven Expedition Long-Term Spectral Average (LTSA) Overview Canvas.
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

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(11, 15, 22));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 18.0),
        pos2(rect.right() - 52.0, rect.bottom() - 22.0),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return action;
    }

    painter.text(
        pos2(plot.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        "LTSA Overview (Click/Drag to jump Spectrogram)",
        FontId::proportional(11.5),
        Color32::from_rgb(175, 210, 245),
    );

    if let (Some(t), Some(data)) = (tex, ltsa) {
        painter.image(t.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        let f_max = data.freqs_hz.last().copied().unwrap_or(1.0);
        draw_y_freq_ticks(&painter, plot, f_max, false);
        draw_x_time_ticks(&painter, plot, 0.0, total_duration_sec.max(1e-3));
        draw_colorbar(&painter, plot, min_db, max_db, colormap);

        if total_duration_sec > 0.0 {
            let x0 = plot.left() + ((view_start_sec / total_duration_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let x1 = plot.left() + ((view_end_sec / total_duration_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let bracket = Rect::from_min_max(pos2(x0, plot.top()), pos2(x1.max(x0 + 3.0), plot.bottom()));
            painter.rect_filled(bracket, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(255, 255, 255, 28));
            painter.rect_stroke(bracket, CornerRadius::ZERO, Stroke::new(1.5_f32, Color32::from_rgb(255, 215, 70)), StrokeKind::Inside);
        }

        if let Some(pos) = resp.interact_pointer_pos() {
            if plot.contains(pos) && (resp.clicked() || resp.dragged()) {
                let frac = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                action = CanvasAction::JumpToTime(frac * total_duration_sec);
            }
        }

        if let Some(pos) = resp.hover_pos() {
            if plot.contains(pos) {
                let fx = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                let fy = (1.0 - (pos.y - plot.top()) / plot.height()).clamp(0.0, 1.0) as f64;
                let t_sec = fx * total_duration_sec;
                let f_hz = fy * f_max;
                *hover_time = Some(t_sec);
                painter.line_segment([pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 130)));
                let col = ((fx * data.ntime as f64) as usize).min(data.ntime.saturating_sub(1));
                let bin = ((fy * data.nfreq as f64) as usize).min(data.nfreq.saturating_sub(1));
                let db = data.data_db_f32.get(col * data.nfreq + bin).copied().unwrap_or(0.0);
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
            "Drop ANY audio file (.wav, .x.wav, .x.flac, .mp3, .flac, .ogg, .aac, .ltsa) onto AquaSonic",
            FontId::proportional(13.0),
            Color32::from_rgb(130, 148, 170),
        );
    }

    painter.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
    action
}

/// Primary High-Resolution Interactive Spectrogram with Interactive Draggable Colorbar, Selection Boxes & Playhead.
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
    show_harmonics: bool,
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

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 18.0),
        pos2(rect.right() - 52.0, rect.bottom() - 22.0),
    );
    let cbar_rect = Rect::from_min_max(
        pos2(plot.right() + 4.0, plot.top()),
        pos2(rect.right() - 4.0, plot.bottom()),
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
        painter.image(t.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        draw_y_freq_ticks(&painter, plot, nyquist_hz, log_freq);
        draw_x_time_ticks(&painter, plot, view_start_sec, view_end_sec);
        draw_colorbar(&painter, plot, min_db, max_db, colormap);

        // Interactive Colorbar drag (drag vertically on colorbar to adjust dB window live!)
        if resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if cbar_rect.contains(pos) {
                    let dy = resp.drag_delta().y * 0.4;
                    action = CanvasAction::AdjustDbRange { delta_min: dy, delta_max: dy };
                }
            }
        }

        for sel in selections {
            if sel.end_time_sec < view_start_sec || sel.begin_time_sec > view_end_sec {
                continue;
            }
            let x0 = plot.left() + (((sel.begin_time_sec - view_start_sec) / span_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let x1 = plot.left() + (((sel.end_time_sec - view_start_sec) / span_sec) as f32).clamp(0.0, 1.0) * plot.width();
            let y_top = freq_to_y(sel.high_freq_hz, nyquist_hz, plot, log_freq);
            let y_bot = freq_to_y(sel.low_freq_hz, nyquist_hz, plot, log_freq);
            let box_rect = Rect::from_min_max(pos2(x0, y_top.min(y_bot)), pos2(x1.max(x0 + 2.0), y_top.max(y_bot)));

            let col = match sel.review_status {
                ReviewStatus::Confirmed => Color32::from_rgb(70, 230, 130),
                ReviewStatus::Rejected => Color32::from_rgb(235, 80, 80),
                ReviewStatus::Relabeled => Color32::from_rgb(90, 195, 255),
                ReviewStatus::Unreviewed => Color32::from_rgb(255, 200, 60),
            };
            painter.rect_filled(box_rect, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28));
            painter.rect_stroke(box_rect, CornerRadius::ZERO, Stroke::new(1.5_f32, col), StrokeKind::Inside);
            painter.text(pos2(box_rect.left() + 3.0, box_rect.top() + 2.0), Align2::LEFT_TOP, &sel.label, FontId::proportional(10.0), col);
        }

        if let Some(ph) = playhead_sec {
            if ph >= view_start_sec && ph <= view_end_sec {
                let x = plot.left() + ((ph - view_start_sec) / span_sec) as f32 * plot.width();
                painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], Stroke::new(2.0_f32, Color32::from_rgb(255, 85, 85)));
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 1.0 {
                let anchor = resp
                    .hover_pos()
                    .map(|p| view_start_sec + (((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64) * span_sec)
                    .unwrap_or(view_start_sec + 0.5 * span_sec);
                action = CanvasAction::ZoomTime {
                    factor: if scroll > 0.0 { 0.8 } else { 1.25 },
                    anchor_sec: anchor,
                };
            }
        }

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
                drag.current_pos = pos2(p.x.clamp(plot.left(), plot.right()), p.y.clamp(plot.top(), plot.bottom()));
            }
        }
        if drag.active {
            let r = Rect::from_two_pos(drag.start_pos, drag.current_pos);
            painter.rect_filled(r, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(56, 189, 248, 45));
            painter.rect_stroke(r, CornerRadius::ZERO, Stroke::new(1.5_f32, Color32::from_rgb(56, 189, 248)), StrokeKind::Inside);

            // Live floating Δt (ms) | Δf (Hz) callout pill while dragging a selection
            let t0 = view_start_sec + ((r.left() - plot.left()) / plot.width()) as f64 * span_sec;
            let t1 = view_start_sec + ((r.right() - plot.left()) / plot.width()) as f64 * span_sec;
            let f_hi = y_to_freq(r.top(), nyquist_hz, plot, log_freq);
            let f_lo = y_to_freq(r.bottom(), nyquist_hz, plot, log_freq);
            let dt_ms = (t1 - t0).abs() * 1000.0;
            let df_hz = (f_hi - f_lo).abs();
            let callout = if dt_ms >= 1000.0 {
                format!("Δt {:.3} s | Δf {:.1} Hz", dt_ms / 1000.0, df_hz)
            } else {
                format!("Δt {:.1} ms | Δf {:.1} Hz", dt_ms, df_hz)
            };
            let galley = painter.layout_no_wrap(
                callout,
                FontId::monospace(10.5),
                Color32::from_rgb(226, 244, 255),
            );
            let pad = vec2(7.0, 3.5);
            let pill_size = galley.size() + pad * 2.0;
            let pill_x = r
                .left()
                .clamp(plot.left() + 4.0, (plot.right() - pill_size.x - 4.0).max(plot.left() + 4.0));
            let pill_y = if r.top() - pill_size.y - 5.0 >= plot.top() + 2.0 {
                r.top() - pill_size.y - 5.0
            } else {
                (r.top() + 5.0).min((plot.bottom() - pill_size.y - 4.0).max(plot.top() + 2.0))
            };
            let pill_rect = Rect::from_min_size(pos2(pill_x, pill_y), pill_size);
            painter.rect_filled(
                pill_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(11, 18, 30, 232),
            );
            painter.rect_stroke(
                pill_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgb(56, 189, 248)),
                StrokeKind::Inside,
            );
            painter.galley(pill_rect.min + pad, galley, Color32::WHITE);
        }
        if drag.active && resp.drag_stopped() {
            drag.active = false;
            let r = Rect::from_two_pos(drag.start_pos, drag.current_pos);
            if r.width() > 6.0 && r.height() > 6.0 {
                let t0 = view_start_sec + ((r.left() - plot.left()) / plot.width()) as f64 * span_sec;
                let t1 = view_start_sec + ((r.right() - plot.left()) / plot.width()) as f64 * span_sec;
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

        if let Some(pos) = resp.hover_pos() {
            if plot.contains(pos) {
                let fx = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
                let t_sec = view_start_sec + fx * span_sec;
                let f_hz = y_to_freq(pos.y, nyquist_hz, plot, log_freq);
                *hover_time = Some(t_sec);
                let cross = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110));
                painter.line_segment([pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())], cross);
                painter.line_segment([pos2(plot.left(), pos.y), pos2(plot.right(), pos.y)], cross);

                // Harmonic Overtone Cursor (2f, 3f, 4f, 5f horizontal dashed guides)
                if show_harmonics && f_hz > 1.0 {
                    let harm_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(250, 204, 21, 165));
                    for k in 2..=5 {
                        let fh = f_hz * k as f64;
                        if fh > nyquist_hz {
                            break;
                        }
                        let yh = freq_to_y(fh, nyquist_hz, plot, log_freq);
                        if yh >= plot.top() + 2.0 && yh <= plot.bottom() - 2.0 {
                            draw_dashed_hline(&painter, plot.left(), plot.right(), yh, 6.0, 5.0, harm_stroke);
                            let lbl = if fh >= 1000.0 {
                                format!("{}f ({:.2} kHz)", k, fh / 1000.0)
                            } else {
                                format!("{}f ({:.0} Hz)", k, fh)
                            };
                            painter.text(
                                pos2(plot.right() - 4.0, yh - 2.0),
                                Align2::RIGHT_BOTTOM,
                                lbl,
                                FontId::monospace(9.5),
                                Color32::from_rgb(253, 224, 71),
                            );
                        }
                    }
                }
                let db_str = if let Some(sp) = spec {
                    let col = ((fx * sp.ntime as f64) as usize).min(sp.ntime.saturating_sub(1));
                    let bin = ((f_hz / nyquist_hz.max(1.0) * (sp.nfreq - 1) as f64).round() as usize)
                        .min(sp.nfreq.saturating_sub(1));
                    format!(" | {:.1} dB", sp.psd_db_f32.get(col * sp.nfreq + bin).copied().unwrap_or(0.0))
                } else {
                    String::new()
                };
                painter.text(
                    pos2(plot.right() - 4.0, rect.top() + 3.0),
                    Align2::RIGHT_TOP,
                    format!("t={:.3}s | f={:.1} Hz{}", t_sec, f_hz, db_str),
                    FontId::monospace(11.0),
                    Color32::from_rgb(125, 245, 210),
                );
            }
        }
    }

    painter.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);

    // Right-click Pro Acoustics Context Menu
    resp.context_menu(|ui| {
        if ui.button("▶ Play Active Window").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::PlayWindow);
            ui.close_menu();
        }
        if ui.button("ISO 18405 Metrics").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::ShowIsoMetrics);
            ui.close_menu();
        }
        if ui.button("Use as XCorr Template").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::XCorrTemplate);
            ui.close_menu();
        }
        ui.separator();
        if ui.button("Confirm Selected (Y)").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::ConfirmSelected);
            ui.close_menu();
        }
        if ui.button("Reject Selected (N)").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::RejectSelected);
            ui.close_menu();
        }
        ui.separator();
        if ui.button("Export Reproducibility Pack (.zip)").clicked() {
            action = CanvasAction::ContextAction(SpectrogramContextAction::ExportReproPack);
            ui.close_menu();
        }
    });

    action
}

fn draw_dashed_hline(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    let step = (dash_len + gap_len).max(2.0);
    let mut x = x0;
    while x < x1 {
        let end = (x + dash_len).min(x1);
        painter.line_segment([pos2(x, y), pos2(end, y)], stroke);
        x += step;
    }
}

/// Time-Series Waveform Mipmap Canvas.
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

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(11, 15, 22));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 58.0, rect.top() + 16.0),
        pos2(rect.right() - 52.0, rect.bottom() - 20.0),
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
    painter.line_segment([pos2(plot.left(), mid_y), pos2(plot.right(), mid_y)], Stroke::new(1.0_f32, Color32::from_rgb(38, 50, 68)));

    if !buckets.is_empty() {
        let max_amp = buckets
            .iter()
            .map(|b| b.min.abs().max(b.max.abs()))
            .fold(0.0f32, f32::max)
            .max(1e-9);
        let half_h = plot.height() * 0.46;

        painter.text(pos2(plot.left() - 4.0, plot.top() + 2.0), Align2::RIGHT_TOP, format!("+{:.0}", max_amp), FontId::monospace(9.5), Color32::from_rgb(155, 168, 185));
        painter.text(pos2(plot.left() - 4.0, plot.bottom() - 2.0), Align2::RIGHT_BOTTOM, format!("-{:.0}", max_amp), FontId::monospace(9.5), Color32::from_rgb(155, 168, 185));

        let n = buckets.len();
        let peak_col = Color32::from_rgb(56, 189, 248);
        let rms_col = Color32::from_rgb(165, 235, 255);
        for (i, b) in buckets.iter().enumerate() {
            let x = plot.left() + (i as f32 / n.max(1) as f32) * plot.width();
            painter.line_segment([pos2(x, mid_y - (b.max / max_amp) * half_h), pos2(x, mid_y - (b.min / max_amp) * half_h)], Stroke::new(1.0_f32, peak_col));
            let rh = (b.rms / max_amp) * half_h;
            painter.line_segment([pos2(x, mid_y - rh), pos2(x, mid_y + rh)], Stroke::new(1.0_f32, rms_col));
        }

        draw_x_time_ticks(&painter, plot, view_start_sec, view_end_sec);
        let span = (view_end_sec - view_start_sec).max(1e-6);
        if let Some(ht) = hover_time {
            if ht >= view_start_sec && ht <= view_end_sec {
                let x = plot.left() + ((ht - view_start_sec) / span) as f32 * plot.width();
                painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110)));
            }
        }
        if let Some(ph) = playhead_sec {
            if ph >= view_start_sec && ph <= view_end_sec {
                let x = plot.left() + ((ph - view_start_sec) / span) as f32 * plot.width();
                painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], Stroke::new(2.0_f32, Color32::from_rgb(255, 85, 85)));
            }
        }
    }

    painter.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
}

/// Calibrated Welch Power Spectral Density Canvas.
pub fn draw_welch_spectrum_canvas(
    ui: &mut Ui,
    height: f32,
    welch: Option<&WelchResult>,
    unit_label: &str,
) {
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(11, 15, 22));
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
        if w.freqs_hz.len() >= 2 {
            let f_max = *w.freqs_hz.last().unwrap();
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            let mut peak_idx = 0usize;
            for (k, &db) in w.psd_db.iter().enumerate() {
                if db.is_finite() {
                    if db > y_max {
                        y_max = db;
                        peak_idx = k;
                    }
                    y_min = y_min.min(db);
                }
            }
            if !y_min.is_finite() || (y_max - y_min) < 1.0 {
                y_min = -100.0;
                y_max = 100.0;
            }
            let pad = (y_max - y_min) * 0.08;
            y_min -= pad;
            y_max += pad;

            for i in 0..=4 {
                let frac = i as f32 / 4.0;
                let y = plot.bottom() - frac * plot.height();
                let val = y_min + (y_max - y_min) * frac as f64;
                painter.line_segment([pos2(plot.left(), y), pos2(plot.right(), y)], Stroke::new(0.7_f32, Color32::from_rgb(28, 38, 54)));
                painter.text(pos2(plot.left() - 4.0, y), Align2::RIGHT_CENTER, format!("{:.0}", val), FontId::monospace(9.5), Color32::from_rgb(155, 168, 185));
            }

            let pts: Vec<Pos2> = w
                .freqs_hz
                .iter()
                .zip(w.psd_db.iter())
                .map(|(&f, &db)| {
                    let x = plot.left() + ((f / f_max.max(1.0)) as f32) * plot.width();
                    let y = plot.bottom() - (((db - y_min) / (y_max - y_min)) as f32).clamp(0.0, 1.0) * plot.height();
                    pos2(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, Color32::from_rgb(45, 212, 191))));

            let pf = w.freqs_hz[peak_idx];
            let pdb = w.psd_db[peak_idx];
            let px = plot.left() + ((pf / f_max.max(1.0)) as f32) * plot.width();
            let py = plot.bottom() - (((pdb - y_min) / (y_max - y_min)) as f32).clamp(0.0, 1.0) * plot.height();
            painter.circle_filled(pos2(px, py), 3.5, Color32::from_rgb(255, 210, 70));
            painter.text(
                pos2(plot.right() - 4.0, rect.top() + 3.0),
                Align2::RIGHT_TOP,
                format!("Peak: {:.1} Hz ({:.1} dB) | {} segs", pf, pdb, w.num_segments),
                FontId::monospace(10.5),
                Color32::from_rgb(255, 220, 110),
            );

            for i in 0..=4 {
                let frac = i as f32 / 4.0;
                painter.text(pos2(plot.left() + frac * plot.width(), plot.bottom() + 4.0), Align2::CENTER_TOP, format_freq(f_max * frac as f64), FontId::monospace(9.5), Color32::from_rgb(155, 168, 185));
            }

            if let Some(pos) = resp.hover_pos() {
                if plot.contains(pos) {
                    let f = ((pos.x - plot.left()) / plot.width()) as f64 * f_max;
                    let k = w.freqs_hz.partition_point(|&v| v < f).min(w.freqs_hz.len() - 1);
                    painter.line_segment([pos2(pos.x, plot.top()), pos2(pos.x, plot.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 90)));
                    painter.text(pos2(pos.x + 6.0, plot.top() + 6.0), Align2::LEFT_TOP, format!("{:.1} Hz: {:.2} dB", w.freqs_hz[k], w.psd_db[k]), FontId::monospace(10.0), Color32::WHITE);
                }
            }
        }
    }

    painter.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
}

/// GLITCH-FREE 3D Spectrogram Surface Engine (v1.0.0 — Pure GPU Indexed Triangle Mesh):
/// • Uses a single `egui::Mesh` of pure un-stroked triangles -> ZERO miter laser spikes mathematically!
/// • Exact camera-quadrant topological back-to-front traversal -> ZERO Z-fighting at any 360° angle!
/// • 3x3 gentle spatial smoothing + per-vertex Gouraud Blinn-Phong lighting -> silky sculptural terrain!
#[allow(clippy::too_many_arguments)]
pub fn draw_3d_waterfall_canvas(
    ui: &mut Ui,
    height: f32,
    spec: Option<&SpectrogramResult>,
    min_db: f32,
    max_db: f32,
    colormap: Colormap,
    mode: Surface3dMode,
    yaw_rad: &mut f32,
    pitch_rad: &mut f32,
    zoom: &mut f32,
    pan_xy: &mut [f32; 2],
) {
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(9, 13, 20));
    painter.text(
        pos2(rect.left() + 12.0, rect.top() + 8.0),
        Align2::LEFT_TOP,
        "3D Surface Spectrogram — Left-Drag: Orbit | Right-Drag: Pan | Scroll: Zoom",
        FontId::proportional(11.5),
        Color32::from_rgb(185, 220, 250),
    );

    if resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        *yaw_rad += d.x * 0.01;
        *pitch_rad = (*pitch_rad + d.y * 0.01).clamp(0.18, 1.32);
    }
    if resp.dragged_by(egui::PointerButton::Secondary) {
        let d = resp.drag_delta();
        pan_xy[0] = (pan_xy[0] + d.x).clamp(-rect.width() * 0.5, rect.width() * 0.5);
        pan_xy[1] = (pan_xy[1] + d.y).clamp(-rect.height() * 0.5, rect.height() * 0.5);
    }
    if resp.hovered() {
        let sc = ui.input(|i| i.smooth_scroll_delta.y);
        if sc.abs() > 0.5 {
            *zoom = (*zoom * if sc > 0.0 { 1.08 } else { 0.92 }).clamp(0.5, 2.5);
        }
    }

    let Some(sp) = spec else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Open an audio file to explore the 3D Spectrogram",
            FontId::proportional(13.0),
            Color32::GRAY,
        );
        return;
    };

    let nx = sp.ntime.min(96);
    let ny = sp.nfreq.min(72);
    if nx < 2 || ny < 2 {
        return;
    }

    let lut = colormap.lut();
    let span = (max_db - min_db).max(1.0);
    let (cy, sy) = (yaw_rad.cos(), yaw_rad.sin());
    let (cp, sp_ang) = (pitch_rad.cos(), pitch_rad.sin());
    let scale = rect.width().min(rect.height()) * 0.39 * (*zoom);
    let center = pos2(
        rect.center().x + pan_xy[0],
        rect.center().y + rect.height() * 0.08 + pan_xy[1],
    );

    let project = |gx: f32, gy: f32, gz: f32| -> Pos2 {
        let rx = gx * cy - gy * sy;
        let ry = gx * sy + gy * cy;
        let depth = ry * cp - gz * sp_ang;
        let sy_2d = ry * sp_ang + gz * cp;
        let persp = (3.6 / (3.6 + depth * 0.28).max(1.5)).clamp(0.55, 1.65);
        pos2(center.x + rx * scale * persp, center.y - sy_2d * scale * persp)
    };

    // 1. Sample normalized heightfield & apply 1 pass of gentle 3x3 smoothing so noisy bins sculpt cleanly
    let mut raw_h = vec![vec![0.0f32; ny]; nx];
    for (ix, row) in raw_h.iter_mut().enumerate().take(nx) {
        let col = (ix * (sp.ntime - 1)) / (nx - 1);
        for (iy, cell) in row.iter_mut().enumerate().take(ny) {
            let bin = (iy * (sp.nfreq - 1)) / (ny - 1);
            let db = sp.psd_db_f32[col * sp.nfreq + bin];
            let norm = if db.is_finite() { ((db - min_db) / span).clamp(0.0, 1.0) } else { 0.0 };
            *cell = norm;
        }
    }
    let mut smooth_h = raw_h.clone();
    for ix in 1..(nx - 1) {
        for iy in 1..(ny - 1) {
            smooth_h[ix][iy] = 0.40 * raw_h[ix][iy]
                + 0.10 * (raw_h[ix - 1][iy] + raw_h[ix + 1][iy] + raw_h[ix][iy - 1] + raw_h[ix][iy + 1])
                + 0.05 * (raw_h[ix - 1][iy - 1] + raw_h[ix + 1][iy - 1] + raw_h[ix - 1][iy + 1] + raw_h[ix + 1][iy + 1]);
        }
    }

    // 2. Draw clean 3D Coordinate Bounding Cage
    let floor_z = -0.35f32;
    let ceil_z = 0.65f32;
    let cage_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 165, 210, 115));
    let c00 = project(-1.0, -1.0, floor_z);
    let c10 = project(1.0, -1.0, floor_z);
    let c11 = project(1.0, 1.0, floor_z);
    let c01 = project(-1.0, 1.0, floor_z);
    painter.line_segment([c00, c10], cage_stroke);
    painter.line_segment([c10, c11], cage_stroke);
    painter.line_segment([c11, c01], cage_stroke);
    painter.line_segment([c01, c00], cage_stroke);
    painter.line_segment([c00, project(-1.0, -1.0, ceil_z)], cage_stroke);

    let t_end = sp.times_sec.last().copied().unwrap_or(1.0);
    let f_max = sp.freqs_hz.last().copied().unwrap_or(1.0);
    painter.text(project(0.0, -1.16, floor_z), Align2::CENTER_CENTER, format!("Time (0 -> {:.2} s)", t_end), FontId::monospace(10.0), Color32::from_rgb(160, 200, 235));
    painter.text(project(-1.18, 0.0, floor_z), Align2::CENTER_CENTER, format!("Freq (0 -> {})", format_freq(f_max)), FontId::monospace(10.0), Color32::from_rgb(160, 200, 235));
    painter.text(project(-1.08, -1.08, ceil_z + 0.06), Align2::CENTER_CENTER, format!("{:.0} dB", max_db), FontId::monospace(10.0), Color32::from_rgb(245, 215, 110));

    // 3. Precompute projected 2D vertex positions + per-vertex Gouraud shaded colors
    let light = [-0.45f32, -0.35, 0.82];
    let mut vpos = vec![vec![Pos2::ZERO; ny]; nx];
    let mut vcol = vec![vec![Color32::BLACK; ny]; nx];

    for ix in 0..nx {
        let gx = (ix as f32 / (nx - 1) as f32) * 2.0 - 1.0;
        let ix_l = ix.saturating_sub(1);
        let ix_r = (ix + 1).min(nx - 1);
        for iy in 0..ny {
            let gy = (iy as f32 / (ny - 1) as f32) * 2.0 - 1.0;
            let iy_d = iy.saturating_sub(1);
            let iy_u = (iy + 1).min(ny - 1);

            let norm = smooth_h[ix][iy];
            let gz = floor_z + norm * (ceil_z - floor_z);
            vpos[ix][iy] = project(gx, gy, gz);

            let dz_dx = (smooth_h[ix_r][iy] - smooth_h[ix_l][iy]) * (nx as f32 * 0.25);
            let dz_dy = (smooth_h[ix][iy_u] - smooth_h[ix][iy_d]) * (ny as f32 * 0.25);
            let len = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0).sqrt();
            let ndl = ((-dz_dx * light[0] - dz_dy * light[1] + light[2]) / len).clamp(0.0, 1.0);
            let shade = 0.62 + 0.44 * ndl;
            let base = lut[(norm * 255.0).round() as usize];
            vcol[ix][iy] = Color32::from_rgb(
                ((base.r() as f32) * shade).min(255.0) as u8,
                ((base.g() as f32) * shade).min(255.0) as u8,
                ((base.b() as f32) * shade).min(255.0) as u8,
            );
        }
    }

    // Exact camera-quadrant topological order (back-to-front, ZERO Z-fighting!)
    let ix_order: Vec<usize> = if sy >= 0.0 { (0..(nx - 1)).rev().collect() } else { (0..(nx - 1)).collect() };
    let iy_order: Vec<usize> = if cy >= 0.0 { (0..(ny - 1)).rev().collect() } else { (0..(ny - 1)).collect() };

    match mode {
        Surface3dMode::ShadedSolid => {
            // SINGLE GPU MESH of pure un-stroked triangles -> ZERO miter laser spikes!
            let mut mesh = egui::Mesh::default();
            mesh.vertices.reserve((nx - 1) * (ny - 1) * 4);
            mesh.indices.reserve((nx - 1) * (ny - 1) * 6);

            for &ix in &ix_order {
                for &iy in &iy_order {
                    let base = mesh.vertices.len() as u32;
                    mesh.colored_vertex(vpos[ix][iy], vcol[ix][iy]);
                    mesh.colored_vertex(vpos[ix + 1][iy], vcol[ix + 1][iy]);
                    mesh.colored_vertex(vpos[ix + 1][iy + 1], vcol[ix + 1][iy + 1]);
                    mesh.colored_vertex(vpos[ix][iy + 1], vcol[ix][iy + 1]);
                    mesh.add_triangle(base, base + 1, base + 2);
                    mesh.add_triangle(base, base + 2, base + 3);
                }
            }
            painter.add(egui::Shape::mesh(mesh));
        }
        Surface3dMode::WireframeMesh => {
            // Pure line segments (zero miter joins!)
            for ix in 0..nx {
                for iy in 0..(ny - 1) {
                    painter.line_segment([vpos[ix][iy], vpos[ix][iy + 1]], Stroke::new(1.0_f32, vcol[ix][iy]));
                }
            }
            for iy in (0..ny).step_by(2) {
                for ix in 0..(nx - 1) {
                    painter.line_segment([vpos[ix][iy], vpos[ix + 1][iy]], Stroke::new(0.8_f32, vcol[ix][iy]));
                }
            }
        }
        Surface3dMode::WaterfallSlices => {
            for &ix in &ix_order {
                for iy in 0..(ny - 1) {
                    painter.line_segment([vpos[ix][iy], vpos[ix][iy + 1]], Stroke::new(1.5_f32, vcol[ix][iy]));
                }
            }
        }
    }

    painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(48, 62, 82)), StrokeKind::Inside);
}

/// Scripps Triton `LabelVis` / `DetEdit` & PAMGuard Click QA Dashboard:
/// Concatenated Click Spectrogram, Mean Click Spectrum (MSP), Waveform Overlay (MSN) & ICI Histogram!
pub fn draw_labelvis_click_qa(ui: &mut Ui, clicks: &[ClassifiedClick], colormap: Colormap) {
    if clicks.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("No classified clicks yet. Run SPICE + PAMGuard Click Classifier (or a Flowchart) to inspect clicks here.");
        });
        return;
    }

    ui.columns(2, |cols| {
        // 1. Top-Left: Concatenated Click Spectrogram (`MSP`)
        cols[0].strong(format!("Concatenated Click Spectra ({} clicks)", clicks.len()));
        let (r_spec, _) = cols[0].allocate_exact_size(vec2(cols[0].available_width(), 200.0), Sense::hover());
        let p = cols[0].painter_at(r_spec);
        p.rect_filled(r_spec, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let plot = r_spec.shrink(12.0);
        let lut = colormap.lut();
        let n_clk = clicks.len().min(300);
        let n_bins = clicks[0].spectrum_db.len().max(1);
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for c in &clicks[..n_clk] {
            for &v in &c.spectrum_db {
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
        let span = (mx - mn).max(1.0);
        let cw = (plot.width() / n_clk as f32).max(1.0);
        let bh = (plot.height() / n_bins as f32).max(1.0);
        for (i, c) in clicks[..n_clk].iter().enumerate() {
            let x = plot.left() + i as f32 * cw;
            for (k, &db) in c.spectrum_db.iter().enumerate() {
                let norm = ((db - mn) / span).clamp(0.0, 1.0);
                let y = plot.bottom() - (k + 1) as f32 * bh;
                p.rect_filled(
                    Rect::from_min_size(pos2(x, y), vec2(cw + 0.5, bh + 0.5)),
                    CornerRadius::ZERO,
                    lut[(norm * 255.0) as usize],
                );
            }
        }
        p.rect_stroke(r_spec, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);

        // 2. Bottom-Left: Mean Click Spectrum (`MSP` mean)
        cols[0].add_space(6.0);
        cols[0].strong("Mean Click Spectrum (MSP) + Sweep Summary");
        let (r_mean, _) = cols[0].allocate_exact_size(vec2(cols[0].available_width(), 160.0), Sense::hover());
        let pm = cols[0].painter_at(r_mean);
        pm.rect_filled(r_mean, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let mp = r_mean.shrink(14.0);
        let mut mean_spec = vec![0.0f32; n_bins];
        for c in clicks {
            for (k, &v) in c.spectrum_db.iter().enumerate().take(n_bins) {
                mean_spec[k] += v / clicks.len() as f32;
            }
        }
        let pts: Vec<Pos2> = mean_spec
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let x = mp.left() + (k as f32 / n_bins.saturating_sub(1).max(1) as f32) * mp.width();
                let y = mp.bottom() - ((v - mn) / span).clamp(0.0, 1.0) * mp.height();
                pos2(x, y)
            })
            .collect();
        pm.add(egui::Shape::line(pts, Stroke::new(1.8_f32, Color32::from_rgb(56, 189, 248))));
        pm.rect_stroke(r_mean, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);

        // 3. Top-Right: ICI (Inter-Click Interval) Histogram
        cols[1].strong("Inter-Click Interval (ICI) Distribution (ms)");
        let (r_ici, _) = cols[1].allocate_exact_size(vec2(cols[1].available_width(), 200.0), Sense::hover());
        let pi = cols[1].painter_at(r_ici);
        pi.rect_filled(r_ici, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let ip = r_ici.shrink2(vec2(18.0, 22.0));
        let icis: Vec<f64> = clicks.iter().filter_map(|c| c.click.ici_ms).filter(|&v| v > 0.0 && v <= 1000.0).collect();
        let nb = 25usize;
        let mut hist = vec![0usize; nb];
        let max_ici = icis.iter().copied().fold(100.0f64, f64::max).min(1000.0);
        for &v in &icis {
            let b = ((v / max_ici) * (nb - 1) as f64).floor() as usize;
            hist[b.min(nb - 1)] += 1;
        }
        let max_cnt = hist.iter().copied().max().unwrap_or(1).max(1);
        let bw = ip.width() / nb as f32;
        for (b, &cnt) in hist.iter().enumerate() {
            let h = (cnt as f32 / max_cnt as f32) * ip.height();
            pi.rect_filled(
                Rect::from_min_max(pos2(ip.left() + b as f32 * bw + 1.0, ip.bottom() - h), pos2(ip.left() + (b + 1) as f32 * bw - 1.0, ip.bottom())),
                CornerRadius::same(2),
                Color32::from_rgb(245, 158, 11),
            );
        }
        pi.text(pos2(ip.left(), ip.bottom() + 4.0), Align2::LEFT_TOP, "0 ms", FontId::monospace(9.5), Color32::GRAY);
        pi.text(pos2(ip.right(), ip.bottom() + 4.0), Align2::RIGHT_TOP, format!("{:.0} ms ({} ICIs)", max_ici, icis.len()), FontId::monospace(9.5), Color32::GRAY);
        pi.rect_stroke(r_ici, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);

        // 4. Bottom-Right: Overlaid Click Waveforms (`MSN`)
        cols[1].add_space(6.0);
        cols[1].strong("Aligned Click Waveform Stack (MSN)");
        let (r_wv, _) = cols[1].allocate_exact_size(vec2(cols[1].available_width(), 160.0), Sense::hover());
        let pw = cols[1].painter_at(r_wv);
        pw.rect_filled(r_wv, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let wp = r_wv.shrink(12.0);
        let mid_y = wp.center().y;
        let hh = wp.height() * 0.44;
        for c in clicks.iter().take(25) {
            let n = c.waveform_snippet.len().max(2);
            let pts: Vec<Pos2> = c
                .waveform_snippet
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    pos2(
                        wp.left() + (i as f32 / (n - 1) as f32) * wp.width(),
                        mid_y - v.clamp(-1.0, 1.0) * hh,
                    )
                })
                .collect();
            pw.add(egui::Shape::line(pts, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(45, 212, 191, 90))));
        }
        pw.rect_stroke(r_wv, CornerRadius::same(4), Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
    });
}

/// PAMGuard Bearing-Time (BT) Display (`0°–180°` vs. Time).
pub fn draw_bearing_time_canvas(
    ui: &mut Ui,
    height: f32,
    bearings: &[(f64, f64, String)],
    total_dur: f64,
) -> Option<f64> {
    let mut jump = None;
    let avail = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(avail, height), Sense::click());
    let p = ui.painter_at(rect);

    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
    let plot = Rect::from_min_max(
        pos2(rect.left() + 54.0, rect.top() + 20.0),
        pos2(rect.right() - 18.0, rect.bottom() - 22.0),
    );
    p.text(pos2(plot.left() + 4.0, rect.top() + 4.0), Align2::LEFT_TOP, format!("PAMGuard Bearing-Time (BT) Display ({} localizations)", bearings.len()), FontId::proportional(11.5), Color32::from_rgb(45, 212, 191));

    // 0°, 45°, 90° (Broadside), 135°, 180° gridlines
    for &deg in &[0.0f32, 45.0, 90.0, 135.0, 180.0] {
        let y = plot.bottom() - (deg / 180.0) * plot.height();
        let st = if (deg - 90.0).abs() < 1.0 {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(45, 212, 191, 100))
        } else {
            Stroke::new(0.7_f32, Color32::from_rgb(30, 42, 58))
        };
        p.line_segment([pos2(plot.left(), y), pos2(plot.right(), y)], st);
        p.text(pos2(plot.left() - 4.0, y), Align2::RIGHT_CENTER, format!("{:.0}°", deg), FontId::monospace(9.5), Color32::GRAY);
    }

    if bearings.is_empty() {
        p.text(plot.center(), Align2::CENTER_CENTER, "Load a stereo/multi-channel recording & run TDOA Bearing or PAMGuard Flowchart", FontId::proportional(12.0), Color32::GRAY);
    } else {
        let dur = total_dur.max(bearings.iter().map(|b| b.0).fold(1.0f64, f64::max));
        let click_pos = if resp.clicked() { resp.interact_pointer_pos() } else { None };
        for (t, deg, _lbl) in bearings {
            let x = plot.left() + ((*t / dur) as f32).clamp(0.0, 1.0) * plot.width();
            let y = plot.bottom() - ((*deg as f32) / 180.0).clamp(0.0, 1.0) * plot.height();
            let pt = pos2(x, y);
            p.circle_filled(pt, 4.0, Color32::from_rgb(245, 190, 65));
            if let Some(cp) = click_pos {
                if cp.distance(pt) < 8.0 {
                    jump = Some(*t);
                }
            }
        }
        draw_x_time_ticks(&p, plot, 0.0, dur);
    }
    p.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
    jump
}

/// Triton `Soundscape-Metrics` Empirical Percentiles (L5/L10/L50/L90/L95) & `FinWhaleIndex` Plot.
pub fn draw_soundscape_and_finwhale_canvas(
    ui: &mut Ui,
    pct: Option<&SoundscapePercentiles>,
    fin: Option<&FinWhaleIndexResult>,
) {
    ui.columns(2, |cols| {
        cols[0].strong("Triton Soundscape-Metrics Percentiles (L5 / L10 / L50 / L90 / L95)");
        let (r1, _) = cols[0].allocate_exact_size(vec2(cols[0].available_width(), 240.0), Sense::hover());
        let p = cols[0].painter_at(r1);
        p.rect_filled(r1, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let plot = Rect::from_min_max(pos2(r1.left() + 48.0, r1.top() + 20.0), pos2(r1.right() - 12.0, r1.bottom() - 22.0));

        if let Some(s) = pct {
            if s.freqs_hz.len() >= 2 {
                let f_max = *s.freqs_hz.last().unwrap();
                let y_min = s.l95_db.iter().copied().fold(f64::INFINITY, f64::min) - 5.0;
                let y_max = s.l05_db.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 5.0;
                let span = (y_max - y_min).max(1.0);
                let draw_curve = |vals: &[f64], col: Color32, w: f32| {
                    let pts: Vec<Pos2> = s.freqs_hz.iter().zip(vals).map(|(&f, &db)| {
                        pos2(
                            plot.left() + (f / f_max.max(1.0)) as f32 * plot.width(),
                            plot.bottom() - ((db - y_min) / span).clamp(0.0, 1.0) as f32 * plot.height(),
                        )
                    }).collect();
                    p.add(egui::Shape::line(pts, Stroke::new(w, col)));
                };
                draw_curve(&s.l05_db, Color32::from_rgb(239, 68, 68), 1.4);
                draw_curve(&s.l10_db, Color32::from_rgb(245, 158, 11), 1.2);
                draw_curve(&s.l50_db, Color32::from_rgb(56, 189, 248), 2.0);
                draw_curve(&s.l90_db, Color32::from_rgb(34, 197, 94), 1.2);
                draw_curve(&s.l95_db, Color32::from_rgb(99, 102, 241), 1.2);
                p.text(pos2(plot.left() + 4.0, r1.top() + 3.0), Align2::LEFT_TOP, "Red=L5 | Amber=L10 | Cyan=L50 | Green=L90 | Indigo=L95", FontId::monospace(9.5), Color32::LIGHT_GRAY);
            }
        } else {
            p.text(plot.center(), Align2::CENTER_CENTER, "Click 'Compute Soundscape Percentiles' above", FontId::proportional(12.0), Color32::GRAY);
        }
        p.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);

        cols[1].strong("Triton 20 Hz Fin Whale Acoustic Index (dB over Flanking Bands)");
        let (r2, _) = cols[1].allocate_exact_size(vec2(cols[1].available_width(), 240.0), Sense::hover());
        let p2 = cols[1].painter_at(r2);
        p2.rect_filled(r2, CornerRadius::same(4), Color32::from_rgb(10, 14, 21));
        let plot2 = Rect::from_min_max(pos2(r2.left() + 48.0, r2.top() + 20.0), pos2(r2.right() - 12.0, r2.bottom() - 22.0));

        if let Some(fw) = fin {
            if fw.times_sec.len() >= 2 {
                let t_max = *fw.times_sec.last().unwrap();
                let y_min = fw.index_db.iter().copied().fold(-5.0f64, f64::min);
                let y_max = fw.index_db.iter().copied().fold(8.0f64, f64::max);
                let span = (y_max - y_min).max(1.0);
                let pts: Vec<Pos2> = fw.times_sec.iter().zip(&fw.index_db).map(|(&t, &v)| {
                    pos2(
                        plot2.left() + (t / t_max.max(1.0)) as f32 * plot2.width(),
                        plot2.bottom() - ((v - y_min) / span).clamp(0.0, 1.0) as f32 * plot2.height(),
                    )
                }).collect();
                p2.add(egui::Shape::line(pts, Stroke::new(1.8_f32, Color32::from_rgb(45, 212, 191))));
                p2.text(pos2(plot2.left() + 4.0, r2.top() + 3.0), Align2::LEFT_TOP, format!("{} Fin Whale Bouts Detected", fw.bouts.len()), FontId::monospace(10.0), Color32::from_rgb(45, 212, 191));
            }
        } else {
            p2.text(plot2.center(), Align2::CENTER_CENTER, "Click 'Run FinWhale 20Hz Index' above", FontId::proportional(12.0), Color32::GRAY);
        }
        p2.rect_stroke(plot2, CornerRadius::ZERO, Stroke::new(1.0_f32, Color32::from_rgb(50, 64, 84)), StrokeKind::Inside);
    });
}

/// Real-Time Live Input VU / Peak dBFS Meter Bar.
pub fn draw_live_vu_meter(ui: &mut Ui, peak_dbfs: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width().min(360.0), 18.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(15, 20, 28));
    let frac = ((peak_dbfs + 60.0) / 60.0).clamp(0.0, 1.0);
    let col = if peak_dbfs > -3.0 {
        Color32::from_rgb(239, 68, 68)
    } else if peak_dbfs > -12.0 {
        Color32::from_rgb(245, 158, 11)
    } else {
        Color32::from_rgb(34, 197, 94)
    };
    p.rect_filled(
        Rect::from_min_size(rect.min, vec2(rect.width() * frac, rect.height())),
        CornerRadius::same(3),
        col,
    );
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        format!("{:.1} dBFS", peak_dbfs),
        FontId::monospace(10.5),
        Color32::WHITE,
    );
}

fn freq_to_y(freq_hz: f64, nyquist_hz: f64, plot: Rect, log_freq: bool) -> f32 {
    let frac = if log_freq {
        (freq_hz.max(1.0).ln() / nyquist_hz.max(2.0).ln()).clamp(0.0, 1.0)
    } else {
        (freq_hz / nyquist_hz.max(1.0)).clamp(0.0, 1.0)
    };
    plot.bottom() - (frac as f32) * plot.height()
}

fn y_to_freq(y: f32, nyquist_hz: f64, plot: Rect, log_freq: bool) -> f64 {
    let frac = (1.0 - (y - plot.top()) / plot.height()).clamp(0.0, 1.0) as f64;
    if log_freq {
        (frac * nyquist_hz.max(2.0).ln()).exp().min(nyquist_hz)
    } else {
        frac * nyquist_hz
    }
}

fn draw_y_freq_ticks(painter: &egui::Painter, plot: Rect, nyquist_hz: f64, log_freq: bool) {
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let y = plot.bottom() - frac * plot.height();
        painter.text(pos2(plot.left() - 4.0, y), Align2::RIGHT_CENTER, format_freq(y_to_freq(y, nyquist_hz, plot, log_freq)), FontId::monospace(9.5), Color32::from_rgb(160, 174, 192));
    }
}

fn draw_x_time_ticks(painter: &egui::Painter, plot: Rect, t0: f64, t1: f64) {
    for i in 0..=5 {
        let frac = i as f32 / 5.0;
        let x = plot.left() + frac * plot.width();
        painter.text(pos2(x, plot.bottom() + 4.0), Align2::CENTER_TOP, format!("{:.2}s", t0 + (t1 - t0) * frac as f64), FontId::monospace(9.5), Color32::from_rgb(160, 174, 192));
    }
}

fn draw_colorbar(painter: &egui::Painter, plot: Rect, min_db: f32, max_db: f32, colormap: Colormap) {
    let x0 = plot.right() + 7.0;
    let w = 11.0;
    let steps = 32;
    let sh = plot.height() / steps as f32;
    for s in 0..steps {
        let t = 1.0 - (s as f32 / (steps - 1) as f32);
        painter.rect_filled(Rect::from_min_size(pos2(x0, plot.top() + s as f32 * sh), vec2(w, sh + 0.5)), CornerRadius::ZERO, colormap.sample(t));
    }
    painter.text(pos2(x0 + w + 3.0, plot.top()), Align2::LEFT_TOP, format!("{:.0}", max_db), FontId::monospace(9.0), Color32::from_rgb(170, 185, 200));
    painter.text(pos2(x0 + w + 3.0, plot.bottom()), Align2::LEFT_BOTTOM, format!("{:.0}", min_db), FontId::monospace(9.0), Color32::from_rgb(170, 185, 200));
}

fn format_freq(hz: f64) -> String {
    if hz >= 1000.0 { format!("{:.1}k", hz / 1000.0) } else { format!("{:.0}", hz) }
}