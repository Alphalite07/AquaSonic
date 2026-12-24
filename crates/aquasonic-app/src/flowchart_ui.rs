use aquasonic_ai::{
    FlowExecutionResult, FlowGraph, FlowNodeKind, ModelManifest, NodeRunReport, OnnxSession,
};
use aquasonic_cache::PagedAudioEngine;
use aquasonic_core::{DiagnosticLog, Subsystem};
use aquasonic_detect::PamGuardClickPreset;
use egui::epaint::CubicBezierShape;
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui,
};
use std::collections::HashMap;

/// Interactive Drag-and-Drop PAMGuard-Style Visual Model & DSP Flowchart Studio!
pub struct FlowchartStudioState {
    pub graph: FlowGraph,
    pub selected_node: Option<usize>,
    pub dragging_node: Option<usize>,
    pub wiring_from_node: Option<usize>,
    pub last_reports: HashMap<usize, NodeRunReport>,
    pub pan_offset: [f32; 2],
    pub zoom: f32,
    pub needs_fit_view: bool,
}

impl Default for FlowchartStudioState {
    fn default() -> Self {
        Self {
            graph: FlowGraph::preset_marine_pam(),
            selected_node: None,
            dragging_node: None,
            wiring_from_node: None,
            last_reports: HashMap::new(),
            pan_offset: [20.0, 20.0],
            zoom: 0.90,
            needs_fit_view: true,
        }
    }
}

impl FlowchartStudioState {
    /// Fit all flowchart nodes cleanly inside `canvas_size` with comfortable padding.
    pub fn fit_to_view(&mut self, canvas_size: egui::Vec2) {
        if self.graph.nodes.is_empty() || canvas_size.x < 100.0 || canvas_size.y < 100.0 {
            return;
        }
        let node_w = 172.0f32;
        let node_h = 68.0f32;
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for n in &self.graph.nodes {
            min_x = min_x.min(n.pos[0]);
            min_y = min_y.min(n.pos[1]);
            max_x = max_x.max(n.pos[0] + node_w);
            max_y = max_y.max(n.pos[1] + node_h);
        }

        let pad = 42.0f32;
        let graph_w = (max_x - min_x).max(100.0);
        let graph_h = (max_y - min_y).max(100.0);
        let zx = (canvas_size.x - 2.0 * pad) / graph_w;
        let zy = (canvas_size.y - 2.0 * pad) / graph_h;
        self.zoom = zx.min(zy).clamp(0.45, 1.25);

        // Center the fitted graph inside the canvas
        let scaled_w = graph_w * self.zoom;
        let scaled_h = graph_h * self.zoom;
        self.pan_offset[0] = (canvas_size.x - scaled_w) * 0.5 - min_x * self.zoom;
        self.pan_offset[1] = (canvas_size.y - scaled_h) * 0.5 - min_y * self.zoom;
        self.needs_fit_view = false;
    }

    pub fn render(
        &mut self,
        ui: &mut Ui,
        pager: Option<&PagedAudioEngine>,
        active_channel: usize,
        view_window_sec: (f64, f64),
        loaded_onnx: Option<(&OnnxSession, &ModelManifest)>,
        log: &DiagnosticLog,
    ) -> Option<FlowExecutionResult> {
        let (view_start_sec, view_span_sec) = view_window_sec;
        let mut run_result = None;

        // Top Flowchart Toolbar
        ui.horizontal_wrapped(|ui| {
            ui.strong("Visual Model Flowchart");
            ui.separator();

            let run_btn = ui
                .add_enabled(
                    pager.is_some(),
                    egui::Button::new("▶ Run Flowchart"),
                )
                .on_disabled_hover_text("Open an audio file first (Open button or Drag & Drop) to run this flowchart.");

            if run_btn.clicked() {
                if let Some(pg) = pager {
                    let sr = pg.source.meta.sample_rate as f64;
                    let s0 = (view_start_sec * sr).round() as u64;
                    let count = ((view_span_sec * sr).round() as usize).clamp(1024, 4_000_000);
                    let ch0 = pg.read_cached_window(active_channel, s0, count);
                    let ch1 = if pg.source.meta.num_channels >= 2 {
                        let second = if active_channel == 0 { 1 } else { 0 };
                        pg.read_cached_window(second, s0, count).ok()
                    } else {
                        None
                    };
                    match ch0 {
                        Ok(samples0) => {
                            match self.graph.execute(&samples0, ch1.as_deref(), sr, loaded_onnx) {
                                Ok(mut res) => {
                                    for d in &mut res.detections {
                                        d.start_sec += view_start_sec;
                                        d.end_sec += view_start_sec;
                                    }
                                    for c in &mut res.classified_clicks {
                                        c.click.peak_time_sec += view_start_sec;
                                        c.click.event.start_sec += view_start_sec;
                                        c.click.event.end_sec += view_start_sec;
                                    }
                                    for b in &mut res.bearings_time_deg {
                                        b.0 += view_start_sec;
                                    }
                                    self.last_reports.clear();
                                    for rep in &res.node_reports {
                                        self.last_reports.insert(rep.node_id, rep.clone());
                                    }
                                    log.info(
                                        Subsystem::Ai,
                                        format!(
                                            "Flowchart '{}' finished: {} detections, {} classified clicks, {} bearings.",
                                            self.graph.name,
                                            res.detections.len(),
                                            res.classified_clicks.len(),
                                            res.bearings_time_deg.len()
                                        ),
                                    );
                                    run_result = Some(res);
                                }
                                Err(e) => log.error(Subsystem::Ai, None, None, format!("Flowchart error: {}", e), None),
                            }
                        }
                        Err(e) => log.error(Subsystem::Io, None, None, e.to_string(), None),
                    }
                }
            }

            ui.separator();
            ui.menu_button("Load Preset", |ui| {
                if ui.button("Marine PAM All-in-One").clicked() {
                    self.graph = FlowGraph::preset_marine_pam();
                    self.last_reports.clear();
                    self.needs_fit_view = true;
                    ui.close_menu();
                }
                if ui.button("Beaked Whale Sweep + Bearing").clicked() {
                    self.graph = FlowGraph::preset_beaked_whale_bearing();
                    self.last_reports.clear();
                    self.needs_fit_view = true;
                    ui.close_menu();
                }
                if ui.button("Hybrid BLED + BirdNET/ONNX").clicked() {
                    self.graph = FlowGraph::preset_hybrid_ai();
                    self.last_reports.clear();
                    self.needs_fit_view = true;
                    ui.close_menu();
                }
            });

            ui.menu_button("+ Add Node", |ui| {
                let px = 160.0 + (self.graph.nodes.len() as f32 * 30.0) % 420.0;
                let py = 90.0 + (self.graph.nodes.len() as f32 * 36.0) % 240.0;
                if ui.button("Decimator").clicked() {
                    self.graph.add_node("Decimate 2x", FlowNodeKind::Decimator { factor: 2 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Bandpass Filter (SOS)").clicked() {
                    self.graph.add_node("Bandpass", FlowNodeKind::BandpassFilter { low_hz: 100.0, high_hz: 8000.0, order: 4 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Spectrogram (STFT)").clicked() {
                    self.graph.add_node("STFT 1024", FlowNodeKind::Spectrogram { nfft: 1024, overlap_pct: 50.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("LTSA Builder").clicked() {
                    self.graph.add_node("LTSA 5s", FlowNodeKind::LtsaBuilder { tave_sec: 5.0, nfft: 1024 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("BLED Detector").clicked() {
                    self.graph.add_node("BLED", FlowNodeKind::BledDetector { low_hz: 500.0, high_hz: 4000.0, snr_db: 7.0, label: "BLED".into() }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("SPICE Clicks").clicked() {
                    self.graph.add_node("SPICE Clicks", FlowNodeKind::SpiceClick { low_hz: 10_000.0, high_hz: 90_000.0, mad_mult: 12.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("PAMGuard Click Classifier").clicked() {
                    self.graph.add_node("PAMGuard Classifier", FlowNodeKind::PamGuardClickClassifier { preset: PamGuardClickPreset::BeakedWhaleSweep, run_cti: true }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("PAMGuard Whistle & Moan").clicked() {
                    self.graph.add_node("Whistle & Moan", FlowNodeKind::WhistleMoan { low_hz: 1500.0, high_hz: 12_000.0, snr_db: 8.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("PAMGuard GPL Whale").clicked() {
                    self.graph.add_node("GPL Whale", FlowNodeKind::GplDetector { low_hz: 20.0, high_hz: 500.0, nu: 2.0, thresh_mult: 6.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Triton Airgun").clicked() {
                    self.graph.add_node("Airgun", FlowNodeKind::AirgunDetector { low_hz: 10.0, high_hz: 500.0, mad_mult: 6.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Triton FinWhale 20Hz").clicked() {
                    self.graph.add_node("FinWhale 20Hz", FlowNodeKind::FinWhaleIndex { threshold_db: 2.5 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Triton Ship LTSA").clicked() {
                    self.graph.add_node("Ship Detector", FlowNodeKind::ShipDetector { snr_db: 5.0, min_dur_sec: 10.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("AI / BirdNET ONNX").clicked() {
                    self.graph.add_node("ONNX AI", FlowNodeKind::OnnxModel { min_confidence: 0.25 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Stereo TDOA Bearing").clicked() {
                    self.graph.add_node("TDOA Bearing", FlowNodeKind::TdoaBearing { hydrophone_spacing_m: 1.5, sound_speed_mps: 1500.0 }, [px, py]);
                    ui.close_menu();
                }
                if ui.button("Selection Sink").clicked() {
                    self.graph.add_node("Selection Sink", FlowNodeKind::SelectionSink, [px, py]);
                    ui.close_menu();
                }
            });

            if ui.button("Fit View").clicked() {
                self.needs_fit_view = true;
            }
            if ui.button("-").clicked() {
                self.zoom = (self.zoom * 0.85).clamp(0.4, 2.0);
            }
            ui.monospace(format!("{:.0}%", self.zoom * 100.0));
            if ui.button("+").clicked() {
                self.zoom = (self.zoom * 1.15).clamp(0.4, 2.0);
            }

            ui.separator();
            if ui.button("Save .aqflow").clicked() {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(p) = rfd::FileDialog::new().set_file_name("pipeline.aqflow.json").save_file() {
                    if let Err(e) = self.graph.save_json(&p) {
                        log.error(Subsystem::Ai, Some(p), None, e.to_string(), None);
                    }
                }
                #[cfg(target_arch = "wasm32")]
                if let Ok(json_str) = serde_json::to_string_pretty(&self.graph) {
                    crate::web_bridge::trigger_browser_download(
                        "pipeline.aqflow.json",
                        "application/json",
                        json_str.as_bytes(),
                    );
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if ui.button("Load .aqflow").clicked() {
                if let Some(p) = rfd::FileDialog::new().pick_file() {
                    match FlowGraph::load_json(&p) {
                        Ok(g) => {
                            self.graph = g;
                            self.last_reports.clear();
                            self.needs_fit_view = true;
                        }
                        Err(e) => log.error(Subsystem::Ai, Some(p), None, e.to_string(), None),
                    }
                }
            }

            if self.wiring_from_node.is_some() {
                ui.label(RichText::new("Wiring: Click any target node's LEFT white port (Esc to cancel)").color(Color32::YELLOW));
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.wiring_from_node = None;
                }
            }
        });
        ui.separator();

        // Split: Left Interactive Node Graph Canvas | Right Selected Node Inspector
        let total_w = ui.available_width();
        let canvas_h = ui.available_height().max(300.0);
        let inspector_w = 240.0f32;
        let canvas_w = (total_w - inspector_w - 12.0).max(280.0);

        if self.needs_fit_view {
            self.fit_to_view(vec2(canvas_w, canvas_h));
        }

        ui.horizontal_top(|ui| {
            self.draw_graph_canvas(ui, vec2(canvas_w, canvas_h));
            ui.vertical(|ui| {
                ui.set_width(inspector_w);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.draw_node_inspector(ui);
                });
            });
        });

        run_result
    }

    fn draw_graph_canvas(&mut self, ui: &mut Ui, size: egui::Vec2) {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let p = ui.painter_at(rect);

        // Scroll-wheel zoom anchored smoothly around the mouse cursor
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc.abs() > 0.5 {
                let old_z = self.zoom;
                let new_z = (old_z * if sc > 0.0 { 1.08 } else { 0.92 }).clamp(0.4, 2.0);
                if let Some(mp) = resp.hover_pos() {
                    let rel_x = mp.x - rect.left();
                    let rel_y = mp.y - rect.top();
                    let world_x = (rel_x - self.pan_offset[0]) / old_z;
                    let world_y = (rel_y - self.pan_offset[1]) / old_z;
                    self.pan_offset[0] = rel_x - world_x * new_z;
                    self.pan_offset[1] = rel_y - world_y * new_z;
                }
                self.zoom = new_z;
            }
        }

        // Dark studio dotted grid canvas (scales with zoom!)
        p.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(10, 14, 21));
        let grid_step = (24.0 * self.zoom).clamp(12.0, 48.0);
        let dot_col = Color32::from_rgb(32, 43, 60);
        let mut gx = rect.left() + self.pan_offset[0].rem_euclid(grid_step);
        while gx < rect.right() {
            let mut gy = rect.top() + self.pan_offset[1].rem_euclid(grid_step);
            while gy < rect.bottom() {
                p.circle_filled(pos2(gx, gy), 1.0, dot_col);
                gy += grid_step;
            }
            gx += grid_step;
        }

        let z = self.zoom;
        let node_w = 172.0 * z;
        let node_h = 68.0 * z;
        let to_screen = |pos: [f32; 2]| -> Pos2 {
            pos2(
                rect.left() + pos[0] * z + self.pan_offset[0],
                rect.top() + pos[1] * z + self.pan_offset[1],
            )
        };

        let mut node_rects: HashMap<usize, Rect> = HashMap::new();
        for n in &self.graph.nodes {
            node_rects.insert(n.id, Rect::from_min_size(to_screen(n.pos), vec2(node_w, node_h)));
        }

        // 1. Draw glowing Cubic Bézier Edges
        let mut edge_to_delete: Option<usize> = None;
        for (e_idx, edge) in self.graph.edges.iter().enumerate() {
            if let (Some(&r_from), Some(&r_to)) = (node_rects.get(&edge.from_node), node_rects.get(&edge.to_node)) {
                let p0 = pos2(r_from.right(), r_from.center().y);
                let p1 = pos2(r_to.left(), r_to.center().y);
                let dx = ((p1.x - p0.x).abs() * 0.5).max(38.0 * z);
                let bez = CubicBezierShape::from_points_stroke(
                    [p0, pos2(p0.x + dx, p0.y), pos2(p1.x - dx, p1.y), p1],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new((2.2 * z).max(1.2), Color32::from_rgb(56, 189, 248)),
                );
                p.add(bez);

                let mid = pos2(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
                if resp.secondary_clicked() {
                    if let Some(cp) = resp.interact_pointer_pos() {
                        if cp.distance(mid) < 14.0 {
                            edge_to_delete = Some(e_idx);
                        }
                    }
                }
            }
        }
        if let Some(idx) = edge_to_delete {
            self.graph.edges.remove(idx);
        }

        // Preview live wire while connecting ports
        if let Some(from_id) = self.wiring_from_node {
            if let (Some(&rf), Some(mouse)) = (node_rects.get(&from_id), resp.hover_pos()) {
                let p0 = pos2(rf.right(), rf.center().y);
                let dx = ((mouse.x - p0.x).abs() * 0.5).max(36.0 * z);
                p.add(CubicBezierShape::from_points_stroke(
                    [p0, pos2(p0.x + dx, p0.y), pos2(mouse.x - dx, mouse.y), mouse],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.0_f32, Color32::from_rgb(250, 204, 21)),
                ));
            }
        }

        // 2. Clicks, Port Wiring, Node Dragging & Left/Right Canvas Panning!
        let ptr_pos = resp.interact_pointer_pos();
        if resp.clicked() {
            if let Some(mp) = ptr_pos {
                let mut handled_port = false;
                for n in &self.graph.nodes {
                    let nr = node_rects[&n.id];
                    let out_port = pos2(nr.right(), nr.center().y);
                    let in_port = pos2(nr.left(), nr.center().y);
                    if mp.distance(out_port) < 12.0 {
                        self.wiring_from_node = Some(n.id);
                        handled_port = true;
                        break;
                    }
                    if mp.distance(in_port) < 12.0 {
                        if let Some(from_id) = self.wiring_from_node.take() {
                            self.graph.connect(from_id, n.id);
                            handled_port = true;
                            break;
                        }
                    }
                }
                if !handled_port {
                    self.selected_node = self
                        .graph
                        .nodes
                        .iter()
                        .rev()
                        .find(|n| node_rects[&n.id].contains(mp))
                        .map(|n| n.id);
                }
            }
        }

        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(mp) = ptr_pos {
                self.dragging_node = self
                    .graph
                    .nodes
                    .iter()
                    .rev()
                    .find(|n| node_rects[&n.id].contains(mp))
                    .map(|n| n.id);
                if self.dragging_node.is_some() {
                    self.selected_node = self.dragging_node;
                }
            }
        }
        if resp.dragged_by(egui::PointerButton::Primary) {
            let delta = resp.drag_delta();
            if let Some(drag_id) = self.dragging_node {
                if let Some(node) = self.graph.nodes.iter_mut().find(|n| n.id == drag_id) {
                    node.pos[0] += delta.x / z;
                    node.pos[1] += delta.y / z;
                }
            } else {
                // Dragging empty background pans smoothly!
                self.pan_offset[0] += delta.x;
                self.pan_offset[1] += delta.y;
            }
        }
        if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
            let delta = resp.drag_delta();
            self.pan_offset[0] += delta.x;
            self.pan_offset[1] += delta.y;
        }
        if resp.drag_stopped() {
            self.dragging_node = None;
        }

        // 3. Paint Node Cards + Ports + Run Badges
        for n in &self.graph.nodes {
            let nr = node_rects[&n.id];
            let [r, g, b] = n.kind.category_color_rgb();
            let header_col = Color32::from_rgb(r, g, b);
            let is_sel = self.selected_node == Some(n.id);

            let card_bg = if n.enabled { Color32::from_rgb(20, 27, 40) } else { Color32::from_rgb(16, 18, 22) };
            p.rect_filled(nr, CornerRadius::same(6), card_bg);
            let hdr_h = (20.0 * z).max(14.0);
            p.rect_filled(
                Rect::from_min_size(nr.min, vec2(nr.width(), hdr_h)),
                CornerRadius::same(5),
                Color32::from_rgba_unmultiplied(r, g, b, 195),
            );

            p.text(
                pos2(nr.left() + 7.0 * z, nr.top() + hdr_h * 0.5),
                Align2::LEFT_CENTER,
                &n.title,
                FontId::proportional((11.0 * z).clamp(8.5, 14.0)),
                Color32::WHITE,
            );
            p.text(
                pos2(nr.left() + 7.0 * z, nr.top() + hdr_h + 11.0 * z),
                Align2::LEFT_CENTER,
                n.kind.short_type_name(),
                FontId::monospace((9.5 * z).clamp(7.5, 12.0)),
                Color32::from_rgb(160, 180, 205),
            );

            if let Some(rep) = self.last_reports.get(&n.id) {
                p.text(
                    pos2(nr.left() + 7.0 * z, nr.bottom() - 10.0 * z),
                    Align2::LEFT_CENTER,
                    format!("{} ({:.1}ms)", rep.status, rep.elapsed_ms),
                    FontId::monospace((9.0 * z).clamp(7.5, 11.0)),
                    Color32::from_rgb(74, 222, 128),
                );
            }

            let border_stroke = if is_sel {
                Stroke::new(2.0_f32, Color32::from_rgb(250, 204, 21))
            } else {
                Stroke::new(1.0_f32, header_col)
            };
            p.rect_stroke(nr, CornerRadius::same(6), border_stroke, StrokeKind::Inside);

            let pr = (5.5 * z).clamp(3.5, 7.0);
            if !matches!(n.kind, FlowNodeKind::AudioInput) {
                p.circle_filled(pos2(nr.left(), nr.center().y), pr, Color32::from_rgb(226, 232, 240));
            }
            if !matches!(n.kind, FlowNodeKind::SelectionSink) {
                p.circle_filled(pos2(nr.right(), nr.center().y), pr, Color32::from_rgb(56, 189, 248));
            }
        }

        // Subtle controls hint in bottom-left of canvas
        p.text(
            pos2(rect.left() + 10.0, rect.bottom() - 10.0),
            Align2::LEFT_BOTTOM,
            "Drag background: Pan | Scroll: Zoom | Click Blue Port -> White Port: Wire",
            FontId::monospace(9.5),
            Color32::from_rgb(100, 118, 142),
        );

        p.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, Color32::from_rgb(48, 62, 82)), StrokeKind::Inside);
    }

    fn draw_node_inspector(&mut self, ui: &mut Ui) {
        ui.strong("Node Inspector");
        ui.separator();
        let Some(sel_id) = self.selected_node else {
            ui.label(
                RichText::new(
                    "• Click any node to configure parameters & manage wires.\n\
                     • Drag empty background to pan; scroll wheel to zoom.\n\
                     • Click 'Fit View' anytime to frame the whole graph.\n\
                     • Click right blue port -> left white port to connect.",
                )
                .small()
                .color(Color32::GRAY),
            );
            return;
        };

        let mut delete_me = false;
        if let Some(node) = self.graph.nodes.iter_mut().find(|n| n.id == sel_id) {
            ui.horizontal(|ui| {
                ui.label("Title:");
                ui.text_edit_singleline(&mut node.title);
            });
            ui.checkbox(&mut node.enabled, "Enabled");
            ui.separator();

            match &mut node.kind {
                FlowNodeKind::Decimator { factor } => { ui.add(egui::DragValue::new(factor).range(1..=32).prefix("Decimate Factor: ")); }
                FlowNodeKind::BandpassFilter { low_hz, high_hz, order } => {
                    ui.add(egui::DragValue::new(low_hz).range(1.0..=200_000.0).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).range(2.0..=250_000.0).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(order).range(2..=8).prefix("SOS Order: "));
                }
                FlowNodeKind::Spectrogram { nfft, overlap_pct } => {
                    ui.add(egui::DragValue::new(nfft).range(64..=8192).prefix("NFFT: "));
                    ui.add(egui::Slider::new(overlap_pct, 0.0..=95.0).text("Overlap %"));
                }
                FlowNodeKind::LtsaBuilder { tave_sec, nfft } => {
                    ui.add(egui::DragValue::new(tave_sec).range(0.2..=60.0).prefix("tave (s): "));
                    ui.add(egui::DragValue::new(nfft).range(64..=4096).prefix("NFFT: "));
                }
                FlowNodeKind::BledDetector { low_hz, high_hz, snr_db, label } => {
                    ui.add(egui::DragValue::new(low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(snr_db).range(1.0..=40.0).prefix("SNR dB: "));
                    ui.text_edit_singleline(label);
                }
                FlowNodeKind::SpiceClick { low_hz, high_hz, mad_mult } => {
                    ui.add(egui::DragValue::new(low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(mad_mult).range(3.0..=50.0).prefix("TKEO MAD: "));
                }
                FlowNodeKind::PamGuardClickClassifier { preset, run_cti } => {
                    egui::ComboBox::from_label("Preset").selected_text(preset.name()).show_ui(ui, |ui| {
                        for p in [PamGuardClickPreset::BeakedWhaleSweep, PamGuardClickPreset::NbhfPorpoiseKogia, PamGuardClickPreset::SpermWhale, PamGuardClickPreset::Delphinid] {
                            ui.selectable_value(preset, p, p.name());
                        }
                    });
                    ui.checkbox(run_cti, "Click Train ID (CTI)");
                }
                FlowNodeKind::WhistleMoan { low_hz, high_hz, snr_db } => {
                    ui.add(egui::DragValue::new(low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(snr_db).range(2.0..=30.0).prefix("SNR dB: "));
                }
                FlowNodeKind::GplDetector { low_hz, high_hz, nu, thresh_mult } => {
                    ui.add(egui::DragValue::new(low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(nu).range(1.0..=5.0).prefix("Power nu: "));
                    ui.add(egui::DragValue::new(thresh_mult).range(2.0..=30.0).prefix("Thresh x: "));
                }
                FlowNodeKind::AirgunDetector { low_hz, high_hz, mad_mult } => {
                    ui.add(egui::DragValue::new(low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(mad_mult).range(2.0..=25.0).prefix("MAD Mult: "));
                }
                FlowNodeKind::FinWhaleIndex { threshold_db } => { ui.add(egui::DragValue::new(threshold_db).range(0.5..=20.0).prefix("Thresh dB: ")); }
                FlowNodeKind::ShipDetector { snr_db, min_dur_sec } => {
                    ui.add(egui::DragValue::new(snr_db).range(1.0..=20.0).prefix("SNR dB: "));
                    ui.add(egui::DragValue::new(min_dur_sec).range(5.0..=1800.0).prefix("Min s: "));
                }
                FlowNodeKind::OnnxModel { min_confidence } => { ui.add(egui::Slider::new(min_confidence, 0.05..=0.99).text("Min Conf")); }
                FlowNodeKind::TdoaBearing { hydrophone_spacing_m, sound_speed_mps } => {
                    ui.add(egui::DragValue::new(hydrophone_spacing_m).range(0.05..=500.0).prefix("Spacing (m): "));
                    ui.add(egui::DragValue::new(sound_speed_mps).range(300.0..=1600.0).prefix("c (m/s): "));
                }
                FlowNodeKind::AudioInput => { ui.label("Feeds active audio channel(s) into downstream nodes."); }
                FlowNodeKind::SelectionSink => { ui.label("Collects all upstream detections, clicks & bearings into AquaSonic."); }
            }

            if !matches!(node.kind, FlowNodeKind::AudioInput | FlowNodeKind::SelectionSink) {
                ui.add_space(6.0);
                if ui.button("Delete Node").clicked() {
                    delete_me = true;
                }
            }
        }

        // Connected Wires Manager (1-click Disconnect for any incoming/outgoing wire!)
        ui.separator();
        ui.strong("Connected Wires");
        let names: HashMap<usize, String> = self.graph.nodes.iter().map(|n| (n.id, n.title.clone())).collect();
        let mut drop_edge: Option<usize> = None;
        let mut any_wire = false;
        for (idx, e) in self.graph.edges.iter().enumerate() {
            if e.from_node == sel_id || e.to_node == sel_id {
                any_wire = true;
                let a = names.get(&e.from_node).map(String::as_str).unwrap_or("?");
                let b = names.get(&e.to_node).map(String::as_str).unwrap_or("?");
                ui.horizontal(|ui| {
                    if ui.small_button("x").clicked() {
                        drop_edge = Some(idx);
                    }
                    ui.label(RichText::new(format!("{} -> {}", a, b)).small());
                });
            }
        }
        if !any_wire {
            ui.label(RichText::new("(No wires connected)").small().color(Color32::GRAY));
        }
        if let Some(idx) = drop_edge {
            self.graph.edges.remove(idx);
        }
        if delete_me {
            self.graph.remove_node(sel_id);
            self.selected_node = None;
        }
    }
}