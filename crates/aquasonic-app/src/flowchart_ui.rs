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
}

impl Default for FlowchartStudioState {
    fn default() -> Self {
        Self {
            graph: FlowGraph::preset_marine_pam(),
            selected_node: None,
            dragging_node: None,
            wiring_from_node: None,
            last_reports: HashMap::new(),
            pan_offset: [0.0, 0.0],
        }
    }
}

impl FlowchartStudioState {
    /// Render the full interactive Flowchart Toolbar, Node Palette, Bézier Graph Canvas & Parameter Inspector.
    /// Returns `Some(FlowExecutionResult)` whenever the user clicks **▶ Run Flowchart** and execution succeeds!
    pub fn render(
        &mut self,
        ui: &mut Ui,
        pager: Option<&PagedAudioEngine>,
        active_channel: usize,
        view_start_sec: f64,
        view_span_sec: f64,
        loaded_onnx: Option<(&OnnxSession, &ModelManifest)>,
        log: &DiagnosticLog,
    ) -> Option<FlowExecutionResult> {
        let mut run_result = None;

        // Top Flowchart Toolbar
        ui.horizontal_wrapped(|ui| {
            ui.strong("PAMGuard-Style Visual Model & DSP Flowchart");
            ui.separator();

            if ui
                .add_enabled(pager.is_some(), egui::Button::new("▶ Run Flowchart on Active Window"))
                .clicked()
            {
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
                                    // Offset detection timestamps to absolute timeline position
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
                    ui.close_menu();
                }
                if ui.button("Beaked Whale Sweep + Bearing").clicked() {
                    self.graph = FlowGraph::preset_beaked_whale_bearing();
                    self.last_reports.clear();
                    ui.close_menu();
                }
                if ui.button("Hybrid BLED + BirdNET/ONNX").clicked() {
                    self.graph = FlowGraph::preset_hybrid_ai();
                    self.last_reports.clear();
                    ui.close_menu();
                }
            });

            ui.menu_button("+ Add Node", |ui| {
                let px = 140.0 + (self.graph.nodes.len() as f32 * 28.0) % 400.0;
                let py = 80.0 + (self.graph.nodes.len() as f32 * 36.0) % 240.0;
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

            if ui.button("Save .aqflow").clicked() {
                if let Some(p) = rfd::FileDialog::new().set_file_name("pipeline.aqflow.json").save_file() {
                    if let Err(e) = self.graph.save_json(&p) {
                        log.error(Subsystem::Ai, Some(p), None, e.to_string(), None);
                    }
                }
            }
            if ui.button("Load .aqflow").clicked() {
                if let Some(p) = rfd::FileDialog::new().pick_file() {
                    match FlowGraph::load_json(&p) {
                        Ok(g) => {
                            self.graph = g;
                            self.last_reports.clear();
                        }
                        Err(e) => log.error(Subsystem::Ai, Some(p), None, e.to_string(), None),
                    }
                }
            }
            if self.wiring_from_node.is_some() {
                ui.label(RichText::new("Wiring mode: Click any target node's LEFT input port ● (Esc to cancel)").color(Color32::YELLOW));
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.wiring_from_node = None;
                }
            }
        });
        ui.separator();

        // Split: Left Interactive Node Graph Canvas (74%) | Right Selected Node Inspector (26%)
        let total_w = ui.available_width();
        let canvas_h = ui.available_height().max(320.0);
        ui.horizontal_top(|ui| {
            let canvas_w = (total_w - 255.0).max(320.0);
            self.draw_graph_canvas(ui, vec2(canvas_w, canvas_h));

            ui.vertical(|ui| {
                ui.set_width(245.0);
                self.draw_node_inspector(ui);
            });
        });

        run_result
    }

    fn draw_graph_canvas(&mut self, ui: &mut Ui, size: egui::Vec2) {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let p = ui.painter_at(rect);

        // Dark studio dotted grid canvas
        p.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(10, 14, 21));
        let grid_step = 24.0;
        let dot_col = Color32::from_rgb(32, 43, 60);
        let mut gx = rect.left() + (self.pan_offset[0].rem_euclid(grid_step));
        while gx < rect.right() {
            let mut gy = rect.top() + (self.pan_offset[1].rem_euclid(grid_step));
            while gy < rect.bottom() {
                p.circle_filled(pos2(gx, gy), 1.0, dot_col);
                gy += grid_step;
            }
            gx += grid_step;
        }

        // Right-mouse drag pans the flowchart canvas
        if resp.dragged_by(egui::PointerButton::Secondary) {
            let d = resp.drag_delta();
            self.pan_offset[0] += d.x;
            self.pan_offset[1] += d.y;
        }

        let node_w = 172.0f32;
        let node_h = 68.0f32;
        let to_screen = |pos: [f32; 2]| -> Pos2 {
            pos2(rect.left() + pos[0] + self.pan_offset[0], rect.top() + pos[1] + self.pan_offset[1])
        };

        // Precompute node screen rects & port centers
        let mut node_rects: HashMap<usize, Rect> = HashMap::new();
        for n in &self.graph.nodes {
            let tl = to_screen(n.pos);
            node_rects.insert(n.id, Rect::from_min_size(tl, vec2(node_w, node_h)));
        }

        // 1. Draw glowing Cubic Bézier Edges
        let mut edge_to_delete: Option<usize> = None;
        for (e_idx, edge) in self.graph.edges.iter().enumerate() {
            if let (Some(&r_from), Some(&r_to)) = (node_rects.get(&edge.from_node), node_rects.get(&edge.to_node)) {
                let p0 = pos2(r_from.right(), r_from.center().y);
                let p1 = pos2(r_to.left(), r_to.center().y);
                let dx = ((p1.x - p0.x).abs() * 0.5).max(45.0);
                let c1 = pos2(p0.x + dx, p0.y);
                let c2 = pos2(p1.x - dx, p1.y);
                let bez = CubicBezierShape::from_points_stroke(
                    [p0, c1, c2, p1],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.2_f32, Color32::from_rgb(56, 189, 248)),
                );
                p.add(bez);

                // Midpoint right-click deletes a wire cleanly
                let mid = pos2(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
                if resp.secondary_clicked() {
                    if let Some(cp) = resp.interact_pointer_pos() {
                        if cp.distance(mid) < 12.0 {
                            edge_to_delete = Some(e_idx);
                        }
                    }
                }
            }
        }
        if let Some(idx) = edge_to_delete {
            self.graph.edges.remove(idx);
        }

        // Preview live wire while user is connecting ports
        if let Some(from_id) = self.wiring_from_node {
            if let (Some(&rf), Some(mouse)) = (node_rects.get(&from_id), resp.hover_pos()) {
                let p0 = pos2(rf.right(), rf.center().y);
                let dx = ((mouse.x - p0.x).abs() * 0.5).max(40.0);
                p.add(CubicBezierShape::from_points_stroke(
                    [p0, pos2(p0.x + dx, p0.y), pos2(mouse.x - dx, mouse.y), mouse],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.0_f32, Color32::from_rgb(250, 204, 21)),
                ));
            }
        }

        // 2. Handle clicks & drags on nodes and input/output ports
        let ptr_pos = resp.interact_pointer_pos();
        if resp.clicked() {
            if let Some(mp) = ptr_pos {
                let mut handled_port = false;
                for n in &self.graph.nodes {
                    let nr = node_rects[&n.id];
                    let out_port = pos2(nr.right(), nr.center().y);
                    let in_port = pos2(nr.left(), nr.center().y);
                    if mp.distance(out_port) < 11.0 {
                        self.wiring_from_node = Some(n.id);
                        handled_port = true;
                        break;
                    }
                    if mp.distance(in_port) < 11.0 {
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
            if let Some(drag_id) = self.dragging_node {
                let delta = resp.drag_delta();
                if let Some(node) = self.graph.nodes.iter_mut().find(|n| n.id == drag_id) {
                    node.pos[0] += delta.x;
                    node.pos[1] += delta.y;
                }
            }
        }
        if resp.drag_stopped() {
            self.dragging_node = None;
        }

        // 3. Paint Node Cards + Ports + Live Run Telemetry Badges
        for n in &self.graph.nodes {
            let nr = node_rects[&n.id];
            let [r, g, b] = n.kind.category_color_rgb();
            let header_col = Color32::from_rgb(r, g, b);
            let is_sel = self.selected_node == Some(n.id);

            let card_bg = if n.enabled {
                Color32::from_rgb(20, 27, 40)
            } else {
                Color32::from_rgb(16, 18, 22)
            };
            p.rect_filled(nr, CornerRadius::same(6), card_bg);
            // Colored header bar
            let hdr_rect = Rect::from_min_size(nr.min, vec2(nr.width(), 20.0));
            p.rect_filled(hdr_rect, CornerRadius::same(5), Color32::from_rgba_unmultiplied(r, g, b, 190));

            p.text(
                pos2(nr.left() + 8.0, nr.top() + 10.0),
                Align2::LEFT_CENTER,
                &n.title,
                FontId::proportional(11.0),
                Color32::WHITE,
            );
            p.text(
                pos2(nr.left() + 8.0, nr.top() + 31.0),
                Align2::LEFT_CENTER,
                n.kind.short_type_name(),
                FontId::monospace(9.5),
                Color32::from_rgb(160, 180, 205),
            );

            // Live run status badge on card bottom
            if let Some(rep) = self.last_reports.get(&n.id) {
                p.text(
                    pos2(nr.left() + 8.0, nr.bottom() - 11.0),
                    Align2::LEFT_CENTER,
                    format!("{} ({:.1}ms)", rep.status, rep.elapsed_ms),
                    FontId::monospace(9.0),
                    Color32::from_rgb(74, 222, 128),
                );
            }

            let border_stroke = if is_sel {
                Stroke::new(2.0_f32, Color32::from_rgb(250, 204, 21))
            } else {
                Stroke::new(1.0_f32, header_col)
            };
            p.rect_stroke(nr, CornerRadius::same(6), border_stroke, StrokeKind::Inside);

            // Input port (left) & Output port (right)
            if !matches!(n.kind, FlowNodeKind::AudioInput) {
                p.circle_filled(pos2(nr.left(), nr.center().y), 5.5, Color32::from_rgb(226, 232, 240));
            }
            if !matches!(n.kind, FlowNodeKind::SelectionSink) {
                p.circle_filled(pos2(nr.right(), nr.center().y), 5.5, Color32::from_rgb(56, 189, 248));
            }
        }

        p.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, Color32::from_rgb(48, 62, 82)), StrokeKind::Inside);
    }

    fn draw_node_inspector(&mut self, ui: &mut Ui) {
        ui.strong("Node Inspector");
        ui.separator();
        let Some(sel_id) = self.selected_node else {
            ui.label(
                RichText::new(
                    "• Click any node to edit its parameters.\n\
                     • Drag nodes to organize your flowchart.\n\
                     • Click right blue port ● then left white port ● to connect wires.\n\
                     • Right-click midpoint of any wire to disconnect.",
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
                FlowNodeKind::Decimator { factor } => {
                    ui.add(egui::DragValue::new(factor).range(1..=32).prefix("Decimate Factor: "));
                }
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
                    egui::ComboBox::from_label("Preset")
                        .selected_text(preset.name())
                        .show_ui(ui, |ui| {
                            for p in [
                                PamGuardClickPreset::BeakedWhaleSweep,
                                PamGuardClickPreset::NbhfPorpoiseKogia,
                                PamGuardClickPreset::SpermWhale,
                                PamGuardClickPreset::Delphinid,
                            ] {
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
                FlowNodeKind::FinWhaleIndex { threshold_db } => {
                    ui.add(egui::DragValue::new(threshold_db).range(0.5..=20.0).prefix("Thresh dB: "));
                }
                FlowNodeKind::ShipDetector { snr_db, min_dur_sec } => {
                    ui.add(egui::DragValue::new(snr_db).range(1.0..=20.0).prefix("SNR dB: "));
                    ui.add(egui::DragValue::new(min_dur_sec).range(5.0..=1800.0).prefix("Min s: "));
                }
                FlowNodeKind::OnnxModel { min_confidence } => {
                    ui.add(egui::Slider::new(min_confidence, 0.05..=0.99).text("Min Conf"));
                }
                FlowNodeKind::TdoaBearing { hydrophone_spacing_m, sound_speed_mps } => {
                    ui.add(egui::DragValue::new(hydrophone_spacing_m).range(0.05..=500.0).prefix("Spacing (m): "));
                    ui.add(egui::DragValue::new(sound_speed_mps).range(300.0..=1600.0).prefix("c (m/s): "));
                }
                FlowNodeKind::AudioInput | FlowNodeKind::SelectionSink => {
                    ui.label("Terminal I/O node.");
                }
            }

            ui.add_space(10.0);
            if !matches!(node.kind, FlowNodeKind::AudioInput | FlowNodeKind::SelectionSink) {
                if ui.button("🗑 Delete Node").clicked() {
                    delete_me = true;
                }
            }
        }
        if delete_me {
            self.graph.remove_node(sel_id);
            self.selected_node = None;
        }
    }
}