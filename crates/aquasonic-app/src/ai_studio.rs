#[cfg(not(target_arch = "wasm32"))]
use aquasonic_ai::{export_pytorch_training_bundle, ModelInputKind, BUILTIN_EMBEDDING_DIM};
use aquasonic_ai::{
    extract_builtin_acoustic_embedding, extract_mel_patch_2d, scan_audio_with_onnx,
    train_agile_classifier, train_spec_cnn, AgileModel, AgileTrainConfig, BirdNetScanConfig,
    ClassificationReport, ClusterPoint2D, EmbeddingItem, EpochMetrics, ModelManifest, OnnxSession,
    SimilarityHit, SimilarityIndex, SpecCnnConfig, SpecCnnModel,
};
use aquasonic_cache::PagedAudioEngine;
use aquasonic_core::{DiagnosticLog, Subsystem};
use aquasonic_store::{ReviewStatus, SelectionRecord};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, RichText, Sense, Stroke, StrokeKind,
    Ui,
};
use std::collections::{BTreeMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainerArch {
    AgileMlp,
    SpecCnn2D,
}

/// Complete GUI State for the AquaSonic AI Studio (BirdNET/ONNX + Agile Trainer + 2D CNN + Similarity Search).
pub struct AiStudioState {
    // 1. Loaded ONNX / BirdNET Inference State
    pub loaded_manifest: Option<ModelManifest>,
    #[cfg(not(target_arch = "wasm32"))]
    pub loaded_onnx_path: Option<PathBuf>,
    pub loaded_session: Option<OnnxSession>,
    pub scan_cfg: BirdNetScanConfig,
    pub use_geo_filter: bool,
    pub geo_lat: f32,
    pub geo_lon: f32,
    pub geo_week: u8,

    // 2. Native Rust AI Training Studio State
    pub trainer_arch: TrainerArch,
    pub agile_cfg: AgileTrainConfig,
    pub cnn_cfg: SpecCnnConfig,
    pub trained_agile: Option<AgileModel>,
    pub trained_cnn: Option<SpecCnnModel>,
    pub train_history: Vec<EpochMetrics>,
    pub eval_report: Option<ClassificationReport>,

    // 3. Similarity Search & 2D PCA Clustering State
    pub sim_index: SimilarityIndex,
    pub sim_hits: Vec<SimilarityHit>,
    pub cluster_pts: Vec<ClusterPoint2D>,
    pub num_clusters: usize,
}

impl Default for AiStudioState {
    fn default() -> Self {
        Self {
            loaded_manifest: None,
            #[cfg(not(target_arch = "wasm32"))]
            loaded_onnx_path: None,
            loaded_session: None,
            scan_cfg: BirdNetScanConfig::default(),
            use_geo_filter: false,
            geo_lat: 13.08,
            geo_lon: 80.27,
            geo_week: 24,
            trainer_arch: TrainerArch::AgileMlp,
            agile_cfg: AgileTrainConfig::default(),
            cnn_cfg: SpecCnnConfig::default(),
            trained_agile: None,
            trained_cnn: None,
            train_history: Vec::new(),
            eval_report: None,
            sim_index: SimilarityIndex::new(),
            sim_hits: Vec::new(),
            cluster_pts: Vec::new(),
            num_clusters: 4,
        }
    }
}

/// Action returned from AI Studio to jump the main Spectrogram or add detections.
pub enum AiStudioAction {
    None,
    JumpToTime(f64),
    AddSelections(Vec<SelectionRecord>),
}

impl AiStudioState {
    pub fn render(
        &mut self,
        ui: &mut Ui,
        pager: Option<&PagedAudioEngine>,
        active_channel: usize,
        selections: &[SelectionRecord],
        selected_row: Option<usize>,
        log: &DiagnosticLog,
    ) -> AiStudioAction {
        let mut action = AiStudioAction::None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("AquaSonic AI Studio — BirdNET / ONNX Inference, Native AI Training & Similarity Search");
            ui.separator();

            // =========================================================================
            // SECTION 1: BIRDNET / PLUG-AND-PLAY ONNX INFERENCE
            // =========================================================================
            ui.collapsing("1. BirdNET & Custom ONNX Model Inference", |ui| {
                ui.horizontal_wrapped(|ui| {
                    #[cfg(target_arch = "wasm32")]
                    ui.label(
                        RichText::new("Desktop build supports loading local ONNX/BirdNET models from disk.")
                            .small(),
                    );
                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Load Model Manifest (model.json)").clicked() {
                        if let Some(m_path) = rfd::FileDialog::new()
                            .set_title("Open AquaSonic / BirdNET model.json")
                            .pick_file()
                        {
                            match ModelManifest::load(&m_path) {
                                Ok(man) => {
                                    let onnx_path = m_path
                                        .parent()
                                        .map(|d| d.join(&man.onnx_file))
                                        .unwrap_or_else(|| PathBuf::from(&man.onnx_file));
                                    let shape = input_shape_for_manifest(&man);
                                    match OnnxSession::load(&onnx_path, shape.as_deref()) {
                                        Ok(sess) => {
                                            log.info(
                                                Subsystem::Ai,
                                                format!(
                                                    "Loaded ONNX model '{}' ({} classes) from {}",
                                                    man.name,
                                                    man.labels.len(),
                                                    onnx_path.display()
                                                ),
                                            );
                                            self.loaded_manifest = Some(man);
                                            self.loaded_onnx_path = Some(onnx_path);
                                            self.loaded_session = Some(sess);
                                        }
                                        Err(e) => log.error(Subsystem::Ai, Some(onnx_path), None, e.to_string(), None),
                                    }
                                }
                                Err(e) => log.error(Subsystem::Ai, Some(m_path), None, e.to_string(), None),
                            }
                        }
                    }

                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Load Raw BirdNET (.onnx + labels.txt)").clicked() {
                        if let Some(onnx_p) = rfd::FileDialog::new()
                            .set_title("Select BirdNET v2.4 .onnx file")
                            .pick_file()
                        {
                            let labels = match rfd::FileDialog::new()
                                .set_title("Select BirdNET labels.txt (required)")
                                .pick_file()
                            {
                                Some(lp) => match ModelManifest::load_labels_txt(&lp) {
                                    Ok(l) => l,
                                    Err(e) => {
                                        log.error(Subsystem::Ai, Some(lp), None, e.to_string(), None);
                                        Vec::new()
                                    }
                                },
                                None => Vec::new(),
                            };
                            if labels.is_empty() {
                                log.error(
                                    Subsystem::Ai,
                                    Some(onnx_p.clone()),
                                    None,
                                    "BirdNET labels.txt is required: without labels, detections cannot be named. Model not loaded.",
                                    None,
                                );
                            } else {
                            let man = ModelManifest::birdnet_v24_default(
                                onnx_p.file_name().unwrap_or_default().to_string_lossy(),
                                labels,
                            );
                            match OnnxSession::load(&onnx_p, Some(&[1, 144_000])) {
                                Ok(sess) => {
                                    log.info(
                                        Subsystem::Ai,
                                        format!("Loaded BirdNET ONNX '{}' ({} labels)", onnx_p.display(), man.labels.len()),
                                    );
                                    self.loaded_manifest = Some(man);
                                    self.loaded_onnx_path = Some(onnx_p);
                                    self.loaded_session = Some(sess);
                                }
                                Err(e) => log.error(Subsystem::Ai, Some(onnx_p), None, e.to_string(), None),
                            }
                            }
                        }
                    }
                });

                if let Some(ref man) = self.loaded_manifest {
                    ui.label(
                        RichText::new(format!(
                            "Active Model: {} | Arch: {} | {} classes",
                            man.name,
                            man.architecture,
                            man.labels.len()
                        ))
                        .color(Color32::LIGHT_GREEN),
                    );
                } else {
                    ui.label(
                        RichText::new("No external ONNX model loaded (you can still train & run models natively below!).")
                            .small()
                            .color(Color32::GRAY),
                    );
                }

                ui.horizontal_wrapped(|ui| {
                    ui.add(egui::Slider::new(&mut self.scan_cfg.min_confidence, 0.05..=0.99).text("Min Conf"));
                    ui.add(egui::Slider::new(&mut self.scan_cfg.overlap_sec, 0.0..=2.5).text("Overlap (s)"));
                    ui.checkbox(&mut self.use_geo_filter, "BirdNET Geo-Range Filter");
                });

                if self.use_geo_filter {
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.geo_lat).range(-90.0..=90.0).prefix("Lat: "));
                        ui.add(egui::DragValue::new(&mut self.geo_lon).range(-180.0..=180.0).prefix("Lon: "));
                        ui.add(egui::DragValue::new(&mut self.geo_week).range(1..=48).prefix("Week (1-48): "));
                    });
                }

                let can_scan = pager.is_some() && self.loaded_session.is_some() && self.loaded_manifest.is_some();
                if ui.add_enabled(can_scan, egui::Button::new("▶ Scan Active Audio with Loaded ONNX Model")).clicked() {
                    if let (Some(pg), Some(sess), Some(man)) = (pager, &self.loaded_session, &self.loaded_manifest) {
                        let mut cfg = self.scan_cfg.clone();
                        cfg.geo_filter = None;
                        if self.use_geo_filter {
                            // No meta-model loader/checklist UI yet: setting
                            // the filter would silently filter nothing.
                            log.warn(
                                Subsystem::Ai,
                                None,
                                None,
                                format!(
                                    "Geo-range filter (lat {:.2}, lon {:.2}, week {}) requested but no BirdNET meta-model/checklist is loaded: scanning UNFILTERED.",
                                    self.geo_lat, self.geo_lon, self.geo_week
                                ),
                                None,
                            );
                        }
                        let sr = pg.source.meta.sample_rate as f64;
                        let max_f = pg.source.meta.total_frames.min((sr * 300.0) as u64) as usize;
                        if (max_f as u64) < pg.source.meta.total_frames {
                            log.warn(
                                Subsystem::Ai,
                                None,
                                None,
                                format!(
                                    "AI scan is capped at the first 300 s of {:.1} s: the rest was NOT scanned.",
                                    pg.source.meta.duration_sec
                                ),
                                None,
                            );
                        }
                        match pg.read_cached_window(active_channel, 0, max_f) {
                            Ok(samples) => match scan_audio_with_onnx(&samples, sr, sess, man, &cfg, None) {
                                Ok((events, _embs)) => {
                                    let src = pg.source.meta.path.display().to_string();
                                    let ch1 = (active_channel + 1) as u16;
                                    let recs: Vec<SelectionRecord> = events
                                        .iter()
                                        .map(|e| SelectionRecord::from_detection("AI_SCAN", &src, ch1, e))
                                        .collect();
                                    log.info(
                                        Subsystem::Ai,
                                        format!("ONNX '{}' detected {} event(s).", man.name, recs.len()),
                                    );
                                    action = AiStudioAction::AddSelections(recs);
                                }
                                Err(e) => log.error(Subsystem::Ai, None, None, e.to_string(), None),
                            },
                            Err(e) => log.error(Subsystem::Ai, None, None, e.to_string(), None),
                        }
                    }
                }
            });

            ui.separator();

            // =========================================================================
            // SECTION 2: NATIVE RUST AI TRAINING STUDIO (AGILE MLP & 2D SPECTROGRAM CNN)
            // =========================================================================
            egui::CollapsingHeader::new("2. Train Custom AI Model (Zero Python / Zero CUDA Needed)")
                .default_open(true)
                .show(ui, |ui| {
                ui.label(
                    RichText::new(
                        "Draw or detect labeled boxes across >=2 distinct labels in the Selection Table, then train right here! \
                         Active Learning tip: press Y (Confirm) / N (Reject) in Selection Table before retraining.",
                    )
                    .small()
                    .color(Color32::from_rgb(170, 200, 230)),
                );

                // Label distribution summary
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                for s in selections {
                    if s.review_status != ReviewStatus::Rejected {
                        *counts.entry(s.label.clone()).or_insert(0) += 1;
                    }
                }
                let summary: String = if counts.is_empty() {
                    "No labeled selections yet.".into()
                } else {
                    counts
                        .iter()
                        .map(|(k, v)| format!("{} ({})", k, v))
                        .collect::<Vec<_>>()
                        .join(" | ")
                };
                ui.monospace(format!("Available Training Classes: {}", summary));

                ui.horizontal(|ui| {
                    ui.radio_value(
                        &mut self.trainer_arch,
                        TrainerArch::AgileMlp,
                        "Fast Agile Few-Shot MLP (Embeddings — trains in <1 s)",
                    );
                    ui.radio_value(
                        &mut self.trainer_arch,
                        TrainerArch::SpecCnn2D,
                        "Full Custom 2D Spectrogram CNN (Any freq band: whales -> bats)",
                    );
                });

                match self.trainer_arch {
                    TrainerArch::AgileMlp => {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::DragValue::new(&mut self.agile_cfg.hidden_dim).range(0..=256).prefix("Hidden (0=Linear): "));
                            ui.add(egui::DragValue::new(&mut self.agile_cfg.epochs).range(10..=500).prefix("Epochs: "));
                            ui.add(egui::DragValue::new(&mut self.agile_cfg.learning_rate).speed(0.001).range(0.0001..=0.2).prefix("LR: "));
                            ui.checkbox(&mut self.agile_cfg.class_weighted, "Class Weighted");
                        });
                    }
                    TrainerArch::SpecCnn2D => {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::DragValue::new(&mut self.cnn_cfg.epochs).range(5..=100).prefix("Epochs: "));
                            ui.add(egui::DragValue::new(&mut self.cnn_cfg.c1).range(4..=32).prefix("Conv1 Ch: "));
                            ui.add(egui::DragValue::new(&mut self.cnn_cfg.c2).range(8..=64).prefix("Conv2 Ch: "));
                            ui.checkbox(&mut self.cnn_cfg.spec_augment, "SpecAugment");
                        });
                    }
                }

                ui.horizontal_wrapped(|ui| {
                    let can_train = pager.is_some() && counts.len() >= 2;
                    if ui.add_enabled(can_train, egui::Button::new("Train Custom AI Now")).clicked() {
                        if let Some(pg) = pager {
                            self.run_native_training(pg, active_channel, selections, log);
                        }
                    }

                    let has_trained = self.trained_agile.is_some() || self.trained_cnn.is_some();
                    if ui
                        .add_enabled(has_trained, egui::Button::new("Export Trained .onnx + model.json"))
                        .clicked()
                    {
                        self.export_trained_model(pager, log);
                    }

                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.add_enabled(pager.is_some() && counts.len() >= 2, egui::Button::new("Export PyTorch Cloud/HPC Recipe")).clicked() {
                        if let Some(dir) = rfd::FileDialog::new()
                            .set_title("Choose Folder for PyTorch Training Bundle")
                            .pick_folder()
                        {
                            let labels: Vec<String> = counts.keys().cloned().collect();
                            let sr = pager.map(|p| p.source.meta.sample_rate).unwrap_or(48_000);
                            match export_pytorch_training_bundle(&dir, selections, &labels, sr) {
                                Ok(()) => log.info(
                                    Subsystem::Ai,
                                    format!("Exported PyTorch recipe + dataset_manifest.csv -> {}", dir.display()),
                                ),
                                Err(e) => log.error(Subsystem::Ai, Some(dir), None, e.to_string(), None),
                            }
                        }
                    }
                });

                // Live Training Loss / Accuracy Plot + Evaluation Confusion Matrix
                if !self.train_history.is_empty() {
                    ui.add_space(6.0);
                    draw_training_curves(ui, &self.train_history);
                }
                if let Some(ref rep) = self.eval_report {
                    ui.add_space(6.0);
                    ui.monospace(format!(
                        "Validation Accuracy: {:.1}% | Macro F1: {:.3}",
                        rep.accuracy * 100.0,
                        rep.macro_f1
                    ));
                    egui::Grid::new("ai_eval_grid").striped(true).show(ui, |ui| {
                        ui.strong("Class");
                        ui.strong("Support");
                        ui.strong("Precision");
                        ui.strong("Recall");
                        ui.strong("F1");
                        ui.strong("ROC-AUC");
                        ui.end_row();
                        for cm in &rep.per_class {
                            ui.label(&cm.label);
                            ui.monospace(format!("{}", cm.support));
                            ui.monospace(format!("{:.3}", cm.precision));
                            ui.monospace(format!("{:.3}", cm.recall));
                            ui.monospace(format!("{:.3}", cm.f1));
                            ui.monospace(format!("{:.3}", cm.roc_auc));
                            ui.end_row();
                        }
                    });
                }
            });

            ui.separator();

            // =========================================================================
            // SECTION 3: SIMILARITY SEARCH & 2D PCA / K-MEANS CALL CLUSTER EXPLORER
            // =========================================================================
            egui::CollapsingHeader::new("3. Raven-Intelligence Similarity Search & Unsupervised Call Clustering")
                .default_open(true)
                .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(pager.is_some(), egui::Button::new("Index Active Recording (1 s windows) & Selections"))
                        .clicked()
                    {
                        if let Some(pg) = pager {
                            self.build_similarity_index(pg, active_channel, selections, log);
                        }
                    }
                    ui.add(egui::DragValue::new(&mut self.num_clusters).range(2..=12).prefix("K-Means Clusters: "));
                    if ui
                        .add_enabled(!self.sim_index.items.is_empty(), egui::Button::new("Re-Cluster 2D PCA"))
                        .clicked()
                    {
                        self.cluster_pts = self.sim_index.project_2d_and_cluster(self.num_clusters);
                    }
                    if ui
                        .add_enabled(
                            pager.is_some() && !self.sim_index.items.is_empty() && selected_row.is_some(),
                            egui::Button::new("Find Top Similar Calls to Selected Row"),
                        )
                        .clicked()
                    {
                        if let (Some(pg), Some(row_idx)) = (pager, selected_row) {
                            if let Some(sel) = selections.get(row_idx) {
                                let sr = pg.source.meta.sample_rate as f64;
                                let s0 = (sel.begin_time_sec * sr).round() as u64;
                                let n = (((sel.end_time_sec - sel.begin_time_sec).max(0.05)) * sr).round() as usize;
                                if let Ok(clip) = pg.read_cached_window(active_channel, s0, n.min(200_000)) {
                                    let q = extract_builtin_acoustic_embedding(&clip, sr);
                                    self.sim_hits = self.sim_index.search_top_k(&q, 15);
                                    log.info(
                                        Subsystem::Ai,
                                        format!("Found {} top acoustic matches for '{}'.", self.sim_hits.len(), sel.label),
                                    );
                                }
                            }
                        }
                    }
                });

                ui.columns(2, |cols| {
                    // Left: Top Similarity Hits (click to jump!)
                    cols[0].strong(format!("Top Similarity Matches ({})", self.sim_hits.len()));
                    for hit in &self.sim_hits {
                        if cols[0]
                            .selectable_label(
                                false,
                                format!(
                                    "sim={:.3} | {:.2}s–{:.2}s | {}",
                                    hit.cosine_similarity, hit.item.start_sec, hit.item.end_sec, hit.item.label
                                ),
                            )
                            .clicked()
                        {
                            action = AiStudioAction::JumpToTime(hit.item.start_sec);
                        }
                    }

                    // Right: Interactive 2D PCA / K-Means Cluster Scatter Canvas
                    cols[1].strong(format!("2D PCA Acoustic Call Space ({} items)", self.cluster_pts.len()));
                    if let Some(t) = draw_cluster_scatter(&mut cols[1], &self.cluster_pts) {
                        action = AiStudioAction::JumpToTime(t);
                    }
                });
            });
        });

        action
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn run_demo_train_agile(
        &mut self,
        pager: &PagedAudioEngine,
        channel: usize,
        selections: &[SelectionRecord],
        log: &DiagnosticLog,
    ) {
        self.run_native_training(pager, channel, selections, log);
        self.build_similarity_index(pager, channel, selections, log);
    }

    fn run_native_training(
        &mut self,
        pager: &PagedAudioEngine,
        channel: usize,
        selections: &[SelectionRecord],
        log: &DiagnosticLog,
    ) {
        let valid: Vec<&SelectionRecord> = selections
            .iter()
            .filter(|s| s.review_status != ReviewStatus::Rejected)
            .collect();
        let mut labels: Vec<String> = valid
            .iter()
            .map(|s| s.label.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        labels.sort();
        if labels.len() < 2 {
            log.warn(
                Subsystem::Ai,
                None,
                None,
                "Need at least 2 distinct non-rejected classes to train.",
                None,
            );
            return;
        }

        let sr = pager.source.meta.sample_rate as f64;
        let label_to_idx = |l: &str| labels.iter().position(|x| x == l).unwrap_or(0);

        // Extract clips + anti-leakage 80/20 temporal/deployment block split
        let mut embs = Vec::new();
        let mut patches = Vec::new();
        let mut ys = Vec::new();

        let mut read_errors = 0usize;
        for sel in &valid {
            let s0 = (sel.begin_time_sec * sr).round() as u64;
            let dur = (sel.end_time_sec - sel.begin_time_sec).clamp(0.05, 10.0);
            let count = (dur * sr).round() as usize;
            match pager.read_cached_window(channel, s0, count) {
                Ok(clip) => {
                    ys.push(label_to_idx(&sel.label));
                    match self.trainer_arch {
                        TrainerArch::AgileMlp => {
                            embs.push(extract_builtin_acoustic_embedding(&clip, sr))
                        }
                        TrainerArch::SpecCnn2D => patches.push(extract_mel_patch_2d(
                            &clip,
                            sr,
                            512,
                            self.cnn_cfg.in_height,
                            20.0,
                            sr * 0.5,
                            self.cnn_cfg.in_width,
                        )),
                    }
                }
                Err(e) => {
                    read_errors += 1;
                    log.warn(
                        Subsystem::Ai,
                        None,
                        None,
                        format!("Training clip '{}' unreadable, skipped: {}", sel.label, e),
                        None,
                    );
                }
            }
        }
        if read_errors > 0 {
            log.warn(
                Subsystem::Ai,
                None,
                None,
                format!(
                    "{} training clip(s) skipped due to read errors.",
                    read_errors
                ),
                None,
            );
        }

        let n = ys.len();
        if n < 4 {
            log.warn(
                Subsystem::Ai,
                None,
                None,
                "Add at least 4 labeled selections before training.",
                None,
            );
            return;
        }
        // Stratified split: every class contributes to train, and to
        // validation when it has >=2 samples (a plain temporal split can
        // put a whole class in validation only).
        let (embs, patches, ys, split) = {
            let mut per_class: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
            for (i, &y) in ys.iter().enumerate() {
                per_class.entry(y).or_default().push(i);
            }
            let (mut train_idx, mut val_idx) = (Vec::new(), Vec::new());
            for (_, idxs) in per_class {
                if idxs.len() == 1 {
                    train_idx.extend(idxs);
                } else {
                    let k = ((idxs.len() as f64 * 0.8).round() as usize).clamp(1, idxs.len() - 1);
                    train_idx.extend(&idxs[..k]);
                    val_idx.extend(&idxs[k..]);
                }
            }
            if val_idx.is_empty() {
                // Every class has one sample: validate on train, loudly.
                log.warn(Subsystem::Ai, None, None, "Only one sample per class: validation metrics are training metrics, not held-out.", None);
                val_idx = train_idx.clone();
            }
            let order: Vec<usize> = train_idx.iter().chain(val_idx.iter()).copied().collect();
            let split = train_idx.len();
            let pick = |v: &Vec<Vec<f32>>| -> Vec<Vec<f32>> {
                if v.is_empty() {
                    Vec::new()
                } else {
                    order.iter().map(|&i| v[i].clone()).collect()
                }
            };
            (
                pick(&embs),
                pick(&patches),
                order.iter().map(|&i| ys[i]).collect::<Vec<_>>(),
                split,
            )
        };

        match self.trainer_arch {
            TrainerArch::AgileMlp => {
                match train_agile_classifier(
                    &embs[..split],
                    &ys[..split],
                    &embs[split..],
                    &ys[split..],
                    labels,
                    &self.agile_cfg,
                ) {
                    Ok(out) => {
                        log.info(
                            Subsystem::Ai,
                            format!(
                                "Trained Agile MLP ({} epochs) -> Val Acc: {:.1}%, Macro F1: {:.3}",
                                out.history.len(),
                                out.val_report.accuracy * 100.0,
                                out.val_report.macro_f1
                            ),
                        );
                        self.trained_agile = Some(out.model);
                        self.trained_cnn = None;
                        self.train_history = out.history;
                        self.eval_report = Some(out.val_report);
                    }
                    Err(e) => log.error(Subsystem::Ai, None, None, e.to_string(), None),
                }
            }
            TrainerArch::SpecCnn2D => {
                match train_spec_cnn(
                    &patches[..split],
                    &ys[..split],
                    &patches[split..],
                    &ys[split..],
                    labels,
                    &self.cnn_cfg,
                ) {
                    Ok(out) => {
                        log.info(
                            Subsystem::Ai,
                            format!(
                                "Trained 2D Spectrogram CNN ({} epochs) -> Val Acc: {:.1}%, Macro F1: {:.3}",
                                out.history.len(),
                                out.val_report.accuracy * 100.0,
                                out.val_report.macro_f1
                            ),
                        );
                        self.trained_cnn = Some(out.model);
                        self.trained_agile = None;
                        self.train_history = out.history;
                        self.eval_report = Some(out.val_report);
                    }
                    Err(e) => log.error(Subsystem::Ai, None, None, e.to_string(), None),
                }
            }
        }
    }

    fn export_trained_model(&mut self, pager: Option<&PagedAudioEngine>, log: &DiagnosticLog) {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = pager;
            log.info(
                Subsystem::Ai,
                "In-browser training complete! Use the native Desktop build to save .onnx files directly to disk.",
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
        let Some(onnx_path) = rfd::FileDialog::new()
            .set_title("Save Trained AquaSonic Model (.onnx)")
            .set_file_name("aquasonic_custom_model.onnx")
            .save_file()
        else {
            return;
        };
        let sr = pager.map(|p| p.source.meta.sample_rate).unwrap_or(48_000);
        let fname = onnx_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();

        let res = if let Some(ref m) = self.trained_agile {
            let man = ModelManifest {
                name: "AquaSonic-Agile-MLP".into(),
                architecture: "AgileMLP-Embedding128".into(),
                onnx_file: fname,
                labels: m.labels.clone(),
                input_kind: ModelInputKind::AcousticEmbedding1D {
                    dim: BUILTIN_EMBEDDING_DIM,
                    window_sec: 1.0,
                    sample_rate: sr,
                },
                apply_sigmoid: false,
                default_threshold: 0.5,
                description: "Trained natively in AquaSonic AI Studio (Agile Few-Shot)".into(),
            };
            m.save_onnx(&onnx_path).and_then(|_| {
                let mp = onnx_path.with_extension("json");
                man.save(&mp).map(|_| (man, mp))
            })
        } else if let Some(ref m) = self.trained_cnn {
            let man = ModelManifest {
                name: "AquaSonic-SpecCNN-2D".into(),
                architecture: "SpecCNN2D".into(),
                onnx_file: fname,
                labels: m.labels.clone(),
                input_kind: ModelInputKind::MelSpectrogram2D {
                    sample_rate: sr,
                    window_sec: 1.0,
                    nfft: 512,
                    n_mels: m.in_height,
                    f_min_hz: 20.0,
                    f_max_hz: sr as f64 * 0.5,
                    target_width: m.in_width,
                },
                apply_sigmoid: false,
                default_threshold: 0.5,
                description: "Trained natively in AquaSonic AI Studio (Custom 2D CNN)".into(),
            };
            m.save_onnx(&onnx_path).and_then(|_| {
                let mp = onnx_path.with_extension("json");
                man.save(&mp).map(|_| (man, mp))
            })
        } else {
            return;
        };

        match res {
            Ok((man, mp)) => {
                // Immediately reload into ONNX Runtime so the user can scan right away!
                let shape = input_shape_for_manifest(&man);
                match OnnxSession::load(&onnx_path, shape.as_deref()) {
                    Ok(sess) => {
                        self.loaded_session = Some(sess);
                        self.loaded_manifest = Some(man);
                        self.loaded_onnx_path = Some(onnx_path.clone());
                        log.info(
                            Subsystem::Ai,
                            format!(
                                "Exported ONNX '{}' + manifest '{}' and loaded for scanning!",
                                onnx_path.display(),
                                mp.display()
                            ),
                        );
                    }
                    Err(e) => log.error(
                        Subsystem::Ai,
                        Some(onnx_path.clone()),
                        None,
                        format!(
                            "Exported '{}' + '{}' but reload for scanning FAILED: {}",
                            onnx_path.display(),
                            mp.display(),
                            e
                        ),
                        None,
                    ),
                }
            }
            Err(e) => log.error(Subsystem::Ai, Some(onnx_path), None, e.to_string(), None),
        }
        }
    }

    fn build_similarity_index(
        &mut self,
        pager: &PagedAudioEngine,
        channel: usize,
        selections: &[SelectionRecord],
        log: &DiagnosticLog,
    ) {
        self.sim_index = SimilarityIndex::new();
        let sr = pager.source.meta.sample_rate as f64;
        let src_name = pager.source.meta.path.display().to_string();

        // 1. Index all user selections
        for sel in selections {
            let s0 = (sel.begin_time_sec * sr).round() as u64;
            let n =
                (((sel.end_time_sec - sel.begin_time_sec).clamp(0.05, 5.0)) * sr).round() as usize;
            if let Ok(clip) = pager.read_cached_window(channel, s0, n) {
                self.sim_index.add(EmbeddingItem {
                    id: 0,
                    label: sel.label.clone(),
                    source_file: src_name.clone(),
                    start_sec: sel.begin_time_sec,
                    end_sec: sel.end_time_sec,
                    low_freq_hz: sel.low_freq_hz,
                    high_freq_hz: sel.high_freq_hz,
                    vector: extract_builtin_acoustic_embedding(&clip, sr),
                });
            }
        }

        // 2. Also index 1-second sliding windows across up to 180 s of the active recording
        let max_sec = pager.source.meta.duration_sec.min(180.0);
        let mut t = 0.0;
        while t + 0.5 <= max_sec {
            let s0 = (t * sr).round() as u64;
            let n = (1.0 * sr).round() as usize;
            if let Ok(clip) = pager.read_cached_window(channel, s0, n) {
                self.sim_index.add(EmbeddingItem {
                    id: 0,
                    label: format!("Win@{:.0}s", t),
                    source_file: src_name.clone(),
                    start_sec: t,
                    end_sec: (t + 1.0).min(max_sec),
                    low_freq_hz: 0.0,
                    high_freq_hz: sr * 0.5,
                    vector: extract_builtin_acoustic_embedding(&clip, sr),
                });
            }
            t += 1.0;
        }

        self.cluster_pts = self.sim_index.project_2d_and_cluster(self.num_clusters);
        log.info(
            Subsystem::Ai,
            format!(
                "Indexed {} acoustic embeddings & projected 2D PCA clusters.",
                self.sim_index.items.len()
            ),
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn input_shape_for_manifest(man: &ModelManifest) -> Option<Vec<usize>> {
    match man.input_kind {
        ModelInputKind::Waveform1D {
            sample_rate,
            window_sec,
        } => Some(vec![1, (sample_rate as f64 * window_sec).round() as usize]),
        ModelInputKind::MelSpectrogram2D {
            n_mels,
            target_width,
            ..
        } => Some(vec![1, 1, n_mels, target_width]),
        ModelInputKind::AcousticEmbedding1D { dim, .. } => Some(vec![1, dim]),
    }
}

fn draw_training_curves(ui: &mut Ui, history: &[EpochMetrics]) {
    let (rect, _) =
        ui.allocate_exact_size(vec2(ui.available_width().min(620.0), 130.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(14, 19, 27));
    let plot = rect.shrink2(vec2(38.0, 18.0));

    let max_loss = history
        .iter()
        .map(|h| h.train_loss.max(h.val_loss))
        .fold(1.0f32, f32::max);
    let n = history.len().max(2) as f32;

    let to_pt = |i: usize, val: f32, max_v: f32| -> Pos2 {
        let x = plot.left() + (i as f32 / (n - 1.0)) * plot.width();
        let y = plot.bottom() - (val / max_v.max(1e-4)).clamp(0.0, 1.0) * plot.height();
        pos2(x, y)
    };

    let train_l: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, h)| to_pt(i, h.train_loss, max_loss))
        .collect();
    let val_l: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, h)| to_pt(i, h.val_loss, max_loss))
        .collect();
    let val_a: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, h)| to_pt(i, h.val_acc, 1.0))
        .collect();

    p.add(egui::Shape::line(
        train_l,
        Stroke::new(1.5_f32, Color32::from_rgb(90, 180, 255)),
    ));
    p.add(egui::Shape::line(
        val_l,
        Stroke::new(1.5_f32, Color32::from_rgb(255, 165, 70)),
    ));
    p.add(egui::Shape::line(
        val_a,
        Stroke::new(1.5_f32, Color32::from_rgb(90, 235, 140)),
    ));

    p.text(
        pos2(plot.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        "Blue=Train Loss | Orange=Val Loss | Green=Val Acc (0..1)",
        FontId::monospace(10.0),
        Color32::from_rgb(200, 215, 230),
    );
    p.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
}

fn draw_cluster_scatter(ui: &mut Ui, pts: &[ClusterPoint2D]) -> Option<f64> {
    let mut clicked_time = None;
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 200.0), Sense::click());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 16, 24));
    let plot = rect.shrink(14.0);

    if pts.is_empty() {
        p.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "Click 'Index Active Recording' to visualize 2D PCA Call Clusters",
            FontId::proportional(11.5),
            Color32::GRAY,
        );
        return None;
    }

    let min_x = pts.iter().map(|q| q.x).fold(f32::INFINITY, f32::min);
    let max_x = pts.iter().map(|q| q.x).fold(f32::NEG_INFINITY, f32::max);
    let min_y = pts.iter().map(|q| q.y).fold(f32::INFINITY, f32::min);
    let max_y = pts.iter().map(|q| q.y).fold(f32::NEG_INFINITY, f32::max);
    let sx = (max_x - min_x).max(1e-5);
    let sy = (max_y - min_y).max(1e-5);

    let palette = [
        Color32::from_rgb(80, 195, 255),
        Color32::from_rgb(255, 195, 70),
        Color32::from_rgb(100, 235, 145),
        Color32::from_rgb(255, 105, 145),
        Color32::from_rgb(190, 130, 255),
        Color32::from_rgb(255, 140, 80),
    ];

    let click_pos = if resp.clicked() {
        resp.interact_pointer_pos()
    } else {
        None
    };
    for pt in pts {
        let px = plot.left() + ((pt.x - min_x) / sx) * plot.width();
        let py = plot.bottom() - ((pt.y - min_y) / sy) * plot.height();
        let pos = pos2(px, py);
        let col = palette[pt.cluster_id % palette.len()];
        p.circle_filled(pos, 4.0, col);
        if let Some(cp) = click_pos {
            if cp.distance(pos) < 8.0 {
                clicked_time = Some(pt.start_sec);
            }
        }
    }

    p.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_rgb(55, 68, 86)),
        StrokeKind::Inside,
    );
    clicked_time
}
