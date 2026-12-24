use aquasonic_ai::run_live_gold_standard_self_test;
use aquasonic_core::{
    load_gold_standard_provenance, DiagnosticLog, GoldStandardProvenance, SelfTestCertificate,
    Subsystem,
};
#[cfg(not(target_arch = "wasm32"))]
use aquasonic_store::{
    export_references_file, export_verification_certificate_json,
    export_verification_certificate_pdf,
};
#[cfg(target_arch = "wasm32")]
use aquasonic_store::render_verification_certificate_pdf_bytes;
use aquasonic_store::{
    format_references_bibtex, format_references_markdown, format_references_ris,
};
use egui::{Color32, CornerRadius, Frame, RichText, Stroke};
use egui_extras::{Column, TableBuilder};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceTab {
    OverviewSelfTest,
    ValidationMethodology,
    Datasets,
    References,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceHubAction {
    None,
    #[allow(dead_code)]
    PopOutHub,
    OpenDossierPdf,
}

pub struct ProvenanceHubState {
    pub provenance: GoldStandardProvenance,
    pub active_tab: ProvenanceTab,
    pub last_certificate: Option<SelfTestCertificate>,
    validation_category_filter: String,
    ref_category_filter: String,
    ref_search: String,
    status_banner: Option<(String, bool)>,
}

impl Default for ProvenanceHubState {
    fn default() -> Self {
        Self::new()
    }
}

impl ProvenanceHubState {
    pub fn new() -> Self {
        Self {
            provenance: load_gold_standard_provenance(),
            active_tab: ProvenanceTab::OverviewSelfTest,
            last_certificate: None,
            validation_category_filter: "All".into(),
            ref_category_filter: "All".into(),
            ref_search: String::new(),
            status_banner: None,
        }
    }

    pub fn open_references_tab(&mut self) {
        self.active_tab = ProvenanceTab::References;
    }

    pub fn run_self_test(&mut self, log: &DiagnosticLog) {
        let cert = run_live_gold_standard_self_test();
        let msg = if cert.all_passed {
            format!(
                "Live Gold-Standard Self-Verification PASSED: {}/{} checks in {:.2} ms ({})",
                cert.passed_count, cert.total_count, cert.total_elapsed_ms, cert.platform
            )
        } else {
            format!(
                "Live Self-Verification completed with attention: {}/{} checks passed in {:.2} ms",
                cert.passed_count, cert.total_count, cert.total_elapsed_ms
            )
        };
        if cert.all_passed {
            log.info(Subsystem::System, msg.clone());
        } else {
            log.warn(Subsystem::System, None, None, msg.clone(), None);
        }
        self.status_banner = Some((msg, cert.all_passed));
        self.last_certificate = Some(cert);
    }

    pub fn render(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        log: &DiagnosticLog,
        accent: Color32,
        is_detached: bool,
    ) -> ProvenanceHubAction {
        let mut action = ProvenanceHubAction::None;

        // Top Executive Provenance Header
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("AquaSonic v1.0.0 (2027) — Gold-Standard Proof & Verification Hub")
                    .strong()
                    .size(16.0)
                    .color(accent),
            );
            ui.add_space(8.0);
            if ui.button("Open Verification Dossier PDF").clicked() {
                action = ProvenanceHubAction::OpenDossierPdf;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if !is_detached && ui.button("Pop Out Hub").clicked() {
                action = ProvenanceHubAction::PopOutHub;
            }
            #[cfg(target_arch = "wasm32")]
            let _ = is_detached;
        });

        ui.label(
            RichText::new(format!(
                "Author: {} • ORCID: {} • Zenodo DOI: {} • Web App: {}",
                self.provenance.author,
                self.provenance.orcid,
                self.provenance.zenodo_doi,
                self.provenance.web_app_url
            ))
            .small()
            .weak(),
        );
        ui.add_space(4.0);

        // Status / Toast Banner
        if let Some((msg, ok)) = self.status_banner.clone() {
            let (bg, border, fg) = if ok {
                (
                    Color32::from_rgba_unmultiplied(22, 101, 52, 60),
                    Color32::from_rgb(34, 197, 94),
                    Color32::from_rgb(134, 239, 172),
                )
            } else {
                (
                    Color32::from_rgba_unmultiplied(127, 29, 29, 65),
                    Color32::from_rgb(239, 68, 68),
                    Color32::from_rgb(252, 165, 165),
                )
            };
            Frame::new()
                .fill(bg)
                .stroke(Stroke::new(1.0_f32, border))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(msg).small().color(fg));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("X").clicked() {
                                self.status_banner = None;
                            }
                        });
                    });
                });
            ui.add_space(4.0);
        }

        // Sub-Tab Selector Bar
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.active_tab,
                ProvenanceTab::OverviewSelfTest,
                "1. Why Gold Standard & Live Self-Test",
            );
            ui.selectable_value(
                &mut self.active_tab,
                ProvenanceTab::ValidationMethodology,
                format!(
                    "2. Validation Results & Methodology ({})",
                    self.provenance.validation_results.len()
                ),
            );
            ui.selectable_value(
                &mut self.active_tab,
                ProvenanceTab::Datasets,
                format!("3. Real-World Datasets ({})", self.provenance.datasets.len()),
            );
            ui.selectable_value(
                &mut self.active_tab,
                ProvenanceTab::References,
                format!(
                    "4. References & Credits ({} Entries)",
                    self.provenance.references.len()
                ),
            );
        });
        ui.separator();

        match self.active_tab {
            ProvenanceTab::OverviewSelfTest => {
                self.render_overview_and_self_test(ui, log, accent);
            }
            ProvenanceTab::ValidationMethodology => {
                self.render_validation_and_methodology(ui, accent);
            }
            ProvenanceTab::Datasets => {
                self.render_datasets_tab(ui, accent);
            }
            ProvenanceTab::References => {
                self.render_references_tab(ui, ctx, log, accent);
            }
        }

        action
    }

    fn render_overview_and_self_test(
        &mut self,
        ui: &mut egui::Ui,
        log: &DiagnosticLog,
        accent: Color32,
    ) {
        egui::ScrollArea::vertical()
            .id_salt("prov_overview_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Live Self-Verification Control Card
                Frame::new()
                    .fill(ui.visuals().faint_bg_color)
                    .stroke(Stroke::new(1.2_f32, accent))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(10.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .button(
                                    RichText::new("▶ Run Live Gold-Standard Self-Verification")
                                        .strong()
                                        .size(14.0)
                                        .color(accent),
                                )
                                .clicked()
                            {
                                self.run_self_test(log);
                            }
                            ui.label(
                                RichText::new(
                                    "Executes 8 live in-memory physics, calibration, filter, detector & ONNX parity checks directly on this machine/browser.",
                                )
                                .small()
                                .weak(),
                            );
                        });

                        if let Some(cert) = self.last_certificate.clone() {
                            ui.add_space(6.0);
                            let (bg, border, text_col, verdict) = if cert.all_passed {
                                (
                                    Color32::from_rgba_unmultiplied(20, 83, 45, 70),
                                    Color32::from_rgb(34, 197, 94),
                                    Color32::from_rgb(74, 222, 128),
                                    "PASSED",
                                )
                            } else {
                                (
                                    Color32::from_rgba_unmultiplied(127, 29, 29, 75),
                                    Color32::from_rgb(239, 68, 68),
                                    Color32::from_rgb(248, 113, 113),
                                    "ATTENTION",
                                )
                            };
                            Frame::new()
                                .fill(bg)
                                .stroke(Stroke::new(1.0_f32, border))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "[{}] {} / {} checks in {:.2} ms | {} | {}",
                                                verdict,
                                                cert.passed_count,
                                                cert.total_count,
                                                cert.total_elapsed_ms,
                                                cert.platform,
                                                cert.timestamp_utc
                                            ))
                                            .strong()
                                            .color(text_col),
                                        );
                                        ui.add_space(4.0);
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.button("Export Certificate PDF").clicked() {
                                                self.export_certificate_pdf_action(&cert, log);
                                            }
                                            if ui.button("Export Certificate JSON").clicked() {
                                                self.export_certificate_json_action(&cert, log);
                                            }
                                        });
                                    });
                                });

                            ui.add_space(6.0);
                            egui::Grid::new("self_test_checks_grid")
                                .striped(true)
                                .num_columns(7)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.strong("#");
                                    ui.strong("Status");
                                    ui.strong("Check");
                                    ui.strong("Measured");
                                    ui.strong("Threshold");
                                    ui.strong("Time");
                                    ui.strong("Detail");
                                    ui.end_row();

                                    for c in &cert.checks {
                                        ui.monospace(format!("{}", c.id));
                                        let (badge_txt, badge_col) = if c.passed {
                                            ("[PASS]", Color32::from_rgb(74, 222, 128))
                                        } else {
                                            ("[FAIL]", Color32::from_rgb(248, 113, 113))
                                        };
                                        ui.label(RichText::new(badge_txt).strong().color(badge_col));
                                        ui.label(RichText::new(&c.name).strong());
                                        ui.monospace(&c.measured);
                                        ui.monospace(&c.threshold);
                                        ui.monospace(format!("{:.2} ms", c.elapsed_ms));
                                        ui.label(RichText::new(&c.detail).small().weak());
                                        ui.end_row();
                                    }
                                });
                        }
                    });

                ui.add_space(10.0);
                ui.label(
                    RichText::new("Six Scientific Metrology Pillars — Why AquaSonic v1.0.0 is Gold Standard")
                        .strong()
                        .size(14.5)
                        .color(accent),
                );
                ui.add_space(4.0);

                // 2-Column Responsive Pillar Scorecard Grid
                let pillars = &self.provenance.pillars;
                for pair in pillars.chunks(2) {
                    ui.columns(pair.len(), |cols| {
                        for (idx, pillar) in pair.iter().enumerate() {
                            Frame::new()
                                .fill(cols[idx].visuals().faint_bg_color)
                                .stroke(Stroke::new(1.0_f32, cols[idx].visuals().widgets.noninteractive.bg_stroke.color))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(10.0)
                                .show(&mut cols[idx], |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new(&pillar.title).strong().size(13.5));
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                Frame::new()
                                                    .fill(Color32::from_rgba_unmultiplied(
                                                        accent.r(),
                                                        accent.g(),
                                                        accent.b(),
                                                        45,
                                                    ))
                                                    .stroke(Stroke::new(1.0_f32, accent))
                                                    .corner_radius(CornerRadius::same(4))
                                                    .inner_margin(egui::Margin::symmetric(6, 2))
                                                    .show(ui, |ui| {
                                                        ui.label(
                                                            RichText::new(&pillar.metric_badge)
                                                                .monospace()
                                                                .small()
                                                                .strong()
                                                                .color(accent),
                                                        );
                                                    });
                                            },
                                        );
                                    });
                                    ui.add_space(3.0);
                                    ui.label(&pillar.summary);
                                    ui.add_space(3.0);
                                    ui.label(
                                        RichText::new(format!("Basis: {}", pillar.standard_or_basis))
                                            .small()
                                            .weak(),
                                    );
                                });
                        }
                    });
                    ui.add_space(6.0);
                }
            });
    }

    fn render_validation_and_methodology(&mut self, ui: &mut egui::Ui, accent: Color32) {
        egui::ScrollArea::vertical()
            .id_salt("prov_validation_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Independent Validation Methodology")
                        .strong()
                        .size(14.5)
                        .color(accent),
                );
                ui.add_space(4.0);

                for step in &self.provenance.methodology {
                    let header = format!("Step {}: {}", step.step_number, step.title);
                    ui.collapsing(header, |ui| {
                        ui.label(RichText::new("Objective:").strong());
                        ui.label(&step.objective);
                        ui.add_space(2.0);
                        ui.label(RichText::new("Protocol:").strong());
                        ui.label(&step.protocol);
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(format!("Pass Criterion: {}", step.pass_criterion))
                                .monospace()
                                .small()
                                .color(Color32::from_rgb(74, 222, 128)),
                        );
                    });
                }

                ui.add_space(10.0);
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Real-Data Cross-Tool Verification Benchmarks ({} Benchmarks)",
                        self.provenance.validation_results.len()
                    ))
                    .strong()
                    .size(14.5)
                    .color(accent),
                );
                ui.add_space(4.0);

                // Category filter pills
                let mut categories: Vec<String> = vec!["All".into()];
                for v in &self.provenance.validation_results {
                    if !categories.iter().any(|c| c == &v.category) {
                        categories.push(v.category.clone());
                    }
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Category:");
                    for cat in &categories {
                        ui.selectable_value(&mut self.validation_category_filter, cat.clone(), cat);
                    }
                });
                ui.add_space(4.0);

                let filtered: Vec<_> = self
                    .provenance
                    .validation_results
                    .iter()
                    .filter(|v| {
                        self.validation_category_filter == "All"
                            || v.category == self.validation_category_filter
                    })
                    .collect();

                ui.push_id("validation_results_table", |ui| {
                    TableBuilder::new(ui)
                        .striped(true)
                        .resizable(true)
                        .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                        .column(Column::initial(115.0))
                        .column(Column::initial(220.0))
                        .column(Column::initial(165.0))
                        .column(Column::initial(160.0))
                        .column(Column::initial(130.0))
                        .column(Column::initial(115.0))
                        .column(Column::initial(75.0))
                        .column(Column::remainder())
                        .header(22.0, |mut h| {
                            for col in [
                                "Category",
                                "Metric",
                                "Reference Tool",
                                "Dataset",
                                "Measured",
                                "Tolerance",
                                "Runtime",
                                "Status",
                            ] {
                                h.col(|ui| {
                                    ui.strong(col);
                                });
                            }
                        })
                        .body(|body| {
                            body.rows(24.0, filtered.len(), |mut row| {
                                let m = filtered[row.index()];
                                row.col(|ui| {
                                    ui.label(RichText::new(&m.category).small().weak());
                                });
                                row.col(|ui| {
                                    ui.label(RichText::new(&m.metric).strong());
                                });
                                row.col(|ui| {
                                    ui.label(&m.reference_tool);
                                });
                                row.col(|ui| {
                                    ui.label(RichText::new(&m.dataset).small());
                                });
                                row.col(|ui| {
                                    ui.monospace(&m.measured_value);
                                });
                                row.col(|ui| {
                                    ui.monospace(&m.tolerance);
                                });
                                row.col(|ui| {
                                    ui.monospace(&m.runtime_ms);
                                });
                                row.col(|ui| {
                                    let pass = m.status.eq_ignore_ascii_case("PASS");
                                    let col = if pass {
                                        Color32::from_rgb(74, 222, 128)
                                    } else {
                                        Color32::from_rgb(248, 113, 113)
                                    };
                                    ui.label(
                                        RichText::new(if pass { "[PASS]" } else { &m.status })
                                            .strong()
                                            .color(col),
                                    );
                                });
                            });
                        });
                });
            });
    }

    fn render_datasets_tab(&self, ui: &mut egui::Ui, accent: Color32) {
        ui.label(
            RichText::new(format!(
                "Open-Access Real-World Acoustic Verification Datasets ({} Datasets)",
                self.provenance.datasets.len()
            ))
            .strong()
            .size(14.5)
            .color(accent),
        );
        ui.label(
            RichText::new(
                "All verification benchmarks run on real marine & terrestrial open-access recordings (DCLDE 2011/2013/2027, NOAA NCEI, Scripps HARP, scikit-maad).",
            )
            .small()
            .weak(),
        );
        ui.add_space(6.0);

        ui.push_id("datasets_table", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(220.0))
                .column(Column::initial(175.0))
                .column(Column::initial(78.0))
                .column(Column::initial(42.0))
                .column(Column::initial(64.0))
                .column(Column::initial(86.0))
                .column(Column::initial(240.0))
                .column(Column::initial(135.0))
                .column(Column::remainder())
                .header(22.0, |mut h| {
                    for col in [
                        "Dataset",
                        "Source",
                        "Rate (Hz)",
                        "Ch",
                        "Dur (s)",
                        "Format",
                        "Species / Content",
                        "Calibration File",
                        "License",
                    ] {
                        h.col(|ui| {
                            ui.strong(col);
                        });
                    }
                })
                .body(|body| {
                    body.rows(28.0, self.provenance.datasets.len(), |mut row| {
                        let d = &self.provenance.datasets[row.index()];
                        row.col(|ui| {
                            ui.label(RichText::new(&d.name).strong().small());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&d.source).small());
                        });
                        row.col(|ui| {
                            ui.monospace(format!("{}", d.sample_rate_hz));
                        });
                        row.col(|ui| {
                            ui.monospace(format!("{}", d.channels));
                        });
                        row.col(|ui| {
                            ui.monospace(format!("{:.2}", d.duration_sec));
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&d.format).small());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&d.species_or_content).small());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&d.calibration_file).small());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&d.license).small().weak());
                        });
                    });
                });
        });
    }

    fn render_references_tab(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        log: &DiagnosticLog,
        accent: Color32,
    ) {
        // Export & Search Toolbar
        ui.horizontal_wrapped(|ui| {
            if ui.button("Export All .bib").clicked() {
                let bib = format_references_bibtex(&self.provenance.references);
                self.export_text_file(
                    "aquasonic_v1_references.bib",
                    "application/x-bibtex",
                    &bib,
                    log,
                );
            }
            if ui.button("Export All .ris").clicked() {
                let ris = format_references_ris(&self.provenance.references);
                self.export_text_file(
                    "aquasonic_v1_references.ris",
                    "application/x-research-info-systems",
                    &ris,
                    log,
                );
            }
            if ui.button("Export All .md").clicked() {
                let md = format_references_markdown(&self.provenance.references);
                self.export_text_file(
                    "aquasonic_v1_references.md",
                    "text/markdown",
                    &md,
                    log,
                );
            }
            ui.separator();
            ui.label("Search:");
            ui.add(
                egui::TextEdit::singleline(&mut self.ref_search)
                    .hint_text("Filter by author, standard, DOI, crate, or title...")
                    .desired_width(260.0),
            );
            if !self.ref_search.is_empty() && ui.small_button("Clear").clicked() {
                self.ref_search.clear();
            }
        });

        // Category Filter Pills
        let cats = [
            "All",
            "AquaSonic",
            "Standards",
            "Papers",
            "Datasets",
            "Software & Crates",
        ];
        ui.horizontal_wrapped(|ui| {
            for c in cats {
                ui.selectable_value(&mut self.ref_category_filter, c.to_string(), c);
            }
        });

        let query = self.ref_search.trim().to_ascii_lowercase();
        let filtered: Vec<_> = self
            .provenance
            .references
            .iter()
            .filter(|r| {
                (self.ref_category_filter == "All" || r.category == self.ref_category_filter)
                    && (query.is_empty()
                        || r.title.to_ascii_lowercase().contains(&query)
                        || r.authors.to_ascii_lowercase().contains(&query)
                        || r.year.to_ascii_lowercase().contains(&query)
                        || r.venue_or_publisher.to_ascii_lowercase().contains(&query)
                        || r.doi_or_url.to_ascii_lowercase().contains(&query)
                        || r.id.to_ascii_lowercase().contains(&query))
            })
            .cloned()
            .collect();

        ui.label(
            RichText::new(format!(
                "Showing {} of {} authoritative references & open-source credits",
                filtered.len(),
                self.provenance.references.len()
            ))
            .small()
            .weak(),
        );
        ui.add_space(4.0);

        egui::ScrollArea::vertical()
            .id_salt("prov_refs_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for r in &filtered {
                    Frame::new()
                        .fill(ui.visuals().faint_bg_color)
                        .stroke(Stroke::new(
                            1.0_f32,
                            ui.visuals().widgets.noninteractive.bg_stroke.color,
                        ))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("[{}]", r.category))
                                        .small()
                                        .strong()
                                        .color(accent),
                                );
                                ui.label(RichText::new(&r.title).strong());
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("Copy BibTeX").clicked() {
                                            ctx.copy_text(r.bibtex.clone());
                                            self.status_banner = Some((
                                                format!("Copied BibTeX for '{}' to clipboard.", r.id),
                                                true,
                                            ));
                                        }
                                        if ui.small_button("Copy APA").clicked() {
                                            ctx.copy_text(r.apa_citation.clone());
                                            self.status_banner = Some((
                                                format!("Copied APA citation for '{}' to clipboard.", r.id),
                                                true,
                                            ));
                                        }
                                    },
                                );
                            });
                            ui.label(
                                RichText::new(format!(
                                    "{} ({}) — {}",
                                    r.authors, r.year, r.venue_or_publisher
                                ))
                                .small(),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "DOI/URL: {} • License: {}",
                                        r.doi_or_url, r.license
                                    ))
                                    .small()
                                    .weak(),
                                );
                            });
                        });
                    ui.add_space(4.0);
                }
            });
    }

    fn export_certificate_pdf_action(
        &mut self,
        cert: &SelfTestCertificate,
        log: &DiagnosticLog,
    ) {
        #[cfg(target_arch = "wasm32")]
        {
            let bytes = render_verification_certificate_pdf_bytes(cert);
            crate::web_bridge::trigger_browser_download(
                "AquaSonic_v1.0.0_Verification_Certificate.pdf",
                "application/pdf",
                &bytes,
            );
            let msg = "Downloaded AquaSonic_v1.0.0_Verification_Certificate.pdf".to_string();
            log.info(Subsystem::Store, msg.clone());
            self.status_banner = Some((msg, true));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("AquaSonic_v1.0.0_Verification_Certificate.pdf")
                .add_filter("PDF Document", &["pdf"])
                .save_file()
            {
                match export_verification_certificate_pdf(cert, &path) {
                    Ok(()) => {
                        let msg = format!("Exported Verification Certificate PDF -> {}", path.display());
                        log.info(Subsystem::Store, msg.clone());
                        self.status_banner = Some((msg, true));
                    }
                    Err(e) => {
                        let msg = format!("Failed to export PDF: {}", e);
                        log.error(Subsystem::Store, Some(path), None, msg.clone(), None);
                        self.status_banner = Some((msg, false));
                    }
                }
            }
        }
    }

    fn export_certificate_json_action(
        &mut self,
        cert: &SelfTestCertificate,
        log: &DiagnosticLog,
    ) {
        #[cfg(target_arch = "wasm32")]
        {
            match serde_json::to_string_pretty(cert) {
                Ok(json) => {
                    crate::web_bridge::trigger_browser_download(
                        "AquaSonic_v1.0.0_Verification_Certificate.json",
                        "application/json",
                        json.as_bytes(),
                    );
                    let msg = "Downloaded AquaSonic_v1.0.0_Verification_Certificate.json".to_string();
                    log.info(Subsystem::Store, msg.clone());
                    self.status_banner = Some((msg, true));
                }
                Err(e) => {
                    let msg = format!("Failed to serialize certificate JSON: {}", e);
                    log.error(Subsystem::Store, None, None, msg.clone(), None);
                    self.status_banner = Some((msg, false));
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("AquaSonic_v1.0.0_Verification_Certificate.json")
                .add_filter("JSON File", &["json"])
                .save_file()
            {
                match export_verification_certificate_json(cert, &path) {
                    Ok(()) => {
                        let msg = format!("Exported Verification Certificate JSON -> {}", path.display());
                        log.info(Subsystem::Store, msg.clone());
                        self.status_banner = Some((msg, true));
                    }
                    Err(e) => {
                        let msg = format!("Failed to export JSON: {}", e);
                        log.error(Subsystem::Store, Some(path), None, msg.clone(), None);
                        self.status_banner = Some((msg, false));
                    }
                }
            }
        }
    }

    fn export_text_file(
        &mut self,
        default_name: &str,
        mime: &str,
        content: &str,
        log: &DiagnosticLog,
    ) {
        #[cfg(target_arch = "wasm32")]
        {
            crate::web_bridge::trigger_browser_download(default_name, mime, content.as_bytes());
            let msg = format!("Downloaded {}", default_name);
            log.info(Subsystem::Store, msg.clone());
            self.status_banner = Some((msg, true));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = mime;
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name(default_name)
                .save_file()
            {
                match export_references_file(content, &path) {
                    Ok(()) => {
                        let msg = format!("Exported references -> {}", path.display());
                        log.info(Subsystem::Store, msg.clone());
                        self.status_banner = Some((msg, true));
                    }
                    Err(e) => {
                        let msg = format!("Failed to export references: {}", e);
                        log.error(Subsystem::Store, Some(path), None, msg.clone(), None);
                        self.status_banner = Some((msg, false));
                    }
                }
            }
        }
    }
}
