use crate::theme::WorkspaceInterface;
use aquasonic_core::{DiagnosticLog, Subsystem};
use egui::{Color32, CornerRadius, Frame, RichText, Stroke};

pub const TUTORIAL_PDF_NAME: &str = "AquaSonic_v1.0.0_Complete_Tutorial.pdf";
pub const DOSSIER_PDF_NAME: &str = "AquaSonic_v1.0.0_Verification_Dossier.pdf";
pub const CHRONICLE_PDF_NAME: &str = "AquaSonic_v1.0.0_Engineering_Chronicle.pdf";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserGuideAction {
    None,
    SwitchWorkspace(WorkspaceInterface),
    LoadDemoClip(usize),
    RunSelfTest,
    #[allow(dead_code)]
    PopOutGuide,
}

#[derive(Clone, Copy)]
struct GuideCallout {
    label: &'static str,
    text: &'static str,
}

#[derive(Clone, Copy)]
struct GuideTryButton {
    label: &'static str,
    action: UserGuideAction,
}

#[derive(Clone, Copy)]
struct GuideSection {
    heading: &'static str,
    body: &'static str,
    code_or_eq: Option<&'static str>,
    callout: Option<GuideCallout>,
}

#[derive(Clone, Copy)]
struct GuideChapter {
    nav_title: &'static str,
    title: &'static str,
    subtitle: &'static str,
    sections: &'static [GuideSection],
    try_buttons: &'static [GuideTryButton],
}

const CHAPTERS: &[GuideChapter] = &[
    GuideChapter {
        nav_title: "1. Quick Start & Workspaces",
        title: "Chapter 1: Quick Start & Workspace Overview",
        subtitle: "Get running in 60 seconds across Desktop (Windows/macOS/Linux) and Live WebAssembly.",
        sections: &[
            GuideSection {
                heading: "Unified Bioacoustics & Marine PAM Workstation",
                body: "AquaSonic v1.0.0 (2027) unifies Scripps Triton (LTSA, .x.wav HARP headers, .tf calibration, Remoras), Cornell Raven Pro (interactive selection boxes, BLED, Raven TSV tables), PAMGuard (SPICE clicks, CTI, Whistle & Moan, Stereo TDOA bearing-time, DL transforms), and BirdNET / Perch ONNX AI workflows in a single MATLAB-independent Rust engine.",
                code_or_eq: None,
                callout: Some(GuideCallout {
                    label: "TIP",
                    text: "Use the top Interface selector to switch between 13 purpose-built workspaces (Studio Pro, Triton 4-Panel, Raven Pro, PAMGuard, LabelVis, Soundscape, Flowchart, AI Studio, 3D Surface, Live Mic, File Inspector, Gold Standard & Proof, User Guide).",
                }),
            },
            GuideSection {
                heading: "3 Real Open-Access Demo Clips Included",
                body: "Click 'Load Demo' in the top toolbar to immediately load real open-access marine or terrestrial recordings without needing local files: (1) Bottlenose Dolphin DCLDE 2011 (192 kHz WAV), (2) Cape Cod Bay Stereo Whale DCLDE 2027 (FLAC), or (3) Forest Bird Chorus (scikit-maad / BirdNET OGG).",
                code_or_eq: Some("Live Web App URLs:\n  ?workspace=triton&demo=1\n  ?workspace=pamguard&demo=2&autorun=1\n  ?workspace=goldstandard&autorun=1"),
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "▶ Load Dolphin Demo (192 kHz)",
                action: UserGuideAction::LoadDemoClip(1),
            },
            GuideTryButton {
                label: "Open Studio Pro",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::StudioPro),
            },
            GuideTryButton {
                label: "Open Triton 4-Panel",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::TritonClassic),
            },
        ],
    },
    GuideChapter {
        nav_title: "2. Audio, HARP & LTSA Files",
        title: "Chapter 2: Opening Audio, HARP .x.wav & LTSA Files",
        subtitle: "Magic-byte container sniffing, 64-bit RF64/W64 support, Scripps HARP UTC timelines, and user-controlled RAM paging.",
        sections: &[
            GuideSection {
                heading: "Universal Audio & Long-Term Spectral Average Support",
                body: "Drag and drop WAV, RF64, W64, FLAC, MP3, OGG, M4A, AIFF, Scripps .x.wav, Triton .ltsa (v1-v4), AquaSonic .ltsa64, or Triton .tf calibration files directly onto the window. AquaSonic inspects binary headers via magic bytes rather than trusting file extensions.",
                code_or_eq: None,
                callout: Some(GuideCallout {
                    label: "LOSSY GUARD",
                    text: "Lossy codecs (MP3, OGG, AAC/M4A) automatically display a red calibration warning banner so relative dB FS measurements are never accidentally cited as calibrated ISO 18405 underwater SPL.",
                }),
            },
            GuideSection {
                heading: "User-Configurable RAM Cache Budget",
                body: "Open 'RAM / Theme' in the top toolbar to adjust your cache budget from 256 MB up to 32 GB (or pick Eco / Balanced / Workstation presets). PagedAudioEngine streams multi-gigabyte recordings smoothly with halo-padded real-time filtering.",
                code_or_eq: None,
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open File Inspector",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::FileInspector),
            },
            GuideTryButton {
                label: "▶ Load Stereo Whale FLAC",
                action: UserGuideAction::LoadDemoClip(2),
            },
        ],
    },
    GuideChapter {
        nav_title: "3. Spectrograms & 3D Surface",
        title: "Chapter 3: Spectrograms, Colormaps & 3D Surface",
        subtitle: "GPU-accelerated STFT spectrograms, linked LTSA zooming, Raven-style selection drawing, and interactive 3D waterfalls.",
        sections: &[
            GuideSection {
                heading: "Interactive Spectrogram Controls",
                body: "Scroll the mouse wheel over the spectrogram to zoom time around the cursor. Drag directly on the spectrogram canvas to log a time-frequency selection box into the Selection Table. Drag vertically on the colorbar to adjust Min/Max dB dynamic range interactively.",
                code_or_eq: Some("STFT Frequency Resolution: df = fs / NFFT\nHop Size: hop = NFFT * (1 - overlap_pct / 100)\nWindows: TritonHanning, HannSymmetric, Hamming, BlackmanHarris, Rectangular"),
                callout: None,
            },
            GuideSection {
                heading: "Glitch-Free 3D Acoustic Surface",
                body: "Switch to the 3D Surface workspace to inspect tonal harmonics and clicks in Shaded Solid, Wireframe Mesh, or Waterfall Slices modes. Drag to orbit yaw/pitch, scroll to zoom, and click Reset Camera at any time.",
                code_or_eq: None,
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open 3D Surface",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::Surface3D),
            },
            GuideTryButton {
                label: "Open Raven Pro View",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::RavenPro),
            },
        ],
    },
    GuideChapter {
        nav_title: "4. Calibration (.tf & ISO 18405)",
        title: "Chapter 4: Calibration — Triton .tf & ISO 18405 / 1683",
        subtitle: "Machine-precision hydrophone transfer function interpolation and full sensor-chain SPL/SEL metrology.",
        sections: &[
            GuideSection {
                heading: "Triton .tf Transfer Functions",
                body: "Load any Scripps HARP .tf table (frequency_Hz vs dB re uPa^2/counts^2) via Open or drag-and-drop. AquaSonic linearly interpolates in-band and linearly extrapolates out-of-band identically to numpy.interp / Triton MATLAB (verified to 1.42e-14 dB).",
                code_or_eq: Some("PSD_cal(f) = PSD_raw(f) + TF(f)   [dB re 1 uPa^2 / Hz]"),
                callout: None,
            },
            GuideSection {
                heading: "ISO 18405:2017 & ISO 1683 Sensor Chain",
                body: "Select Water (p_ref = 1 uPa) or Air (p_ref = 20 uPa) and enter Hydrophone Sensitivity (S_h, dB re V/uPa), Preamp Gain (dB), and ADC Full-Scale Peak Voltage (V_pk). Both normalized full-scale floats and raw 16/24-bit ADC counts yield identical calibrated SPL_rms, SPL_peak, SEL, and Welch PSD.",
                code_or_eq: Some("Offset_dB(FS -> uPa) = 20*log10(V_pk) - Gain_dB - S_h\nSEL = SPL_rms + 10*log10(T_sec)"),
                callout: Some(GuideCallout {
                    label: "VERIFIED",
                    text: "Run Check #2 and Check #3 in the Gold-Standard Proof Hub to verify .tf interpolation and ISO 18405 equivalence live on your machine.",
                }),
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "▶ Run Live Calibration Self-Test",
                action: UserGuideAction::RunSelfTest,
            },
        ],
    },
    GuideChapter {
        nav_title: "5. Zero-Phase Filtering",
        title: "Chapter 5: Zero-Phase Filtering & Anti-Aliased Decimation",
        subtitle: "Exact 0.0-sample group delay FIR filtfilt and extreme marine Butterworth SOS sosfiltfilt.",
        sections: &[
            GuideSection {
                heading: "Halo-Padded Real-Time Filtering",
                body: "Enable Bandpass FIR, Highpass FIR, Lowpass FIR, Bandpass Butterworth SOS, or Notch/Bandstop in the left sidebar. PagedAudioEngine automatically reads symmetric halo padding beyond the viewport boundaries so zero-phase filtering never introduces edge transients when scrolling.",
                code_or_eq: Some("FIR: Windowed-Sinc + forward-backward filtfilt -> 0.0 sample group delay\nIIR: 4th-Order Butterworth Biquad Cascade (SOS) + Gustafsson sosfiltfilt\nVerified stable down to fc/fs = 5e-5 (10 Hz HP @ 200 kHz)"),
                callout: None,
            },
            GuideSection {
                heading: "Anti-Aliased Decimation",
                body: "On Desktop, use the Exports & Decimate sidebar section to decimate high-rate 192-200 kHz HARP recordings by 2x-16x with zero-phase low-pass anti-aliasing and save directly to a new 16-bit WAV file.",
                code_or_eq: None,
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open Studio Pro",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::StudioPro),
            },
        ],
    },
    GuideChapter {
        nav_title: "6. Detectors & PAMGuard",
        title: "Chapter 6: Triton, Raven & PAMGuard Detectors",
        subtitle: "Band-Limited Energy (BLED), GPL, SPICE Clicks, Beaked Whale Sweep Classifier, CTI, Whistle & Moan, Stereo TDOA, and Soundscape Remoras.",
        sections: &[
            GuideSection {
                heading: "Detector Suite & Active Learning Triage",
                body: "Run BLED, Airgun, FinWhale 20 Hz Index, Ship LTSA, Blue Whale B-Call / Fish Kernel matched filters, Cross-Correlation on any selected box, SPICE + PAMGuard Click Classifier (with Click Train Identification & Chinese Whispers clustering), Whistle & Moan, or GPL directly from the sidebar. Every detection lands in the Selection Table where you can press Y (Confirm) or N (Reject) to triage rapidly.",
                code_or_eq: Some("Stereo TDOA Bearing:\n  theta = arccos( (c * tau) / d )\n  c = 1500 m/s (seawater), d = hydrophone spacing (m)"),
                callout: None,
            },
            GuideSection {
                heading: "LabelVis Click QA & Soundscape Percentiles",
                body: "Open LabelVis Click QA to inspect concatenated click spectra, ICI histograms, and sweep rates. Open Soundscape / FinWhale to compute L5-L95 LTSA percentile curves and 20 Hz Fin Whale acoustic indices.",
                code_or_eq: None,
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open PAMGuard View",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::PamGuardModular),
            },
            GuideTryButton {
                label: "Open LabelVis Click QA",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::LabelVisClickQa),
            },
            GuideTryButton {
                label: "Open Soundscape Remoras",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::SoundscapeRemoras),
            },
        ],
    },
    GuideChapter {
        nav_title: "7. Visual Model Flowchart",
        title: "Chapter 7: Visual Model Flowchart Builder (DAG)",
        subtitle: "Build, validate, execute, and save reproducible PAMGuard-style processing pipelines as .aqflow.json graphs.",
        sections: &[
            GuideSection {
                heading: "Node-Based Visual DSP & AI Graph",
                body: "Connect Audio Input -> Bandpass Filter -> BLED / SPICE / Whistle / TDOA / ONNX Classifier -> Selection Output nodes visually. AquaSonic validates topological order via Kahn's algorithm and rejects cyclic graphs before execution.",
                code_or_eq: Some("Save/Load format: *.aqflow.json (versioned DAG schema)\nEvery node reports per-stage execution time and output counts."),
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open Model Flowchart",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::FlowchartBuilder),
            },
        ],
    },
    GuideChapter {
        nav_title: "8. AI Studio & ONNX",
        title: "Chapter 8: AI Studio, Agile Few-Shot & ONNX Runtime",
        subtitle: "Train Pure-Rust Agile MLP or 2D Spectrogram CNN classifiers in milliseconds, export ONNX IR v7, and scan with BirdNET/Perch models.",
        sections: &[
            GuideSection {
                heading: "Zero-Python Native Rust Training + ONNX Parity",
                body: "Use confirmed Selection Table boxes to extract acoustic embeddings, perform vector similarity search, inspect 2D PCA clusters, and train a Pure-Rust Agile MLP or 2D Spectrogram CNN with deployment-aware train/val splits. Export directly to standard ONNX IR v7 (Opset 13) binary models verified to < 3e-8 parity with tract-onnx and Python onnxruntime.",
                code_or_eq: Some("Supported AI Workflows:\n  • BirdNET / Perch ONNX scanner with geo-temporal species filter\n  • PAMGuard DL transforms (AnimalSpot, Koogu, Ketos, SoundClassifier)\n  • Pure-Rust Agile MLP & 2D SpecCNN -> .onnx export"),
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open AI Studio",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::AiStudio),
            },
            GuideTryButton {
                label: "▶ Load Bird Chorus Demo",
                action: UserGuideAction::LoadDemoClip(3),
            },
        ],
    },
    GuideChapter {
        nav_title: "9. Exports, CLI & Reproducibility",
        title: "Chapter 9: Archival Exports, CLI & Reproducibility",
        subtitle: "Export to 9 archival scientific formats, automate batch cruises via aquasonic-cli, and generate signed verification certificates.",
        sections: &[
            GuideSection {
                heading: "Archival Multi-Format Export Suite",
                body: "Export detections and acoustic metrics to Raven Pro TSV (.txt), Audacity Labels, CSV, JSON, SQLite WAL (.sqlite), Excel (.xlsx), pure-Rust PDF 1.4 Analysis Reports, Tethys Detection XML with ITIS taxonomic TSNs, MANTA Hybrid Millidecade (HMS) CSV, and Viridis PNG ImageSets.",
                code_or_eq: Some("# Headless CLI Examples:\naquasonic-cli inspect recording.x.wav\naquasonic-cli detect --method bled --input clip.wav --out raven.txt\naquasonic-cli ltsa --input deployment/ --tave 5 --out cruise.ltsa64"),
                callout: Some(GuideCallout {
                    label: "CITATION",
                    text: "Saravanan, A. (2027). AquaSonic (v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25562296",
                }),
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open Gold Standard & Proof Hub",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::GoldStandardHub),
            },
        ],
    },
    GuideChapter {
        nav_title: "Keyboard Shortcuts & Cheat Sheet",
        title: "Quick Keyboard Shortcuts & Interaction Cheat Sheet",
        subtitle: "Fast acoustic navigation, active-learning triage, and spectrogram manipulation.",
        sections: &[
            GuideSection {
                heading: "Selection Triage & Canvas Gestures",
                body: "Master these shortcuts to review thousands of marine or avian detections per hour without leaving the keyboard or canvas.",
                code_or_eq: Some("Y Key                 -> Confirm selected row & advance to next\nN Key                 -> Reject selected row & advance to next\nMouse Wheel (Spec)    -> Zoom time window around cursor\nLeft-Drag (Spec)      -> Draw new time-frequency Selection Box\nVertical Drag (CBar)  -> Adjust Min/Max dB dynamic range live\nClick Minimap / LTSA  -> Jump main viewport to timestamp\nDrag-and-Drop File    -> Open Audio, .x.wav, .ltsa, .ltsa64, or .tf\nPop Out Windows Menu  -> Detach any panel onto a second monitor (Desktop)"),
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "Open Studio Pro",
                action: UserGuideAction::SwitchWorkspace(WorkspaceInterface::StudioPro),
            },
        ],
    },
    GuideChapter {
        nav_title: "Troubleshooting FAQ",
        title: "Troubleshooting FAQ & Scientific Support",
        subtitle: "Common questions on GPU rendering, WebAssembly limits, calibration warnings, and crash diagnostics.",
        sections: &[
            GuideSection {
                heading: "Q: Why does a red banner appear when I open an MP3 or OGG file?",
                body: "Lossy perceptual codecs alter spectral energy in a signal-dependent way. AquaSonic intentionally flags lossy files as 'Relative dB FS only' to prevent accidental publication of uncalibrated ISO 18405 sound pressure levels. Use lossless WAV, RF64, W64, .x.wav, or FLAC for calibrated metrology.",
                code_or_eq: None,
                callout: None,
            },
            GuideSection {
                heading: "Q: My older laptop GPU fails wgpu — will AquaSonic still run?",
                body: "Yes. On Desktop, AquaSonic automatically falls back from wgpu (DX12/Metal/Vulkan) to OpenGL (glow) and logs a clear notice in the Diagnostics Console. Any unexpected panic writes a diagnostic report under aquasonic_logs/.",
                code_or_eq: None,
                callout: None,
            },
            GuideSection {
                heading: "Q: Why are Pop-Out OS Windows or SQLite export disabled in the Web App?",
                body: "Browsers sandbox WebAssembly inside a single tab with no direct filesystem access. The Web App provides full DSP, Spectrograms, 3D Surface, Detectors, AI Studio, Live 8-Check Self-Test, Certificate PDF/JSON downloads, and BibTeX/RIS/Markdown citation exports. Download the native Desktop build for multi-monitor OS pop-outs, SQLite WAL, Excel .xlsx, and Tethys XML.",
                code_or_eq: None,
                callout: None,
            },
        ],
        try_buttons: &[
            GuideTryButton {
                label: "▶ Run Live 8-Check Self-Test",
                action: UserGuideAction::RunSelfTest,
            },
        ],
    },
];

pub struct UserGuideState {
    selected_chapter: usize,
    search_query: String,
    status_banner: Option<(String, bool)>,
}

impl Default for UserGuideState {
    fn default() -> Self {
        Self::new()
    }
}

impl UserGuideState {
    pub fn new() -> Self {
        Self {
            selected_chapter: 0,
            search_query: String::new(),
            status_banner: None,
        }
    }

    pub fn render(
        &mut self,
        ui: &mut egui::Ui,
        log: &DiagnosticLog,
        accent: Color32,
        is_detached: bool,
    ) -> UserGuideAction {
        let mut action = UserGuideAction::None;

        // Prominent Header Bar with 1-Click PDF Launchers + Search
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("AquaSonic v1.0.0 (2027) — Interactive User Guide & Documentation")
                    .strong()
                    .size(17.0)
                    .color(accent),
            );
            #[cfg(not(target_arch = "wasm32"))]
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !is_detached && ui.button("Pop Out Guide").clicked() {
                    action = UserGuideAction::PopOutGuide;
                }
            });
            #[cfg(target_arch = "wasm32")]
            let _ = is_detached;
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(RichText::new("Open Illustrated Tutorial PDF").strong().color(accent))
                .clicked()
            {
                match open_doc_pdf(TUTORIAL_PDF_NAME, log) {
                    Ok(msg) => self.status_banner = Some((msg, true)),
                    Err(err) => self.status_banner = Some((err, false)),
                }
            }
            if ui.button("Open Verification Dossier PDF").clicked() {
                match open_doc_pdf(DOSSIER_PDF_NAME, log) {
                    Ok(msg) => self.status_banner = Some((msg, true)),
                    Err(err) => self.status_banner = Some((err, false)),
                }
            }
            if ui.button("Open Engineering Chronicle PDF").clicked() {
                match open_doc_pdf(CHRONICLE_PDF_NAME, log) {
                    Ok(msg) => self.status_banner = Some((msg, true)),
                    Err(err) => self.status_banner = Some((err, false)),
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            ui.menu_button("Save PDF Copy...", |ui| {
                if ui.button("Save Illustrated Tutorial PDF...").clicked() {
                    match save_doc_pdf_copy(TUTORIAL_PDF_NAME, log) {
                        Ok(msg) => self.status_banner = Some((msg, true)),
                        Err(err) => self.status_banner = Some((err, false)),
                    }
                    ui.close_menu();
                }
                if ui.button("Save Verification Dossier PDF...").clicked() {
                    match save_doc_pdf_copy(DOSSIER_PDF_NAME, log) {
                        Ok(msg) => self.status_banner = Some((msg, true)),
                        Err(err) => self.status_banner = Some((err, false)),
                    }
                    ui.close_menu();
                }
                if ui.button("Save Engineering Chronicle PDF...").clicked() {
                    match save_doc_pdf_copy(CHRONICLE_PDF_NAME, log) {
                        Ok(msg) => self.status_banner = Some((msg, true)),
                        Err(err) => self.status_banner = Some((err, false)),
                    }
                    ui.close_menu();
                }
            });

            ui.separator();
            ui.label("Search Guide:");
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .hint_text("Search chapters, ISO 18405, SPICE, ONNX, shortcuts...")
                    .desired_width(250.0),
            );
            if !self.search_query.is_empty() && ui.small_button("Clear").clicked() {
                self.search_query.clear();
            }
        });

        // Status banner with calm muted emerald / soft red
        if let Some((msg, ok)) = self.status_banner.clone() {
            ui.add_space(4.0);
            let (bg, border, fg) = if ok {
                (
                    Color32::from_rgba_unmultiplied(16, 85, 55, 55),
                    Color32::from_rgb(16, 185, 129),
                    Color32::from_rgb(167, 243, 208),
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
                .inner_margin(egui::Margin::symmetric(12, 8))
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
        }

        ui.separator();

        // Filter chapters by search query
        let q = self.search_query.trim().to_ascii_lowercase();
        let matching_indices: Vec<usize> = CHAPTERS
            .iter()
            .enumerate()
            .filter(|(_, ch)| chapter_matches(ch, &q))
            .map(|(i, _)| i)
            .collect();

        if !matching_indices.is_empty() && !matching_indices.contains(&self.selected_chapter) {
            self.selected_chapter = matching_indices[0];
        }

        // Clean 2-Column Layout: Left Chapter Navigation + Right Scrollable Content Pane
        let avail_w = ui.available_width();
        let nav_w = (avail_w * 0.25).clamp(200.0, 270.0);

        ui.horizontal_top(|ui| {
            // Left Navigation Column
            ui.allocate_ui_with_layout(
                egui::vec2(nav_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    Frame::new()
                        .fill(ui.visuals().faint_bg_color)
                        .stroke(Stroke::new(
                            1.0_f32,
                            ui.visuals().widgets.noninteractive.bg_stroke.color,
                        ))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new("Chapters & Reference").strong().color(accent));
                            ui.separator();
                            egui::ScrollArea::vertical()
                                .id_salt("guide_nav_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    if matching_indices.is_empty() {
                                        ui.label(RichText::new("No matching chapters.").small().weak());
                                    } else {
                                        for &idx in &matching_indices {
                                            let ch = &CHAPTERS[idx];
                                            let selected = self.selected_chapter == idx;
                                            if ui
                                                .selectable_label(selected, ch.nav_title)
                                                .clicked()
                                            {
                                                self.selected_chapter = idx;
                                            }
                                        }
                                    }
                                });
                        });
                },
            );

            ui.add_space(6.0);

            // Right Content Pane
            ui.vertical(|ui| {
                if matching_indices.is_empty() {
                    ui.label("No guide sections matched your search. Click Clear to view all chapters.");
                    return;
                }
                let ch = &CHAPTERS[self.selected_chapter.min(CHAPTERS.len() - 1)];
                egui::ScrollArea::vertical()
                    .id_salt("guide_content_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(RichText::new(ch.title).strong().size(18.0).color(accent));
                        ui.label(RichText::new(ch.subtitle).weak());
                        ui.add_space(6.0);

                        // "Try This Now" Action Bar
                        if !ch.try_buttons.is_empty() {
                            Frame::new()
                                .fill(Color32::from_rgba_unmultiplied(
                                    accent.r(),
                                    accent.g(),
                                    accent.b(),
                                    28,
                                ))
                                .stroke(Stroke::new(1.0_f32, accent))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("Try This Now:").strong().color(accent));
                                        for btn in ch.try_buttons {
                                            if ui.button(btn.label).clicked() {
                                                action = btn.action;
                                            }
                                        }
                                    });
                                });
                            ui.add_space(8.0);
                        }

                        for sec in ch.sections {
                            Frame::new()
                                .fill(ui.visuals().faint_bg_color)
                                .stroke(Stroke::new(
                                    1.0_f32,
                                    ui.visuals().widgets.noninteractive.bg_stroke.color,
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(10.0)
                                .show(ui, |ui| {
                                    ui.label(RichText::new(sec.heading).strong().size(14.5));
                                    ui.add_space(3.0);
                                    ui.label(sec.body);

                                    if let Some(code) = sec.code_or_eq {
                                        ui.add_space(5.0);
                                        Frame::new()
                                            .fill(ui.visuals().extreme_bg_color)
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(8.0)
                                            .show(ui, |ui| {
                                                ui.label(RichText::new(code).monospace().small());
                                            });
                                    }

                                    if let Some(callout) = sec.callout {
                                        ui.add_space(5.0);
                                        Frame::new()
                                            .fill(Color32::from_rgba_unmultiplied(
                                                accent.r(),
                                                accent.g(),
                                                accent.b(),
                                                22,
                                            ))
                                            .stroke(Stroke::new(1.0_f32, accent))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(6.0)
                                            .show(ui, |ui| {
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.label(
                                                        RichText::new(format!("[{}]", callout.label))
                                                            .strong()
                                                            .small()
                                                            .color(accent),
                                                    );
                                                    ui.label(RichText::new(callout.text).small());
                                                });
                                            });
                                    }
                                });
                            ui.add_space(8.0);
                        }

                        // Chapter Prev / Next Navigation Footer (guaranteed symbols only)
                        ui.horizontal(|ui| {
                            if self.selected_chapter > 0 && ui.button("Previous Chapter").clicked() {
                                self.selected_chapter -= 1;
                            }
                            if self.selected_chapter + 1 < CHAPTERS.len()
                                && ui.button("Next Chapter ▶").clicked()
                            {
                                self.selected_chapter += 1;
                            }
                        });
                    });
            });
        });

        action
    }
}

fn chapter_matches(ch: &GuideChapter, q: &str) -> bool {
    if q.is_empty() {
        return true;
    }
    if ch.nav_title.to_ascii_lowercase().contains(q)
        || ch.title.to_ascii_lowercase().contains(q)
        || ch.subtitle.to_ascii_lowercase().contains(q)
    {
        return true;
    }
    ch.sections.iter().any(|s| {
        s.heading.to_ascii_lowercase().contains(q)
            || s.body.to_ascii_lowercase().contains(q)
            || s.code_or_eq
                .map(|c| c.to_ascii_lowercase().contains(q))
                .unwrap_or(false)
            || s.callout
                .map(|c| c.text.to_ascii_lowercase().contains(q))
                .unwrap_or(false)
    })
}

/// Resolve a bundled PDF inside `docs/` on Desktop (relative to executable or CWD).
#[cfg(not(target_arch = "wasm32"))]
fn resolve_doc_pdf_path(filename: &str) -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut dir_opt = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = dir_opt {
                candidates.push(dir.join("docs").join(filename));
                candidates.push(dir.join(filename));
                dir_opt = dir.parent();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("docs").join(filename));
        candidates.push(cwd.join(filename));
    }
    candidates.into_iter().find(|p| p.exists())
}

/// Open a bundled documentation PDF in the OS PDF viewer (Desktop) or a new browser tab (WASM).
pub fn open_doc_pdf(filename: &str, log: &DiagnosticLog) -> Result<String, String> {
    #[cfg(target_arch = "wasm32")]
    {
        crate::web_bridge::open_url_new_tab(filename);
        let msg = format!("Opened {} in a new browser tab.", filename);
        log.info(Subsystem::System, msg.clone());
        Ok(msg)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(path) = resolve_doc_pdf_path(filename) else {
            let err = format!(
                "Could not locate docs/{}. Ensure the docs/ folder is next to the executable or workspace root.",
                filename
            );
            log.warn(Subsystem::System, None, None, err.clone(), None);
            return Err(err);
        };

        #[cfg(target_os = "windows")]
        let spawn_res = std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.to_string_lossy()])
            .spawn();

        #[cfg(target_os = "macos")]
        let spawn_res = std::process::Command::new("open").arg(&path).spawn();

        #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
        let spawn_res = std::process::Command::new("xdg-open").arg(&path).spawn();

        match spawn_res {
            Ok(_) => {
                let msg = format!("Opened {} in OS PDF viewer.", path.display());
                log.info(Subsystem::System, msg.clone());
                Ok(msg)
            }
            Err(e) => {
                let err = format!("Failed to launch PDF viewer for {}: {}", path.display(), e);
                log.error(Subsystem::System, Some(path), None, err.clone(), None);
                Err(err)
            }
        }
    }
}

/// Copy a bundled documentation PDF to a user-chosen destination on Desktop.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_doc_pdf_copy(filename: &str, log: &DiagnosticLog) -> Result<String, String> {
    let Some(src) = resolve_doc_pdf_path(filename) else {
        let err = format!("Could not locate docs/{} to copy.", filename);
        log.warn(Subsystem::Store, None, None, err.clone(), None);
        return Err(err);
    };
    let Some(dst) = rfd::FileDialog::new()
        .set_file_name(filename)
        .add_filter("PDF Document", &["pdf"])
        .save_file()
    else {
        return Ok("Save cancelled.".into());
    };
    match std::fs::copy(&src, &dst) {
        Ok(_) => {
            let msg = format!("Saved PDF copy -> {}", dst.display());
            log.info(Subsystem::Store, msg.clone());
            Ok(msg)
        }
        Err(e) => {
            let err = format!("Failed to copy PDF to {}: {}", dst.display(), e);
            log.error(Subsystem::Store, Some(dst), None, err.clone(), None);
            Err(err)
        }
    }
}
