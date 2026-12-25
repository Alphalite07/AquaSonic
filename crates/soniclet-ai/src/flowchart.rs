use crate::birdnet::{scan_audio_with_onnx, BirdNetScanConfig};
use crate::error::{AiError, AiResult};
use crate::manifest::ModelManifest;
use crate::onnx_runtime::OnnxSession;
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_detect::{
    classify_clicks_pamguard, delay_and_sum_beamform, detect_and_mask_impulses,
    estimate_sperm_whale_ipi, estimate_tdoa_bearing, extract_rocca_50_features,
    identify_click_trains, run_airgun_detector, run_bled, run_fin_whale_index,
    run_fish_chorus_detector, run_gpl_detector, run_right_whale_upsweep_detector,
    run_ship_detector, run_spice_click_detector, run_whistle_and_moan, AirgunConfig, BledConfig,
    ClassifiedClick, DetectionEvent, FinWhaleConfig, FishChorusConfig, GplConfig,
    PamGuardClickPreset, ShipDetectorConfig, SpiceClickConfig, VetoConfig, WhistleContour,
    WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_ltsa_columns, compute_spectrogram, decimate_signal, design_butterworth_sos,
    sosfiltfilt, spectral_gate_wiener, DenoiseConfig, FilterBand, LtsaConfig, LtsaResult,
    SpectrogramConfig, SpectrogramResult, WindowKind,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use web_time::Instant;

/// PAMGuard-style Visual Flowchart Node types — users wire any DSP, Detector, Bearing, or AI chain!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FlowNodeKind {
    AudioInput,
    Decimator { factor: usize },
    BandpassFilter { low_hz: f64, high_hz: f64, order: usize },
    Spectrogram { nfft: usize, overlap_pct: f64 },
    LtsaBuilder { tave_sec: f64, nfft: usize },
    BledDetector { low_hz: f64, high_hz: f64, snr_db: f64, label: String },
    SpiceClick { low_hz: f64, high_hz: f64, mad_mult: f64 },
    PamGuardClickClassifier { preset: PamGuardClickPreset, run_cti: bool },
    WhistleMoan { low_hz: f64, high_hz: f64, snr_db: f64 },
    GplDetector { low_hz: f64, high_hz: f64, nu: f64, thresh_mult: f64 },
    AirgunDetector { low_hz: f64, high_hz: f64, mad_mult: f64 },
    FinWhaleIndex { threshold_db: f64 },
    ShipDetector { snr_db: f64, min_dur_sec: f64 },
    OnnxModel { min_confidence: f32 },
    TdoaBearing { hydrophone_spacing_m: f64, sound_speed_mps: f64 },
    ShrimpVeto { mad_multiplier: f64, attenuation_db: f64 },
    SpectralDenoise { nfft: usize, oversubtraction: f64 },
    RoccaClassifier,
    FishChorus { low_hz: f64, high_hz: f64, snr_db: f64 },
    SpermIpi,
    RightWhaleUpsweep { min_score: f64 },
    Beamformer2D { hydrophone_spacing_m: f64, sound_speed_mps: f64, steering_deg: f64 },
    SelectionSink,
}

impl FlowNodeKind {
    pub fn short_type_name(&self) -> &'static str {
        match self {
            FlowNodeKind::AudioInput => "Audio Input",
            FlowNodeKind::Decimator { .. } => "Decimator",
            FlowNodeKind::BandpassFilter { .. } => "Bandpass Filter",
            FlowNodeKind::Spectrogram { .. } => "Spectrogram (STFT)",
            FlowNodeKind::LtsaBuilder { .. } => "LTSA Builder",
            FlowNodeKind::BledDetector { .. } => "BLED Detector",
            FlowNodeKind::SpiceClick { .. } => "SPICE Clicks",
            FlowNodeKind::PamGuardClickClassifier { .. } => "PAMGuard Click Classifier",
            FlowNodeKind::WhistleMoan { .. } => "PAMGuard Whistle & Moan",
            FlowNodeKind::GplDetector { .. } => "PAMGuard GPL Whale",
            FlowNodeKind::AirgunDetector { .. } => "Triton Airgun",
            FlowNodeKind::FinWhaleIndex { .. } => "Triton FinWhale 20Hz",
            FlowNodeKind::ShipDetector { .. } => "Triton Ship LTSA",
            FlowNodeKind::OnnxModel { .. } => "AI / BirdNET ONNX",
            FlowNodeKind::TdoaBearing { .. } => "Stereo TDOA Bearing",
            FlowNodeKind::ShrimpVeto { .. } => "Snapping-Shrimp Veto",
            FlowNodeKind::SpectralDenoise { .. } => "Wiener Spectral Denoise",
            FlowNodeKind::RoccaClassifier => "ROCCA 50-Feat Classifier",
            FlowNodeKind::FishChorus { .. } => "Fish Chorus Remora",
            FlowNodeKind::SpermIpi => "Sperm Whale Cepstral IPI",
            FlowNodeKind::RightWhaleUpsweep { .. } => "Right Whale Upsweep",
            FlowNodeKind::Beamformer2D { .. } => "2D Delay-Sum Beamformer",
            FlowNodeKind::SelectionSink => "Selection Table Sink",
        }
    }

    pub fn category_color_rgb(&self) -> [u8; 3] {
        match self {
            FlowNodeKind::AudioInput => [52, 152, 219],
            FlowNodeKind::Decimator { .. }
            | FlowNodeKind::BandpassFilter { .. }
            | FlowNodeKind::Spectrogram { .. }
            | FlowNodeKind::LtsaBuilder { .. }
            | FlowNodeKind::ShrimpVeto { .. }
            | FlowNodeKind::SpectralDenoise { .. } => [46, 204, 113],
            FlowNodeKind::OnnxModel { .. } | FlowNodeKind::RoccaClassifier => [155, 89, 182],
            FlowNodeKind::TdoaBearing { .. } | FlowNodeKind::Beamformer2D { .. } => [26, 188, 156],
            FlowNodeKind::SelectionSink => [231, 76, 60],
            _ => [243, 156, 18],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowNode {
    pub id: usize,
    pub title: String,
    pub kind: FlowNodeKind,
    pub pos: [f32; 2],
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowEdge {
    pub from_node: usize,
    pub to_node: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeRunReport {
    pub node_id: usize,
    pub title: String,
    pub elapsed_ms: f64,
    pub items_produced: usize,
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct FlowExecutionResult {
    pub node_reports: Vec<NodeRunReport>,
    pub detections: Vec<DetectionEvent>,
    pub classified_clicks: Vec<ClassifiedClick>,
    pub bearings_time_deg: Vec<(f64, f64, String)>, // (time_sec, bearing_deg, label)
}

/// Complete PAMGuard-style Visual Model & DSP Flowchart DAG (saved as `.sletflow.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowGraph {
    pub name: String,
    pub nodes: Vec<FlowNode>,
    pub edges: Vec<FlowEdge>,
    pub next_id: usize,
}

impl FlowGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            edges: Vec::new(),
            next_id: 1,
        }
    }

    pub fn add_node(&mut self, title: impl Into<String>, kind: FlowNodeKind, pos: [f32; 2]) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.push(FlowNode {
            id,
            title: title.into(),
            kind,
            pos,
            enabled: true,
        });
        id
    }

    pub fn connect(&mut self, from_node: usize, to_node: usize) {
        if from_node != to_node && !self.edges.contains(&FlowEdge { from_node, to_node }) {
            self.edges.push(FlowEdge { from_node, to_node });
        }
    }

    pub fn remove_node(&mut self, id: usize) {
        self.nodes.retain(|n| n.id != id);
        self.edges.retain(|e| e.from_node != id && e.to_node != id);
    }

    /// Preset 1: Complete Marine PAM Pipeline (Whistles + GPL Whales + Clicks + LTSA Ship/FinWhale -> Sink).
    pub fn preset_marine_pam() -> Self {
        let mut g = Self::new("Marine PAM All-in-One Chain");
        let n_in = g.add_node("Audio Input", FlowNodeKind::AudioInput, [40.0, 170.0]);
        let n_filt = g.add_node(
            "Bandpass 50-8000 Hz",
            FlowNodeKind::BandpassFilter { low_hz: 50.0, high_hz: 8000.0, order: 4 },
            [240.0, 90.0],
        );
        let n_spec = g.add_node(
            "STFT (1024)",
            FlowNodeKind::Spectrogram { nfft: 1024, overlap_pct: 50.0 },
            [450.0, 90.0],
        );
        let n_wm = g.add_node(
            "PAMGuard Whistle & Moan",
            FlowNodeKind::WhistleMoan { low_hz: 1500.0, high_hz: 8000.0, snr_db: 8.0 },
            [670.0, 40.0],
        );
        let n_gpl = g.add_node(
            "PAMGuard GPL Whale",
            FlowNodeKind::GplDetector { low_hz: 20.0, high_hz: 500.0, nu: 2.0, thresh_mult: 6.0 },
            [670.0, 145.0],
        );
        let n_click = g.add_node(
            "SPICE Clicks",
            FlowNodeKind::SpiceClick { low_hz: 10_000.0, high_hz: 90_000.0, mad_mult: 12.0 },
            [350.0, 255.0],
        );
        let n_cls = g.add_node(
            "Click Classifier (CTI)",
            FlowNodeKind::PamGuardClickClassifier {
                preset: PamGuardClickPreset::Delphinid,
                run_cti: true,
            },
            [600.0, 255.0],
        );
        let n_sink = g.add_node("Selection Table Sink", FlowNodeKind::SelectionSink, [910.0, 150.0]);

        g.connect(n_in, n_filt);
        g.connect(n_filt, n_spec);
        g.connect(n_spec, n_wm);
        g.connect(n_spec, n_gpl);
        g.connect(n_in, n_click);
        g.connect(n_click, n_cls);
        g.connect(n_wm, n_sink);
        g.connect(n_gpl, n_sink);
        g.connect(n_cls, n_sink);
        g
    }

    /// Preset 2: Beaked Whale Click + Sweep Classifier + Stereo Bearing Localizer.
    pub fn preset_beaked_whale_bearing() -> Self {
        let mut g = Self::new("Beaked Whale Sweep Classifier + Bearing");
        let n_in = g.add_node("Stereo Audio Input", FlowNodeKind::AudioInput, [40.0, 150.0]);
        let n_sp = g.add_node(
            "SPICE 20-60 kHz",
            FlowNodeKind::SpiceClick { low_hz: 20_000.0, high_hz: 60_000.0, mad_mult: 12.0 },
            [250.0, 150.0],
        );
        let n_cls = g.add_node(
            "PAMGuard Beaked Sweep",
            FlowNodeKind::PamGuardClickClassifier {
                preset: PamGuardClickPreset::BeakedWhaleSweep,
                run_cti: true,
            },
            [470.0, 150.0],
        );
        let n_brg = g.add_node(
            "TDOA Bearing (1.5 m)",
            FlowNodeKind::TdoaBearing { hydrophone_spacing_m: 1.5, sound_speed_mps: 1500.0 },
            [700.0, 150.0],
        );
        let n_sink = g.add_node("Selection Table Sink", FlowNodeKind::SelectionSink, [920.0, 150.0]);

        g.connect(n_in, n_sp);
        g.connect(n_sp, n_cls);
        g.connect(n_cls, n_brg);
        g.connect(n_brg, n_sink);
        g
    }

    /// Preset 3: Hybrid BLED + AI ONNX (BirdNET / Custom CNN) Chain.
    pub fn preset_hybrid_ai() -> Self {
        let mut g = Self::new("Hybrid BLED + ONNX AI Pipeline");
        let n_in = g.add_node("Audio Input", FlowNodeKind::AudioInput, [40.0, 150.0]);
        let n_spec = g.add_node(
            "STFT (1024)",
            FlowNodeKind::Spectrogram { nfft: 1024, overlap_pct: 50.0 },
            [270.0, 90.0],
        );
        let n_bled = g.add_node(
            "BLED 500-5000 Hz",
            FlowNodeKind::BledDetector {
                low_hz: 500.0,
                high_hz: 5000.0,
                snr_db: 7.0,
                label: "BioEvent".into(),
            },
            [520.0, 90.0],
        );
        let n_ai = g.add_node(
            "Loaded ONNX / BirdNET",
            FlowNodeKind::OnnxModel { min_confidence: 0.25 },
            [400.0, 220.0],
        );
        let n_sink = g.add_node("Selection Table Sink", FlowNodeKind::SelectionSink, [780.0, 150.0]);

        g.connect(n_in, n_spec);
        g.connect(n_spec, n_bled);
        g.connect(n_in, n_ai);
        g.connect(n_bled, n_sink);
        g.connect(n_ai, n_sink);
        g
    }

    /// Preset 4: Arabian Sea Coastal PAM (Audio -> Shrimp Veto -> Whistle & Moan + ROCCA + SPICE/NBHF -> Sink).
    pub fn preset_arabian_sea_coastal_pam() -> Self {
        let mut g = Self::new("Arabian Sea Coastal PAM (Shrimp Veto + ROCCA + NBHF)");
        let n_in = g.add_node("Coastal Audio Input", FlowNodeKind::AudioInput, [30.0, 160.0]);
        let n_veto = g.add_node(
            "Snapping-Shrimp Veto",
            FlowNodeKind::ShrimpVeto {
                mad_multiplier: 6.0,
                attenuation_db: -40.0,
            },
            [210.0, 160.0],
        );
        let n_spec = g.add_node(
            "STFT (1024)",
            FlowNodeKind::Spectrogram {
                nfft: 1024,
                overlap_pct: 50.0,
            },
            [400.0, 80.0],
        );
        let n_wm = g.add_node(
            "Whistle & Moan (1.5-18 kHz)",
            FlowNodeKind::WhistleMoan {
                low_hz: 1_500.0,
                high_hz: 18_000.0,
                snr_db: 8.0,
            },
            [590.0, 80.0],
        );
        let n_rocca = g.add_node("ROCCA 50-Feature Classifier", FlowNodeKind::RoccaClassifier, [790.0, 80.0]);
        let n_spice = g.add_node(
            "SPICE NBHF (110-145 kHz)",
            FlowNodeKind::SpiceClick {
                low_hz: 110_000.0,
                high_hz: 145_000.0,
                mad_mult: 12.0,
            },
            [440.0, 240.0],
        );
        let n_nbhf = g.add_node(
            "NBHF Porpoise/Kogia Classifier",
            FlowNodeKind::PamGuardClickClassifier {
                preset: PamGuardClickPreset::NbhfPorpoiseKogia,
                run_cti: true,
            },
            [680.0, 240.0],
        );
        let n_sink = g.add_node("Selection Table Sink", FlowNodeKind::SelectionSink, [980.0, 160.0]);

        g.connect(n_in, n_veto);
        g.connect(n_veto, n_spec);
        g.connect(n_spec, n_wm);
        g.connect(n_wm, n_rocca);
        g.connect(n_veto, n_spice);
        g.connect(n_spice, n_nbhf);
        g.connect(n_rocca, n_sink);
        g.connect(n_nbhf, n_sink);
        g
    }

    /// Kahn's algorithm topological sort — guarantees DAG integrity and catches cycles with clear errors!
    pub fn topological_order(&self) -> AiResult<Vec<usize>> {
        let mut in_deg: HashMap<usize, usize> = self.nodes.iter().map(|n| (n.id, 0)).collect();
        let mut adj: HashMap<usize, Vec<usize>> = self.nodes.iter().map(|n| (n.id, Vec::new())).collect();

        for e in &self.edges {
            if in_deg.contains_key(&e.from_node) && in_deg.contains_key(&e.to_node) {
                if let Some(nbrs) = adj.get_mut(&e.from_node) {
                    nbrs.push(e.to_node);
                }
                if let Some(deg) = in_deg.get_mut(&e.to_node) {
                    *deg += 1;
                }
            }
        }

        let mut q: VecDeque<usize> = in_deg
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(&id, _)| id)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(u) = q.pop_front() {
            order.push(u);
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if let Some(d) = in_deg.get_mut(&v) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            q.push_back(v);
                        }
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err(AiError::InvalidInput(
                "Flowchart contains a cycle! Disconnect circular wires before running.".into(),
            ));
        }
        Ok(order)
    }

    /// Execute the entire user-built flowchart cleanly in topological order!
    pub fn execute(
        &self,
        ch0: &[f64],
        ch1: Option<&[f64]>,
        sample_rate: f64,
        loaded_onnx: Option<(&OnnxSession, &ModelManifest)>,
    ) -> AiResult<FlowExecutionResult> {
        let order = self.topological_order()?;
        let node_map: HashMap<usize, &FlowNode> = self.nodes.iter().map(|n| (n.id, n)).collect();

        // Intermediate typed payloads emitted by each node ID
        let mut audio_out: HashMap<usize, (Vec<f64>, f64)> = HashMap::new();
        let mut spec_out: HashMap<usize, SpectrogramResult> = HashMap::new();
        let mut ltsa_out: HashMap<usize, LtsaResult> = HashMap::new();
        let mut raw_clicks_out: HashMap<usize, Vec<soniclet_detect::ClickDetection>> = HashMap::new();
        let mut cls_clicks_out: HashMap<usize, Vec<ClassifiedClick>> = HashMap::new();
        let mut contours_out: HashMap<usize, Vec<WhistleContour>> = HashMap::new();
        let mut events_out: HashMap<usize, Vec<DetectionEvent>> = HashMap::new();

        let mut node_reports = Vec::new();
        let mut all_bearings = Vec::new();
        let mut sink_detections = Vec::new();
        let mut sink_clicks = Vec::new();

        let upstream_ids = |node_id: usize| -> Vec<usize> {
            self.edges
                .iter()
                .filter(|e| e.to_node == node_id)
                .map(|e| e.from_node)
                .collect()
        };

        for nid in order {
            let node = node_map[&nid];
            let t0 = Instant::now();
            if !node.enabled {
                node_reports.push(NodeRunReport {
                    node_id: nid,
                    title: node.title.clone(),
                    elapsed_ms: 0.0,
                    items_produced: 0,
                    status: "Bypassed".into(),
                });
                continue;
            }

            let parents = upstream_ids(nid);
            let get_audio = || -> (Vec<f64>, f64) {
                for &p in &parents {
                    if let Some(a) = audio_out.get(&p) {
                        return a.clone();
                    }
                }
                (ch0.to_vec(), sample_rate)
            };

            let (items, status) = match &node.kind {
                FlowNodeKind::AudioInput => {
                    audio_out.insert(nid, (ch0.to_vec(), sample_rate));
                    (ch0.len(), format!("{} frames @ {:.0} Hz", ch0.len(), sample_rate))
                }
                FlowNodeKind::Decimator { factor } => {
                    let (sig, sr) = get_audio();
                    let (dec, new_sr) = decimate_signal(&sig, sr, (*factor).max(1))
                        .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let len = dec.len();
                    audio_out.insert(nid, (dec, new_sr));
                    (len, format!("Decimated {}x -> {:.0} Hz", factor, new_sr))
                }
                FlowNodeKind::BandpassFilter { low_hz, high_hz, order } => {
                    let (sig, sr) = get_audio();
                    let nyq = sr * 0.5;
                    let hi = high_hz.min(nyq * 0.96);
                    let lo = low_hz.clamp(1.0, hi * 0.85);
                    let sos = design_butterworth_sos(
                        FilterBand::Bandpass { low_hz: lo, high_hz: hi },
                        sr,
                        (*order).clamp(2, 8),
                    )
                    .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let filt = sosfiltfilt(&sos, &sig);
                    let len = filt.len();
                    audio_out.insert(nid, (filt, sr));
                    (len, format!("SOS BP {:.0}-{:.0} Hz", lo, hi))
                }
                FlowNodeKind::Spectrogram { nfft, overlap_pct } => {
                    let (sig, sr) = get_audio();
                    let sp = compute_spectrogram(
                        &sig,
                        sr,
                        &SpectrogramConfig {
                            nfft: (*nfft).clamp(64, 8192),
                            overlap_pct: overlap_pct.clamp(0.0, 95.0),
                            window: WindowKind::TritonHanning,
                            detrend_mean: true,
                            window_len: None,
                        },
                        &CalibrationMode::Uncalibrated,
                        SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
                    )
                    .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let cols = sp.ntime;
                    spec_out.insert(nid, sp);
                    (cols, format!("{} cols x {} bins", cols, nfft / 2 + 1))
                }
                FlowNodeKind::LtsaBuilder { tave_sec, nfft } => {
                    let (sig, sr) = get_audio();
                    let ltsa = compute_ltsa_columns(
                        &sig,
                        sr,
                        &LtsaConfig {
                            tave_sec: tave_sec.max(0.2),
                            nfft: (*nfft).clamp(64, 4096),
                            window: WindowKind::TritonHanning,
                            detrend_mean: true,
                        },
                        &CalibrationMode::Uncalibrated,
                        SampleRepresentation::RawAdcCounts { bits_per_sample: 16 },
                    )
                    .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let cols = ltsa.ntime;
                    ltsa_out.insert(nid, ltsa);
                    (cols, format!("{} LTSA cols", cols))
                }
                FlowNodeKind::BledDetector { low_hz, high_hz, snr_db, label } => {
                    let mut evs = Vec::new();
                    for &p in &parents {
                        if let Some(sp) = spec_out.get(&p) {
                            evs.extend(run_bled(
                                sp,
                                &BledConfig {
                                    low_freq_hz: *low_hz,
                                    high_freq_hz: *high_hz,
                                    snr_threshold_db: *snr_db,
                                    label: label.clone(),
                                    ..Default::default()
                                },
                            ));
                        }
                    }
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} BLED hits", n))
                }
                FlowNodeKind::SpiceClick { low_hz, high_hz, mad_mult } => {
                    let (sig, sr) = get_audio();
                    let clicks = run_spice_click_detector(
                        &sig,
                        sr,
                        &SpiceClickConfig {
                            low_freq_hz: *low_hz,
                            high_freq_hz: *high_hz,
                            tkeo_mad_multiplier: *mad_mult,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let n = clicks.len();
                    events_out.insert(nid, clicks.iter().map(|c| c.event.clone()).collect());
                    raw_clicks_out.insert(nid, clicks);
                    audio_out.insert(nid, (sig, sr));
                    (n, format!("{} clicks", n))
                }
                FlowNodeKind::PamGuardClickClassifier { preset, run_cti } => {
                    let (sig, sr) = get_audio();
                    let mut in_clicks = Vec::new();
                    for &p in &parents {
                        if let Some(c) = raw_clicks_out.get(&p) {
                            in_clicks.extend_from_slice(c);
                        }
                    }
                    let mut cls = classify_clicks_pamguard(&sig, sr, &in_clicks, *preset);
                    let trains = if *run_cti {
                        identify_click_trains(&mut cls, 500.0, 0.25, 3)
                    } else {
                        0
                    };
                    let evs: Vec<DetectionEvent> = cls
                        .iter()
                        .map(|c| {
                            let mut e = c.click.event.clone();
                            e.label = c.species_class.clone();
                            e.detector = "PAMGuard_ClickClassifier".into();
                            e.notes = format!(
                                "ratio={:.1} dB, sweep={:.1} kHz/ms{}",
                                c.test_control_ratio_db,
                                c.sweep_rate_khz_per_ms,
                                c.train_id.map(|t| format!(", train#{}", t)).unwrap_or_default()
                            );
                            e
                        })
                        .collect();
                    let n = cls.len();
                    events_out.insert(nid, evs);
                    cls_clicks_out.insert(nid, cls);
                    (n, format!("{} classified ({} trains)", n, trains))
                }
                FlowNodeKind::WhistleMoan { low_hz, high_hz, snr_db } => {
                    let mut evs = Vec::new();
                    let mut all_contours = Vec::new();
                    for &p in &parents {
                        if let Some(sp) = spec_out.get(&p) {
                            let contours = run_whistle_and_moan(
                                sp,
                                &WhistleMoanConfig {
                                    low_freq_hz: *low_hz,
                                    high_freq_hz: *high_hz,
                                    snr_threshold_db: *snr_db,
                                    ..Default::default()
                                },
                            );
                            evs.extend(contours.iter().map(|c| c.event.clone()));
                            all_contours.extend(contours);
                        }
                    }
                    let n = evs.len();
                    contours_out.insert(nid, all_contours);
                    events_out.insert(nid, evs);
                    (n, format!("{} contours", n))
                }
                FlowNodeKind::GplDetector { low_hz, high_hz, nu, thresh_mult } => {
                    let mut evs = Vec::new();
                    for &p in &parents {
                        if let Some(sp) = spec_out.get(&p) {
                            evs.extend(run_gpl_detector(
                                sp,
                                &GplConfig {
                                    low_freq_hz: *low_hz,
                                    high_freq_hz: *high_hz,
                                    nu: *nu,
                                    threshold_multiplier: *thresh_mult,
                                    ..Default::default()
                                },
                            ));
                        }
                    }
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} GPL calls", n))
                }
                FlowNodeKind::AirgunDetector { low_hz, high_hz, mad_mult } => {
                    let (sig, sr) = get_audio();
                    let evs = run_airgun_detector(
                        &sig,
                        sr,
                        &AirgunConfig {
                            low_freq_hz: *low_hz,
                            high_freq_hz: *high_hz,
                            mad_multiplier: *mad_mult,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| AiError::InvalidInput(e.to_string()))?;
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} airgun shots", n))
                }
                FlowNodeKind::FinWhaleIndex { threshold_db } => {
                    let mut evs = Vec::new();
                    for &p in &parents {
                        if let Some(l) = ltsa_out.get(&p) {
                            evs.extend(
                                run_fin_whale_index(
                                    l,
                                    &FinWhaleConfig {
                                        threshold_db: *threshold_db,
                                        ..Default::default()
                                    },
                                )
                                .bouts,
                            );
                        }
                    }
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} Fin Whale bouts", n))
                }
                FlowNodeKind::ShipDetector { snr_db, min_dur_sec } => {
                    let mut evs = Vec::new();
                    for &p in &parents {
                        if let Some(l) = ltsa_out.get(&p) {
                            evs.extend(run_ship_detector(
                                l,
                                &ShipDetectorConfig {
                                    snr_threshold_db: *snr_db,
                                    min_duration_sec: *min_dur_sec,
                                    ..Default::default()
                                },
                            ));
                        }
                    }
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} ship transits", n))
                }
                FlowNodeKind::OnnxModel { min_confidence } => {
                    if let Some((sess, man)) = loaded_onnx {
                        let (sig, sr) = get_audio();
                        let (evs, _) = scan_audio_with_onnx(
                            &sig,
                            sr,
                            sess,
                            man,
                            &BirdNetScanConfig {
                                min_confidence: *min_confidence,
                                ..Default::default()
                            },
                            None,
                        )?;
                        let n = evs.len();
                        events_out.insert(nid, evs);
                        (n, format!("{} ONNX hits", n))
                    } else {
                        (0, "Skipped (no ONNX model loaded)".into())
                    }
                }
                FlowNodeKind::TdoaBearing { hydrophone_spacing_m, sound_speed_mps } => {
                    let mut evs = Vec::new();
                    let mut clicks = Vec::new();
                    for &p in &parents {
                        if let Some(e) = events_out.get(&p) {
                            evs.extend_from_slice(e);
                        }
                        if let Some(c) = cls_clicks_out.get(&p) {
                            clicks.extend_from_slice(c);
                        }
                    }
                    if let Some(c1) = ch1 {
                        for e in &mut evs {
                            let s0 = (e.start_sec * sample_rate).round() as usize;
                            let s1 = (e.end_sec * sample_rate).round().max(s0 as f64 + 64.0) as usize;
                            let s1 = s1.min(ch0.len().min(c1.len()));
                            if s0 < s1 {
                                if let Some(b) = estimate_tdoa_bearing(
                                    &ch0[s0..s1],
                                    &c1[s0..s1],
                                    sample_rate,
                                    *hydrophone_spacing_m,
                                    *sound_speed_mps,
                                ) {
                                    e.notes.push_str(&format!(" | Bearing={:.1} deg", b.bearing_deg));
                                    all_bearings.push((e.start_sec, b.bearing_deg, e.label.clone()));
                                }
                            }
                        }
                        for c in &mut clicks {
                            let s0 = (c.click.event.start_sec * sample_rate).round() as usize;
                            let s1 = (c.click.event.end_sec * sample_rate).round().max(s0 as f64 + 64.0) as usize;
                            let s1 = s1.min(ch0.len().min(c1.len()));
                            if s0 < s1 {
                                if let Some(b) = estimate_tdoa_bearing(
                                    &ch0[s0..s1],
                                    &c1[s0..s1],
                                    sample_rate,
                                    *hydrophone_spacing_m,
                                    *sound_speed_mps,
                                ) {
                                    c.bearing_deg = Some(b.bearing_deg);
                                }
                            }
                        }
                        let n = all_bearings.len();
                        events_out.insert(nid, evs);
                        cls_clicks_out.insert(nid, clicks);
                        (n, format!("{} bearings computed", n))
                    } else {
                        events_out.insert(nid, evs);
                        cls_clicks_out.insert(nid, clicks);
                        (0, "Mono audio (need 2+ ch for bearing)".into())
                    }
                }
                FlowNodeKind::ShrimpVeto {
                    mad_multiplier,
                    attenuation_db,
                } => {
                    let (sig, sr) = get_audio();
                    let res = detect_and_mask_impulses(
                        &sig,
                        sr,
                        &VetoConfig {
                            mad_multiplier: *mad_multiplier,
                            attenuation_db: *attenuation_db,
                            ..Default::default()
                        },
                    );
                    let blanked = res.impulses_blanked;
                    let rate = res.impulse_rate_hz;
                    audio_out.insert(nid, (res.cleaned_samples, sr));
                    (blanked, format!("{} impulses blanked ({:.1} Hz)", blanked, rate))
                }
                FlowNodeKind::SpectralDenoise {
                    nfft,
                    oversubtraction,
                } => {
                    let (sig, sr) = get_audio();
                    let clean = spectral_gate_wiener(
                        &sig,
                        sr,
                        &DenoiseConfig {
                            nfft: *nfft,
                            oversubtraction: *oversubtraction,
                            ..Default::default()
                        },
                    );
                    let len = clean.len();
                    audio_out.insert(nid, (clean, sr));
                    (len, format!("Wiener denoised (nfft={})", nfft))
                }
                FlowNodeKind::RoccaClassifier => {
                    let mut evs = Vec::new();
                    for &p in &parents {
                        if let Some(contours) = contours_out.get(&p) {
                            for c in contours {
                                let feat = extract_rocca_50_features(c);
                                let mut e = c.event.clone();
                                e.detector = "PAMGuard_ROCCA".into();
                                e.notes.push_str(&format!(
                                    " | ROCCA: f_mean={:.0} Hz, dur={:.2}s, infl={:.0}",
                                    feat.values[4], feat.values[18], feat.values[36]
                                ));
                                evs.push(e);
                            }
                        } else if let Some(parent_evs) = events_out.get(&p) {
                            evs.extend_from_slice(parent_evs);
                        }
                    }
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} ROCCA contours", n))
                }
                FlowNodeKind::FishChorus {
                    low_hz,
                    high_hz,
                    snr_db,
                } => {
                    let (sig, sr) = get_audio();
                    let res = run_fish_chorus_detector(
                        &sig,
                        sr,
                        &FishChorusConfig {
                            low_freq_hz: *low_hz,
                            high_freq_hz: *high_hz,
                            snr_threshold_db: *snr_db,
                            ..Default::default()
                        },
                    );
                    let n = res.events.len();
                    let pr = res.pulse_rate_hz;
                    events_out.insert(nid, res.events);
                    (n, format!("{} chorus bouts (PR={:.1} Hz)", n, pr))
                }
                FlowNodeKind::SpermIpi => {
                    let (sig, sr) = get_audio();
                    let mut click_waves = Vec::new();
                    let half = ((0.012 * sr).round() as usize).clamp(32, 2048);
                    for &p in &parents {
                        if let Some(clicks) = raw_clicks_out.get(&p) {
                            for clk in clicks {
                                let c_idx = (clk.peak_time_sec * sr).round() as usize;
                                let s0 = c_idx.saturating_sub(half / 4);
                                let s1 = (c_idx + half).min(sig.len());
                                if s1 > s0 + 16 {
                                    click_waves.push(sig[s0..s1].to_vec());
                                }
                            }
                        }
                    }
                    if let Some(res) = estimate_sperm_whale_ipi(&click_waves, sr) {
                        let ev = DetectionEvent {
                            start_sec: 0.0,
                            end_sec: sig.len() as f64 / sr.max(1.0),
                            low_freq_hz: 2_000.0,
                            high_freq_hz: 18_000.0,
                            peak_freq_hz: None,
                            snr_db: res.confidence * 20.0,
                            confidence: res.confidence,
                            label: "SpermWhale_IPI".into(),
                            detector: "Soniclet_SpermIPI".into(),
                            notes: format!(
                                "IPI={:.2} ms, Length={:.2} m ({} clicks)",
                                res.ipi_ms, res.body_length_m, res.click_count
                            ),
                        };
                        events_out.insert(nid, vec![ev]);
                        (
                            1,
                            format!("IPI={:.2} ms -> L={:.2} m", res.ipi_ms, res.body_length_m),
                        )
                    } else {
                        (0, "No Sperm Whale clicks for IPI".into())
                    }
                }
                FlowNodeKind::RightWhaleUpsweep { min_score } => {
                    let (sig, sr) = get_audio();
                    let evs = run_right_whale_upsweep_detector(&sig, sr, *min_score);
                    let n = evs.len();
                    events_out.insert(nid, evs);
                    (n, format!("{} upcalls", n))
                }
                FlowNodeKind::Beamformer2D {
                    hydrophone_spacing_m,
                    sound_speed_mps,
                    steering_deg,
                } => {
                    if let Some(c1) = ch1 {
                        let bf = delay_and_sum_beamform(
                            &[ch0, c1],
                            sample_rate,
                            &[0.0, *hydrophone_spacing_m],
                            *steering_deg,
                            *sound_speed_mps,
                        );
                        let len = bf.len();
                        audio_out.insert(nid, (bf, sample_rate));
                        (len, format!("Beamformed @ {:.1} deg", steering_deg))
                    } else {
                        let (sig, sr) = get_audio();
                        let len = sig.len();
                        audio_out.insert(nid, (sig, sr));
                        (len, "Mono passthrough (need 2+ ch)".into())
                    }
                }
                FlowNodeKind::SelectionSink => {
                    for &p in &parents {
                        if let Some(e) = events_out.get(&p) {
                            sink_detections.extend_from_slice(e);
                        }
                        if let Some(c) = cls_clicks_out.get(&p) {
                            sink_clicks.extend_from_slice(c);
                        }
                    }
                    (sink_detections.len(), format!("Collected {} detections", sink_detections.len()))
                }
            };

            node_reports.push(NodeRunReport {
                node_id: nid,
                title: node.title.clone(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                items_produced: items,
                status,
            });
        }

        Ok(FlowExecutionResult {
            node_reports,
            detections: sink_detections,
            classified_clicks: sink_clicks,
            bearings_time_deg: all_bearings,
        })
    }

    pub fn save_json(&self, path: &Path) -> AiResult<()> {
        let s = serde_json::to_string_pretty(self)?;
        std::fs::write(path, s).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    pub fn load_json(path: &Path) -> AiResult<Self> {
        let s = std::fs::read_to_string(path).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(serde_json::from_str(&s)?)
    }
}

#[cfg(test)]
mod flowchart_tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn visual_flowchart_dag_executes_and_rejects_cycles() {
        // 1. Cycle detection guardrail
        let mut cyc = FlowGraph::new("Cycle Test");
        let a = cyc.add_node("A", FlowNodeKind::AudioInput, [0.0, 0.0]);
        let b = cyc.add_node("B", FlowNodeKind::BandpassFilter { low_hz: 100.0, high_hz: 2000.0, order: 4 }, [100.0, 0.0]);
        cyc.connect(a, b);
        cyc.connect(b, a);
        assert!(cyc.topological_order().is_err());

        // 2. Live execution of Beaked Whale + Stereo TDOA Bearing preset!
        let fs = 100_000.0;
        let mut ch0 = vec![0.0f64; 40_000];
        let mut ch1 = vec![0.0f64; 40_000];
        for k in 0..4 {
            let c = 6_000 + k * 8_000;
            for d in -35i32..=35 {
                let t_ms = d as f64 / 100.0;
                let env = (-0.5 * (t_ms / 0.14).powi(2)).exp();
                let val = 1500.0 * env * (2.0 * PI * (36.0 * t_ms + 10.0 * t_ms * t_ms)).cos();
                ch0[(c + d) as usize] = val;
                ch1[(c + d + 50) as usize] = val; // 60 deg bearing!
            }
        }
        let g = FlowGraph::preset_beaked_whale_bearing();
        let res = g.execute(&ch0, Some(&ch1), fs, None).unwrap();
        assert_eq!(res.detections.len(), 4);
        assert_eq!(res.bearings_time_deg.len(), 4);
        assert!((res.bearings_time_deg[0].1 - 60.0).abs() < 2.0);

        // 3. Arabian Sea Coastal PAM preset executes cleanly end-to-end
        let arabian = FlowGraph::preset_arabian_sea_coastal_pam();
        assert!(arabian.topological_order().is_ok());
        let arabian_res = arabian.execute(&ch0, None, fs, None).unwrap();
        assert_eq!(arabian_res.node_reports.len(), arabian.nodes.len());
    }
}