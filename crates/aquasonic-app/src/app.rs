use crate::ai_studio::{AiStudioAction, AiStudioState};
use crate::canvas::{
    draw_3d_waterfall_canvas, draw_bearing_time_canvas, draw_labelvis_click_qa, draw_live_vu_meter,
    draw_ltsa_canvas, draw_minimap_scrubber, draw_soundscape_and_finwhale_canvas,
    draw_spectrogram_canvas, draw_waveform_canvas, draw_welch_spectrum_canvas, CanvasAction,
    SelectionDragState, SpectrogramContextAction, Surface3dMode,
};
use crate::colormap::{render_db_matrix_to_image, Colormap};
#[cfg(not(target_arch = "wasm32"))]
use crate::crash;
use crate::flowchart_ui::FlowchartStudioState;
use crate::provenance_ui::{ProvenanceHubAction, ProvenanceHubState, ProvenanceTab};
use crate::theme::{apply_studio_theme, install_studio_fonts, StudioTheme, WorkspaceInterface};
use crate::user_guide_ui::{
    open_doc_pdf, UserGuideAction, UserGuideState, CHRONICLE_PDF_NAME, DOSSIER_PDF_NAME,
    TUTORIAL_PDF_NAME,
};
use aquasonic_ai::{
    run_live_gold_standard_self_test, run_pamguard_dl_pipeline, PamGuardFramework,
    PamGuardTransformConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use aquasonic_audio::save_live_wav_i16;
use aquasonic_audio::{AudioPlayer, LiveAudioInput, PlaybackSettings};
use aquasonic_cache::{
    ActiveFilterSpec, MemoryBudgetConfig, MemoryPreset, PagedAudioEngine, PeakBucket,
    WaveformMipmap,
};
use aquasonic_core::{
    AcousticMedium, CalibrationMode, DiagnosticLog, DiagnosticSeverity, SensorCalibrationChain,
    Subsystem, TransferFunction,
};
use aquasonic_detect::{
    chinese_whispers_cluster_clicks, classify_clicks_pamguard, estimate_tdoa_bearing,
    generate_blue_whale_bcall_template, generate_fish_chorus_template, identify_click_trains,
    run_airgun_detector, run_bled, run_fin_whale_index, run_gpl_detector, run_ship_detector,
    run_spice_click_detector, run_template_match, run_vad_segmenter, run_whistle_and_moan,
    AirgunConfig, BledConfig, ClassifiedClick, FinWhaleConfig, FinWhaleIndexResult, GplConfig,
    PamGuardClickPreset, ShipDetectorConfig, SpiceClickConfig, TemplateMatchConfig, VadConfig,
    WhistleMoanConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use aquasonic_dsp::{compute_decidecade_bands, decimate_signal, export_hybrid_millidecade_csv};
use aquasonic_dsp::{
    compute_ecoacoustic_indices, compute_hybrid_millidecades, compute_ltsa_columns,
    compute_mel_spectrogram, compute_selection_metrics, compute_soundscape_percentiles,
    compute_spectrogram, compute_welch_psd, EcoacousticIndices, FilterBand, LtsaConfig,
    LtsaResult, SelectionMetrics, SoundscapePercentiles, SpectrogramConfig, SpectrogramResult,
    WelchResult, WindowKind,
};
use aquasonic_io::{
    sniff_file, AudioFileHealth, ContainerKind, Ltsa64File, LtsaFile, UniversalAudioSource,
};
#[cfg(not(target_arch = "wasm32"))]
use aquasonic_store::{
    export_audacity_labels, export_csv, export_excel_xlsx, export_json, export_pdf_report,
    export_raven_tsv, export_reproducibility_pack_zip, export_spectrogram_png, export_tethys_xml,
    import_raven_tsv, AnalysisReportBundle, ImageSetColormap, ProjectDatabase, ReproPackInput,
    ReviewStatus, SelectionRecord,
};
#[cfg(target_arch = "wasm32")]
use aquasonic_store::{
    build_reproducibility_pack_zip_bytes, ReproPackInput, ReviewStatus, SelectionRecord,
};
use chrono::Utc;
#[cfg(not(target_arch = "wasm32"))]
use egui::{Color32, RichText, TextureHandle, TextureOptions, ViewportBuilder, ViewportId};
#[cfg(target_arch = "wasm32")]
use egui::{Color32, RichText, TextureHandle, TextureOptions};
use egui_extras::{Column, TableBuilder};
use std::path::PathBuf;
use std::sync::Arc;

/// Cross-platform monotonic clock in milliseconds (native Instant + WASM js_sys::Date).
fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
        ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
}

fn ui_is_dark(theme: StudioTheme) -> bool {
    theme != StudioTheme::RavenDaylight
}

fn format_hms_ms(sec: f64) -> String {
    let s = sec.max(0.0);
    let total_ms = (s * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let secs = total_s % 60;
    let mins = (total_s / 60) % 60;
    let hrs = total_s / 3600;
    format!("{:02}:{:02}:{:02}.{:03}", hrs, mins, secs, ms)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomDockTab {
    Console,
    SelectionTable,
    MetricsAndCache,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiFilterKind {
    Off,
    BandpassFir,
    HighpassFir,
    LowpassFir,
    BandpassButterworth,
    NotchBandstop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiCalKind {
    Uncalibrated,
    TritonTf,
    IsoSensorChain,
}

/// Independent Native OS Multi-Window Detach Flags (drag any panel onto another monitor!).
#[derive(Debug, Default, Clone, Copy)]
struct DetachedWindows {
    spectrogram: bool,
    ltsa: bool,
    surface_3d: bool,
    #[cfg(not(target_arch = "wasm32"))]
    flowchart: bool,
    labelvis: bool,
    bearing: bool,
    #[cfg(not(target_arch = "wasm32"))]
    ai_studio: bool,
    console: bool,
    gold_standard: bool,
    user_guide: bool,
}

pub struct AquaSonicApp {
    // Core diagnostics, theme, workspace & user RAM budget
    log: DiagnosticLog,
    renderer_name: String,
    prior_crash_log: Option<PathBuf>,
    theme: StudioTheme,
    workspace: WorkspaceInterface,
    mem_cfg: MemoryBudgetConfig,
    show_settings_window: bool,
    show_shortcuts_modal: bool,
    show_sidebar: bool,
    detached: DetachedWindows,
    last_dsp_ms: f64,
    last_dsp_label: &'static str,

    // Active loaded media
    pager: Option<PagedAudioEngine>,
    mipmap: Option<WaveformMipmap>,
    minimap_buckets: Vec<PeakBucket>,
    health: Option<AudioFileHealth>,
    active_channel: usize,

    // Computed scientific views
    ltsa: Option<LtsaResult>,
    spec: Option<SpectrogramResult>,
    mel_db: Option<Vec<f32>>,
    welch: Option<WelchResult>,
    window_metrics: Option<SelectionMetrics>,
    window_eco: Option<EcoacousticIndices>,
    waveform_buckets: Vec<PeakBucket>,
    soundscape_pct: Option<SoundscapePercentiles>,
    fin_whale_res: Option<FinWhaleIndexResult>,
    classified_clicks: Vec<ClassifiedClick>,
    bearings_bt: Vec<(f64, f64, String)>,

    // GPU textures
    ltsa_tex: Option<TextureHandle>,
    spec_tex: Option<TextureHandle>,
    mel_tex: Option<TextureHandle>,
    live_tex: Option<TextureHandle>,
    dirty_dsp: bool,
    dirty_textures: bool,

    // Viewport & Display parameters
    dock_tab: BottomDockTab,
    dock_open: bool,
    view_start_sec: f64,
    view_span_sec: f64,
    spec_cfg: SpectrogramConfig,
    ltsa_tave_sec: f64,
    colormap: Colormap,
    min_db: f32,
    max_db: f32,
    brightness_db: f32,
    contrast_pct: f32,
    log_freq: bool,
    show_harmonics: bool,
    n_mels: usize,
    hover_time: Option<f64>,
    sel_drag: SelectionDragState,

    // Glitch-Free 3D Surface state
    surface_3d_mode: Surface3dMode,
    yaw_3d: f32,
    pitch_3d: f32,
    zoom_3d: f32,
    pan_3d: [f32; 2],

    // Real-time Halo-Padded Filter
    filter_kind: UiFilterKind,
    filter_low_hz: f64,
    filter_high_hz: f64,
    filter_order: usize,

    // Calibration (Triton .tf + ISO 18405/1683)
    cal_kind: UiCalKind,
    medium: AcousticMedium,
    loaded_tf: Option<TransferFunction>,
    iso_chain: SensorCalibrationChain,

    // Detectors & PAMGuard settings
    det_low_hz: f64,
    det_high_hz: f64,
    det_snr_db: f64,
    pamguard_click_preset: PamGuardClickPreset,
    pamguard_dl_fw: PamGuardFramework,
    tdoa_spacing_m: f64,
    tdoa_sound_speed: f64,
    #[cfg(not(target_arch = "wasm32"))]
    decimate_factor: usize,
    new_sel_label: String,

    // Selection Table & Sub-Studios
    selections: Vec<SelectionRecord>,
    selected_row: Option<usize>,
    ai_studio: AiStudioState,
    flowchart_studio: FlowchartStudioState,
    provenance_hub: ProvenanceHubState,
    user_guide: UserGuideState,

    // Playback + Live Real-Time Input Capture
    player: AudioPlayer,
    playback_settings: PlaybackSettings,
    live_input: LiveAudioInput,

    // Console filters
    show_info: bool,
    show_warn: bool,
    show_err: bool,

    // WebAssembly lazy-fetch & file-picker channel
    #[cfg(target_arch = "wasm32")]
    web_tx: std::sync::mpsc::Sender<Result<crate::web_bridge::WebLoadedFile, String>>,
    #[cfg(target_arch = "wasm32")]
    web_rx: std::sync::mpsc::Receiver<Result<crate::web_bridge::WebLoadedFile, String>>,
    #[cfg(target_arch = "wasm32")]
    web_autoload_started: bool,
    #[cfg(target_arch = "wasm32")]
    web_autorun_pending: bool,
}

impl AquaSonicApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        log: DiagnosticLog,
        renderer_name: String,
    ) -> Self {
        #[allow(unused_mut)]
        let mut theme = StudioTheme::ObsidianStudio;
        #[allow(unused_mut)]
        let mut workspace = WorkspaceInterface::StudioPro;
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(t) = crate::web_bridge::read_url_query_param("theme") {
                theme = match t.as_str() {
                    "light" => StudioTheme::RavenDaylight,
                    "night" => StudioTheme::ShipBridgeNightWatch,
                    "ocean" => StudioTheme::TritonDeepOcean,
                    _ => StudioTheme::ObsidianStudio,
                };
            }
            if let Some(w) = crate::web_bridge::read_url_query_param("workspace") {
                workspace = match w.as_str() {
                    "triton" => WorkspaceInterface::TritonClassic,
                    "raven" => WorkspaceInterface::RavenPro,
                    "pamguard" => WorkspaceInterface::PamGuardModular,
                    "labelvis" => WorkspaceInterface::LabelVisClickQa,
                    "soundscape" => WorkspaceInterface::SoundscapeRemoras,
                    "flowchart" => WorkspaceInterface::FlowchartBuilder,
                    "ai" => WorkspaceInterface::AiStudio,
                    "surface3d" => WorkspaceInterface::Surface3D,
                    "live" => WorkspaceInterface::LiveRealtime,
                    "inspector" => WorkspaceInterface::FileInspector,
                    "goldstandard" | "proof" | "provenance" => WorkspaceInterface::GoldStandardHub,
                    "guide" | "help" => WorkspaceInterface::UserGuide,
                    _ => WorkspaceInterface::StudioPro,
                };
            }
        }
        install_studio_fonts(&cc.egui_ctx);
        apply_studio_theme(&cc.egui_ctx, theme);
        let mem_cfg = MemoryBudgetConfig::auto_detect();
        #[cfg(not(target_arch = "wasm32"))]
        let prior_crash_log = crash::find_latest_crash_log();
        #[cfg(target_arch = "wasm32")]
        let prior_crash_log: Option<PathBuf> = None;

        if let Some(ref p) = prior_crash_log {
            log.warn(
                Subsystem::System,
                Some(p.clone()),
                None,
                "Detected crash log from a previous session.",
                Some("Review or share the crash log inside aquasonic_logs/.".into()),
            );
        }
        log.info(
            Subsystem::System,
            format!(
                "AquaSonic v1.0.0 (2027) ready | GPU: {} | System RAM: {} MB | Cache Budget: {} MB",
                renderer_name, mem_cfg.system_ram_mb, mem_cfg.total_budget_mb
            ),
        );

        #[cfg(target_arch = "wasm32")]
        let (web_tx, web_rx) = std::sync::mpsc::channel();
        #[cfg(target_arch = "wasm32")]
        let web_autorun_pending = crate::web_bridge::read_url_query_param("autorun").is_some();

        #[allow(unused_mut)]
        let mut provenance_hub = ProvenanceHubState::new();
        #[cfg(target_arch = "wasm32")]
        if workspace == WorkspaceInterface::GoldStandardHub && web_autorun_pending {
            provenance_hub.run_self_test(&log);
        }

        Self {
            log,
            renderer_name,
            prior_crash_log,
            theme,
            workspace,
            mem_cfg,
            show_settings_window: false,
            show_shortcuts_modal: false,
            show_sidebar: true,
            detached: DetachedWindows::default(),
            last_dsp_ms: 0.0,
            last_dsp_label: "DSP",
            pager: None,
            mipmap: None,
            minimap_buckets: Vec::new(),
            health: None,
            active_channel: 0,
            ltsa: None,
            spec: None,
            mel_db: None,
            welch: None,
            window_metrics: None,
            window_eco: None,
            waveform_buckets: Vec::new(),
            soundscape_pct: None,
            fin_whale_res: None,
            classified_clicks: Vec::new(),
            bearings_bt: Vec::new(),
            ltsa_tex: None,
            spec_tex: None,
            mel_tex: None,
            live_tex: None,
            dirty_dsp: false,
            dirty_textures: false,
            dock_tab: BottomDockTab::Console,
            dock_open: true,
            view_start_sec: 0.0,
            view_span_sec: 12.0,
            spec_cfg: SpectrogramConfig::default(),
            ltsa_tave_sec: 5.0,
            colormap: Colormap::Viridis,
            min_db: -40.0,
            max_db: 60.0,
            brightness_db: 0.0,
            contrast_pct: 100.0,
            log_freq: false,
            show_harmonics: false,
            n_mels: 128,
            hover_time: None,
            sel_drag: SelectionDragState::default(),
            surface_3d_mode: Surface3dMode::ShadedSolid,
            yaw_3d: 0.65,
            pitch_3d: 0.55,
            zoom_3d: 1.0,
            pan_3d: [0.0, 0.0],
            filter_kind: UiFilterKind::Off,
            filter_low_hz: 100.0,
            filter_high_hz: 4000.0,
            filter_order: 64,
            cal_kind: UiCalKind::Uncalibrated,
            medium: AcousticMedium::Water,
            loaded_tf: None,
            iso_chain: SensorCalibrationChain {
                medium: AcousticMedium::Water,
                sensitivity_db_re_v_per_upa: -175.0,
                preamp_gain_db: 20.0,
                adc_v_peak: 2.5,
            },
            det_low_hz: 500.0,
            det_high_hz: 4000.0,
            det_snr_db: 8.0,
            pamguard_click_preset: PamGuardClickPreset::BeakedWhaleSweep,
            pamguard_dl_fw: PamGuardFramework::AnimalSpot,
            tdoa_spacing_m: 1.5,
            tdoa_sound_speed: 1500.0,
            #[cfg(not(target_arch = "wasm32"))]
            decimate_factor: 2,
            new_sel_label: "Call".into(),
            selections: Vec::new(),
            selected_row: None,
            ai_studio: AiStudioState::default(),
            flowchart_studio: FlowchartStudioState::default(),
            provenance_hub,
            user_guide: UserGuideState::new(),
            player: AudioPlayer::new(),
            playback_settings: PlaybackSettings::default(),
            live_input: LiveAudioInput::new(),
            show_info: true,
            show_warn: true,
            show_err: true,
            #[cfg(target_arch = "wasm32")]
            web_tx,
            #[cfg(target_arch = "wasm32")]
            web_rx,
            #[cfg(target_arch = "wasm32")]
            web_autoload_started: false,
            #[cfg(target_arch = "wasm32")]
            web_autorun_pending,
        }
    }

    fn active_calibration(&self) -> CalibrationMode {
        match self.cal_kind {
            UiCalKind::Uncalibrated => CalibrationMode::Uncalibrated,
            UiCalKind::TritonTf => match &self.loaded_tf {
                Some(tf) => CalibrationMode::TritonTf { tf: tf.clone(), medium: self.medium },
                None => CalibrationMode::Uncalibrated,
            },
            UiCalKind::IsoSensorChain => {
                let mut c = self.iso_chain;
                c.medium = self.medium;
                CalibrationMode::SensorChain(c)
            }
        }
    }

    fn active_filter(&self) -> Option<ActiveFilterSpec> {
        let nyq = self.pager.as_ref().map(|p| p.source.meta.sample_rate as f64 * 0.5).unwrap_or(24_000.0);
        let lo = self.filter_low_hz.clamp(1.0, (nyq - 2.0).max(2.0));
        let hi = self.filter_high_hz.clamp(lo + 1.0, (nyq - 0.5).max(lo + 1.0));
        match self.filter_kind {
            UiFilterKind::Off => None,
            UiFilterKind::BandpassFir => Some(ActiveFilterSpec::ZeroPhaseFir { band: FilterBand::Bandpass { low_hz: lo, high_hz: hi }, order: self.filter_order }),
            UiFilterKind::HighpassFir => Some(ActiveFilterSpec::ZeroPhaseFir { band: FilterBand::Highpass { cutoff_hz: lo }, order: self.filter_order }),
            UiFilterKind::LowpassFir => Some(ActiveFilterSpec::ZeroPhaseFir { band: FilterBand::Lowpass { cutoff_hz: hi }, order: self.filter_order }),
            UiFilterKind::BandpassButterworth => Some(ActiveFilterSpec::ZeroPhaseButterworth { band: FilterBand::Bandpass { low_hz: lo, high_hz: hi }, order: 4 }),
            UiFilterKind::NotchBandstop => Some(ActiveFilterSpec::ZeroPhaseFir { band: FilterBand::Bandstop { low_hz: lo, high_hz: hi }, order: self.filter_order }),
        }
    }

    fn open_path(&mut self, path: PathBuf) {
        self.player.stop();
        if path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("tf")).unwrap_or(false) {
            match TransferFunction::from_file(&path) {
                Ok(tf) => {
                    self.log.info(Subsystem::Dsp, format!("Loaded Triton .tf '{}' ({} points)", tf.name, tf.freqs_hz.len()));
                    self.loaded_tf = Some(tf);
                    self.cal_kind = UiCalKind::TritonTf;
                    self.dirty_dsp = true;
                }
                Err(e) => {
                    self.log.error(Subsystem::Dsp, Some(path), None, e.to_string(), None);
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::Console;
                }
            }
            return;
        }

        match sniff_file(&path) {
            Ok(ContainerKind::Ltsa) => {
                if let Ok(lf) = LtsaFile::read(&path) {
                    let nfreq = lf.header.nfreq();
                    let ntime = lf.data_db_i8.len() / nfreq.max(1);
                    let freqs_hz = (0..nfreq).map(|k| k as f64 * lf.header.sample_rate as f64 / lf.header.nfft as f64).collect();
                    let times_sec = (0..ntime).map(|t| (t as f64 + 0.5) * lf.header.tave_sec as f64).collect();
                    let data_db_f32 = lf.data_db_i8.iter().map(|&v| v as f32).collect();
                    self.ltsa = Some(LtsaResult { freqs_hz, times_sec, nfreq, ntime, data_db_f32, data_db_i8: lf.data_db_i8 });
                    self.dirty_textures = true;
                    self.log.info(Subsystem::Io, format!("Opened Triton .ltsa v{} ({} cols)", lf.header.version, ntime));
                }
                return;
            }
            Ok(ContainerKind::Ltsa64) => {
                if let Ok(lf) = Ltsa64File::read(&path) {
                    let nfreq = lf.header.nfreq as usize;
                    let ntime = lf.data_db_f32.len() / nfreq.max(1);
                    let freqs_hz = (0..nfreq).map(|k| k as f64 * lf.header.sample_rate as f64 / lf.header.nfft as f64).collect();
                    let times_sec = (0..ntime).map(|t| (t as f64 + 0.5) * lf.header.tave_sec).collect();
                    let data_db_i8 = lf.data_db_f32.iter().map(|&v| v.round().clamp(-128.0, 127.0) as i8).collect();
                    self.ltsa = Some(LtsaResult { freqs_hz, times_sec, nfreq, ntime, data_db_f32: lf.data_db_f32, data_db_i8 });
                    self.dirty_textures = true;
                    self.log.info(Subsystem::Io, format!("Opened AquaSonic .ltsa64 ({} cols)", ntime));
                }
                return;
            }
            Err(e) => {
                self.log.error(Subsystem::Io, Some(path), None, e.to_string(), None);
                self.dock_open = true;
                self.dock_tab = BottomDockTab::Console;
                return;
            }
            _ => {}
        }

        match UniversalAudioSource::open(&path, &self.log) {
            Ok(src) => {
                let dur = src.meta.duration_sec.max(0.01);
                let nyq = src.meta.sample_rate as f64 * 0.5;
                let health = src.inspect_health().ok();
                let mm = WaveformMipmap::build_streaming(&src, 0).ok();
                self.minimap_buckets = mm.as_ref().map(|m| m.query_envelope(0, src.meta.total_frames, 700)).unwrap_or_default();
                let pager = PagedAudioEngine::with_memory_config(Arc::new(src), &self.mem_cfg);

                self.view_start_sec = 0.0;
                self.view_span_sec = dur.min(15.0);
                self.active_channel = 0;
                self.filter_low_hz = (nyq * 0.05).max(10.0);
                self.filter_high_hz = (nyq * 0.45).max(self.filter_low_hz + 50.0);
                self.det_low_hz = (nyq * 0.05).max(20.0);
                self.det_high_hz = (nyq * 0.40).max(self.det_low_hz + 50.0);
                self.pager = Some(pager);
                self.mipmap = mm;
                self.health = health;
                self.recompute_overview_ltsa();
                self.dirty_dsp = true;
            }
            Err(e) => {
                self.log.error(Subsystem::Io, Some(path), None, format!("Failed to open audio: {}", e), None);
                self.dock_open = true;
                self.dock_tab = BottomDockTab::Console;
            }
        }
    }

    fn open_audio_bytes(&mut self, name: String, bytes: Vec<u8>) {
        self.player.stop();
        if name.to_ascii_lowercase().ends_with(".tf") {
            let text = String::from_utf8_lossy(&bytes);
            match TransferFunction::from_str_table(&name, &text) {
                Ok(tf) => {
                    self.log.info(Subsystem::Dsp, format!("Loaded Triton .tf '{}' ({} points)", tf.name, tf.freqs_hz.len()));
                    self.loaded_tf = Some(tf);
                    self.cal_kind = UiCalKind::TritonTf;
                    self.dirty_dsp = true;
                }
                Err(e) => {
                    self.log.error(Subsystem::Dsp, Some(PathBuf::from(&name)), None, e.to_string(), None);
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::Console;
                }
            }
            return;
        }
        match UniversalAudioSource::from_bytes(&name, bytes, &self.log) {
            Ok(src) => {
                let dur = src.meta.duration_sec.max(0.01);
                let nyq = src.meta.sample_rate as f64 * 0.5;
                let health = src.inspect_health().ok();
                let mm = WaveformMipmap::build_streaming(&src, 0).ok();
                self.minimap_buckets = mm.as_ref().map(|m| m.query_envelope(0, src.meta.total_frames, 700)).unwrap_or_default();
                let pager = PagedAudioEngine::with_memory_config(Arc::new(src), &self.mem_cfg);

                self.view_start_sec = 0.0;
                self.view_span_sec = dur.min(15.0);
                self.active_channel = 0;
                self.filter_low_hz = (nyq * 0.05).max(10.0);
                self.filter_high_hz = (nyq * 0.45).max(self.filter_low_hz + 50.0);
                self.det_low_hz = (nyq * 0.05).max(20.0);
                self.det_high_hz = (nyq * 0.40).max(self.det_low_hz + 50.0);
                self.pager = Some(pager);
                self.mipmap = mm;
                self.health = health;
                self.recompute_overview_ltsa();
                self.dirty_dsp = true;
            }
            Err(e) => {
                self.log.error(Subsystem::Io, Some(PathBuf::from(&name)), None, format!("Failed to open audio: {}", e), None);
                self.dock_open = true;
                self.dock_tab = BottomDockTab::Console;
            }
        }
    }

    fn load_demo_clip(&mut self, idx: usize, ctx: &egui::Context) {
        let (rel, name) = match idx {
            1 => ("demo/01_bottlenose_dolphin_dclde2011.wav", "01_bottlenose_dolphin_dclde2011.wav"),
            2 => ("demo/02_cape_cod_whale_stereo_dclde2027.flac", "02_cape_cod_whale_stereo_dclde2027.flac"),
            _ => ("demo/03_forest_bird_chorus_maad.ogg", "03_forest_bird_chorus_maad.ogg"),
        };
        #[cfg(target_arch = "wasm32")]
        {
            self.log.info(Subsystem::Io, format!("Fetching real demo clip '{}'...", name));
            crate::web_bridge::fetch_demo_clip(
                rel.to_string(),
                name.to_string(),
                self.web_tx.clone(),
                ctx.clone(),
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = ctx;
            let candidates = [PathBuf::from("assets").join(rel), PathBuf::from(rel)];
            if let Some(found) = candidates.into_iter().find(|p| p.exists()) {
                self.open_path(found);
            } else {
                self.log.warn(Subsystem::Io, None, None, format!("Demo clip '{}' not found in assets/demo/.", name), None);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn run_autorun_for_workspace(&mut self) {
        match self.workspace {
            WorkspaceInterface::StudioPro | WorkspaceInterface::RavenPro => {
                self.run_detector("BLED");
            }
            WorkspaceInterface::LabelVisClickQa => {
                self.run_detector("SPICE_PAMGUARD");
            }
            WorkspaceInterface::PamGuardModular => {
                self.run_detector("WHISTLE");
                if let Some(ref pager) = self.pager {
                    let sr = pager.source.meta.sample_rate as f64;
                    let nch = pager.source.meta.num_channels as usize;
                    if nch >= 2 {
                        let win_s = 1.0;
                        let win_f = (win_s * sr).round() as usize;
                        let total_s = self.view_span_sec.min(pager.source.meta.duration_sec);
                        let steps = (total_s / 0.5).floor().clamp(1.0, 40.0) as usize;
                        self.bearings_bt.clear();
                        for i in 0..steps {
                            let t = i as f64 * 0.5;
                            let s0 = (t * sr).round() as u64;
                            if let (Ok(c0), Ok(c1)) = (
                                pager.read_cached_window(0, s0, win_f),
                                pager.read_cached_window(1, s0, win_f),
                            ) {
                                if let Some(b) = estimate_tdoa_bearing(&c0, &c1, sr, 5.0, 1500.0) {
                                    self.bearings_bt.push((t, b.bearing_deg, format!("TDOA ({:.2})", b.correlation_peak)));
                                }
                            }
                        }
                    }
                }
            }
            WorkspaceInterface::FlowchartBuilder => {
                if let Some(ref pager) = self.pager {
                    let sr = pager.source.meta.sample_rate as f64;
                    let frames = ((self.view_span_sec * sr).round() as usize).min(self.mem_cfg.max_viewport_frames());
                    if let Ok(ch0) = pager.read_cached_window(0, 0, frames) {
                        if let Ok(res) = self.flowchart_studio.graph.execute(&ch0, None, sr, None) {
                            self.flowchart_studio.last_reports = res
                                .node_reports
                                .into_iter()
                                .map(|r| (r.node_id, r))
                                .collect();
                            for ev in res.detections {
                                self.selections.push(SelectionRecord::from_detection("FLOW", "demo", 1, &ev));
                            }
                        }
                    }
                }
            }
            WorkspaceInterface::AiStudio => {
                let dur = self.pager.as_ref().map(|p| p.source.meta.duration_sec).unwrap_or(5.0);
                let step = (dur / 16.0).max(0.1);
                self.selections.clear();
                for i in 0..16 {
                    let t0 = i as f64 * step;
                    let t1 = (t0 + step * 0.85).min(dur);
                    let lbl = if i % 2 == 0 { "Whistle_Harmonic" } else { "Echolocation_Click" };
                    self.selections.push(SelectionRecord {
                        id: (i + 1) as i64,
                        deployment_id: if i < 12 { "TRAIN_DEP".into() } else { "VAL_DEP".into() },
                        source_file: "01_bottlenose_dolphin_dclde2011.wav".into(),
                        channel: 1,
                        begin_time_sec: t0,
                        end_time_sec: t1,
                        low_freq_hz: if i % 2 == 0 { 4000.0 } else { 15000.0 },
                        high_freq_hz: if i % 2 == 0 { 18000.0 } else { 70000.0 },
                        label: lbl.into(),
                        confidence: 0.92,
                        detector_source: "BLED".into(),
                        review_status: ReviewStatus::Confirmed,
                        spl_rms_db: None,
                        peak_freq_hz: None,
                        notes: String::new(),
                        created_utc: Utc::now(),
                    });
                }
                if let Some(ref pager) = self.pager {
                    self.ai_studio.run_demo_train_agile(pager, 0, &self.selections, &self.log);
                }
            }
            WorkspaceInterface::GoldStandardHub if self.provenance_hub.last_certificate.is_none() => {
                self.provenance_hub.run_self_test(&self.log);
            }
            _ => {}
        }
    }

    fn recompute_overview_ltsa(&mut self) {
        let Some(ref pager) = self.pager else { return };
        let sr = pager.source.meta.sample_rate as f64;
        // Dynamically scales with user's chosen RAM budget!
        let max_frames = pager.source.meta.total_frames.min(self.mem_cfg.max_overview_ltsa_frames()) as usize;
        if let Ok(samples) = pager.read_cached_window(self.active_channel, 0, max_frames) {
            let dur = samples.len() as f64 / sr;
            let tave = if dur < 20.0 { (dur / 40.0).max(0.1) } else { self.ltsa_tave_sec.max(0.5) };
            let cal = self.active_calibration();
            if let Ok(res) = compute_ltsa_columns(
                &samples,
                sr,
                &LtsaConfig { tave_sec: tave, nfft: self.spec_cfg.nfft.min(1024), window: self.spec_cfg.window, detrend_mean: true },
                &cal,
                pager.source.meta.sample_repr,
            ) {
                self.ltsa = Some(res);
                self.dirty_textures = true;
            }
        }
    }

    fn recompute_active_window_dsp(&mut self) {
        self.dirty_dsp = false;
        let Some(ref pager) = self.pager else { return };
        let t_start = now_ms();
        let sr = pager.source.meta.sample_rate as f64;
        let total_frames = pager.source.meta.total_frames;
        let total_dur = pager.source.meta.duration_sec.max(1e-3);

        self.view_span_sec = self.view_span_sec.clamp(0.05, total_dur);
        self.view_start_sec = self.view_start_sec.clamp(0.0, (total_dur - self.view_span_sec).max(0.0));

        let start_frame = (self.view_start_sec * sr).round() as u64;
        let frame_count = ((self.view_span_sec * sr).round() as usize)
            .min(total_frames.saturating_sub(start_frame) as usize)
            .min(self.mem_cfg.max_viewport_frames());

        if let Some(ref mm) = self.mipmap {
            let end_f = (start_frame + frame_count as u64).min(total_frames);
            self.waveform_buckets = mm.query_envelope(start_frame, end_f, 1100);
        }

        let samples = match pager.read_filtered_window(self.active_channel, start_frame, frame_count, self.active_filter()) {
            Ok(s) => s,
            Err(e) => {
                self.log.error(Subsystem::Dsp, None, None, e.to_string(), None);
                return;
            }
        };
        if samples.len() < self.spec_cfg.nfft {
            return;
        }

        let cal = self.active_calibration();
        let repr = pager.source.meta.sample_repr;
        if let Ok(spec) = compute_spectrogram(&samples, sr, &self.spec_cfg, &cal, repr) {
            if let (Some(&lo), Some(&hi)) = (
                spec.psd_db_f32.iter().min_by(|a, b| a.total_cmp(b)),
                spec.psd_db_f32.iter().max_by(|a, b| a.total_cmp(b)),
            ) {
                if hi < self.min_db || lo > self.max_db {
                    self.min_db = (hi - 75.0).max(lo);
                    self.max_db = hi;
                }
            }
            self.mel_db = Some(compute_mel_spectrogram(&spec, self.n_mels, 20.0, sr * 0.5));
            self.window_eco = Some(compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10));
            self.spec = Some(spec);
            self.dirty_textures = true;
        }
        if let Ok(w) = compute_welch_psd(&samples, sr, &self.spec_cfg, &cal, repr) {
            self.welch = Some(w);
        }
        if let Ok(m) = compute_selection_metrics(&samples, sr, &self.spec_cfg, &cal, repr) {
            self.window_metrics = Some(m);
        }
        self.last_dsp_ms = (now_ms() - t_start).max(0.01);
        self.last_dsp_label = "DSP";
    }

    fn refresh_gpu_textures(&mut self, ctx: &egui::Context) {
        self.dirty_textures = false;
        if let Some(ref ltsa) = self.ltsa {
            let ltsa_nyq = ltsa.freqs_hz.last().copied().unwrap_or(1000.0);
            let img = render_db_matrix_to_image(&ltsa.data_db_f32, ltsa.ntime, ltsa.nfreq, self.min_db, self.max_db, self.brightness_db, self.contrast_pct, false, ltsa_nyq, self.colormap);
            match &mut self.ltsa_tex {
                Some(h) => h.set(img, TextureOptions::LINEAR),
                None => self.ltsa_tex = Some(ctx.load_texture("ltsa_tex", img, TextureOptions::LINEAR)),
            }
        }
        if let Some(ref spec) = self.spec {
            let spec_nyq = spec.freqs_hz.last().copied().unwrap_or(24_000.0);
            let img = render_db_matrix_to_image(&spec.psd_db_f32, spec.ntime, spec.nfreq, self.min_db, self.max_db, self.brightness_db, self.contrast_pct, self.log_freq, spec_nyq, self.colormap);
            match &mut self.spec_tex {
                Some(h) => h.set(img, TextureOptions::LINEAR),
                None => self.spec_tex = Some(ctx.load_texture("spec_tex", img, TextureOptions::LINEAR)),
            }
            if let Some(ref mel) = self.mel_db {
                let m_img = render_db_matrix_to_image(mel, spec.ntime, self.n_mels, self.min_db - 20.0, self.max_db - 10.0, self.brightness_db, self.contrast_pct, false, spec_nyq, self.colormap);
                match &mut self.mel_tex {
                    Some(h) => h.set(m_img, TextureOptions::LINEAR),
                    None => self.mel_tex = Some(ctx.load_texture("mel_tex", m_img, TextureOptions::LINEAR)),
                }
            }
        }
    }

    fn play_range(&mut self, start_sec: f64, dur_sec: f64) {
        let Some(ref pager) = self.pager else { return };
        let sr = pager.source.meta.sample_rate as f64;
        let s0 = (start_sec * sr).round() as u64;
        let frames = ((dur_sec * sr).round() as usize).min(self.mem_cfg.max_viewport_frames());
        if let Ok(samples) = pager.read_filtered_window(self.active_channel, s0, frames, self.active_filter()) {
            if let Err(e) = self.player.play_samples(&samples, sr, start_sec, self.playback_settings) {
                self.log.error(Subsystem::Audio, None, None, e.to_string(), None);
            }
        }
    }

    fn apply_canvas_action(&mut self, action: CanvasAction, total_dur: f64) {
        match action {
            CanvasAction::JumpToTime(center) => {
                self.view_start_sec = (center - 0.5 * self.view_span_sec).clamp(0.0, (total_dur - self.view_span_sec).max(0.0));
                self.dirty_dsp = true;
            }
            CanvasAction::ZoomTime { factor, anchor_sec } => {
                let new_span = (self.view_span_sec * factor).clamp(0.05, total_dur.max(0.1));
                let rel = (anchor_sec - self.view_start_sec) / self.view_span_sec.max(1e-6);
                self.view_span_sec = new_span;
                self.view_start_sec = (anchor_sec - rel * new_span).clamp(0.0, (total_dur - new_span).max(0.0));
                self.dirty_dsp = true;
            }
            CanvasAction::AdjustDbRange { delta_min, delta_max } => {
                self.min_db = (self.min_db + delta_min).clamp(-150.0, self.max_db - 5.0);
                self.max_db = (self.max_db + delta_max).clamp(self.min_db + 5.0, 220.0);
                self.dirty_textures = true;
            }
            CanvasAction::NewSelection { start_sec, end_sec, low_hz, high_hz } => {
                let src = self.pager.as_ref().map(|p| p.source.meta.path.display().to_string()).unwrap_or_else(|| "manual".into());
                self.selections.push(SelectionRecord {
                    id: (self.selections.len() + 1) as i64,
                    deployment_id: "MANUAL".into(),
                    source_file: src,
                    channel: (self.active_channel + 1) as u16,
                    begin_time_sec: start_sec,
                    end_time_sec: end_sec,
                    low_freq_hz: low_hz,
                    high_freq_hz: high_hz,
                    label: self.new_sel_label.clone(),
                    confidence: 1.0,
                    detector_source: "ManualBox".into(),
                    review_status: ReviewStatus::Confirmed,
                    spl_rms_db: None,
                    peak_freq_hz: None,
                    notes: "User selection".into(),
                    created_utc: Utc::now(),
                });
            }
            CanvasAction::ContextAction(ctx_act) => match ctx_act {
                SpectrogramContextAction::PlayWindow => {
                    self.play_range(self.view_start_sec, self.view_span_sec);
                }
                SpectrogramContextAction::ShowIsoMetrics => {
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::MetricsAndCache;
                }
                SpectrogramContextAction::XCorrTemplate => {
                    self.run_detector("XCORR_SELECTED");
                }
                SpectrogramContextAction::ConfirmSelected => {
                    if let Some(idx) = self.selected_row {
                        if let Some(s) = self.selections.get_mut(idx) {
                            s.review_status = ReviewStatus::Confirmed;
                        }
                    }
                }
                SpectrogramContextAction::RejectSelected => {
                    if let Some(idx) = self.selected_row {
                        if let Some(s) = self.selections.get_mut(idx) {
                            s.review_status = ReviewStatus::Rejected;
                        }
                    }
                }
                SpectrogramContextAction::ExportReproPack => {
                    self.export_reproducibility_pack();
                }
            },
            CanvasAction::None => {}
        }
    }

    fn export_reproducibility_pack(&mut self) {
        let cert = self
            .provenance_hub
            .last_certificate
            .clone()
            .unwrap_or_else(run_live_gold_standard_self_test);
        let session_settings = serde_json::json!({
            "version": "1.0.0",
            "release_year": 2027,
            "workspace": self.workspace.name(),
            "theme": self.theme.name(),
            "nfft": self.spec_cfg.nfft,
            "overlap_pct": self.spec_cfg.overlap_pct,
            "window": format!("{:?}", self.spec_cfg.window),
            "colormap": self.colormap.name(),
            "min_db": self.min_db,
            "max_db": self.max_db,
            "log_freq": self.log_freq,
            "show_harmonics": self.show_harmonics,
            "filter_mode": format!("{:?}", self.filter_kind),
            "calibration_mode": format!("{:?}", self.cal_kind),
            "medium": format!("{:?}", self.medium),
            "source_file": self.pager.as_ref().map(|p| p.source.meta.path.display().to_string()).unwrap_or_default(),
            "selection_count": self.selections.len(),
        });
        let input = ReproPackInput {
            session_settings_json: serde_json::to_string_pretty(&session_settings)
                .unwrap_or_else(|_| "{}".into()),
            selections: self.selections.clone(),
            certificate: cert,
            references: self.provenance_hub.provenance.references.clone(),
        };

        #[cfg(target_arch = "wasm32")]
        {
            match build_reproducibility_pack_zip_bytes(&input) {
                Ok(bytes) => {
                    let kb = bytes.len() as f64 / 1024.0;
                    crate::web_bridge::trigger_browser_download(
                        "aquasonic_reproducibility_pack.zip",
                        "application/zip",
                        &bytes,
                    );
                    self.log.info(
                        Subsystem::Store,
                        format!(
                            "Downloaded Reproducibility Pack (.zip, {:.1} KB, 7 archival artifacts).",
                            kb
                        ),
                    );
                }
                Err(e) => {
                    self.log.error(Subsystem::Store, None, None, e.to_string(), None);
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(p) = rfd::FileDialog::new()
                .set_file_name("aquasonic_reproducibility_pack.zip")
                .add_filter("ZIP Archive", &["zip"])
                .save_file()
            {
                match export_reproducibility_pack_zip(&input, &p) {
                    Ok(()) => {
                        self.log.info(
                            Subsystem::Store,
                            format!(
                                "Exported Reproducibility Pack (.zip, 7 archival artifacts) -> {}",
                                p.display()
                            ),
                        );
                    }
                    Err(e) => {
                        self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None);
                    }
                }
            }
        }
    }

    fn run_detector(&mut self, mode: &str) {
        let Some(ref pager) = self.pager else { return };
        let t_start = now_ms();
        let sr = pager.source.meta.sample_rate as f64;
        let s0 = (self.view_start_sec * sr).round() as u64;
        let frames = ((self.view_span_sec * sr).round() as usize).min(self.mem_cfg.max_viewport_frames());
        let src_name = pager.source.meta.path.display().to_string();
        let ch1 = (self.active_channel + 1) as u16;

        let mut offset = self.view_start_sec;
        let events = match mode {
            "BLED" => {
                let Some(ref sp) = self.spec else { return };
                run_bled(sp, &BledConfig { low_freq_hz: self.det_low_hz, high_freq_hz: self.det_high_hz, snr_threshold_db: self.det_snr_db, ..Default::default() })
            }
            "WHISTLE" => {
                let Some(ref sp) = self.spec else { return };
                run_whistle_and_moan(sp, &WhistleMoanConfig { low_freq_hz: self.det_low_hz, high_freq_hz: self.det_high_hz, snr_threshold_db: self.det_snr_db, ..Default::default() })
                    .into_iter()
                    .map(|c| c.event)
                    .collect()
            }
            "GPL" => {
                let Some(ref sp) = self.spec else { return };
                run_gpl_detector(sp, &GplConfig { low_freq_hz: self.det_low_hz, high_freq_hz: self.det_high_hz, threshold_multiplier: self.det_snr_db.max(3.0), ..Default::default() })
            }
            "SPICE_PAMGUARD" => {
                let Ok(samples) = pager.read_cached_window(self.active_channel, s0, frames) else { return };
                match run_spice_click_detector(&samples, sr, &SpiceClickConfig { low_freq_hz: self.det_low_hz, high_freq_hz: self.det_high_hz, tkeo_mad_multiplier: self.det_snr_db.max(4.0), ..Default::default() }) {
                    Ok(clicks) => {
                        let mut cls = classify_clicks_pamguard(&samples, sr, &clicks, self.pamguard_click_preset);
                        let trains = identify_click_trains(&mut cls, 500.0, 0.25, 3);
                        let clusters = chinese_whispers_cluster_clicks(&mut cls, 0.72, 12);
                        let evs = cls.iter().map(|c| {
                            let mut e = c.click.event.clone();
                            e.label = c.species_class.clone();
                            e.notes = format!("ratio={:.1}dB sweep={:.1}kHz/ms", c.test_control_ratio_db, c.sweep_rate_khz_per_ms);
                            e
                        }).collect();
                        self.classified_clicks = cls;
                        self.log.info(Subsystem::Detect, format!("PAMGuard Click Classifier: {} clicks, {} CTI trains, {} Chinese Whispers clusters.", self.classified_clicks.len(), trains, clusters));
                        evs
                    }
                    Err(e) => { self.log.error(Subsystem::Detect, None, None, e.to_string(), None); return; }
                }
            }
            "AIRGUN" => {
                let Ok(samples) = pager.read_cached_window(self.active_channel, s0, frames) else { return };
                match run_airgun_detector(&samples, sr, &AirgunConfig { mad_multiplier: self.det_snr_db.max(3.0), ..Default::default() }) {
                    Ok(e) => e,
                    Err(e) => { self.log.error(Subsystem::Detect, None, None, e.to_string(), None); return; }
                }
            }
            "FINWHALE" => {
                offset = 0.0;
                let Some(ref ltsa) = self.ltsa else { return };
                let fw = run_fin_whale_index(ltsa, &FinWhaleConfig::default());
                let bouts = fw.bouts.clone();
                self.fin_whale_res = Some(fw);
                bouts
            }
            "SHIP" => {
                offset = 0.0;
                let Some(ref ltsa) = self.ltsa else { return };
                run_ship_detector(ltsa, &ShipDetectorConfig { snr_threshold_db: self.det_snr_db, min_duration_sec: 10.0, ..Default::default() })
            }
            "BLUE_BCALL" => {
                let Some(ref sp) = self.spec else { return };
                let dt = if sp.times_sec.len() > 1 { sp.times_sec[1] - sp.times_sec[0] } else { 0.05 };
                if let Some((k_lo, cols, bins, tpl)) = generate_blue_whale_bcall_template(&sp.freqs_hz, dt) {
                    run_template_match(sp, k_lo, cols, bins, &tpl, &TemplateMatchConfig { min_score: 0.60, label: "BlueWhale_BCall".into(), ..Default::default() })
                } else { Vec::new() }
            }
            "FISH_KERNEL" => {
                let Some(ref sp) = self.spec else { return };
                let dt = if sp.times_sec.len() > 1 { sp.times_sec[1] - sp.times_sec[0] } else { 0.05 };
                if let Some((k_lo, cols, bins, tpl)) = generate_fish_chorus_template(&sp.freqs_hz, dt) {
                    run_template_match(sp, k_lo, cols, bins, &tpl, &TemplateMatchConfig { min_score: 0.60, label: "Fish_Chorus".into(), ..Default::default() })
                } else { Vec::new() }
            }
            "XCORR_SELECTED" => {
                let (Some(ref sp), Some(row_i)) = (&self.spec, self.selected_row) else {
                    self.log.warn(Subsystem::Detect, None, None, "Select a row in Selection Table first to use it as a template!", None);
                    return;
                };
                let Some(sel) = self.selections.get(row_i) else { return };
                let t0 = sp.times_sec.partition_point(|&t| t + self.view_start_sec < sel.begin_time_sec);
                let t1 = sp.times_sec.partition_point(|&t| t + self.view_start_sec <= sel.end_time_sec).clamp(t0 + 2, sp.ntime);
                let k0 = sp.freqs_hz.partition_point(|&f| f < sel.low_freq_hz);
                let k1 = sp.freqs_hz.partition_point(|&f| f <= sel.high_freq_hz).clamp(k0 + 2, sp.nfreq);
                let (cols, bins) = (t1 - t0, k1 - k0);
                let mut tpl = Vec::with_capacity(cols * bins);
                for c in 0..cols {
                    let base = (t0 + c) * sp.nfreq + k0;
                    tpl.extend_from_slice(&sp.psd_db_f32[base..base + bins]);
                }
                run_template_match(sp, k0, cols, bins, &tpl, &TemplateMatchConfig { min_score: 0.68, label: format!("{}_Match", sel.label), ..Default::default() })
            }
            "PAMGUARD_DL" => {
                let (Some(ref sess), Some(ref man)) = (&self.ai_studio.loaded_session, &self.ai_studio.loaded_manifest) else {
                    self.log.warn(Subsystem::Ai, None, None, "Load an ONNX model in AI Studio first to run PAMGuard DL transforms.", None);
                    return;
                };
                let Ok(samples) = pager.read_cached_window(self.active_channel, s0, frames) else { return };
                let cfg = PamGuardTransformConfig::for_framework(self.pamguard_dl_fw);
                match run_pamguard_dl_pipeline(&samples, sr, sess, &cfg, &man.labels) {
                    Ok(e) => e,
                    Err(e) => { self.log.error(Subsystem::Ai, None, None, e.to_string(), None); return; }
                }
            }
            _ => {
                let Ok(samples) = pager.read_filtered_window(self.active_channel, s0, frames, self.active_filter()) else { return };
                run_vad_segmenter(&samples, sr, &VadConfig { threshold_db: self.det_snr_db, ..Default::default() })
            }
        };

        let n = events.len();
        for mut ev in events {
            ev.start_sec += offset;
            ev.end_sec += offset;
            self.selections.push(SelectionRecord::from_detection("WORKSPACE", &src_name, ch1, &ev));
        }
        self.last_dsp_ms = (now_ms() - t_start).max(0.01);
        self.last_dsp_label = "DET";
        self.log.info(Subsystem::Detect, format!("{} added {} detection(s) in {:.2} ms.", mode, n, self.last_dsp_ms));
        self.dock_open = true;
        self.dock_tab = BottomDockTab::SelectionTable;
    }

    fn compute_stereo_bearings_for_selections(&mut self) {
        let Some(ref pager) = self.pager else { return };
        if pager.source.meta.num_channels < 2 {
            self.log.warn(Subsystem::Detect, None, None, "TDOA Bearing requires a stereo / multi-channel (>=2 ch) recording.", None);
            return;
        }
        let sr = pager.source.meta.sample_rate as f64;
        self.bearings_bt.clear();
        for sel in &mut self.selections {
            let s0 = (sel.begin_time_sec * sr).round() as u64;
            let len = (((sel.end_time_sec - sel.begin_time_sec).clamp(0.01, 2.0)) * sr).round() as usize;
            if let (Ok(c0), Ok(c1)) = (pager.read_cached_window(0, s0, len), pager.read_cached_window(1, s0, len)) {
                if let Some(b) = estimate_tdoa_bearing(&c0, &c1, sr, self.tdoa_spacing_m, self.tdoa_sound_speed) {
                    sel.notes = format!("Bearing={:.1} deg (r={:.2})", b.bearing_deg, b.correlation_peak);
                    self.bearings_bt.push((sel.begin_time_sec, b.bearing_deg, sel.label.clone()));
                }
            }
        }
        self.log.info(Subsystem::Detect, format!("Computed {} stereo TDOA bearings (spacing={} m).", self.bearings_bt.len(), self.tdoa_spacing_m));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_report_bundle(&self) -> Option<AnalysisReportBundle> {
        let pager = self.pager.as_ref()?;
        let cal = self.active_calibration();
        let decidecades = self.welch.as_ref().map(|w| compute_decidecade_bands(&w.freqs_hz, &w.psd_db)).unwrap_or_default();
        Some(AnalysisReportBundle {
            title: "AquaSonic v1.0.0 (2027) Scientific Analysis Report".into(),
            source_file: pager.source.meta.path.display().to_string(),
            container_name: pager.source.meta.container.display_name().into(),
            sample_rate: pager.source.meta.sample_rate,
            num_channels: pager.source.meta.num_channels,
            duration_sec: pager.source.meta.duration_sec,
            is_lossy: pager.source.meta.is_lossy,
            unit_label: cal.psd_unit_label(pager.source.meta.sample_repr).into(),
            overall_metrics: self.window_metrics.clone(),
            eco_indices: self.window_eco.clone(),
            decidecades,
            selections: self.selections.clone(),
        })
    }
}

impl eframe::App for AquaSonicApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.player.is_playing() || self.live_input.is_active() {
            ctx.request_repaint();
        }

        // Global Pro Acoustics Keyboard Shortcuts (when not typing in a text field)
        if !ctx.wants_keyboard_input() {
            // ? (Shift+/) or F1 toggles Keyboard Shortcuts Cheat-Sheet Modal
            let toggle_help = ctx.input(|i| {
                i.key_pressed(egui::Key::F1)
                    || i.events.iter().any(|ev| {
                        matches!(ev, egui::Event::Text(t) if t == "?")
                    })
            });
            if toggle_help {
                self.show_shortcuts_modal = !self.show_shortcuts_modal;
            }

            // Spacebar toggles Play / Stop
            if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
                if self.player.is_playing() {
                    self.player.stop();
                } else if self.pager.is_some() {
                    self.play_range(self.view_start_sec, self.view_span_sec);
                }
            }

            // Left / Right Arrow keys page viewport smoothly
            if let Some(ref pg) = self.pager {
                let dur = pg.source.meta.duration_sec.max(0.1);
                if ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft)) {
                    self.view_start_sec = (self.view_start_sec - self.view_span_sec * 0.8).max(0.0);
                    self.dirty_dsp = true;
                } else if ctx.input(|i| i.key_pressed(egui::Key::ArrowRight)) {
                    self.view_start_sec = (self.view_start_sec + self.view_span_sec * 0.8)
                        .min((dur - self.view_span_sec).max(0.0));
                    self.dirty_dsp = true;
                }
            }

            // Active Learning Y/N keyboard triage shortcuts
            if let Some(idx) = self.selected_row {
                if ctx.input(|i| i.key_pressed(egui::Key::Y)) {
                    if let Some(s) = self.selections.get_mut(idx) {
                        s.review_status = ReviewStatus::Confirmed;
                        self.selected_row = (idx + 1 < self.selections.len()).then_some(idx + 1);
                    }
                } else if ctx.input(|i| i.key_pressed(egui::Key::N)) {
                    if let Some(s) = self.selections.get_mut(idx) {
                        s.review_status = ReviewStatus::Rejected;
                        self.selected_row = (idx + 1 < self.selections.len()).then_some(idx + 1);
                    }
                }
            }
        }

        // WebAssembly: auto-load first real demo clip asynchronously after first paint (unless ?welcome=1)
        #[cfg(target_arch = "wasm32")]
        {
            if !self.web_autoload_started {
                self.web_autoload_started = true;
                apply_studio_theme(ctx, self.theme);
                let show_welcome = crate::web_bridge::read_url_query_param("welcome").is_some();
                if !show_welcome {
                    let demo_idx = crate::web_bridge::read_url_query_param("demo")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1);
                    self.load_demo_clip(demo_idx, ctx);
                }
            }
            while let Ok(res) = self.web_rx.try_recv() {
                match res {
                    Ok(file) => {
                        self.open_audio_bytes(file.name, file.bytes);
                        if self.web_autorun_pending {
                            self.web_autorun_pending = false;
                            self.recompute_active_window_dsp();
                            self.run_autorun_for_workspace();
                        }
                    }
                    Err(err) => {
                        self.log.error(Subsystem::Io, None, None, err, None);
                    }
                }
                ctx.request_repaint();
            }
        }

        // Native & Browser Drag-and-Drop
        let dropped_files = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped_files {
            if let Some(p) = f.path {
                self.open_path(p);
            } else if let Some(bytes) = f.bytes {
                let name = if f.name.is_empty() { "dropped_audio.wav".into() } else { f.name };
                self.open_audio_bytes(name, bytes.to_vec());
            }
        }

        if self.dirty_dsp {
            self.recompute_active_window_dsp();
        }
        if self.dirty_textures {
            self.refresh_gpu_textures(ctx);
        }

        let accent = self.theme.accent();
        let total_dur = self.pager.as_ref().map(|p| p.source.meta.duration_sec).or_else(|| self.ltsa.as_ref().and_then(|l| l.times_sec.last().copied())).unwrap_or(10.0);
        let nyq = self.pager.as_ref().map(|p| p.source.meta.sample_rate as f64 * 0.5).unwrap_or(24_000.0);
        let view_end = (self.view_start_sec + self.view_span_sec).min(total_dur.max(self.view_start_sec + 0.01));
        let playhead = self.player.is_playing().then(|| self.player.playhead_sec());

        // =========================================================================
        // TOP STUDIO TOOLBAR — Minimalist Single-Row Bar (< 880 px total width!)
        // =========================================================================
        let cache_used_mb = self
            .pager
            .as_ref()
            .map(|pg| {
                let (a, s) = pg.stats();
                ((a.bytes_used + s.bytes_used) as f64 / 1_048_576.0).round() as usize
            })
            .unwrap_or(0);
        let is_dark = ui_is_dark(self.theme);
        let primary_txt = if is_dark {
            Color32::from_rgb(241, 245, 249)
        } else {
            Color32::from_rgb(15, 23, 42)
        };
        let secondary_txt = if is_dark {
            Color32::from_rgb(148, 163, 184)
        } else {
            Color32::from_rgb(71, 85, 105)
        };
        let pill_bg = if is_dark {
            Color32::from_rgb(19, 25, 36)
        } else {
            Color32::from_rgb(248, 250, 252)
        };
        let pill_border = if is_dark {
            Color32::from_rgb(38, 50, 69)
        } else {
            Color32::from_rgb(203, 213, 225)
        };

        let (log_errs, log_warns) = self.log.counts();
        let last_dsp_ms = self.last_dsp_ms;
        let total_budget_mb = self.mem_cfg.total_budget_mb;
        let tc_sec = playhead.unwrap_or(self.view_start_sec);
        let tc_str = self
            .pager
            .as_ref()
            .map(|p| p.source.timeline.format_time(tc_sec))
            .unwrap_or_else(|| format_hms_ms(tc_sec));
        let mut pb = self.playback_settings;
        let mut tb_play = false;
        let mut tb_stop = false;
        let mut tb_toggle_console = false;
        let mut tb_toggle_settings = false;

        egui::TopBottomPanel::top("studio_top_bar").show(ctx, |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            egui::Sides::new().show(
                ui,
                |left| {
                    // Brand mark + title
                    crate::icon::draw_toolbar_logo(left, accent);
                    left.label(
                        RichText::new("AquaSonic")
                            .strong()
                            .size(14.0)
                            .color(primary_txt),
                    );
                    left.separator();

                    // File ▾ menu
                    left.menu_button("File", |ui| {
                        if ui.button("Open Audio / LTSA / .tf...").clicked() {
                            #[cfg(not(target_arch = "wasm32"))]
                            if let Some(p) = rfd::FileDialog::new()
                                .set_title("Open Any Audio / LTSA / .tf")
                                .pick_file()
                            {
                                self.open_path(p);
                            }
                            #[cfg(target_arch = "wasm32")]
                            crate::web_bridge::trigger_browser_file_picker(
                                self.web_tx.clone(),
                                ctx.clone(),
                            );
                            ui.close_menu();
                        }
                        ui.menu_button("Load Demo ▶", |ui| {
                            if ui
                                .button("Bottlenose Dolphin (DCLDE 2011, 192 kHz WAV)")
                                .clicked()
                            {
                                self.load_demo_clip(1, ctx);
                                ui.close_menu();
                            }
                            if ui
                                .button("Cape Cod Bay Stereo Whale (DCLDE 2027, FLAC)")
                                .clicked()
                            {
                                self.load_demo_clip(2, ctx);
                                ui.close_menu();
                            }
                            if ui
                                .button("Forest Bird Chorus (scikit-maad / BirdNET, OGG)")
                                .clicked()
                            {
                                self.load_demo_clip(3, ctx);
                                ui.close_menu();
                            }
                        });
                        #[cfg(not(target_arch = "wasm32"))]
                        if ui.button("Import Raven TSV...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_title("Import Raven Selection Table")
                                .pick_file()
                            {
                                let src = self
                                    .pager
                                    .as_ref()
                                    .map(|pg| pg.source.meta.path.display().to_string())
                                    .unwrap_or_else(|| "imported".into());
                                if let Ok(rows) = import_raven_tsv(&p, "RAVEN", &src) {
                                    self.selections.extend(rows);
                                }
                            }
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Export Reproducibility Pack (.zip)").clicked() {
                            self.export_reproducibility_pack();
                            ui.close_menu();
                        }
                    });

                    // Compact Active Interface Selector
                    egui::ComboBox::from_id_salt("workspace_mode_pick")
                        .width(142.0)
                        .selected_text(self.workspace.name())
                        .show_ui(left, |ui| {
                            for m in WorkspaceInterface::ALL {
                                ui.selectable_value(&mut self.workspace, m, m.name());
                            }
                        });

                    // View ▾ menu
                    left.menu_button("View", |ui| {
                        let sb_label = if self.show_sidebar {
                            "Hide Left Sidebar"
                        } else {
                            "Show Left Sidebar"
                        };
                        if ui.button(sb_label).clicked() {
                            self.show_sidebar = !self.show_sidebar;
                            ui.close_menu();
                        }
                        ui.menu_button("Pop Out Windows ▶", |ui| {
                            #[cfg(target_arch = "wasm32")]
                            {
                                ui.label(
                                    RichText::new("WebAssembly runs in a single browser tab.")
                                        .small(),
                                );
                                ui.label(
                                    RichText::new(
                                        "Use Desktop (Win/macOS/Linux) for native multi-monitor pop-out windows.",
                                    )
                                    .small()
                                    .color(accent),
                                );
                            }
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                ui.checkbox(&mut self.detached.spectrogram, "Spectrogram Window");
                                ui.checkbox(&mut self.detached.ltsa, "LTSA Overview Window");
                                ui.checkbox(&mut self.detached.surface_3d, "3D Surface Window");
                                ui.checkbox(&mut self.detached.flowchart, "Model Flowchart Window");
                                ui.checkbox(&mut self.detached.labelvis, "LabelVis Click QA Window");
                                ui.checkbox(&mut self.detached.bearing, "Bearing-Time Window");
                                ui.checkbox(&mut self.detached.ai_studio, "AI Studio Window");
                                ui.checkbox(&mut self.detached.console, "Error Console Window");
                                ui.separator();
                                ui.checkbox(
                                    &mut self.detached.gold_standard,
                                    "Gold-Standard Hub Window",
                                );
                                ui.checkbox(&mut self.detached.user_guide, "User Guide Window");
                            }
                        });
                        ui.separator();
                        if ui.button("Theme & RAM Settings...").clicked() {
                            self.show_settings_window = true;
                            ui.close_menu();
                        }
                    });

                    // Help ▾ menu
                    left.menu_button("Help", |ui| {
                        if ui.button("Gold-Standard Proof & Self-Test").clicked() {
                            self.workspace = WorkspaceInterface::GoldStandardHub;
                            self.provenance_hub.active_tab = ProvenanceTab::OverviewSelfTest;
                            ui.close_menu();
                        }
                        if ui.button("References & Citations").clicked() {
                            self.workspace = WorkspaceInterface::GoldStandardHub;
                            self.provenance_hub.open_references_tab();
                            ui.close_menu();
                        }
                        if ui.button("In-App User Guide").clicked() {
                            self.workspace = WorkspaceInterface::UserGuide;
                            ui.close_menu();
                        }
                        ui.menu_button("Documents ▶", |ui| {
                            if ui.button("Complete Tutorial PDF").clicked() {
                                let _ = open_doc_pdf(TUTORIAL_PDF_NAME, &self.log);
                                ui.close_menu();
                            }
                            if ui.button("Verification Dossier PDF").clicked() {
                                let _ = open_doc_pdf(DOSSIER_PDF_NAME, &self.log);
                                ui.close_menu();
                            }
                            if ui.button("Engineering Chronicle PDF").clicked() {
                                let _ = open_doc_pdf(CHRONICLE_PDF_NAME, &self.log);
                                ui.close_menu();
                            }
                        });
                        ui.separator();
                        if ui.button("Keyboard Shortcuts (?)").clicked() {
                            self.show_shortcuts_modal = true;
                            ui.close_menu();
                        }
                    });
                },
                |right| {
                    // Right-to-left inside `right`: Console pill -> Telemetry pill -> Transport
                    let console_col = if log_errs > 0 {
                        Color32::from_rgb(248, 113, 113)
                    } else if log_warns > 0 {
                        Color32::from_rgb(251, 191, 36)
                    } else {
                        secondary_txt
                    };
                    let console_btn = egui::Button::new(
                        RichText::new(format!("Console {}E", log_errs))
                            .monospace()
                            .small()
                            .color(console_col),
                    )
                    .fill(pill_bg)
                    .stroke(egui::Stroke::new(1.0_f32, pill_border))
                    .corner_radius(egui::CornerRadius::same(5));
                    if right
                        .add(console_btn)
                        .on_hover_text(format!(
                            "Toggle Diagnostics Console ({} errors, {} warnings)",
                            log_errs, log_warns
                        ))
                        .clicked()
                    {
                        tb_toggle_console = true;
                    }

                    // Honest Telemetry Pill: actual cache MB used vs budget
                    let telemetry_txt = format!(
                        "{:.1} ms · Cache {} / {} MB",
                        last_dsp_ms, cache_used_mb, total_budget_mb
                    );
                    let telemetry_btn = egui::Button::new(
                        RichText::new(telemetry_txt)
                            .monospace()
                            .small()
                            .color(secondary_txt),
                    )
                    .fill(pill_bg)
                    .stroke(egui::Stroke::new(1.0_f32, pill_border))
                    .corner_radius(egui::CornerRadius::same(5));
                    if right
                        .add(telemetry_btn)
                        .on_hover_text("Last DSP latency & live cache usage (click for Theme & RAM Settings)")
                        .clicked()
                    {
                        tb_toggle_settings = true;
                    }

                    right.separator();

                    // Compact Timecode Readout
                    egui::Frame::new()
                        .fill(right.visuals().extreme_bg_color)
                        .stroke(egui::Stroke::new(1.0_f32, pill_border))
                        .corner_radius(egui::CornerRadius::same(4))
                        .inner_margin(egui::Margin::symmetric(6, 2))
                        .show(right, |ui| {
                            ui.label(
                                RichText::new(&tc_str)
                                    .monospace()
                                    .small()
                                    .color(primary_txt),
                            );
                        });

                    // Audio ▾ Popover (Heterodyne + Carrier Hz + Volume)
                    let audio_label = if pb.heterodyne_enabled {
                        RichText::new("Audio").small().color(accent)
                    } else {
                        RichText::new("Audio").small()
                    };
                    right.menu_button(audio_label, |ui| {
                        ui.label(RichText::new("Playback & Ultrasonic Mixer").strong().small());
                        ui.separator();
                        ui.checkbox(&mut pb.heterodyne_enabled, "Heterodyne Mixer (Het)");
                        ui.add_enabled(
                            pb.heterodyne_enabled,
                            egui::DragValue::new(&mut pb.heterodyne_carrier_hz)
                                .range(1_000.0..=150_000.0)
                                .speed(250.0)
                                .prefix("Carrier: ")
                                .suffix(" Hz"),
                        );
                        ui.add(egui::Slider::new(&mut pb.volume, 0.0..=1.0).text("Volume"));
                    });

                    // Speed factor (1.00x)
                    right
                        .add(
                            egui::DragValue::new(&mut pb.speed_factor)
                                .range(0.05..=20.0)
                                .speed(0.05)
                                .fixed_decimals(2)
                                .suffix("x"),
                        )
                        .on_hover_text("Playback speed / time-expansion factor");

                    // Stop & Play transport buttons
                    if right
                        .button("■")
                        .on_hover_text("Stop playback")
                        .clicked()
                    {
                        tb_stop = true;
                    }
                    if right
                        .button(RichText::new("▶").color(accent))
                        .on_hover_text("Play active window (Space)")
                        .clicked()
                    {
                        tb_play = true;
                    }
                },
            );
        });

        self.playback_settings = pb;
        if tb_stop {
            self.player.stop();
        }
        if tb_play {
            self.play_range(self.view_start_sec, self.view_span_sec);
        }
        if tb_toggle_console {
            self.dock_open = !self.dock_open;
            self.dock_tab = BottomDockTab::Console;
        }
        if tb_toggle_settings {
            self.show_settings_window = !self.show_settings_window;
        }

        // =========================================================================
        // KEYBOARD SHORTCUTS CHEAT-SHEET MODAL (? or F1)
        // =========================================================================
        if self.show_shortcuts_modal {
            let mut open = self.show_shortcuts_modal;
            egui::Window::new("AquaSonic v1.0.0 — Keyboard Shortcuts & Studio Controls")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(480.0)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("Pro Acoustics Navigation, Triage & Spectrogram Gestures")
                            .strong()
                            .color(accent),
                    );
                    ui.add_space(6.0);
                    egui::Grid::new("shortcuts_cheat_grid")
                        .striped(true)
                        .num_columns(2)
                        .spacing([18.0, 6.0])
                        .show(ui, |ui| {
                            let rows = [
                                ("Space", "Play / Stop active spectrogram viewport"),
                                ("Left / Right Arrow", "Page viewport backward / forward (80% step)"),
                                ("Y", "Confirm selected detection & advance to next row"),
                                ("N", "Reject selected detection & advance to next row"),
                                ("? or F1", "Toggle this Keyboard Shortcuts Cheat-Sheet"),
                                ("Mouse Wheel (Spec)", "Zoom time window smoothly around cursor"),
                                ("Left-Drag (Spec)", "Draw selection box with live Δt (ms) | Δf (Hz)"),
                                ("Right-Click (Spec/Table)", "Open Pro Acoustics Context Menu"),
                                ("Vertical Drag (Colorbar)", "Adjust Min / Max dB dynamic range live"),
                                ("Harmonics (1x-5x)", "Overlay 2f, 3f, 4f, 5f overtone guides on cursor"),
                                ("Drag & Drop File", "Open WAV, .x.wav, FLAC, MP3, OGG, .ltsa, .tf"),
                            ];
                            for (k, desc) in rows {
                                ui.label(RichText::new(k).monospace().strong().color(accent));
                                ui.label(desc);
                                ui.end_row();
                            }
                        });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Tip: Shortcuts automatically pause while typing inside text inputs.")
                                .small()
                                .weak(),
                        );
                    });
                });
            self.show_shortcuts_modal = open;
        }

        // =========================================================================
        // USER-CONFIGURABLE RAM, THEME & PERFORMANCE SETTINGS WINDOW
        // =========================================================================
        if self.show_settings_window {
            let mut open = self.show_settings_window;
            egui::Window::new("AquaSonic v1.0 — Performance, RAM & Appearance")
                .open(&mut open)
                .default_width(430.0)
                .show(ctx, |ui| {
                    ui.strong("1. Visual Studio Theme");
                    egui::ComboBox::from_label("Active Theme")
                        .selected_text(self.theme.name())
                        .show_ui(ui, |ui| {
                            for t in StudioTheme::ALL {
                                if ui.selectable_value(&mut self.theme, t, t.name()).changed() {
                                    apply_studio_theme(ctx, self.theme);
                                }
                            }
                        });
                    ui.separator();

                    ui.strong("2. Memory / RAM Cache Budget (No Forced Tiny Limits!)");
                    ui.monospace(format!("Detected Physical System RAM: {} MB", self.mem_cfg.system_ram_mb));
                    let mut mem_changed = false;
                    egui::ComboBox::from_label("RAM Profile")
                        .selected_text(self.mem_cfg.preset.label())
                        .show_ui(ui, |ui| {
                            for p in MemoryPreset::ALL {
                                if ui.selectable_value(&mut self.mem_cfg.preset, p, p.label()).changed() {
                                    self.mem_cfg.apply_preset(p);
                                    mem_changed = true;
                                }
                            }
                        });
                    let max_slider = self.mem_cfg.system_ram_mb.clamp(4096, 32768);
                    if ui
                        .add(egui::Slider::new(&mut self.mem_cfg.total_budget_mb, 256..=max_slider).text("Total Cache MB"))
                        .changed()
                    {
                        self.mem_cfg.preset = MemoryPreset::Custom;
                        mem_changed = true;
                    }
                    ui.label(
                        RichText::new(format!(
                            "Audio Cache: {} MB | FFT Tile Cache: {} MB | Max Viewport: {:.1}M frames",
                            self.mem_cfg.audio_cache_bytes() / 1_048_576,
                            self.mem_cfg.spec_cache_bytes() / 1_048_576,
                            self.mem_cfg.max_viewport_frames() as f64 / 1_000_000.0
                        ))
                        .small()
                        .color(Color32::GRAY),
                    );
                    if mem_changed {
                        if let Some(ref pg) = self.pager {
                            pg.apply_memory_config(&self.mem_cfg);
                        }
                        self.log.info(Subsystem::System, format!("Updated RAM budget live -> {} MB", self.mem_cfg.total_budget_mb));
                    }
                    ui.separator();
                    ui.strong("3. Gold-Standard Proof & User Guide");
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Gold-Standard Proof & Self-Test").clicked() {
                            self.workspace = WorkspaceInterface::GoldStandardHub;
                            self.provenance_hub.active_tab = ProvenanceTab::OverviewSelfTest;
                        }
                        if ui.button("Interactive User Guide & PDF").clicked() {
                            self.workspace = WorkspaceInterface::UserGuide;
                        }
                    });
                });
            self.show_settings_window = open;
        }

        // =========================================================================
        // LEFT SCIENTIFIC CONTROL SIDEBAR (All Triton Remoras + PAMGuard + Calibration + Exports)
        // =========================================================================
        if self.show_sidebar { egui::SidePanel::left("studio_sidebar").default_width(296.0).resizable(true).show(ctx, |ui| {
            ui.spacing_mut().slider_width = 160.0;
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.spacing_mut().slider_width = 160.0;
                if let Some(ref pg) = self.pager {
                    if pg.source.meta.is_lossy {
                        egui::Frame::new().fill(Color32::from_rgb(95, 28, 22)).corner_radius(egui::CornerRadius::same(4)).inner_margin(6.0).show(ui, |ui| {
                            ui.label(RichText::new("[!] LOSSY CODEC: Relative dB FS only — do not cite as calibrated ISO 18405 SPL.").small().color(Color32::from_rgb(255, 210, 195)));
                        });
                        ui.add_space(4.0);
                    }
                }

                ui.label(
                    RichText::new("DISPLAY & SPECTROGRAM")
                        .small()
                        .strong()
                        .color(secondary_txt),
                );
                egui::CollapsingHeader::new("Display, Colormap & Spectrogram")
                    .default_open(true)
                    .show(ui, |ui| {
                    ui.spacing_mut().slider_width = 160.0;
                    if let Some(ref pg) = self.pager {
                        let dur = pg.source.meta.duration_sec.max(0.1);
                        ui.horizontal(|ui| {
                            if ui.button("Prev").clicked() { self.view_start_sec = (self.view_start_sec - self.view_span_sec * 0.8).max(0.0); self.dirty_dsp = true; }
                            if ui.button("Next ▶").clicked() { self.view_start_sec = (self.view_start_sec + self.view_span_sec * 0.8).min((dur - self.view_span_sec).max(0.0)); self.dirty_dsp = true; }
                        });
                        ui.label(RichText::new("Window (s)").small().color(secondary_txt));
                        if ui.add(egui::Slider::new(&mut self.view_span_sec, 0.05..=dur.min(300.0))).changed() { self.dirty_dsp = true; }
                        if pg.source.meta.num_channels > 1 {
                            let max_ch = (pg.source.meta.num_channels - 1) as usize;
                            ui.label(RichText::new("Channel").small().color(secondary_txt));
                            if ui.add(egui::Slider::new(&mut self.active_channel, 0..=max_ch)).changed() {
                                self.mipmap = WaveformMipmap::build_streaming(&pg.source, self.active_channel).ok();
                                self.dirty_dsp = true;
                            }
                        }
                    }
                    egui::ComboBox::from_label("Colormap").selected_text(self.colormap.name()).show_ui(ui, |ui| {
                        for cm in Colormap::ALL {
                            if ui.selectable_value(&mut self.colormap, cm, cm.name()).changed() { self.dirty_textures = true; }
                        }
                    });
                    if ui.checkbox(&mut self.log_freq, "Log Frequency Axis").changed() { self.dirty_textures = true; }
                    ui.checkbox(&mut self.show_harmonics, "Harmonics (1x-5x)");
                    ui.label(RichText::new("Min dB").small().color(secondary_txt));
                    if ui.add(egui::Slider::new(&mut self.min_db, -150.0..=150.0)).changed() { self.dirty_textures = true; }
                    ui.label(RichText::new("Max dB").small().color(secondary_txt));
                    if ui.add(egui::Slider::new(&mut self.max_db, -120.0..=200.0)).changed() { self.dirty_textures = true; }
                    ui.label(RichText::new("Brightness (dB)").small().color(secondary_txt));
                    if ui.add(egui::Slider::new(&mut self.brightness_db, -50.0..=50.0)).changed() { self.dirty_textures = true; }
                    ui.label(RichText::new("Contrast (%)").small().color(secondary_txt));
                    if ui.add(egui::Slider::new(&mut self.contrast_pct, 25.0..=300.0)).changed() { self.dirty_textures = true; }
                    egui::ComboBox::from_label("NFFT").selected_text(format!("{}", self.spec_cfg.nfft)).show_ui(ui, |ui| {
                        for n in [256usize, 512, 1024, 2048, 4096, 8192] {
                            if ui.selectable_value(&mut self.spec_cfg.nfft, n, format!("{}", n)).changed() { self.dirty_dsp = true; }
                        }
                    });
                    ui.label(RichText::new("Overlap (%)").small().color(secondary_txt));
                    if ui.add(egui::Slider::new(&mut self.spec_cfg.overlap_pct, 0.0..=95.0)).changed() { self.dirty_dsp = true; }
                    egui::ComboBox::from_label("Window").selected_text(format!("{:?}", self.spec_cfg.window)).show_ui(ui, |ui| {
                        for w in [WindowKind::TritonHanning, WindowKind::HannSymmetric, WindowKind::Hamming, WindowKind::BlackmanHarris, WindowKind::Rectangular] {
                            if ui.selectable_value(&mut self.spec_cfg.window, w, format!("{:?}", w)).changed() { self.dirty_dsp = true; }
                        }
                    });
                });

                ui.add_space(4.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("SIGNAL CONDITIONING")
                            .small()
                            .strong()
                            .color(secondary_txt),
                    );
                    if self.filter_kind != UiFilterKind::Off {
                        ui.label(
                            RichText::new("• ACTIVE")
                                .small()
                                .strong()
                                .color(accent),
                        );
                    }
                });
                ui.collapsing("Real-Time Zero-Phase Filter", |ui| {
                    ui.spacing_mut().slider_width = 160.0;
                    let prev = self.filter_kind;
                    egui::ComboBox::from_label("Mode").selected_text(format!("{:?}", self.filter_kind)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::Off, "Off");
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::BandpassFir, "Bandpass FIR (Triton)");
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::HighpassFir, "Highpass FIR");
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::LowpassFir, "Lowpass FIR");
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::BandpassButterworth, "Bandpass Butterworth SOS");
                        ui.selectable_value(&mut self.filter_kind, UiFilterKind::NotchBandstop, "Notch / Bandstop");
                    });
                    if prev != self.filter_kind { self.dirty_dsp = true; }
                    if self.filter_kind != UiFilterKind::Off {
                        if ui.add(egui::DragValue::new(&mut self.filter_low_hz).range(1.0..=nyq).prefix("Low Hz: ")).changed() { self.dirty_dsp = true; }
                        if ui.add(egui::DragValue::new(&mut self.filter_high_hz).range(2.0..=nyq).prefix("High Hz: ")).changed() { self.dirty_dsp = true; }
                        ui.label(RichText::new("Filter Order").small().color(secondary_txt));
                        if ui.add(egui::Slider::new(&mut self.filter_order, 16..=256)).changed() { self.dirty_dsp = true; }
                    }
                });

                ui.add_space(4.0);
                ui.separator();
                ui.label(
                    RichText::new("DETECTORS & PAMGUARD")
                        .small()
                        .strong()
                        .color(Color32::from_rgb(138, 156, 178)),
                );
                ui.collapsing("Triton Remoras & PAMGuard Detectors", |ui| {
                    ui.horizontal(|ui| { ui.label("Box Label:"); ui.text_edit_singleline(&mut self.new_sel_label); });
                    ui.add(egui::DragValue::new(&mut self.det_low_hz).prefix("Low Hz: "));
                    ui.add(egui::DragValue::new(&mut self.det_high_hz).prefix("High Hz: "));
                    ui.add(egui::DragValue::new(&mut self.det_snr_db).range(1.0..=50.0).prefix("SNR/MAD: "));

                    ui.strong("Raven & Triton Detectors");
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("BLED").clicked() { self.run_detector("BLED"); }
                        if ui.button("Airgun").clicked() { self.run_detector("AIRGUN"); }
                        if ui.button("FinWhale 20Hz").clicked() { self.run_detector("FINWHALE"); }
                        if ui.button("Ship LTSA").clicked() { self.run_detector("SHIP"); }
                        if ui.button("Blue B-Call").clicked() { self.run_detector("BLUE_BCALL"); }
                        if ui.button("Fish Kernel").clicked() { self.run_detector("FISH_KERNEL"); }
                        if ui.button("XCorr Selected Box").clicked() { self.run_detector("XCORR_SELECTED"); }
                        if ui.button("VAD").clicked() { self.run_detector("VAD"); }
                    });

                    ui.add_space(4.0);
                    ui.strong("PAMGuard Modules & Classifiers");
                    egui::ComboBox::from_id_salt("pg_click_preset")
                        .selected_text(self.pamguard_click_preset.name())
                        .show_ui(ui, |ui| {
                            for p in [PamGuardClickPreset::BeakedWhaleSweep, PamGuardClickPreset::NbhfPorpoiseKogia, PamGuardClickPreset::SpermWhale, PamGuardClickPreset::Delphinid] {
                                ui.selectable_value(&mut self.pamguard_click_preset, p, p.name());
                            }
                        });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("SPICE + Click Classifier").clicked() { self.run_detector("SPICE_PAMGUARD"); }
                        if ui.button("Whistle & Moan").clicked() { self.run_detector("WHISTLE"); }
                        if ui.button("GPL Whale").clicked() { self.run_detector("GPL"); }
                    });
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.tdoa_spacing_m).range(0.05..=200.0).prefix("d=").suffix("m"));
                        if ui.button("Stereo TDOA Bearing").clicked() { self.compute_stereo_bearings_for_selections(); }
                    });

                    ui.add_space(4.0);
                    ui.strong("PAMGuard DL Frameworks");
                    egui::ComboBox::from_id_salt("pg_dl_fw")
                        .selected_text(self.pamguard_dl_fw.name())
                        .show_ui(ui, |ui| {
                            for fw in PamGuardFramework::ALL {
                                ui.selectable_value(&mut self.pamguard_dl_fw, fw, fw.name());
                            }
                        });
                    if ui.button("Run PAMGuard DL Pipeline").clicked() { self.run_detector("PAMGUARD_DL"); }
                });

                ui.add_space(4.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("METROLOGY & CALIBRATION")
                            .small()
                            .strong()
                            .color(Color32::from_rgb(138, 156, 178)),
                    );
                    if self.cal_kind != UiCalKind::Uncalibrated {
                        ui.label(
                            RichText::new("• CALIBRATED")
                                .small()
                                .strong()
                                .color(Color32::from_rgb(74, 222, 128)),
                        );
                    }
                });
                ui.collapsing("Calibration (Triton .tf & ISO 18405)", |ui| {
                    let prev_m = self.medium;
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.medium, AcousticMedium::Water, "Water (1 µPa)");
                        ui.selectable_value(&mut self.medium, AcousticMedium::Air, "Air (20 µPa)");
                    });
                    if prev_m != self.medium { self.dirty_dsp = true; }
                    let prev_c = self.cal_kind;
                    ui.radio_value(&mut self.cal_kind, UiCalKind::Uncalibrated, "Uncalibrated");
                    ui.radio_value(&mut self.cal_kind, UiCalKind::TritonTf, "Triton .tf");
                    ui.radio_value(&mut self.cal_kind, UiCalKind::IsoSensorChain, "ISO Sensor Chain");
                    if prev_c != self.cal_kind { self.dirty_dsp = true; }
                    if self.cal_kind == UiCalKind::IsoSensorChain {
                        if ui.add(egui::DragValue::new(&mut self.iso_chain.sensitivity_db_re_v_per_upa).prefix("S_h: ")).changed() { self.dirty_dsp = true; }
                        if ui.add(egui::DragValue::new(&mut self.iso_chain.preamp_gain_db).prefix("Gain dB: ")).changed() { self.dirty_dsp = true; }
                        if ui.add(egui::DragValue::new(&mut self.iso_chain.adc_v_peak).range(0.01..=100.0).prefix("V_pk: ")).changed() { self.dirty_dsp = true; }
                    }
                });

                ui.add_space(4.0);
                ui.separator();
                ui.label(
                    RichText::new("ARCHIVAL EXPORTS & REPRODUCIBILITY")
                        .small()
                        .strong()
                        .color(secondary_txt),
                );
                if ui
                    .add_sized(
                        [ui.available_width(), 28.0],
                        egui::Button::new(
                            RichText::new("Export Reproducibility Pack (.zip)")
                                .strong()
                                .color(primary_txt),
                        ),
                    )
                    .on_hover_text("Bundles 7 journal-ready artifacts (session settings, Raven TSV, CSV, JSON, Verification Certificate PDF/JSON, BibTeX)")
                    .clicked()
                {
                    self.export_reproducibility_pack();
                }
                ui.add_space(2.0);
                ui.collapsing("Exports, Tethys XML, ImageSet & Decimate", |ui| {
                    #[cfg(target_arch = "wasm32")]
                    {
                        if ui.button("Download Raven Pro TSV (.txt)").clicked() {
                            let mut s = String::from("Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tDetector\n");
                            for (i, r) in self.selections.iter().enumerate() {
                                s.push_str(&format!("{}\tSpectrogram 1\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\n", i + 1, r.channel, r.begin_time_sec, r.end_time_sec, r.low_freq_hz, r.high_freq_hz, r.label, r.confidence, r.detector_source));
                            }
                            crate::web_bridge::trigger_browser_download("selections_raven.txt", "text/tab-separated-values", s.as_bytes());
                        }
                        if ui.button("Download Audacity Labels (.txt)").clicked() {
                            let mut s = String::new();
                            for r in &self.selections {
                                s.push_str(&format!("{:.6}\t{:.6}\t{}\n", r.begin_time_sec, r.end_time_sec, r.label));
                            }
                            crate::web_bridge::trigger_browser_download("labels_audacity.txt", "text/plain", s.as_bytes());
                        }
                        if ui.button("Download Selections CSV").clicked() {
                            let mut s = String::from("begin_sec,end_sec,low_hz,high_hz,label,confidence,detector\n");
                            for r in &self.selections {
                                s.push_str(&format!("{:.6},{:.6},{:.2},{:.2},{},{:.4},{}\n", r.begin_time_sec, r.end_time_sec, r.low_freq_hz, r.high_freq_hz, r.label, r.confidence, r.detector_source));
                            }
                            crate::web_bridge::trigger_browser_download("selections.csv", "text/csv", s.as_bytes());
                        }
                        if ui.button("Download Selections JSON").clicked() {
                            if let Ok(js) = serde_json::to_string_pretty(&self.selections) {
                                crate::web_bridge::trigger_browser_download("selections.json", "application/json", js.as_bytes());
                            }
                        }
                        if ui.button("Download Hybrid Millidecade CSV").clicked() {
                            if let Some(ref w) = self.welch {
                                let hms = compute_hybrid_millidecades(&w.freqs_hz, &w.psd_db);
                                let mut s = String::from("center_hz,low_hz,high_hz,level_db\n");
                                for b in &hms {
                                    s.push_str(&format!("{:.4},{:.4},{:.4},{:.4}\n", b.center_hz, b.low_hz, b.high_hz, b.level_db));
                                }
                                crate::web_bridge::trigger_browser_download("hybrid_millidecade.csv", "text/csv", s.as_bytes());
                            }
                        }
                        ui.label(RichText::new("Desktop adds SQLite WAL, Excel .xlsx, PDF 1.4, Tethys XML, ImageSet PNG & Decimate WAV.").small().weak());
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                    if ui.button("Raven Pro TSV (.txt)").clicked() {
                        if let Some(p) = rfd::FileDialog::new().set_file_name("selections_raven.txt").save_file() { let _ = export_raven_tsv(&self.selections, &p); }
                    }
                    if ui.button("Tethys Detection XML (ITIS)").clicked() {
                        if let Some(p) = rfd::FileDialog::new().set_file_name("tethys_detections.xml").save_file() {
                            let anc = self.pager.as_ref().and_then(|pg| pg.source.meta.start_utc);
                            match export_tethys_xml(&self.selections, "AQUASONIC_DEPLOY", anc, &p) {
                                Ok(()) => self.log.info(Subsystem::Store, format!("Exported Tethys XML -> {}", p.display())),
                                Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                            }
                        }
                    }
                    if ui.button("ImageSet Spectrogram PNG").clicked() {
                        if let (Some(ref sp), Some(p)) = (&self.spec, rfd::FileDialog::new().set_file_name("spectrogram.png").save_file()) {
                            match export_spectrogram_png(sp, self.min_db, self.max_db, ImageSetColormap::Viridis, &p) {
                                Ok(()) => self.log.info(Subsystem::Store, format!("Exported ImageSet PNG -> {}", p.display())),
                                Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                            }
                        }
                    }
                    if ui.button("Hybrid Millidecade CSV (MANTA)").clicked() {
                        if let (Some(ref w), Some(p)) = (&self.welch, rfd::FileDialog::new().set_file_name("hybrid_millidecade.csv").save_file()) {
                            let hms = compute_hybrid_millidecades(&w.freqs_hz, &w.psd_db);
                            match export_hybrid_millidecade_csv(&hms, &p) {
                                Ok(()) => self.log.info(Subsystem::Store, format!("Exported {} HMS bands -> {}", hms.len(), p.display())),
                                Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                            }
                        }
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Excel .xlsx").clicked() {
                            if let (Some(b), Some(p)) = (self.build_report_bundle(), rfd::FileDialog::new().set_file_name("report.xlsx").save_file()) { let _ = export_excel_xlsx(&b, &p); }
                        }
                        if ui.button("PDF Report").clicked() {
                            if let (Some(b), Some(p)) = (self.build_report_bundle(), rfd::FileDialog::new().set_file_name("report.pdf").save_file()) { let _ = export_pdf_report(&b, &p); }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Audacity").clicked() { if let Some(p) = rfd::FileDialog::new().set_file_name("labels.txt").save_file() { let _ = export_audacity_labels(&self.selections, &p); } }
                        if ui.button("CSV").clicked() { if let Some(p) = rfd::FileDialog::new().set_file_name("selections.csv").save_file() { let _ = export_csv(&self.selections, &p); } }
                        if ui.button("JSON").clicked() { if let Some(p) = rfd::FileDialog::new().set_file_name("selections.json").save_file() { let _ = export_json(&self.selections, &p); } }
                        if ui.button("SQLite").clicked() {
                            if let Some(p) = rfd::FileDialog::new().set_file_name("project.sqlite").save_file() {
                                let _ = ProjectDatabase::open(&p).and_then(|mut db| db.insert_batch(&self.selections));
                            }
                        }
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut self.decimate_factor).range(2..=16).prefix("Decimate ").suffix("x"));
                        if ui.button("Save Decimated WAV").clicked() {
                            if let (Some(ref pg), Some(p)) = (&self.pager, rfd::FileDialog::new().set_file_name("decimated.wav").save_file()) {
                                let sr = pg.source.meta.sample_rate as f64;
                                let s0 = (self.view_start_sec * sr).round() as u64;
                                let len = ((self.view_span_sec * sr).round() as usize).min(self.mem_cfg.max_viewport_frames());
                                if let Ok(raw) = pg.read_cached_window(self.active_channel, s0, len) {
                                    if let Ok((dec, new_sr)) = decimate_signal(&raw, sr, self.decimate_factor) {
                                        let peak = dec.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-12);
                                        let norm: Vec<f64> = dec.into_iter().map(|v| v / peak).collect();
                                        let _ = save_live_wav_i16(&p, new_sr.round() as u32, &norm);
                                        self.log.info(Subsystem::Dsp, format!("Saved {}x decimated WAV ({:.0} Hz) -> {}", self.decimate_factor, new_sr, p.display()));
                                    }
                                }
                            }
                        }
                    });
                    }
                });

                ui.separator();
                egui::CollapsingHeader::new("Gold Standard, Proof & Help")
                    .default_open(true)
                    .show(ui, |ui| {
                        if ui
                            .button(RichText::new("Gold-Standard Proof & Self-Test").color(accent))
                            .clicked()
                        {
                            self.workspace = WorkspaceInterface::GoldStandardHub;
                            self.provenance_hub.active_tab = ProvenanceTab::OverviewSelfTest;
                        }
                        if ui.button("References & Citations (APA/BibTeX)").clicked() {
                            self.workspace = WorkspaceInterface::GoldStandardHub;
                            self.provenance_hub.open_references_tab();
                        }
                        if ui.button("Interactive User Guide & PDF").clicked() {
                            self.workspace = WorkspaceInterface::UserGuide;
                        }
                    });
            });
        });

        // =========================================================================
        // BOTTOM DOCKED PANEL (Diagnostics Console + Selection Table + RAM/Metrics HUD)
        // =========================================================================
        }

        if self.dock_open {
            egui::TopBottomPanel::bottom("studio_bottom_dock").resizable(true).default_height(125.0).min_height(90.0).show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.dock_tab, BottomDockTab::Console, "Diagnostics & Error Console");
                    ui.selectable_value(&mut self.dock_tab, BottomDockTab::SelectionTable, format!("Selection Table ({})", self.selections.len()));
                    ui.selectable_value(&mut self.dock_tab, BottomDockTab::MetricsAndCache, "ISO Metrics & RAM Telemetry");
                    if ui.small_button("Pop Out Console").clicked() {
                        self.detached.console = true;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    let mut dismiss_crash = false;
                    if let Some(ref cp) = self.prior_crash_log {
                        ui.separator();
                        ui.label(
                            RichText::new(format!("Prior crash log: {}", cp.display()))
                                .color(Color32::from_rgb(255, 165, 90))
                                .small(),
                        );
                        #[cfg(not(target_arch = "wasm32"))]
                        if ui.small_button("Dismiss").clicked() {
                            let _ = crash::mark_crash_log_seen(cp);
                            dismiss_crash = true;
                        }
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if dismiss_crash {
                        self.prior_crash_log = None;
                    }
                });
                ui.separator();
                match self.dock_tab {
                    BottomDockTab::Console => self.render_console_tab(ui, ctx),
                    BottomDockTab::SelectionTable => self.render_selection_table_tab(ui),
                    BottomDockTab::MetricsAndCache => self.render_metrics_cache_tab(ui),
                }
            });
        }

        // =========================================================================
        // MAIN CENTRAL STUDIO CANVAS (Adapts Cleanly to User's Chosen Workspace Interface!)
        // =========================================================================
        let mut pending_action = CanvasAction::None;
        egui::CentralPanel::default().show(ctx, |ui| {
            let show_welcome = self.pager.is_none()
                && self.ltsa.is_none()
                && matches!(
                    self.workspace,
                    WorkspaceInterface::StudioPro
                        | WorkspaceInterface::TritonClassic
                        | WorkspaceInterface::RavenPro
                );
            if show_welcome {
                self.render_welcome_launch_canvas(ui, ctx, accent);
                return;
            }

            match self.workspace {
                WorkspaceInterface::StudioPro => {
                    if let Some(j) = draw_minimap_scrubber(ui, &self.minimap_buckets, total_dur, self.view_start_sec, view_end, playhead) {
                        pending_action = CanvasAction::JumpToTime(j);
                    }
                    ui.add_space(3.0);
                    let h = ui.available_height().max(320.0);
                    if self.detached.spectrogram {
                        ui.horizontal(|ui| {
                            ui.label("Spectrogram is currently open in an independent OS window.");
                            if ui.button("Dock Back").clicked() { self.detached.spectrogram = false; }
                        });
                    } else {
                        ui.horizontal_wrapped(|ui| {
                            ui.strong("Studio Spectrogram");
                            ui.checkbox(&mut self.show_harmonics, "Harmonics (1x-5x)");
                            if ui.small_button("Pop Out Spectrogram").clicked() { self.detached.spectrogram = true; }
                            if ui.small_button("Pop Out 3D").clicked() { self.detached.surface_3d = true; }
                        });
                        let a = draw_spectrogram_canvas(ui, (h * 0.66).max(200.0), "High-Resolution Spectrogram (Drag box to log | Drag colorbar for dB | Right-click for menu | Scroll to zoom)", self.spec_tex.as_ref(), self.spec.as_ref(), self.view_start_sec, view_end, nyq, self.log_freq, self.show_harmonics, self.min_db, self.max_db, self.colormap, &self.selections, playhead, &mut self.hover_time, &mut self.sel_drag);
                        if !matches!(a, CanvasAction::None) {
                            pending_action = a;
                        }
                    }
                    ui.add_space(3.0);
                    draw_waveform_canvas(ui, (h * 0.28).max(85.0), &self.waveform_buckets, self.view_start_sec, view_end, playhead, self.hover_time);
                }
                WorkspaceInterface::TritonClassic => {
                    let h = ui.available_height().max(400.0);
                    let ltsa_h = (h * 0.22).max(90.0);
                    let spec_h = (h * 0.36).max(140.0);
                    let wave_h = (h * 0.18).max(70.0);
                    let welch_h = (h - ltsa_h - spec_h - wave_h - 18.0).max(90.0);
                    if !self.detached.ltsa {
                        let a1 = draw_ltsa_canvas(ui, ltsa_h, self.ltsa_tex.as_ref(), self.ltsa.as_ref(), total_dur, self.view_start_sec, view_end, self.min_db, self.max_db, self.colormap, &mut self.hover_time);
                        if !matches!(a1, CanvasAction::None) { pending_action = a1; }
                    }
                    ui.add_space(3.0);
                    if !self.detached.spectrogram {
                        let a2 = draw_spectrogram_canvas(ui, spec_h, "Triton Linked Spectrogram", self.spec_tex.as_ref(), self.spec.as_ref(), self.view_start_sec, view_end, nyq, self.log_freq, self.show_harmonics, self.min_db, self.max_db, self.colormap, &self.selections, playhead, &mut self.hover_time, &mut self.sel_drag);
                        if !matches!(a2, CanvasAction::None) { pending_action = a2; }
                    }
                    ui.add_space(3.0);
                    draw_waveform_canvas(ui, wave_h, &self.waveform_buckets, self.view_start_sec, view_end, playhead, self.hover_time);
                    ui.add_space(3.0);
                    let u = self.pager.as_ref().map(|p| self.active_calibration().psd_unit_label(p.source.meta.sample_repr)).unwrap_or("dB");
                    draw_welch_spectrum_canvas(ui, welch_h, self.welch.as_ref(), u);
                }
                WorkspaceInterface::RavenPro => {
                    ui.horizontal(|ui| {
                        ui.strong("Raven Pro Spectrogram");
                        ui.checkbox(&mut self.show_harmonics, "Harmonics (1x-5x)");
                    });
                    let h = ui.available_height().max(340.0);
                    pending_action = draw_spectrogram_canvas(ui, (h * 0.65).max(200.0), "Raven Pro Spectrogram (Drag boxes -> Selection Table below)", self.spec_tex.as_ref(), self.spec.as_ref(), self.view_start_sec, view_end, nyq, self.log_freq, self.show_harmonics, self.min_db, self.max_db, self.colormap, &self.selections, playhead, &mut self.hover_time, &mut self.sel_drag);
                    ui.add_space(4.0);
                    draw_waveform_canvas(ui, (h * 0.30).max(95.0), &self.waveform_buckets, self.view_start_sec, view_end, playhead, self.hover_time);
                    self.dock_open = true;
                }
                WorkspaceInterface::PamGuardModular => {
                    let h = ui.available_height().max(360.0);
                    ui.horizontal(|ui| {
                        ui.strong("PAMGuard Bearing-Time & Acoustic Modular View");
                        ui.checkbox(&mut self.show_harmonics, "Harmonics (1x-5x)");
                        if ui.button("Open Visual Flowchart").clicked() { self.workspace = WorkspaceInterface::FlowchartBuilder; }
                        if ui.small_button("Pop Out Bearing-Time").clicked() { self.detached.bearing = true; }
                    });
                    if let Some(j) = draw_bearing_time_canvas(ui, (h * 0.42).max(160.0), &self.bearings_bt, total_dur) {
                        pending_action = CanvasAction::JumpToTime(j);
                    }
                    ui.add_space(4.0);
                    let a = draw_spectrogram_canvas(ui, (h * 0.50).max(170.0), "Synchronized Spectrogram", self.spec_tex.as_ref(), self.spec.as_ref(), self.view_start_sec, view_end, nyq, self.log_freq, self.show_harmonics, self.min_db, self.max_db, self.colormap, &self.selections, playhead, &mut self.hover_time, &mut self.sel_drag); if !matches!(a, CanvasAction::None) { pending_action = a; }
                }
                WorkspaceInterface::LabelVisClickQa => {
                    ui.horizontal(|ui| {
                        ui.strong("Triton LabelVis / DetEdit & PAMGuard Click QA Dashboard");
                        if ui.button("Run SPICE + PAMGuard Classifier").clicked() { self.run_detector("SPICE_PAMGUARD"); }
                        if ui.small_button("Pop Out LabelVis").clicked() { self.detached.labelvis = true; }
                    });
                    ui.separator();
                    draw_labelvis_click_qa(ui, &self.classified_clicks, self.colormap);
                }
                WorkspaceInterface::SoundscapeRemoras => {
                    ui.horizontal(|ui| {
                        ui.strong("Triton Soundscape-Metrics & 20 Hz Fin Whale Index");
                        if ui.button("Compute Soundscape Percentiles (L5..L95)").clicked() {
                            if let Some(ref ltsa) = self.ltsa {
                                self.soundscape_pct = Some(compute_soundscape_percentiles(ltsa));
                            }
                        }
                        if ui.button("Run FinWhale 20Hz Index").clicked() { self.run_detector("FINWHALE"); }
                    });
                    ui.separator();
                    draw_soundscape_and_finwhale_canvas(ui, self.soundscape_pct.as_ref(), self.fin_whale_res.as_ref());
                }
                WorkspaceInterface::FlowchartBuilder => {
                    self.render_flowchart_embedded(ui);
                }
                WorkspaceInterface::AiStudio => {
                    self.render_ai_studio_embedded(ui);
                }
                WorkspaceInterface::Surface3D => {
                    ui.horizontal(|ui| {
                        ui.strong("3D Surface Mode:");
                        ui.selectable_value(&mut self.surface_3d_mode, Surface3dMode::ShadedSolid, "Shaded Solid");
                        ui.selectable_value(&mut self.surface_3d_mode, Surface3dMode::WireframeMesh, "Wireframe Mesh");
                        ui.selectable_value(&mut self.surface_3d_mode, Surface3dMode::WaterfallSlices, "Waterfall Slices");
                        if ui.button("Reset Camera").clicked() { self.yaw_3d = 0.65; self.pitch_3d = 0.55; self.zoom_3d = 1.0; self.pan_3d = [0.0, 0.0]; }
                        if ui.small_button("Pop Out 3D").clicked() { self.detached.surface_3d = true; }
                    });
                    let h = ui.available_height().max(320.0);
                    draw_3d_waterfall_canvas(ui, h, self.spec.as_ref(), self.min_db, self.max_db, self.colormap, self.surface_3d_mode, &mut self.yaw_3d, &mut self.pitch_3d, &mut self.zoom_3d, &mut self.pan_3d);
                }
                WorkspaceInterface::LiveRealtime => {
                    self.render_live_realtime_view(ui, ctx);
                }
                WorkspaceInterface::FileInspector => {
                    self.render_file_inspector(ui);
                }
                WorkspaceInterface::GoldStandardHub => {
                    self.render_gold_standard_hub(ui, ctx, accent, false);
                }
                WorkspaceInterface::UserGuide => {
                    self.render_user_guide(ui, ctx, accent, false);
                }
            }
        });
        self.apply_canvas_action(pending_action, total_dur);

        // =========================================================================
        // TRUE NATIVE OS MULTI-WINDOW POP-OUTS (Move Any Panel to Any Monitor!)
        // =========================================================================
        self.render_detached_os_windows(ctx, total_dur, nyq, view_end, playhead);
    }
}

impl AquaSonicApp {
    fn render_welcome_launch_canvas(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, accent: Color32) {
        let mut open_clicked = false;
        let mut demo_clicked = false;
        let mut selftest_clicked = false;

        let is_dark = ui.visuals().dark_mode;
        let primary_txt = if is_dark {
            Color32::from_rgb(241, 245, 249) // #F1F5F9
        } else {
            Color32::from_rgb(15, 23, 42)
        };
        let secondary_txt = if is_dark {
            Color32::from_rgb(148, 163, 184) // #94A3B8
        } else {
            Color32::from_rgb(71, 85, 105)
        };
        let card_fill = if is_dark {
            Color32::from_rgb(19, 25, 36) // #131924
        } else {
            Color32::from_rgb(255, 255, 255)
        };
        let card_border = if is_dark {
            Color32::from_rgb(38, 50, 69) // #263245
        } else {
            Color32::from_rgb(203, 213, 225)
        };

        egui::ScrollArea::vertical().show(ui, |ui| {
            let avail_h = ui.available_height();
            ui.add_space(((avail_h - 430.0) * 0.25).clamp(16.0, 64.0));

            ui.vertical_centered(|ui| {
                // Minimalist AquaSonic resonant-crest wave hero emblem matching assets/logo.svg
                crate::icon::draw_hero_logo(ui, 88.0, accent);

                ui.add_space(12.0);
                ui.label(
                    RichText::new("AquaSonic v1.0.0 (2027)")
                        .strong()
                        .size(23.0)
                        .color(primary_txt),
                );
                ui.add_space(3.0);
                ui.label(
                    RichText::new(
                        "MATLAB-Independent Rust Bioacoustics & Marine PAM Workstation • ISO 18405 Verified",
                    )
                    .size(13.0)
                    .color(secondary_txt),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Drag & drop any .wav, .x.wav, .flac, .mp3, .ogg, .ltsa, .ltsa64, or .tf file anywhere onto this window",
                    )
                    .small()
                    .color(secondary_txt),
                );
            });

            ui.add_space(20.0);

            // 3 Unified Monochrome Dark Slate Action Cards — Exact Equal Height (172 px), Bottom-Aligned Buttons
            let max_w = ui.available_width().min(860.0);
            let side_pad = ((ui.available_width() - max_w) * 0.5).max(8.0);
            let cards: [(&str, &str, &str); 3] = [
                (
                    "Open Audio / LTSA / .tf",
                    "Inspect WAV, RF64, Scripps .x.wav, FLAC, OGG, MP3, Triton .ltsa, .ltsa64, or .tf hydrophone transfer functions.",
                    "Browse Local File...",
                ),
                (
                    "Load Real Demo Clip",
                    "Explore DCLDE 2011 Bottlenose Dolphin (192 kHz WAV), Cape Cod Stereo Whale (FLAC), or Forest Bird Chorus (OGG).",
                    "▶ Load Dolphin 192 kHz",
                ),
                (
                    "Gold-Standard Self-Test",
                    "Verify 8 live physics, ISO 18405 calibration, zero-phase filter, detector & ONNX parity checks directly on this machine.",
                    "▶ Run Self-Verification",
                ),
            ];

            ui.horizontal(|ui| {
                ui.add_space(side_pad);
                ui.allocate_ui(egui::vec2(max_w, 176.0), |ui| {
                    ui.columns(3, |cols| {
                        for (idx, (title, body, btn_label)) in cards.iter().enumerate() {
                            let col_ui = &mut cols[idx];
                            let card_size = egui::vec2(col_ui.available_width(), 172.0);
                            let (card_rect, card_resp) =
                                col_ui.allocate_exact_size(card_size, egui::Sense::hover());
                            let hovered =
                                card_resp.hovered() || col_ui.rect_contains_pointer(card_rect);
                            let stroke_col = if hovered { accent } else { card_border };

                            let painter = col_ui.painter_at(card_rect);
                            painter.rect_filled(
                                card_rect,
                                egui::CornerRadius::same(8),
                                card_fill,
                            );
                            painter.rect_stroke(
                                card_rect,
                                egui::CornerRadius::same(8),
                                egui::Stroke::new(1.0_f32, stroke_col),
                                egui::StrokeKind::Inside,
                            );

                            let inner_rect = card_rect.shrink(14.0);
                            let mut clicked = false;
                            col_ui.allocate_new_ui(
                                egui::UiBuilder::new().max_rect(inner_rect),
                                |ui| {
                                    ui.label(
                                        RichText::new(*title)
                                            .strong()
                                            .size(14.5)
                                            .color(primary_txt),
                                    );
                                    ui.add_space(6.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(*body)
                                                .size(12.0)
                                                .color(secondary_txt),
                                        )
                                        .wrap(),
                                    );

                                    // Bottom-aligned centered full-width action button on exact same baseline
                                    ui.with_layout(
                                        egui::Layout::bottom_up(egui::Align::Center),
                                        |ui| {
                                            let btn = egui::Button::new(
                                                RichText::new(*btn_label)
                                                    .strong()
                                                    .size(12.5)
                                                    .color(if hovered { accent } else { primary_txt }),
                                            )
                                            .corner_radius(egui::CornerRadius::same(5));
                                            if ui
                                                .add_sized([ui.available_width(), 30.0], btn)
                                                .clicked()
                                            {
                                                clicked = true;
                                            }
                                        },
                                    );
                                },
                            );

                            if clicked {
                                match idx {
                                    0 => open_clicked = true,
                                    1 => demo_clicked = true,
                                    _ => selftest_clicked = true,
                                }
                            }
                        }
                    });
                });
            });

            ui.add_space(16.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(
                        "Shortcuts: Space (Play/Stop) • Left/Right (Page) • Y/N (Confirm/Reject) • Right-Click (Context Menu) • ? / F1 (All Shortcuts)",
                    )
                    .monospace()
                    .small()
                    .color(secondary_txt),
                );
            });
        });

        if open_clicked {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(p) = rfd::FileDialog::new()
                .set_title("Open Any Audio / LTSA / .tf")
                .pick_file()
            {
                self.open_path(p);
            }
            #[cfg(target_arch = "wasm32")]
            crate::web_bridge::trigger_browser_file_picker(self.web_tx.clone(), ctx.clone());
        } else if demo_clicked {
            self.load_demo_clip(1, ctx);
        } else if selftest_clicked {
            self.workspace = WorkspaceInterface::GoldStandardHub;
            self.provenance_hub.active_tab = ProvenanceTab::OverviewSelfTest;
            self.provenance_hub.run_self_test(&self.log);
        }
    }

    fn render_flowchart_embedded(&mut self, ui: &mut egui::Ui) {
        let onnx_pair = match (&self.ai_studio.loaded_session, &self.ai_studio.loaded_manifest) {
            (Some(s), Some(m)) => Some((s, m)),
            _ => None,
        };
        let t_start = now_ms();
        if let Some(res) = self.flowchart_studio.render(
            ui,
            self.pager.as_ref(),
            self.active_channel,
            (self.view_start_sec, self.view_span_sec),
            onnx_pair,
            &self.log,
        ) {
            self.last_dsp_ms = (now_ms() - t_start).max(0.01);
            self.last_dsp_label = "FLOW";
            let src = self.pager.as_ref().map(|p| p.source.meta.path.display().to_string()).unwrap_or_else(|| "flowchart".into());
            let ch1 = (self.active_channel + 1) as u16;
            for d in &res.detections {
                self.selections.push(SelectionRecord::from_detection("FLOWCHART", &src, ch1, d));
            }
            if !res.classified_clicks.is_empty() {
                self.classified_clicks = res.classified_clicks;
            }
            if !res.bearings_time_deg.is_empty() {
                self.bearings_bt = res.bearings_time_deg;
            }
            self.dock_open = true;
            self.dock_tab = BottomDockTab::SelectionTable;
        }
    }

    fn render_ai_studio_embedded(&mut self, ui: &mut egui::Ui) {
        match self.ai_studio.render(ui, self.pager.as_ref(), self.active_channel, &self.selections, self.selected_row, &self.log) {
            AiStudioAction::JumpToTime(t) => {
                self.view_start_sec = (t - 0.5 * self.view_span_sec).max(0.0);
                self.workspace = WorkspaceInterface::StudioPro;
                self.dirty_dsp = true;
            }
            AiStudioAction::AddSelections(recs) => {
                self.selections.extend(recs);
                self.dock_open = true;
                self.dock_tab = BottomDockTab::SelectionTable;
            }
            AiStudioAction::None => {}
        }
    }

    fn render_live_realtime_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Live Real-Time Microphone / Hydrophone Monitor & Recorder");
        ui.horizontal_wrapped(|ui| {
            if !self.live_input.is_active() {
                if ui.button("▶ Start Live Monitoring").clicked() {
                    if let Err(e) = self.live_input.start_monitoring(10) {
                        self.log.error(Subsystem::Audio, None, None, e.to_string(), Some("Connect a microphone or USB hydrophone ADC.".into()));
                    } else {
                        self.log.info(Subsystem::Audio, format!("Live monitoring started on '{}' @ {} Hz", self.live_input.device_name, self.live_input.sample_rate));
                    }
                }
            } else {
                if ui.button("■ Stop Monitoring").clicked() { self.live_input.stop(); }
                if !self.live_input.is_recording() {
                    if ui.button("[REC] Start Recording WAV").clicked() { self.live_input.start_recording(); }
                } else {
                    if ui.button(format!("■ Stop & Save WAV ({:.1}s)", self.live_input.recorded_duration_sec())).clicked() {
                        let rec = self.live_input.stop_recording_and_take();
                        let sr = self.live_input.sample_rate;
                        #[cfg(not(target_arch = "wasm32"))]
                        if let Some(p) = rfd::FileDialog::new().set_file_name("live_recording.wav").save_file() {
                            match save_live_wav_i16(&p, sr, &rec) {
                                Ok(()) => {
                                    self.log.info(Subsystem::Audio, format!("Saved live WAV ({:.2} s) -> {}", rec.len() as f64 / sr as f64, p.display()));
                                    self.open_path(p);
                                }
                                Err(e) => self.log.error(Subsystem::Audio, Some(p), None, e.to_string(), None),
                            }
                        }
                        #[cfg(target_arch = "wasm32")]
                        { let _ = (rec, sr); }
                    }
                }
                ui.monospace(format!("Device: {} ({} Hz)", self.live_input.device_name, self.live_input.sample_rate));
            }
        });

        draw_live_vu_meter(ui, self.live_input.peak_dbfs());
        ui.separator();

        // Real-time scrolling live spectrogram!
        if self.live_input.is_active() {
            let ring = self.live_input.snapshot_ring();
            let sr = self.live_input.sample_rate as f64;
            if ring.len() >= 1024 {
                if let Ok(sp) = compute_spectrogram(
                    &ring,
                    sr,
                    &SpectrogramConfig { nfft: 512, overlap_pct: 50.0, window: WindowKind::HannSymmetric, detrend_mean: true },
                    &CalibrationMode::Uncalibrated,
                    aquasonic_core::SampleRepresentation::NormalizedFullScale,
                ) {
                    let img = render_db_matrix_to_image(&sp.psd_db_f32, sp.ntime, sp.nfreq, -110.0, -10.0, self.brightness_db, self.contrast_pct, self.log_freq, sr * 0.5, self.colormap);
                    match &mut self.live_tex {
                        Some(h) => h.set(img, TextureOptions::LINEAR),
                        None => self.live_tex = Some(ctx.load_texture("live_spec_tex", img, TextureOptions::LINEAR)),
                    }
                }
            }
            let avail_h = ui.available_height().max(240.0);
            let _ = draw_spectrogram_canvas(ui, avail_h, "Live Real-Time Scrolling Spectrogram (Last 10 s)", self.live_tex.as_ref(), None, 0.0, 10.0, sr * 0.5, self.log_freq, self.show_harmonics, -110.0, -10.0, self.colormap, &[], None, &mut self.hover_time, &mut self.sel_drag);
        } else {
            ui.label("Click 'Start Live Monitoring' above to stream live audio from your microphone or USB hydrophone interface.");
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn render_detached_os_windows(
        &mut self,
        _ctx: &egui::Context,
        _total_dur: f64,
        _nyq: f64,
        _view_end: f64,
        _playhead: Option<f64>,
    ) {}

    #[cfg(not(target_arch = "wasm32"))]
    fn render_detached_os_windows(
        &mut self,
        ctx: &egui::Context,
        total_dur: f64,
        nyq: f64,
        view_end: f64,
        playhead: Option<f64>,
    ) {
        if self.detached.spectrogram {
            let mut close = false;
            let mut act = CanvasAction::None;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_spec"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — Detached Spectrogram").with_inner_size([1120.0, 580.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        let h = ui.available_height().max(260.0);
                        act = draw_spectrogram_canvas(ui, h, "Detached Multi-Monitor Spectrogram", self.spec_tex.as_ref(), self.spec.as_ref(), self.view_start_sec, view_end, nyq, self.log_freq, self.show_harmonics, self.min_db, self.max_db, self.colormap, &self.selections, playhead, &mut self.hover_time, &mut self.sel_drag);
                    });
                },
            );
            if close { self.detached.spectrogram = false; }
            self.apply_canvas_action(act, total_dur);
        }

        if self.detached.ltsa {
            let mut close = false;
            let mut act = CanvasAction::None;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_ltsa"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — Detached LTSA").with_inner_size([1080.0, 360.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        let h = ui.available_height().max(220.0);
                        act = draw_ltsa_canvas(ui, h, self.ltsa_tex.as_ref(), self.ltsa.as_ref(), total_dur, self.view_start_sec, view_end, self.min_db, self.max_db, self.colormap, &mut self.hover_time);
                    });
                },
            );
            if close { self.detached.ltsa = false; }
            self.apply_canvas_action(act, total_dur);
        }

        if self.detached.surface_3d {
            let mut close = false;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_3d"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — Detached 3D Spectrogram").with_inner_size([980.0, 660.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        let h = ui.available_height().max(280.0);
                        draw_3d_waterfall_canvas(ui, h, self.spec.as_ref(), self.min_db, self.max_db, self.colormap, self.surface_3d_mode, &mut self.yaw_3d, &mut self.pitch_3d, &mut self.zoom_3d, &mut self.pan_3d);
                    });
                },
            );
            if close { self.detached.surface_3d = false; }
        }

        if self.detached.flowchart {
            let mut close = false;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_flow"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — Visual Model Flowchart").with_inner_size([1180.0, 680.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| { self.render_flowchart_embedded(ui); });
                },
            );
            if close { self.detached.flowchart = false; }
        }

        if self.detached.labelvis {
            let mut close = false;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_labelvis"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — LabelVis Click QA").with_inner_size([1020.0, 560.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| { draw_labelvis_click_qa(ui, &self.classified_clicks, self.colormap); });
                },
            );
            if close { self.detached.labelvis = false; }
        }

        if self.detached.bearing {
            let mut close = false;
            let mut jump = None;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_bearing"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — PAMGuard Bearing-Time").with_inner_size([920.0, 440.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        let h = ui.available_height().max(260.0);
                        jump = draw_bearing_time_canvas(ui, h, &self.bearings_bt, total_dur);
                    });
                },
            );
            if close { self.detached.bearing = false; }
            if let Some(t) = jump { self.apply_canvas_action(CanvasAction::JumpToTime(t), total_dur); }
        }

        if self.detached.ai_studio {
            let mut close = false;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_ai"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — AI Studio").with_inner_size([1080.0, 720.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| { self.render_ai_studio_embedded(ui); });
                },
            );
            if close { self.detached.ai_studio = false; }
        }

        if self.detached.console {
            let mut close = false;
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_console"),
                ViewportBuilder::default().with_title("AquaSonic v1.0 — Diagnostics & Error Console").with_inner_size([920.0, 420.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| { self.render_console_tab(ui, vctx); });
                },
            );
            if close { self.detached.console = false; }
        }

        if self.detached.gold_standard {
            let mut close = false;
            let accent = self.theme.accent();
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_gold_standard"),
                ViewportBuilder::default()
                    .with_title("AquaSonic v1.0 — Gold-Standard Proof & Verification Hub")
                    .with_inner_size([1160.0, 740.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        self.render_gold_standard_hub(ui, vctx, accent, true);
                    });
                },
            );
            if close { self.detached.gold_standard = false; }
        }

        if self.detached.user_guide {
            let mut close = false;
            let accent = self.theme.accent();
            ctx.show_viewport_immediate(
                ViewportId::from_hash_of("aquasonic_win_user_guide"),
                ViewportBuilder::default()
                    .with_title("AquaSonic v1.0 — Interactive User Guide & Documentation")
                    .with_inner_size([1120.0, 720.0]),
                |vctx, _| {
                    if vctx.input(|i| i.viewport().close_requested()) { close = true; }
                    egui::CentralPanel::default().show(vctx, |ui| {
                        self.render_user_guide(ui, vctx, accent, true);
                    });
                },
            );
            if close { self.detached.user_guide = false; }
        }
    }

    fn render_gold_standard_hub(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        accent: Color32,
        is_detached: bool,
    ) {
        match self.provenance_hub.render(ui, ctx, &self.log, accent, is_detached) {
            ProvenanceHubAction::PopOutHub => {
                self.detached.gold_standard = true;
            }
            ProvenanceHubAction::OpenTutorialPdf => {
                let _ = open_doc_pdf(TUTORIAL_PDF_NAME, &self.log);
            }
            ProvenanceHubAction::OpenDossierPdf => {
                let _ = open_doc_pdf(DOSSIER_PDF_NAME, &self.log);
            }
            ProvenanceHubAction::OpenChroniclePdf => {
                let _ = open_doc_pdf(CHRONICLE_PDF_NAME, &self.log);
            }
            ProvenanceHubAction::None => {}
        }
    }

    fn render_user_guide(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        accent: Color32,
        is_detached: bool,
    ) {
        match self.user_guide.render(ui, &self.log, accent, is_detached) {
            UserGuideAction::SwitchWorkspace(ws) => {
                self.workspace = ws;
            }
            UserGuideAction::LoadDemoClip(idx) => {
                self.load_demo_clip(idx, ctx);
                self.workspace = WorkspaceInterface::StudioPro;
            }
            UserGuideAction::RunSelfTest => {
                self.workspace = WorkspaceInterface::GoldStandardHub;
                self.provenance_hub.active_tab = ProvenanceTab::OverviewSelfTest;
                self.provenance_hub.run_self_test(&self.log);
            }
            UserGuideAction::PopOutGuide => {
                self.detached.user_guide = true;
            }
            UserGuideAction::None => {}
        }
    }

    fn render_console_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_info, "INFO");
            ui.checkbox(&mut self.show_warn, "WARN");
            ui.checkbox(&mut self.show_err, "ERROR");
            ui.separator();
            if ui.button("Copy Full Error Report").clicked() {
                let text = self.log.snapshot().iter().map(|e| e.format_line()).collect::<Vec<_>>().join("\n");
                ctx.copy_text(text);
            }
            if ui.button("Clear").clicked() { self.log.clear(); }
        });
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            for entry in self.log.snapshot() {
                let show = match entry.severity {
                    DiagnosticSeverity::Info => self.show_info,
                    DiagnosticSeverity::Warning => self.show_warn,
                    DiagnosticSeverity::Error => self.show_err,
                };
                if !show { continue; }
                let col = match entry.severity {
                    DiagnosticSeverity::Info => Color32::from_rgb(175, 200, 220),
                    DiagnosticSeverity::Warning => Color32::from_rgb(255, 205, 80),
                    DiagnosticSeverity::Error => Color32::from_rgb(255, 100, 100),
                };
                ui.label(RichText::new(entry.format_line()).monospace().size(11.0).color(col));
            }
        });
    }

    fn render_selection_table_tab(&mut self, ui: &mut egui::Ui) {
        let mut jump_to = None;
        let mut play_sel = None;
        let mut del_i = None;
        let mut ctx_xcorr = false;
        let mut ctx_iso = false;
        let mut ctx_confirm: Option<usize> = None;
        let mut ctx_reject: Option<usize> = None;
        let mut ctx_repro = false;
        ui.horizontal(|ui| {
            if let Some(idx) = self.selected_row {
                if let Some(sel) = self.selections.get_mut(idx) {
                    if ui.button("[OK] Confirm (Y)").clicked() { sel.review_status = ReviewStatus::Confirmed; }
                    if ui.button("[X] Reject (N)").clicked() { sel.review_status = ReviewStatus::Rejected; }
                    if ui.button("▶ Play").clicked() { play_sel = Some((sel.begin_time_sec, (sel.end_time_sec - sel.begin_time_sec).max(0.05))); }
                    if ui.button("Delete").clicked() { del_i = Some(idx); }
                }
            }
            if ui.button("Clear All").clicked() { self.selections.clear(); self.selected_row = None; }
        });

        TableBuilder::new(ui)
            .striped(true)
            .resizable(true)
            .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
            .column(Column::initial(36.0))
            .column(Column::initial(78.0))
            .column(Column::initial(78.0))
            .column(Column::initial(105.0))
            .column(Column::initial(130.0))
            .column(Column::initial(58.0))
            .column(Column::initial(110.0))
            .column(Column::initial(82.0))
            .column(Column::remainder())
            .header(20.0, |mut h| {
                for title in ["#", "Begin(s)", "End(s)", "Band(Hz)", "Label", "Conf", "Detector", "Review", "Notes"] {
                    h.col(|ui| { ui.strong(title); });
                }
            })
            .body(|body| {
                body.rows(19.0, self.selections.len(), |mut row| {
                    let i = row.index();
                    let r = &self.selections[i];
                    let r_begin = r.begin_time_sec;
                    let r_end = r.end_time_sec;
                    row.col(|ui| {
                        let resp = ui.selectable_label(self.selected_row == Some(i), format!("{}", i + 1));
                        if resp.clicked() {
                            self.selected_row = Some(i);
                            jump_to = Some((r_begin, r_end));
                        }
                        resp.context_menu(|ui| {
                            self.selected_row = Some(i);
                            if ui.button("▶ Play Selection").clicked() {
                                play_sel = Some((r_begin, (r_end - r_begin).max(0.05)));
                                ui.close_menu();
                            }
                            if ui.button("ISO 18405 Metrics").clicked() {
                                ctx_iso = true;
                                ui.close_menu();
                            }
                            if ui.button("Use as XCorr Template").clicked() {
                                ctx_xcorr = true;
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui.button("Confirm (Y)").clicked() {
                                ctx_confirm = Some(i);
                                ui.close_menu();
                            }
                            if ui.button("Reject (N)").clicked() {
                                ctx_reject = Some(i);
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui.button("Export Reproducibility Pack (.zip)").clicked() {
                                ctx_repro = true;
                                ui.close_menu();
                            }
                        });
                    });
                    row.col(|ui| { ui.monospace(format!("{:.3}", r.begin_time_sec)); });
                    row.col(|ui| { ui.monospace(format!("{:.3}", r.end_time_sec)); });
                    row.col(|ui| { ui.monospace(format!("{:.0}-{:.0}", r.low_freq_hz, r.high_freq_hz)); });
                    row.col(|ui| {
                        let resp = ui.selectable_label(self.selected_row == Some(i), &r.label);
                        if resp.clicked() {
                            self.selected_row = Some(i);
                            jump_to = Some((r_begin, r_end));
                        }
                        resp.context_menu(|ui| {
                            self.selected_row = Some(i);
                            if ui.button("▶ Play Selection").clicked() {
                                play_sel = Some((r_begin, (r_end - r_begin).max(0.05)));
                                ui.close_menu();
                            }
                            if ui.button("ISO 18405 Metrics").clicked() {
                                ctx_iso = true;
                                ui.close_menu();
                            }
                            if ui.button("Use as XCorr Template").clicked() {
                                ctx_xcorr = true;
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui.button("Confirm (Y)").clicked() {
                                ctx_confirm = Some(i);
                                ui.close_menu();
                            }
                            if ui.button("Reject (N)").clicked() {
                                ctx_reject = Some(i);
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui.button("Export Reproducibility Pack (.zip)").clicked() {
                                ctx_repro = true;
                                ui.close_menu();
                            }
                        });
                    });
                    row.col(|ui| { ui.monospace(format!("{:.2}", r.confidence)); });
                    row.col(|ui| { ui.label(&r.detector_source); });
                    row.col(|ui| { ui.label(r.review_status.as_str()); });
                    row.col(|ui| { ui.label(&r.notes); });
                });
            });

        if let Some((s, e)) = jump_to { self.view_start_sec = (0.5 * (s + e) - 0.5 * self.view_span_sec).max(0.0); self.dirty_dsp = true; }
        if let Some((s, d)) = play_sel { self.play_range(s, d); }
        if let Some(i) = ctx_confirm { if let Some(s) = self.selections.get_mut(i) { s.review_status = ReviewStatus::Confirmed; } }
        if let Some(i) = ctx_reject { if let Some(s) = self.selections.get_mut(i) { s.review_status = ReviewStatus::Rejected; } }
        if ctx_iso { self.dock_open = true; self.dock_tab = BottomDockTab::MetricsAndCache; }
        if ctx_xcorr { self.run_detector("XCORR_SELECTED"); }
        if ctx_repro { self.export_reproducibility_pack(); }
        if let Some(i) = del_i { if i < self.selections.len() { self.selections.remove(i); self.selected_row = None; } }
    }

    fn render_metrics_cache_tab(&self, ui: &mut egui::Ui) {
        ui.columns(3, |cols| {
            cols[0].strong("Active Window ISO 18405 Metrics");
            if let Some(ref m) = self.window_metrics {
                cols[0].monospace(format!("SPL RMS:    {:.2} dB", m.spl_rms_db));
                cols[0].monospace(format!("SPL Peak:   {:.2} dB", m.spl_peak_db));
                cols[0].monospace(format!("SEL (1 s):  {:.2} dB", m.sel_db));
                cols[0].monospace(format!("Peak Freq:  {:.1} Hz (90% BW: {:.1} Hz)", m.peak_freq_hz, m.bw_90_hz));
            }
            cols[1].strong("Ecoacoustic Indices");
            if let Some(ref eco) = self.window_eco {
                cols[1].monospace(format!("ACI:  {:.2} | ADI: {:.3}", eco.aci, eco.adi));
                cols[1].monospace(format!("AEI:  {:.3} | BI:  {:.2}", eco.aei, eco.bi));
                cols[1].monospace(format!("NDSI: {:.3}", eco.ndsi));
            }
            cols[2].strong("User RAM Telemetry & Hardware");
            cols[2].monospace(format!("GPU: {}", self.renderer_name));
            cols[2].monospace(format!("RAM Budget: {} MB / {} MB Physical", self.mem_cfg.total_budget_mb, self.mem_cfg.system_ram_mb));
            if let Some(ref pg) = self.pager {
                let (a, s) = pg.stats();
                cols[2].monospace(format!("Audio Cache: {:.1} / {:.0} MB", a.bytes_used as f64 / 1_048_576.0, a.max_bytes as f64 / 1_048_576.0));
                cols[2].monospace(format!("Spec Cache:  {:.1} / {:.0} MB", s.bytes_used as f64 / 1_048_576.0, s.max_bytes as f64 / 1_048_576.0));
            }
        });
    }

    fn render_file_inspector(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Audio File Health & Binary Header Inspector");
            ui.separator();
            let Some(ref pg) = self.pager else {
                ui.label("Drop any audio or .ltsa file onto AquaSonic to inspect its headers.");
                return;
            };
            let m = &pg.source.meta;
            egui::Grid::new("insp_grid").striped(true).show(ui, |ui| {
                ui.strong("Path"); ui.monospace(m.path.display().to_string()); ui.end_row();
                ui.strong("True Container"); ui.monospace(m.container.display_name()); ui.end_row();
                ui.strong("Sample Rate"); ui.monospace(format!("{} Hz", m.sample_rate)); ui.end_row();
                ui.strong("Channels / Bits"); ui.monospace(format!("{} ch | {:?} bits", m.num_channels, m.bits_per_sample)); ui.end_row();
                ui.strong("Duration / Frames"); ui.monospace(format!("{:.4} s ({} frames)", m.duration_sec, m.total_frames)); ui.end_row();
                ui.strong("Timestamp Origin"); ui.monospace(format!("{:?} | {:?}", m.time_origin, m.start_utc)); ui.end_row();
            });
            if let Some(ref h) = self.health {
                ui.add_space(8.0);
                for note in &h.notes {
                    ui.label(RichText::new(format!("• {}", note)).color(Color32::from_rgb(255, 200, 90)));
                }
            }
            if let Some(ref harp) = m.harp {
                ui.add_space(8.0);
                ui.monospace(format!("HARP: Site={} Exp={} Depth={}m RawFiles={}", harp.site_name, harp.experiment_name, harp.depth_m, harp.raw_files.len()));
            }
        });
    }
}