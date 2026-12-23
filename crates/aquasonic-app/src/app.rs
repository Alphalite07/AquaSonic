use crate::ai_studio::{AiStudioAction, AiStudioState};
use crate::canvas::{
    draw_3d_waterfall_canvas, draw_ltsa_canvas, draw_spectrogram_canvas, draw_waveform_canvas,
    draw_welch_spectrum_canvas, CanvasAction, SelectionDragState,
};
use crate::colormap::{render_db_matrix_to_image, Colormap};
use crate::crash;
use aquasonic_audio::{AudioPlayer, PlaybackSettings};
use aquasonic_cache::{ActiveFilterSpec, PagedAudioEngine, PeakBucket, WaveformMipmap};
use aquasonic_core::{
    AcousticMedium, CalibrationMode, DiagnosticLog, DiagnosticSeverity, SensorCalibrationChain,
    Subsystem, TransferFunction,
};
use aquasonic_detect::{
    run_bled, run_ship_detector, run_spice_click_detector, run_vad_segmenter, BledConfig,
    ShipDetectorConfig, SpiceClickConfig, VadConfig,
};
use aquasonic_dsp::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_ltsa_columns,
    compute_mel_spectrogram, compute_selection_metrics, compute_spectrogram, compute_welch_psd,
    EcoacousticIndices, FilterBand, LtsaConfig, LtsaResult, SelectionMetrics, SpectrogramConfig,
    SpectrogramResult, WelchResult, WindowKind,
};
use aquasonic_io::{
    sniff_file, AudioFileHealth, ContainerKind, Ltsa64File, LtsaFile, UniversalAudioSource,
};
use aquasonic_store::{
    export_audacity_labels, export_csv, export_excel_xlsx, export_json, export_pdf_report,
    export_raven_tsv, import_raven_tsv, AnalysisReportBundle, ProjectDatabase, ReviewStatus,
    SelectionRecord,
};
use chrono::Utc;
use egui::{Color32, RichText, TextureHandle, TextureOptions};
use egui_extras::{Column, TableBuilder};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainViewTab {
    Triton4Panel,
    MelSpectrogram,
    Waterfall3D,
    AiStudio,
    FileInspector,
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

pub struct AquaSonicApp {
    // Core diagnostics & runtime state
    log: DiagnosticLog,
    renderer_name: String,
    prior_crash_log: Option<PathBuf>,

    // Active loaded media
    pager: Option<PagedAudioEngine>,
    mipmap: Option<WaveformMipmap>,
    health: Option<AudioFileHealth>,
    active_channel: usize,

    // Computed scientific views (cached for zero-FFT colormap/contrast updates)
    ltsa: Option<LtsaResult>,
    /// Time span the LTSA texture actually covers (overview LTSA is
    /// bounded to the first 10 min; mapping it over the full file
    /// duration would misplace clicks/brackets on long files).
    ltsa_span_sec: f64,
    spec: Option<SpectrogramResult>,
    mel_db: Option<Vec<f32>>,
    welch: Option<WelchResult>,
    window_metrics: Option<SelectionMetrics>,
    window_eco: Option<EcoacousticIndices>,
    waveform_buckets: Vec<PeakBucket>,

    // GPU textures
    ltsa_tex: Option<TextureHandle>,
    spec_tex: Option<TextureHandle>,
    mel_tex: Option<TextureHandle>,
    dirty_dsp: bool,
    dirty_textures: bool,

    // Viewport & Display parameters
    main_tab: MainViewTab,
    ai_studio: AiStudioState,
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
    n_mels: usize,
    yaw_3d: f32,
    pitch_3d: f32,
    hover_time: Option<f64>,
    sel_drag: SelectionDragState,

    // Real-time halo-padded filter controls
    filter_kind: UiFilterKind,
    filter_low_hz: f64,
    filter_high_hz: f64,
    filter_order: usize,

    // Calibration controls (Triton .tf + ISO 18405/1683)
    cal_kind: UiCalKind,
    medium: AcousticMedium,
    loaded_tf: Option<TransferFunction>,
    iso_chain: SensorCalibrationChain,

    // Detector parameters
    det_low_hz: f64,
    det_high_hz: f64,
    det_snr_db: f64,
    new_sel_label: String,

    // Selection Table & SQLite
    selections: Vec<SelectionRecord>,
    selected_row: Option<usize>,

    // Playback engine
    player: AudioPlayer,
    playback_settings: PlaybackSettings,

    initial_path: Option<PathBuf>,

    // Console filters
    show_info: bool,
    show_warn: bool,
    show_err: bool,
}

impl AquaSonicApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        log: DiagnosticLog,
        renderer_name: String,
        initial_path: Option<PathBuf>,
    ) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let prior_crash_log = crash::find_latest_crash_log();
        if let Some(ref p) = prior_crash_log {
            log.warn(
                Subsystem::System,
                Some(p.clone()),
                None,
                "Detected crash log from a previous session.",
                Some("Review the log file or share it when reporting bugs.".into()),
            );
        }
        log.info(
            Subsystem::System,
            format!("AquaSonic ready | Graphics backend: {}", renderer_name),
        );

        Self {
            log,
            renderer_name,
            prior_crash_log,
            pager: None,
            mipmap: None,
            health: None,
            active_channel: 0,
            ltsa: None,
            ltsa_span_sec: 0.0,
            spec: None,
            mel_db: None,
            welch: None,
            window_metrics: None,
            window_eco: None,
            waveform_buckets: Vec::new(),
            ltsa_tex: None,
            spec_tex: None,
            mel_tex: None,
            dirty_dsp: false,
            dirty_textures: false,
            main_tab: MainViewTab::Triton4Panel,
            ai_studio: AiStudioState::default(),
            dock_tab: BottomDockTab::Console,
            dock_open: true,
            view_start_sec: 0.0,
            view_span_sec: 10.0,
            spec_cfg: SpectrogramConfig::default(),
            ltsa_tave_sec: 5.0,
            colormap: Colormap::Viridis,
            min_db: -40.0,
            max_db: 60.0,
            brightness_db: 0.0,
            contrast_pct: 100.0,
            log_freq: false,
            n_mels: 128,
            yaw_3d: 0.65,
            pitch_3d: 0.55,
            hover_time: None,
            sel_drag: SelectionDragState::default(),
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
            new_sel_label: "Call".into(),
            selections: Vec::new(),
            selected_row: None,
            player: AudioPlayer::new(),
            playback_settings: PlaybackSettings::default(),
            initial_path,
            show_info: true,
            show_warn: true,
            show_err: true,
        }
    }

    fn active_calibration(&self) -> CalibrationMode {
        match self.cal_kind {
            UiCalKind::Uncalibrated => CalibrationMode::Uncalibrated,
            UiCalKind::TritonTf => match &self.loaded_tf {
                Some(tf) => CalibrationMode::TritonTf {
                    tf: tf.clone(),
                    medium: self.medium,
                },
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
        let nyq = self
            .pager
            .as_ref()
            .map(|p| p.source.meta.sample_rate as f64 * 0.5)
            .unwrap_or(24_000.0);
        let lo = self.filter_low_hz.clamp(1.0, (nyq - 2.0).max(2.0));
        let hi = self
            .filter_high_hz
            .clamp(lo + 1.0, (nyq - 0.5).max(lo + 1.0));
        match self.filter_kind {
            UiFilterKind::Off => None,
            UiFilterKind::BandpassFir => Some(ActiveFilterSpec::ZeroPhaseFir {
                band: FilterBand::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                },
                order: self.filter_order,
            }),
            UiFilterKind::HighpassFir => Some(ActiveFilterSpec::ZeroPhaseFir {
                band: FilterBand::Highpass { cutoff_hz: lo },
                order: self.filter_order,
            }),
            UiFilterKind::LowpassFir => Some(ActiveFilterSpec::ZeroPhaseFir {
                band: FilterBand::Lowpass { cutoff_hz: hi },
                order: self.filter_order,
            }),
            UiFilterKind::BandpassButterworth => Some(ActiveFilterSpec::ZeroPhaseButterworth {
                band: FilterBand::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                },
                order: 4,
            }),
            UiFilterKind::NotchBandstop => Some(ActiveFilterSpec::ZeroPhaseFir {
                band: FilterBand::Bandstop {
                    low_hz: lo,
                    high_hz: hi,
                },
                order: self.filter_order,
            }),
        }
    }

    /// Drop views belonging to a previously opened audio file so an
    /// LTSA-only open never shows stale spectrogram/waveform/metrics.
    fn clear_audio_views(&mut self) {
        self.pager = None;
        self.mipmap = None;
        self.health = None;
        self.spec = None;
        self.mel_db = None;
        self.welch = None;
        self.window_metrics = None;
        self.window_eco = None;
        self.waveform_buckets.clear();
        self.spec_tex = None;
        self.mel_tex = None;
    }

    /// Open ANY audio file, `.ltsa`, `.ltsa64`, or `.tf` calibration file cleanly (zero silent errors!).
    fn open_path(&mut self, path: PathBuf) {
        self.player.stop();

        // Detect Triton `.tf` file quickly by extension
        if path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("tf"))
            .unwrap_or(false)
        {
            match TransferFunction::from_file(&path) {
                Ok(tf) => {
                    self.log.info(
                        Subsystem::Dsp,
                        format!(
                            "Loaded Triton .tf '{}' ({} points, {:.1}–{:.1} Hz)",
                            tf.name,
                            tf.freqs_hz.len(),
                            tf.freqs_hz.first().copied().unwrap_or(0.0),
                            tf.freqs_hz.last().copied().unwrap_or(0.0)
                        ),
                    );
                    self.loaded_tf = Some(tf);
                    self.cal_kind = UiCalKind::TritonTf;
                    self.dirty_dsp = true;
                }
                Err(e) => {
                    self.log.error(
                        Subsystem::Dsp,
                        Some(path),
                        None,
                        format!("Failed to load .tf calibration: {}", e),
                        Some("Expected 2-column ASCII table: freq_Hz  dB_offset".into()),
                    );
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::Console;
                }
            }
            return;
        }

        // Magic-byte sniffing for binary LTSA vs universal audio
        match sniff_file(&path) {
            Ok(ContainerKind::Ltsa) => match LtsaFile::read(&path) {
                Ok(lf) => {
                    if lf.header.nfft == 0 || lf.header.sample_rate == 0 || lf.header.nfreq() == 0 {
                        self.log.error(
                            Subsystem::Io,
                            Some(path),
                            None,
                            format!(
                                "LTSA header is degenerate (nfft={}, sample_rate={}, nfreq={})",
                                lf.header.nfft,
                                lf.header.sample_rate,
                                lf.header.nfreq()
                            ),
                            None,
                        );
                        self.dock_open = true;
                        self.dock_tab = BottomDockTab::Console;
                        return;
                    }
                    let nfreq = lf.header.nfreq();
                    let ntime = lf.data_db_i8.len() / nfreq.max(1);
                    let freqs_hz = (0..nfreq)
                        .map(|k| k as f64 * lf.header.sample_rate as f64 / lf.header.nfft as f64)
                        .collect();
                    let times_sec = (0..ntime)
                        .map(|t| (t as f64 + 0.5) * lf.header.tave_sec as f64)
                        .collect();
                    let data_db_f32: Vec<f32> = lf.data_db_i8.iter().map(|&v| v as f32).collect();
                    self.clear_audio_views();
                    self.ltsa_span_sec = ntime as f64 * lf.header.tave_sec as f64;
                    self.view_start_sec = 0.0;
                    self.view_span_sec = self.ltsa_span_sec.clamp(0.1, 120.0);
                    self.ltsa = Some(LtsaResult {
                        freqs_hz,
                        times_sec,
                        nfreq,
                        ntime,
                        data_db_f32,
                        data_db_i8: lf.data_db_i8,
                    });
                    self.dirty_textures = true;
                    self.log.info(
                        Subsystem::Io,
                        format!(
                            "Opened Triton .ltsa v{} ({} cols x {} bins)",
                            lf.header.version, ntime, nfreq
                        ),
                    );
                    return;
                }
                Err(e) => {
                    self.log
                        .error(Subsystem::Io, Some(path), None, e.to_string(), None);
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::Console;
                    return;
                }
            },
            Ok(ContainerKind::Ltsa64) => match Ltsa64File::read(&path) {
                Ok(lf) => {
                    let nfreq = lf.header.nfreq as usize;
                    let ntime = lf.data_db_f32.len() / nfreq.max(1);
                    let freqs_hz = (0..nfreq)
                        .map(|k| k as f64 * lf.header.sample_rate as f64 / lf.header.nfft as f64)
                        .collect();
                    let times_sec = (0..ntime)
                        .map(|t| (t as f64 + 0.5) * lf.header.tave_sec)
                        .collect();
                    let data_db_i8 = lf
                        .data_db_f32
                        .iter()
                        .map(|&v| v.round().clamp(-128.0, 127.0) as i8)
                        .collect();
                    self.clear_audio_views();
                    self.ltsa_span_sec = ntime as f64 * lf.header.tave_sec;
                    self.view_start_sec = 0.0;
                    self.view_span_sec = self.ltsa_span_sec.clamp(0.1, 120.0);
                    self.ltsa = Some(LtsaResult {
                        freqs_hz,
                        times_sec,
                        nfreq,
                        ntime,
                        data_db_f32: lf.data_db_f32,
                        data_db_i8,
                    });
                    self.dirty_textures = true;
                    self.log.info(
                        Subsystem::Io,
                        format!("Opened AquaSonic .ltsa64 ({} cols x {} bins)", ntime, nfreq),
                    );
                    return;
                }
                Err(e) => {
                    self.log
                        .error(Subsystem::Io, Some(path), None, e.to_string(), None);
                    self.dock_open = true;
                    self.dock_tab = BottomDockTab::Console;
                    return;
                }
            },
            Err(e) => {
                self.log
                    .error(Subsystem::Io, Some(path), None, e.to_string(), None);
                self.dock_open = true;
                self.dock_tab = BottomDockTab::Console;
                return;
            }
            _ => {}
        }

        // Open any audio format via UniversalAudioSource
        match UniversalAudioSource::open(&path, &self.log) {
            Ok(src) => {
                let dur = src.meta.duration_sec.max(0.01);
                let nyq = src.meta.sample_rate as f64 * 0.5;
                let health = match src.inspect_health() {
                    Ok(h) => Some(h),
                    Err(e) => {
                        self.log.warn(
                            Subsystem::Io,
                            Some(path.clone()),
                            None,
                            format!("File health inspection failed: {}", e),
                            None,
                        );
                        None
                    }
                };
                let mm = match WaveformMipmap::build_streaming(&src, 0) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        self.log.warn(
                            Subsystem::Io,
                            Some(path.clone()),
                            None,
                            format!("Waveform mipmap build failed: {}", e),
                            Some("Waveform panel will be empty; spectrogram still works.".into()),
                        );
                        None
                    }
                };
                if !self.selections.is_empty() {
                    self.log.warn(
                        Subsystem::Ui,
                        None,
                        None,
                        format!(
                            "{} selection(s) from a previous file/session are still in the table.",
                            self.selections.len()
                        ),
                        Some(
                            "Clear All in the Selection Table if they do not belong to this file."
                                .into(),
                        ),
                    );
                }
                let arc_src = Arc::new(src);
                let pager = PagedAudioEngine::with_default_budgets(arc_src.clone());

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

                // Compute overview LTSA cleanly (bounded to first 10 min if massive file; full BatchLTSA via CLI/Export)
                self.recompute_overview_ltsa();
                self.dirty_dsp = true;
            }
            Err(e) => {
                self.log.error(
                    Subsystem::Io,
                    Some(path),
                    None,
                    format!("Could not open audio file: {}", e),
                    Some("Check file permissions or inspect header bytes in Console.".into()),
                );
                self.dock_open = true;
                self.dock_tab = BottomDockTab::Console;
            }
        }
    }

    fn recompute_overview_ltsa(&mut self) {
        let Some(ref pager) = self.pager else { return };
        let sr = pager.source.meta.sample_rate as f64;
        let total = pager.source.meta.total_frames;
        let max_frames = total.min((sr * 600.0) as u64) as usize;
        if (max_frames as u64) < total {
            self.log.warn(
                Subsystem::Dsp,
                None,
                None,
                format!(
                    "Overview LTSA covers only the first {:.0} s of {:.0} s (bounded for responsiveness).",
                    max_frames as f64 / sr,
                    total as f64 / sr
                ),
                Some("Use the CLI BatchLTSA for a full-file LTSA.".into()),
            );
        }
        match pager.read_cached_window(self.active_channel, 0, max_frames) {
            Ok(samples) => {
                let dur = samples.len() as f64 / sr;
                let tave = if dur < 20.0 {
                    (dur / 40.0).max(0.1)
                } else {
                    self.ltsa_tave_sec.max(0.5)
                };
                let cal = self.active_calibration();
                match compute_ltsa_columns(
                    &samples,
                    sr,
                    &LtsaConfig {
                        tave_sec: tave,
                        nfft: self.spec_cfg.nfft.min(1024),
                        window: self.spec_cfg.window,
                        detrend_mean: true,
                    },
                    &cal,
                    pager.source.meta.sample_repr,
                ) {
                    Ok(res) => {
                        self.ltsa_span_sec = res.ntime as f64 * tave;
                        self.ltsa = Some(res);
                        self.dirty_textures = true;
                    }
                    Err(e) => self.log.error(
                        Subsystem::Dsp,
                        None,
                        None,
                        format!("Overview LTSA failed: {}", e),
                        None,
                    ),
                }
            }
            Err(e) => self.log.error(
                Subsystem::Io,
                None,
                None,
                format!("Overview LTSA read failed: {}", e),
                None,
            ),
        }
    }

    fn recompute_active_window_dsp(&mut self) {
        self.dirty_dsp = false;
        let Some(ref pager) = self.pager else { return };
        let sr = pager.source.meta.sample_rate as f64;
        let total_frames = pager.source.meta.total_frames;
        let total_dur = pager.source.meta.duration_sec.max(1e-3);

        self.view_span_sec = self.view_span_sec.clamp(0.05, total_dur);
        self.view_start_sec = self
            .view_start_sec
            .clamp(0.0, (total_dur - self.view_span_sec).max(0.0));

        // Hard low-RAM safety cap per single viewport decode. Clamp the
        // span itself so the time axis never claims more than the
        // spectrogram actually contains (draft stretched capped data
        // across the full requested span — wrong times at high fs).
        let max_span = 2_000_000.0 / sr;
        if self.view_span_sec > max_span && total_dur > max_span {
            self.log.warn(
                Subsystem::Dsp,
                None,
                None,
                format!(
                    "Viewport clamped to {:.2} s (2M-frame decode cap at {:.0} Hz).",
                    max_span, sr
                ),
                None,
            );
            self.view_span_sec = max_span;
            self.view_start_sec = self
                .view_start_sec
                .clamp(0.0, (total_dur - self.view_span_sec).max(0.0));
        }
        let start_frame = (self.view_start_sec * sr).round() as u64;
        let frame_count = ((self.view_span_sec * sr).round() as usize)
            .min(total_frames.saturating_sub(start_frame) as usize)
            .min(2_000_000);

        // Update waveform mipmap slice (< 0.5 ms!)
        if let Some(ref mm) = self.mipmap {
            let end_f = (start_frame + frame_count as u64).min(total_frames);
            self.waveform_buckets = mm.query_envelope(start_frame, end_f, 1000);
        }

        let filter = self.active_filter();
        let samples =
            match pager.read_filtered_window(self.active_channel, start_frame, frame_count, filter)
            {
                Ok(s) => s,
                Err(e) => {
                    self.log
                        .error(Subsystem::Dsp, None, None, e.to_string(), None);
                    return;
                }
            };

        if samples.len() < self.spec_cfg.nfft {
            // Clear stale views instead of leaving the previous window's
            // spectrogram/metrics on screen under a new time axis.
            self.spec = None;
            self.mel_db = None;
            self.welch = None;
            self.window_metrics = None;
            self.window_eco = None;
            self.spec_tex = None;
            self.mel_tex = None;
            self.log.warn(
                Subsystem::Dsp,
                None,
                None,
                format!(
                    "Window has {} frames, fewer than NFFT {} — no spectrogram computed.",
                    samples.len(),
                    self.spec_cfg.nfft
                ),
                Some("Zoom out or reduce NFFT.".into()),
            );
            return;
        }

        let cal = self.active_calibration();
        let repr = pager.source.meta.sample_repr;

        match compute_spectrogram(&samples, sr, &self.spec_cfg, &cal, repr) {
            Ok(spec) => {
                // Auto-calibrate display dB bounds cleanly on first render if completely out of range
                if let (Some(&lo), Some(&hi)) = (
                    spec.psd_db_f32.iter().min_by(|a, b| a.total_cmp(b)),
                    spec.psd_db_f32.iter().max_by(|a, b| a.total_cmp(b)),
                ) {
                    if hi < self.min_db || lo > self.max_db {
                        self.min_db = (hi - 75.0).max(lo);
                        self.max_db = hi;
                    }
                }
                let mel = compute_mel_spectrogram(&spec, self.n_mels, 20.0, sr * 0.5);
                let eco = compute_ecoacoustic_indices(
                    &spec,
                    (1000.0, 2000.0),
                    (2000.0, 8000.0),
                    -50.0,
                    10,
                );
                self.mel_db = Some(mel);
                self.window_eco = Some(eco);
                self.spec = Some(spec);
                self.dirty_textures = true;
            }
            Err(e) => self
                .log
                .error(Subsystem::Dsp, None, None, e.to_string(), None),
        }

        match compute_welch_psd(&samples, sr, &self.spec_cfg, &cal, repr) {
            Ok(w) => self.welch = Some(w),
            Err(e) => self.log.error(
                Subsystem::Dsp,
                None,
                None,
                format!("Welch PSD failed: {}", e),
                None,
            ),
        }
        match compute_selection_metrics(&samples, sr, &self.spec_cfg, &cal, repr) {
            Ok(m) => self.window_metrics = Some(m),
            Err(e) => self.log.error(
                Subsystem::Dsp,
                None,
                None,
                format!("Window metrics failed: {}", e),
                None,
            ),
        }
    }

    fn refresh_gpu_textures(&mut self, ctx: &egui::Context) {
        self.dirty_textures = false;
        if self.max_db < self.min_db + 1.0 {
            self.max_db = self.min_db + 1.0;
        }
        let nyq = self
            .pager
            .as_ref()
            .map(|p| p.source.meta.sample_rate as f64 * 0.5)
            .unwrap_or(24_000.0);
        if let Some(ref ltsa) = self.ltsa {
            let img = render_db_matrix_to_image(
                &ltsa.data_db_f32,
                ltsa.ntime,
                ltsa.nfreq,
                self.min_db,
                self.max_db,
                self.brightness_db,
                self.contrast_pct,
                false,
                nyq,
                self.colormap,
            );
            match &mut self.ltsa_tex {
                Some(h) => h.set(img, TextureOptions::LINEAR),
                None => {
                    self.ltsa_tex = Some(ctx.load_texture("ltsa_tex", img, TextureOptions::LINEAR))
                }
            }
        }
        if let Some(ref spec) = self.spec {
            let img = render_db_matrix_to_image(
                &spec.psd_db_f32,
                spec.ntime,
                spec.nfreq,
                self.min_db,
                self.max_db,
                self.brightness_db,
                self.contrast_pct,
                self.log_freq,
                nyq,
                self.colormap,
            );
            match &mut self.spec_tex {
                Some(h) => h.set(img, TextureOptions::LINEAR),
                None => {
                    self.spec_tex = Some(ctx.load_texture("spec_tex", img, TextureOptions::LINEAR))
                }
            }

            if let Some(ref mel) = self.mel_db {
                let m_img = render_db_matrix_to_image(
                    mel,
                    spec.ntime,
                    self.n_mels,
                    self.min_db - 20.0,
                    self.max_db - 10.0,
                    self.brightness_db,
                    self.contrast_pct,
                    false,
                    nyq,
                    self.colormap,
                );
                match &mut self.mel_tex {
                    Some(h) => h.set(m_img, TextureOptions::LINEAR),
                    None => {
                        self.mel_tex =
                            Some(ctx.load_texture("mel_tex", m_img, TextureOptions::LINEAR))
                    }
                }
            }
        }
    }

    fn play_range(&mut self, start_sec: f64, dur_sec: f64) {
        let Some(ref pager) = self.pager else { return };
        let sr = pager.source.meta.sample_rate as f64;
        let start_frame = (start_sec * sr).round() as u64;
        let want_frames = (dur_sec * sr).round() as usize;
        if want_frames > 4_000_000 {
            self.log.warn(
                Subsystem::Audio,
                None,
                None,
                format!(
                    "Playback truncated to {:.2} s (4M-frame buffer cap); requested {:.2} s.",
                    4_000_000.0 / sr,
                    dur_sec
                ),
                None,
            );
        }
        let frames = want_frames.min(4_000_000);
        let filter = self.active_filter();
        match pager.read_filtered_window(self.active_channel, start_frame, frames, filter) {
            Ok(samples) => {
                if let Err(e) =
                    self.player
                        .play_samples(&samples, sr, start_sec, self.playback_settings)
                {
                    self.log.error(
                        Subsystem::Audio,
                        None,
                        None,
                        format!("Playback failed: {}", e),
                        Some("Verify system audio output device is connected.".into()),
                    );
                }
            }
            Err(e) => self
                .log
                .error(Subsystem::Audio, None, None, e.to_string(), None),
        }
    }

    fn run_gui_detector(&mut self, mode: &str) {
        let Some(ref pager) = self.pager else {
            self.log.warn(
                Subsystem::Detect,
                None,
                None,
                format!("{} detector: open an audio file first.", mode),
                None,
            );
            return;
        };
        let sr = pager.source.meta.sample_rate as f64;
        let start_frame = (self.view_start_sec * sr).round() as u64;
        let frames = ((self.view_span_sec * sr).round() as usize).min(2_000_000);
        let src_name = pager.source.meta.path.display().to_string();
        let ch1 = (self.active_channel + 1) as u16;

        let events = match mode {
            "BLED" => {
                let Some(ref spec) = self.spec else {
                    self.log.warn(
                        Subsystem::Detect,
                        None,
                        None,
                        "BLED: no spectrogram computed for this window yet.",
                        None,
                    );
                    return;
                };
                run_bled(
                    spec,
                    &BledConfig {
                        low_freq_hz: self.det_low_hz,
                        high_freq_hz: self.det_high_hz,
                        snr_threshold_db: self.det_snr_db,
                        ..Default::default()
                    },
                )
            }
            "SPICE" => {
                let samples =
                    match pager.read_cached_window(self.active_channel, start_frame, frames) {
                        Ok(s) => s,
                        Err(e) => {
                            self.log
                                .error(Subsystem::Detect, None, None, e.to_string(), None);
                            return;
                        }
                    };
                // Per-mode defaults (as in the Phase 2 CLI fix): the
                // shared 500-4000 Hz UI band silently crippled click
                // detection, and .max(4.0) silently rewrote the
                // threshold. Effective parameters are logged below.
                let nyq = sr * 0.5;
                let (lo, hi) = if nyq > 10_000.0 {
                    (10_000.0, 90_000.0f64.min(nyq * 0.95))
                } else {
                    (self.det_low_hz, self.det_high_hz)
                };
                self.log.info(
                    Subsystem::Detect,
                    format!(
                        "SPICE effective band {:.0}-{:.0} Hz, TKEO MAD multiplier {:.1}",
                        lo, hi, self.det_snr_db
                    ),
                );
                match run_spice_click_detector(
                    &samples,
                    sr,
                    &SpiceClickConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        tkeo_mad_multiplier: self.det_snr_db,
                        ..Default::default()
                    },
                ) {
                    Ok(clicks) => clicks.into_iter().map(|c| c.event).collect(),
                    Err(e) => {
                        self.log
                            .error(Subsystem::Detect, None, None, e.to_string(), None);
                        return;
                    }
                }
            }
            "SHIP" => {
                let Some(ref ltsa) = self.ltsa else {
                    self.log.warn(
                        Subsystem::Detect,
                        None,
                        None,
                        "Ship: no LTSA available yet.",
                        None,
                    );
                    return;
                };
                // Background window scaled to the LTSA actually in
                // memory (draft kept the 3600 s default against a
                // <=600 s overview, self-masking every transit).
                let bg = (self.ltsa_span_sec / 3.0).clamp(30.0, 3600.0);
                self.log.info(
                    Subsystem::Detect,
                    format!(
                        "Ship effective band 20-500 Hz, threshold {:.1} dB, background {:.0} s over {:.0} s LTSA",
                        self.det_snr_db, bg, self.ltsa_span_sec
                    ),
                );
                run_ship_detector(
                    ltsa,
                    &ShipDetectorConfig {
                        low_freq_hz: 20.0,
                        high_freq_hz: 500.0,
                        snr_threshold_db: self.det_snr_db,
                        background_window_sec: bg,
                        min_duration_sec: 10.0,
                        ..Default::default()
                    },
                )
            }
            _ => {
                let samples = match pager.read_filtered_window(
                    self.active_channel,
                    start_frame,
                    frames,
                    self.active_filter(),
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        self.log
                            .error(Subsystem::Detect, None, None, e.to_string(), None);
                        return;
                    }
                };
                run_vad_segmenter(
                    &samples,
                    sr,
                    &VadConfig {
                        threshold_db: self.det_snr_db,
                        ..Default::default()
                    },
                )
            }
        };

        let offset = if mode == "SHIP" {
            0.0
        } else {
            self.view_start_sec
        };
        let count = events.len();
        for mut ev in events {
            ev.start_sec += offset;
            ev.end_sec += offset;
            self.selections.push(SelectionRecord::from_detection(
                "WORKSPACE",
                &src_name,
                ch1,
                &ev,
            ));
        }
        self.log.info(
            Subsystem::Detect,
            format!(
                "{} detector added {} event(s) to Selection Table.",
                mode, count
            ),
        );
        self.dock_open = true;
        self.dock_tab = BottomDockTab::SelectionTable;
    }

    fn build_report_bundle(&self) -> Option<AnalysisReportBundle> {
        let pager = self.pager.as_ref()?;
        let cal = self.active_calibration();
        let decidecades = self
            .welch
            .as_ref()
            .map(|w| compute_decidecade_bands(&w.freqs_hz, &w.psd_db))
            .unwrap_or_default();
        Some(AnalysisReportBundle {
            title: "AquaSonic Workbench Session Report".into(),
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
        // Active Learning shortcuts: Y confirm / N reject selected row,
        // never while typing in a text field.
        if !ctx.wants_keyboard_input() {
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
        if let Some(path) = self.initial_path.take() {
            self.open_path(path);
        }
        // Keep playhead animating smoothly at 60 FPS during playback
        if self.player.is_playing() {
            ctx.request_repaint();
        }

        // Native Drag-and-Drop anywhere on the window!
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for p in dropped {
            self.open_path(p);
        }

        if self.dirty_dsp {
            self.recompute_active_window_dsp();
        }
        if self.dirty_textures {
            self.refresh_gpu_textures(ctx);
        }

        // === TOP MENU & TRANSPORT BAR ===
        egui::TopBottomPanel::top("top_toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("AquaSonic")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(90, 200, 255)),
                );
                ui.separator();

                if ui.button("Open Audio / LTSA").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_title("Open Any Audio File or Triton LTSA")
                        .pick_file()
                    {
                        self.open_path(p);
                    }
                }
                if ui.button("Load .tf").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_title("Load Triton Hydrophone Transfer Function (.tf)")
                        .pick_file()
                    {
                        self.open_path(p);
                    }
                }
                if ui.button("Import Raven TSV").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_title("Import Cornell Raven Pro Selection Table")
                        .pick_file()
                    {
                        let src = self
                            .pager
                            .as_ref()
                            .map(|pg| pg.source.meta.path.display().to_string())
                            .unwrap_or_else(|| "imported".into());
                        match import_raven_tsv(&p, "RAVEN_IMPORT", &src) {
                            Ok(rows) => {
                                let n = rows.len();
                                self.selections.extend(rows);
                                self.log.info(
                                    Subsystem::Store,
                                    format!("Imported {} selections from Raven TSV.", n),
                                );
                            }
                            Err(e) => {
                                self.log
                                    .error(Subsystem::Store, Some(p), None, e.to_string(), None)
                            }
                        }
                    }
                }

                ui.separator();

                // Audio Transport Controls
                if ui.button("▶ Play Window").clicked() {
                    self.play_range(self.view_start_sec, self.view_span_sec);
                }
                if ui.button("■ Stop").clicked() {
                    self.player.stop();
                }
                ui.add(
                    egui::DragValue::new(&mut self.playback_settings.speed_factor)
                        .range(0.1..=10.0)
                        .speed(0.05)
                        .suffix("x"),
                );
                ui.checkbox(&mut self.playback_settings.heterodyne_enabled, "Het");
                if self.playback_settings.heterodyne_enabled {
                    ui.add(
                        egui::DragValue::new(&mut self.playback_settings.heterodyne_carrier_hz)
                            .range(1000.0..=250_000.0)
                            .speed(500.0)
                            .suffix(" Hz"),
                    );
                }

                ui.separator();

                // View Tabs
                ui.selectable_value(
                    &mut self.main_tab,
                    MainViewTab::Triton4Panel,
                    "Triton 4-Panel",
                );
                ui.selectable_value(&mut self.main_tab, MainViewTab::MelSpectrogram, "Mel");
                ui.selectable_value(&mut self.main_tab, MainViewTab::Waterfall3D, "3D Surface");
                ui.selectable_value(&mut self.main_tab, MainViewTab::AiStudio, "AI Studio");
                ui.selectable_value(
                    &mut self.main_tab,
                    MainViewTab::FileInspector,
                    "File Inspector",
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (errs, warns) = self.log.counts();
                    let badge_col = if errs > 0 {
                        Color32::from_rgb(245, 85, 85)
                    } else if warns > 0 {
                        Color32::from_rgb(245, 195, 65)
                    } else {
                        Color32::from_rgb(80, 210, 130)
                    };
                    if ui
                        .button(
                            RichText::new(format!("Console: {} Err | {} Warn", errs, warns))
                                .color(badge_col),
                        )
                        .clicked()
                    {
                        self.dock_open = !self.dock_open;
                        self.dock_tab = BottomDockTab::Console;
                    }
                });
            });
        });

        // === LEFT SCIENTIFIC CONTROL SIDEBAR ===
        egui::SidePanel::left("controls_sidebar")
            .default_width(270.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // Calibration Integrity Warning for Lossy Files (ADR #3)
                    if let Some(ref pg) = self.pager {
                        if pg.source.meta.is_lossy {
                            egui::Frame::new()
                                .fill(Color32::from_rgb(95, 32, 22))
                                .corner_radius(egui::CornerRadius::same(4))
                                .inner_margin(6.0)
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new("⚠ LOSSY CODEC: Relative dB FS only — not valid for calibrated ISO 18405 SPL.")
                                            .small()
                                            .color(Color32::from_rgb(255, 210, 190)),
                                    );
                                });
                            ui.add_space(4.0);
                        }
                    }

                    // 1. Navigation & Spectrogram Controls
                    ui.collapsing("Display & Spectrogram", |ui| {
                        if let Some(ref pg) = self.pager {
                            let dur = pg.source.meta.duration_sec.max(0.1);
                            ui.horizontal(|ui| {
                                if ui.button("◀ Prev").clicked() {
                                    self.view_start_sec = (self.view_start_sec - self.view_span_sec * 0.8).max(0.0);
                                    self.dirty_dsp = true;
                                }
                                if ui.button("Next ▶").clicked() {
                                    self.view_start_sec = (self.view_start_sec + self.view_span_sec * 0.8)
                                        .min((dur - self.view_span_sec).max(0.0));
                                    self.dirty_dsp = true;
                                }
                            });
                            if ui
                                .add(egui::Slider::new(&mut self.view_span_sec, 0.1..=dur.min(120.0)).text("Window (s)"))
                                .changed()
                            {
                                self.dirty_dsp = true;
                            }
                            if pg.source.meta.num_channels > 1 {
                                let max_ch = (pg.source.meta.num_channels - 1) as usize;
                                if ui.add(egui::Slider::new(&mut self.active_channel, 0..=max_ch).text("Channel")).changed() {
                                    match WaveformMipmap::build_streaming(&pg.source, self.active_channel) {
                                        Ok(m) => self.mipmap = Some(m),
                                        Err(e) => {
                                            self.mipmap = None;
                                            self.log.warn(Subsystem::Io, None, None, format!("Waveform mipmap rebuild failed: {}", e), None);
                                        }
                                    }
                                    self.dirty_dsp = true;
                                }
                            }
                        }

                        egui::ComboBox::from_label("Colormap")
                            .selected_text(self.colormap.name())
                            .show_ui(ui, |ui| {
                                for cm in Colormap::ALL {
                                    if ui.selectable_value(&mut self.colormap, cm, cm.name()).changed() {
                                        self.dirty_textures = true;
                                    }
                                }
                            });

                        if ui.checkbox(&mut self.log_freq, "Log Frequency Axis").changed() {
                            self.dirty_textures = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.min_db, -150.0..=150.0).text("Min dB")).changed() {
                            self.dirty_textures = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.max_db, -120.0..=200.0).text("Max dB")).changed() {
                            self.dirty_textures = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.brightness_db, -50.0..=50.0).text("Brightness")).changed() {
                            self.dirty_textures = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.contrast_pct, 25.0..=300.0).text("Contrast %")).changed() {
                            self.dirty_textures = true;
                        }

                        egui::ComboBox::from_label("NFFT")
                            .selected_text(format!("{}", self.spec_cfg.nfft))
                            .show_ui(ui, |ui| {
                                for n in [256usize, 512, 1024, 2048, 4096, 8192] {
                                    if ui.selectable_value(&mut self.spec_cfg.nfft, n, format!("{}", n)).changed() {
                                        self.dirty_dsp = true;
                                    }
                                }
                            });
                        if ui
                            .add(egui::Slider::new(&mut self.spec_cfg.overlap_pct, 0.0..=95.0).text("Overlap %"))
                            .changed()
                        {
                            self.dirty_dsp = true;
                        }
                        egui::ComboBox::from_label("Window")
                            .selected_text(format!("{:?}", self.spec_cfg.window))
                            .show_ui(ui, |ui| {
                                for w in [
                                    WindowKind::TritonHanning,
                                    WindowKind::HannSymmetric,
                                    WindowKind::Hamming,
                                    WindowKind::BlackmanHarris,
                                    WindowKind::Rectangular,
                                ] {
                                    if ui.selectable_value(&mut self.spec_cfg.window, w, format!("{:?}", w)).changed() {
                                        self.dirty_dsp = true;
                                    }
                                }
                            });
                    });

                    ui.separator();

                    // 2. Real-Time Zero-Phase Paged Filter (Fixes Raven Pro's limitation!)
                    ui.collapsing("Real-Time Filter (Zero-Phase)", |ui| {
                        let prev = self.filter_kind;
                        egui::ComboBox::from_label("Filter")
                            .selected_text(format!("{:?}", self.filter_kind))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::Off, "Off (Bypass)");
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::BandpassFir, "Bandpass FIR (Triton)");
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::HighpassFir, "Highpass FIR");
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::LowpassFir, "Lowpass FIR");
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::BandpassButterworth, "Bandpass Butterworth SOS");
                                ui.selectable_value(&mut self.filter_kind, UiFilterKind::NotchBandstop, "Notch / Bandstop");
                            });
                        if prev != self.filter_kind {
                            self.dirty_dsp = true;
                        }
                        if self.filter_kind != UiFilterKind::Off {
                            let nyq = self
                                .pager
                                .as_ref()
                                .map(|p| p.source.meta.sample_rate as f64 * 0.5)
                                .unwrap_or(24_000.0);
                            if ui.add(egui::DragValue::new(&mut self.filter_low_hz).range(1.0..=nyq).prefix("Low Hz: ")).changed() {
                                self.dirty_dsp = true;
                            }
                            if ui.add(egui::DragValue::new(&mut self.filter_high_hz).range(2.0..=nyq).prefix("High Hz: ")).changed() {
                                self.dirty_dsp = true;
                            }
                            if ui.add(egui::Slider::new(&mut self.filter_order, 16..=256).text("FIR Order")).changed() {
                                self.dirty_dsp = true;
                            }
                        }
                    });

                    ui.separator();

                    // 3. Calibration (Triton .tf + ISO 18405/1683)
                    ui.collapsing("Calibration (Triton & ISO)", |ui| {
                        let prev_m = self.medium;
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.medium, AcousticMedium::Water, "Water (1 µPa)");
                            ui.selectable_value(&mut self.medium, AcousticMedium::Air, "Air (20 µPa)");
                        });
                        if prev_m != self.medium {
                            self.dirty_dsp = true;
                        }

                        let prev_c = self.cal_kind;
                        ui.radio_value(&mut self.cal_kind, UiCalKind::Uncalibrated, "Uncalibrated (Raw)");
                        ui.radio_value(&mut self.cal_kind, UiCalKind::TritonTf, "Triton .tf File");
                        ui.radio_value(&mut self.cal_kind, UiCalKind::IsoSensorChain, "ISO Sensor Chain");
                        if prev_c != self.cal_kind {
                            self.dirty_dsp = true;
                        }

                        match self.cal_kind {
                            UiCalKind::TritonTf => {
                                if let Some(ref tf) = self.loaded_tf {
                                    ui.label(RichText::new(format!("Active: {}", tf.name)).small().color(Color32::LIGHT_GREEN));
                                } else {
                                    ui.label(RichText::new("No .tf loaded — use 'Load .tf' above").small().color(Color32::YELLOW));
                                }
                            }
                            UiCalKind::IsoSensorChain => {
                                if ui.add(egui::DragValue::new(&mut self.iso_chain.sensitivity_db_re_v_per_upa).prefix("S_h (dB re V/µPa): ")).changed() {
                                    self.dirty_dsp = true;
                                }
                                if ui.add(egui::DragValue::new(&mut self.iso_chain.preamp_gain_db).prefix("Gain (dB): ")).changed() {
                                    self.dirty_dsp = true;
                                }
                                if ui.add(egui::DragValue::new(&mut self.iso_chain.adc_v_peak).range(0.01..=100.0).prefix("ADC V_peak (V): ")).changed() {
                                    self.dirty_dsp = true;
                                }
                            }
                            UiCalKind::Uncalibrated => {}
                        }
                    });

                    ui.separator();

                    // 4. Signal Detectors & Manual Annotation Label
                    ui.collapsing("Detectors & Annotations", |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Draw Label:");
                            ui.text_edit_singleline(&mut self.new_sel_label);
                        });
                        ui.add(egui::DragValue::new(&mut self.det_low_hz).prefix("Low Hz: "));
                        ui.add(egui::DragValue::new(&mut self.det_high_hz).prefix("High Hz: "));
                        ui.add(egui::DragValue::new(&mut self.det_snr_db).range(1.0..=50.0).prefix("SNR / MAD: "));
                        ui.label(
                            RichText::new("BLED/VAD use the band above; SPICE uses 10-90 kHz and Ship 20-500 Hz per-mode defaults (logged).")
                                .small()
                                .color(Color32::from_rgb(150, 165, 185)),
                        );
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("Run BLED").clicked() { self.run_gui_detector("BLED"); }
                            if ui.button("SPICE Click").clicked() { self.run_gui_detector("SPICE"); }
                            if ui.button("Ship LTSA").clicked() { self.run_gui_detector("SHIP"); }
                            if ui.button("VAD").clicked() { self.run_gui_detector("VAD"); }
                        });
                    });

                    ui.separator();

                    // 5. Research Export Panel
                    ui.collapsing("Export & Save", |ui| {
                        if ui.button("Export Raven Pro TSV (.txt)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().set_file_name("selections_raven.txt").save_file() {
                                match export_raven_tsv(&self.selections, &p) {
                                    Ok(()) => self.log.info(Subsystem::Store, format!("Exported Raven TSV -> {}", p.display())),
                                    Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                }
                            }
                        }
                        if ui.button("Export Audacity Labels (.txt)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().set_file_name("labels_audacity.txt").save_file() {
                                match export_audacity_labels(&self.selections, &p) {
                                    Ok(()) => self.log.info(Subsystem::Store, format!("Exported Audacity Labels -> {}", p.display())),
                                    Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                }
                            }
                        }
                        if ui.button("Export Excel Report (.xlsx)").clicked() {
                            if self.pager.is_none() {
                                self.log.warn(Subsystem::Store, None, None, "Excel export: open an audio file first.", None);
                            } else if let (Some(bundle), Some(p)) = (
                                self.build_report_bundle(),
                                rfd::FileDialog::new().set_file_name("aquasonic_report.xlsx").save_file(),
                            ) {
                                match export_excel_xlsx(&bundle, &p) {
                                    Ok(()) => self.log.info(Subsystem::Store, format!("Exported Excel -> {}", p.display())),
                                    Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                }
                            }
                        }
                        if ui.button("Export PDF Report (.pdf)").clicked() {
                            if self.pager.is_none() {
                                self.log.warn(Subsystem::Store, None, None, "PDF export: open an audio file first.", None);
                            } else if let (Some(bundle), Some(p)) = (
                                self.build_report_bundle(),
                                rfd::FileDialog::new().set_file_name("aquasonic_report.pdf").save_file(),
                            ) {
                                match export_pdf_report(&bundle, &p) {
                                    Ok(()) => self.log.info(Subsystem::Store, format!("Exported PDF -> {}", p.display())),
                                    Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                }
                            }
                        }
                        if ui.button("Save SQLite Project (.sqlite)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().set_file_name("aquasonic_project.sqlite").save_file() {
                                match ProjectDatabase::open(&p).and_then(|mut db| db.insert_batch(&self.selections)) {
                                    Ok(n) => self.log.info(Subsystem::Store, format!("Saved {} selections -> {}", n, p.display())),
                                    Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                }
                            }
                        }
                        ui.horizontal(|ui| {
                            if ui.button("CSV").clicked() {
                                if let Some(p) = rfd::FileDialog::new().set_file_name("selections.csv").save_file() {
                                    match export_csv(&self.selections, &p) {
                                        Ok(()) => self.log.info(Subsystem::Store, format!("Exported CSV -> {}", p.display())),
                                        Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                    }
                                }
                            }
                            if ui.button("JSON").clicked() {
                                if let Some(p) = rfd::FileDialog::new().set_file_name("selections.json").save_file() {
                                    match export_json(&self.selections, &p) {
                                        Ok(()) => self.log.info(Subsystem::Store, format!("Exported JSON -> {}", p.display())),
                                        Err(e) => self.log.error(Subsystem::Store, Some(p), None, e.to_string(), None),
                                    }
                                }
                            }
                        });
                    });
                });
            });

        // === BOTTOM DOCKED PANEL: ALWAYS-VISIBLE ERROR CONSOLE + SELECTION TABLE + METRICS ===
        if self.dock_open {
            egui::TopBottomPanel::bottom("bottom_dock")
                .resizable(true)
                .default_height(210.0)
                .min_height(120.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.dock_tab,
                            BottomDockTab::Console,
                            "Diagnostics & Error Console",
                        );
                        ui.selectable_value(
                            &mut self.dock_tab,
                            BottomDockTab::SelectionTable,
                            format!("Selection Table ({})", self.selections.len()),
                        );
                        ui.selectable_value(
                            &mut self.dock_tab,
                            BottomDockTab::MetricsAndCache,
                            "ISO Metrics & RAM Cache",
                        );

                        if let Some(crash_p) = self.prior_crash_log.clone() {
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "Prior crash log found: {}",
                                    crash_p.display()
                                ))
                                .color(Color32::from_rgb(255, 165, 90))
                                .small(),
                            );
                            if ui.button("Dismiss").clicked() {
                                match crash::mark_crash_log_seen(&crash_p) {
                                    Ok(seen) => {
                                        self.log.info(
                                            Subsystem::System,
                                            format!("Crash log marked seen: {}", seen.display()),
                                        );
                                        self.prior_crash_log = None;
                                    }
                                    Err(e) => self.log.error(
                                        Subsystem::System,
                                        Some(crash_p),
                                        None,
                                        format!("Could not mark crash log seen: {}", e),
                                        None,
                                    ),
                                }
                            }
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

        // === CENTRAL SCIENTIFIC WORKSPACE ===
        egui::CentralPanel::default().show(ctx, |ui| {
            let playhead = if self.player.is_playing() {
                Some(self.player.playhead_sec())
            } else {
                None
            };
            let total_dur = self
                .pager
                .as_ref()
                .map(|p| p.source.meta.duration_sec)
                .or_else(|| self.ltsa.as_ref().and_then(|l| l.times_sec.last().copied()))
                .unwrap_or(10.0);
            let nyq = self
                .pager
                .as_ref()
                .map(|p| p.source.meta.sample_rate as f64 * 0.5)
                .unwrap_or(24_000.0);
            let view_end = (self.view_start_sec + self.view_span_sec)
                .min(total_dur.max(self.view_start_sec + 0.01));

            let mut pending_action = CanvasAction::None;

            match self.main_tab {
                MainViewTab::Triton4Panel => {
                    let avail_h = ui.available_height().max(380.0);
                    let ltsa_h = (avail_h * 0.22).max(95.0);
                    let spec_h = (avail_h * 0.36).max(140.0);
                    let wave_h = (avail_h * 0.18).max(75.0);
                    let welch_h = (avail_h - ltsa_h - spec_h - wave_h - 18.0).max(95.0);

                    let a1 = draw_ltsa_canvas(
                        ui,
                        ltsa_h,
                        self.ltsa_tex.as_ref(),
                        self.ltsa.as_ref(),
                        if self.ltsa_span_sec > 0.0 {
                            self.ltsa_span_sec
                        } else {
                            total_dur
                        },
                        self.view_start_sec,
                        view_end,
                        self.min_db,
                        self.max_db,
                        self.colormap,
                        &mut self.hover_time,
                    );
                    if !matches!(a1, CanvasAction::None) {
                        pending_action = a1;
                    }

                    ui.add_space(3.0);
                    let a2 = draw_spectrogram_canvas(
                        ui,
                        spec_h,
                        "High-Resolution Spectrogram (Drag to create selection | Scroll to zoom)",
                        self.spec_tex.as_ref(),
                        self.spec.as_ref(),
                        self.view_start_sec,
                        view_end,
                        nyq,
                        self.log_freq,
                        self.min_db,
                        self.max_db,
                        self.colormap,
                        &self.selections,
                        playhead,
                        &mut self.hover_time,
                        &mut self.sel_drag,
                    );
                    if !matches!(a2, CanvasAction::None) {
                        pending_action = a2;
                    }

                    ui.add_space(3.0);
                    draw_waveform_canvas(
                        ui,
                        wave_h,
                        &self.waveform_buckets,
                        self.view_start_sec,
                        view_end,
                        playhead,
                        self.hover_time,
                    );

                    ui.add_space(3.0);
                    let unit_lbl = self
                        .pager
                        .as_ref()
                        .map(|p| {
                            self.active_calibration()
                                .psd_unit_label(p.source.meta.sample_repr)
                        })
                        .unwrap_or("dB");
                    draw_welch_spectrum_canvas(ui, welch_h, self.welch.as_ref(), unit_lbl);
                }
                MainViewTab::MelSpectrogram => {
                    let h = ui.available_height().max(300.0);
                    // Mel bands are not a linear frequency axis, so
                    // selection boxes drawn/created here would carry
                    // wrong frequencies: display only, zoom still works.
                    let a = draw_spectrogram_canvas(
                        ui,
                        h,
                        &format!("Mel Spectrogram ({} Mel Bands, display only)", self.n_mels),
                        self.mel_tex.as_ref(),
                        None,
                        self.view_start_sec,
                        view_end,
                        nyq,
                        false,
                        self.min_db - 20.0,
                        self.max_db - 10.0,
                        self.colormap,
                        &[],
                        playhead,
                        &mut self.hover_time,
                        &mut self.sel_drag,
                    );
                    if matches!(a, CanvasAction::ZoomTime { .. }) {
                        pending_action = a;
                    }
                }
                MainViewTab::Waterfall3D => {
                    let h = ui.available_height().max(320.0);
                    draw_3d_waterfall_canvas(
                        ui,
                        h,
                        self.spec.as_ref(),
                        self.min_db,
                        self.max_db,
                        self.colormap,
                        &mut self.yaw_3d,
                        &mut self.pitch_3d,
                    );
                }
                MainViewTab::AiStudio => {
                    match self.ai_studio.render(
                        ui,
                        self.pager.as_ref(),
                        self.active_channel,
                        &self.selections,
                        self.selected_row,
                        &self.log,
                    ) {
                        AiStudioAction::JumpToTime(t) => {
                            self.view_start_sec = (t - 0.5 * self.view_span_sec).max(0.0);
                            self.main_tab = MainViewTab::Triton4Panel;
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
                MainViewTab::FileInspector => {
                    self.render_file_inspector(ui);
                }
            }

            // Apply interactive canvas actions
            match pending_action {
                CanvasAction::JumpToTime(center) => {
                    self.view_start_sec = (center - 0.5 * self.view_span_sec)
                        .clamp(0.0, (total_dur - self.view_span_sec).max(0.0));
                    self.dirty_dsp = true;
                }
                CanvasAction::ZoomTime { factor, anchor_sec } => {
                    let new_span = (self.view_span_sec * factor).clamp(0.05, total_dur.max(0.1));
                    let rel = (anchor_sec - self.view_start_sec) / self.view_span_sec.max(1e-6);
                    self.view_span_sec = new_span;
                    self.view_start_sec =
                        (anchor_sec - rel * new_span).clamp(0.0, (total_dur - new_span).max(0.0));
                    self.dirty_dsp = true;
                }
                CanvasAction::NewSelection {
                    start_sec,
                    end_sec,
                    low_hz,
                    high_hz,
                } => {
                    let src_name = self
                        .pager
                        .as_ref()
                        .map(|p| p.source.meta.path.display().to_string())
                        .unwrap_or_else(|| "manual".into());
                    let next_id = self.selections.iter().map(|r| r.id).max().unwrap_or(0) + 1;
                    self.selections.push(SelectionRecord {
                        id: next_id,
                        deployment_id: "MANUAL".into(),
                        source_file: src_name,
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
                        notes: "User spectrogram selection".into(),
                        created_utc: Utc::now(),
                    });
                    self.log.info(
                        Subsystem::Ui,
                        format!(
                            "Added manual selection '{}' [{:.3}s–{:.3}s, {:.0}–{:.0} Hz]",
                            self.new_sel_label, start_sec, end_sec, low_hz, high_hz
                        ),
                    );
                }
                CanvasAction::None => {}
            }
        });
    }
}

impl AquaSonicApp {
    fn render_console_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_info, "INFO");
            ui.checkbox(&mut self.show_warn, "WARN");
            ui.checkbox(&mut self.show_err, "ERROR");
            ui.separator();
            if ui.button("Copy Full Error Report").clicked() {
                let text = self
                    .log
                    .snapshot()
                    .iter()
                    .map(|e| e.format_line())
                    .collect::<Vec<_>>()
                    .join("\n");
                ctx.copy_text(text);
                self.log
                    .info(Subsystem::Ui, "Copied full diagnostics log to clipboard.");
            }
            if ui.button("Clear").clicked() {
                self.log.clear();
            }
        });

        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for entry in self.log.snapshot() {
                    let visible = match entry.severity {
                        DiagnosticSeverity::Info => self.show_info,
                        DiagnosticSeverity::Warning => self.show_warn,
                        DiagnosticSeverity::Error => self.show_err,
                    };
                    if !visible {
                        continue;
                    }
                    let color = match entry.severity {
                        DiagnosticSeverity::Info => Color32::from_rgb(175, 200, 220),
                        DiagnosticSeverity::Warning => Color32::from_rgb(255, 205, 80),
                        DiagnosticSeverity::Error => Color32::from_rgb(255, 100, 100),
                    };
                    ui.label(
                        RichText::new(entry.format_line())
                            .monospace()
                            .size(11.0)
                            .color(color),
                    );
                }
            });
    }

    fn render_selection_table_tab(&mut self, ui: &mut egui::Ui) {
        let mut jump_to: Option<(f64, f64)> = None;
        let mut play_sel: Option<(f64, f64)> = None;
        let mut delete_idx: Option<usize> = None;

        ui.horizontal(|ui| {
            if let Some(idx) = self.selected_row {
                if let Some(sel) = self.selections.get_mut(idx) {
                    if ui.button("✓ Confirm").clicked() {
                        sel.review_status = ReviewStatus::Confirmed;
                    }
                    if ui.button("✗ Reject").clicked() {
                        sel.review_status = ReviewStatus::Rejected;
                    }
                    if ui.button("▶ Play Selection").clicked() {
                        play_sel = Some((
                            sel.begin_time_sec,
                            (sel.end_time_sec - sel.begin_time_sec).max(0.05),
                        ));
                    }
                    if ui.button("Delete").clicked() {
                        delete_idx = Some(idx);
                    }
                }
            }
            if ui.button("Clear All").clicked() {
                self.selections.clear();
                self.selected_row = None;
            }
        });

        TableBuilder::new(ui)
            .striped(true)
            .resizable(true)
            .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
            .column(Column::initial(36.0))
            .column(Column::initial(80.0))
            .column(Column::initial(80.0))
            .column(Column::initial(110.0))
            .column(Column::initial(130.0))
            .column(Column::initial(65.0))
            .column(Column::initial(95.0))
            .column(Column::initial(90.0))
            .column(Column::remainder())
            .header(20.0, |mut h| {
                for title in [
                    "#",
                    "Begin (s)",
                    "End (s)",
                    "Band (Hz)",
                    "Label",
                    "Conf",
                    "Detector",
                    "Review",
                    "Notes",
                ] {
                    h.col(|ui| {
                        ui.strong(title);
                    });
                }
            })
            .body(|body| {
                body.rows(19.0, self.selections.len(), |mut row| {
                    let i = row.index();
                    let r = &self.selections[i];
                    let selected = self.selected_row == Some(i);
                    row.col(|ui| {
                        if ui
                            .selectable_label(selected, format!("{}", i + 1))
                            .clicked()
                        {
                            self.selected_row = Some(i);
                            jump_to = Some((r.begin_time_sec, r.end_time_sec));
                        }
                    });
                    row.col(|ui| {
                        ui.monospace(format!("{:.3}", r.begin_time_sec));
                    });
                    row.col(|ui| {
                        ui.monospace(format!("{:.3}", r.end_time_sec));
                    });
                    row.col(|ui| {
                        ui.monospace(format!("{:.0}-{:.0}", r.low_freq_hz, r.high_freq_hz));
                    });
                    row.col(|ui| {
                        ui.label(&r.label);
                    });
                    row.col(|ui| {
                        ui.monospace(format!("{:.2}", r.confidence));
                    });
                    row.col(|ui| {
                        ui.label(&r.detector_source);
                    });
                    row.col(|ui| {
                        ui.label(r.review_status.as_str());
                    });
                    row.col(|ui| {
                        ui.label(&r.notes);
                    });
                });
            });

        if let Some((s, e)) = jump_to {
            let mid = 0.5 * (s + e);
            self.view_start_sec = (mid - 0.5 * self.view_span_sec).max(0.0);
            self.dirty_dsp = true;
        }
        if let Some((s, d)) = play_sel {
            self.play_range(s, d);
        }
        if let Some(idx) = delete_idx {
            if idx < self.selections.len() {
                self.selections.remove(idx);
                self.selected_row = None;
            }
        }
    }

    fn render_metrics_cache_tab(&self, ui: &mut egui::Ui) {
        ui.columns(3, |cols| {
            cols[0].strong("Active Window ISO 18405 Metrics");
            if let Some(ref m) = self.window_metrics {
                cols[0].monospace(format!("SPL RMS:      {:.2} dB", m.spl_rms_db));
                cols[0].monospace(format!("SPL Peak:     {:.2} dB", m.spl_peak_db));
                cols[0].monospace(format!("SPL Pk-Pk:    {:.2} dB", m.spl_pk_pk_db));
                cols[0].monospace(format!("SEL (1 s):    {:.2} dB", m.sel_db));
                cols[0].monospace(format!("Peak Freq:    {:.1} Hz", m.peak_freq_hz));
                cols[0].monospace(format!("90% BW:       {:.1} Hz", m.bw_90_hz));
            } else {
                cols[0].label("Load an audio file to compute live metrics.");
            }

            cols[1].strong("Ecoacoustic Biodiversity Indices");
            if let Some(ref eco) = self.window_eco {
                cols[1].monospace(format!("ACI (Complexity): {:.2}", eco.aci));
                cols[1].monospace(format!("ADI (Diversity):  {:.3}", eco.adi));
                cols[1].monospace(format!("AEI (Evenness):   {:.3}", eco.aei));
                cols[1].monospace(format!("BI  (Bioacoustic):{:.2}", eco.bi));
                cols[1].monospace(format!("NDSI (-1..+1):    {:.3}", eco.ndsi));
            }

            cols[2].strong("Low-RAM Engine & Hardware Status");
            cols[2].monospace(format!("Renderer: {}", self.renderer_name));
            if let Some(ref pg) = self.pager {
                let (a_st, s_st) = pg.stats();
                cols[2].monospace(format!(
                    "Audio Cache: {:.1} / {:.0} MB (hits: {})",
                    a_st.bytes_used as f64 / 1_048_576.0,
                    a_st.max_bytes as f64 / 1_048_576.0,
                    a_st.hits
                ));
                cols[2].monospace(format!(
                    "Spec Cache:  {:.1} / {:.0} MB (hits: {})",
                    s_st.bytes_used as f64 / 1_048_576.0,
                    s_st.max_bytes as f64 / 1_048_576.0,
                    s_st.hits
                ));
            }
        });
    }

    fn render_file_inspector(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Audio File Health & Binary Header Inspector");
            ui.separator();
            let Some(ref pg) = self.pager else {
                ui.label("No audio file loaded yet. Open or drag & drop any file to inspect its binary structure.");
                return;
            };
            let m = &pg.source.meta;
            egui::Grid::new("inspector_grid").striped(true).show(ui, |ui| {
                ui.strong("Path"); ui.monospace(m.path.display().to_string()); ui.end_row();
                ui.strong("True Container (Magic Bytes)"); ui.monospace(m.container.display_name()); ui.end_row();
                ui.strong("Sample Rate"); ui.monospace(format!("{} Hz", m.sample_rate)); ui.end_row();
                ui.strong("Channels"); ui.monospace(format!("{}", m.num_channels)); ui.end_row();
                ui.strong("Bit Depth"); ui.monospace(format!("{:?}", m.bits_per_sample)); ui.end_row();
                ui.strong("Total Frames"); ui.monospace(format!("{}", m.total_frames)); ui.end_row();
                ui.strong("Duration"); ui.monospace(format!("{:.4} s", m.duration_sec)); ui.end_row();
                ui.strong("Sample Representation"); ui.monospace(format!("{:?}", m.sample_repr)); ui.end_row();
                ui.strong("Timestamp Origin"); ui.monospace(format!("{:?}", m.time_origin)); ui.end_row();
                ui.strong("Start UTC"); ui.monospace(format!("{:?}", m.start_utc)); ui.end_row();
            });

            if let Some(ref h) = self.health {
                ui.add_space(10.0);
                ui.heading("Health Diagnostics");
                ui.monospace(format!("File Size: {} bytes", h.file_size_bytes));
                ui.monospace(format!("Gaps Detected: {}", h.gap_count));
                ui.monospace(format!("Clipped Samples (first 2 s): {}", h.clipped_samples_sampled));
                for note in &h.notes {
                    ui.label(RichText::new(format!("• {}", note)).color(Color32::from_rgb(255, 200, 90)));
                }
            }

            if let Some(ref harp) = m.harp {
                ui.add_space(10.0);
                ui.heading("Scripps HARP Subchunk Metadata");
                ui.monospace(format!(
                    "Version: {} | Firmware: {} | Instrument: {} | Site: {} | Exp: {} | Depth: {} m | Lat: {:.5} | Lon: {:.5} | Raw Files: {}",
                    harp.wav_version_number,
                    harp.firmware_version,
                    harp.instrument_id,
                    harp.site_name,
                    harp.experiment_name,
                    harp.depth_m,
                    harp.latitude_deg,
                    harp.longitude_deg,
                    harp.raw_files.len()
                ));
            }
        });
    }
}
