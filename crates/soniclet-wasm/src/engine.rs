use chrono::{DateTime, Duration, Timelike, Utc};
use serde::{Deserialize, Serialize};
use soniclet_ai::{
    extract_builtin_acoustic_embedding, extract_mel_patch_2d, run_live_gold_standard_self_test,
    train_agile_classifier, train_spec_cnn, AgileTrainConfig, ClassificationReport, ClusterPoint2D,
    EmbeddingItem, EpochMetrics, FlowGraph, NodeRunReport, SimilarityHit, SimilarityIndex,
    SpecCnnConfig,
};
use soniclet_audio::{encode_playback_pcm_bytes, select_playback_samples, PlaybackSettings};
use soniclet_cache::{ActiveFilterSpec, MemoryBudgetConfig, MemoryPreset, PagedAudioEngine, WaveformMipmap};
use soniclet_core::{
    list_regional_presets, load_gold_standard_provenance, CalibrationMode, DiagnosticEntry,
    DiagnosticLog, SelfTestCertificate, Subsystem, GOLD_STANDARD_PROVENANCE_JSON,
};
use soniclet_detect::{
    classify_clicks_pamguard, detect_and_mask_impulses, estimate_sperm_whale_ipi,
    estimate_tdoa_bearing, extract_rocca_50_features, identify_click_trains, predict_whistle,
    run_airgun_detector, run_bled, run_fin_whale_index, run_fish_chorus_detector,
    run_gpl_detector, run_right_whale_upsweep_detector, run_ship_detector,
    run_spice_click_detector, run_vad_segmenter, run_whistle_and_moan, train_rocca_rf,
    AirgunConfig, BledConfig, ClassifiedClick, DetectionEvent, FinWhaleConfig,
    FinWhaleIndexResult, FishChorusConfig, FishChorusResult, GplConfig, Localization2D,
    PamGuardClickPreset, RoccaFeatures, RoccaRfConfig, ShipDetectorConfig, SpermIpiResult,
    SpiceClickConfig, VadConfig, VetoConfig, WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_cepstrogram, compute_decidecade_bands, compute_ecoacoustic_indices,
    compute_hybrid_millidecades, compute_ltsa_columns, compute_mel_spectrogram,
    compute_morlet_scalogram, compute_selection_metrics, compute_soundscape_percentiles,
    compute_spectrogram, compute_welch_psd, spectral_gate_wiener, CepstrogramConfig,
    DecidecadeBand, DenoiseConfig, EcoacousticIndices, FilterBand, HybridMillidecadeBin,
    LtsaConfig, SelectionMetrics, SoundscapePercentiles, SpectrogramConfig, WaveletConfig,
    WindowKind,
};
use soniclet_io::UniversalAudioSource;
use soniclet_store::{
    build_reproducibility_pack_zip_bytes, compute_diel_activity, format_references_bibtex,
    format_references_markdown, format_references_ris, lookup_itis_tsn,
    render_verification_certificate_pdf_bytes, DielSummary, ReproPackInput, SelectionRecord,
};
use std::collections::HashMap;
use std::sync::Arc;
use web_time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSessionInfo {
    pub name: String,
    pub sample_rate: u32,
    pub num_channels: u16,
    pub duration_sec: f64,
    pub total_frames: u64,
    pub container: String,
    pub is_lossy: bool,
    pub bits_per_sample: Option<u16>,
    pub start_utc: Option<String>,
    pub coastal_reef_impulse_rate_hz: f64,
    pub vessel_floor_db: f64,
    pub recommended_shrimp_veto: bool,
    pub health_notes: Vec<String>,
    pub waveform_min: Vec<f32>,
    pub waveform_max: Vec<f32>,
    pub minimap_rms: Vec<f32>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BearingPoint {
    pub time_sec: f64,
    pub bearing_deg: f64,
    pub confidence: f64,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorRunResponse {
    pub detections: Vec<DetectionEvent>,
    pub classified_clicks: Vec<ClassifiedClick>,
    pub sperm_ipi: Option<SpermIpiResult>,
    pub fish_chorus: Option<FishChorusResult>,
    pub bearings_deg: Vec<BearingPoint>,
    pub localization_2d: Option<Localization2D>,
    pub compute_ms: f64,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionMetricsResponse {
    pub metrics: SelectionMetrics,
    pub ecoacoustic: EcoacousticIndices,
    pub decidecades: Vec<DecidecadeBand>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundscapeDielResponse {
    pub percentiles: SoundscapePercentiles,
    pub hms_bins: Vec<HybridMillidecadeBin>,
    pub fin_whale: FinWhaleIndexResult,
    pub diel: DielSummary,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowchartRunResponse {
    pub node_reports: Vec<NodeRunReport>,
    pub detections: Vec<DetectionEvent>,
    pub classified_clicks: Vec<ClassifiedClick>,
    pub bearings_time_deg: Vec<(f64, f64, String)>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiTrainResponse {
    pub arch: String,
    pub labels: Vec<String>,
    pub history: Vec<EpochMetrics>,
    pub report: ClassificationReport,
    pub cluster_pts: Vec<ClusterPoint2D>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarityPcaResponse {
    pub count: usize,
    pub cluster_pts: Vec<ClusterPoint2D>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilaritySearchResponse {
    pub hits: Vec<SimilarityHit>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub cache_used_mb: f64,
    pub total_budget_mb: usize,
    pub system_ram_mb: usize,
    pub last_dsp_ms: f64,
    pub renderer: String,
    pub diagnostics: Vec<DiagnosticEntry>,
}

/// Core Soniclet session engine shared identically across WASM and Native Desktop.
pub struct SonicletEngine {
    pub log: DiagnosticLog,
    pub memory_cfg: MemoryBudgetConfig,
    pub pager: Option<PagedAudioEngine>,
    pub mipmap: Option<WaveformMipmap>,
    pub calibration: CalibrationMode,
    pub similarity_index: SimilarityIndex,
    pub last_certificate: Option<SelfTestCertificate>,
    pub last_dsp_ms: f64,
    pub renderer: String,
    pub session_name: String,
}

impl Default for SonicletEngine {
    fn default() -> Self {
        Self::new("WebAssembly (soniclet-wasm)")
    }
}

impl SonicletEngine {
    pub fn new(renderer: impl Into<String>) -> Self {
        Self {
            log: DiagnosticLog::new(),
            memory_cfg: MemoryBudgetConfig::auto_detect(),
            pager: None,
            mipmap: None,
            calibration: CalibrationMode::Uncalibrated,
            similarity_index: SimilarityIndex::new(),
            last_certificate: None,
            last_dsp_ms: 0.0,
            renderer: renderer.into(),
            session_name: String::new(),
        }
    }

    pub fn load_source(&mut self, name: String, src: UniversalAudioSource) -> Result<String, String> {
        let t0 = Instant::now();
        let health = src
            .inspect_health()
            .map_err(|e| format!("Health inspection failed: {e}"))?;
        let mipmap = WaveformMipmap::build_streaming(&src, 0)
            .map_err(|e| format!("Waveform mipmap build failed: {e}"))?;
        let buckets = mipmap.query_envelope(0, src.meta.total_frames, 512);
        let waveform_min: Vec<f32> = buckets.iter().map(|b| b.min).collect();
        let waveform_max: Vec<f32> = buckets.iter().map(|b| b.max).collect();
        let minimap_rms: Vec<f32> = buckets.iter().map(|b| b.rms).collect();

        let info = AudioSessionInfo {
            name: name.clone(),
            sample_rate: src.meta.sample_rate,
            num_channels: src.meta.num_channels,
            duration_sec: src.meta.duration_sec,
            total_frames: src.meta.total_frames,
            container: src.meta.container.display_name().to_string(),
            is_lossy: src.meta.is_lossy,
            bits_per_sample: src.meta.bits_per_sample,
            start_utc: src.meta.start_utc.map(|dt| dt.to_rfc3339()),
            coastal_reef_impulse_rate_hz: health.coastal_reef_impulse_rate_hz,
            vessel_floor_db: health.vessel_floor_db,
            recommended_shrimp_veto: health.recommended_shrimp_veto,
            health_notes: health.notes,
            waveform_min,
            waveform_max,
            minimap_rms,
            compute_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };

        self.last_dsp_ms = info.compute_ms;
        self.session_name = name;
        self.pager = Some(PagedAudioEngine::with_memory_config(
            Arc::new(src),
            &self.memory_cfg,
        ));
        self.mipmap = Some(mipmap);
        self.similarity_index = SimilarityIndex::new();

        serde_json::to_string(&info).map_err(|e| e.to_string())
    }

    pub fn open_audio_bytes(&mut self, name: String, bytes: Vec<u8>) -> Result<String, String> {
        let src = UniversalAudioSource::from_bytes(&name, bytes, &self.log)
            .map_err(|e| format!("Failed to open audio '{name}': {e}"))?;
        self.load_source(name, src)
    }

    fn require_pager(&self) -> Result<&PagedAudioEngine, String> {
        self.pager
            .as_ref()
            .ok_or_else(|| "No audio file loaded".to_string())
    }

    fn parse_window_kind(kind: &str) -> WindowKind {
        match kind.trim().to_ascii_lowercase().as_str() {
            "hann" | "hann_symmetric" | "hannsymmetric" => WindowKind::HannSymmetric,
            "hann_periodic" | "hannperiodic" => WindowKind::HannPeriodic,
            "hamming" => WindowKind::Hamming,
            "blackman" | "blackman_harris" | "blackmanharris" => WindowKind::BlackmanHarris,
            "rect" | "rectangular" => WindowKind::Rectangular,
            _ => WindowKind::TritonHanning,
        }
    }

    fn parse_filter_spec(
        filter_mode: &str,
        low_hz: f64,
        high_hz: f64,
        sr: f64,
        ab_bypass: bool,
    ) -> Option<ActiveFilterSpec> {
        if ab_bypass {
            return None;
        }
        let nyq = sr * 0.5;
        let mode = filter_mode.trim().to_ascii_lowercase();
        let band = match mode.as_str() {
            "" | "none" | "off" | "bypass" => return None,
            "highpass" | "hp" => {
                let fc = low_hz.clamp(1.0, nyq * 0.95);
                FilterBand::Highpass { cutoff_hz: fc }
            }
            "lowpass" | "lp" => {
                let fc = high_hz.clamp(1.0, nyq * 0.95);
                FilterBand::Lowpass { cutoff_hz: fc }
            }
            "bandstop" | "notch" | "bs" => {
                let lo = low_hz.clamp(1.0, nyq * 0.92);
                let hi = high_hz.clamp(lo + 1.0, nyq * 0.95);
                FilterBand::Bandstop {
                    low_hz: lo,
                    high_hz: hi,
                }
            }
            "bandpass" | "bp" => {
                let lo = low_hz.clamp(1.0, nyq * 0.92);
                let hi = high_hz.clamp(lo + 1.0, nyq * 0.95);
                FilterBand::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                }
            }
            _ => return None,
        };
        Some(ActiveFilterSpec::ZeroPhaseButterworth { band, order: 4 })
    }

    /// Read a time window with optional display filter, shrimp veto, and Wiener spectral denoiser.
    #[allow(clippy::too_many_arguments)]
    pub fn read_processed_window(
        &self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        filter_mode: &str,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        denoise_strength: f64,
        ab_bypass: bool,
    ) -> Result<(Vec<f64>, f64, f64, f64), String> {
        let pager = self.require_pager()?;
        let meta = &pager.source.meta;
        let sr = meta.sample_rate as f64;
        let ch = channel.min(meta.num_channels.saturating_sub(1) as usize);
        let t0 = start_sec.clamp(0.0, meta.duration_sec.max(0.0));
        let span = span_sec.max(0.01).min((meta.duration_sec - t0).max(0.01));
        let start_frame = (t0 * sr).floor() as u64;
        let max_frames = self.memory_cfg.max_viewport_frames();
        let req_frames = ((span * sr).ceil() as usize).clamp(1, max_frames);

        let filter = Self::parse_filter_spec(filter_mode, filter_low_hz, filter_high_hz, sr, ab_bypass);
        let mut samples = pager
            .read_filtered_window(ch, start_frame, req_frames, filter)
            .map_err(|e| format!("Audio read failed: {e}"))?;

        if !ab_bypass {
            if shrimp_veto && samples.len() >= 64 {
                let veto = detect_and_mask_impulses(&samples, sr, &VetoConfig::default());
                samples = veto.cleaned_samples;
            }
            if denoise_enabled && samples.len() >= 128 {
                let strength = if denoise_strength.is_finite() {
                    denoise_strength.clamp(0.5, 5.0)
                } else {
                    1.5
                };
                let dcfg = DenoiseConfig {
                    nfft: 1024.min(samples.len().next_power_of_two() / 2).max(64),
                    oversubtraction: strength,
                    ..DenoiseConfig::default()
                };
                samples = spectral_gate_wiener(&samples, sr, &dcfg);
            }
        }

        let actual_end = t0 + (samples.len() as f64 / sr);
        Ok((samples, sr, t0, actual_end))
    }

    /// Encode a column-major `[col * rows + row]` matrix into the shared 48-byte LE header
    /// + row-major `[row * cols + col]` `f32` little-endian binary wire format.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tile_binary(
        cols: usize,
        rows: usize,
        t_start_sec: f64,
        t_end_sec: f64,
        f_min_hz: f64,
        f_max_hz: f64,
        compute_ms: f64,
        col_major_db: &[f32],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(48 + rows * cols * 4);
        out.extend_from_slice(&(cols as u32).to_le_bytes());
        out.extend_from_slice(&(rows as u32).to_le_bytes());
        out.extend_from_slice(&t_start_sec.to_le_bytes());
        out.extend_from_slice(&t_end_sec.to_le_bytes());
        out.extend_from_slice(&f_min_hz.to_le_bytes());
        out.extend_from_slice(&f_max_hz.to_le_bytes());
        out.extend_from_slice(&compute_ms.to_le_bytes());
        for row in 0..rows {
            for col in 0..cols {
                let v = col_major_db.get(col * rows + row).copied().unwrap_or(-120.0);
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_spectrogram_tile(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
        window_len: Option<usize>,
        overlap_pct: f64,
        window_kind: String,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        denoise_strength: f64,
        ab_bypass: bool,
    ) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        let (samples, sr, t_start, t_end) = self.read_processed_window(
            channel,
            start_sec,
            span_sec,
            &filter_mode,
            filter_low_hz,
            filter_high_hz,
            shrimp_veto,
            denoise_enabled,
            denoise_strength,
            ab_bypass,
        )?;
        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;

        let nfft_eff = nfft.clamp(16, 65_536).min(samples.len().max(16));
        let nfft_eff = if nfft_eff.is_multiple_of(2) {
            nfft_eff
        } else {
            nfft_eff.saturating_sub(1).max(16)
        };
        let cfg = SpectrogramConfig {
            nfft: nfft_eff,
            overlap_pct: overlap_pct.clamp(0.0, 99.0),
            window: Self::parse_window_kind(&window_kind),
            detrend_mean: true,
            window_len: window_len.filter(|&w| w >= 4 && w <= nfft_eff),
        };

        let spec = compute_spectrogram(&samples, sr, &cfg, &self.calibration, repr)
            .map_err(|e| format!("Spectrogram failed: {e}"))?;

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        Ok(Self::encode_tile_binary(
            spec.ntime,
            spec.nfreq,
            t_start,
            t_end,
            0.0,
            sr * 0.5,
            compute_ms,
            &spec.psd_db_f32,
        ))
    }

    pub fn compute_transform_tile(
        &mut self,
        kind: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
    ) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        let (samples, sr, t_start, t_end) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;
        let nfft_eff = nfft.clamp(64, 16_384).min(samples.len().max(64));
        let nfft_eff = if nfft_eff.is_multiple_of(2) {
            nfft_eff
        } else {
            nfft_eff.saturating_sub(1).max(64)
        };

        let kind_lc = kind.trim().to_ascii_lowercase();
        let bytes = match kind_lc.as_str() {
            "ltsa" => {
                let dur = samples.len() as f64 / sr;
                let tave = (dur / 120.0).max(nfft_eff as f64 / sr);
                let ltsa = compute_ltsa_columns(
                    &samples,
                    sr,
                    &LtsaConfig {
                        tave_sec: tave,
                        nfft: nfft_eff,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("LTSA failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    ltsa.ntime,
                    ltsa.nfreq,
                    t_start,
                    t_end,
                    0.0,
                    sr * 0.5,
                    ms,
                    &ltsa.data_db_f32,
                )
            }
            "mel" => {
                let cfg = SpectrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 50.0,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                    window_len: None,
                };
                let spec = compute_spectrogram(&samples, sr, &cfg, &self.calibration, repr)
                    .map_err(|e| format!("Mel STFT failed: {e}"))?;
                let n_mels = 64usize;
                let mel = compute_mel_spectrogram(&spec, n_mels, 0.0, sr * 0.5);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    spec.ntime,
                    n_mels,
                    t_start,
                    t_end,
                    0.0,
                    sr * 0.5,
                    ms,
                    &mel,
                )
            }
            "wavelet" | "scalogram" | "morlet" => {
                let cap = samples.len().min(65_536);
                let slice = &samples[..cap];
                let stride = (slice.len() / 256).max(1);
                let wcfg = WaveletConfig {
                    f_min_hz: (20.0_f64).min(sr * 0.05).max(1.0),
                    f_max_hz: (sr * 0.45).clamp(50.0, 20_000.0),
                    num_voices: 48,
                    omega0: 6.0,
                    time_stride: stride,
                };
                let sc = compute_morlet_scalogram(slice, sr, &wcfg)
                    .map_err(|e| format!("Morlet scalogram failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                let f_min = sc.freqs_hz.first().copied().unwrap_or(wcfg.f_min_hz);
                let f_max = sc.freqs_hz.last().copied().unwrap_or(wcfg.f_max_hz);
                Self::encode_tile_binary(
                    sc.ntime,
                    sc.nfreq,
                    t_start,
                    t_start + (cap as f64 / sr),
                    f_min,
                    f_max,
                    ms,
                    &sc.magnitude_db_f32,
                )
            }
            "cepstrogram" | "cepstrum" => {
                let ccfg = CepstrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 50.0,
                    min_quefrency_ms: 0.5,
                    max_quefrency_ms: 12.0,
                };
                let cep = compute_cepstrogram(&samples, sr, &ccfg)
                    .map_err(|e| format!("Cepstrogram failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                let q_min = cep.quefrencies_ms.first().copied().unwrap_or(0.5);
                let q_max = cep.quefrencies_ms.last().copied().unwrap_or(12.0);
                Self::encode_tile_binary(
                    cep.ntime,
                    cep.nquef,
                    t_start,
                    t_end,
                    q_min,
                    q_max,
                    ms,
                    &cep.cepstrum_f32,
                )
            }
            other => {
                return Err(format!(
                    "Unknown transform kind '{other}' (expected ltsa, mel, wavelet, or cepstrogram)"
                ))
            }
        };
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_playback_pcm(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        speed_factor: f64,
        heterodyne: bool,
        carrier_hz: f64,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        ab_bypass: bool,
    ) -> Result<Vec<u8>, String> {
        let (raw, sr, _, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let processed = if !ab_bypass
            && (shrimp_veto || denoise_enabled || !matches!(filter_mode.as_str(), "" | "none" | "off"))
        {
            let (p, _, _, _) = self.read_processed_window(
                channel,
                start_sec,
                span_sec,
                &filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                1.5,
                false,
            )?;
            Some(p)
        } else {
            None
        };
        let chosen = select_playback_samples(&raw, processed.as_deref(), ab_bypass);
        let settings = PlaybackSettings {
            speed_factor,
            heterodyne_enabled: heterodyne,
            heterodyne_carrier_hz: carrier_hz,
            volume: 0.9,
            ab_bypass,
        };
        Ok(encode_playback_pcm_bytes(chosen, sr, 48_000.0, settings))
    }

    pub fn list_regional_presets(&self) -> Result<String, String> {
        serde_json::to_string(&list_regional_presets()).map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_detector(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let (samples, sr, t_offset, _) = self.read_processed_window(
            channel,
            start_sec,
            span_sec,
            "none",
            low_hz,
            high_hz,
            shrimp_veto,
            denoise_enabled,
            1.5,
            false,
        )?;
        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;
        let num_ch = pager.source.meta.num_channels;
        let nyq = sr * 0.5;
        let lo = low_hz.clamp(1.0, nyq * 0.95);
        let hi = high_hz.clamp(lo + 1.0, nyq * 0.99);

        let mut detections: Vec<DetectionEvent> = Vec::new();
        let mut classified_clicks: Vec<ClassifiedClick> = Vec::new();
        let mut sperm_ipi: Option<SpermIpiResult> = None;
        let mut fish_chorus: Option<FishChorusResult> = None;
        let mut bearings_deg: Vec<BearingPoint> = Vec::new();
        let localization_2d: Option<Localization2D> = None;

        let spec_cfg = SpectrogramConfig {
            nfft: 1024.min(samples.len().max(64)),
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };

        let m = method.trim().to_ascii_lowercase();
        let summary = match m.as_str() {
            "bled" => {
                let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                    .map_err(|e| format!("BLED spectrogram failed: {e}"))?;
                detections = run_bled(
                    &spec,
                    &BledConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        snr_threshold_db: snr_db.max(1.0),
                        ..BledConfig::default()
                    },
                );
                format!("BLED detected {} events in {:.0}-{:.0} Hz", detections.len(), lo, hi)
            }
            "spice" | "spice_click" | "click" => {
                let clicks = run_spice_click_detector(
                    &samples,
                    sr,
                    &SpiceClickConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        tkeo_mad_multiplier: snr_db.max(4.0),
                        ..SpiceClickConfig::default()
                    },
                )
                .map_err(|e| format!("SPICE click detector failed: {e}"))?;
                classified_clicks = classify_clicks_pamguard(
                    &samples,
                    sr,
                    &clicks,
                    PamGuardClickPreset::Delphinid,
                );
                identify_click_trains(&mut classified_clicks, 250.0, 0.35, 3);
                for c in &clicks {
                    detections.push(DetectionEvent {
                        start_sec: (c.peak_time_sec - 0.002).max(0.0),
                        end_sec: c.peak_time_sec + 0.002,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: Some(c.peak_freq_hz),
                        snr_db: c.event.snr_db,
                        confidence: 0.85,
                        label: "SPICE_Click".into(),
                        detector: "SPICE".into(),
                        notes: format!("pk-pk {:.2}", c.pk_pk_amplitude),
                    });
                }
                format!("SPICE detected {} clicks", clicks.len())
            }
            "click_classifier" | "pamguard_click" | "nbhf" | "beaked" => {
                let preset = if m == "nbhf" {
                    PamGuardClickPreset::NbhfPorpoiseKogia
                } else if m == "beaked" {
                    PamGuardClickPreset::BeakedWhaleSweep
                } else {
                    PamGuardClickPreset::Delphinid
                };
                let clicks = run_spice_click_detector(
                    &samples,
                    sr,
                    &SpiceClickConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        tkeo_mad_multiplier: snr_db.max(4.0),
                        ..SpiceClickConfig::default()
                    },
                )
                .map_err(|e| format!("Click classifier failed: {e}"))?;
                classified_clicks = classify_clicks_pamguard(&samples, sr, &clicks, preset);
                identify_click_trains(&mut classified_clicks, 250.0, 0.35, 3);
                for cc in &classified_clicks {
                    detections.push(DetectionEvent {
                        start_sec: (cc.click.peak_time_sec - 0.002).max(0.0),
                        end_sec: cc.click.peak_time_sec + 0.002,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: Some(cc.click.peak_freq_hz),
                        snr_db: cc.click.event.snr_db,
                        confidence: cc.click.event.confidence.clamp(0.0, 1.0),
                        label: cc.species_class.clone(),
                        detector: "PAMGuard_ClickClassifier".into(),
                        notes: format!("Sweep {:.2} kHz/ms", cc.sweep_rate_khz_per_ms),
                    });
                }
                format!(
                    "PAMGuard Click Classifier ({}) classified {} clicks",
                    preset.name(),
                    classified_clicks.len()
                )
            }
            "whistle" | "whistle_moan" | "rocca" => {
                let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                    .map_err(|e| format!("Whistle spectrogram failed: {e}"))?;
                let contours = run_whistle_and_moan(
                    &spec,
                    &WhistleMoanConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        snr_threshold_db: snr_db.max(2.0),
                        ..WhistleMoanConfig::default()
                    },
                );
                let mut evs: Vec<DetectionEvent> =
                    contours.iter().map(|c| c.event.clone()).collect();
                if m == "rocca" {
                    for (ev, contour) in evs.iter_mut().zip(contours.iter()) {
                        let feat = extract_rocca_50_features(contour);
                        ev.detector = "ROCCA_50Feat".into();
                        ev.notes = format!(
                            "ROCCA mean {:.0} Hz, range {:.0} Hz, dur {:.2}s",
                            feat.values[4], feat.values[11], feat.values[18]
                        );
                    }
                }
                detections = evs;
                format!(
                    "Whistle & Moan tracked {} contours ({} detections)",
                    contours.len(),
                    detections.len()
                )
            }
            "gpl" => {
                let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                    .map_err(|e| format!("GPL spectrogram failed: {e}"))?;
                detections = run_gpl_detector(
                    &spec,
                    &GplConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        threshold_multiplier: snr_db.max(2.0),
                        ..GplConfig::default()
                    },
                );
                format!("PAMGuard GPL detected {} tonal calls", detections.len())
            }
            "airgun" => {
                detections = run_airgun_detector(
                    &samples,
                    sr,
                    &AirgunConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        mad_multiplier: snr_db.max(3.0),
                        ..AirgunConfig::default()
                    },
                )
                .map_err(|e| format!("Airgun detector failed: {e}"))?;
                format!("Triton Airgun detected {} seismic pulses", detections.len())
            }
            "fin_whale" | "fin" => {
                let tave = ((samples.len() as f64 / sr) / 60.0).max(spec_cfg.nfft as f64 / sr);
                let ltsa = compute_ltsa_columns(
                    &samples,
                    sr,
                    &LtsaConfig {
                        tave_sec: tave,
                        nfft: spec_cfg.nfft,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("Fin whale LTSA failed: {e}"))?;
                let res = run_fin_whale_index(
                    &ltsa,
                    &FinWhaleConfig {
                        threshold_db: snr_db.max(1.0),
                        ..FinWhaleConfig::default()
                    },
                );
                detections = res.bouts;
                format!(
                    "Fin Whale 20 Hz Index found {} bouts (peak {:.1} dB)",
                    detections.len(),
                    res.index_db.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                )
            }
            "ship" | "vessel" => {
                let tave = ((samples.len() as f64 / sr) / 60.0).max(spec_cfg.nfft as f64 / sr);
                let ltsa = compute_ltsa_columns(
                    &samples,
                    sr,
                    &LtsaConfig {
                        tave_sec: tave,
                        nfft: spec_cfg.nfft,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("Ship LTSA failed: {e}"))?;
                detections = run_ship_detector(
                    &ltsa,
                    &ShipDetectorConfig {
                        snr_threshold_db: snr_db.max(1.0),
                        ..ShipDetectorConfig::default()
                    },
                );
                format!("Triton Ship detector found {} vessel passages", detections.len())
            }
            "fish" | "fish_chorus" => {
                let fc = run_fish_chorus_detector(
                    &samples,
                    sr,
                    &FishChorusConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        snr_threshold_db: snr_db.max(2.0),
                        ..FishChorusConfig::default()
                    },
                );
                detections = fc.events.clone();
                let nbouts = fc.bouts.len();
                fish_chorus = Some(fc);
                format!("Fish Chorus Remora found {} chorus bouts", nbouts)
            }
            "sperm" | "sperm_ipi" => {
                let clicks = run_spice_click_detector(
                    &samples,
                    sr,
                    &SpiceClickConfig {
                        low_freq_hz: lo.max(500.0),
                        high_freq_hz: hi.min(nyq * 0.95),
                        tkeo_mad_multiplier: snr_db.max(4.0),
                        ..SpiceClickConfig::default()
                    },
                )
                .map_err(|e| format!("Sperm IPI click search failed: {e}"))?;
                let win_samps = ((0.025 * sr).round() as usize).max(64);
                let mut snippets = Vec::new();
                for c in &clicks {
                    let center = (c.peak_time_sec * sr).round() as usize;
                    let s0 = center.saturating_sub(win_samps / 4);
                    let s1 = (s0 + win_samps).min(samples.len());
                    if s1 > s0 + 32 {
                        snippets.push(samples[s0..s1].to_vec());
                    }
                }
                sperm_ipi = estimate_sperm_whale_ipi(&snippets, sr);
                if let Some(ref ipi) = sperm_ipi {
                    format!(
                        "Sperm Whale IPI: {:.2} ms -> est. body length {:.1} m ({} clicks)",
                        ipi.ipi_ms, ipi.body_length_m, ipi.click_count
                    )
                } else {
                    format!("Sperm Whale IPI: insufficient multi-pulse clicks ({} found)", clicks.len())
                }
            }
            "right_whale" | "upsweep" => {
                detections = run_right_whale_upsweep_detector(&samples, sr, 0.35);
                format!("Right Whale Upsweep detected {} upcalls", detections.len())
            }
            "vad" => {
                detections = run_vad_segmenter(
                    &samples,
                    sr,
                    &VadConfig {
                        threshold_db: snr_db.max(2.0),
                        ..VadConfig::default()
                    },
                );
                format!("VAD segmenter found {} active bouts", detections.len())
            }
            "bearing" | "tdoa_bearing" => {
                if num_ch < 2 {
                    "Stereo TDOA Bearing requires >= 2 channels".to_string()
                } else {
                    let (ch1, _, _, _) = self.read_processed_window(
                        1, start_sec, span_sec, "none", lo, hi, shrimp_veto, denoise_enabled, 1.5, false,
                    )?;
                    let step = ((0.5 * sr).round() as usize).max(256);
                    let len = samples.len().min(ch1.len());
                    let mut pos = 0usize;
                    while pos + step <= len {
                        if let Some(b) = estimate_tdoa_bearing(
                            &samples[pos..pos + step],
                            &ch1[pos..pos + step],
                            sr,
                            1.5,
                            1500.0,
                        ) {
                            bearings_deg.push(BearingPoint {
                                time_sec: t_offset + (pos as f64 / sr),
                                bearing_deg: b.bearing_deg,
                                confidence: b.correlation_peak,
                                label: "TDOA".into(),
                            });
                        }
                        pos += step;
                    }
                    format!("Stereo TDOA computed {} bearing estimates", bearings_deg.len())
                }
            }
            other => {
                return Err(format!("Unknown detector method '{other}'"));
            }
        };

        // Shift detection timestamps by window offset t_offset
        for d in &mut detections {
            d.start_sec += t_offset;
            d.end_sec += t_offset;
        }
        for cc in &mut classified_clicks {
            cc.click.peak_time_sec += t_offset;
        }

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        let resp = DetectorRunResponse {
            detections,
            classified_clicks,
            sperm_ipi,
            fish_chorus,
            bearings_deg,
            localization_2d,
            compute_ms,
            summary,
        };
        serde_json::to_string(&resp).map_err(|e| e.to_string())
    }

    pub fn compute_selection_metrics(
        &mut self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let span = (end_sec - start_sec).max(0.02);
        let (samples, sr, _, _) = self.read_processed_window(
            channel, start_sec, span, "none", low_hz, high_hz, false, false, 1.5, true,
        )?;
        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;

        let nfft = 1024.min(samples.len().max(64));
        let nfft = if nfft.is_multiple_of(2) { nfft } else { nfft.saturating_sub(1).max(64) };
        let spec_cfg = SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let metrics = compute_selection_metrics(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Selection metrics failed: {e}"))?;
        let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Selection spectrogram failed: {e}"))?;
        let ecoacoustic = compute_ecoacoustic_indices(
            &spec,
            (20.0, 500.0),
            (low_hz.max(500.0), high_hz.min(sr * 0.5).max(1000.0)),
            -50.0,
            10,
        );
        let welch = compute_welch_psd(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Welch PSD failed: {e}"))?;
        let decidecades = compute_decidecade_bands(&welch.freqs_hz, &welch.psd_db);

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        serde_json::to_string(&SelectionMetricsResponse {
            metrics,
            ecoacoustic,
            decidecades,
            compute_ms,
        })
        .map_err(|e| e.to_string())
    }

    pub fn compute_soundscape_and_diel(
        &mut self,
        channel: usize,
        selections_json: String,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let pager = self.require_pager()?;
        let meta = pager.source.meta.clone();
        let sr = meta.sample_rate as f64;
        let max_dur = (self.memory_cfg.max_viewport_frames() as f64) / sr;
        let span = meta.duration_sec.min(max_dur).max(0.1);
        let (samples, _, _, _) = self.read_processed_window(
            channel, 0.0, span, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let nfft = 1024.min(samples.len().max(64));
        let nfft = if nfft.is_multiple_of(2) { nfft } else { nfft.saturating_sub(1).max(64) };
        let tave = ((samples.len() as f64 / sr) / 60.0).max(nfft as f64 / sr);
        let ltsa = compute_ltsa_columns(
            &samples,
            sr,
            &LtsaConfig {
                tave_sec: tave,
                nfft,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &self.calibration,
            meta.sample_repr,
        )
        .map_err(|e| format!("Soundscape LTSA failed: {e}"))?;

        let percentiles = compute_soundscape_percentiles(&ltsa);
        let hms_bins = compute_hybrid_millidecades(&percentiles.freqs_hz, &percentiles.l50_db);
        let fin_whale = run_fin_whale_index(&ltsa, &FinWhaleConfig::default());

        let selections: Vec<SelectionRecord> =
            serde_json::from_str(&selections_json).unwrap_or_default();
        let base_hour = meta
            .start_utc
            .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0)
            .unwrap_or(0.0);
        let hours: Vec<f64> = selections
            .iter()
            .map(|s| base_hour + s.begin_time_sec / 3600.0)
            .collect();
        let diel = compute_diel_activity(&hours);

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        serde_json::to_string(&SoundscapeDielResponse {
            percentiles,
            hms_bins,
            fin_whale,
            diel,
            compute_ms,
        })
        .map_err(|e| e.to_string())
    }

    pub fn list_flowchart_presets(&self) -> Result<String, String> {
        let presets = vec![
            FlowGraph::preset_marine_pam(),
            FlowGraph::preset_beaked_whale_bearing(),
            FlowGraph::preset_hybrid_ai(),
            FlowGraph::preset_arabian_sea_coastal_pam(),
        ];
        serde_json::to_string(&presets).map_err(|e| e.to_string())
    }

    pub fn run_flowchart(
        &mut self,
        graph_json: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let graph: FlowGraph =
            serde_json::from_str(&graph_json).map_err(|e| format!("Invalid flowchart JSON: {e}"))?;
        let (ch0, sr, t_offset, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let pager = self.require_pager()?;
        let ch1 = if pager.source.meta.num_channels >= 2 {
            let (s1, _, _, _) = self.read_processed_window(
                1, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
            )?;
            Some(s1)
        } else {
            None
        };

        let mut res = graph
            .execute(&ch0, ch1.as_deref(), sr, None)
            .map_err(|e| format!("Flowchart execution failed: {e}"))?;
        for d in &mut res.detections {
            d.start_sec += t_offset;
            d.end_sec += t_offset;
        }
        for cc in &mut res.classified_clicks {
            cc.click.peak_time_sec += t_offset;
        }
        for b in &mut res.bearings_time_deg {
            b.0 += t_offset;
        }

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        serde_json::to_string(&FlowchartRunResponse {
            node_reports: res.node_reports,
            detections: res.detections,
            classified_clicks: res.classified_clicks,
            bearings_time_deg: res.bearings_time_deg,
            compute_ms,
        })
        .map_err(|e| e.to_string())
    }

    pub fn train_ai_model(
        &mut self,
        arch: String,
        selections_json: String,
        channel: usize,
        epochs: usize,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        if selections.len() < 4 {
            return Err("Need at least 4 labeled selections across >= 2 classes to train".into());
        }

        let mut label_to_idx: HashMap<String, usize> = HashMap::new();
        let mut labels: Vec<String> = Vec::new();
        for s in &selections {
            if !label_to_idx.contains_key(&s.label) {
                let idx = labels.len();
                label_to_idx.insert(s.label.clone(), idx);
                labels.push(s.label.clone());
            }
        }
        if labels.len() < 2 {
            return Err("Need at least 2 distinct species/call labels to train a classifier".into());
        }

        let mut idx = SimilarityIndex::new();
        let mut embs: Vec<Vec<f32>> = Vec::with_capacity(selections.len());
        let mut patches: Vec<Vec<f32>> = Vec::with_capacity(selections.len());
        let mut rocca_feats: Vec<RoccaFeatures> = Vec::with_capacity(selections.len());
        let mut ys: Vec<usize> = Vec::with_capacity(selections.len());

        let arch_lc = arch.trim().to_ascii_lowercase();
        for s in &selections {
            let span = (s.end_time_sec - s.begin_time_sec).max(0.05);
            let (samples, sr, _, _) = self.read_processed_window(
                channel,
                s.begin_time_sec,
                span,
                "none",
                s.low_freq_hz,
                s.high_freq_hz,
                false,
                false,
                1.5,
                true,
            )?;
            let emb = extract_builtin_acoustic_embedding(&samples, sr);
            idx.add(EmbeddingItem {
                id: 0,
                label: s.label.clone(),
                source_file: s.source_file.clone(),
                start_sec: s.begin_time_sec,
                end_sec: s.end_time_sec,
                low_freq_hz: s.low_freq_hz,
                high_freq_hz: s.high_freq_hz,
                vector: emb.clone(),
            });
            embs.push(emb);
            if arch_lc == "spec_cnn" {
                let patch = extract_mel_patch_2d(
                    &samples,
                    sr,
                    512,
                    32,
                    s.low_freq_hz.max(10.0),
                    s.high_freq_hz.min(sr * 0.5).max(s.low_freq_hz + 50.0),
                    32,
                );
                patches.push(patch);
            } else if arch_lc == "rocca_rf" {
                let mut vals = [0.0_f64; 50];
                for (i, &v) in embs.last().unwrap().iter().take(50).enumerate() {
                    vals[i] = v as f64;
                }
                vals[0] = s.low_freq_hz;
                vals[1] = s.high_freq_hz;
                vals[18] = span;
                rocca_feats.push(RoccaFeatures { values: vals });
            }
            ys.push(label_to_idx[&s.label]);
        }

        let cluster_pts = idx.project_2d_and_cluster(labels.len().clamp(2, 8));
        self.similarity_index = idx;

        let n = ys.len();
        let val_start = (n * 4 / 5).max(1).min(n - 1);
        let (history, report) = match arch_lc.as_str() {
            "spec_cnn" => {
                let cfg = SpecCnnConfig {
                    epochs: epochs.clamp(3, 60),
                    ..SpecCnnConfig::default()
                };
                let out = train_spec_cnn(
                    &patches[..val_start],
                    &ys[..val_start],
                    &patches[val_start..],
                    &ys[val_start..],
                    labels.clone(),
                    &cfg,
                )
                .map_err(|e| format!("SpecCNN training failed: {e}"))?;
                (out.history, out.val_report)
            }
            "rocca_rf" => {
                let rf = train_rocca_rf(
                    &rocca_feats[..val_start],
                    &ys[..val_start],
                    labels.clone(),
                    &RoccaRfConfig::default(),
                );
                let pred_probs: Vec<Vec<f32>> = rocca_feats[val_start..]
                    .iter()
                    .map(|f| {
                        predict_whistle(&rf, f)
                            .probabilities
                            .into_iter()
                            .map(|p| p as f32)
                            .collect()
                    })
                    .collect();
                let report =
                    soniclet_ai::evaluate_predictions(&ys[val_start..], &pred_probs, &labels);
                let hist = vec![EpochMetrics {
                    epoch: 1,
                    train_loss: 0.0,
                    val_loss: 1.0 - report.accuracy as f32,
                    train_acc: report.accuracy as f32,
                    val_acc: report.accuracy as f32,
                }];
                (hist, report)
            }
            _ => {
                let cfg = AgileTrainConfig {
                    epochs: epochs.clamp(5, 200),
                    ..AgileTrainConfig::default()
                };
                let out = train_agile_classifier(
                    &embs[..val_start],
                    &ys[..val_start],
                    &embs[val_start..],
                    &ys[val_start..],
                    labels.clone(),
                    &cfg,
                )
                .map_err(|e| format!("Agile MLP training failed: {e}"))?;
                (out.history, out.val_report)
            }
        };

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        serde_json::to_string(&AiTrainResponse {
            arch: arch_lc,
            labels,
            history,
            report,
            cluster_pts,
            compute_ms,
        })
        .map_err(|e| e.to_string())
    }

    pub fn build_similarity_and_pca(
        &mut self,
        selections_json: String,
        channel: usize,
        k: usize,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        let mut idx = SimilarityIndex::new();
        for s in &selections {
            let span = (s.end_time_sec - s.begin_time_sec).max(0.04);
            let (samples, sr, _, _) = self.read_processed_window(
                channel,
                s.begin_time_sec,
                span,
                "none",
                s.low_freq_hz,
                s.high_freq_hz,
                false,
                false,
                1.5,
                true,
            )?;
            let emb = extract_builtin_acoustic_embedding(&samples, sr);
            idx.add(EmbeddingItem {
                id: 0,
                label: s.label.clone(),
                source_file: s.source_file.clone(),
                start_sec: s.begin_time_sec,
                end_sec: s.end_time_sec,
                low_freq_hz: s.low_freq_hz,
                high_freq_hz: s.high_freq_hz,
                vector: emb,
            });
        }
        let cluster_pts = idx.project_2d_and_cluster(k.clamp(1, 16));
        let count = idx.items.len();
        self.similarity_index = idx;

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        serde_json::to_string(&SimilarityPcaResponse {
            count,
            cluster_pts,
            compute_ms,
        })
        .map_err(|e| e.to_string())
    }

    pub fn search_similar(
        &mut self,
        start_sec: f64,
        end_sec: f64,
        channel: usize,
        top_k: usize,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let span = (end_sec - start_sec).max(0.04);
        let (samples, sr, _, _) = self.read_processed_window(
            channel, start_sec, span, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let query = extract_builtin_acoustic_embedding(&samples, sr);
        let hits = self.similarity_index.search_top_k(&query, top_k.clamp(1, 100));
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        serde_json::to_string(&SimilaritySearchResponse { hits, compute_ms })
            .map_err(|e| e.to_string())
    }

    pub fn get_provenance_json(&self) -> String {
        GOLD_STANDARD_PROVENANCE_JSON.to_string()
    }

    pub fn run_live_self_test(&mut self) -> Result<String, String> {
        let cert = run_live_gold_standard_self_test();
        self.last_dsp_ms = cert.total_elapsed_ms;
        let json = serde_json::to_string(&cert).map_err(|e| e.to_string())?;
        self.last_certificate = Some(cert);
        Ok(json)
    }

    pub fn export_certificate_pdf_bytes(&mut self) -> Vec<u8> {
        let cert = self
            .last_certificate
            .clone()
            .unwrap_or_else(|| {
                let c = run_live_gold_standard_self_test();
                self.last_certificate = Some(c.clone());
                c
            });
        render_verification_certificate_pdf_bytes(&cert)
    }

    pub fn export_references_text(&self, format: String) -> String {
        let prov = load_gold_standard_provenance();
        match format.trim().to_ascii_lowercase().as_str() {
            "ris" => format_references_ris(&prov.references),
            "md" | "markdown" => format_references_markdown(&prov.references),
            _ => format_references_bibtex(&prov.references),
        }
    }

    pub fn build_repro_pack_zip_bytes(
        &mut self,
        selections_json: String,
        settings_json: String,
    ) -> Result<Vec<u8>, String> {
        let selections: Vec<SelectionRecord> =
            serde_json::from_str(&selections_json).unwrap_or_default();
        let cert = self
            .last_certificate
            .clone()
            .unwrap_or_else(|| {
                let c = run_live_gold_standard_self_test();
                self.last_certificate = Some(c.clone());
                c
            });
        let prov = load_gold_standard_provenance();
        build_reproducibility_pack_zip_bytes(&ReproPackInput {
            session_settings_json: settings_json,
            selections,
            certificate: cert,
            references: prov.references,
        })
        .map_err(|e| format!("Reproducibility pack build failed: {e}"))
    }

    pub fn export_selections_text(
        &self,
        format: String,
        selections_json: String,
    ) -> Result<String, String> {
        let records: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        let anchor_utc: DateTime<Utc> = self
            .pager
            .as_ref()
            .and_then(|p| p.source.meta.start_utc)
            .unwrap_or_else(Utc::now);

        match format.trim().to_ascii_lowercase().as_str() {
            "raven_tsv" | "raven" | "tsv" => {
                let mut out = String::from(
                    "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tSPL RMS (dB)\tPeak Freq (Hz)\tDetector\tReview\tNotes\n",
                );
                for (idx, r) in records.iter().enumerate() {
                    let spl = r.spl_rms_db.map(|v| format!("{v:.2}")).unwrap_or_default();
                    let pf = r.peak_freq_hz.map(|v| format!("{v:.1}")).unwrap_or_default();
                    out.push_str(&format!(
                        "{}\tSpectrogram 1\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}\n",
                        idx + 1,
                        r.channel,
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.low_freq_hz,
                        r.high_freq_hz,
                        r.label.replace(['\t', '\n', '\r'], " "),
                        r.confidence,
                        spl,
                        pf,
                        r.detector_source.replace(['\t', '\n', '\r'], " "),
                        r.review_status.as_str(),
                        r.notes.replace(['\t', '\n', '\r'], " "),
                    ));
                }
                Ok(out)
            }
            "audacity" => {
                let mut out = String::new();
                for r in &records {
                    out.push_str(&format!(
                        "{:.6}\t{:.6}\t{}\n",
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.label.replace(['\t', '\n', '\r'], " ")
                    ));
                }
                Ok(out)
            }
            "csv" => {
                let mut out = String::from(
                    "id,deployment_id,source_file,channel,begin_time_sec,end_time_sec,low_freq_hz,high_freq_hz,label,confidence,detector_source,review_status,spl_rms_db,peak_freq_hz,notes\n",
                );
                for r in &records {
                    out.push_str(&format!(
                        "{},{},{},{},{:.6},{:.6},{:.2},{:.2},{},{:.4},{},{},{},{},{}\n",
                        r.id,
                        csv_escape(&r.deployment_id),
                        csv_escape(&r.source_file),
                        r.channel,
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.low_freq_hz,
                        r.high_freq_hz,
                        csv_escape(&r.label),
                        r.confidence,
                        csv_escape(&r.detector_source),
                        r.review_status.as_str(),
                        r.spl_rms_db.map(|v| format!("{v:.3}")).unwrap_or_default(),
                        r.peak_freq_hz.map(|v| format!("{v:.2}")).unwrap_or_default(),
                        csv_escape(&r.notes),
                    ));
                }
                Ok(out)
            }
            "json" => serde_json::to_string_pretty(&records).map_err(|e| e.to_string()),
            "tethys_xml" | "tethys" | "xml" => {
                let mut out = String::new();
                out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
                out.push_str("<ty:Detections xmlns:ty=\"http://tethys.sdsu.edu/schema/1.0\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
                out.push_str(&format!("  <Id>{}</Id>\n", xml_esc(&self.session_name)));
                out.push_str("  <Algorithm>\n    <Software>Soniclet</Software>\n    <Version>1.0.0</Version>\n    <Reference>https://doi.org/10.5281/zenodo.25562296</Reference>\n  </Algorithm>\n  <OnEffort>\n");
                for r in &records {
                    let (tsn, sci) = lookup_itis_tsn(&r.label);
                    let ts = anchor_utc + Duration::microseconds((r.begin_time_sec * 1_000_000.0).round() as i64);
                    let te = anchor_utc + Duration::microseconds((r.end_time_sec * 1_000_000.0).round() as i64);
                    out.push_str(&format!(
                        "    <Detection>\n      <Start>{}</Start>\n      <End>{}</End>\n      <Channel>{}</Channel>\n      <SpeciesId Group=\"{}\">{}</SpeciesId>\n      <Call>{}</Call>\n      <Parameters>\n        <LowFreqHz>{:.2}</LowFreqHz>\n        <HighFreqHz>{:.2}</HighFreqHz>\n        <Confidence>{:.4}</Confidence>\n        <Detector>{}</Detector>\n        <ReviewStatus>{}</ReviewStatus>\n      </Parameters>\n    </Detection>\n",
                        ts.to_rfc3339(),
                        te.to_rfc3339(),
                        r.channel,
                        xml_esc(sci),
                        tsn,
                        xml_esc(&r.label),
                        r.low_freq_hz,
                        r.high_freq_hz,
                        r.confidence,
                        xml_esc(&r.detector_source),
                        r.review_status.as_str(),
                    ));
                }
                out.push_str("  </OnEffort>\n</ty:Detections>\n");
                Ok(out)
            }
            other => Err(format!("Unsupported selection export format '{other}'")),
        }
    }

    pub fn get_telemetry(&self) -> Result<String, String> {
        let cache_used_bytes = self
            .pager
            .as_ref()
            .map(|p| {
                let (a, s) = p.stats();
                a.bytes_used + s.bytes_used
            })
            .unwrap_or(0);
        let snap = TelemetrySnapshot {
            cache_used_mb: cache_used_bytes as f64 / (1024.0 * 1024.0),
            total_budget_mb: self.memory_cfg.total_budget_mb,
            system_ram_mb: self.memory_cfg.system_ram_mb,
            last_dsp_ms: self.last_dsp_ms,
            renderer: self.renderer.clone(),
            diagnostics: self.log.snapshot(),
        };
        serde_json::to_string(&snap).map_err(|e| e.to_string())
    }

    pub fn set_memory_budget(&mut self, budget_mb: usize) -> Result<String, String> {
        self.memory_cfg.preset = MemoryPreset::Custom;
        self.memory_cfg.total_budget_mb = budget_mb.clamp(256, 32_768);
        if let Some(ref pager) = self.pager {
            pager.apply_memory_config(&self.memory_cfg);
        }
        self.log.info(
            Subsystem::System,
            format!("Memory budget updated to {} MB", self.memory_cfg.total_budget_mb),
        );
        self.get_telemetry()
    }
}

fn csv_escape(s: &str) -> String {
    let s_owned;
    let s = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        s_owned = format!("'{s}");
        &s_owned
    } else {
        s
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_wav_bytes(sr: u32, dur_sec: f64, freq_hz: f64) -> Vec<u8> {
        let n = (sr as f64 * dur_sec).round() as usize;
        let data_bytes = (n * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let v = (2.0 * std::f64::consts::PI * freq_hz * i as f64 / sr as f64).sin();
            let q = (v * 20_000.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
        out
    }

    #[test]
    fn wasm_engine_roundtrips_audio_tile_and_self_test() {
        let mut eng = SonicletEngine::new("test");
        let wav = synth_wav_bytes(16_000, 1.0, 1000.0);
        let info_json = eng.open_audio_bytes("tone.wav".into(), wav).unwrap();
        let info: AudioSessionInfo = serde_json::from_str(&info_json).unwrap();
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.num_channels, 1);
        assert!(!info.waveform_min.is_empty());

        let tile = eng
            .compute_spectrogram_tile(
                0,
                0.0,
                1.0,
                512,
                None,
                50.0,
                "triton_hanning".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                false,
            )
            .unwrap();
        assert!(tile.len() > 48);
        let cols = u32::from_le_bytes(tile[0..4].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(tile[4..8].try_into().unwrap()) as usize;
        assert_eq!(tile.len(), 48 + cols * rows * 4);

        let cert_json = eng.run_live_self_test().unwrap();
        let cert: SelfTestCertificate = serde_json::from_str(&cert_json).unwrap();
        assert!(cert.all_passed);
        assert_eq!(cert.total_count, 10);

        let pdf = eng.export_certificate_pdf_bytes();
        assert!(pdf.starts_with(b"%PDF-1.4"));
    }
}
