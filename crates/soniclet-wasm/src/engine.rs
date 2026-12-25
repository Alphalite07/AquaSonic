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
    list_regional_presets, load_gold_standard_provenance, AcousticMedium, CalibrationMode,
    DiagnosticEntry, DiagnosticLog, SampleRepresentation, SelfTestCertificate,
    SensorCalibrationChain, Subsystem, TransferFunction, GOLD_STANDARD_PROVENANCE_JSON,
};
use soniclet_detect::{
    beamform_scan_response, classify_clicks_pamguard, compute_reef_snap_ecology,
    detect_and_mask_impulses, estimate_sperm_whale_ipi, estimate_tdoa_bearing,
    extract_rocca_50_features, identify_click_trains, localize_2d_tdoa, predict_whistle,
    run_airgun_detector, run_bled, run_fin_whale_index, run_fish_chorus_detector,
    run_gpl_detector, run_right_whale_upsweep_detector, run_ship_detector,
    run_spice_click_detector, run_template_match, run_vad_segmenter, run_whistle_and_moan,
    train_rocca_rf, AirgunConfig, BledConfig, ClassifiedClick, DetectionEvent, FinWhaleConfig,
    FinWhaleIndexResult, FishChorusConfig, FishChorusResult, GplConfig, Localization2D,
    PamGuardClickPreset, ReefSnapEcology, RoccaFeatures, RoccaRfConfig, ShipDetectorConfig,
    SpermIpiResult, SpiceClickConfig, TemplateMatchConfig, VadConfig, VetoConfig,
    WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_cepstrogram, compute_decidecade_bands, compute_ecoacoustic_indices,
    compute_hybrid_millidecades, compute_ltsa_columns, compute_mel_spectrogram,
    compute_morlet_scalogram, compute_selection_metrics, compute_soundscape_percentiles,
    compute_spectrogram, compute_welch_psd, compute_welch_psd_with_mode, spectral_gate_wiener,
    CepstrogramConfig, DecidecadeBand, DenoiseConfig, EcoacousticIndices, FilterBand,
    HybridMillidecadeBin, LtsaConfig, SelectionMetrics, SoundscapePercentiles, SpectrogramConfig,
    WaveletConfig, WelchAveraging, WindowKind,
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

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn sanitize_json_value(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::Array(arr) => {
            for item in arr.iter_mut() {
                sanitize_json_value(item);
            }
        }
        serde_json::Value::Object(map) => {
            for v in map.values_mut() {
                sanitize_json_value(v);
            }
        }
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    *val = serde_json::json!(0.0);
                }
            }
        }
        _ => {}
    }
}

/// Serialize any struct to JSON while recursively sanitizing any non-finite floats
/// so silent or edge windows never fail `serde_json::to_string`.
pub fn to_safe_json<T: Serialize>(val: &T) -> Result<String, String> {
    let mut v = serde_json::to_value(val).map_err(|e| format!("JSON serialization error: {e}"))?;
    sanitize_json_value(&mut v);
    serde_json::to_string(&v).map_err(|e| format!("JSON encode error: {e}"))
}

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
    pub excess_kurtosis_2_20khz: f64,
    pub snaps_per_min: f64,
    pub vessel_floor_db: f64,
    pub recommended_shrimp_veto: bool,
    pub sample_repr: String,
    pub health_notes: Vec<String>,
    pub waveform_min: Vec<f32>,
    pub waveform_max: Vec<f32>,
    pub minimap_rms: Vec<f32>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformWindowResponse {
    pub t_start: f64,
    pub t_end: f64,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub rms: Vec<f32>,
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
    #[serde(default)]
    pub click_waveforms: Vec<Vec<f32>>,
    #[serde(default)]
    pub click_spectra_db: Vec<Vec<f32>>,
    #[serde(default)]
    pub click_freqs_khz: Vec<f64>,
    #[serde(default)]
    pub vetoed_shrimp_count: usize,
    pub sperm_ipi: Option<SpermIpiResult>,
    pub fish_chorus: Option<FishChorusResult>,
    pub reef_ecology: Option<ReefSnapEcology>,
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
    pub ecoacoustic: EcoacousticIndices,
    pub diel: DielSummary,
    pub reef_ecology: ReefSnapEcology,
    pub welch_mode: String,
    pub welch_freqs_hz: Vec<f64>,
    pub welch_psd_db: Vec<f64>,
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
        let waveform_min: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.min)).collect();
        let waveform_max: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.max)).collect();
        let minimap_rms: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.rms)).collect();
        let sample_repr = match src.meta.sample_repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                format!("raw_adc_{bits_per_sample}")
            }
            SampleRepresentation::NormalizedFullScale => "normalized_fs".to_string(),
        };

        let info = AudioSessionInfo {
            name: name.clone(),
            sample_rate: src.meta.sample_rate,
            num_channels: src.meta.num_channels,
            duration_sec: sanitize_f64(src.meta.duration_sec),
            total_frames: src.meta.total_frames,
            container: src.meta.container.display_name().to_string(),
            is_lossy: src.meta.is_lossy,
            bits_per_sample: src.meta.bits_per_sample,
            start_utc: src.meta.start_utc.map(|dt| dt.to_rfc3339()),
            coastal_reef_impulse_rate_hz: sanitize_f64(health.coastal_reef_impulse_rate_hz),
            excess_kurtosis_2_20khz: sanitize_f64(health.excess_kurtosis_2_20khz),
            snaps_per_min: sanitize_f64(health.snaps_per_min),
            vessel_floor_db: sanitize_f64(health.vessel_floor_db),
            recommended_shrimp_veto: health.recommended_shrimp_veto,
            sample_repr,
            health_notes: health.notes,
            waveform_min,
            waveform_max,
            minimap_rms,
            compute_ms: sanitize_f64(t0.elapsed().as_secs_f64() * 1000.0),
        };

        self.last_dsp_ms = info.compute_ms;
        self.session_name = name;
        self.pager = Some(PagedAudioEngine::with_memory_config(
            Arc::new(src),
            &self.memory_cfg,
        ));
        self.mipmap = Some(mipmap);
        self.similarity_index = SimilarityIndex::new();

        to_safe_json(&info)
    }

    pub fn get_waveform_window(
        &self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        bins: usize,
    ) -> Result<String, String> {
        let pager = self.require_pager()?;
        let meta = &pager.source.meta;
        let sr = meta.sample_rate as f64;
        let ch = channel.min(meta.num_channels.saturating_sub(1) as usize);
        let t0 = start_sec.clamp(0.0, meta.duration_sec.max(0.0));
        let t1 = end_sec.clamp(t0, meta.duration_sec.max(t0));
        let start_frame = (t0 * sr).floor() as u64;
        let end_frame = ((t1 * sr).ceil() as u64)
            .max(start_frame.saturating_add(1))
            .min(meta.total_frames);
        let n_bins = bins.clamp(16, 4096);

        if ch == 0 {
            let mipmap = self
                .mipmap
                .as_ref()
                .ok_or_else(|| "No waveform mipmap available".to_string())?;
            let buckets = mipmap.query_envelope(start_frame, end_frame, n_bins);
            let resp = WaveformWindowResponse {
                t_start: sanitize_f64(t0),
                t_end: sanitize_f64(t1),
                min: buckets.iter().map(|b| sanitize_f32(b.min)).collect(),
                max: buckets.iter().map(|b| sanitize_f32(b.max)).collect(),
                rms: buckets.iter().map(|b| sanitize_f32(b.rms)).collect(),
            };
            return to_safe_json(&resp);
        }

        // Multi-channel non-zero channel: compute envelope directly from cached pager window
        let total = (end_frame.saturating_sub(start_frame) as usize)
            .min(self.memory_cfg.max_viewport_frames())
            .max(1);
        let samples = pager
            .read_cached_window(ch, start_frame, total)
            .map_err(|e| format!("Channel {ch} waveform read failed: {e}"))?;
        let mut min_v = Vec::with_capacity(n_bins);
        let mut max_v = Vec::with_capacity(n_bins);
        let mut rms_v = Vec::with_capacity(n_bins);
        let n = samples.len();
        for b in 0..n_bins {
            let a = (b * n) / n_bins;
            let z = (((b + 1) * n) / n_bins).max(a + 1).min(n);
            if a >= z {
                min_v.push(0.0);
                max_v.push(0.0);
                rms_v.push(0.0);
                continue;
            }
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut acc = 0.0;
            for &s in &samples[a..z] {
                let v = sanitize_f64(s);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                acc += v * v;
            }
            let cnt = (z - a) as f64;
            min_v.push(sanitize_f32(lo as f32));
            max_v.push(sanitize_f32(hi as f32));
            rms_v.push(sanitize_f32((acc / cnt).sqrt() as f32));
        }
        let resp = WaveformWindowResponse {
            t_start: sanitize_f64(t0),
            t_end: sanitize_f64(t1),
            min: min_v,
            max: max_v,
            rms: rms_v,
        };
        to_safe_json(&resp)
    }

    pub fn close_audio(&mut self) -> Result<String, String> {
        self.pager = None;
        self.mipmap = None;
        self.similarity_index = SimilarityIndex::new();
        self.session_name.clear();
        self.log.info(Subsystem::System, "Closed active audio session and freed caches");
        Ok("closed".into())
    }

    pub fn set_calibration(
        &mut self,
        enabled: bool,
        sensitivity_db: f64,
        preamp_gain_db: f64,
        adc_v_peak: f64,
        medium: Option<String>,
    ) -> Result<String, String> {
        if !enabled {
            self.calibration = CalibrationMode::Uncalibrated;
            self.log.info(Subsystem::System, "Calibration disabled (Uncalibrated dBFS)");
            return to_safe_json(&serde_json::json!({ "mode": "uncalibrated" }));
        }
        let med = match medium.as_deref().unwrap_or("water").trim().to_ascii_lowercase().as_str() {
            "air" => AcousticMedium::Air,
            _ => AcousticMedium::Water,
        };
        let chain = SensorCalibrationChain {
            medium: med,
            sensitivity_db_re_v_per_upa: sanitize_f64(sensitivity_db),
            preamp_gain_db: sanitize_f64(preamp_gain_db),
            adc_v_peak: sanitize_f64(adc_v_peak).max(1e-6),
        };
        self.calibration = CalibrationMode::SensorChain(chain);
        self.log.info(
            Subsystem::System,
            format!(
                "ISO 18405 calibration active: sens {:.1} dB, gain {:.1} dB, V_pk {:.3} V",
                chain.sensitivity_db_re_v_per_upa, chain.preamp_gain_db, chain.adc_v_peak
            ),
        );
        to_safe_json(&serde_json::json!({
            "mode": "sensor_chain",
            "sensitivity_db": chain.sensitivity_db_re_v_per_upa,
            "preamp_gain_db": chain.preamp_gain_db,
            "adc_v_peak": chain.adc_v_peak,
        }))
    }

    pub fn load_tf_text(
        &mut self,
        name: String,
        text: String,
        medium: Option<String>,
    ) -> Result<String, String> {
        let tf = TransferFunction::from_str_table(name.clone(), &text)
            .map_err(|e| format!("Failed to parse Triton .tf file '{name}': {e}"))?;
        let count = tf.freqs_hz.len();
        let min_hz = tf.freqs_hz.first().copied().unwrap_or(0.0);
        let max_hz = tf.freqs_hz.last().copied().unwrap_or(0.0);
        let med = match medium.as_deref().unwrap_or("water").trim().to_ascii_lowercase().as_str() {
            "air" => AcousticMedium::Air,
            _ => AcousticMedium::Water,
        };
        self.calibration = CalibrationMode::TritonTf { tf, medium: med };
        self.log.info(
            Subsystem::System,
            format!("Loaded Triton .tf curve '{name}' ({count} pts, {min_hz:.1}-{max_hz:.1} Hz)"),
        );
        to_safe_json(&serde_json::json!({
            "mode": "triton_tf",
            "name": name,
            "point_count": count,
            "min_hz": min_hz,
            "max_hz": max_hz,
        }))
    }

    pub fn clear_calibration(&mut self) -> Result<String, String> {
        self.calibration = CalibrationMode::Uncalibrated;
        self.log.info(Subsystem::System, "Cleared calibration to Uncalibrated (dBFS)");
        to_safe_json(&serde_json::json!({ "mode": "uncalibrated" }))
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
            "bandpass" | "bandpass_fir" | "bp" => {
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
        let (sr, duration_sec, total_frames, num_channels, repr) = {
            let pager = self.require_pager()?;
            let m = &pager.source.meta;
            (
                m.sample_rate as f64,
                m.duration_sec,
                m.total_frames,
                m.num_channels,
                m.sample_repr,
            )
        };
        let ch = channel.min(num_channels.saturating_sub(1) as usize);
        let t_start_clamped = start_sec.clamp(0.0, duration_sec.max(0.0));
        let span_clamped = span_sec.max(0.01).min((duration_sec - t_start_clamped).max(0.01));
        let start_frame = (t_start_clamped * sr).floor() as u64;
        let frame_count = ((span_clamped * sr).ceil() as u64).min(total_frames.saturating_sub(start_frame));

        // For wide zoomed-out viewports (> 3M frames, e.g. >31 s at 96 kHz or 30-min 345 MB WAVs),
        // compute up to 512 strided STFT frames across [start_sec, start_sec + span_sec] in O(1) RAM (< 40 MB) & < 80 ms!
        if frame_count > 3_000_000 {
            let pager = self.require_pager()?;
            let nfft_eff = nfft.clamp(16, 8192);
            let nfft_eff = if nfft_eff.is_multiple_of(2) {
                nfft_eff
            } else {
                nfft_eff.saturating_sub(1).max(16)
            };
            let win_eff = window_len.filter(|&w| w >= 4 && w <= nfft_eff);
            let read_len = win_eff.unwrap_or(nfft_eff).max(nfft_eff);
            let cfg = SpectrogramConfig {
                nfft: nfft_eff,
                overlap_pct: 0.0,
                window: Self::parse_window_kind(&window_kind),
                detrend_mean: true,
                window_len: win_eff,
            };
            let nfreq = nfft_eff / 2 + 1;
            let num_cols = 512usize;
            let max_offset = frame_count.saturating_sub(read_len as u64);
            let mut col_major_db = Vec::with_capacity(num_cols * nfreq);
            let filter = Self::parse_filter_spec(&filter_mode, filter_low_hz, filter_high_hz, sr, ab_bypass);

            for c in 0..num_cols {
                let off = if num_cols > 1 {
                    (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64)
                } else {
                    0
                };
                let frame_pos = start_frame.saturating_add(off);
                let mut seg = pager
                    .read_filtered_window(ch, frame_pos, read_len, filter)
                    .map_err(|e| format!("Strided spectrogram read failed: {e}"))?;
                if seg.len() < nfft_eff {
                    seg.resize(nfft_eff, 0.0);
                }
                if !ab_bypass && shrimp_veto && seg.len() >= 64 {
                    let veto = detect_and_mask_impulses(&seg, sr, &VetoConfig::default());
                    seg = veto.cleaned_samples;
                }
                let spec = compute_spectrogram(&seg[..read_len], sr, &cfg, &self.calibration, repr)
                    .map_err(|e| format!("Strided spectrogram frame failed: {e}"))?;
                col_major_db.extend_from_slice(&spec.psd_db_f32[..nfreq]);
            }

            let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.last_dsp_ms = compute_ms;
            let t_end_actual = t_start_clamped + (frame_count as f64 / sr);
            return Ok(Self::encode_tile_binary(
                num_cols,
                nfreq,
                t_start_clamped,
                t_end_actual,
                0.0,
                sr * 0.5,
                compute_ms,
                &col_major_db,
            ));
        }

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

        // Cap emitted GPU texture columns to <= 1536 via peak-preserving column pooling
        // so WebGL2 texture upload stays fast and never exceeds MAX_TEXTURE_SIZE.
        let (emit_cols, emit_data): (usize, Vec<f32>) = if spec.ntime > 1536 {
            let target = 1024usize;
            let nfreq = spec.nfreq;
            let mut pooled = vec![f32::NEG_INFINITY; target * nfreq];
            for tc in 0..target {
                let c0 = (tc * spec.ntime) / target;
                let c1 = (((tc + 1) * spec.ntime) / target).max(c0 + 1).min(spec.ntime);
                for c in c0..c1 {
                    let src_base = c * nfreq;
                    let dst_base = tc * nfreq;
                    for r in 0..nfreq {
                        let v = spec.psd_db_f32[src_base + r];
                        if v > pooled[dst_base + r] {
                            pooled[dst_base + r] = v;
                        }
                    }
                }
            }
            (target, pooled)
        } else {
            (spec.ntime, spec.psd_db_f32)
        };

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        Ok(Self::encode_tile_binary(
            emit_cols,
            spec.nfreq,
            t_start,
            t_end,
            0.0,
            sr * 0.5,
            compute_ms,
            &emit_data,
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
        volume: Option<f32>,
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
            volume: volume.unwrap_or(0.9).clamp(0.0, 1.5),
            ab_bypass,
        };
        Ok(encode_playback_pcm_bytes(chosen, sr, 48_000.0, settings))
    }

    pub fn list_regional_presets(&self) -> Result<String, String> {
        to_safe_json(&list_regional_presets())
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
        let mut click_waveforms: Vec<Vec<f32>> = Vec::new();
        let mut click_spectra_db: Vec<Vec<f32>> = Vec::new();
        let mut click_freqs_khz: Vec<f64> = Vec::new();
        let mut vetoed_shrimp_count: usize = 0;
        let mut sperm_ipi: Option<SpermIpiResult> = None;
        let mut fish_chorus: Option<FishChorusResult> = None;
        let mut reef_ecology: Option<ReefSnapEcology> = None;
        let mut bearings_deg: Vec<BearingPoint> = Vec::new();
        let mut localization_2d: Option<Localization2D> = None;
        if shrimp_veto && samples.len() >= 64 {
            let (raw_unvetoed, _, _, _) = self.read_processed_window(
                channel, start_sec, span_sec, "none", lo, hi, false, false, 1.5, true,
            )?;
            let veto_info = detect_and_mask_impulses(&raw_unvetoed, sr, &VetoConfig::default());
            vetoed_shrimp_count = veto_info.impulses_blanked;
        }
        let start_utc_hour = pager
            .source
            .meta
            .start_utc
            .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0);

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
            "reef_snap" | "reef" | "shrimp" => {
                let dur = samples.len() as f64 / sr;
                let win_sec = (dur / 12.0).clamp(1.0, 10.0);
                let eco = compute_reef_snap_ecology(
                    &samples,
                    sr,
                    start_utc_hour,
                    win_sec,
                    &VetoConfig::default(),
                );
                let sum = format!(
                    "Reef Snap Ecology: {:.1} snaps/min, 2-20 kHz SPL {:.1} dB, excess kurtosis {:.2}, crepuscular index {:.2}",
                    sanitize_f64(eco.mean_snaps_per_min),
                    sanitize_f64(eco.reef_spl_2_20khz_db),
                    sanitize_f64(eco.excess_kurtosis_2_20khz),
                    sanitize_f64(eco.crepuscular_index),
                );
                reef_ecology = Some(eco);
                sum
            }
            "xcorr" | "template_match" => {
                let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                    .map_err(|e| format!("XCorr spectrogram failed: {e}"))?;
                let k_lo = spec
                    .freqs_hz
                    .iter()
                    .position(|&f| f >= lo)
                    .unwrap_or(0);
                let k_hi = spec
                    .freqs_hz
                    .iter()
                    .rposition(|&f| f <= hi)
                    .unwrap_or(spec.nfreq.saturating_sub(1))
                    .max(k_lo);
                let tpl_bins = (k_hi - k_lo + 1).max(1);
                let tpl_cols = (spec.ntime / 8).clamp(3, 24).min(spec.ntime);
                if spec.ntime >= tpl_cols && tpl_bins > 0 {
                    let mut best_c0 = 0usize;
                    let mut best_e = f64::NEG_INFINITY;
                    for c0 in 0..=(spec.ntime - tpl_cols) {
                        let mut e = 0.0;
                        for c in 0..tpl_cols {
                            let base = (c0 + c) * spec.nfreq + k_lo;
                            for b in 0..tpl_bins {
                                e += spec.psd_db_f32[base + b] as f64;
                            }
                        }
                        if e > best_e {
                            best_e = e;
                            best_c0 = c0;
                        }
                    }
                    let mut tpl = Vec::with_capacity(tpl_cols * tpl_bins);
                    for c in 0..tpl_cols {
                        let base = (best_c0 + c) * spec.nfreq + k_lo;
                        tpl.extend_from_slice(&spec.psd_db_f32[base..base + tpl_bins]);
                    }
                    let min_score = (snr_db / 15.0).clamp(0.45, 0.92);
                    detections = run_template_match(
                        &spec,
                        k_lo,
                        tpl_cols,
                        tpl_bins,
                        &tpl,
                        &TemplateMatchConfig {
                            min_score,
                            min_separation_sec: 0.25,
                            label: "XCorr_Template".into(),
                        },
                    );
                }
                format!(
                    "Spectrogram XCorr matched {} occurrences in {:.0}-{:.0} Hz",
                    detections.len(),
                    lo,
                    hi
                )
            }
            "beamformer" | "localize_2d" => {
                if num_ch < 2 {
                    "2D Beamformer / Localizer requires >= 2 channels".to_string()
                } else {
                    let mut ch_bufs: Vec<Vec<f64>> = vec![samples.clone()];
                    for c_idx in 1..(num_ch as usize).min(4) {
                        let (s_c, _, _, _) = self.read_processed_window(
                            c_idx, start_sec, span_sec, "none", lo, hi, shrimp_veto, denoise_enabled, 1.5, false,
                        )?;
                        ch_bufs.push(s_c);
                    }
                    let min_len = ch_bufs.iter().map(|v| v.len()).min().unwrap_or(0);
                    let slices: Vec<&[f64]> = ch_bufs.iter().map(|v| &v[..min_len]).collect();
                    let spacing_m = 1.5;
                    let hydro_x: Vec<f64> = (0..slices.len()).map(|i| i as f64 * spacing_m).collect();
                    let scan = beamform_scan_response(&slices, sr, &hydro_x, 1500.0, 5.0);
                    if let Some((best_deg, best_db)) = scan
                        .iter()
                        .copied()
                        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        bearings_deg.push(BearingPoint {
                            time_sec: t_offset,
                            bearing_deg: best_deg,
                            confidence: 0.9,
                            label: format!("Beamformer ({best_db:.1} dB)"),
                        });
                    }
                    if ch_bufs.len() >= 3 {
                        let mut tdoas = Vec::new();
                        for c_idx in 1..ch_bufs.len() {
                            if let Some(b) = estimate_tdoa_bearing(
                                slices[0],
                                slices[c_idx],
                                sr,
                                spacing_m,
                                1500.0,
                            ) {
                                tdoas.push(b.tdoa_sec);
                            }
                        }
                        if tdoas.len() == ch_bufs.len() - 1 {
                            let coords: Vec<[f64; 2]> = (0..ch_bufs.len())
                                .map(|i| {
                                    let ang = (i as f64) * std::f64::consts::TAU / (ch_bufs.len() as f64);
                                    [spacing_m * ang.cos(), spacing_m * ang.sin()]
                                })
                                .collect();
                            localization_2d = localize_2d_tdoa(&coords, &tdoas, 1500.0);
                        }
                    }
                    format!(
                        "Delay-and-Sum Beamformer scanned {} angles ({}ch){}",
                        scan.len(),
                        slices.len(),
                        if let Some(loc) = localization_2d {
                            format!(", 2D pos ({:.1}m, {:.1}m)", loc.x_m, loc.y_m)
                        } else {
                            String::new()
                        }
                    )
                }
            }
            other => {
                return Err(format!("Unknown detector method '{other}'"));
            }
        };

        // Extract aligned click waveforms & spectra for DetEdit QA when clicks were detected
        if !classified_clicks.is_empty() {
            let max_clicks = classified_clicks.len().min(64);
            let half_win = ((0.0005 * sr).round() as usize).clamp(16, 128);
            let win_n = half_win * 2;
            let nfft_c = win_n.next_power_of_two().clamp(64, 512);
            let nfreq_c = nfft_c / 2 + 1;
            let step_f = (nfreq_c / 32).max(1);
            for r in (0..nfreq_c).step_by(step_f) {
                click_freqs_khz.push((r as f64 * sr / nfft_c as f64) / 1000.0);
            }
            let c_cfg = SpectrogramConfig {
                nfft: nfft_c,
                overlap_pct: 0.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            };
            for cc in classified_clicks.iter().take(max_clicks) {
                let center = (cc.click.peak_time_sec * sr).round() as usize;
                let s0 = center.saturating_sub(half_win);
                let s1 = (s0 + win_n).min(samples.len());
                let mut snip = vec![0.0_f64; win_n];
                let copy_len = s1.saturating_sub(s0).min(win_n);
                if copy_len > 0 {
                    snip[..copy_len].copy_from_slice(&samples[s0..s0 + copy_len]);
                }
                let peak = snip.iter().map(|v| v.abs()).fold(1e-9_f64, f64::max);
                let mut wf48 = Vec::with_capacity(48);
                for k in 0..48 {
                    let idx = (k * win_n) / 48;
                    wf48.push(sanitize_f32((snip[idx] / peak) as f32));
                }
                click_waveforms.push(wf48);
                if let Ok(sp) = compute_spectrogram(&snip, sr, &c_cfg, &self.calibration, repr) {
                    let mut row_db = Vec::with_capacity(click_freqs_khz.len());
                    for r in (0..nfreq_c).step_by(step_f) {
                        row_db.push(sanitize_f32(sp.psd_db_f32.get(r).copied().unwrap_or(-100.0)));
                    }
                    click_spectra_db.push(row_db);
                }
            }
        }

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
            click_waveforms,
            click_spectra_db,
            click_freqs_khz,
            vetoed_shrimp_count,
            sperm_ipi,
            fish_chorus,
            reef_ecology,
            bearings_deg,
            localization_2d,
            compute_ms,
            summary,
        };
        to_safe_json(&resp)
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

        to_safe_json(&SelectionMetricsResponse {
            metrics,
            ecoacoustic,
            decidecades,
            compute_ms,
        })
    }

    pub fn compute_soundscape_and_diel(
        &mut self,
        channel: usize,
        selections_json: String,
        welch_mode: Option<String>,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let pager = self.require_pager()?;
        let meta = pager.source.meta.clone();
        let sr = meta.sample_rate as f64;
        let max_dur = (self.memory_cfg.max_viewport_frames() as f64) / sr;
        let span = meta.duration_sec.min(max_dur).clamp(0.1, 60.0);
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

        let welch_avg = match welch_mode
            .as_deref()
            .unwrap_or("mean")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "median" | "robust_median" | "robustmedian" => WelchAveraging::RobustMedian,
            _ => WelchAveraging::Mean,
        };
        let welch_mode_label = match welch_avg {
            WelchAveraging::RobustMedian => "median".to_string(),
            WelchAveraging::Mean => "mean".to_string(),
        };
        let spec_cfg = SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let welch = compute_welch_psd_with_mode(
            &samples,
            sr,
            &spec_cfg,
            &self.calibration,
            meta.sample_repr,
            welch_avg,
        )
        .map_err(|e| format!("Soundscape Welch PSD failed: {e}"))?;

        let percentiles = compute_soundscape_percentiles(&ltsa);
        let hms_bins = match welch_avg {
            WelchAveraging::RobustMedian => compute_hybrid_millidecades(&welch.freqs_hz, &welch.psd_db),
            WelchAveraging::Mean => compute_hybrid_millidecades(&percentiles.freqs_hz, &percentiles.l50_db),
        };
        let fin_whale = run_fin_whale_index(&ltsa, &FinWhaleConfig::default());
        let eco_spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, meta.sample_repr)
            .map_err(|e| format!("Soundscape ecoacoustic STFT failed: {e}"))?;
        let ecoacoustic = compute_ecoacoustic_indices(
            &eco_spec,
            (20.0, (sr * 0.5).min(2000.0)),
            ((sr * 0.5).min(1000.0), (sr * 0.5).clamp(1500.0, 12000.0)),
            -50.0,
            10,
        );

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

        let reef_cap = samples.len().min((60.0 * sr).round() as usize);
        let reef_dur = reef_cap as f64 / sr;
        let reef_win_sec = (reef_dur / 12.0).clamp(1.0, 10.0);
        let start_utc_hour = meta
            .start_utc
            .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0);
        let reef_ecology = compute_reef_snap_ecology(
            &samples[..reef_cap],
            sr,
            start_utc_hour,
            reef_win_sec,
            &VetoConfig::default(),
        );

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        to_safe_json(&SoundscapeDielResponse {
            percentiles,
            hms_bins,
            fin_whale,
            ecoacoustic,
            diel,
            reef_ecology,
            welch_mode: welch_mode_label,
            welch_freqs_hz: welch.freqs_hz,
            welch_psd_db: welch.psd_db,
            compute_ms,
        })
    }

    pub fn list_flowchart_presets(&self) -> Result<String, String> {
        let presets = vec![
            FlowGraph::preset_marine_pam(),
            FlowGraph::preset_beaked_whale_bearing(),
            FlowGraph::preset_hybrid_ai(),
            FlowGraph::preset_arabian_sea_coastal_pam(),
        ];
        to_safe_json(&presets)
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

        to_safe_json(&FlowchartRunResponse {
            node_reports: res.node_reports,
            detections: res.detections,
            classified_clicks: res.classified_clicks,
            bearings_time_deg: res.bearings_time_deg,
            compute_ms,
        })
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

        to_safe_json(&AiTrainResponse {
            arch: arch_lc,
            labels,
            history,
            report,
            cluster_pts,
            compute_ms,
        })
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
        to_safe_json(&SimilarityPcaResponse {
            count,
            cluster_pts,
            compute_ms,
        })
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
        to_safe_json(&SimilaritySearchResponse { hits, compute_ms })
    }

    pub fn get_provenance_json(&self) -> String {
        GOLD_STANDARD_PROVENANCE_JSON.to_string()
    }

    pub fn run_live_self_test(&mut self) -> Result<String, String> {
        let cert = run_live_gold_standard_self_test();
        self.last_dsp_ms = cert.total_elapsed_ms;
        let json = to_safe_json(&cert)?;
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
        to_safe_json(&snap)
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
