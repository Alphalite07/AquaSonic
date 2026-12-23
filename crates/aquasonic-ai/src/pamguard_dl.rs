use crate::error::AiResult;
use crate::features::{extract_mel_patch_2d, resample_linear};
use crate::onnx_runtime::{sigmoid, softmax, OnnxSession};
use aquasonic_detect::DetectionEvent;
use aquasonic_dsp::{design_butterworth_sos, sosfiltfilt, FilterBand};
use serde::{Deserialize, Serialize};

/// PAMGuard Deep Learning Module supported frameworks & preprocessing transform profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PamGuardFramework {
    /// Bergler et al. AnimalSpot (Orca / species-independent 2D spectrogram CNN).
    AnimalSpot,
    /// MERIDIAN / Dalhousie Ketos (North Atlantic Right Whale / Baleen Whale classifier).
    Ketos,
    /// Koogu marine acoustic classifier framework.
    Koogu,
    /// DelphinID odontocete whistle/click species classifier.
    DelphinID,
    /// PAMGuardZip (`.pdtf` + ONNX transform bundle).
    PamGuardZip,
    /// User-customized Generic ONNX transform pipeline.
    GenericOnnx,
}

impl PamGuardFramework {
    pub const ALL: [PamGuardFramework; 6] = [
        PamGuardFramework::AnimalSpot,
        PamGuardFramework::Ketos,
        PamGuardFramework::Koogu,
        PamGuardFramework::DelphinID,
        PamGuardFramework::PamGuardZip,
        PamGuardFramework::GenericOnnx,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PamGuardFramework::AnimalSpot => "PAMGuard: AnimalSpot",
            PamGuardFramework::Ketos => "PAMGuard: Ketos (MERIDIAN)",
            PamGuardFramework::Koogu => "PAMGuard: Koogu",
            PamGuardFramework::DelphinID => "PAMGuard: DelphinID",
            PamGuardFramework::PamGuardZip => "PAMGuardZip (.pdtf + ONNX)",
            PamGuardFramework::GenericOnnx => "PAMGuard: Generic ONNX Transform",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PamGuardNormMode {
    ZScore,
    MinMax01,
    None,
}

/// Configurable PAMGuard Deep Learning audio transform chain:
/// `Resample -> Optional Pre-Filter -> Mel/STFT Spectrogram -> dB Clamp -> Normalize -> ONNX`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PamGuardTransformConfig {
    pub framework: PamGuardFramework,
    pub target_sample_rate: u32,
    pub window_sec: f64,
    pub hop_sec: f64,
    pub pre_filter_band: Option<(f64, f64)>,
    pub nfft: usize,
    pub n_mels: usize,
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub target_width: usize,
    pub norm_mode: PamGuardNormMode,
    pub use_sigmoid: bool,
    pub min_confidence: f32,
}

impl PamGuardTransformConfig {
    pub fn for_framework(fw: PamGuardFramework) -> Self {
        match fw {
            PamGuardFramework::AnimalSpot => Self {
                framework: fw,
                target_sample_rate: 44_100,
                window_sec: 2.0,
                hop_sec: 0.5,
                pre_filter_band: Some((500.0, 10_000.0)),
                nfft: 4096,
                n_mels: 256,
                f_min_hz: 500.0,
                f_max_hz: 10_000.0,
                target_width: 128,
                norm_mode: PamGuardNormMode::MinMax01,
                use_sigmoid: false,
                min_confidence: 0.5,
            },
            PamGuardFramework::Ketos => Self {
                framework: fw,
                target_sample_rate: 1_000,
                window_sec: 3.0,
                hop_sec: 1.0,
                pre_filter_band: Some((10.0, 450.0)),
                nfft: 256,
                n_mels: 64,
                f_min_hz: 10.0,
                f_max_hz: 450.0,
                target_width: 64,
                norm_mode: PamGuardNormMode::ZScore,
                use_sigmoid: false,
                min_confidence: 0.5,
            },
            PamGuardFramework::Koogu => Self {
                framework: fw,
                target_sample_rate: 2_000,
                window_sec: 4.0,
                hop_sec: 1.0,
                pre_filter_band: Some((15.0, 900.0)),
                nfft: 512,
                n_mels: 64,
                f_min_hz: 15.0,
                f_max_hz: 900.0,
                target_width: 64,
                norm_mode: PamGuardNormMode::MinMax01,
                use_sigmoid: true,
                min_confidence: 0.4,
            },
            PamGuardFramework::DelphinID => Self {
                framework: fw,
                target_sample_rate: 96_000,
                window_sec: 4.0,
                hop_sec: 2.0,
                pre_filter_band: Some((2_000.0, 24_000.0)),
                nfft: 1024,
                n_mels: 64,
                f_min_hz: 2_000.0,
                f_max_hz: 24_000.0,
                target_width: 64,
                norm_mode: PamGuardNormMode::ZScore,
                use_sigmoid: false,
                min_confidence: 0.5,
            },
            PamGuardFramework::PamGuardZip | PamGuardFramework::GenericOnnx => Self {
                framework: fw,
                target_sample_rate: 48_000,
                window_sec: 2.0,
                hop_sec: 1.0,
                pre_filter_band: None,
                nfft: 1024,
                n_mels: 64,
                f_min_hz: 20.0,
                f_max_hz: 20_000.0,
                target_width: 64,
                norm_mode: PamGuardNormMode::ZScore,
                use_sigmoid: false,
                min_confidence: 0.4,
            },
        }
    }
}

/// Execute the PAMGuard Deep Learning transform pipeline -> ONNX inference across an audio recording.
pub fn run_pamguard_dl_pipeline(
    samples: &[f64],
    source_sr: f64,
    session: &OnnxSession,
    cfg: &PamGuardTransformConfig,
    labels: &[String],
) -> AiResult<Vec<DetectionEvent>> {
    if samples.is_empty() || source_sr <= 0.0 {
        return Ok(Vec::new());
    }
    let target_sr = cfg.target_sample_rate.max(100) as f64;
    let mut work: Vec<f64> = if (source_sr - target_sr).abs() > 1.0 {
        resample_linear(samples, source_sr, target_sr)
            .into_iter()
            .map(|v| v as f64)
            .collect()
    } else {
        samples.to_vec()
    };

    if let Some((lo, hi)) = cfg.pre_filter_band {
        let nyq = target_sr * 0.5;
        let hi_c = hi.min(nyq * 0.96);
        let lo_c = lo.clamp(1.0, hi_c * 0.8);
        if let Ok(sos) = design_butterworth_sos(
            FilterBand::Bandpass { low_hz: lo_c, high_hz: hi_c },
            target_sr,
            4,
        ) {
            work = sosfiltfilt(&sos, &work);
        }
    }

    let win = (cfg.window_sec * target_sr).round().max(64.0) as usize;
    let hop = (cfg.hop_sec * target_sr).round().max(32.0) as usize;
    let mut pos = 0usize;
    let mut events = Vec::new();

    while pos < work.len() {
        let end = (pos + win).min(work.len());
        let mut chunk = work[pos..end].to_vec();
        if chunk.len() < win / 2 {
            break;
        }
        chunk.resize(win, 0.0);

        let mut patch = extract_mel_patch_2d(
            &chunk,
            target_sr,
            cfg.nfft,
            cfg.n_mels,
            cfg.f_min_hz,
            cfg.f_max_hz,
            cfg.target_width,
        );

        if cfg.norm_mode == PamGuardNormMode::MinMax01 {
            let mn = patch.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = patch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let span = (mx - mn).max(1e-6);
            for v in &mut patch {
                *v = (*v - mn) / span;
            }
        }

        let raw = session.run_f32(&[1, 1, cfg.n_mels, cfg.target_width], &patch)?;
        let probs: Vec<f32> = if cfg.use_sigmoid {
            raw.into_iter().map(|v| sigmoid(v, 1.0)).collect()
        } else if raw.iter().any(|&v| v < 0.0 || v > 1.0) {
            softmax(&raw)
        } else {
            raw
        };

        if let Some((best_i, &best_p)) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
        {
            if best_p >= cfg.min_confidence {
                let lbl = labels
                    .get(best_i)
                    .cloned()
                    .unwrap_or_else(|| format!("Class_{}", best_i));
                events.push(DetectionEvent {
                    start_sec: pos as f64 / target_sr,
                    end_sec: (pos + win).min(work.len()) as f64 / target_sr,
                    low_freq_hz: cfg.f_min_hz,
                    high_freq_hz: cfg.f_max_hz,
                    peak_freq_hz: None,
                    snr_db: 0.0,
                    confidence: best_p as f64,
                    label: lbl,
                    detector: cfg.framework.name().into(),
                    notes: format!("p={:.3}", best_p),
                });
            }
        }
        pos += hop;
    }

    Ok(events)
}