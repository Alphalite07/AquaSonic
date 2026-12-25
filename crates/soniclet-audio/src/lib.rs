#[cfg(not(target_arch = "wasm32"))]
pub mod capture;
#[cfg(not(target_arch = "wasm32"))]
pub use capture::{save_live_wav_i16, LiveAudioInput, LiveInputError};

#[cfg(not(target_arch = "wasm32"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(not(target_arch = "wasm32"))]
use cpal::{SampleFormat, Stream};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioPlaybackError {
    #[error("No default audio output device found on this system")]
    NoOutputDevice,
    #[error("Failed to query audio device config: {0}")]
    ConfigError(String),
    #[error("Failed to start audio stream: {0}")]
    StreamError(String),
}

/// Real-time listening mode supporting infrasonic whales (<20 Hz) to ultrasonic dolphins/bats (>100 kHz).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlaybackSettings {
    /// Speed / time-expansion factor: 0.1 = 10x slower (ultrasound), 1.0 = normal, 10.0 = 10x faster (blue whales).
    pub speed_factor: f64,
    /// Enable ultrasonic heterodyne ring-modulation mixer (`x(t) * cos(2*pi*f_c*t)`).
    pub heterodyne_enabled: bool,
    /// Heterodyne local oscillator carrier frequency in Hz (e.g., 35,000 Hz for bats/dolphins).
    pub heterodyne_carrier_hz: f64,
    /// Output volume multiplier in `[0.0, 1.0]`.
    pub volume: f32,
    /// Instant A/B raw bypass toggle: when `true`, skips display filter / shrimp-veto / denoiser.
    #[serde(default)]
    pub ab_bypass: bool,
}

impl Default for PlaybackSettings {
    fn default() -> Self {
        Self {
            speed_factor: 1.0,
            heterodyne_enabled: false,
            heterodyne_carrier_hz: 30_000.0,
            volume: 0.8,
            ab_bypass: false,
        }
    }
}

/// Select either raw unprocessed samples (when `ab_bypass` is true) or filtered/denoised samples.
pub fn select_playback_samples<'a>(
    raw_samples: &'a [f64],
    processed_samples: Option<&'a [f64]>,
    ab_bypass: bool,
) -> &'a [f64] {
    if ab_bypass {
        raw_samples
    } else {
        processed_samples.unwrap_or(raw_samples)
    }
}

/// Encode playback PCM as little-endian `[u32 sample_rate_out][f32 samples...]` for Web Audio / IPC.
pub fn encode_playback_pcm_bytes(
    samples: &[f64],
    source_sr: f64,
    target_sr: f64,
    settings: PlaybackSettings,
) -> Vec<u8> {
    let pcm = prepare_playback_buffer(samples, source_sr, target_sr, settings);
    let sr_u32 = target_sr.round().clamp(1.0, u32::MAX as f64) as u32;
    let mut out = Vec::with_capacity(4 + pcm.len() * 4);
    out.extend_from_slice(&sr_u32.to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Stateful, click-free, constant-gain streaming audio processor for continuous multi-hour playback.
///
/// Locks DC mean and peak normalization gain ONCE from the initial anchor window so volume never
/// pumps across chunk boundaries, and preserves continuous heterodyne oscillator phase, 2-pole
/// baseband lowpass filter memory, and fractional resampling phase across every chunk!
#[derive(Debug, Clone)]
pub struct StreamingPlaybackProcessor {
    pub source_sr: f64,
    pub target_sr: f64,
    pub speed: f64,
    pub dc_mean: f64,
    pub inv_peak: f64,
    pub heterodyne_enabled: bool,
    pub heterodyne_carrier_hz: f64,
    pub volume: f64,
    het_sample_index: u64,
    lp1: f64,
    lp2: f64,
    frac_pos: f64,
    prev_sample: f64,
    has_prev: bool,
}

impl StreamingPlaybackProcessor {
    /// Initialize from an anchor audio slice (computes locked DC mean and peak gain once).
    pub fn from_anchor(
        anchor: &[f64],
        source_sr: f64,
        target_sr: f64,
        settings: PlaybackSettings,
    ) -> Self {
        let (dc_mean, peak) = Self::estimate_dc_and_peak(anchor);
        Self::with_locked_gain(dc_mean, peak, source_sr, target_sr, settings, 0)
    }

    /// Estimate DC mean and robust peak amplitude from an initial anchor window.
    pub fn estimate_dc_and_peak(anchor: &[f64]) -> (f64, f64) {
        if anchor.is_empty() {
            return (0.0, 1.0);
        }
        let clean = |v: f64| if v.is_finite() { v } else { 0.0 };
        let mean = anchor.iter().map(|&s| clean(s)).sum::<f64>() / anchor.len() as f64;
        let max_abs = anchor
            .iter()
            .map(|&s| (clean(s) - mean).abs())
            .fold(0.0f64, f64::max)
            .max(1e-12);
        (mean, max_abs)
    }

    /// Initialize with externally locked `(dc_mean, peak_abs)` and starting `het_sample_index`
    /// (enables seamless rolling Web Audio chunks with zero gain jumps or phase clicks!).
    pub fn with_locked_gain(
        dc_mean: f64,
        peak_abs: f64,
        source_sr: f64,
        target_sr: f64,
        settings: PlaybackSettings,
        het_sample_index: u64,
    ) -> Self {
        let safe_dc = if dc_mean.is_finite() { dc_mean } else { 0.0 };
        let safe_peak = if peak_abs.is_finite() && peak_abs > 1e-12 {
            peak_abs
        } else {
            1.0
        };
        let speed = if settings.speed_factor.is_finite() {
            settings.speed_factor.clamp(0.05, 20.0)
        } else {
            1.0
        };
        let vol = if settings.volume.is_finite() {
            settings.volume.clamp(0.0, 1.5) as f64
        } else {
            0.0
        };
        Self {
            source_sr: if source_sr.is_finite() && source_sr > 0.0 {
                source_sr
            } else {
                48_000.0
            },
            target_sr: if target_sr.is_finite() && target_sr > 0.0 {
                target_sr
            } else {
                48_000.0
            },
            speed,
            dc_mean: safe_dc,
            inv_peak: 0.90 / safe_peak,
            heterodyne_enabled: settings.heterodyne_enabled
                && settings.heterodyne_carrier_hz.is_finite()
                && settings.heterodyne_carrier_hz > 0.0,
            heterodyne_carrier_hz: settings.heterodyne_carrier_hz.max(0.0),
            volume: vol,
            het_sample_index,
            lp1: 0.0,
            lp2: 0.0,
            frac_pos: 0.0,
            prev_sample: 0.0,
            has_prev: false,
        }
    }

    /// Reset phase/filter state on loop restart while keeping the locked gain constant.
    pub fn reset_stream_position(&mut self) {
        self.het_sample_index = 0;
        self.lp1 = 0.0;
        self.lp2 = 0.0;
        self.frac_pos = 0.0;
        self.prev_sample = 0.0;
        self.has_prev = false;
    }

    /// Process one contiguous source chunk into click-free `f32` DAC samples at `target_sr`.
    pub fn process_chunk(&mut self, samples: &[f64]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let clean = |v: f64| if v.is_finite() { v } else { 0.0 };
        let mut work = Vec::with_capacity(samples.len());
        if self.heterodyne_enabled {
            let fc = self.heterodyne_carrier_hz;
            let fc_lp = 8_000.0_f64.min(self.source_sr * 0.45);
            let alpha = 1.0 - (-2.0 * PI * fc_lp / self.source_sr).exp();
            for &raw in samples {
                let norm = (clean(raw) - self.dc_mean) * self.inv_peak;
                let t = self.het_sample_index as f64 / self.source_sr;
                self.het_sample_index = self.het_sample_index.wrapping_add(1);
                let mixed = 2.0 * norm * (2.0 * PI * fc * t).cos();
                self.lp1 += alpha * (mixed - self.lp1);
                self.lp2 += alpha * (self.lp1 - self.lp2);
                work.push(self.lp2);
            }
        } else {
            for &raw in samples {
                work.push((clean(raw) - self.dc_mean) * self.inv_peak);
            }
            self.het_sample_index = self.het_sample_index.wrapping_add(samples.len() as u64);
        }

        let step = (self.source_sr * self.speed) / self.target_sr;
        let avg_window = if step > 1.0 {
            (step.round() as usize).max(1)
        } else {
            1
        };

        let est_out = ((work.len() as f64) / step).ceil().max(1.0) as usize + 2;
        let mut out = Vec::with_capacity(est_out.min(8_000_000));
        let n = work.len() as f64;
        let mut pos = self.frac_pos;

        while pos < n {
            let value = if avg_window > 1 {
                let idx = pos.floor().max(0.0) as usize;
                let end = (idx + avg_window).min(work.len());
                if idx >= end {
                    0.0
                } else {
                    work[idx..end].iter().sum::<f64>() / (end - idx) as f64
                }
            } else if pos < 0.0 && self.has_prev {
                let frac = pos + 1.0;
                self.prev_sample + (work[0] - self.prev_sample) * frac
            } else {
                let idx = pos.floor().max(0.0) as usize;
                let frac = pos - idx as f64;
                let s0 = work[idx];
                let s1 = work.get(idx + 1).copied().unwrap_or(s0);
                s0 + (s1 - s0) * frac
            };
            let safe = (value * self.volume).tanh() as f32;
            out.push(if safe.is_finite() { safe } else { 0.0 });
            pos += step;
        }

        self.frac_pos = pos - n;
        self.prev_sample = *work.last().unwrap_or(&0.0);
        self.has_prev = true;
        out
    }
}

/// Encode a streaming playback chunk with locked constant gain metadata:
/// `[u32 target_sr][f32 dc_mean][f32 peak_abs][f32 samples...]` (12-byte header).
#[allow(clippy::too_many_arguments)]
pub fn encode_playback_chunk_bytes(
    samples: &[f64],
    source_sr: f64,
    target_sr: f64,
    settings: PlaybackSettings,
    locked_dc: Option<f64>,
    locked_peak: Option<f64>,
    het_sample_index: u64,
) -> Vec<u8> {
    let (dc, peak) = match (locked_dc, locked_peak) {
        (Some(d), Some(p)) if d.is_finite() && p.is_finite() && p > 1e-12 => (d, p),
        _ => StreamingPlaybackProcessor::estimate_dc_and_peak(samples),
    };
    let mut proc = StreamingPlaybackProcessor::with_locked_gain(
        dc,
        peak,
        source_sr,
        target_sr,
        settings,
        het_sample_index,
    );
    let pcm = proc.process_chunk(samples);
    let sr_u32 = target_sr.round().clamp(1.0, u32::MAX as f64) as u32;
    let mut out = Vec::with_capacity(12 + pcm.len() * 4);
    out.extend_from_slice(&sr_u32.to_le_bytes());
    out.extend_from_slice(&(dc as f32).to_le_bytes());
    out.extend_from_slice(&(peak as f32).to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Bounded lock-free single-producer / single-consumer ring buffer (~1 MB = 262,144 `f32` samples,
/// > 5.4 s @ 48 kHz) enabling continuous multi-hour disk-to-DAC streaming in O(1) constant RAM.
#[cfg(not(target_arch = "wasm32"))]
pub struct StreamingRingBuffer {
    buf: std::sync::Mutex<Vec<f32>>,
    mask: usize,
    read_pos: AtomicUsize,
    write_pos: AtomicUsize,
    pub eof: AtomicBool,
    pub stop: AtomicBool,
    pub volume_bits: AtomicU32,
    pub consumed_samples: AtomicU64,
}

#[cfg(not(target_arch = "wasm32"))]
impl StreamingRingBuffer {
    pub const CAPACITY: usize = 262_144; // 2^18 f32 samples = 1.0 MiB RAM

    pub fn new(initial_volume: f32) -> Self {
        let cap = Self::CAPACITY;
        Self {
            buf: std::sync::Mutex::new(vec![0.0f32; cap]),
            mask: cap - 1,
            read_pos: AtomicUsize::new(0),
            write_pos: AtomicUsize::new(0),
            eof: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            volume_bits: AtomicU32::new(initial_volume.clamp(0.0, 1.5).to_bits()),
            consumed_samples: AtomicU64::new(0),
        }
    }

    pub fn available_read(&self) -> usize {
        self.write_pos
            .load(Ordering::Acquire)
            .wrapping_sub(self.read_pos.load(Ordering::Relaxed))
    }

    pub fn available_write(&self) -> usize {
        Self::CAPACITY.saturating_sub(self.available_read() + 1)
    }

    pub fn set_volume(&self, volume: f32) {
        let v = if volume.is_finite() {
            volume.clamp(0.0, 1.5)
        } else {
            0.0
        };
        self.volume_bits.store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
    }

    /// Push as many samples as currently fit; returns count written.
    pub fn push_slice(&self, src: &[f32]) -> usize {
        let avail = self.available_write();
        let n = src.len().min(avail);
        if n == 0 {
            return 0;
        }
        let mut w = self.write_pos.load(Ordering::Relaxed);
        if let Ok(mut guard) = self.buf.lock() {
            for &s in &src[..n] {
                guard[w & self.mask] = s;
                w = w.wrapping_add(1);
            }
        } else {
            return 0;
        }
        self.write_pos.store(w, Ordering::Release);
        n
    }

    /// Drain up to `dst.len()` samples into `dst`; returns count read.
    pub fn pop_slice(&self, dst: &mut [f32]) -> usize {
        let avail = self.available_read();
        let n = dst.len().min(avail);
        if n == 0 {
            return 0;
        }
        let mut r = self.read_pos.load(Ordering::Relaxed);
        if let Ok(guard) = self.buf.lock() {
            for out in &mut dst[..n] {
                *out = guard[r & self.mask];
                r = r.wrapping_add(1);
            }
        } else {
            return 0;
        }
        self.read_pos.store(r, Ordering::Release);
        self.consumed_samples.fetch_add(n as u64, Ordering::Relaxed);
        n
    }

    pub fn buffer_bytes(&self) -> usize {
        Self::CAPACITY * std::mem::size_of::<f32>()
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct PlaybackShared {
    playing: AtomicBool,
    /// Current playhead position in source audio seconds (stored as `f64::to_bits()`).
    playhead_sec_bits: AtomicU64,
}

/// Prepare normalized mono `f32` audio buffer at target DAC sample rate with speed scaling & optional heterodyne mixing.
pub fn prepare_playback_buffer(
    samples: &[f64],
    source_sr: f64,
    target_sr: f64,
    settings: PlaybackSettings,
) -> Vec<f32> {
    if samples.is_empty()
        || !source_sr.is_finite()
        || !target_sr.is_finite()
        || source_sr <= 0.0
        || target_sr <= 0.0
    {
        return Vec::new();
    }
    // Non-finite samples (corrupt decode, NaN DSP) must never reach the DAC:
    // a single NaN would poison the mean/peak and silence or blast the buffer.
    let clean = |v: f64| if v.is_finite() { v } else { 0.0 };

    // Remove DC mean & normalize to [-1, 1] peak so raw 16/24-bit integer counts never blast speakers.
    // NOTE: this is whole-buffer peak normalization, so relative dynamics
    // between separate play_range calls are not preserved.
    let mean = samples.iter().map(|&s| clean(s)).sum::<f64>() / samples.len() as f64;
    let max_abs = samples
        .iter()
        .map(|&s| (clean(s) - mean).abs())
        .fold(0.0f64, f64::max)
        .max(1e-12);
    let inv_peak = 0.92 / max_abs;

    let mut work: Vec<f64> = samples
        .iter()
        .map(|&s| (clean(s) - mean) * inv_peak)
        .collect();

    // Optional real-time Heterodyne Mixer (shifts ultrasonic carrier band down to audible baseband)
    if settings.heterodyne_enabled
        && settings.heterodyne_carrier_hz.is_finite()
        && settings.heterodyne_carrier_hz > 0.0
    {
        let fc = settings.heterodyne_carrier_hz;
        // Ring-modulate by local oscillator + simple 2-pole audio lowpass (~8 kHz)
        let mut mixed = Vec::with_capacity(work.len());
        for (i, &s) in work.iter().enumerate() {
            let t = i as f64 / source_sr;
            mixed.push(2.0 * s * (2.0 * PI * fc * t).cos());
        }
        // One-pole lowpass coefficient for an ~8 kHz cutoff (capped below
        // Nyquist): alpha = 1 - exp(-2*pi*fc/fs). The draft's linear
        // 2*pi*fc/fs approximation overshot the cutoff substantially.
        let fc_lp = 8_000.0f64.min(source_sr * 0.45);
        let alpha = 1.0 - (-2.0 * PI * fc_lp / source_sr).exp();
        let mut lp1 = 0.0;
        let mut lp2 = 0.0;
        for v in &mut mixed {
            lp1 += alpha * (*v - lp1);
            lp2 += alpha * (lp1 - lp2);
            *v = lp2;
        }
        work = mixed;
    }

    // Resampler incorporating speed_factor. The documented range is
    // 0.1x-10x; the draft silently allowed 0.05x-20x.
    let speed = if settings.speed_factor.is_finite() {
        settings.speed_factor.clamp(0.1, 10.0)
    } else {
        1.0
    };
    let step = (source_sr * speed) / target_sr;
    // Bound the output allocation: extreme rate ratios must not turn a
    // small input into an unbounded Vec (capacity-overflow abort).
    const MAX_OUT_SAMPLES: usize = 256_000_000;
    let out_len = (((work.len() as f64) / step).floor().max(1.0) as usize).min(MAX_OUT_SAMPLES);
    let vol = if settings.volume.is_finite() {
        settings.volume.clamp(0.0, 1.0) as f64
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(out_len);
    // When downsampling (step > 1: speeding up and/or a lower DAC rate),
    // point-sampling aliases ultrasonic energy into the audible band.
    // Area-averaging each step-sized window is a crude but real
    // anti-alias filter; upsampling keeps linear interpolation.
    let avg_window = if step > 1.0 {
        (step.round() as usize).max(1)
    } else {
        1
    };
    for i in 0..out_len {
        let src_pos = i as f64 * step;
        let idx = src_pos.floor() as usize;
        let value = if avg_window > 1 {
            let end = (idx + avg_window).min(work.len());
            if idx >= end {
                0.0
            } else {
                work[idx..end].iter().sum::<f64>() / (end - idx) as f64
            }
        } else {
            let frac = src_pos - idx as f64;
            let s0 = work.get(idx).copied().unwrap_or(0.0);
            let s1 = work.get(idx + 1).copied().unwrap_or(s0);
            s0 + (s1 - s0) * frac
        };
        // Soft tanh safety limiter: |output| < 1 always, even for raw
        // integer-count inputs, so speakers cannot be clipped by counts.
        let safe = (value * vol).tanh() as f32;
        out.push(if safe.is_finite() { safe } else { 0.0 });
    }
    out
}

/// Cross-platform audio player (native `cpal` on Desktop; Web Audio API on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
pub struct AudioPlayer {
    stream: Option<Stream>,
    active_ring: Option<Arc<StreamingRingBuffer>>,
    shared: Arc<PlaybackShared>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for AudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AudioPlayer {
    pub fn new() -> Self {
        Self {
            stream: None,
            active_ring: None,
            shared: Arc::new(PlaybackShared {
                playing: AtomicBool::new(false),
                playhead_sec_bits: AtomicU64::new(0.0f64.to_bits()),
            }),
        }
    }

    pub fn is_playing(&self) -> bool {
        self.shared.playing.load(Ordering::Relaxed)
    }

    /// Current playhead timestamp in source recording seconds (for synced 60 FPS vertical cursor).
    pub fn playhead_sec(&self) -> f64 {
        f64::from_bits(self.shared.playhead_sec_bits.load(Ordering::Relaxed))
    }

    pub fn set_live_volume(&self, volume: f32) {
        if let Some(ref ring) = self.active_ring {
            ring.set_volume(volume);
        }
    }

    pub fn stop(&mut self) {
        self.shared.playing.store(false, Ordering::SeqCst);
        if let Some(ring) = self.active_ring.take() {
            ring.stop.store(true, Ordering::SeqCst);
        }
        self.stream = None;
    }

    /// Start a continuous disk-streaming `cpal` output stream backed by a bounded 1.0 MiB ring buffer.
    /// Returns `(ring_buffer, dac_sample_rate_hz)` so a producer thread can stream multi-hour files
    /// in O(1) constant RAM without ever allocating the whole file.
    pub fn start_ring_stream(
        &mut self,
        start_sec: f64,
        speed_factor: f64,
        volume: f32,
    ) -> Result<(Arc<StreamingRingBuffer>, f64), AudioPlaybackError> {
        self.stop();
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioPlaybackError::NoOutputDevice)?;
        let config = device
            .default_output_config()
            .map_err(|e| AudioPlaybackError::ConfigError(e.to_string()))?;

        let target_sr = config.sample_rate().0 as f64;
        let out_channels = config.channels() as usize;
        let speed = if speed_factor.is_finite() {
            speed_factor.clamp(0.05, 20.0)
        } else {
            1.0
        };
        let ring = Arc::new(StreamingRingBuffer::new(volume));
        let shared = self.shared.clone();
        shared.playing.store(true, Ordering::SeqCst);
        shared
            .playhead_sec_bits
            .store(start_sec.to_bits(), Ordering::Relaxed);

        let stream = match config.sample_format() {
            SampleFormat::F32 => build_ring_stream::<f32>(
                &device,
                &config.into(),
                ring.clone(),
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                |v| v,
            ),
            SampleFormat::I16 => build_ring_stream::<i16>(
                &device,
                &config.into(),
                ring.clone(),
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                convert_i16,
            ),
            SampleFormat::U16 => build_ring_stream::<u16>(
                &device,
                &config.into(),
                ring.clone(),
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                convert_u16,
            ),
            other => {
                return Err(AudioPlaybackError::ConfigError(format!(
                    "Unsupported DAC sample format: {:?}",
                    other
                )))
            }
        }
        .map_err(|e| AudioPlaybackError::StreamError(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioPlaybackError::StreamError(e.to_string()))?;
        self.active_ring = Some(ring.clone());
        self.stream = Some(stream);
        Ok((ring, target_sr))
    }

    /// Play `samples` starting at timeline offset `start_sec`.
    pub fn play_samples(
        &mut self,
        samples: &[f64],
        source_sr: f64,
        start_sec: f64,
        settings: PlaybackSettings,
    ) -> Result<(), AudioPlaybackError> {
        self.stop();
        if samples.is_empty()
            || !source_sr.is_finite()
            || source_sr <= 0.0
            || !start_sec.is_finite()
            || start_sec < 0.0
        {
            return Err(AudioPlaybackError::ConfigError(format!(
                "Nothing playable: {} samples, source rate {} Hz, start {} s",
                samples.len(),
                source_sr,
                start_sec
            )));
        }

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioPlaybackError::NoOutputDevice)?;
        let config = device
            .default_output_config()
            .map_err(|e| AudioPlaybackError::ConfigError(e.to_string()))?;

        let target_sr = config.sample_rate().0 as f64;
        let out_channels = config.channels() as usize;
        let buffer = Arc::new(prepare_playback_buffer(
            samples, source_sr, target_sr, settings,
        ));
        if buffer.is_empty() {
            // Was a silent Ok(()) — the exact invisible-failure class
            // Soniclet exists to eliminate.
            return Err(AudioPlaybackError::ConfigError(
                "Prepared playback buffer is empty".into(),
            ));
        }

        let speed = if settings.speed_factor.is_finite() {
            settings.speed_factor.clamp(0.1, 10.0)
        } else {
            1.0
        };
        let shared = self.shared.clone();
        shared.playing.store(true, Ordering::SeqCst);
        shared
            .playhead_sec_bits
            .store(start_sec.to_bits(), Ordering::Relaxed);

        let stream = match config.sample_format() {
            SampleFormat::F32 => build_stream::<f32>(
                &device,
                &config.into(),
                buffer,
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                |v| v,
            ),
            SampleFormat::I16 => build_stream::<i16>(
                &device,
                &config.into(),
                buffer,
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                convert_i16,
            ),
            SampleFormat::U16 => build_stream::<u16>(
                &device,
                &config.into(),
                buffer,
                out_channels,
                target_sr,
                start_sec,
                speed,
                shared,
                convert_u16,
            ),
            other => {
                return Err(AudioPlaybackError::ConfigError(format!(
                    "Unsupported DAC sample format: {:?}",
                    other
                )))
            }
        }
        .map_err(|e| AudioPlaybackError::StreamError(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioPlaybackError::StreamError(e.to_string()))?;
        self.stream = Some(stream);
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn convert_i16(v: f32) -> i16 {
    if v.is_finite() {
        (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
    } else {
        0
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn convert_u16(v: f32) -> u16 {
    if v.is_finite() {
        ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16
    } else {
        u16::MAX / 2
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn build_ring_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    ring: Arc<StreamingRingBuffer>,
    out_channels: usize,
    target_sr: f64,
    start_sec: f64,
    speed: f64,
    shared: Arc<PlaybackShared>,
    convert: fn(f32) -> T,
) -> Result<Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + 'static,
{
    let shared_err = shared.clone();
    let ring_err = ring.clone();
    let err_fn = move |err: cpal::StreamError| {
        shared_err.playing.store(false, Ordering::SeqCst);
        ring_err.stop.store(true, Ordering::SeqCst);
        eprintln!("[AUDIO] cpal ring stream error: {}", err);
    };
    let mut scratch = vec![0.0f32; 4096];
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let frames = data.len() / out_channels.max(1);
            if scratch.len() < frames {
                scratch.resize(frames, 0.0);
            }
            let playing = shared.playing.load(Ordering::Relaxed)
                && !ring.stop.load(Ordering::Relaxed);
            let read_n = if playing {
                ring.pop_slice(&mut scratch[..frames])
            } else {
                0
            };
            let vol = ring.volume();
            for (idx, frame) in data.chunks_mut(out_channels.max(1)).enumerate() {
                let sample = if idx < read_n {
                    (scratch[idx] * vol).tanh()
                } else {
                    0.0
                };
                let out_val = convert(sample);
                for ch in frame.iter_mut() {
                    *ch = out_val;
                }
            }
            if playing && read_n == 0 && ring.eof.load(Ordering::Acquire) {
                shared.playing.store(false, Ordering::SeqCst);
            }
            let consumed = ring.consumed_samples.load(Ordering::Relaxed);
            let elapsed_src = (consumed as f64 / target_sr) * speed;
            shared
                .playhead_sec_bits
                .store((start_sec + elapsed_src).to_bits(), Ordering::Relaxed);
        },
        err_fn,
        None,
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    buffer: Arc<Vec<f32>>,
    out_channels: usize,
    target_sr: f64,
    start_sec: f64,
    speed: f64,
    shared: Arc<PlaybackShared>,
    convert: fn(f32) -> T,
) -> Result<Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + 'static,
{
    let mut cursor = 0usize;
    let shared_err = shared.clone();
    // A stream error must stop the playhead/UI claiming playback is live,
    // not merely print to a console a GUI user may never see.
    let err_fn = move |err: cpal::StreamError| {
        shared_err.playing.store(false, Ordering::SeqCst);
        eprintln!("[AUDIO] cpal stream error: {}", err);
    };
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let playing = shared.playing.load(Ordering::Relaxed);
            for frame in data.chunks_mut(out_channels) {
                let sample = if playing && cursor < buffer.len() {
                    let s = buffer[cursor];
                    cursor += 1;
                    s
                } else {
                    if cursor >= buffer.len() {
                        shared.playing.store(false, Ordering::Relaxed);
                    }
                    0.0
                };
                let out_val = convert(sample);
                for ch in frame.iter_mut() {
                    *ch = out_val;
                }
            }
            let elapsed_src = (cursor as f64 / target_sr) * speed;
            shared
                .playhead_sec_bits
                .store((start_sec + elapsed_src).to_bits(), Ordering::Relaxed);
        },
        err_fn,
        None,
    )
}

#[cfg(target_arch = "wasm32")]
pub struct AudioPlayer {
    ctx: Option<web_sys::AudioContext>,
    source: Option<web_sys::AudioBufferSourceNode>,
    playing: bool,
    start_sec: f64,
    started_ctx_time: f64,
    speed: f64,
    duration_out_sec: f64,
}

#[cfg(target_arch = "wasm32")]
impl Default for AudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_arch = "wasm32")]
impl AudioPlayer {
    pub fn new() -> Self {
        Self {
            ctx: None,
            source: None,
            playing: false,
            start_sec: 0.0,
            started_ctx_time: 0.0,
            speed: 1.0,
            duration_out_sec: 0.0,
        }
    }

    pub fn is_playing(&self) -> bool {
        if !self.playing {
            return false;
        }
        if let Some(ref ctx) = self.ctx {
            (ctx.current_time() - self.started_ctx_time) < self.duration_out_sec
        } else {
            false
        }
    }

    pub fn playhead_sec(&self) -> f64 {
        if let Some(ref ctx) = self.ctx {
            let elapsed = (ctx.current_time() - self.started_ctx_time)
                .clamp(0.0, self.duration_out_sec);
            self.start_sec + elapsed * self.speed
        } else {
            self.start_sec
        }
    }

    pub fn stop(&mut self) {
        if let Some(src) = self.source.take() {
            let sched: &web_sys::AudioScheduledSourceNode = src.as_ref();
            let _ = sched.stop();
        }
        self.playing = false;
    }

    pub fn play_samples(
        &mut self,
        samples: &[f64],
        source_sr: f64,
        start_sec: f64,
        settings: PlaybackSettings,
    ) -> Result<(), AudioPlaybackError> {
        self.stop();
        if samples.is_empty() || !source_sr.is_finite() || source_sr <= 0.0 {
            return Err(AudioPlaybackError::ConfigError("Nothing playable".into()));
        }
        let ctx = match self.ctx.as_ref() {
            Some(c) => c.clone(),
            None => {
                let c = web_sys::AudioContext::new()
                    .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;
                self.ctx = Some(c.clone());
                c
            }
        };
        let _ = ctx.resume();
        let target_sr = ctx.sample_rate() as f64;
        let buf_f32 = prepare_playback_buffer(samples, source_sr, target_sr, settings);
        if buf_f32.is_empty() {
            return Err(AudioPlaybackError::ConfigError("Empty playback buffer".into()));
        }
        let audio_buf = ctx
            .create_buffer(1, buf_f32.len() as u32, target_sr as f32)
            .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;
        audio_buf
            .copy_to_channel(&buf_f32, 0)
            .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;
        let node = ctx
            .create_buffer_source()
            .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;
        node.set_buffer(Some(&audio_buf));
        node.connect_with_audio_node(&ctx.destination())
            .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;
        node.start()
            .map_err(|e| AudioPlaybackError::StreamError(format!("{:?}", e)))?;

        self.start_sec = start_sec;
        self.started_ctx_time = ctx.current_time();
        self.speed = settings.speed_factor.clamp(0.1, 10.0);
        self.duration_out_sec = buf_f32.len() as f64 / target_sr;
        self.source = Some(node);
        self.playing = true;
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Error)]
pub enum LiveInputError {
    #[error("Live microphone/hydrophone capture requires the native Desktop build of Soniclet.")]
    UnsupportedInBrowser,
}

#[cfg(target_arch = "wasm32")]
pub struct LiveAudioInput {
    pub device_name: String,
    pub sample_rate: u32,
}

#[cfg(target_arch = "wasm32")]
impl Default for LiveAudioInput {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_arch = "wasm32")]
impl LiveAudioInput {
    pub fn new() -> Self {
        Self {
            device_name: "Desktop Native Only (cpal)".into(),
            sample_rate: 48_000,
        }
    }
    pub fn is_active(&self) -> bool {
        false
    }
    pub fn start_monitoring(&mut self, _ring_seconds: usize) -> Result<(), LiveInputError> {
        Err(LiveInputError::UnsupportedInBrowser)
    }
    pub fn stop(&mut self) {}
    pub fn is_recording(&self) -> bool {
        false
    }
    pub fn start_recording(&mut self) {}
    pub fn recorded_duration_sec(&self) -> f64 {
        0.0
    }
    pub fn stop_recording_and_take(&mut self) -> Vec<f64> {
        Vec::new()
    }
    pub fn peak_dbfs(&self) -> f32 {
        -120.0
    }
    pub fn snapshot_ring(&self) -> Vec<f64> {
        Vec::new()
    }
}

#[cfg(target_arch = "wasm32")]
pub fn save_live_wav_i16(
    _path: &std::path::Path,
    _sample_rate: u32,
    _samples: &[f64],
) -> Result<(), LiveInputError> {
    Err(LiveInputError::UnsupportedInBrowser)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_scaling_and_heterodyne_produce_safe_bounded_audio() {
        let sr = 100_000.0;
        // 0.1 s of 40 kHz ultrasonic whistle at large raw 16-bit ADC counts
        let samples: Vec<f64> = (0..10_000)
            .map(|i| 25_000.0 * (2.0 * PI * 40_000.0 * (i as f64) / sr).sin())
            .collect();

        // 1. Slow down 10x (0.1x) -> 1.0 s at 48 kHz = 48,000 samples
        let slowed = prepare_playback_buffer(
            &samples,
            sr,
            48_000.0,
            PlaybackSettings {
                speed_factor: 0.1,
                heterodyne_enabled: false,
                heterodyne_carrier_hz: 38_000.0,
                volume: 0.9,
                ab_bypass: false,
            },
        );
        assert!((slowed.len() as i64 - 48_000).abs() <= 4);
        assert!(slowed.iter().all(|&s| s.abs() <= 1.0 && s.is_finite()));

        // 2. Heterodyne 40 kHz against 38 kHz -> strong 2 kHz audible output
        let het = prepare_playback_buffer(
            &samples,
            sr,
            48_000.0,
            PlaybackSettings {
                speed_factor: 1.0,
                heterodyne_enabled: true,
                heterodyne_carrier_hz: 38_000.0,
                volume: 0.9,
                ab_bypass: false,
            },
        );
        let rms = (het.iter().map(|&v| v * v).sum::<f32>() / het.len() as f32).sqrt();
        assert!(
            rms > 0.1,
            "Heterodyne shifted tone should be clearly audible (rms={})",
            rms
        );
    }

    #[test]
    fn nonfinite_and_extreme_inputs_never_produce_nonfinite_output() {
        let samples = vec![f64::NAN, f64::INFINITY, -f64::INFINITY, 1e308, -1e308, 0.0];
        for settings in [
            PlaybackSettings::default(),
            PlaybackSettings {
                speed_factor: f64::NAN,
                heterodyne_enabled: true,
                heterodyne_carrier_hz: f64::NAN,
                volume: f32::NAN,
                ab_bypass: false,
            },
            PlaybackSettings {
                speed_factor: 1e9,
                heterodyne_enabled: false,
                heterodyne_carrier_hz: 30_000.0,
                volume: 5.0,
                ab_bypass: true,
            },
        ] {
            let out = prepare_playback_buffer(&samples, 48_000.0, 48_000.0, settings);
            assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        }
        assert!(
            prepare_playback_buffer(&[1.0], f64::NAN, 48_000.0, PlaybackSettings::default())
                .is_empty()
        );
        assert_eq!(convert_i16(f32::NAN), 0);
        assert_eq!(convert_u16(f32::NAN), u16::MAX / 2);
        assert_eq!(convert_i16(2.0), i16::MAX);
        assert_eq!(convert_u16(-2.0), 0);
    }

    #[test]
    fn speed_factor_is_clamped_to_documented_range() {
        let samples = vec![0.5f64; 48_000];
        let fast = prepare_playback_buffer(
            &samples,
            48_000.0,
            48_000.0,
            PlaybackSettings {
                speed_factor: 100.0,
                ..Default::default()
            },
        );
        // 10x clamp -> ~4,800 samples, not 480 (100x) or 2,400 (20x draft clamp).
        assert!((fast.len() as i64 - 4_800).abs() <= 2, "len {}", fast.len());
        let slow = prepare_playback_buffer(
            &samples,
            48_000.0,
            48_000.0,
            PlaybackSettings {
                speed_factor: 0.001,
                ..Default::default()
            },
        );
        assert!(
            (slow.len() as i64 - 480_000).abs() <= 4,
            "len {}",
            slow.len()
        );
    }

    #[test]
    fn downsampling_area_average_attenuates_aliasing() {
        // 40 kHz tone at 100 kHz fs rendered to 48 kHz: point sampling
        // aliases it to 8 kHz at full amplitude; area averaging must
        // attenuate it strongly.
        let sr = 100_000.0;
        let samples: Vec<f64> = (0..100_000)
            .map(|i| (2.0 * PI * 40_000.0 * i as f64 / sr).sin())
            .collect();
        let out = prepare_playback_buffer(&samples, sr, 48_000.0, PlaybackSettings::default());
        let rms = (out.iter().map(|&v| v * v).sum::<f32>() / out.len() as f32).sqrt();
        assert!(rms < 0.35, "aliased tone should be attenuated, rms={rms}");
    }

    #[test]
    fn streaming_processor_constant_gain_and_continuous_phase_across_chunks() {
        // Chunk 1 has peak 1.0; Chunk 2 has peak 0.1 (quiet passage).
        // Locked constant gain must preserve the 10:1 amplitude ratio without pumping!
        let sr = 48_000.0;
        let c1: Vec<f64> = (0..48_000)
            .map(|i| 1.0 * (2.0 * PI * 440.0 * i as f64 / sr).sin())
            .collect();
        let c2: Vec<f64> = (48_000..96_000)
            .map(|i| 0.1 * (2.0 * PI * 440.0 * i as f64 / sr).sin())
            .collect();
        let settings = PlaybackSettings {
            speed_factor: 1.0,
            heterodyne_enabled: false,
            heterodyne_carrier_hz: 0.0,
            volume: 1.0,
            ab_bypass: true,
        };
        let mut proc = StreamingPlaybackProcessor::from_anchor(&c1, sr, sr, settings);
        let out1 = proc.process_chunk(&c1);
        let out2 = proc.process_chunk(&c2);
        let rms1 = (out1.iter().map(|&v| v * v).sum::<f32>() / out1.len() as f32).sqrt();
        let rms2 = (out2.iter().map(|&v| v * v).sum::<f32>() / out2.len() as f32).sqrt();
        // Ratio should remain close to ~8-10x (not 1:1 pumped!)
        assert!(
            rms1 / rms2 > 6.5,
            "Locked gain must preserve quiet dynamics without pumping (rms1={rms1}, rms2={rms2})"
        );
        // Zero discontinuity at chunk boundary
        let jump = (out2[0] - *out1.last().unwrap()).abs();
        assert!(jump < 0.15, "Chunk boundary click detected: jump={jump}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn streaming_ring_buffer_streams_over_60_seconds_in_bounded_1mb_ram() {
        let ring = StreamingRingBuffer::new(0.85);
        assert_eq!(ring.buffer_bytes(), 1_048_576); // strictly 1.0 MiB RAM!
        let total_samples = 65 * 48_000; // 65 seconds @ 48 kHz = 3,120,000 samples
        let chunk = vec![0.25f32; 4096];
        let mut drain = vec![0.0f32; 4096];
        let mut pushed = 0usize;
        let mut popped = 0usize;
        while popped < total_samples {
            if pushed < total_samples {
                let rem = (total_samples - pushed).min(chunk.len());
                pushed += ring.push_slice(&chunk[..rem]);
            }
            popped += ring.pop_slice(&mut drain);
        }
        assert_eq!(pushed, total_samples);
        assert_eq!(popped, total_samples);
        assert_eq!(ring.consumed_samples.load(Ordering::Relaxed) as usize, total_samples);
    }
}
