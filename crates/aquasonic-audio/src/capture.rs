use byteorder::{LittleEndian, WriteBytesExt};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LiveInputError {
    #[error("No default audio input device (microphone/hydrophone interface) found")]
    NoInputDevice,
    #[error("Failed to query audio input config: {0}")]
    ConfigError(String),
    #[error("Failed to start live capture stream: {0}")]
    StreamError(String),
    #[error("Failed to save recorded WAV '{0}': {1}")]
    SaveError(String, std::io::Error),
}

struct CaptureShared {
    active: AtomicBool,
    recording: AtomicBool,
    peak_bits: AtomicU32,
    /// Rolling window for real-time live scrolling spectrogram (e.g., last 15 seconds).
    ring: Mutex<VecDeque<f64>>,
    ring_cap: usize,
    /// Optional continuous recording buffer when user hits Record.
    recorded: Mutex<Vec<f64>>,
}

/// Real-time cross-platform live audio input capture (`cpal`) for microphones & USB hydrophone interfaces.
pub struct LiveAudioInput {
    stream: Option<Stream>,
    shared: Arc<CaptureShared>,
    pub sample_rate: u32,
    pub device_name: String,
}

impl Default for LiveAudioInput {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveAudioInput {
    pub fn new() -> Self {
        Self {
            stream: None,
            shared: Arc::new(CaptureShared {
                active: AtomicBool::new(false),
                recording: AtomicBool::new(false),
                peak_bits: AtomicU32::new(0.0f32.to_bits()),
                ring: Mutex::new(VecDeque::new()),
                ring_cap: 48_000 * 15,
                recorded: Mutex::new(Vec::new()),
            }),
            sample_rate: 48_000,
            device_name: "None".into(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.shared.active.load(Ordering::Relaxed)
    }

    pub fn is_recording(&self) -> bool {
        self.shared.recording.load(Ordering::Relaxed)
    }

    pub fn peak_linear(&self) -> f32 {
        f32::from_bits(self.shared.peak_bits.load(Ordering::Relaxed))
    }

    pub fn peak_dbfs(&self) -> f32 {
        20.0 * self.peak_linear().max(1e-6).log10()
    }

    pub fn start_monitoring(&mut self, ring_seconds: usize) -> Result<(), LiveInputError> {
        self.stop();

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or(LiveInputError::NoInputDevice)?;
        self.device_name = device.name().unwrap_or_else(|_| "Default Input".into());

        let config = device
            .default_input_config()
            .map_err(|e| LiveInputError::ConfigError(e.to_string()))?;
        let sr = config.sample_rate().0;
        let channels = config.channels() as usize;
        self.sample_rate = sr;

        let cap = (sr as usize) * ring_seconds.clamp(2, 60);
        let shared = Arc::new(CaptureShared {
            active: AtomicBool::new(true),
            recording: AtomicBool::new(false),
            peak_bits: AtomicU32::new(0.0f32.to_bits()),
            ring: Mutex::new(VecDeque::with_capacity(cap)),
            ring_cap: cap,
            recorded: Mutex::new(Vec::new()),
        });
        self.shared = shared.clone();

        let err_fn = |err| {
            eprintln!("[LIVE_INPUT] cpal capture error: {}", err);
        };

        let stream = match config.sample_format() {
            SampleFormat::F32 => build_input_stream::<f32>(
                &device,
                &config.into(),
                channels,
                shared,
                err_fn,
                |s| s as f64,
            ),
            SampleFormat::I16 => build_input_stream::<i16>(
                &device,
                &config.into(),
                channels,
                shared,
                err_fn,
                |s| (s as f64) / 32768.0,
            ),
            SampleFormat::U16 => build_input_stream::<u16>(
                &device,
                &config.into(),
                channels,
                shared,
                err_fn,
                |s| ((s as f64) / 32768.0) - 1.0,
            ),
            other => {
                return Err(LiveInputError::ConfigError(format!(
                    "Unsupported input sample format: {:?}",
                    other
                )))
            }
        }
        .map_err(|e| LiveInputError::StreamError(e.to_string()))?;

        stream
            .play()
            .map_err(|e| LiveInputError::StreamError(e.to_string()))?;
        self.stream = Some(stream);
        Ok(())
    }

    pub fn stop(&mut self) {
        self.shared.active.store(false, Ordering::SeqCst);
        self.shared.recording.store(false, Ordering::SeqCst);
        self.stream = None;
    }

    pub fn start_recording(&self) {
        if let Ok(mut rec) = self.shared.recorded.lock() {
            rec.clear();
        }
        self.shared.recording.store(true, Ordering::SeqCst);
    }

    pub fn stop_recording_and_take(&self) -> Vec<f64> {
        self.shared.recording.store(false, Ordering::SeqCst);
        self.shared
            .recorded
            .lock()
            .map(|mut r| std::mem::take(&mut *r))
            .unwrap_or_default()
    }

    pub fn recorded_duration_sec(&self) -> f64 {
        let n = self
            .shared
            .recorded
            .lock()
            .map(|r| r.len())
            .unwrap_or(0);
        n as f64 / self.sample_rate.max(1) as f64
    }

    /// Snapshot the latest rolling ring buffer for live 60 FPS spectrogram & detector updates.
    pub fn snapshot_ring(&self) -> Vec<f64> {
        self.shared
            .ring
            .lock()
            .map(|r| r.iter().copied().collect())
            .unwrap_or_default()
    }
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    shared: Arc<CaptureShared>,
    err_fn: fn(cpal::StreamError),
    to_f64: fn(T) -> f64,
) -> Result<Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + 'static,
{
    let ch = channels.max(1);
    device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            if !shared.active.load(Ordering::Relaxed) {
                return;
            }
            let mut local_peak = 0.0f32;
            let mut mono = Vec::with_capacity(data.len() / ch);
            for frame in data.chunks(ch) {
                let s = to_f64(frame[0]);
                local_peak = local_peak.max(s.abs() as f32);
                mono.push(s);
            }
            shared
                .peak_bits
                .store(local_peak.to_bits(), Ordering::Relaxed);

            if let Ok(mut ring) = shared.ring.lock() {
                for &s in &mono {
                    if ring.len() >= shared.ring_cap {
                        ring.pop_front();
                    }
                    ring.push_back(s);
                }
            }
            if shared.recording.load(Ordering::Relaxed) {
                if let Ok(mut rec) = shared.recorded.lock() {
                    rec.extend_from_slice(&mono);
                }
            }
        },
        err_fn,
        None,
    )
}

/// Save live normalized `f64` samples (`[-1, 1]`) as a clean 16-bit PCM WAV file.
pub fn save_live_wav_i16(path: &Path, sample_rate: u32, samples: &[f64]) -> Result<(), LiveInputError> {
    let mut f = File::create(path)
        .map_err(|e| LiveInputError::SaveError(path.display().to_string(), e))?;
    let data_bytes = (samples.len() * 2) as u32;
    let _ = f.write_all(b"RIFF");
    let _ = f.write_u32::<LittleEndian>(36 + data_bytes);
    let _ = f.write_all(b"WAVEfmt ");
    let _ = f.write_u32::<LittleEndian>(16);
    let _ = f.write_u16::<LittleEndian>(1); // PCM
    let _ = f.write_u16::<LittleEndian>(1); // mono
    let _ = f.write_u32::<LittleEndian>(sample_rate);
    let _ = f.write_u32::<LittleEndian>(sample_rate * 2);
    let _ = f.write_u16::<LittleEndian>(2);
    let _ = f.write_u16::<LittleEndian>(16);
    let _ = f.write_all(b"data");
    let _ = f.write_u32::<LittleEndian>(data_bytes);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_i16::<LittleEndian>(q)
            .map_err(|e| LiveInputError::SaveError(path.display().to_string(), e))?;
    }
    Ok(())
}