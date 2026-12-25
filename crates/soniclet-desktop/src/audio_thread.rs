use serde::Serialize;
use soniclet_audio::{
    save_live_wav_i16, AudioPlayer, LiveAudioInput, PlaybackSettings, StreamingPlaybackProcessor,
    StreamingRingBuffer,
};
use soniclet_cache::PagedAudioEngine;
use soniclet_detect::{detect_and_mask_impulses, VetoConfig};
use soniclet_dsp::{
    design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, sosfiltfilt,
    spectral_gate_wiener, DenoiseConfig, FilterBand,
};
use soniclet_io::UniversalAudioSource;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Serialize)]
pub struct LiveFrameSnapshot {
    pub active: bool,
    pub recording: bool,
    pub recorded_sec: f64,
    pub device_name: String,
    pub sample_rate: u32,
    pub peak_dbfs: f32,
    pub samples_tail: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlaybackStateSnapshot {
    pub playing: bool,
    pub playhead_sec: f64,
}

#[derive(Clone)]
pub struct StreamPlayRequest {
    pub source: Arc<UniversalAudioSource>,
    pub channel: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub filter_mode: String,
    pub filter_low_hz: f64,
    pub filter_high_hz: f64,
    pub shrimp_veto: bool,
    pub denoise_enabled: bool,
    pub ab_bypass: bool,
    pub loop_playback: bool,
    pub settings: PlaybackSettings,
}

/// Apply display filter / shrimp-veto / Wiener denoise to a halo-padded audio slice and trim halo.
#[allow(clippy::too_many_arguments)]
pub fn process_halo_playback_slice(
    padded: &[f64],
    trim_left: usize,
    core_len: usize,
    sr: f64,
    filter_mode: &str,
    filter_low_hz: f64,
    filter_high_hz: f64,
    shrimp_veto: bool,
    denoise_enabled: bool,
    ab_bypass: bool,
) -> Vec<f64> {
    if padded.is_empty() || core_len == 0 {
        return Vec::new();
    }
    let end = (trim_left + core_len).min(padded.len());
    if ab_bypass {
        return padded[trim_left.min(end)..end].to_vec();
    }
    let mut work = padded.to_vec();
    let nyq = sr * 0.5;
    let mode = filter_mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "" | "none" | "off") {
        let lo = filter_low_hz.clamp(1.0, (nyq * 0.94).max(2.0));
        let hi = filter_high_hz.clamp(lo + 1.0, (nyq * 0.96).max(lo + 2.0));
        if mode.contains("fir") {
            if let Ok(taps) = design_fir_windowed_sinc(
                FilterBand::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                },
                sr,
                65,
            ) {
                work = filtfilt_fir(&taps, &work);
            }
        } else if let Ok(sos) = design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz: lo,
                high_hz: hi,
            },
            sr,
            4,
        ) {
            work = sosfiltfilt(&sos, &work);
        }
    }
    if shrimp_veto {
        let res = detect_and_mask_impulses(&work, sr, &VetoConfig::default());
        work = res.cleaned_samples;
    }
    if denoise_enabled {
        let cfg = DenoiseConfig {
            oversubtraction: 1.5,
            ..DenoiseConfig::default()
        };
        work = spectral_gate_wiener(&work, sr, &cfg);
    }
    work[trim_left.min(end)..end].to_vec()
}

/// Stream a disk-backed `UniversalAudioSource` chunk-by-chunk (`2.0 s` core + `±0.15 s` overlap halo)
/// with locked constant gain into `ring` until `end_sec` (EOF), `loop_playback`, or `stop_flag`.
pub fn run_disk_streaming_producer(
    req: StreamPlayRequest,
    ring: Arc<StreamingRingBuffer>,
    target_sr: f64,
    stop_flag: Arc<AtomicBool>,
) -> usize {
    let sr = req.source.meta.sample_rate as f64;
    let total_frames = req.source.meta.total_frames;
    if sr <= 0.0 || total_frames == 0 {
        ring.eof.store(true, Ordering::Release);
        return 0;
    }
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&req.source));
    let start_frame = ((req.start_sec.max(0.0) * sr).floor() as u64).min(total_frames);
    let end_frame = ((req.end_sec.max(req.start_sec + 0.05) * sr).ceil() as u64).min(total_frames);
    if end_frame <= start_frame {
        ring.eof.store(true, Ordering::Release);
        return 0;
    }

    let halo_frames = ((0.15 * sr).round() as u64).min(24_000);
    // Lock constant gain ONCE from up to 8.0 s anchor window -> ZERO volume pumping over hours!
    let anchor_frames = ((8.0 * sr).round() as u64)
        .min(end_frame - start_frame)
        .clamp(64, 768_000) as usize;
    let anchor_raw = pager
        .read_cached_window(req.channel, start_frame, anchor_frames)
        .unwrap_or_default();
    let anchor_clean = process_halo_playback_slice(
        &anchor_raw,
        0,
        anchor_raw.len(),
        sr,
        &req.filter_mode,
        req.filter_low_hz,
        req.filter_high_hz,
        req.shrimp_veto,
        req.denoise_enabled,
        req.ab_bypass,
    );
    // Keep ring buffer at unity gain; live volume is applied in real time inside cpal callback!
    let mut unity_settings = req.settings;
    unity_settings.volume = 1.0;
    let mut proc = StreamingPlaybackProcessor::from_anchor(&anchor_clean, sr, target_sr, unity_settings);

    let chunk_frames = ((2.0 * sr).round() as u64).clamp(4096, 240_000);
    let mut total_pushed = 0usize;

    'outer: loop {
        let mut cursor = start_frame;
        while cursor < end_frame {
            if stop_flag.load(Ordering::Acquire) || ring.stop.load(Ordering::Acquire) {
                break 'outer;
            }
            let core_frames = (end_frame - cursor).min(chunk_frames);
            let read_start = cursor.saturating_sub(halo_frames);
            let trim_left = (cursor - read_start) as usize;
            let read_end = (cursor + core_frames + halo_frames).min(total_frames);
            let read_len = (read_end - read_start) as usize;

            let padded = match pager.read_cached_window(req.channel, read_start, read_len) {
                Ok(v) => v,
                Err(_) => break 'outer,
            };
            let clean = process_halo_playback_slice(
                &padded,
                trim_left,
                core_frames as usize,
                sr,
                &req.filter_mode,
                req.filter_low_hz,
                req.filter_high_hz,
                req.shrimp_veto,
                req.denoise_enabled,
                req.ab_bypass,
            );
            let dac_pcm = proc.process_chunk(&clean);
            let mut offset = 0usize;
            while offset < dac_pcm.len() {
                if stop_flag.load(Ordering::Acquire) || ring.stop.load(Ordering::Acquire) {
                    break 'outer;
                }
                let n = ring.push_slice(&dac_pcm[offset..]);
                if n > 0 {
                    offset += n;
                    total_pushed += n;
                } else {
                    thread::sleep(Duration::from_millis(6));
                }
            }
            cursor += core_frames;
        }
        if !req.loop_playback {
            break;
        }
        proc.reset_stream_position();
    }

    ring.eof.store(true, Ordering::Release);
    total_pushed
}

enum AudioCmd {
    PlayStream {
        req: StreamPlayRequest,
        reply: Sender<Result<(), String>>,
    },
    SetVolume {
        volume: f32,
        reply: Sender<()>,
    },
    PlaybackState {
        reply: Sender<PlaybackStateSnapshot>,
    },
    StopPlayback {
        reply: Sender<()>,
    },
    StartLive {
        ring_seconds: usize,
        reply: Sender<Result<String, String>>,
    },
    StopLive {
        reply: Sender<()>,
    },
    StartRecording {
        reply: Sender<Result<(), String>>,
    },
    StopRecordingAndTake {
        reply: Sender<(Vec<f64>, u32)>,
    },
    SaveRecordedWav {
        path: PathBuf,
        samples: Vec<f64>,
        sample_rate: u32,
        reply: Sender<Result<(), String>>,
    },
    PollLive {
        reply: Sender<LiveFrameSnapshot>,
    },
}

/// Safe `Send + Sync` handle to the dedicated `cpal` audio playback & live-capture thread.
pub struct AudioWorker {
    tx: Mutex<Sender<AudioCmd>>,
}

impl AudioWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<AudioCmd>();
        let _ = thread::Builder::new()
            .name("soniclet-cpal-audio".into())
            .spawn(move || {
                let mut player = AudioPlayer::new();
                let mut capture = LiveAudioInput::new();
                let mut producer_stop: Option<Arc<AtomicBool>> = None;

                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        AudioCmd::PlayStream { req, reply } => {
                            if let Some(prev) = producer_stop.take() {
                                prev.store(true, Ordering::SeqCst);
                            }
                            player.stop();
                            match player.start_ring_stream(
                                req.start_sec,
                                req.settings.speed_factor,
                                req.settings.volume,
                            ) {
                                Ok((ring, target_sr)) => {
                                    let stop_flag = Arc::new(AtomicBool::new(false));
                                    producer_stop = Some(stop_flag.clone());
                                    let _ = thread::Builder::new()
                                        .name("soniclet-audio-producer".into())
                                        .spawn(move || {
                                            let _ = run_disk_streaming_producer(
                                                req, ring, target_sr, stop_flag,
                                            );
                                        });
                                    let _ = reply.send(Ok(()));
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(e.to_string()));
                                }
                            }
                        }
                        AudioCmd::SetVolume { volume, reply } => {
                            player.set_live_volume(volume);
                            let _ = reply.send(());
                        }
                        AudioCmd::PlaybackState { reply } => {
                            let _ = reply.send(PlaybackStateSnapshot {
                                playing: player.is_playing(),
                                playhead_sec: player.playhead_sec(),
                            });
                        }
                        AudioCmd::StopPlayback { reply } => {
                            if let Some(prev) = producer_stop.take() {
                                prev.store(true, Ordering::SeqCst);
                            }
                            player.stop();
                            let _ = reply.send(());
                        }
                        AudioCmd::StartLive {
                            ring_seconds,
                            reply,
                        } => {
                            let res = capture
                                .start_monitoring(ring_seconds)
                                .map(|()| {
                                    format!(
                                        "{} ({} Hz)",
                                        capture.device_name, capture.sample_rate
                                    )
                                })
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        AudioCmd::StopLive { reply } => {
                            capture.stop();
                            let _ = reply.send(());
                        }
                        AudioCmd::StartRecording { reply } => {
                            if capture.is_active() {
                                capture.start_recording();
                                let _ = reply.send(Ok(()));
                            } else {
                                let _ = reply.send(Err("Live capture is not active".into()));
                            }
                        }
                        AudioCmd::StopRecordingAndTake { reply } => {
                            let sr = capture.sample_rate.max(48_000);
                            let samples = capture.stop_recording_and_take();
                            let _ = reply.send((samples, sr));
                        }
                        AudioCmd::SaveRecordedWav {
                            path,
                            samples,
                            sample_rate,
                            reply,
                        } => {
                            let res = save_live_wav_i16(&path, sample_rate, &samples)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        AudioCmd::PollLive { reply } => {
                            let active = capture.is_active();
                            let recording = capture.is_recording();
                            let recorded_sec = capture.recorded_duration_sec();
                            let ring = if active {
                                capture.snapshot_ring()
                            } else {
                                Vec::new()
                            };
                            let tail_len = 2048usize;
                            let start = ring.len().saturating_sub(tail_len);
                            let samples_tail: Vec<f32> =
                                ring[start..].iter().map(|&v| v as f32).collect();
                            let _ = reply.send(LiveFrameSnapshot {
                                active,
                                recording,
                                recorded_sec,
                                device_name: capture.device_name.clone(),
                                sample_rate: capture.sample_rate,
                                peak_dbfs: capture.peak_dbfs(),
                                samples_tail,
                            });
                        }
                    }
                }
            });
        Self { tx: Mutex::new(tx) }
    }

    pub fn play_stream(&self, req: StreamPlayRequest) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::PlayStream {
                req,
                reply: reply_tx,
            })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())?
    }

    pub fn set_volume(&self, volume: f32) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::SetVolume {
                volume,
                reply: reply_tx,
            })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn playback_state(&self) -> Result<PlaybackStateSnapshot, String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::PlaybackState { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn stop_playback(&self) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::StopPlayback { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn start_live_capture(&self, ring_seconds: usize) -> Result<String, String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::StartLive {
                ring_seconds,
                reply: reply_tx,
            })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())?
    }

    pub fn stop_live_capture(&self) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::StopLive { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn poll_live_frame(&self) -> Result<LiveFrameSnapshot, String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::PollLive { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn start_live_recording(&self) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::StartRecording { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())?
    }

    pub fn stop_live_recording_and_take(&self) -> Result<(Vec<f64>, u32), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::StopRecordingAndTake { reply: reply_tx })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())
    }

    pub fn save_recorded_wav(
        &self,
        path: PathBuf,
        samples: Vec<f64>,
        sample_rate: u32,
    ) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::SaveRecordedWav {
                path,
                samples,
                sample_rate,
                reply: reply_tx,
            })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use soniclet_core::DiagnosticLog;
    use std::path::Path;

    #[test]
    fn continuous_disk_streaming_streams_65s_in_1mb_ring_with_zero_dropouts() {
        let real_path = Path::new("../../recording/9775.260410180001.wav");
        let fallback = Path::new("../../validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav");
        let path = if real_path.exists() {
            real_path
        } else if fallback.exists() {
            fallback
        } else {
            return;
        };
        let log = DiagnosticLog::new();
        let src = Arc::new(UniversalAudioSource::open(path, &log).expect("open audio"));
        let dur = src.meta.duration_sec.min(65.0);
        let ring = Arc::new(StreamingRingBuffer::new(0.85));
        assert!(ring.buffer_bytes() <= 2 * 1024 * 1024);
        let stop = Arc::new(AtomicBool::new(false));
        let req = StreamPlayRequest {
            source: src,
            channel: 0,
            start_sec: 0.0,
            end_sec: dur,
            filter_mode: "bandpass_fir".into(),
            filter_low_hz: 100.0,
            filter_high_hz: 800.0,
            shrimp_veto: false,
            denoise_enabled: false,
            ab_bypass: false,
            loop_playback: false,
            settings: PlaybackSettings::default(),
        };
        let ring_c = ring.clone();
        let stop_c = stop.clone();
        let handle = thread::spawn(move || run_disk_streaming_producer(req, ring_c, 48_000.0, stop_c));

        let mut drained = 0usize;
        let mut scratch = vec![0.0f32; 4096];
        let mut non_finite = 0usize;
        loop {
            let n = ring.pop_slice(&mut scratch);
            if n > 0 {
                for &s in &scratch[..n] {
                    if !s.is_finite() {
                        non_finite += 1;
                    }
                }
                drained += n;
            } else if ring.eof.load(Ordering::Acquire) {
                break;
            } else {
                thread::sleep(Duration::from_millis(2));
            }
        }
        let pushed = handle.join().expect("producer join");
        assert_eq!(non_finite, 0, "Non-finite sample emitted during streaming!");
        assert_eq!(drained, pushed);
        let expected = (dur * 48_000.0) as usize;
        assert!(
            (drained as i64 - expected as i64).abs() < 4_800,
            "Expected ~{expected} samples for {dur}s continuous stream, got {drained}"
        );
    }
}
