use serde::Serialize;
use soniclet_audio::{AudioPlayer, LiveAudioInput, PlaybackSettings};
use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread;

#[derive(Debug, Clone, Serialize)]
pub struct LiveFrameSnapshot {
    pub active: bool,
    pub device_name: String,
    pub sample_rate: u32,
    pub peak_dbfs: f32,
    pub samples_tail: Vec<f32>,
}

enum AudioCmd {
    Play {
        samples: Vec<f64>,
        source_sr: f64,
        start_sec: f64,
        settings: PlaybackSettings,
        reply: Sender<Result<(), String>>,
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

                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        AudioCmd::Play {
                            samples,
                            source_sr,
                            start_sec,
                            settings,
                            reply,
                        } => {
                            let res = player
                                .play_samples(&samples, source_sr, start_sec, settings)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        AudioCmd::StopPlayback { reply } => {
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
                        AudioCmd::PollLive { reply } => {
                            let active = capture.is_active();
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

    pub fn play(
        &self,
        samples: Vec<f64>,
        source_sr: f64,
        start_sec: f64,
        settings: PlaybackSettings,
    ) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "Audio worker lock poisoned".to_string())?
            .send(AudioCmd::Play {
                samples,
                source_sr,
                start_sec,
                settings,
                reply: reply_tx,
            })
            .map_err(|_| "Audio worker channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "Audio worker dropped reply".to_string())?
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
}
