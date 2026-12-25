use crate::sniff::{sniff_bytes, sniff_file, ContainerKind};
use crate::sud_hrp::{inspect_hrp_bytes, inspect_sud_bytes};
use crate::xwav::{parse_wav_or_xwav, parse_xflac_harp, HarpHeader, WavHeader};
use soniclet_core::{
    SonicError, SonicResult, DiagnosticLog, SampleRepresentation, Subsystem, TimeOrigin,
    TimelineSegment, VirtualTimeline,
};
use byteorder::{LittleEndian, ReadBytesExt};
use chrono::{DateTime, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Detailed metadata returned for the Audio File Health Inspector & UI header bar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioMetadata {
    pub path: PathBuf,
    pub container: ContainerKind,
    pub sample_rate: u32,
    pub num_channels: u16,
    pub bits_per_sample: Option<u16>,
    pub total_frames: u64,
    pub duration_sec: f64,
    pub sample_repr: SampleRepresentation,
    pub is_lossy: bool,
    pub time_origin: TimeOrigin,
    pub start_utc: Option<DateTime<Utc>>,
    pub harp: Option<HarpHeader>,
    pub guano: Option<String>,
}

/// Quick health diagnostic report for troubleshooting broken/corrupt recordings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioFileHealth {
    pub file_size_bytes: u64,
    pub clipped_samples_sampled: u64,
    pub has_gaps: bool,
    pub gap_count: usize,
    pub calibration_reliable: bool,
    /// Estimated broadband coastal snapping-shrimp / reef impulse rate (impulses per second).
    #[serde(default)]
    pub coastal_reef_impulse_rate_hz: f64,
    /// Time-domain excess kurtosis in the `2–20 kHz` reef cavitation band (Gaussian = 0, shrimp reef > 5).
    #[serde(default)]
    pub excess_kurtosis_2_20khz: f64,
    /// Estimated coastal reef snapping-shrimp rate in snaps per minute (`impulse_rate_hz * 60.0`).
    #[serde(default)]
    pub snaps_per_min: f64,
    /// Estimated quiet-window vessel/ambient floor (10th-percentile short-window RMS in dB).
    #[serde(default)]
    pub vessel_floor_db: f64,
    /// True when reef impulse density or excess kurtosis warrants enabling the Snapping-Shrimp Veto pre-stage.
    #[serde(default)]
    pub recommended_shrimp_veto: bool,
    pub notes: Vec<String>,
}

enum ReaderBackend {
    /// Zero-copy O(1) 64-bit random-access reader for WAV / RF64 / XWAV.
    DirectPcm { wav: WavHeader },
    /// Pure-Rust Symphonia decoder for FLAC, XFLAC, MP3, OGG, AAC/M4A, ALAC, AIFF, CAF, MKV/WebM.
    Symphonia,
    /// In-memory decoded PCM channels (used on WebAssembly / browser Drag & Drop / lazy-fetched demos).
    MemoryPcm {
        channels: Vec<Vec<f64>>,
        byte_len: u64,
    },
}

/// Universal, filename-agnostic, paged audio reader supporting any audio file.
pub struct UniversalAudioSource {
    pub meta: AudioMetadata,
    pub timeline: VirtualTimeline,
    backend: ReaderBackend,
}

impl UniversalAudioSource {
    /// Open ANY audio file (any format, any filename) with structured Console diagnostics.
    pub fn open(path: &Path, log: &DiagnosticLog) -> SonicResult<Self> {
        let container = sniff_file(path)?;
        if matches!(container, ContainerKind::Ltsa | ContainerKind::Ltsa64) {
            return Err(SonicError::UnsupportedFormat {
                path: path.to_path_buf(),
                detail: format!(
                    "File is a binary {} file (even if renamed with an audio extension); open it with LtsaFile::read instead.",
                    container.display_name()
                ),
            });
        }
        if matches!(container, ContainerKind::SoundTrapSud | ContainerKind::RawHrp) {
            let bytes = std::fs::read(path).map_err(|source| SonicError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            return Self::open_sud_or_hrp(path, container, &bytes, log);
        }

        // Fast native path for WAV, RF64 (>4 GB), and Scripps XWAV
        if matches!(
            container,
            ContainerKind::Wav | ContainerKind::Rf64 | ContainerKind::Xwav
        ) {
            let xwav = parse_wav_or_xwav(path, log)?;
            let sample_repr = if xwav.wav.is_float() {
                SampleRepresentation::NormalizedFullScale
            } else {
                SampleRepresentation::RawAdcCounts {
                    bits_per_sample: xwav.wav.bits_per_sample,
                }
            };

            let (time_origin, start_utc, segments) =
                build_wav_timeline(path, &xwav.wav, &xwav.harp);
            let timeline = VirtualTimeline::from_segments(segments, time_origin, 0.05);

            let meta = AudioMetadata {
                path: path.to_path_buf(),
                container,
                sample_rate: xwav.wav.sample_rate,
                num_channels: xwav.wav.num_channels,
                bits_per_sample: Some(xwav.wav.bits_per_sample),
                total_frames: xwav.wav.total_frames,
                duration_sec: xwav.wav.total_frames as f64 / xwav.wav.sample_rate as f64,
                sample_repr,
                is_lossy: false,
                time_origin,
                start_utc,
                harp: xwav.harp,
                guano: xwav.guano,
            };

            log.info(
                Subsystem::Io,
                format!(
                    "Opened {} '{}' ({} Hz, {} ch, {} frames, time: {:?})",
                    container.display_name(),
                    path.display(),
                    meta.sample_rate,
                    meta.num_channels,
                    meta.total_frames,
                    meta.time_origin
                ),
            );

            return Ok(Self {
                meta,
                timeline,
                backend: ReaderBackend::DirectPcm { wav: xwav.wav },
            });
        }

        // Universal Symphonia path: FLAC, XFLAC, MP3, OGG, AAC/M4A, ALAC, AIFF, CAF, MKV/WebM
        let harp = if container == ContainerKind::Xflac {
            parse_xflac_harp(path)?
        } else {
            None
        };

        let file = File::open(path).map_err(|source| SonicError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let hint = Hint::new(); // Intentionally empty: probe strictly by content bytes!
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| SonicError::UnsupportedFormat {
                path: path.to_path_buf(),
                detail: format!(
                    "Symphonia probe failed ({}): {}",
                    container.display_name(),
                    e
                ),
            })?;

        let track = probed
            .format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| SonicError::UnsupportedFormat {
                path: path.to_path_buf(),
                detail: "Container contains no decodable audio tracks".into(),
            })?;

        let sample_rate =
            track
                .codec_params
                .sample_rate
                .ok_or_else(|| SonicError::DecodeFailure {
                    path: path.to_path_buf(),
                    detail: "Audio stream did not report a sample rate".into(),
                })?;
        let num_channels = track
            .codec_params
            .channels
            .map(|c| c.count() as u16)
            .unwrap_or(1);
        let bits_per_sample = track.codec_params.bits_per_sample.map(|b| b as u16);
        let total_frames = track.codec_params.n_frames.unwrap_or(0);
        let is_lossy = container.is_lossy();

        if is_lossy {
            log.warn(
                Subsystem::Io,
                Some(path.to_path_buf()),
                None,
                format!(
                    "Lossy codec detected ({}): spectral levels are relative dB re FS²/Hz only.",
                    container.display_name()
                ),
                Some(
                    "Use uncompressed WAV/XWAV/FLAC for absolute ISO 18405 SPL publications."
                        .into(),
                ),
            );
        }

        let sample_repr = match (is_lossy, bits_per_sample) {
            (false, Some(bits)) if bits <= 32 => SampleRepresentation::RawAdcCounts {
                bits_per_sample: bits,
            },
            _ => SampleRepresentation::NormalizedFullScale,
        };

        let (time_origin, start_utc) = resolve_timestamp(path, &harp);
        // XFLAC keeps its HARP raw-file directory: build the same
        // gap-aware segment timeline as the XWAV path instead of one
        // flat segment, so duty-cycle gaps survive decompression.
        let segments = match &harp {
            Some(h) if !h.raw_files.is_empty() => {
                let frame_bytes =
                    (num_channels as u64) * (bits_per_sample.unwrap_or(16) as u64).div_ceil(8);
                let mut frame_cursor = 0u64;
                h.raw_files
                    .iter()
                    .enumerate()
                    .map(|(idx, rf)| {
                        let n_frames = (rf.byte_length as u64) / frame_bytes.max(1);
                        let seg = TimelineSegment {
                            file_path: path.to_path_buf(),
                            raw_file_index: idx,
                            source_start_frame: frame_cursor,
                            frame_count: n_frames,
                            sample_rate: if rf.sample_rate > 0 {
                                rf.sample_rate
                            } else {
                                sample_rate
                            },
                            timeline_start_sec: 0.0,
                            start_utc: rf.start_utc(),
                        };
                        frame_cursor = frame_cursor.saturating_add(n_frames);
                        seg
                    })
                    .collect()
            }
            _ => vec![TimelineSegment {
                file_path: path.to_path_buf(),
                raw_file_index: 0,
                source_start_frame: 0,
                frame_count: total_frames,
                sample_rate,
                timeline_start_sec: 0.0,
                start_utc,
            }],
        };
        let timeline = VirtualTimeline::from_segments(segments, time_origin, 0.05);

        let meta = AudioMetadata {
            path: path.to_path_buf(),
            container,
            sample_rate,
            num_channels,
            bits_per_sample,
            total_frames,
            duration_sec: if total_frames > 0 {
                total_frames as f64 / sample_rate as f64
            } else {
                0.0
            },
            sample_repr,
            is_lossy,
            time_origin,
            start_utc,
            harp,
            guano: None,
        };

        log.info(
            Subsystem::Io,
            format!(
                "Opened {} '{}' via Symphonia ({} Hz, {} ch, {} frames)",
                container.display_name(),
                path.display(),
                meta.sample_rate,
                meta.num_channels,
                meta.total_frames
            ),
        );

        Ok(Self {
            meta,
            timeline,
            backend: ReaderBackend::Symphonia,
        })
    }

    /// Open ANY audio file from in-memory bytes (WAV, XWAV, RF64, FLAC, MP3, OGG, AAC/M4A, AIFF, CAF).
    /// Enables zero-filesystem decoding in WebAssembly (`wasm32`) and browser Drag & Drop / Fetch!
    pub fn from_bytes(name: &str, bytes: Vec<u8>, log: &DiagnosticLog) -> SonicResult<Self> {
        let path = PathBuf::from(name);
        let byte_len = bytes.len() as u64;
        let container = sniff_bytes(&bytes);
        if matches!(container, ContainerKind::Ltsa | ContainerKind::Ltsa64) {
            return Err(SonicError::UnsupportedFormat {
                path,
                detail: format!(
                    "Buffer is a binary {} file; open it with LtsaFile::read instead.",
                    container.display_name()
                ),
            });
        }
        if matches!(container, ContainerKind::SoundTrapSud | ContainerKind::RawHrp) {
            return Self::open_sud_or_hrp(&path, container, &bytes, log);
        }

        let cursor = std::io::Cursor::new(bytes);
        let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
        let hint = Hint::new();
        let mut probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| SonicError::UnsupportedFormat {
                path: path.clone(),
                detail: format!(
                    "Symphonia memory probe failed ({}): {}",
                    container.display_name(),
                    e
                ),
            })?;

        let track = probed
            .format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .ok_or_else(|| SonicError::UnsupportedFormat {
                path: path.clone(),
                detail: "Audio buffer contains no decodable tracks".into(),
            })?;
        let track_id = track.id;
        let codec_params = track.codec_params.clone();
        let sample_rate = codec_params.sample_rate.ok_or_else(|| SonicError::DecodeFailure {
            path: path.clone(),
            detail: "Audio stream did not report a sample rate".into(),
        })?;
        let num_channels = codec_params.channels.map(|c| c.count() as u16).unwrap_or(1);
        let bits_per_sample = codec_params.bits_per_sample.map(|b| b as u16);
        let is_lossy = container.is_lossy();

        if is_lossy {
            log.warn(
                Subsystem::Io,
                Some(path.clone()),
                None,
                format!(
                    "Lossy codec detected ({}): spectral levels are relative dB re FS²/Hz only.",
                    container.display_name()
                ),
                Some("Use uncompressed WAV/XWAV/FLAC for absolute ISO 18405 SPL publications.".into()),
            );
        }

        let sample_repr = match (is_lossy, bits_per_sample) {
            (false, Some(bits)) if bits <= 32 => SampleRepresentation::RawAdcCounts {
                bits_per_sample: bits,
            },
            _ => SampleRepresentation::NormalizedFullScale,
        };
        let scale_factor = match sample_repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1)))
            }
            SampleRepresentation::NormalizedFullScale => 1.0,
        };

        let mut decoder = symphonia::default::get_codecs()
            .make(&codec_params, &DecoderOptions::default())
            .map_err(|e| SonicError::DecodeFailure {
                path: path.clone(),
                detail: format!("Failed to initialize decoder: {}", e),
            })?;

        let mut channels: Vec<Vec<f64>> = vec![Vec::new(); num_channels as usize];
        while let Ok(packet) = probed.format.next_packet() {
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(_) => break,
            };
            let spec = *decoded.spec();
            let pkt_ch = spec.channels.count();
            let mut sbuf = SampleBuffer::<f64>::new(decoded.capacity() as u64, spec);
            sbuf.copy_interleaved_ref(decoded);
            let interleaved = sbuf.samples();
            let pkt_frames = interleaved.len() / pkt_ch.max(1);
            for c in 0..(num_channels as usize).min(pkt_ch) {
                let dst = &mut channels[c];
                dst.reserve(pkt_frames);
                for f in 0..pkt_frames {
                    dst.push(interleaved[f * pkt_ch + c] * scale_factor);
                }
            }
        }

        let total_frames = channels.first().map(|c| c.len() as u64).unwrap_or(0);
        let (time_origin, start_utc) = resolve_timestamp(&path, &None);
        let timeline = VirtualTimeline::from_segments(
            vec![TimelineSegment {
                file_path: path.clone(),
                raw_file_index: 0,
                source_start_frame: 0,
                frame_count: total_frames,
                sample_rate,
                timeline_start_sec: 0.0,
                start_utc,
            }],
            time_origin,
            0.05,
        );
        let meta = AudioMetadata {
            path: path.clone(),
            container,
            sample_rate,
            num_channels,
            bits_per_sample,
            total_frames,
            duration_sec: if total_frames > 0 {
                total_frames as f64 / sample_rate as f64
            } else {
                0.0
            },
            sample_repr,
            is_lossy,
            time_origin,
            start_utc,
            harp: None,
            guano: None,
        };
        log.info(
            Subsystem::Io,
            format!(
                "Loaded {} '{}' in memory ({} Hz, {} ch, {} frames)",
                container.display_name(),
                name,
                meta.sample_rate,
                meta.num_channels,
                meta.total_frames
            ),
        );
        Ok(Self {
            meta,
            timeline,
            backend: ReaderBackend::MemoryPcm { channels, byte_len },
        })
    }

    /// Read a paged slice `[start_frame .. start_frame + frame_count)` for a single channel (`channel` is 0-based).
    /// Returns `f64` samples in the source's native `SampleRepresentation` (raw ADC counts for PCM, normalized for Float/Lossy).
    pub fn read_channel_page(
        &self,
        channel: usize,
        start_frame: u64,
        frame_count: usize,
    ) -> SonicResult<Vec<f64>> {
        if channel >= self.meta.num_channels as usize {
            return Err(SonicError::InvalidDspParam {
                param: "channel".into(),
                reason: format!(
                    "Requested channel {} out of range (file has {} channels)",
                    channel, self.meta.num_channels
                ),
            });
        }
        if frame_count == 0 {
            return Ok(Vec::new());
        }

        match &self.backend {
            ReaderBackend::DirectPcm { wav } => {
                self.read_pcm_page(wav, channel, start_frame, frame_count)
            }
            ReaderBackend::Symphonia => self.read_symphonia_page(channel, start_frame, frame_count),
            ReaderBackend::MemoryPcm { channels, .. } => {
                let ch = &channels[channel];
                let s0 = (start_frame as usize).min(ch.len());
                let s1 = s0.saturating_add(frame_count).min(ch.len());
                Ok(ch[s0..s1].to_vec())
            }
        }
    }

    fn read_pcm_page(
        &self,
        wav: &WavHeader,
        channel: usize,
        start_frame: u64,
        frame_count: usize,
    ) -> SonicResult<Vec<f64>> {
        if start_frame >= wav.total_frames {
            return Ok(Vec::new());
        }
        let to_read = (frame_count as u64).min(wav.total_frames - start_frame) as usize;
        let frame_bytes = wav.block_align as u64;
        let byte_start = wav
            .data_offset
            .checked_add(start_frame.checked_mul(frame_bytes).ok_or_else(|| {
                SonicError::InvalidDspParam {
                    param: "start_frame".into(),
                    reason: "Page offset overflows 64-bit file offsets".into(),
                }
            })?)
            .ok_or_else(|| SonicError::InvalidDspParam {
                param: "start_frame".into(),
                reason: "Page offset overflows 64-bit file offsets".into(),
            })?;

        let file = File::open(&self.meta.path).map_err(|source| SonicError::Io {
            path: self.meta.path.clone(),
            source,
        })?;
        let mut r = BufReader::new(file);
        r.seek(SeekFrom::Start(byte_start))
            .map_err(|source| SonicError::Io {
                path: self.meta.path.clone(),
                source,
            })?;

        let bps = wav.bytes_per_sample();
        let raw_len = to_read
            .checked_mul(wav.block_align as usize)
            .ok_or_else(|| SonicError::InvalidDspParam {
                param: "frame_count".into(),
                reason: "Page size overflows addressable memory".into(),
            })?;
        let mut raw = vec![0u8; raw_len];
        // read_exact: a single read() may legally return a short page.
        r.read_exact(&mut raw).map_err(|source| SonicError::Io {
            path: self.meta.path.clone(),
            source,
        })?;
        let actual_frames = to_read;

        let mut out = Vec::with_capacity(actual_frames);
        for frame_idx in 0..actual_frames {
            let base = frame_idx * (wav.block_align as usize) + channel * bps;
            let sample = match (wav.audio_format, wav.bits_per_sample) {
                (1, 8) => (raw[base] as i16 - 128) as f64,
                (1, 16) => i16::from_le_bytes([raw[base], raw[base + 1]]) as f64,
                (1, 24) => {
                    // Sign-extend 24-bit signed little-endian integer
                    let b0 = raw[base] as i32;
                    let b1 = (raw[base + 1] as i32) << 8;
                    let b2 = ((raw[base + 2] as i8) as i32) << 16;
                    (b0 | b1 | b2) as f64
                }
                (1, 32) => {
                    let mut c = std::io::Cursor::new(&raw[base..base + 4]);
                    c.read_i32::<LittleEndian>().unwrap_or(0) as f64
                }
                (3, 32) => {
                    let mut c = std::io::Cursor::new(&raw[base..base + 4]);
                    c.read_f32::<LittleEndian>().unwrap_or(0.0) as f64
                }
                (3, 64) => {
                    let mut c = std::io::Cursor::new(&raw[base..base + 8]);
                    c.read_f64::<LittleEndian>().unwrap_or(0.0)
                }
                _ => {
                    return Err(SonicError::UnsupportedFormat {
                        path: self.meta.path.clone(),
                        detail: format!(
                            "Unsupported WAV format={} bits={}",
                            wav.audio_format, wav.bits_per_sample
                        ),
                    });
                }
            };
            out.push(sample);
        }

        Ok(out)
    }

    fn read_symphonia_page(
        &self,
        channel: usize,
        start_frame: u64,
        frame_count: usize,
    ) -> SonicResult<Vec<f64>> {
        let file = File::open(&self.meta.path).map_err(|source| SonicError::Io {
            path: self.meta.path.clone(),
            source,
        })?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut probed = symphonia::default::get_probe()
            .format(
                &Hint::new(),
                mss,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map_err(|e| SonicError::DecodeFailure {
                path: self.meta.path.clone(),
                detail: e.to_string(),
            })?;

        let (track_id, codec_params) = {
            let track = probed
                .format
                .tracks()
                .iter()
                .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
                .ok_or_else(|| SonicError::DecodeFailure {
                    path: self.meta.path.clone(),
                    detail: "No decodable audio track".into(),
                })?;
            (track.id, track.codec_params.clone())
        };

        let mut decoder = symphonia::default::get_codecs()
            .make(&codec_params, &DecoderOptions::default())
            .map_err(|e| SonicError::DecodeFailure {
                path: self.meta.path.clone(),
                detail: e.to_string(),
            })?;

        let scale_factor = match self.meta.sample_repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                // Exact IEEE-754 power-of-2 restoration of integer ADC counts
                2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1)))
            }
            SampleRepresentation::NormalizedFullScale => 1.0,
        };

        let mut out = Vec::with_capacity(frame_count);
        let mut current_frame: u64 = 0;
        let end_frame = start_frame.saturating_add(frame_count as u64);

        loop {
            let packet = match probed.format.next_packet() {
                Ok(p) => p,
                Err(SymphoniaError::IoError(ref e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(SonicError::DecodeFailure {
                        path: self.meta.path.clone(),
                        detail: format!("Packet read error at frame {}: {}", current_frame, e),
                    });
                }
            };
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(_)) => continue, // Resilient packet skip
                Err(e) => {
                    return Err(SonicError::DecodeFailure {
                        path: self.meta.path.clone(),
                        detail: e.to_string(),
                    });
                }
            };

            let pkt_frames = decoded.frames() as u64;
            if current_frame + pkt_frames <= start_frame {
                current_frame += pkt_frames;
                continue;
            }

            let pkt_channels = decoded.spec().channels.count();
            let mut sample_buf =
                SampleBuffer::<f64>::new(decoded.capacity() as u64, *decoded.spec());
            sample_buf.copy_interleaved_ref(decoded);
            let interleaved = sample_buf.samples();

            if channel < pkt_channels {
                for i in 0..pkt_frames as usize {
                    let global_frame = current_frame + i as u64;
                    if global_frame >= start_frame && global_frame < end_frame {
                        if let Some(&s) = interleaved.get(i * pkt_channels + channel) {
                            out.push(s * scale_factor);
                        }
                    }
                }
            }
            current_frame += pkt_frames;
            if current_frame >= end_frame {
                break;
            }
        }

        Ok(out)
    }

    /// Run a quick diagnostic health scan for the Soniclet Audio File Health Inspector.
    pub fn inspect_health(&self) -> SonicResult<AudioFileHealth> {
        let file_size_bytes = match &self.backend {
            ReaderBackend::MemoryPcm { byte_len, .. } => *byte_len,
            _ => std::fs::metadata(&self.meta.path)
                .map(|m| m.len())
                .unwrap_or(0),
        };
        let sample_check = self.read_channel_page(0, 0, self.meta.sample_rate as usize * 2)?;
        let clip_thresh = match self.meta.sample_repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1))) * 0.999
            }
            SampleRepresentation::NormalizedFullScale => 0.999,
        };
        let clipped_samples_sampled = sample_check
            .iter()
            .filter(|&&s| s.abs() >= clip_thresh)
            .count() as u64;

        let (
            coastal_reef_impulse_rate_hz,
            snaps_per_min,
            excess_kurtosis_2_20khz,
            vessel_floor_db,
            recommended_shrimp_veto,
        ) = estimate_coastal_health(&sample_check, self.meta.sample_rate as f64);

        let mut notes = Vec::new();
        if self.meta.is_lossy {
            notes.push("Lossy codec: do not cite as calibrated ISO 18405 SPL.".into());
        }
        if clipped_samples_sampled > 0 {
            notes.push(format!(
                "Detected {} clipped samples in first 2 seconds.",
                clipped_samples_sampled
            ));
        }
        if !self.timeline.gaps.is_empty() {
            notes.push(format!(
                "Duty-cycled recording with {} inter-segment gap(s).",
                self.timeline.gaps.len()
            ));
        }
        if excess_kurtosis_2_20khz > 5.0 {
            notes.push(format!(
                "Elevated 2-20 kHz excess kurtosis (kappa = {:.2} > 5.0, {:.0} snaps/min): recommend Median-Welch PSD + Snapping-Shrimp Veto (Versluis et al. 2000).",
                excess_kurtosis_2_20khz, snaps_per_min
            ));
        } else if recommended_shrimp_veto {
            notes.push(format!(
                "High coastal reef impulse rate ({:.1} Hz / {:.0} snaps/min): enable Snapping-Shrimp Veto before contour/click detection.",
                coastal_reef_impulse_rate_hz, snaps_per_min
            ));
        }

        Ok(AudioFileHealth {
            file_size_bytes,
            clipped_samples_sampled,
            has_gaps: !self.timeline.gaps.is_empty(),
            gap_count: self.timeline.gaps.len(),
            calibration_reliable: !self.meta.is_lossy,
            coastal_reef_impulse_rate_hz,
            excess_kurtosis_2_20khz,
            snaps_per_min,
            vessel_floor_db,
            recommended_shrimp_veto,
            notes,
        })
    }

    fn open_sud_or_hrp(
        path: &Path,
        container: ContainerKind,
        bytes: &[u8],
        log: &DiagnosticLog,
    ) -> SonicResult<Self> {
        let (sample_rate, num_channels, bits_per_sample, payload_offset) = match container {
            ContainerKind::SoundTrapSud => {
                let info = inspect_sud_bytes(bytes)?;
                if info.is_x3_compressed {
                    return Err(SonicError::UnsupportedFormat {
                        path: path.to_path_buf(),
                        detail: info.diagnostic_note,
                    });
                }
                let sr = info.sample_rate_hz.ok_or_else(|| SonicError::UnsupportedFormat {
                    path: path.to_path_buf(),
                    detail: "SoundTrap .sud header did not specify a valid sample rate.".into(),
                })?;
                (sr, info.num_channels, info.bits_per_sample, info.payload_offset)
            }
            ContainerKind::RawHrp => {
                let info = inspect_hrp_bytes(bytes)?;
                (
                    info.sample_rate_hz,
                    info.num_channels,
                    info.bits_per_sample,
                    info.data_offset,
                )
            }
            _ => unreachable!(),
        };

        let payload = bytes.get(payload_offset..).unwrap_or(&[]);
        let bps = (bits_per_sample / 8).max(1) as usize;
        let frame_bytes = bps * (num_channels as usize).max(1);
        let n_frames = payload.len() / frame_bytes.max(1);
        let mut channels = vec![Vec::with_capacity(n_frames); num_channels as usize];
        for f in 0..n_frames {
            for (c, ch_buf) in channels.iter_mut().enumerate() {
                let off = f * frame_bytes + c * bps;
                let s = match bits_per_sample {
                    8 => (payload[off] as i16 - 128) as f64,
                    16 => i16::from_le_bytes([payload[off], payload[off + 1]]) as f64,
                    24 => {
                        let b0 = payload[off] as i32;
                        let b1 = (payload[off + 1] as i32) << 8;
                        let b2 = ((payload[off + 2] as i8) as i32) << 16;
                        (b0 | b1 | b2) as f64
                    }
                    32 => i32::from_le_bytes([
                        payload[off],
                        payload[off + 1],
                        payload[off + 2],
                        payload[off + 3],
                    ]) as f64,
                    _ => 0.0,
                };
                ch_buf.push(s);
            }
        }
        let total_frames = n_frames as u64;
        let (time_origin, start_utc) = resolve_timestamp(path, &None);
        let timeline = VirtualTimeline::from_segments(
            vec![TimelineSegment {
                file_path: path.to_path_buf(),
                raw_file_index: 0,
                source_start_frame: 0,
                frame_count: total_frames,
                sample_rate,
                timeline_start_sec: 0.0,
                start_utc,
            }],
            time_origin,
            0.05,
        );
        let meta = AudioMetadata {
            path: path.to_path_buf(),
            container,
            sample_rate,
            num_channels,
            bits_per_sample: Some(bits_per_sample),
            total_frames,
            duration_sec: total_frames as f64 / sample_rate as f64,
            sample_repr: SampleRepresentation::RawAdcCounts { bits_per_sample },
            is_lossy: false,
            time_origin,
            start_utc,
            harp: None,
            guano: None,
        };
        log.info(
            Subsystem::Io,
            format!(
                "Opened uncompressed {} '{}' ({} Hz, {} ch, {} frames)",
                container.display_name(),
                path.display(),
                sample_rate,
                num_channels,
                total_frames
            ),
        );
        Ok(Self {
            meta,
            timeline,
            backend: ReaderBackend::MemoryPcm {
                channels,
                byte_len: bytes.len() as u64,
            },
        })
    }
}

/// Fast coastal soundscape health scan on up to 2 s of samples:
/// returns `(impulse_rate_hz, snaps_per_min, excess_kurtosis_2_20khz, vessel_floor_db, recommended_shrimp_veto)`.
fn estimate_coastal_health(samples: &[f64], sample_rate: f64) -> (f64, f64, f64, f64, bool) {
    if samples.len() < 64 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return (0.0, 0.0, 0.0, -120.0, false);
    }
    let dur_sec = (samples.len() as f64 / sample_rate).max(1e-6);

    // 1. Short-window (~2 ms) high-frequency first-difference energy spikes for reef shrimp snaps
    let win = ((0.002 * sample_rate).round() as usize).clamp(8, 256);
    let mut energies = Vec::with_capacity(samples.len() / win);
    for chunk in samples.chunks_exact(win) {
        let mut e = 0.0_f64;
        for w in chunk.windows(2) {
            let d = w[1] - w[0];
            e += d * d;
        }
        energies.push((e / win as f64).sqrt());
    }
    let impulse_rate_hz = if energies.len() >= 5 {
        let mut sorted = energies.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        let mut abs_dev: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
        abs_dev.sort_by(|a, b| a.total_cmp(b));
        let mad = (abs_dev[abs_dev.len() / 2] * 1.4826).max(1e-12);
        let thresh = med + 6.0 * mad;
        let mut spikes = 0usize;
        let mut in_spike = false;
        for &e in &energies {
            if e > thresh {
                if !in_spike {
                    spikes += 1;
                    in_spike = true;
                }
            } else {
                in_spike = false;
            }
        }
        spikes as f64 / dur_sec
    } else {
        0.0
    };
    let snaps_per_min = impulse_rate_hz * 60.0;

    // 2. Time-domain 2–20 kHz excess kurtosis via 2nd-order Butterworth biquad HP (2 kHz) + LP (min(20 kHz, 0.45*sr))
    let excess_kurtosis_2_20khz = {
        let biquad_pass = |input: &[f64], cutoff_hz: f64, is_hp: bool| -> Vec<f64> {
            let fc = cutoff_hz.clamp(1.0, 0.49 * sample_rate);
            let w0 = 2.0 * std::f64::consts::PI * fc / sample_rate;
            let cos_w0 = w0.cos();
            let alpha = w0.sin() / std::f64::consts::SQRT_2;
            let a0 = 1.0 + alpha;
            let (b0, b1, b2) = if is_hp {
                (
                    ((1.0 + cos_w0) * 0.5) / a0,
                    -(1.0 + cos_w0) / a0,
                    ((1.0 + cos_w0) * 0.5) / a0,
                )
            } else {
                (
                    ((1.0 - cos_w0) * 0.5) / a0,
                    (1.0 - cos_w0) / a0,
                    ((1.0 - cos_w0) * 0.5) / a0,
                )
            };
            let a1 = (-2.0 * cos_w0) / a0;
            let a2 = (1.0 - alpha) / a0;
            let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
            let mut out = Vec::with_capacity(input.len());
            for &x in input {
                let y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                out.push(y);
            }
            out
        };
        let lp_cut = 20_000.0_f64.min(0.45 * sample_rate);
        let bp = if 2_000.0 < 0.42 * sample_rate {
            let hp = biquad_pass(samples, 2_000.0, true);
            if lp_cut > 2_300.0 && lp_cut < 0.48 * sample_rate {
                biquad_pass(&hp, lp_cut, false)
            } else {
                hp
            }
        } else {
            samples.to_vec()
        };
        let n_f = bp.len() as f64;
        let mean = bp.iter().sum::<f64>() / n_f;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for &v in &bp {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        let var = m2 / n_f;
        if var > 1e-30 {
            let k = (m4 / n_f) / (var * var) - 3.0;
            if k.is_finite() { k } else { 0.0 }
        } else {
            0.0
        }
    };

    // 3. 10th-percentile 100 ms RMS window floor (vessel / ambient floor estimate in dB)
    let floor_win = ((0.10 * sample_rate).round() as usize).clamp(32, samples.len());
    let mut rms_dbs = Vec::new();
    for chunk in samples.chunks_exact(floor_win) {
        let mean = chunk.iter().sum::<f64>() / chunk.len() as f64;
        let ms = chunk.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / chunk.len() as f64;
        rms_dbs.push(10.0 * ms.max(1e-30).log10());
    }
    let vessel_floor_db = if !rms_dbs.is_empty() {
        rms_dbs.sort_by(|a, b| a.total_cmp(b));
        rms_dbs[rms_dbs.len() / 10]
    } else {
        -120.0
    };

    let recommended_shrimp_veto = impulse_rate_hz >= 5.0 || excess_kurtosis_2_20khz > 5.0;
    (
        impulse_rate_hz,
        snaps_per_min,
        excess_kurtosis_2_20khz,
        vessel_floor_db,
        recommended_shrimp_veto,
    )
}

fn build_wav_timeline(
    path: &Path,
    wav: &WavHeader,
    harp: &Option<HarpHeader>,
) -> (TimeOrigin, Option<DateTime<Utc>>, Vec<TimelineSegment>) {
    if let Some(h) = harp {
        if !h.raw_files.is_empty() {
            let frame_bytes = wav.block_align as u64;
            let mut segs = Vec::with_capacity(h.raw_files.len());
            let mut frame_cursor = 0u64;
            for (idx, rf) in h.raw_files.iter().enumerate() {
                let n_frames = (rf.byte_length as u64) / frame_bytes.max(1);
                let sr = if rf.sample_rate > 0 {
                    rf.sample_rate
                } else {
                    wav.sample_rate
                };
                segs.push(TimelineSegment {
                    file_path: path.to_path_buf(),
                    raw_file_index: idx,
                    source_start_frame: frame_cursor,
                    frame_count: n_frames,
                    sample_rate: sr,
                    timeline_start_sec: 0.0,
                    start_utc: rf.start_utc(),
                });
                frame_cursor = frame_cursor.saturating_add(n_frames);
            }
            let first_utc = segs.first().and_then(|s| s.start_utc);
            return (TimeOrigin::EmbeddedHeader, first_utc, segs);
        }
    }

    let (origin, start_utc) = resolve_timestamp(path, harp);
    let seg = TimelineSegment {
        file_path: path.to_path_buf(),
        raw_file_index: 0,
        source_start_frame: 0,
        frame_count: wav.total_frames,
        sample_rate: wav.sample_rate,
        timeline_start_sec: 0.0,
        start_utc,
    };
    (origin, start_utc, vec![seg])
}

/// Filename-agnostic timestamp resolution: checks embedded HARP, then optional safe filename scan,
/// falling back cleanly to `RelativeOnly` on ANY arbitrary filename without ever throwing an error.
fn resolve_timestamp(
    path: &Path,
    harp: &Option<HarpHeader>,
) -> (TimeOrigin, Option<DateTime<Utc>>) {
    if let Some(h) = harp {
        if let Some(dt) = h.raw_files.first().and_then(|rf| rf.start_utc()) {
            return (TimeOrigin::EmbeddedHeader, Some(dt));
        }
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if let Some(dt) = try_parse_filename_utc(stem) {
            return (TimeOrigin::FilenameHeuristic, Some(dt));
        }
    }
    (TimeOrigin::RelativeOnly, None)
}

/// Best-effort non-fatal parser for common passive acoustic filename patterns:
/// - 14-digit `YYYYMMDDHHMMSS` (e.g. `20250214_135300` or `20250214135300`)
/// - 12-digit SoundTrap `<serial>.YYMMDDHHMMSS` (e.g. `9775.260410180001` -> `2026-04-10T18:00:01Z`)
fn try_parse_filename_utc(stem: &str) -> Option<DateTime<Utc>> {
    // 1. Check dot/underscore-delimited SoundTrap 12-digit YYMMDDHHMMSS tokens first
    for token in stem.split(['.', '_', '-']) {
        if token.len() == 12 && token.chars().all(|c| c.is_ascii_digit()) {
            let full = format!("20{token}");
            if let Ok(ndt) = NaiveDateTime::parse_from_str(&full, "%Y%m%d%H%M%S") {
                return Some(ndt.and_utc());
            }
        }
    }
    // 2. Fallback: 14-digit YYYYMMDDHHMMSS anywhere in the filename
    let digits: String = stem.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 14 {
        for start in 0..=(digits.len() - 14) {
            let candidate = &digits[start..start + 14];
            if candidate.starts_with("19") || candidate.starts_with("20") {
                if let Ok(ndt) = NaiveDateTime::parse_from_str(candidate, "%Y%m%d%H%M%S") {
                    return Some(ndt.and_utc());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ltsa::{LtsaDirectoryEntry, LtsaFile, LtsaHeader};
    use crate::xwav::{write_xwav_i16, HarpRawFileEntry};

    #[test]
    fn arbitrary_weird_filename_xwav_and_gap_roundtrip() {
        let dir = std::env::temp_dir();
        // Intentionally chaotic filename with spaces, parentheses, symbols, and wrong extension!
        let path = dir.join("my weird recording (final #2)!! .dat");
        let sr = 10_000u32;
        let samples: Vec<i16> = (0..20_000).map(|i| ((i % 200) as i16) * 50).collect();

        let harp = HarpHeader {
            wav_version_number: 1,
            firmware_version: "V2.02".into(),
            instrument_id: "H01".into(),
            site_name: "SOCA".into(),
            experiment_name: "TEST01".into(),
            disk_sequence_number: 1,
            disk_serial_number: "DISK0001".into(),
            longitude_deg: -117.25,
            latitude_deg: 32.86,
            depth_m: 1200,
            drate: Vec::new(),
            raw_files: vec![
                HarpRawFileEntry {
                    year: 26,
                    month: 12,
                    day: 22,
                    hour: 10,
                    minute: 0,
                    second: 0,
                    ticks_ms: 0,
                    byte_loc: 0,
                    byte_length: 20_000, // 10,000 i16 frames = 1.0 s
                    write_length: 20_000,
                    sample_rate: sr,
                    gain: 1,
                    dt: Vec::new(),
                },
                HarpRawFileEntry {
                    year: 26,
                    month: 12,
                    day: 22,
                    hour: 10,
                    minute: 0,
                    second: 5, // 4-second real recording gap!
                    ticks_ms: 0,
                    byte_loc: 0,
                    byte_length: 20_000,
                    write_length: 20_000,
                    sample_rate: sr,
                    gain: 1,
                    dt: Vec::new(),
                },
            ],
        };

        write_xwav_i16(&path, sr, 1, &samples, Some(&harp)).unwrap();

        let log = DiagnosticLog::new();
        let src = UniversalAudioSource::open(&path, &log).unwrap();
        assert_eq!(src.meta.container, ContainerKind::Xwav);
        assert_eq!(src.meta.sample_rate, sr);
        assert_eq!(src.meta.total_frames, 20_000);
        assert_eq!(src.timeline.gaps.len(), 1);
        assert!((src.timeline.gaps[0].duration_sec() - 4.0).abs() < 1e-6);

        let page = src.read_channel_page(0, 100, 50).unwrap();
        assert_eq!(page.len(), 50);
        assert_eq!(page[0], samples[100] as f64);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn triton_ltsa_v4_binary_roundtrip() {
        let path = std::env::temp_dir().join("soniclet_test_roundtrip.ltsa");
        let nfft = 1000u32;
        let nfreq = (nfft / 2 + 1) as usize;
        let nave = 4u32;
        let data: Vec<i8> = (0..(nave as usize * nfreq))
            .map(|i| ((i % 100) as i8) - 20)
            .collect();

        let ltsa = LtsaFile {
            header: LtsaHeader {
                version: 4,
                dir_start_pos: 65,
                data_start_pos: 64 + 104 * 101,
                tave_sec: 5.0,
                dfreq_hz: 100.0,
                sample_rate: 100_000,
                nfft,
                nrftot: 1,
                nxwav: 1,
                channel: 1,
            },
            directory: vec![LtsaDirectoryEntry {
                year: 26,
                month: 12,
                day: 22,
                hour: 12,
                minute: 0,
                second: 0,
                ticks_ms: 0,
                byte_loc: 64 + 104 * 101,
                nave,
                rfile_id: 1,
                filename: "test_deploy.x.wav".into(),
            }],
            data_db_i8: data.clone(),
        };

        ltsa.write_v4(&path).unwrap();
        assert_eq!(sniff_file(&path).unwrap(), ContainerKind::Ltsa);

        // Byte-level check against Triton write_ltsahead.m layout:
        // "LTSA" + ver + "xxx" + dirStartLoc=65 + dataStartLoc, f32 dfreq
        // at offset 20, u32 nrftot at offset 32, directory at offset 64.
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(&raw[0..4], b"LTSA");
        assert_eq!(raw[4], 4);
        assert_eq!(&raw[5..8], b"xxx");
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 65);
        assert_eq!(
            u32::from_le_bytes(raw[12..16].try_into().unwrap()),
            64 + 104 * 101
        );
        assert_eq!(f32::from_le_bytes(raw[20..24].try_into().unwrap()), 100.0);
        assert_eq!(u32::from_le_bytes(raw[32..36].try_into().unwrap()), 1);
        assert_eq!(raw.len(), 64 + 104 * 101 + data.len());

        let loaded = LtsaFile::read(&path).unwrap();
        assert_eq!(loaded.header.version, 4);
        assert_eq!(loaded.header.dfreq_hz, 100.0);
        assert_eq!(loaded.header.nrftot, 1);
        assert_eq!(loaded.directory[0].rfile_id, 1);
        assert_eq!(loaded.directory[0].byte_loc, 64 + 104 * 101);
        assert_eq!(loaded.header.sample_rate, 100_000);
        assert_eq!(loaded.directory.len(), 1);
        assert_eq!(loaded.directory[0].filename, "test_deploy.x.wav");
        assert_eq!(loaded.data_db_i8, data);

        let _ = std::fs::remove_file(&path);
    }
    #[test]
    fn harp_v2_and_ascii_version_roundtrip() {
        // Harp v2 (drate/dt per channel) must not be read as v1.
        let path = std::env::temp_dir().join("soniclet_test_harp_v2.x.wav");
        let harp = HarpHeader {
            wav_version_number: 2,
            firmware_version: "V3.00".into(),
            instrument_id: "H02".into(),
            site_name: "SOCA".into(),
            experiment_name: "TEST02".into(),
            disk_sequence_number: 1,
            disk_serial_number: "DISK0002".into(),
            longitude_deg: -117.25,
            latitude_deg: 32.86,
            depth_m: 900,
            drate: vec![0.5, -0.25],
            raw_files: vec![HarpRawFileEntry {
                year: 26,
                month: 12,
                day: 22,
                hour: 11,
                minute: 0,
                second: 0,
                ticks_ms: 250,
                byte_loc: 0,
                byte_length: 4000,
                write_length: 4000,
                sample_rate: 10_000,
                gain: 1,
                dt: vec![0.0, 0.001],
            }],
        };
        let samples: Vec<i16> = (0..2000).map(|i| (i % 100) as i16).collect();
        write_xwav_i16(&path, 10_000, 2, &samples, Some(&harp)).unwrap();
        let log = DiagnosticLog::new();
        let src = UniversalAudioSource::open(&path, &log).unwrap();
        let loaded = src.meta.harp.expect("harp header");
        assert_eq!(loaded.wav_version_number, 2);
        assert_eq!(loaded.drate, vec![0.5, -0.25]);
        assert_eq!(loaded.raw_files[0].dt, vec![0.0, 0.001]);
        assert_eq!(loaded.raw_files[0].ticks_ms, 250);
        let _ = std::fs::remove_file(&path);

        // ASCII '1' version byte (0x31), as in most archived x.wav files.
        let mut body = vec![0u8; 56 + 32];
        body[0] = b'1';
        body[36..38].copy_from_slice(&1u16.to_le_bytes()); // num_raw_files
        let parsed = crate::xwav::parse_harp_body(&body, Path::new("ascii.x.wav"), 36).unwrap();
        assert_eq!(parsed.wav_version_number, 1);
        assert_eq!(parsed.raw_files.len(), 1);
    }

    #[test]
    fn truncated_and_misnamed_files_error_cleanly() {
        let log = DiagnosticLog::new();
        // LTSA wearing a .wav name: sniffed by bytes, rejected with guidance.
        let ltsa_path = std::env::temp_dir().join("soniclet_test_trap.ltsa.wav");
        std::fs::write(&ltsa_path, b"LTSA\x04xxx").unwrap();
        assert_eq!(sniff_file(&ltsa_path).unwrap(), ContainerKind::Ltsa);
        assert!(UniversalAudioSource::open(&ltsa_path, &log).is_err());
        // Truncated LTSA header: typed error, no panic.
        assert!(LtsaFile::read(&ltsa_path).is_err());
        let _ = std::fs::remove_file(&ltsa_path);

        // RIFF header cut short.
        let wav_path = std::env::temp_dir().join("soniclet_test_truncated.wav");
        std::fs::write(&wav_path, b"RIFF\x24\x00").unwrap();
        assert!(UniversalAudioSource::open(&wav_path, &log).is_err());
        let _ = std::fs::remove_file(&wav_path);

        // Harp chunk declaring more raw files than the chunk holds.
        let mut body = vec![0u8; 56];
        body[0] = 1;
        body[36..38].copy_from_slice(&10u16.to_le_bytes());
        assert!(crate::xwav::parse_harp_body(&body, Path::new("bad.x.wav"), 36).is_err());
    }

    #[test]
    fn ltsa_v3_upstream_layout_reads() {
        // Hand-built v3 file in Triton read_ltsahead.m layout:
        // 64-byte header, one 64-byte directory entry, int8 data.
        let path = std::env::temp_dir().join("soniclet_test_v3.ltsa");
        let nfft = 100u32;
        let nfreq = 51usize;
        let nave = 2u32;
        let data_start = 64 + 64;
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"LTSA");
        buf.push(3);
        buf.extend_from_slice(b"xxx");
        buf.extend_from_slice(&65u32.to_le_bytes());
        buf.extend_from_slice(&(data_start as u32).to_le_bytes());
        buf.extend_from_slice(&5.0f32.to_le_bytes());
        buf.extend_from_slice(&100.0f32.to_le_bytes()); // dfreq is f32
        buf.extend_from_slice(&10_000u32.to_le_bytes());
        buf.extend_from_slice(&nfft.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // nrftot u32 in v3
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.push(1);
        buf.resize(64, 0);
        // Directory entry (64 bytes)
        buf.extend_from_slice(&[26, 12, 22, 12, 0, 0]);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(data_start as u32).to_le_bytes());
        buf.extend_from_slice(&nave.to_le_bytes());
        let mut fname = [0u8; 40];
        fname[..13].copy_from_slice(b"deploy.x.wav\0");
        buf.extend_from_slice(&fname);
        buf.push(7); // rfile_id u8 in v3
        buf.extend_from_slice(&[0u8; 7]);
        assert_eq!(buf.len(), data_start);
        buf.extend((0..nave as usize * nfreq).map(|i| (i % 50) as u8));
        std::fs::write(&path, &buf).unwrap();

        let loaded = LtsaFile::read(&path).unwrap();
        assert_eq!(loaded.header.version, 3);
        assert_eq!(loaded.header.dfreq_hz, 100.0);
        assert_eq!(loaded.directory[0].filename, "deploy.x.wav");
        assert_eq!(loaded.directory[0].rfile_id, 7);
        assert_eq!(loaded.data_db_i8.len(), nave as usize * nfreq);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn xflac_preserved_harp_sniffs_and_parses() {
        // Minimal XFLAC: fLaC + STREAMINFO + APPLICATION "riff" block
        // carrying the harp chunk, as flac --keep-foreign-metadata writes.
        let path = std::env::temp_dir().join("soniclet_test.x.flac");
        let mut harp_body = vec![0u8; 56 + 32];
        harp_body[0] = b'1'; // ASCII version, as archived
        harp_body[36..38].copy_from_slice(&1u16.to_le_bytes());
        harp_body[56..62].copy_from_slice(&[26, 12, 22, 9, 30, 0]);
        let mut app: Vec<u8> = Vec::new();
        app.extend_from_slice(b"riff");
        app.extend_from_slice(b"harp");
        app.extend_from_slice(&(harp_body.len() as u32).to_le_bytes());
        app.extend_from_slice(&harp_body);

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"fLaC");
        buf.push(0x00); // STREAMINFO, not last
        buf.extend_from_slice(&[0, 0, 34]);
        buf.extend_from_slice(&[0u8; 34]);
        buf.push(0x82); // APPLICATION, last metadata block
        let len = app.len();
        buf.extend_from_slice(&[(len >> 16) as u8, (len >> 8) as u8, len as u8]);
        buf.extend_from_slice(&app);
        std::fs::write(&path, &buf).unwrap();

        assert_eq!(sniff_file(&path).unwrap(), ContainerKind::Xflac);
        let harp = crate::xwav::parse_xflac_harp(&path)
            .unwrap()
            .expect("preserved harp");
        assert_eq!(harp.wav_version_number, 1);
        assert_eq!(harp.raw_files.len(), 1);
        assert_eq!(harp.raw_files[0].hour, 9);
        let _ = std::fs::remove_file(&path);
    }
}
