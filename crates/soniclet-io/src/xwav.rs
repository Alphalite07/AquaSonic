use soniclet_core::{SonicError, SonicResult, DiagnosticLog, Subsystem};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Standard PCM/IEEE-Float WAV format metadata (also supports 64-bit RF64).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WavHeader {
    pub is_rf64: bool,
    /// 1 = PCM integer, 3 = IEEE Float, 65534 = WAVE_FORMAT_EXTENSIBLE
    pub audio_format: u16,
    pub num_channels: u16,
    pub sample_rate: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    /// Exact 64-bit byte offset of the `data` payload start.
    pub data_offset: u64,
    /// Exact 64-bit byte length of the `data` payload.
    pub data_size: u64,
    /// Total frames per channel.
    pub total_frames: u64,
}

impl WavHeader {
    pub fn is_float(&self) -> bool {
        self.audio_format == 3
    }

    pub fn bytes_per_sample(&self) -> usize {
        (self.bits_per_sample as usize).div_ceil(8)
    }

    /// Compute exact 64-bit byte offset for `frame_index` inside the WAV/RF64 file using checked
    /// `u64` arithmetic so files > 4 GiB (e.g. 4.5–50 GB RF64/XWAV) never suffer `u32` truncation.
    pub fn frame_byte_offset(&self, frame_index: u64) -> Option<u64> {
        let frame_bytes = (self.block_align as u64)
            .max((self.num_channels as u64).checked_mul(self.bytes_per_sample() as u64)?);
        let rel = frame_index.checked_mul(frame_bytes)?;
        self.data_offset.checked_add(rel)
    }
}

/// One 32-byte raw-file entry inside a Scripps HARP `harp` subchunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarpRawFileEntry {
    pub year: u8,   // years since 2000
    pub month: u8,  // 1..=12
    pub day: u8,    // 1..=31
    pub hour: u8,   // 0..=23
    pub minute: u8, // 0..=59
    pub second: u8, // 0..=59
    pub ticks_ms: u16,
    pub byte_loc: u32,
    pub byte_length: u32,
    pub write_length: u32,
    pub sample_rate: u32,
    pub gain: u8,
    /// Harp v2 only: per-channel time difference to channel 1 (`dt` in
    /// Triton `rdxwavhd.m`); empty for v0/v1.
    #[serde(default)]
    pub dt: Vec<f32>,
}

impl HarpRawFileEntry {
    /// Convert HARP timestamp to UTC `DateTime<Utc>`.
    pub fn start_utc(&self) -> Option<DateTime<Utc>> {
        let full_year = 2000i32 + self.year as i32;
        let date = NaiveDate::from_ymd_opt(full_year, self.month as u32, self.day as u32)?;
        let naive = date.and_hms_milli_opt(
            self.hour as u32,
            self.minute as u32,
            self.second as u32,
            (self.ticks_ms as u32).min(999),
        )?;
        Some(naive.and_utc())
    }
}

/// Complete Scripps HARP `harp` subchunk (56-byte fixed header + 32 bytes per raw file).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarpHeader {
    pub wav_version_number: u8,
    pub firmware_version: String,
    pub instrument_id: String,
    pub site_name: String,
    pub experiment_name: String,
    pub disk_sequence_number: u8,
    pub disk_serial_number: String,
    pub longitude_deg: f64,
    pub latitude_deg: f64,
    pub depth_m: i16,
    /// Harp v2 only: per-channel sample-rate correction (`drate` in Triton
    /// `rdxwavhd.m`); empty for v0/v1.
    #[serde(default)]
    pub drate: Vec<f32>,
    pub raw_files: Vec<HarpRawFileEntry>,
}

/// Combined WAV/RF64 + optional Scripps HARP metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XwavHeader {
    pub wav: WavHeader,
    pub harp: Option<HarpHeader>,
    /// Optional GUANO bioacoustics metadata text if present in a `guan` chunk.
    pub guano: Option<String>,
}

fn read_ascii_trimmed<R: Read>(r: &mut R, len: usize) -> std::io::Result<String> {
    let mut b = vec![0u8; len];
    r.read_exact(&mut b)?;
    let s = String::from_utf8_lossy(&b);
    Ok(s.trim_matches(|c: char| c == '\0' || c.is_whitespace())
        .to_string())
}

/// Parse a `harp` subchunk payload (starting immediately after the 8-byte `"harp"` + size header).
/// Matches Scripps Triton `rdxwavhd.m` — including accepting ASCII `'1'` (`0x31`) for `WavVersionNumber`.
pub fn parse_harp_body(body: &[u8], path: &Path, offset: u64) -> SonicResult<HarpHeader> {
    parse_harp_body_channels(body, path, offset, None)
}

fn parse_harp_body_channels(
    body: &[u8],
    path: &Path,
    offset: u64,
    num_channels: Option<usize>,
) -> SonicResult<HarpHeader> {
    let header_err = |reason: String| SonicError::HeaderParse {
        path: path.to_path_buf(),
        offset,
        reason,
    };
    if body.len() < 56 {
        return Err(header_err(format!(
            "HARP chunk body too short ({} bytes; expected at least 56 bytes)",
            body.len()
        )));
    }
    let read_err = |e: std::io::Error| header_err(format!("HARP chunk truncated or unreadable: {e}"));
    let mut cur = Cursor::new(body);
    let raw_ver = cur.read_u8().map_err(read_err)?;
    // Triton rdxwavhd.m normalises ASCII '0'..='2' (48..=50) only; some
    // writers stored the version as a character rather than a number.
    let wav_version_number = if (b'0'..=b'2').contains(&raw_ver) {
        raw_ver - b'0'
    } else {
        raw_ver
    };
    if wav_version_number > 2 {
        return Err(header_err(format!(
            "Unsupported HARP header version {} (Triton defines 0, 1 and 2)",
            wav_version_number
        )));
    }

    let firmware_version = read_ascii_trimmed(&mut cur, 10).map_err(read_err)?;
    let instrument_id = read_ascii_trimmed(&mut cur, 4).map_err(read_err)?;
    let site_name = read_ascii_trimmed(&mut cur, 4).map_err(read_err)?;
    let experiment_name = read_ascii_trimmed(&mut cur, 8).map_err(read_err)?;
    let disk_sequence_number = cur.read_u8().map_err(read_err)?;
    let disk_serial_number = read_ascii_trimmed(&mut cur, 8).map_err(read_err)?;
    let num_raw_files = cur.read_u16::<LittleEndian>().map_err(read_err)? as usize;
    let lon_raw = cur.read_i32::<LittleEndian>().map_err(read_err)?;
    let lat_raw = cur.read_i32::<LittleEndian>().map_err(read_err)?;
    let depth_m = cur.read_i16::<LittleEndian>().map_err(read_err)?;

    // Harp v2 inserts one f32 `drate` per channel before the 8 reserved
    // bytes, and one f32 `dt` per channel at the end of each 32-byte
    // raw-file entry (rdxwavhd.m). Reading v2 as v1 would silently shift
    // every raw-file timestamp, so the channel count must be known or
    // unambiguously inferred from the exact chunk size.
    let channels = if wav_version_number == 2 {
        match num_channels.filter(|&c| c > 0) {
            Some(c) => c,
            None => {
                // body = 56 + 4c + num_raw * (32 + 4c)
                let numer = body.len() as i64 - 56 - 32 * num_raw_files as i64;
                let denom = 4 + 4 * num_raw_files as i64;
                if numer <= 0 || numer % denom != 0 {
                    return Err(header_err(
                        "HARP v2 chunk size does not determine a channel count".into(),
                    ));
                }
                (numer / denom) as usize
            }
        }
    } else {
        0
    };
    let chan_bytes = channels
        .checked_mul(4)
        .ok_or_else(|| header_err("HARP channel count overflow".into()))?;
    let entry_len = 32usize
        .checked_add(chan_bytes)
        .ok_or_else(|| header_err("HARP entry size overflow".into()))?;
    let expected_len = 56usize
        .checked_add(chan_bytes)
        .and_then(|v| num_raw_files.checked_mul(entry_len).and_then(|m| v.checked_add(m)))
        .ok_or_else(|| header_err("HARP expected chunk size overflow".into()))?;
    if body.len() < expected_len {
        return Err(header_err(format!(
            "HARP chunk truncated: header declares {} raw files needing {} body bytes, chunk holds {}",
            num_raw_files,
            expected_len,
            body.len()
        )));
    }

    let mut drate = Vec::with_capacity(channels);
    for _ in 0..channels {
        drate.push(cur.read_f32::<LittleEndian>().map_err(read_err)?);
    }
    let mut _reserved = [0u8; 8];
    cur.read_exact(&mut _reserved).map_err(read_err)?;

    let mut raw_files = Vec::with_capacity(num_raw_files);
    for _ in 0..num_raw_files {
        let year = cur.read_u8().map_err(read_err)?;
        let month = cur.read_u8().map_err(read_err)?;
        let day = cur.read_u8().map_err(read_err)?;
        let hour = cur.read_u8().map_err(read_err)?;
        let minute = cur.read_u8().map_err(read_err)?;
        let second = cur.read_u8().map_err(read_err)?;
        let ticks_ms = cur.read_u16::<LittleEndian>().map_err(read_err)?;
        let byte_loc = cur.read_u32::<LittleEndian>().map_err(read_err)?;
        let byte_length = cur.read_u32::<LittleEndian>().map_err(read_err)?;
        let write_length = cur.read_u32::<LittleEndian>().map_err(read_err)?;
        let sample_rate = cur.read_u32::<LittleEndian>().map_err(read_err)?;
        let gain = cur.read_u8().map_err(read_err)?;
        let mut _pad = [0u8; 7];
        cur.read_exact(&mut _pad).map_err(read_err)?;
        let mut dt = Vec::with_capacity(channels);
        for _ in 0..channels {
            dt.push(cur.read_f32::<LittleEndian>().map_err(read_err)?);
        }

        raw_files.push(HarpRawFileEntry {
            year,
            month,
            day,
            hour,
            minute,
            second,
            ticks_ms,
            byte_loc,
            byte_length,
            write_length,
            sample_rate,
            gain,
            dt,
        });
    }

    Ok(HarpHeader {
        wav_version_number,
        firmware_version,
        instrument_id,
        site_name,
        experiment_name,
        disk_sequence_number,
        disk_serial_number,
        longitude_deg: lon_raw as f64 / 100_000.0,
        latitude_deg: lat_raw as f64 / 100_000.0,
        depth_m,
        drate,
        raw_files,
    })
}

/// Extract preserved `harp` subchunk from an XFLAC file (FLAC `APPLICATION` block with ID `"riff"`).
pub fn parse_xflac_harp(path: &Path) -> SonicResult<Option<HarpHeader>> {
    let mut f = File::open(path).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if &magic != b"fLaC" {
        return Ok(None);
    }

    loop {
        let pos = f.stream_position().unwrap_or(0);
        let mut hdr = [0u8; 4];
        if f.read_exact(&mut hdr).is_err() {
            break;
        }
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let len = ((hdr[1] as u64) << 16) | ((hdr[2] as u64) << 8) | (hdr[3] as u64);

        if block_type == 2 && len >= 12 {
            let mut body = vec![0u8; len as usize];
            f.read_exact(&mut body).map_err(|source| SonicError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            // FLAC `--keep-foreign-metadata` stores RIFF chunks prefixed by 4-byte app ID "riff"
            if &body[0..4] == b"riff" && &body[4..8] == b"harp" {
                // body = "riff" + "harp" + u32 chunk size + harp payload
                let declared = u32::from_le_bytes([body[8], body[9], body[10], body[11]]) as usize;
                let end = 12usize.saturating_add(declared).min(body.len());
                if end < 12 + 56 {
                    return Err(SonicError::HeaderParse {
                        path: path.to_path_buf(),
                        offset: pos,
                        reason: "Preserved HARP chunk in XFLAC is truncated".into(),
                    });
                }
                let harp = parse_harp_body(&body[12..end], path, pos + 16)?;
                return Ok(Some(harp));
            }
        } else {
            f.seek(SeekFrom::Current(len as i64))
                .map_err(|source| SonicError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
        }
        if is_last {
            break;
        }
    }
    Ok(None)
}

/// Parse any WAV, RF64 (>4 GB), or Scripps XWAV header cleanly with partial-truncation recovery.
pub fn parse_wav_or_xwav(path: &Path, log: &DiagnosticLog) -> SonicResult<XwavHeader> {
    let mut f = File::open(path).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = f
        .metadata()
        .map_err(|source| SonicError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    parse_wav_or_xwav_from_reader(&mut f, path, file_len, log)
}

/// Reader-generic WAV / RF64 (>4 GB) / XWAV header parser (enables 64-bit >4.5 GB header testing in RAM).
pub fn parse_wav_or_xwav_from_reader<R: Read + Seek>(
    f: &mut R,
    path: &Path,
    file_len: u64,
    log: &DiagnosticLog,
) -> SonicResult<XwavHeader> {
    let mut top = [0u8; 12];
    f.read_exact(&mut top).map_err(|_| SonicError::HeaderParse {
        path: path.to_path_buf(),
        offset: 0,
        reason: "File smaller than 12-byte RIFF/RF64 header".into(),
    })?;

    let is_rf64 = &top[0..4] == b"RF64";
    if (!is_rf64 && &top[0..4] != b"RIFF") || &top[8..12] != b"WAVE" {
        return Err(SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset: 0,
            reason: "Missing RIFF/RF64 + WAVE signature".into(),
        });
    }

    let mut ds64_data_size: Option<u64> = None;
    let mut fmt_parsed: Option<(u16, u16, u32, u32, u16, u16)> = None;
    let mut harp: Option<HarpHeader> = None;
    let mut guano: Option<String> = None;
    let mut data_offset: Option<u64> = None;
    let mut data_size: u64 = 0;

    let mut pos = 12u64;
    while pos + 8 <= file_len {
        f.seek(SeekFrom::Start(pos))
            .map_err(|source| SonicError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut ch_hdr = [0u8; 8];
        if f.read_exact(&mut ch_hdr).is_err() {
            break;
        }
        let chunk_id = &ch_hdr[0..4];
        let chunk_size = u32::from_le_bytes([ch_hdr[4], ch_hdr[5], ch_hdr[6], ch_hdr[7]]) as u64;
        let body_pos = pos + 8;

        if chunk_id != b"data" && body_pos.saturating_add(chunk_size) > file_len {
            return Err(SonicError::HeaderParse {
                path: path.to_path_buf(),
                offset: pos,
                reason: format!(
                    "RIFF chunk '{}' declares {} bytes past end of file",
                    String::from_utf8_lossy(chunk_id),
                    chunk_size
                ),
            });
        }
        match chunk_id {
            b"ds64" if chunk_size >= 24 => {
                let _riff_size64 = f.read_u64::<LittleEndian>().unwrap_or(0);
                let data_size64 = f.read_u64::<LittleEndian>().unwrap_or(0);
                ds64_data_size = Some(data_size64);
            }
            b"fmt " if chunk_size >= 16 => {
                let mut audio_format = f.read_u16::<LittleEndian>().unwrap_or(1);
                let num_channels = f.read_u16::<LittleEndian>().unwrap_or(1);
                let sample_rate = f.read_u32::<LittleEndian>().unwrap_or(0);
                let byte_rate = f.read_u32::<LittleEndian>().unwrap_or(0);
                let block_align = f.read_u16::<LittleEndian>().unwrap_or(0);
                let bits_per_sample = f.read_u16::<LittleEndian>().unwrap_or(16);

                // Resolve WAVE_FORMAT_EXTENSIBLE (0xFFFE) SubFormat GUID (PCM=1, Float=3)
                if audio_format == 0xFFFE && chunk_size >= 40 {
                    let mut ext = [0u8; 24];
                    if f.read_exact(&mut ext).is_ok() {
                        let sub_fmt = u16::from_le_bytes([ext[8], ext[9]]);
                        if sub_fmt == 1 || sub_fmt == 3 {
                            audio_format = sub_fmt;
                        }
                    }
                }
                fmt_parsed = Some((
                    audio_format,
                    num_channels,
                    sample_rate,
                    byte_rate,
                    block_align,
                    bits_per_sample,
                ));
            }
            b"harp" => {
                // A genuine harp chunk is at most ~2 MiB (65,535 entries);
                // cap allocation so a corrupt size cannot force a huge read.
                const MAX_HARP_BODY: u64 = 16 * 1024 * 1024;
                if chunk_size > MAX_HARP_BODY {
                    return Err(SonicError::HeaderParse {
                        path: path.to_path_buf(),
                        offset: pos,
                        reason: format!(
                            "HARP chunk declares {} bytes, above the {}-byte sanity limit",
                            chunk_size, MAX_HARP_BODY
                        ),
                    });
                }
                let safe_len = chunk_size.min(file_len.saturating_sub(body_pos)) as usize;
                let mut body = vec![0u8; safe_len];
                f.read_exact(&mut body).map_err(|source| SonicError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                match parse_harp_body_channels(
                    &body,
                    path,
                    pos,
                    fmt_parsed.map(|fmt| fmt.1 as usize),
                ) {
                    Ok(h) => harp = Some(h),
                    Err(e) => {
                        log.warn(
                            Subsystem::Io,
                            Some(path.to_path_buf()),
                            Some(pos),
                            format!("Corrupted HARP subchunk skipped: {}", e),
                            Some("Opening file as standard WAV without HARP timestamps.".into()),
                        );
                    }
                }
            }
            b"guan" => {
                let safe_len = chunk_size
                    .min(file_len.saturating_sub(body_pos))
                    .min(1_048_576) as usize;
                let mut body = vec![0u8; safe_len];
                if f.read_exact(&mut body).is_ok() {
                    guano = Some(String::from_utf8_lossy(&body).into_owned());
                }
            }
            b"data" => {
                data_offset = Some(body_pos);
                let declared = if chunk_size == 0xFFFF_FFFF {
                    ds64_data_size.unwrap_or_else(|| file_len.saturating_sub(body_pos))
                } else {
                    chunk_size
                };
                let available = file_len.saturating_sub(body_pos);
                if declared > available {
                    log.warn(
                        Subsystem::Io,
                        Some(path.to_path_buf()),
                        Some(pos),
                        format!(
                            "Truncated WAV data chunk: header claims {} bytes, file has {} bytes",
                            declared, available
                        ),
                        Some("Recovered all available complete audio frames cleanly.".into()),
                    );
                    data_size = available;
                } else {
                    data_size = declared;
                }
                // Found data; stop scanning unless seeking trailing metadata
                break;
            }
            _ => {}
        }

        let padded = chunk_size.saturating_add(chunk_size & 1);
        pos = match body_pos.checked_add(padded) {
            Some(next) if next > pos => next,
            _ => break,
        };
    }

    let (audio_format, num_channels, sample_rate, byte_rate, block_align, bits_per_sample) =
        fmt_parsed.ok_or_else(|| SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset: 12,
            reason: "Missing 'fmt ' subchunk in RIFF/WAVE file".into(),
        })?;

    if num_channels == 0 || sample_rate == 0 || bits_per_sample == 0 {
        return Err(SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset: 12,
            reason: format!(
                "Invalid audio geometry: channels={}, sample_rate={}, bits={}",
                num_channels, sample_rate, bits_per_sample
            ),
        });
    }

    let data_offset = data_offset.ok_or_else(|| SonicError::HeaderParse {
        path: path.to_path_buf(),
        offset: pos,
        reason: "Missing 'data' subchunk in RIFF/WAVE file".into(),
    })?;

    let frame_bytes =
        (block_align as u64).max((num_channels as u64) * (bits_per_sample as u64).div_ceil(8));
    if frame_bytes == 0 || frame_bytes > u16::MAX as u64 {
        return Err(SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset: 12,
            reason: format!("Implausible WAV block align ({} bytes/frame)", frame_bytes),
        });
    }
    let total_frames = data_size / frame_bytes;

    Ok(XwavHeader {
        wav: WavHeader {
            is_rf64,
            audio_format,
            num_channels,
            sample_rate,
            byte_rate,
            block_align: frame_bytes as u16,
            bits_per_sample,
            data_offset,
            data_size: total_frames * frame_bytes,
            total_frames,
        },
        harp,
        guano,
    })
}

/// Write a standard 16-bit PCM WAV or Scripps HARP XWAV file (used by exports and round-trip tests).
pub fn write_xwav_i16(
    path: &Path,
    sample_rate: u32,
    num_channels: u16,
    samples_interleaved: &[i16],
    harp: Option<&HarpHeader>,
) -> SonicResult<()> {
    let invalid = |reason: String| SonicError::HeaderParse {
        path: path.to_path_buf(),
        offset: 0,
        reason,
    };
    if num_channels == 0 || sample_rate == 0 {
        return Err(invalid("num_channels and sample_rate must be > 0".into()));
    }
    if !samples_interleaved
        .len()
        .is_multiple_of(num_channels as usize)
    {
        return Err(invalid(
            "interleaved sample count is not a whole number of frames".into(),
        ));
    }
    if let Some(h) = harp {
        if h.raw_files.len() > u16::MAX as usize {
            return Err(invalid(format!(
                "HARP header supports at most 65,535 raw files (got {})",
                h.raw_files.len()
            )));
        }
        if h.wav_version_number > 2 {
            return Err(invalid(format!(
                "Unsupported HARP header version {}",
                h.wav_version_number
            )));
        }
    }
    let channels = num_channels as usize;
    let harp_body_bytes = harp.map(|h| {
        let extra = if h.wav_version_number == 2 {
            4 * channels + h.raw_files.len() * 4 * channels
        } else {
            0
        };
        56 + 32 * h.raw_files.len() + extra
    });
    let data_bytes = samples_interleaved.len() * 2;
    let riff_size = 4usize + 24 + harp_body_bytes.map(|b| 8 + b).unwrap_or(0) + 8 + data_bytes;
    if riff_size > u32::MAX as usize {
        return Err(invalid(format!(
            "XWAV output of {} bytes exceeds the 4 GiB RIFF limit",
            riff_size
        )));
    }

    let mut f = File::create(path).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let io_err = |source: std::io::Error| SonicError::Io {
        path: path.to_path_buf(),
        source,
    };

    f.write_all(b"RIFF").map_err(io_err)?;
    f.write_u32::<LittleEndian>(riff_size as u32)
        .map_err(io_err)?;
    f.write_all(b"WAVE").map_err(io_err)?;

    // fmt chunk
    f.write_all(b"fmt ").map_err(io_err)?;
    f.write_u32::<LittleEndian>(16).map_err(io_err)?;
    f.write_u16::<LittleEndian>(1).map_err(io_err)?; // PCM
    f.write_u16::<LittleEndian>(num_channels).map_err(io_err)?;
    f.write_u32::<LittleEndian>(sample_rate).map_err(io_err)?;
    let block_align = num_channels * 2;
    f.write_u32::<LittleEndian>(sample_rate * block_align as u32)
        .map_err(io_err)?;
    f.write_u16::<LittleEndian>(block_align).map_err(io_err)?;
    f.write_u16::<LittleEndian>(16).map_err(io_err)?;

    // Optional Scripps harp chunk
    if let Some(h) = harp {
        let body_size = harp_body_bytes.unwrap();
        let data_start_byte = 12 + 24 + 8 + body_size + 8;
        f.write_all(b"harp").map_err(io_err)?;
        f.write_u32::<LittleEndian>(body_size as u32)
            .map_err(io_err)?;
        f.write_u8(h.wav_version_number).map_err(io_err)?;
        write_padded_ascii(&mut f, &h.firmware_version, 10).map_err(io_err)?;
        write_padded_ascii(&mut f, &h.instrument_id, 4).map_err(io_err)?;
        write_padded_ascii(&mut f, &h.site_name, 4).map_err(io_err)?;
        write_padded_ascii(&mut f, &h.experiment_name, 8).map_err(io_err)?;
        f.write_u8(h.disk_sequence_number).map_err(io_err)?;
        write_padded_ascii(&mut f, &h.disk_serial_number, 8).map_err(io_err)?;
        f.write_u16::<LittleEndian>(h.raw_files.len() as u16)
            .map_err(io_err)?;
        f.write_i32::<LittleEndian>((h.longitude_deg * 100_000.0).round() as i32)
            .map_err(io_err)?;
        f.write_i32::<LittleEndian>((h.latitude_deg * 100_000.0).round() as i32)
            .map_err(io_err)?;
        f.write_i16::<LittleEndian>(h.depth_m).map_err(io_err)?;
        if h.wav_version_number == 2 {
            for ch in 0..channels {
                f.write_f32::<LittleEndian>(h.drate.get(ch).copied().unwrap_or(0.0))
                    .map_err(io_err)?;
            }
        }
        f.write_all(&[0u8; 8]).map_err(io_err)?;

        for rf in &h.raw_files {
            f.write_u8(rf.year).map_err(io_err)?;
            f.write_u8(rf.month).map_err(io_err)?;
            f.write_u8(rf.day).map_err(io_err)?;
            f.write_u8(rf.hour).map_err(io_err)?;
            f.write_u8(rf.minute).map_err(io_err)?;
            f.write_u8(rf.second).map_err(io_err)?;
            f.write_u16::<LittleEndian>(rf.ticks_ms).map_err(io_err)?;
            let loc = if rf.byte_loc == 0 {
                data_start_byte as u32
            } else {
                rf.byte_loc
            };
            f.write_u32::<LittleEndian>(loc).map_err(io_err)?;
            f.write_u32::<LittleEndian>(rf.byte_length)
                .map_err(io_err)?;
            f.write_u32::<LittleEndian>(rf.write_length)
                .map_err(io_err)?;
            f.write_u32::<LittleEndian>(rf.sample_rate)
                .map_err(io_err)?;
            f.write_u8(rf.gain).map_err(io_err)?;
            f.write_all(&[0u8; 7]).map_err(io_err)?;
            if h.wav_version_number == 2 {
                for ch in 0..channels {
                    f.write_f32::<LittleEndian>(rf.dt.get(ch).copied().unwrap_or(0.0))
                        .map_err(io_err)?;
                }
            }
        }
    }

    // data chunk
    f.write_all(b"data").map_err(io_err)?;
    f.write_u32::<LittleEndian>(data_bytes as u32)
        .map_err(io_err)?;
    for &s in samples_interleaved {
        f.write_i16::<LittleEndian>(s).map_err(io_err)?;
    }
    Ok(())
}

fn write_padded_ascii<W: Write>(w: &mut W, s: &str, len: usize) -> std::io::Result<()> {
    let bytes = s.as_bytes();
    let take = bytes.len().min(len);
    w.write_all(&bytes[..take])?;
    for _ in take..len {
        w.write_u8(b' ')?;
    }
    Ok(())
}

#[cfg(test)]
mod rf64_64bit_tests {
    use super::*;

    #[test]
    fn rf64_ds64_exceeding_4_5_gb_preserves_64bit_offsets_without_truncation() {
        // Synthesize an RF64 header declaring a 5.0 GB (5_000_000_000 B) 96 kHz 16-bit mono payload
        // purely in memory — verifies 64-bit ds64 parsing & >4.5 GB frame-to-byte arithmetic cleanly.
        let declared_data_bytes: u64 = 5_000_000_000; // > 4.65 GiB (> u32::MAX)
        let declared_riff_bytes: u64 = declared_data_bytes + 80;
        let sample_rate: u32 = 96_000;
        let block_align: u16 = 2;

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"RF64");
        hdr.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        hdr.extend_from_slice(b"WAVE");

        // ds64 chunk (28 bytes body)
        hdr.extend_from_slice(b"ds64");
        hdr.extend_from_slice(&28u32.to_le_bytes());
        hdr.extend_from_slice(&declared_riff_bytes.to_le_bytes());
        hdr.extend_from_slice(&declared_data_bytes.to_le_bytes());
        hdr.extend_from_slice(&(declared_data_bytes / block_align as u64).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // tableLength = 0

        // fmt chunk (16 bytes body)
        hdr.extend_from_slice(b"fmt ");
        hdr.extend_from_slice(&16u32.to_le_bytes());
        hdr.extend_from_slice(&1u16.to_le_bytes()); // PCM
        hdr.extend_from_slice(&1u16.to_le_bytes()); // mono
        hdr.extend_from_slice(&sample_rate.to_le_bytes());
        hdr.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
        hdr.extend_from_slice(&block_align.to_le_bytes());
        hdr.extend_from_slice(&16u16.to_le_bytes());

        // data chunk header with RF64 0xFFFF_FFFF sentinel
        hdr.extend_from_slice(b"data");
        hdr.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let data_offset = hdr.len() as u64;

        // Parse against synthetic reader whose declared file_len covers full 5.0 GB
        let mut cur = Cursor::new(hdr.as_slice());
        let log = DiagnosticLog::new();
        let parsed = parse_wav_or_xwav_from_reader(
            &mut cur,
            Path::new("synthetic_5gb.rf64"),
            data_offset + declared_data_bytes,
            &log,
        )
        .expect("RF64 >4.5 GB header must parse cleanly");

        assert!(parsed.wav.is_rf64);
        assert_eq!(parsed.wav.data_offset, data_offset);
        assert_eq!(parsed.wav.data_size, declared_data_bytes);
        assert_eq!(parsed.wav.total_frames, 2_500_000_000u64);

        // Seek past 4.5 GB (frame 2_300_000_000 -> byte offset 4_600_000_000 + data_offset > u32::MAX)
        let frame_past_4_5gb: u64 = 2_300_000_000;
        let byte_off = parsed
            .wav
            .frame_byte_offset(frame_past_4_5gb)
            .expect("64-bit frame offset must not overflow");
        assert_eq!(byte_off, data_offset + frame_past_4_5gb * 2);
        assert!(byte_off > u32::MAX as u64);
    }
}
