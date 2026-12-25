use soniclet_core::{SonicError, SonicResult};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Audio/scientific container detected strictly from magic bytes (never from filename extensions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContainerKind {
    /// Standard RIFF WAVE (PCM or IEEE Float).
    Wav,
    /// 64-bit RF64 WAVE (>4 GB WAV).
    Rf64,
    /// Scripps HARP XWAV (RIFF WAVE containing a `harp` subchunk).
    Xwav,
    /// Standard FLAC.
    Flac,
    /// Scripps XFLAC (FLAC containing preserved RIFF `harp` metadata).
    Xflac,
    /// Scripps Triton Binary LTSA (v3/v4).
    Ltsa,
    /// Soniclet lossless 64-bit LTSA (`LT64`).
    Ltsa64,
    /// MP3 / MPEG Audio.
    Mp3,
    /// OGG (Vorbis / Opus / FLAC-in-OGG).
    Ogg,
    /// ISO BMFF (M4A / MP4 / AAC / ALAC).
    Mp4M4a,
    /// AIFF / AIFC.
    Aiff,
    /// Apple Core Audio Format (CAF).
    Caf,
    /// Matroska / WebM.
    Matroska,
    /// Ocean Instruments SoundTrap `.sud` container.
    SoundTrapSud,
    /// Scripps HARP raw disk image (`.hrp`).
    RawHrp,
    /// Unknown container (may still be tried via Symphonia or FFmpeg fallback).
    Unknown,
}

impl ContainerKind {
    pub fn is_lossy(self) -> bool {
        matches!(
            self,
            ContainerKind::Mp3 | ContainerKind::Ogg | ContainerKind::Mp4M4a
        )
    }

    pub fn display_name(self) -> &'static str {
        match self {
            ContainerKind::Wav => "WAV (RIFF)",
            ContainerKind::Rf64 => "RF64 (64-bit WAV)",
            ContainerKind::Xwav => "XWAV (Scripps HARP)",
            ContainerKind::Flac => "FLAC",
            ContainerKind::Xflac => "XFLAC (Scripps HARP-FLAC)",
            ContainerKind::Ltsa => "LTSA (Triton Binary)",
            ContainerKind::Ltsa64 => "LTSA64 (Soniclet 64-bit)",
            ContainerKind::Mp3 => "MP3",
            ContainerKind::Ogg => "OGG (Vorbis/Opus)",
            ContainerKind::Mp4M4a => "MP4/M4A (AAC/ALAC)",
            ContainerKind::Aiff => "AIFF",
            ContainerKind::Caf => "CAF (Core Audio)",
            ContainerKind::Matroska => "MKV/WebM",
            ContainerKind::SoundTrapSud => "SoundTrap SUD",
            ContainerKind::RawHrp => "HARP Raw Disk (HRP)",
            ContainerKind::Unknown => "Unknown/Generic",
        }
    }
}

/// Inspect file header bytes (up to 64 KiB) to identify the true format regardless of filename.
pub fn sniff_file(path: &Path) -> SonicResult<ContainerKind> {
    let mut f = File::open(path).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut buf = vec![0u8; 65_536];
    let n = f.read(&mut buf).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    buf.truncate(n);
    Ok(sniff_bytes(&buf))
}

/// Pure magic-byte classification (matches Triton `audio_file_kind.m` plus all universal formats).
pub fn sniff_bytes(buf: &[u8]) -> ContainerKind {
    if buf.len() < 4 {
        return ContainerKind::Unknown;
    }

    // 1. LTSA & LTSA64 (must check BEFORE anything else — e.g. `.ltsa.wav` trap!)
    if &buf[0..4] == b"LTSA" {
        return ContainerKind::Ltsa;
    }
    if &buf[0..4] == b"LT64" {
        return ContainerKind::Ltsa64;
    }

    // 2. RIFF WAVE / XWAV
    if buf.len() >= 12 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WAVE" {
        if has_riff_chunk(buf, b"harp") {
            return ContainerKind::Xwav;
        }
        return ContainerKind::Wav;
    }

    // 3. RF64 (>4 GB WAVE)
    if buf.len() >= 12 && &buf[0..4] == b"RF64" && &buf[8..12] == b"WAVE" {
        if has_riff_chunk(buf, b"harp") {
            return ContainerKind::Xwav;
        }
        return ContainerKind::Rf64;
    }

    // 4. FLAC / XFLAC (FLAC with preserved RIFF `harp` application metadata block)
    if &buf[0..4] == b"fLaC" {
        if flac_contains_harp_metadata(buf) {
            return ContainerKind::Xflac;
        }
        return ContainerKind::Flac;
    }

    // 5. OGG (Vorbis / Opus)
    if &buf[0..4] == b"OggS" {
        return ContainerKind::Ogg;
    }

    // 6. AIFF / AIFC
    if buf.len() >= 12
        && &buf[0..4] == b"FORM"
        && (&buf[8..12] == b"AIFF" || &buf[8..12] == b"AIFC")
    {
        return ContainerKind::Aiff;
    }

    // 7. Apple CAF
    if &buf[0..4] == b"caff" {
        return ContainerKind::Caf;
    }

    // 8. Matroska / WebM (EBML magic)
    if buf[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return ContainerKind::Matroska;
    }

    // 9. MP4 / M4A (`ftyp` box at offset 4)
    if buf.len() >= 12 && &buf[4..8] == b"ftyp" {
        return ContainerKind::Mp4M4a;
    }

    // 10. MP3 (ID3v2 tag or raw MPEG frame sync)
    if &buf[0..3] == b"ID3" || (buf[0] == 0xFF && (buf[1] & 0xE0) == 0xE0) {
        return ContainerKind::Mp3;
    }

    // 11. Ocean Instruments SoundTrap `.sud`
    if &buf[0..3] == b"SUD"
        || buf.starts_with(b"<Sud")
        || (buf.starts_with(b"<?xml")
            && buf[..buf.len().min(512)]
                .windows(4)
                .any(|w| w == b"Sud "))
    {
        return ContainerKind::SoundTrapSud;
    }

    // 12. Scripps HARP raw disk image (`.hrp`)
    if &buf[0..4] == b"HARP" || &buf[0..4] == b"hrp " || &buf[0..4] == b"HRP\0" {
        return ContainerKind::RawHrp;
    }

    ContainerKind::Unknown
}

/// Walk RIFF subchunks inside the initial buffer looking for `target_id`.
fn has_riff_chunk(buf: &[u8], target_id: &[u8; 4]) -> bool {
    let mut pos = 12usize;
    while pos + 8 <= buf.len() {
        let id = &buf[pos..pos + 4];
        let size =
            u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize;
        if id == target_id {
            return true;
        }
        if id == b"data" {
            return false;
        }
        let step = 8usize.saturating_add(size).saturating_add(size & 1);
        if step == 0 || pos.checked_add(step).is_none() {
            break;
        }
        pos += step;
    }
    false
}

/// Inspect FLAC metadata blocks for a preserved `riff` APPLICATION block carrying `harp`.
fn flac_contains_harp_metadata(buf: &[u8]) -> bool {
    let mut pos = 4usize;
    while pos + 4 <= buf.len() {
        let header = buf[pos];
        let is_last = (header & 0x80) != 0;
        let block_type = header & 0x7F;
        let len = ((buf[pos + 1] as usize) << 16)
            | ((buf[pos + 2] as usize) << 8)
            | (buf[pos + 3] as usize);
        let body_start = pos + 4;
        let body_end = body_start.saturating_add(len).min(buf.len());
        // Metadata block type 2 = APPLICATION; `flac --keep-foreign-metadata` uses app ID "riff"
        if block_type == 2
            && body_start + 8 <= body_end
            && &buf[body_start..body_start + 4] == b"riff"
            && &buf[body_start + 4..body_start + 8] == b"harp"
        {
            return true;
        }
        if is_last || body_start.saturating_add(len) > buf.len() {
            break;
        }
        pos = body_start + len;
    }
    false
}
