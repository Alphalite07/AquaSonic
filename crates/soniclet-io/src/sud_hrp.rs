//! Ocean Instruments SoundTrap (`.sud`) and Scripps HARP raw disk (`.hrp`) header inspection
//! and uncompressed block extraction.

use serde::{Deserialize, Serialize};
use soniclet_core::{SonicError, SonicResult};
use std::path::PathBuf;

/// Parsed metadata from an Ocean Instruments SoundTrap `.sud` container header.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SudHeaderInfo {
    pub magic: String,
    pub sample_rate_hz: Option<u32>,
    pub num_channels: u16,
    pub bits_per_sample: u16,
    pub is_x3_compressed: bool,
    pub payload_offset: usize,
    pub payload_bytes: usize,
    pub xml_summary: Option<String>,
    pub diagnostic_note: String,
}

/// Parsed metadata from a Scripps HARP raw disk image (`.hrp`) header sector.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HrpHeaderInfo {
    pub magic: String,
    pub firmware_version: String,
    pub sample_rate_hz: u32,
    pub num_channels: u16,
    pub bits_per_sample: u16,
    pub data_offset: usize,
    pub payload_bytes: usize,
    pub diagnostic_note: String,
}

/// Inspect raw bytes of an Ocean Instruments SoundTrap `.sud` file.
///
/// Recognizes `SUD` binary chunk headers (`b"SUD\0"` / `b"SUD "`) and XML-framed `<Sud` / `<Sudar`
/// headers, detecting whether audio blocks use proprietary X3 compression or uncompressed 16-bit PCM.
pub fn inspect_sud_bytes(bytes: &[u8]) -> SonicResult<SudHeaderInfo> {
    if bytes.len() < 16 {
        return Err(SonicError::HeaderParse {
            path: PathBuf::from("<sud>"),
            offset: 0,
            reason: "SoundTrap .sud buffer shorter than 16 bytes".into(),
        });
    }

    let is_sud_magic = &bytes[0..3] == b"SUD"
        || bytes.starts_with(b"<Sud")
        || bytes.starts_with(b"<?xml") && bytes[..bytes.len().min(512)].windows(4).any(|w| w == b"Sud ");
    if !is_sud_magic {
        return Err(SonicError::HeaderParse {
            path: PathBuf::from("<sud>"),
            offset: 0,
            reason: "Missing SoundTrap SUD / XML header signature".into(),
        });
    }

    let scan_len = bytes.len().min(4096);
    let header_text = String::from_utf8_lossy(&bytes[..scan_len]);
    let is_x3_compressed = header_text.contains("X3")
        || header_text.contains("x3v2")
        || bytes[..scan_len].windows(2).any(|w| w == b"X3");

    let sample_rate_hz = extract_xml_u32(&header_text, "fs")
        .or_else(|| extract_xml_u32(&header_text, "sampleRate"))
        .or_else(|| {
            if &bytes[0..3] == b"SUD" && bytes.len() >= 12 {
                let sr = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                if (1_000..=1_000_000).contains(&sr) {
                    Some(sr)
                } else {
                    None
                }
            } else {
                None
            }
        });

    let num_channels = extract_xml_u32(&header_text, "nch")
        .or_else(|| extract_xml_u32(&header_text, "channels"))
        .map(|v| v.clamp(1, 64) as u16)
        .unwrap_or_else(|| {
            if &bytes[0..3] == b"SUD" && bytes.len() >= 12 {
                u16::from_le_bytes([bytes[8], bytes[9]]).clamp(1, 64)
            } else {
                1
            }
        });

    let bits_per_sample = extract_xml_u32(&header_text, "bits")
        .map(|v| v.clamp(8, 32) as u16)
        .unwrap_or(16);

    // Locate payload after binary 16-byte header or after closing `</Sud>` / `DATA` marker
    let payload_offset = if let Some(pos) = bytes[..scan_len].windows(4).position(|w| w == b"DATA") {
        (pos + 4).min(bytes.len())
    } else if let Some(pos) = header_text.find("</Sud>") {
        (pos + 6).min(bytes.len())
    } else if &bytes[0..3] == b"SUD" {
        16.min(bytes.len())
    } else {
        scan_len
    };
    let payload_bytes = bytes.len().saturating_sub(payload_offset);

    let diagnostic_note = if is_x3_compressed {
        "Proprietary Ocean Instruments X3-compressed .sud audio block detected. Decompress to WAV using SoundTrap Host or `sudar` before spectral analysis.".into()
    } else {
        format!(
            "Uncompressed SoundTrap .sud PCM payload ({} bytes, {} Hz, {} ch, {}-bit).",
            payload_bytes,
            sample_rate_hz.unwrap_or(0),
            num_channels,
            bits_per_sample
        )
    };

    let xml_summary = header_text
        .find('<')
        .map(|start| header_text[start..header_text.len().min(start + 240)].to_string());

    Ok(SudHeaderInfo {
        magic: String::from_utf8_lossy(&bytes[0..4]).trim().to_string(),
        sample_rate_hz,
        num_channels,
        bits_per_sample,
        is_x3_compressed,
        payload_offset,
        payload_bytes,
        xml_summary,
        diagnostic_note,
    })
}

/// Inspect raw bytes of a Scripps HARP `.hrp` raw disk image header (512-byte sector).
pub fn inspect_hrp_bytes(bytes: &[u8]) -> SonicResult<HrpHeaderInfo> {
    if bytes.len() < 32 {
        return Err(SonicError::HeaderParse {
            path: PathBuf::from("<hrp>"),
            offset: 0,
            reason: "HARP .hrp buffer shorter than 32 bytes".into(),
        });
    }
    let magic_ok = &bytes[0..4] == b"HARP" || &bytes[0..4] == b"hrp " || &bytes[0..4] == b"HRP\0";
    if !magic_ok {
        return Err(SonicError::HeaderParse {
            path: PathBuf::from("<hrp>"),
            offset: 0,
            reason: "Missing HARP raw disk header magic ('HARP'/'hrp ')".into(),
        });
    }

    let firmware_version = String::from_utf8_lossy(&bytes[4..16])
        .trim_matches(|c: char| c == '\0' || c.is_whitespace())
        .to_string();
    let sample_rate_hz = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let sample_rate_hz = if (100..=2_000_000).contains(&sample_rate_hz) {
        sample_rate_hz
    } else {
        200_000
    };
    let num_channels = u16::from_le_bytes([bytes[20], bytes[21]]).clamp(1, 16);
    let bits_per_sample = {
        let b = u16::from_le_bytes([bytes[22], bytes[23]]);
        if matches!(b, 8 | 16 | 24 | 32) {
            b
        } else {
            16
        }
    };
    let data_offset = if bytes.len() >= 512 { 512 } else { 32 };
    let payload_bytes = bytes.len().saturating_sub(data_offset);

    Ok(HrpHeaderInfo {
        magic: String::from_utf8_lossy(&bytes[0..4]).trim().to_string(),
        firmware_version: if firmware_version.is_empty() {
            "HARP-RAW".into()
        } else {
            firmware_version
        },
        sample_rate_hz,
        num_channels,
        bits_per_sample,
        data_offset,
        payload_bytes,
        diagnostic_note: format!(
            "HARP raw disk header ({} Hz, {} ch, {}-bit, {} payload bytes at offset {}).",
            sample_rate_hz, num_channels, bits_per_sample, payload_bytes, data_offset
        ),
    })
}

fn extract_xml_u32(text: &str, key: &str) -> Option<u32> {
    let pattern = format!("{}=", key);
    let pos = text.find(&pattern)?;
    let rest = &text[pos + pattern.len()..];
    let trimmed = rest.trim_start_matches(['"', '\'', ' ']);
    let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_sud_uncompressed_and_x3_compressed() {
        // 1. Uncompressed SUD binary header + 4 PCM samples
        let mut raw = Vec::new();
        raw.extend_from_slice(b"SUD\0");
        raw.extend_from_slice(&96_000u32.to_le_bytes());
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&16u16.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]); // padding to 16 bytes
        for s in [100i16, -100, 250, -250] {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let info = inspect_sud_bytes(&raw).unwrap();
        assert_eq!(info.sample_rate_hz, Some(96_000));
        assert_eq!(info.num_channels, 1);
        assert!(!info.is_x3_compressed);
        assert_eq!(info.payload_offset, 16);
        assert_eq!(info.payload_bytes, 8);

        // 2. Proprietary X3-compressed SUD header
        let x3 = b"<Sud fs=\"288000\" nch=\"1\" codec=\"X3\"></Sud>compressed_payload";
        let x3_info = inspect_sud_bytes(x3).unwrap();
        assert_eq!(x3_info.sample_rate_hz, Some(288_000));
        assert!(x3_info.is_x3_compressed);
        assert!(x3_info.diagnostic_note.contains("X3"));
    }

    #[test]
    fn inspect_hrp_raw_disk_header() {
        let mut buf = vec![0u8; 512 + 16];
        buf[0..4].copy_from_slice(b"HARP");
        buf[4..12].copy_from_slice(b"v2.07b  ");
        buf[16..20].copy_from_slice(&200_000u32.to_le_bytes());
        buf[20..22].copy_from_slice(&1u16.to_le_bytes());
        buf[22..24].copy_from_slice(&16u16.to_le_bytes());
        let info = inspect_hrp_bytes(&buf).unwrap();
        assert_eq!(info.sample_rate_hz, 200_000);
        assert_eq!(info.num_channels, 1);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.data_offset, 512);
        assert_eq!(info.payload_bytes, 16);
    }
}
