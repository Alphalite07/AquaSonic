//! Detection audio clip exporter — writes centered 16-bit PCM WAV files per `DetectionEvent`.

use crate::error::{StoreError, StoreResult};
use soniclet_detect::DetectionEvent;
use std::path::{Path, PathBuf};

/// Export one centered 16-bit PCM WAV clip per `DetectionEvent` into `out_dir`, padded by `pad_sec`
/// on each side. Returns the list of written WAV file paths.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_detection_clips(
    samples: &[f64],
    sr: f64,
    detections: &[DetectionEvent],
    out_dir: &Path,
    pad_sec: f64,
) -> StoreResult<Vec<PathBuf>> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err(StoreError::InvalidRecord(
            "Sample rate must be finite and > 0 for clip export".into(),
        ));
    }
    std::fs::create_dir_all(out_dir).map_err(|source| StoreError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let pad = if pad_sec.is_finite() {
        pad_sec.max(0.0)
    } else {
        0.0
    };
    let sr_u32 = sr.round().clamp(1.0, u32::MAX as f64) as u32;
    let mut written = Vec::with_capacity(detections.len());

    // Detect if samples are normalized [-1, 1] or already raw ADC counts
    let global_peak = samples
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let scale = if global_peak <= 1.5 && global_peak > 0.0 {
        32767.0
    } else if global_peak > 32767.0 {
        32767.0 / global_peak
    } else {
        1.0
    };

    for (idx, det) in detections.iter().enumerate() {
        if !det.start_sec.is_finite() || !det.end_sec.is_finite() || det.end_sec <= det.start_sec {
            continue;
        }
        let t0 = (det.start_sec - pad).max(0.0);
        let t1 = det.end_sec + pad;
        let s0 = ((t0 * sr).floor() as usize).min(samples.len());
        let s1 = ((t1 * sr).ceil() as usize).min(samples.len());
        if s1 <= s0 {
            continue;
        }

        let safe_label: String = det
            .label
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(40)
            .collect();
        let label_part = if safe_label.is_empty() {
            "event"
        } else {
            &safe_label
        };
        let fname = format!("clip_{:04}_{}_{:.2}s.wav", idx + 1, label_part, det.start_sec);
        let path = out_dir.join(fname);

        let slice = &samples[s0..s1];
        let wav_bytes = encode_pcm16_wav_mono(slice, sr_u32, scale);
        std::fs::write(&path, wav_bytes).map_err(|source| StoreError::Io {
            path: path.clone(),
            source,
        })?;
        written.push(path);
    }

    Ok(written)
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_pcm16_wav_mono(samples: &[f64], sr: u32, scale: f64) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // 1 channel
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr.saturating_mul(2)).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let v = (s * scale).round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn export_detection_clips_writes_valid_pcm16_wavs() {
        let sr = 16_000.0;
        let samples: Vec<f64> = (0..32_000)
            .map(|i| 0.5 * (2.0 * PI * 1000.0 * i as f64 / sr).sin())
            .collect();
        let dets = vec![DetectionEvent {
            start_sec: 0.5,
            end_sec: 1.0,
            low_freq_hz: 800.0,
            high_freq_hz: 1200.0,
            peak_freq_hz: Some(1000.0),
            snr_db: 18.0,
            confidence: 0.95,
            label: "Sousa plumbea".into(),
            detector: "Test".into(),
            notes: String::new(),
        }];
        let out_dir = std::env::temp_dir().join("soniclet_clips_unit_test");
        let paths = export_detection_clips(&samples, sr, &dets, &out_dir, 0.1).unwrap();
        assert_eq!(paths.len(), 1);
        let bytes = std::fs::read(&paths[0]).unwrap();
        assert!(bytes.starts_with(b"RIFF"));
        assert_eq!(&bytes[8..12], b"WAVE");
        // 0.7 s @ 16 kHz = 11,200 samples = 22,400 bytes + 44 header
        assert_eq!(bytes.len(), 44 + 11_200 * 2);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
