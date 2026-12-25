//! Pure-Rust MATLAB Level-5 `.mat` writer for Scripps Triton / DetEdit `TPWS1.mat` files.
//!
//! Writes exact MATLAB Level-5 `miMATRIX` arrays (`MTT`, `MPP`, `MSN`, `MSP`, `f`, and optional
//! `noise_times`, `MSP_noise`) in column-major Fortran order with 8-byte alignment so files open
//! directly in MATLAB `load('TPWS1.mat')`, Scripps `DetEdit`, and Python `scipy.io.loadmat(...)`.

use crate::error::StoreResult;
use serde::{Deserialize, Serialize};
use std::path::Path;

const MI_INT32: u32 = 5;
const MI_UINT32: u32 = 6;
const MI_DOUBLE: u32 = 9;
const MI_MATRIX: u32 = 14;
const MI_INT8: u32 = 1;
const MX_DOUBLE_CLASS: u32 = 6;

/// DetEdit / Scripps Triton `TPWS1.mat` dataset payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TpwsPayload {
    /// Detection start/end times (`N × 2`, either MATLAB serial datenums or recording seconds).
    pub mtt: Vec<[f64; 2]>,
    /// Received peak-to-peak levels (`N × 1`, dBpp or dBFS).
    pub mpp: Vec<f64>,
    /// Click waveforms (`N × W`, centered on click peak, typically `W = 200` samples).
    pub msn: Vec<Vec<f64>>,
    /// Click spectra (`N × F`, dB re counts²/Hz or calibrated dB re 1 μPa²/Hz).
    pub msp: Vec<Vec<f64>>,
    /// Frequency axis in kHz (`1 × F`).
    pub f_khz: Vec<f64>,
    /// Optional noise spectra (`M × F`).
    #[serde(default)]
    pub noise_msp: Vec<Vec<f64>>,
}

fn push_padded_8(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(8) {
        buf.push(0);
    }
}

fn write_tag(buf: &mut Vec<u8>, data_type: u32, num_bytes: u32) {
    buf.extend_from_slice(&data_type.to_le_bytes());
    buf.extend_from_slice(&num_bytes.to_le_bytes());
}

/// Serialize a 2D `f64` matrix (`rows × cols`) in column-major order as a MATLAB Level-5 `miMATRIX`.
fn append_double_matrix(out: &mut Vec<u8>, name: &str, rows: usize, cols: usize, col_major: &[f64]) {
    debug_assert_eq!(col_major.len(), rows * cols);
    let mut body = Vec::with_capacity(64 + col_major.len() * 8);

    // 1. Array Flags subelement (miUINT32, 8 bytes): [class | flags, 0]
    write_tag(&mut body, MI_UINT32, 8);
    body.extend_from_slice(&MX_DOUBLE_CLASS.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());

    // 2. Dimensions Array subelement (miINT32, 8 bytes): [rows, cols]
    write_tag(&mut body, MI_INT32, 8);
    body.extend_from_slice(&(rows as i32).to_le_bytes());
    body.extend_from_slice(&(cols as i32).to_le_bytes());

    // 3. Array Name subelement (miINT8, padded to 8-byte boundary)
    let name_bytes = name.as_bytes();
    write_tag(&mut body, MI_INT8, name_bytes.len() as u32);
    body.extend_from_slice(name_bytes);
    push_padded_8(&mut body);

    // 4. Real Part Data subelement (miDOUBLE, 8 * N bytes)
    let data_bytes = (col_major.len() * 8) as u32;
    write_tag(&mut body, MI_DOUBLE, data_bytes);
    for &v in col_major {
        let safe = if v.is_finite() { v } else { 0.0 };
        body.extend_from_slice(&safe.to_le_bytes());
    }
    push_padded_8(&mut body);

    // Outer miMATRIX tag + body
    write_tag(out, MI_MATRIX, body.len() as u32);
    out.extend_from_slice(&body);
}

/// Encode `TpwsPayload` into valid MATLAB Level-5 `.mat` binary bytes.
pub fn encode_tpws_mat_bytes(payload: &TpwsPayload) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + payload.mtt.len() * 512);

    // 128-byte MATLAB Level-5 Header
    let desc = b"MATLAB 5.0 MAT-file, Platform: Soniclet v1.0.0 (2027), Pure-Rust TPWS1 Exporter";
    let mut header = [b' '; 116];
    let n_copy = desc.len().min(116);
    header[..n_copy].copy_from_slice(&desc[..n_copy]);
    out.extend_from_slice(&header);
    // 8-byte subsystem data offset (all zeros)
    out.extend_from_slice(&[0u8; 8]);
    // Version (0x0100 LE) + Endian Indicator ('I', 'M' for little-endian)
    out.extend_from_slice(&0x0100u16.to_le_bytes());
    out.extend_from_slice(b"IM");

    let n = payload.mtt.len();
    // MTT: N x 2 (column-major: all starts, then all ends)
    let mut mtt_cm = Vec::with_capacity(n * 2);
    for row in &payload.mtt {
        mtt_cm.push(row[0]);
    }
    for row in &payload.mtt {
        mtt_cm.push(row[1]);
    }
    append_double_matrix(&mut out, "MTT", n, 2, &mtt_cm);

    // MPP: N x 1
    let mut mpp_cm = Vec::with_capacity(n);
    for i in 0..n {
        mpp_cm.push(payload.mpp.get(i).copied().unwrap_or(0.0));
    }
    append_double_matrix(&mut out, "MPP", n, 1, &mpp_cm);

    // MSN: N x W
    let w = payload.msn.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut msn_cm = Vec::with_capacity(n * w);
    for col in 0..w {
        for row in 0..n {
            msn_cm.push(
                payload
                    .msn
                    .get(row)
                    .and_then(|r| r.get(col))
                    .copied()
                    .unwrap_or(0.0),
            );
        }
    }
    append_double_matrix(&mut out, "MSN", n, w, &msn_cm);

    // MSP: N x F
    let nf = payload
        .f_khz
        .len()
        .max(payload.msp.iter().map(|v| v.len()).max().unwrap_or(0));
    let mut msp_cm = Vec::with_capacity(n * nf);
    for col in 0..nf {
        for row in 0..n {
            msp_cm.push(
                payload
                    .msp
                    .get(row)
                    .and_then(|r| r.get(col))
                    .copied()
                    .unwrap_or(0.0),
            );
        }
    }
    append_double_matrix(&mut out, "MSP", n, nf, &msp_cm);

    // f: 1 x F (kHz)
    let mut f_cm = vec![0.0; nf];
    for (i, &val) in payload.f_khz.iter().take(nf).enumerate() {
        f_cm[i] = val;
    }
    append_double_matrix(&mut out, "f", 1, nf, &f_cm);

    // Optional noise spectra
    if !payload.noise_msp.is_empty() && nf > 0 {
        let nm = payload.noise_msp.len();
        let mut nm_cm = Vec::with_capacity(nm * nf);
        for col in 0..nf {
            for row in 0..nm {
                nm_cm.push(
                    payload
                        .noise_msp
                        .get(row)
                        .and_then(|r| r.get(col))
                        .copied()
                        .unwrap_or(0.0),
                );
            }
        }
        append_double_matrix(&mut out, "MSP_noise", nm, nf, &nm_cm);
    }

    out
}

/// Write a `TPWS1.mat` file directly to disk.
pub fn export_tpws_mat(payload: &TpwsPayload, path: &Path) -> StoreResult<usize> {
    let bytes = encode_tpws_mat_bytes(payload);
    std::fs::write(path, &bytes).map_err(|source| crate::error::StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tpws_mat_header_and_matrix_structure_are_valid_level5() {
        let payload = TpwsPayload {
            mtt: vec![[1.0, 1.001], [2.5, 2.502]],
            mpp: vec![128.4, 134.9],
            msn: vec![vec![0.1, 0.5, -0.4], vec![-0.2, 0.9, -0.7]],
            msp: vec![vec![80.0, 95.0, 88.0], vec![82.0, 101.0, 90.0]],
            f_khz: vec![10.0, 30.0, 50.0],
            noise_msp: vec![vec![55.0, 52.0, 50.0]],
        };
        let bytes = encode_tpws_mat_bytes(&payload);
        assert!(bytes.len() > 256);
        assert!(bytes.starts_with(b"MATLAB 5.0 MAT-file"));
        assert_eq!(&bytes[124..126], &0x0100u16.to_le_bytes());
        assert_eq!(&bytes[126..128], b"IM");
        assert_eq!(bytes.len() % 8, 0);
    }
}
