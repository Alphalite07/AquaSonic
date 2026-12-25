use soniclet_core::{SonicError, SonicResult};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Byte-exact Scripps Triton `.ltsa` (v3/v4) file header (64 bytes).
///
/// Layout per Triton `read_ltsahead.m` / `write_ltsahead.m`:
/// `"LTSA"`, u8 version, 3 spare bytes, u32 dirStartLoc, u32 dataStartLoc,
/// f32 tave, **f32 dfreq**, u32 fs, u32 nfft, **u32 nrftot** (v3/v4;
/// u16 in v1/v2), u16 nxwav, u8 channel, zero padding to 64 bytes.
/// Note Triton's writer stores dirStartLoc as 65 (1-based) while the
/// directory physically starts at byte offset 64; its reader ignores the
/// field and reads sequentially. Soniclet does the same.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtsaHeader {
    pub version: u8,
    pub dir_start_pos: u32,
    pub data_start_pos: u32,
    pub tave_sec: f32,
    pub dfreq_hz: f32,
    pub sample_rate: u32,
    pub nfft: u32,
    pub nrftot: u32,
    pub nxwav: u16,
    pub channel: u8, // 1-based in Triton
}

impl LtsaHeader {
    pub fn nfreq(&self) -> usize {
        (self.nfft as usize) / 2 + 1
    }
}

/// One raw-file directory entry inside a Triton `.ltsa` file
/// (104 bytes in v4: 8 time + 4 byte_loc + 4 nave + 80 filename +
/// 4 rfile_id + 4 pad; 64 bytes in v3: 40-byte filename, u8 rfile_id,
/// 7 pad; v1/v2 use a u16 nave and 9 pad bytes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtsaDirectoryEntry {
    pub year: u8,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub ticks_ms: u16,
    pub byte_loc: u64,
    pub nave: u32,
    pub rfile_id: u32,
    pub filename: String,
}

impl LtsaDirectoryEntry {
    pub fn start_utc(&self) -> Option<DateTime<Utc>> {
        let date =
            NaiveDate::from_ymd_opt(2000 + self.year as i32, self.month as u32, self.day as u32)?;
        let dt = date.and_hms_milli_opt(
            self.hour as u32,
            self.minute as u32,
            self.second as u32,
            (self.ticks_ms as u32).min(999),
        )?;
        Some(dt.and_utc())
    }
}

/// Complete Triton `.ltsa` v3/v4 representation (column-major `int8` dB bins).
#[derive(Debug, Clone)]
pub struct LtsaFile {
    pub header: LtsaHeader,
    pub directory: Vec<LtsaDirectoryEntry>,
    /// Column-major spectral averages: `[col * nfreq + freq_bin]` in `i8` dB.
    pub data_db_i8: Vec<i8>,
}

impl LtsaFile {
    pub fn read(path: &Path) -> SonicResult<Self> {
        let io_err = |source: std::io::Error| SonicError::Io {
            path: path.to_path_buf(),
            source,
        };
        let header_err = |offset: u64, reason: String| SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset,
            reason,
        };
        let mut f = File::open(path).map_err(io_err)?;
        let file_len = f.metadata().map_err(io_err)?.len();
        if file_len < 64 {
            return Err(header_err(
                0,
                format!(
                    "LTSA file too short ({} bytes; header alone is 64)",
                    file_len
                ),
            ));
        }
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(io_err)?;
        if &magic != b"LTSA" {
            return Err(header_err(0, "Missing 'LTSA' signature".into()));
        }

        let version = f.read_u8().map_err(io_err)?;
        if !(1..=4).contains(&version) {
            return Err(header_err(
                4,
                format!("Unsupported LTSA version {} (Triton defines 1-4)", version),
            ));
        }
        let mut _spare = [0u8; 3];
        f.read_exact(&mut _spare).map_err(io_err)?;
        let dir_start_pos = f.read_u32::<LittleEndian>().map_err(io_err)?;
        let data_start_pos = f.read_u32::<LittleEndian>().map_err(io_err)?;
        let tave_sec = f.read_f32::<LittleEndian>().map_err(io_err)?;
        let dfreq_hz = f.read_f32::<LittleEndian>().map_err(io_err)?;
        let sample_rate = f.read_u32::<LittleEndian>().map_err(io_err)?;
        let nfft = f.read_u32::<LittleEndian>().map_err(io_err)?;
        let nrftot = if version >= 3 {
            f.read_u32::<LittleEndian>().map_err(io_err)?
        } else {
            f.read_u16::<LittleEndian>().map_err(io_err)? as u32
        };
        let nxwav = f.read_u16::<LittleEndian>().map_err(io_err)?;
        let channel = f.read_u8().map_err(io_err)?;

        let header = LtsaHeader {
            version,
            dir_start_pos,
            data_start_pos,
            tave_sec,
            dfreq_hz,
            sample_rate,
            nfft,
            nrftot,
            nxwav,
            channel,
        };

        // Directory physically follows the 64-byte header. Triton's writer
        // records dirStartLoc = 65 (1-based); do not seek to it literally.
        let entry_len: u64 = if version >= 4 { 104 } else { 64 };
        let dir_bytes = (nrftot as u64)
            .checked_mul(entry_len)
            .ok_or_else(|| header_err(32, "LTSA directory size overflows 64-bit offsets".into()))?;
        if 64u64.saturating_add(dir_bytes) > file_len {
            return Err(header_err(
                32,
                format!(
                    "LTSA directory truncated: {} entries need {} bytes, file holds {}",
                    nrftot, dir_bytes, file_len
                ),
            ));
        }
        f.seek(SeekFrom::Start(64)).map_err(io_err)?;

        let fname_len = if version >= 4 { 80usize } else { 40usize };
        let mut directory = Vec::with_capacity(nrftot as usize);
        for _ in 0..nrftot {
            let year = f.read_u8().map_err(io_err)?;
            let month = f.read_u8().map_err(io_err)?;
            let day = f.read_u8().map_err(io_err)?;
            let hour = f.read_u8().map_err(io_err)?;
            let minute = f.read_u8().map_err(io_err)?;
            let second = f.read_u8().map_err(io_err)?;
            let ticks_ms = f.read_u16::<LittleEndian>().map_err(io_err)?;
            let byte_loc = f.read_u32::<LittleEndian>().map_err(io_err)? as u64;
            let nave = if version >= 3 {
                f.read_u32::<LittleEndian>().map_err(io_err)?
            } else {
                f.read_u16::<LittleEndian>().map_err(io_err)? as u32
            };
            let mut fname_buf = vec![0u8; fname_len];
            f.read_exact(&mut fname_buf).map_err(io_err)?;
            let filename = String::from_utf8_lossy(&fname_buf)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_string();
            let (rfile_id, pad_len) = if version >= 4 {
                (f.read_u32::<LittleEndian>().map_err(io_err)?, 4usize)
            } else if version == 3 {
                (f.read_u8().map_err(io_err)? as u32, 7usize)
            } else {
                (f.read_u8().map_err(io_err)? as u32, 9usize)
            };
            let mut _pad = vec![0u8; pad_len];
            f.read_exact(&mut _pad).map_err(io_err)?;

            directory.push(LtsaDirectoryEntry {
                year,
                month,
                day,
                hour,
                minute,
                second,
                ticks_ms,
                byte_loc,
                nave,
                rfile_id,
                filename,
            });
        }

        let nfreq = header.nfreq() as u64;
        let total_cols: u64 = directory.iter().map(|d| d.nave as u64).sum();
        let expected_bytes = total_cols
            .checked_mul(nfreq)
            .ok_or_else(|| header_err(16, "LTSA data size overflows 64-bit offsets".into()))?;
        let data_start = data_start_pos as u64;
        if data_start.saturating_add(expected_bytes) > file_len {
            return Err(header_err(
                data_start,
                format!(
                    "LTSA data truncated: header declares {} spectral bytes at offset {}, file holds {} bytes (generation was probably interrupted)",
                    expected_bytes, data_start, file_len
                ),
            ));
        }
        f.seek(SeekFrom::Start(data_start)).map_err(io_err)?;
        let mut raw = vec![0u8; expected_bytes as usize];
        f.read_exact(&mut raw).map_err(io_err)?;
        let data_db_i8: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();

        Ok(Self {
            header,
            directory,
            data_db_i8,
        })
    }

    /// Write a Scripps Triton v4 binary-compatible `.ltsa` file, matching
    /// `write_ltsahead.m`: 64-byte header (dirStartLoc recorded as 65),
    /// 104-byte directory entries, 100 reserved zero directory entries,
    /// then int8 spectral data. Pre-checks the 4 GB (`u32`) offset limit.
    pub fn write_v4(&self, path: &Path) -> SonicResult<()> {
        let nfreq = self.header.nfreq() as u64;
        let total_cols: u64 = self.directory.iter().map(|d| d.nave as u64).sum();
        let expected_data = total_cols.checked_mul(nfreq).ok_or_else(|| {
            SonicError::LtsaOverflow("LTSA data size overflows 64-bit offsets".into())
        })?;
        if self.data_db_i8.len() as u64 != expected_data {
            return Err(SonicError::LtsaOverflow(format!(
                "LTSA data length {} does not match directory ({} columns x {} freq bins = {})",
                self.data_db_i8.len(),
                total_cols,
                nfreq,
                expected_data
            )));
        }
        for entry in &self.directory {
            if entry.filename.len() > 80 {
                return Err(SonicError::LtsaOverflow(format!(
                    "LTSA v4 filename field holds 80 bytes; '{}' is {} bytes",
                    entry.filename,
                    entry.filename.len()
                )));
            }
        }
        // Triton reserves 100 extra directory entries before the data.
        let data_start_pos_u64 = 64u64 + 104u64 * (self.directory.len() as u64 + 100);
        let total_end_u64 = data_start_pos_u64 + self.data_db_i8.len() as u64;
        if total_end_u64 > u32::MAX as u64 {
            return Err(SonicError::LtsaOverflow(format!(
                "Triton .ltsa v4 overflows 4 GB 32-bit offsets ({} bytes). Save as .ltsa64 instead.",
                total_end_u64
            )));
        }

        let io_err = |source: std::io::Error| SonicError::Io {
            path: path.to_path_buf(),
            source,
        };
        let mut f = File::create(path).map_err(io_err)?;

        // 64-byte header (write_ltsahead.m field order and widths)
        f.write_all(b"LTSA").map_err(io_err)?;
        f.write_u8(4).map_err(io_err)?;
        f.write_all(b"xxx").map_err(io_err)?;
        f.write_u32::<LittleEndian>(65).map_err(io_err)?; // dirStartLoc, 1-based as Triton writes it
        f.write_u32::<LittleEndian>(data_start_pos_u64 as u32)
            .map_err(io_err)?;
        f.write_f32::<LittleEndian>(self.header.tave_sec)
            .map_err(io_err)?;
        f.write_f32::<LittleEndian>(self.header.dfreq_hz)
            .map_err(io_err)?;
        f.write_u32::<LittleEndian>(self.header.sample_rate)
            .map_err(io_err)?;
        f.write_u32::<LittleEndian>(self.header.nfft)
            .map_err(io_err)?;
        f.write_u32::<LittleEndian>(self.directory.len() as u32)
            .map_err(io_err)?;
        f.write_u16::<LittleEndian>(self.header.nxwav)
            .map_err(io_err)?;
        f.write_u8(self.header.channel).map_err(io_err)?;
        f.write_all(&[0u8; 25]).map_err(io_err)?;

        // 104-byte directory entries
        let mut cursor = data_start_pos_u64;
        for entry in &self.directory {
            f.write_u8(entry.year).map_err(io_err)?;
            f.write_u8(entry.month).map_err(io_err)?;
            f.write_u8(entry.day).map_err(io_err)?;
            f.write_u8(entry.hour).map_err(io_err)?;
            f.write_u8(entry.minute).map_err(io_err)?;
            f.write_u8(entry.second).map_err(io_err)?;
            f.write_u16::<LittleEndian>(entry.ticks_ms)
                .map_err(io_err)?;
            f.write_u32::<LittleEndian>(cursor as u32).map_err(io_err)?;
            f.write_u32::<LittleEndian>(entry.nave).map_err(io_err)?;
            let mut fname_buf = [0u8; 80];
            let bytes = entry.filename.as_bytes();
            fname_buf[..bytes.len()].copy_from_slice(bytes);
            f.write_all(&fname_buf).map_err(io_err)?;
            f.write_u32::<LittleEndian>(entry.rfile_id)
                .map_err(io_err)?;
            f.write_all(&[0u8; 4]).map_err(io_err)?;
            cursor += (entry.nave as u64) * nfreq;
        }
        // Reserved directory space, zero-filled as Triton writes it.
        f.write_all(&vec![0u8; 104 * 100]).map_err(io_err)?;

        // Column-major int8 dB bins
        let raw_bytes: Vec<u8> = self.data_db_i8.iter().map(|&v| v as u8).collect();
        f.write_all(&raw_bytes).map_err(io_err)?;
        Ok(())
    }
}

/// Soniclet modern `.ltsa64` format: 64-bit offsets, unlimited files, lossless `f32` dB bins.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ltsa64Header {
    pub tave_sec: f64,
    pub dfreq_hz: f64,
    pub sample_rate: u32,
    pub nfft: u32,
    pub nfreq: u32,
    pub channel: u16,
    pub total_cols: u64,
}

#[derive(Debug, Clone)]
pub struct Ltsa64File {
    pub header: Ltsa64Header,
    pub directory: Vec<LtsaDirectoryEntry>,
    /// Column-major lossless `f32` dB values: `[col * nfreq + bin]`.
    pub data_db_f32: Vec<f32>,
}

impl Ltsa64File {
    pub fn write(&self, path: &Path) -> SonicResult<()> {
        let expected = (self.header.total_cols as usize)
            .checked_mul(self.header.nfreq as usize)
            .ok_or_else(|| SonicError::LtsaOverflow("LTSA64 size overflow".into()))?;
        if self.data_db_f32.len() != expected {
            return Err(SonicError::LtsaOverflow(format!(
                "LTSA64 data length {} does not match header ({} x {})",
                self.data_db_f32.len(),
                self.header.total_cols,
                self.header.nfreq
            )));
        }
        let io_err = |source: std::io::Error| SonicError::Io {
            path: path.to_path_buf(),
            source,
        };
        let meta_json = serde_json::to_vec(&(&self.header, &self.directory)).map_err(|e| {
            SonicError::HeaderParse {
                path: path.to_path_buf(),
                offset: 16,
                reason: format!("Could not serialize LTSA64 metadata: {}", e),
            }
        })?;
        let mut f = File::create(path).map_err(io_err)?;
        f.write_all(b"LT64").map_err(io_err)?;
        f.write_u32::<LittleEndian>(1).map_err(io_err)?; // format version 1
        f.write_u64::<LittleEndian>(meta_json.len() as u64)
            .map_err(io_err)?;
        f.write_all(&meta_json).map_err(io_err)?;
        for &v in &self.data_db_f32 {
            f.write_f32::<LittleEndian>(v).map_err(io_err)?;
        }
        Ok(())
    }

    pub fn read(path: &Path) -> SonicResult<Self> {
        let io_err = |source: std::io::Error| SonicError::Io {
            path: path.to_path_buf(),
            source,
        };
        let header_err = |offset: u64, reason: String| SonicError::HeaderParse {
            path: path.to_path_buf(),
            offset,
            reason,
        };
        let mut f = File::open(path).map_err(io_err)?;
        let file_len = f.metadata().map_err(io_err)?.len();
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(io_err)?;
        if &magic != b"LT64" {
            return Err(header_err(0, "Missing 'LT64' signature".into()));
        }
        let version = f.read_u32::<LittleEndian>().map_err(io_err)?;
        if version != 1 {
            return Err(header_err(
                4,
                format!("Unsupported LTSA64 version {}", version),
            ));
        }
        let meta_len = f.read_u64::<LittleEndian>().map_err(io_err)?;
        // Metadata is bounded by the actual file, never by the header alone.
        if meta_len > file_len.saturating_sub(16) {
            return Err(header_err(
                8,
                format!(
                    "LTSA64 metadata declares {} bytes but file holds {}",
                    meta_len, file_len
                ),
            ));
        }
        let mut meta_buf = vec![0u8; meta_len as usize];
        f.read_exact(&mut meta_buf).map_err(io_err)?;
        let (header, directory): (Ltsa64Header, Vec<LtsaDirectoryEntry>) =
            serde_json::from_slice(&meta_buf)
                .map_err(|e| header_err(16, format!("Invalid LTSA64 JSON metadata: {}", e)))?;

        let expected = header
            .total_cols
            .checked_mul(header.nfreq as u64)
            .ok_or_else(|| header_err(16, "LTSA64 data size overflow".into()))?;
        let data_bytes = expected
            .checked_mul(4)
            .ok_or_else(|| header_err(16, "LTSA64 data size overflow".into()))?;
        let available = file_len.saturating_sub(16 + meta_len);
        if data_bytes > available {
            return Err(header_err(
                16 + meta_len,
                format!(
                    "LTSA64 data truncated: header declares {} bytes, file holds {}",
                    data_bytes, available
                ),
            ));
        }
        let mut data_db_f32 = Vec::with_capacity(expected as usize);
        for _ in 0..expected {
            data_db_f32.push(f.read_f32::<LittleEndian>().map_err(io_err)?);
        }
        Ok(Self {
            header,
            directory,
            data_db_f32,
        })
    }
}
