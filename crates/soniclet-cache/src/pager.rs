use crate::lru::{ByteBoundedLru, CacheStats};
use soniclet_core::{SonicError, SonicResult, CalibrationMode};
use soniclet_dsp::{
    compute_spectrogram, design_butterworth_sos, design_fir_windowed_sinc,
    filtfilt_fir_paged_with_halo, sosfiltfilt, FilterBand, SpectrogramConfig, SpectrogramResult,
};
use soniclet_io::UniversalAudioSource;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Non-destructive real-time display/playback filter applied cleanly in Paged Mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ActiveFilterSpec {
    /// Triton-parity zero-phase Blackman-windowed Sinc FIR (`filtfilt`).
    ZeroPhaseFir { band: FilterBand, order: usize },
    /// Zero-phase Second-Order Sections Butterworth (`sosfiltfilt`).
    ZeroPhaseButterworth { band: FilterBand, order: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioPageKey {
    pub channel: usize,
    pub page_index: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecTileKey {
    pub channel: usize,
    pub tile_index: u64,
    pub tile_frames: usize,
    pub nfft: usize,
    pub overlap_tenths_pct: u16,
    pub filter_hash: u64,
    /// Hash of window/detrend/exact-overlap/calibration: tiles computed
    /// under different settings must never collide in the cache.
    pub config_hash: u64,
}

/// Bounded-RAM Paged Audio & Spectrogram Tile Engine (32 MB audio pages + 64 MB FFT tiles by default).
pub struct PagedAudioEngine {
    pub source: Arc<UniversalAudioSource>,
    pub page_frames: usize,
    audio_pages: ByteBoundedLru<AudioPageKey, Arc<Vec<f64>>>,
    spec_tiles: ByteBoundedLru<SpecTileKey, Arc<SpectrogramResult>>,
}

impl PagedAudioEngine {
    pub fn new(
        source: Arc<UniversalAudioSource>,
        audio_cache_bytes: usize,
        spec_cache_bytes: usize,
    ) -> Self {
        Self {
            source,
            page_frames: 131_072, // ~1 MB per f64 page
            audio_pages: ByteBoundedLru::new(audio_cache_bytes),
            spec_tiles: ByteBoundedLru::new(spec_cache_bytes),
        }
    }

    pub fn with_default_budgets(source: Arc<UniversalAudioSource>) -> Self {
        Self::new(source, 32 * 1024 * 1024, 64 * 1024 * 1024)
    }

    pub fn with_memory_config(
        source: Arc<UniversalAudioSource>,
        cfg: &crate::memory::MemoryBudgetConfig,
    ) -> Self {
        Self::new(source, cfg.audio_cache_bytes(), cfg.spec_cache_bytes())
    }

    /// Live-resize audio & spectrogram RAM caches when user changes Memory Profile!
    pub fn apply_memory_config(&self, cfg: &crate::memory::MemoryBudgetConfig) {
        self.audio_pages.set_max_bytes(cfg.audio_cache_bytes());
        self.spec_tiles.set_max_bytes(cfg.spec_cache_bytes());
    }
    
    /// Read raw samples for `[start_frame .. start_frame + frame_count)` through the bounded page cache.
    pub fn read_cached_window(
        &self,
        channel: usize,
        start_frame: u64,
        frame_count: usize,
    ) -> SonicResult<Vec<f64>> {
        let total = self.source.meta.total_frames;
        if start_frame >= total || frame_count == 0 {
            return Ok(Vec::new());
        }
        let end_frame = start_frame.saturating_add(frame_count as u64).min(total);
        // page_frames is a pub field: guard against 0 (div-by-zero) and
        // absurd values driving a huge single-page allocation.
        let pf = (self.page_frames.clamp(1, 1 << 22)) as u64;
        let first_page = start_frame / pf;
        let last_page = (end_frame - 1) / pf;

        let mut out = Vec::with_capacity(((end_frame - start_frame) as usize).min(1 << 20));
        for p in first_page..=last_page {
            let key = AudioPageKey {
                channel,
                page_index: p,
            };
            let page = if let Some(hit) = self.audio_pages.get(&key) {
                hit
            } else {
                let raw = self
                    .source
                    .read_channel_page(channel, p * pf, pf as usize)?;
                let bytes = raw.len().saturating_mul(std::mem::size_of::<f64>());
                let arc = Arc::new(raw);
                self.audio_pages.insert(key, arc.clone(), bytes);
                arc
            };

            let page_start = p * pf;
            let lo = start_frame.saturating_sub(page_start) as usize;
            let hi = (end_frame - page_start).min(page.len() as u64) as usize;
            if lo < hi {
                out.extend_from_slice(&page[lo..hi]);
            }
        }
        Ok(out)
    }

    /// Halo-padded overlap-save paged filtering: zero edge transients across page boundaries!
    pub fn read_filtered_window(
        &self,
        channel: usize,
        start_frame: u64,
        frame_count: usize,
        filter: Option<ActiveFilterSpec>,
    ) -> SonicResult<Vec<f64>> {
        let Some(spec) = filter else {
            return self.read_cached_window(channel, start_frame, frame_count);
        };

        let fs = self.source.meta.sample_rate as f64;
        // Validate order before halo arithmetic (design_* enforces the same
        // caps, but only after we would have multiplied by it).
        let halo: u64 = match spec {
            ActiveFilterSpec::ZeroPhaseFir { order, .. } => {
                if !(4..=100_000).contains(&order) {
                    return Err(SonicError::InvalidDspParam {
                        param: "filter order".into(),
                        reason: format!("FIR order {} outside 4..=100000", order),
                    });
                }
                (order as u64 * 4).max(256)
            }
            ActiveFilterSpec::ZeroPhaseButterworth { order, .. } => {
                if order > 1_000 {
                    return Err(SonicError::InvalidDspParam {
                        param: "filter order".into(),
                        reason: format!("Butterworth order {} above 1000", order),
                    });
                }
                (order as u64 * 128).max(512)
            }
        };

        let halo_start = start_frame.saturating_sub(halo);
        let left_halo = (start_frame - halo_start) as usize;
        let total_req = left_halo
            .saturating_add(frame_count)
            .saturating_add(halo as usize);
        let samples_with_halo = self.read_cached_window(channel, halo_start, total_req)?;
        if samples_with_halo.is_empty() {
            return Ok(Vec::new());
        }

        let visible_len = frame_count.min(samples_with_halo.len().saturating_sub(left_halo));

        match spec {
            ActiveFilterSpec::ZeroPhaseFir { band, order } => {
                let b = design_fir_windowed_sinc(band, fs, order)?;
                Ok(filtfilt_fir_paged_with_halo(
                    &b,
                    &samples_with_halo,
                    left_halo,
                    visible_len,
                ))
            }
            ActiveFilterSpec::ZeroPhaseButterworth { band, order } => {
                let sos = design_butterworth_sos(band, fs, order)?;
                let filtered = sosfiltfilt(&sos, &samples_with_halo);
                let end = (left_halo + visible_len).min(filtered.len());
                Ok(filtered[left_halo.min(end)..end].to_vec())
            }
        }
    }

    /// Fetch or compute a cached spectrogram tile under the strict 64 MB LRU RAM ceiling.
    pub fn get_or_compute_spec_tile(
        &self,
        channel: usize,
        tile_index: u64,
        tile_frames: usize,
        cfg: &SpectrogramConfig,
        filter: Option<ActiveFilterSpec>,
        calibration: &CalibrationMode,
    ) -> SonicResult<Arc<SpectrogramResult>> {
        let key = SpecTileKey {
            channel,
            tile_index,
            tile_frames,
            nfft: cfg.nfft,
            overlap_tenths_pct: (cfg.overlap_pct * 10.0).round() as u16,
            filter_hash: hash_filter(filter),
            config_hash: hash_tile_config(cfg, calibration),
        };
        if let Some(hit) = self.spec_tiles.get(&key) {
            return Ok(hit);
        }

        let start = tile_index.checked_mul(tile_frames as u64).ok_or_else(|| {
            SonicError::InvalidDspParam {
                param: "tile_index".into(),
                reason: "tile_index * tile_frames overflows 64-bit frame offsets".into(),
            }
        })?;
        let samples = self.read_filtered_window(channel, start, tile_frames, filter)?;
        let spec = compute_spectrogram(
            &samples,
            self.source.meta.sample_rate as f64,
            cfg,
            calibration,
            self.source.meta.sample_repr,
        )?;

        let bytes = spec
            .psd_linear
            .len()
            .saturating_mul(8)
            .saturating_add(spec.psd_db_f32.len().saturating_mul(4))
            .saturating_add(spec.freqs_hz.len().saturating_mul(8))
            .saturating_add(spec.times_sec.len().saturating_mul(8))
            .saturating_add(256);
        let arc = Arc::new(spec);
        self.spec_tiles.insert(key, arc.clone(), bytes);
        Ok(arc)
    }

    pub fn invalidate_spectrograms(&self) {
        self.spec_tiles.clear();
    }

    pub fn stats(&self) -> (CacheStats, CacheStats) {
        (self.audio_pages.stats(), self.spec_tiles.stats())
    }
}

fn hash_tile_config(cfg: &SpectrogramConfig, calibration: &CalibrationMode) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{:?}", cfg.window).hash(&mut h);
    cfg.detrend_mean.hash(&mut h);
    cfg.overlap_pct.to_bits().hash(&mut h);
    // Calibration changes psd_db values; its Debug form covers the TF table
    // and sensor chain fields that determine the offset.
    format!("{:?}", calibration).hash(&mut h);
    h.finish()
}

fn hash_filter(filter: Option<ActiveFilterSpec>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match filter {
        None => 0u8.hash(&mut h),
        Some(ActiveFilterSpec::ZeroPhaseFir { band, order }) => {
            1u8.hash(&mut h);
            order.hash(&mut h);
            hash_band(band, &mut h);
        }
        Some(ActiveFilterSpec::ZeroPhaseButterworth { band, order }) => {
            2u8.hash(&mut h);
            order.hash(&mut h);
            hash_band(band, &mut h);
        }
    }
    h.finish()
}

fn hash_band<H: std::hash::Hasher>(band: FilterBand, h: &mut H) {
    use std::hash::Hash;
    match band {
        FilterBand::Lowpass { cutoff_hz } => {
            1u8.hash(h);
            cutoff_hz.to_bits().hash(h);
        }
        FilterBand::Highpass { cutoff_hz } => {
            2u8.hash(h);
            cutoff_hz.to_bits().hash(h);
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            3u8.hash(h);
            low_hz.to_bits().hash(h);
            high_hz.to_bits().hash(h);
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            4u8.hash(h);
            low_hz.to_bits().hash(h);
            high_hz.to_bits().hash(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mipmap::WaveformMipmap;
    use soniclet_core::DiagnosticLog;
    use soniclet_dsp::{design_fir_windowed_sinc, filtfilt_fir};
    use soniclet_io::xwav::write_xwav_i16;
    use std::f64::consts::PI;

    #[test]
    fn byte_bounded_lru_never_exceeds_memory_cap() {
        let lru = ByteBoundedLru::<u32, Vec<u8>>::new(4096);
        for i in 0..20 {
            lru.insert(i, vec![0u8; 1024], 1024);
            assert!(lru.stats().bytes_used <= 4096);
        }
        assert!(lru.stats().evictions >= 16);
    }

    #[test]
    fn halo_paged_filter_matches_full_signal_and_mipmap_works() {
        let path = std::env::temp_dir().join("soniclet_cache_test.wav");
        let fs = 16_000u32;
        let n = 40_000usize;
        let raw_i16: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / fs as f64;
                let s =
                    5000.0 * (2.0 * PI * 1500.0 * t).sin() + 5000.0 * (2.0 * PI * 100.0 * t).sin();
                s.round() as i16
            })
            .collect();
        write_xwav_i16(&path, fs, 1, &raw_i16, None).unwrap();

        let log = DiagnosticLog::new();
        let src = Arc::new(UniversalAudioSource::open(&path, &log).unwrap());

        // 1. Mipmap test
        let mm = WaveformMipmap::build_streaming(&src, 0).unwrap();
        let env = mm.query_envelope(0, n as u64, 100);
        assert_eq!(env.len(), 100);
        assert!(env[50].max > 5000.0);
        assert!(
            mm.query_envelope(n as u64 + 1000, n as u64 + 2000, 10)
                .is_empty(),
            "query beyond end must not repeat the last bucket"
        );

        // 2. Halo-padded paged filtering vs full-signal reference
        let pager = PagedAudioEngine::with_default_budgets(src);
        let band = FilterBand::Highpass { cutoff_hz: 600.0 };
        let order = 64;
        let paged = pager
            .read_filtered_window(
                0,
                15_000,
                4_000,
                Some(ActiveFilterSpec::ZeroPhaseFir { band, order }),
            )
            .unwrap();

        let full_f64: Vec<f64> = raw_i16.iter().map(|&v| v as f64).collect();
        let b = design_fir_windowed_sinc(band, fs as f64, order).unwrap();
        let full_filt = filtfilt_fir(&b, &full_f64);

        let max_err = paged
            .iter()
            .zip(&full_filt[15_000..19_000])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-6,
            "Halo paged filter drifted from full filtfilt by {}",
            max_err
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn lru_oversized_item_does_not_evict_and_zero_budget_caches_nothing() {
        let lru = ByteBoundedLru::<u32, Vec<u8>>::new(4096);
        lru.insert(1, vec![0u8; 1024], 1024);
        lru.insert(2, vec![0u8; 8192], 8192); // larger than whole budget
        assert!(
            lru.get(&1).is_some(),
            "oversized insert evicted existing entry"
        );
        assert!(lru.get(&2).is_none());
        assert!(lru.stats().bytes_used <= 4096);

        let zero = ByteBoundedLru::<u32, Vec<u8>>::new(0);
        zero.insert(1, vec![0u8; 16], 16);
        assert!(zero.get(&1).is_none());
        assert_eq!(zero.stats().bytes_used, 0);
        assert_eq!(zero.stats().max_bytes, 0);
    }
}
