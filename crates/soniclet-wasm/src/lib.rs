pub mod engine;

use engine::SonicletEngine;
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

/// Browser WebAssembly bridge for Soniclet v1.0.0 (2027) — exact contract parity with Tauri v2 IPC.
#[wasm_bindgen]
pub struct SonicletWasmEngine {
    inner: SonicletEngine,
}

impl Default for SonicletWasmEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl SonicletWasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: SonicletEngine::new("WebAssembly (soniclet-wasm)"),
        }
    }

    pub fn open_audio_bytes(&mut self, name: String, bytes: Vec<u8>) -> Result<String, JsValue> {
        self.inner
            .open_audio_bytes(name, bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_waveform_window(
        &self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        bins: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .get_waveform_window(channel, start_sec, end_sec, bins)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn close_audio(&mut self) -> Result<String, JsValue> {
        self.inner
            .close_audio()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn set_calibration(
        &mut self,
        enabled: bool,
        sensitivity_db: f64,
        preamp_gain_db: f64,
        adc_v_peak: f64,
        medium: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .set_calibration(enabled, sensitivity_db, preamp_gain_db, adc_v_peak, medium)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_tf_text(
        &mut self,
        name: String,
        text: String,
        medium: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .load_tf_text(name, text, medium)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn clear_calibration(&mut self) -> Result<String, JsValue> {
        self.inner
            .clear_calibration()
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_spectrogram_tile(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
        window_len: Option<usize>,
        overlap_pct: f64,
        window_kind: String,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        denoise_strength: f64,
        ab_bypass: bool,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .compute_spectrogram_tile(
                channel,
                start_sec,
                span_sec,
                nfft,
                window_len,
                overlap_pct,
                window_kind,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                denoise_strength,
                ab_bypass,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn compute_transform_tile(
        &mut self,
        kind: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .compute_transform_tile(kind, channel, start_sec, span_sec, nfft)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_playback_pcm(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        speed_factor: f64,
        heterodyne: bool,
        carrier_hz: f64,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        ab_bypass: bool,
        volume: Option<f32>,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .get_playback_pcm(
                channel,
                start_sec,
                span_sec,
                speed_factor,
                heterodyne,
                carrier_hz,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                ab_bypass,
                volume,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn list_regional_presets(&self) -> Result<String, JsValue> {
        self.inner
            .list_regional_presets()
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_detector(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
    ) -> Result<String, JsValue> {
        self.inner
            .run_detector(
                method,
                channel,
                start_sec,
                span_sec,
                low_hz,
                high_hz,
                snr_db,
                shrimp_veto,
                denoise_enabled,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_selection_metrics(
        &mut self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_selection_metrics(channel, start_sec, end_sec, low_hz, high_hz)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_soundscape_and_diel(
        &mut self,
        channel: usize,
        selections_json: String,
        welch_mode: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_soundscape_and_diel(channel, selections_json, welch_mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn list_flowchart_presets(&self) -> Result<String, JsValue> {
        self.inner
            .list_flowchart_presets()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn run_flowchart(
        &mut self,
        graph_json: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .run_flowchart(graph_json, channel, start_sec, span_sec)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn train_ai_model(
        &mut self,
        arch: String,
        selections_json: String,
        channel: usize,
        epochs: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .train_ai_model(arch, selections_json, channel, epochs)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn build_similarity_and_pca(
        &mut self,
        selections_json: String,
        channel: usize,
        k: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .build_similarity_and_pca(selections_json, channel, k)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn search_similar(
        &mut self,
        start_sec: f64,
        end_sec: f64,
        channel: usize,
        top_k: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .search_similar(start_sec, end_sec, channel, top_k)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_provenance_json(&self) -> String {
        self.inner.get_provenance_json()
    }

    pub fn run_live_self_test(&mut self) -> Result<String, JsValue> {
        self.inner
            .run_live_self_test()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn export_certificate_pdf_bytes(&mut self) -> Uint8Array {
        let bytes = self.inner.export_certificate_pdf_bytes();
        Uint8Array::from(bytes.as_slice())
    }

    pub fn export_references_text(&self, format: String) -> String {
        self.inner.export_references_text(format)
    }

    pub fn build_repro_pack_zip_bytes(
        &mut self,
        selections_json: String,
        settings_json: String,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .build_repro_pack_zip_bytes(selections_json, settings_json)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn export_selections_text(
        &self,
        format: String,
        selections_json: String,
    ) -> Result<String, JsValue> {
        self.inner
            .export_selections_text(format, selections_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_telemetry(&self) -> Result<String, JsValue> {
        self.inner
            .get_telemetry()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn set_memory_budget(&mut self, budget_mb: usize) -> Result<String, JsValue> {
        self.inner
            .set_memory_budget(budget_mb)
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_playback_pcm_chunk(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        speed_factor: f64,
        heterodyne: bool,
        carrier_hz: f64,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        ab_bypass: bool,
        volume: Option<f32>,
        locked_dc: Option<f64>,
        locked_peak: Option<f64>,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .get_playback_pcm_chunk(
                channel,
                start_sec,
                span_sec,
                speed_factor,
                heterodyne,
                carrier_hz,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                ab_bypass,
                volume,
                locked_dc,
                locked_peak,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_detector_chunked(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        full_file: bool,
        params_json: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .run_detector_chunked(
                method,
                channel,
                start_sec,
                span_sec,
                low_hz,
                high_hz,
                snr_db,
                shrimp_veto,
                denoise_enabled,
                full_file,
                params_json,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn export_tpws_mat_bytes(&self) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .export_tpws_mat_bytes()
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn cancel_active_operation(&self) {
        self.inner.cancel_active_operation();
    }

    pub fn decimate_audio_wav_bytes(
        &mut self,
        channel: usize,
        factor: usize,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .decimate_audio_wav_bytes(channel, factor)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn run_live_detector_smoke_test(&mut self) -> Result<String, JsValue> {
        self.inner
            .run_live_detector_smoke_test()
            .map_err(|e| JsValue::from_str(&e))
    }
}
