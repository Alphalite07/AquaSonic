#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_thread;
mod engine;

use audio_thread::{AudioWorker, StreamPlayRequest};
use engine::SonicletEngine;
use serde::Serialize;
use soniclet_audio::PlaybackSettings;
use soniclet_detect::DetectionEvent;
use soniclet_io::UniversalAudioSource;
use soniclet_store::{export_detection_clips, SelectionRecord};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{ipc::Response, Manager, State, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;

struct AppState {
    engine: Arc<Mutex<SonicletEngine>>,
    cancel_flag: Arc<AtomicBool>,
    audio: AudioWorker,
    last_recording: Mutex<Option<(Vec<f64>, u32)>>,
}

impl AppState {
    fn new() -> Self {
        let eng = SonicletEngine::new(format!(
            "Native Desktop Tauri v2 ({}-{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
        let cancel_flag = Arc::clone(&eng.cancel_flag);
        Self {
            engine: Arc::new(Mutex::new(eng)),
            cancel_flag,
            audio: AudioWorker::spawn(),
            last_recording: Mutex::new(None),
        }
    }
}

fn lock_engine<'a>(state: &'a State<'a, AppState>) -> Result<std::sync::MutexGuard<'a, SonicletEngine>, String> {
    state
        .engine
        .lock()
        .map_err(|_| "Engine state lock poisoned".to_string())
}

async fn run_engine_blocking<T, F>(state: &State<'_, AppState>, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(&mut SonicletEngine) -> Result<T, String> + Send + 'static,
{
    let arc = Arc::clone(&state.engine);
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = arc
            .lock()
            .map_err(|_| "Engine state lock poisoned".to_string())?;
        f(&mut guard)
    })
    .await
    .map_err(|e| format!("Background DSP task failed: {e}"))?
}

// ============================================================================
// SHARED CONTRACT COMMANDS (100% parity with soniclet-wasm)
// ============================================================================

#[tauri::command]
async fn open_audio_bytes(
    state: State<'_, AppState>,
    name: String,
    bytes: Vec<u8>,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| eng.open_audio_bytes(name, bytes)).await
}

#[tauri::command]
async fn open_audio_path(state: State<'_, AppState>, path: String) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        let p = PathBuf::from(&path);
        let src = UniversalAudioSource::open(&p, &eng.log)
            .map_err(|e| format!("Failed to open '{}': {e}", p.display()))?;
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&path)
            .to_string();
        eng.load_source(name, src)
    })
    .await
}

#[tauri::command]
async fn load_demo_clip(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    demo_index: usize,
) -> Result<String, String> {
    let filename = match demo_index {
        1 => "01_bottlenose_dolphin_dclde2011.wav",
        2 => "02_cape_cod_whale_stereo_dclde2027.flac",
        3 => "03_forest_bird_chorus_maad.ogg",
        other => return Err(format!("Unknown demo clip index {other} (expected 1, 2, or 3)")),
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("assets").join("demo").join(filename));
        candidates.push(res_dir.join("demo").join(filename));
        candidates.push(res_dir.join(filename));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            if let Some(dir) = cur {
                candidates.push(dir.join("assets").join("demo").join(filename));
                candidates.push(dir.join("ui").join("public").join("assets").join("demo").join(filename));
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        for _ in 0..4 {
            if let Some(dir) = cur {
                candidates.push(dir.join("assets").join("demo").join(filename));
                candidates.push(dir.join("ui").join("public").join("assets").join("demo").join(filename));
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("Bundled demo clip '{filename}' not found in resource or workspace directories"))?;

    let fname_owned = filename.to_string();
    run_engine_blocking(&state, move |eng| {
        let src = UniversalAudioSource::open(&found, &eng.log)
            .map_err(|e| format!("Failed to open demo clip '{}': {e}", found.display()))?;
        eng.load_source(fname_owned, src)
    })
    .await
}

#[tauri::command]
fn get_waveform_window(
    state: State<'_, AppState>,
    channel: usize,
    start_sec: f64,
    end_sec: f64,
    bins: usize,
) -> Result<String, String> {
    lock_engine(&state)?.get_waveform_window(channel, start_sec, end_sec, bins)
}

#[tauri::command]
fn close_audio(state: State<'_, AppState>) -> Result<String, String> {
    let _ = state.audio.stop_playback();
    lock_engine(&state)?.close_audio()
}

#[tauri::command]
fn set_calibration(
    state: State<'_, AppState>,
    enabled: bool,
    sensitivity_db: f64,
    preamp_gain_db: f64,
    adc_v_peak: f64,
    medium: Option<String>,
) -> Result<String, String> {
    lock_engine(&state)?.set_calibration(
        enabled,
        sensitivity_db,
        preamp_gain_db,
        adc_v_peak,
        medium,
    )
}

#[tauri::command]
fn load_tf_text(
    state: State<'_, AppState>,
    name: String,
    text: String,
    medium: Option<String>,
) -> Result<String, String> {
    lock_engine(&state)?.load_tf_text(name, text, medium)
}

#[tauri::command]
fn clear_calibration(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.clear_calibration()
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn compute_spectrogram_tile(
    state: State<'_, AppState>,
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
) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| {
        eng.compute_spectrogram_tile(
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
    })
    .await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn compute_transform_tile(
    state: State<'_, AppState>,
    kind: String,
    channel: usize,
    start_sec: f64,
    span_sec: f64,
    nfft: usize,
) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| {
        eng.compute_transform_tile(kind, channel, start_sec, span_sec, nfft)
    })
    .await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn get_playback_pcm(
    state: State<'_, AppState>,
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
) -> Result<Response, String> {
    let bytes = lock_engine(&state)?.get_playback_pcm(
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
    )?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn list_regional_presets(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.list_regional_presets()
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn run_detector(
    state: State<'_, AppState>,
    method: String,
    channel: usize,
    start_sec: f64,
    span_sec: f64,
    low_hz: f64,
    high_hz: f64,
    snr_db: f64,
    shrimp_veto: bool,
    denoise_enabled: bool,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.run_detector(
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
    })
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn run_detector_chunked(
    state: State<'_, AppState>,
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
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.run_detector_chunked(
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
    })
    .await
}

#[tauri::command]
fn export_tpws_mat_bytes(state: State<'_, AppState>) -> Result<Response, String> {
    let bytes = lock_engine(&state)?.export_tpws_mat_bytes()?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn cancel_active_operation(state: State<'_, AppState>) -> Result<String, String> {
    state.cancel_flag.store(true, Ordering::SeqCst);
    Ok("cancelled".into())
}

#[tauri::command]
async fn decimate_audio_wav_bytes(
    state: State<'_, AppState>,
    channel: usize,
    factor: usize,
) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| eng.decimate_audio_wav_bytes(channel, factor)).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn run_live_detector_smoke_test(state: State<'_, AppState>) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| eng.run_live_detector_smoke_test()).await
}

#[tauri::command]
fn compute_selection_metrics(
    state: State<'_, AppState>,
    channel: usize,
    start_sec: f64,
    end_sec: f64,
    low_hz: f64,
    high_hz: f64,
) -> Result<String, String> {
    lock_engine(&state)?.compute_selection_metrics(channel, start_sec, end_sec, low_hz, high_hz)
}

#[tauri::command]
async fn compute_soundscape_and_diel(
    state: State<'_, AppState>,
    channel: usize,
    selections_json: String,
    welch_mode: Option<String>,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.compute_soundscape_and_diel(channel, selections_json, welch_mode)
    })
    .await
}

#[tauri::command]
fn list_flowchart_presets(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.list_flowchart_presets()
}

#[tauri::command]
async fn run_flowchart(
    state: State<'_, AppState>,
    graph_json: String,
    channel: usize,
    start_sec: f64,
    span_sec: f64,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.run_flowchart(graph_json, channel, start_sec, span_sec)
    })
    .await
}

#[tauri::command]
async fn train_ai_model(
    state: State<'_, AppState>,
    arch: String,
    selections_json: String,
    channel: usize,
    epochs: usize,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.train_ai_model(arch, selections_json, channel, epochs)
    })
    .await
}

#[tauri::command]
async fn build_similarity_and_pca(
    state: State<'_, AppState>,
    selections_json: String,
    channel: usize,
    k: usize,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.build_similarity_and_pca(selections_json, channel, k)
    })
    .await
}

#[tauri::command]
fn search_similar(
    state: State<'_, AppState>,
    start_sec: f64,
    end_sec: f64,
    channel: usize,
    top_k: usize,
) -> Result<String, String> {
    lock_engine(&state)?.search_similar(start_sec, end_sec, channel, top_k)
}

#[tauri::command]
fn get_provenance_json(state: State<'_, AppState>) -> Result<String, String> {
    Ok(lock_engine(&state)?.get_provenance_json())
}

#[tauri::command]
fn run_live_self_test(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.run_live_self_test()
}

#[tauri::command]
fn export_certificate_pdf_bytes(state: State<'_, AppState>) -> Result<Response, String> {
    let bytes = lock_engine(&state)?.export_certificate_pdf_bytes();
    Ok(Response::new(bytes))
}

#[tauri::command]
fn export_references_text(state: State<'_, AppState>, format: String) -> Result<String, String> {
    Ok(lock_engine(&state)?.export_references_text(format))
}

#[tauri::command]
fn build_repro_pack_zip_bytes(
    state: State<'_, AppState>,
    selections_json: String,
    settings_json: String,
) -> Result<Response, String> {
    let bytes = lock_engine(&state)?.build_repro_pack_zip_bytes(selections_json, settings_json)?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn export_selections_text(
    state: State<'_, AppState>,
    format: String,
    selections_json: String,
) -> Result<String, String> {
    lock_engine(&state)?.export_selections_text(format, selections_json)
}

#[tauri::command]
fn get_telemetry(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.get_telemetry()
}

#[tauri::command]
fn set_memory_budget(state: State<'_, AppState>, budget_mb: usize) -> Result<String, String> {
    lock_engine(&state)?.set_memory_budget(budget_mb)
}

// ============================================================================
// DESKTOP-ONLY EXTRAS (cpal, Pop-out OS Windows, Workspace/Batch/Clips, Live)
// ============================================================================

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn play_range(
    state: State<'_, AppState>,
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
    loop_playback: Option<bool>,
) -> Result<String, String> {
    let source = {
        let eng = lock_engine(&state)?;
        eng.clone_source_arc()
            .ok_or_else(|| "No audio file loaded".to_string())?
    };
    let end_sec = (start_sec + span_sec.max(0.05)).min(source.meta.duration_sec);
    let settings = PlaybackSettings {
        speed_factor,
        heterodyne_enabled: heterodyne,
        heterodyne_carrier_hz: carrier_hz,
        volume: volume.unwrap_or(0.85),
        ab_bypass,
    };
    state.audio.play_stream(StreamPlayRequest {
        source,
        channel,
        start_sec: start_sec.max(0.0),
        end_sec,
        filter_mode,
        filter_low_hz,
        filter_high_hz,
        shrimp_veto,
        denoise_enabled,
        ab_bypass,
        loop_playback: loop_playback.unwrap_or(false),
        settings,
    })?;
    Ok("playing".into())
}

#[tauri::command]
fn set_playback_volume(state: State<'_, AppState>, volume: f32) -> Result<String, String> {
    state.audio.set_volume(volume)?;
    Ok("ok".into())
}

#[tauri::command]
fn get_playback_state(state: State<'_, AppState>) -> Result<String, String> {
    let snap = state.audio.playback_state()?;
    serde_json::to_string(&snap).map_err(|e| format!("JSON error: {e}"))
}

#[tauri::command]
fn stop_playback(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.stop_playback()?;
    Ok("stopped".into())
}

#[tauri::command]
fn open_popout_window(
    app: tauri::AppHandle,
    kind: String,
    title: String,
    view: Option<String>,
    submode: Option<String>,
    theme: Option<String>,
) -> Result<String, String> {
    let safe_kind: String = kind
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    if safe_kind.is_empty() {
        return Err("Invalid pop-out window kind".into());
    }
    let label = format!("popout-{safe_kind}");
    if let Some(existing) = app.get_webview_window(&label) {
        let _ = existing.set_focus();
        return Ok(label);
    }

    let mut qs = format!("index.html?popout={safe_kind}");
    if let Some(v) = view {
        let sv: String = v.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !sv.is_empty() {
            qs.push_str(&format!("&view={sv}"));
        }
    }
    if let Some(sm) = submode {
        let ssm: String = sm.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !ssm.is_empty() {
            qs.push_str(&format!("&submode={ssm}"));
        }
    }
    if let Some(th) = theme {
        let sth: String = th.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !sth.is_empty() {
            qs.push_str(&format!("&theme={sth}"));
        }
    }

    let url = WebviewUrl::App(PathBuf::from(qs));
    WebviewWindowBuilder::new(&app, &label, url)
        .title(if title.trim().is_empty() {
            format!("Soniclet — {safe_kind}")
        } else {
            title
        })
        .inner_size(1100.0, 720.0)
        .min_inner_size(640.0, 420.0)
        .resizable(true)
        .build()
        .map_err(|e| format!("Failed to open pop-out window '{label}': {e}"))?;
    Ok(label)
}

#[tauri::command]
fn open_bundled_pdf(app: tauri::AppHandle, filename: String) -> Result<String, String> {
    // Reject path traversal components strictly
    let clean = Path::new(&filename)
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Invalid PDF filename".to_string())?;
    if !clean.to_ascii_lowercase().ends_with(".pdf") {
        return Err("Only .pdf documents may be opened via open_bundled_pdf".into());
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = cur {
                candidates.push(dir.join("docs").join(clean));
                candidates.push(dir.join("ui").join("public").join("docs").join(clean));
                candidates.push(dir.join(clean));
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("docs").join(clean));
        candidates.push(res_dir.join(clean));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("docs").join(clean));
        candidates.push(cwd.join("ui").join("public").join("docs").join(clean));
        candidates.push(cwd.join(clean));
    }

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("Bundled PDF '{clean}' not found in executable, resource, or docs directories"))?;
    let path_str = found.to_string_lossy().to_string();
    app.opener()
        .open_path(&path_str, None::<&str>)
        .map_err(|e| format!("Failed to open PDF '{path_str}': {e}"))?;
    Ok(path_str)
}

#[tauri::command]
fn save_workspace_file(path: String, json: String) -> Result<String, String> {
    std::fs::write(&path, json).map_err(|e| format!("Failed to write workspace '{path}': {e}"))?;
    Ok(path)
}

#[tauri::command]
fn load_workspace_file(path: String) -> Result<String, String> {
    std::fs::read_to_string(&path).map_err(|e| format!("Failed to read workspace '{path}': {e}"))
}

#[derive(Debug, Serialize)]
struct BatchFileResult {
    file: String,
    duration_sec: f64,
    detections_count: usize,
    summary: String,
    error: Option<String>,
}

#[tauri::command]
async fn batch_process_folder(folder: String, method: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dir = PathBuf::from(&folder);
        if !dir.is_dir() {
            return Err(format!("Folder does not exist: '{folder}'"));
        }
        let exts = ["wav", "xwav", "flac", "mp3", "ogg", "m4a", "aac", "aiff", "aif"];
        let mut files: Vec<PathBuf> = Vec::new();
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("Failed to read directory '{folder}': {e}"))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                let ok = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| exts.contains(&e.to_ascii_lowercase().as_str()))
                    .unwrap_or(false);
                if ok {
                    files.push(p);
                }
            }
        }
        files.sort();
        run_batch_paths(files, method)
    })
    .await
    .map_err(|e| format!("Batch task failed: {e}"))?
}

#[tauri::command]
async fn batch_process_files(paths: Vec<String>, method: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let files: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        run_batch_paths(files, method)
    })
    .await
    .map_err(|e| format!("Batch task failed: {e}"))?
}

fn run_batch_paths(files: Vec<PathBuf>, method: String) -> Result<String, String> {
    let mut results = Vec::with_capacity(files.len());
    for file_path in files {
        let fname = file_path.display().to_string();
        let mut temp = SonicletEngine::new("BatchProcessor");
        match UniversalAudioSource::open(&file_path, &temp.log) {
            Ok(src) => {
                let dur = src.meta.duration_sec;
                let nyq = (src.meta.sample_rate as f64) * 0.5;
                if let Err(e) = temp.load_source(fname.clone(), src) {
                    results.push(BatchFileResult {
                        file: fname,
                        duration_sec: dur,
                        detections_count: 0,
                        summary: String::new(),
                        error: Some(e),
                    });
                    continue;
                }
                match temp.run_detector_chunked(
                    method.clone(),
                    0,
                    0.0,
                    dur.min(120.0),
                    50.0_f64.min(nyq * 0.2),
                    (nyq * 0.9).max(500.0),
                    6.0,
                    false,
                    false,
                    true,
                    None,
                ) {
                    Ok(json) => {
                        let parsed: Result<engine::DetectorRunResponse, _> =
                            serde_json::from_str(&json);
                        match parsed {
                            Ok(r) => results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: r.detections.len(),
                                summary: r.summary,
                                error: None,
                            }),
                            Err(e) => results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: 0,
                                summary: String::new(),
                                error: Some(e.to_string()),
                            }),
                        }
                    }
                    Err(e) => results.push(BatchFileResult {
                        file: fname,
                        duration_sec: dur,
                        detections_count: 0,
                        summary: String::new(),
                        error: Some(e),
                    }),
                }
            }
            Err(e) => results.push(BatchFileResult {
                file: fname,
                duration_sec: 0.0,
                detections_count: 0,
                summary: String::new(),
                error: Some(e.to_string()),
            }),
        }
    }
    serde_json::to_string(&results).map_err(|e| e.to_string())
}

#[tauri::command]
fn generate_clips_to_dir(
    state: State<'_, AppState>,
    out_dir: String,
    selections_json: String,
    pad_sec: f64,
) -> Result<String, String> {
    let eng = lock_engine(&state)?;
    let pager = eng
        .pager
        .as_ref()
        .ok_or_else(|| "No audio file loaded".to_string())?;
    let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
        .map_err(|e| format!("Invalid selections JSON: {e}"))?;
    let sr = pager.source.meta.sample_rate as f64;
    let total_dur = pager.source.meta.duration_sec;
    let pad = pad_sec.clamp(0.0, 5.0);

    // Read ONLY each selection's individual [begin - pad, end + pad] window (O(1) RAM even on 50 GB files!)
    let mut out_paths: Vec<String> = Vec::with_capacity(selections.len());
    for s in &selections {
        let w_start = (s.begin_time_sec - pad).max(0.0);
        let w_end = (s.end_time_sec + pad).min(total_dur).max(w_start + 0.02);
        let start_frame = (w_start * sr).floor() as u64;
        let frame_count = (((w_end - w_start) * sr).ceil() as usize).clamp(1, 1_500_000);
        let samples = pager
            .read_cached_window(0, start_frame, frame_count)
            .map_err(|e| format!("Failed reading clip window: {e}"))?;
        let rel_ev = DetectionEvent {
            start_sec: (s.begin_time_sec - w_start).max(0.0),
            end_sec: (s.end_time_sec - w_start).max(0.02),
            low_freq_hz: s.low_freq_hz,
            high_freq_hz: s.high_freq_hz,
            peak_freq_hz: s.peak_freq_hz,
            snr_db: 0.0,
            confidence: s.confidence,
            label: s.label.clone(),
            detector: s.detector_source.clone(),
            notes: s.notes.clone(),
        };
        let paths = export_detection_clips(&samples, sr, &[rel_ev], Path::new(&out_dir), 0.0)
            .map_err(|e| format!("Clip export failed: {e}"))?;
        for p in paths {
            out_paths.push(p.display().to_string());
        }
    }
    serde_json::to_string(&out_paths).map_err(|e| e.to_string())
}

#[tauri::command]
fn start_live_capture(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.start_live_capture(15)
}

#[tauri::command]
fn stop_live_capture(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.stop_live_capture()?;
    Ok("stopped".into())
}

#[tauri::command]
fn poll_live_frame(state: State<'_, AppState>) -> Result<String, String> {
    let snap = state.audio.poll_live_frame()?;
    serde_json::to_string(&snap).map_err(|e| e.to_string())
}

#[tauri::command]
fn start_live_recording(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.start_live_recording()?;
    Ok("recording".into())
}

#[tauri::command]
fn stop_live_recording(state: State<'_, AppState>) -> Result<String, String> {
    let (samples, sr) = state.audio.stop_live_recording_and_take()?;
    let dur_sec = samples.len() as f64 / sr.max(1) as f64;
    let count = samples.len();
    *state
        .last_recording
        .lock()
        .map_err(|_| "Recording lock poisoned".to_string())? = Some((samples, sr));
    serde_json::to_string(&serde_json::json!({
        "sample_rate": sr,
        "samples": count,
        "duration_sec": dur_sec,
    }))
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn save_live_recording_wav(state: State<'_, AppState>, path: String) -> Result<String, String> {
    let guard = state
        .last_recording
        .lock()
        .map_err(|_| "Recording lock poisoned".to_string())?;
    let (samples, sr) = guard
        .as_ref()
        .ok_or_else(|| "No recorded audio buffer available to save".to_string())?;
    state
        .audio
        .save_recorded_wav(PathBuf::from(&path), samples.clone(), *sr)?;
    Ok(path)
}

#[tauri::command]
fn load_live_recording_to_workspace(
    state: State<'_, AppState>,
    name: Option<String>,
) -> Result<String, String> {
    let guard = state
        .last_recording
        .lock()
        .map_err(|_| "Recording lock poisoned".to_string())?;
    let (samples, sr) = guard
        .as_ref()
        .ok_or_else(|| "No recorded audio buffer available".to_string())?;
    // Encode as in-memory 16-bit PCM WAV bytes and open in engine
    let n = samples.len();
    let data_bytes = (n * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &v in samples {
        let q = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    let clip_name = name.unwrap_or_else(|| "live_capture.wav".into());
    lock_engine(&state)?.open_audio_bytes(clip_name, wav)
}

fn install_crash_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let log_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("soniclet_logs")))
            .unwrap_or_else(|| PathBuf::from("soniclet_logs"));
        let _ = std::fs::create_dir_all(&log_dir);
        let ts = chrono::Utc::now().format("%Y%m%d-%H%M%S");
        let path = log_dir.join(format!("crash-{ts}.log"));
        let msg = format!(
            "Soniclet v1.0.0 Panic Report ({})\n{}\n",
            chrono::Utc::now().to_rfc3339(),
            info
        );
        let _ = std::fs::write(&path, msg);
    }));
}

fn main() {
    install_crash_panic_hook();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            open_audio_bytes,
            open_audio_path,
            load_demo_clip,
            get_waveform_window,
            close_audio,
            set_calibration,
            load_tf_text,
            clear_calibration,
            compute_spectrogram_tile,
            compute_transform_tile,
            get_playback_pcm,
            list_regional_presets,
            run_detector,
            run_detector_chunked,
            export_tpws_mat_bytes,
            cancel_active_operation,
            decimate_audio_wav_bytes,
            run_live_detector_smoke_test,
            compute_selection_metrics,
            compute_soundscape_and_diel,
            list_flowchart_presets,
            run_flowchart,
            train_ai_model,
            build_similarity_and_pca,
            search_similar,
            get_provenance_json,
            run_live_self_test,
            export_certificate_pdf_bytes,
            export_references_text,
            build_repro_pack_zip_bytes,
            export_selections_text,
            get_telemetry,
            set_memory_budget,
            play_range,
            set_playback_volume,
            get_playback_state,
            stop_playback,
            open_popout_window,
            open_bundled_pdf,
            save_workspace_file,
            load_workspace_file,
            batch_process_folder,
            batch_process_files,
            generate_clips_to_dir,
            start_live_capture,
            stop_live_capture,
            poll_live_frame,
            start_live_recording,
            stop_live_recording,
            save_live_recording_wav,
            load_live_recording_to_workspace,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Soniclet desktop application");
}
