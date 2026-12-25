import { DEMO_CLIPS } from '../data/presets';
import type {
  AiTrainResult,
  AudioSummary,
  BearingTrackPoint,
  CalibrationState,
  ClickQaItem,
  DetectorHit,
  DetectorRunOutput,
  DspParams,
  FlowchartRunOutput,
  HubTabId,
  LiveFrameData,
  Localization2DInfo,
  ReefSnapEcology,
  ReferenceItem,
  RustFlowGraph,
  SelectionRow,
  SelfTestReport,
  SoundscapeResult,
  SpectrogramTile,
  SpermIpiInfo,
  SubModeId,
  ThemeId,
  ViewId,
  WaveformData,
} from '../types/soniclet';

export interface UrlLaunchConfig {
  welcome?: boolean;
  demo?: 1 | 2 | 3;
  view?: ViewId;
  submode?: SubModeId;
  hubtab?: HubTabId;
  theme?: ThemeId;
  autorun?: boolean;
  popout?: string;
}

export function parseUrlLaunchConfig(): UrlLaunchConfig {
  const params = new URLSearchParams(window.location.search);
  const cfg: UrlLaunchConfig = {};
  if (params.get('welcome') === '1') cfg.welcome = true;
  const demo = Number(params.get('demo'));
  if (demo === 1 || demo === 2 || demo === 3) cfg.demo = demo;
  const view = params.get('view') as ViewId | null;
  if (view) cfg.view = view;
  const submode = params.get('submode') as SubModeId | null;
  if (submode) cfg.submode = submode;
  const hubtab = Number(params.get('hubtab'));
  if (hubtab >= 1 && hubtab <= 4) cfg.hubtab = hubtab as HubTabId;
  const theme = params.get('theme') as ThemeId | null;
  if (theme && ['obsidian', 'ocean', 'daylight', 'night'].includes(theme)) {
    cfg.theme = theme;
  }
  if (params.get('autorun') === '1') cfg.autorun = true;
  const popout = params.get('popout');
  if (popout) cfg.popout = popout;
  return cfg;
}

/** Convert Tauri Response (ArrayBuffer | Uint8Array | number[]) or WASM Uint8Array to a clean aligned ArrayBuffer. */
function toAlignedArrayBuffer(raw: ArrayBuffer | Uint8Array | number[]): ArrayBuffer {
  if (raw instanceof ArrayBuffer) {
    return raw;
  }
  if (raw instanceof Uint8Array) {
    const copy = new Uint8Array(raw.byteLength);
    copy.set(raw);
    return copy.buffer;
  }
  if (Array.isArray(raw)) {
    const u8 = new Uint8Array(raw);
    return u8.buffer;
  }
  throw new Error('Unexpected binary payload type from backend');
}

/** Decode Soniclet's 48-byte LE binary tile header + Float32Array payload */
export function decodeBinaryTile(buffer: ArrayBuffer): SpectrogramTile {
  if (buffer.byteLength < 48) {
    throw new Error(`Invalid binary tile: expected >= 48 bytes, got ${buffer.byteLength}`);
  }
  const view = new DataView(buffer);
  const cols = view.getUint32(0, true);
  const rows = view.getUint32(4, true);
  const tStart = view.getFloat64(8, true);
  const tEnd = view.getFloat64(16, true);
  const fMin = view.getFloat64(24, true);
  const fMax = view.getFloat64(32, true);
  const computeMs = view.getFloat64(40, true);
  const expectedBytes = 48 + cols * rows * 4;
  if (buffer.byteLength < expectedBytes) {
    throw new Error(
      `Truncated binary tile: expected ${expectedBytes} bytes for ${cols}x${rows}, got ${buffer.byteLength}`,
    );
  }
  const data = new Float32Array(buffer, 48, cols * rows);
  return { cols, rows, tStart, tEnd, fMin, fMax, computeMs, data };
}

/** Encode mono Float32Array [-1, 1] into a standard 16-bit PCM WAV file */
export function encodeWavMono16(samples: Float32Array, sampleRate: number): Uint8Array {
  const n = samples.length;
  const dataBytes = n * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  dv.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVEfmt ');
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, Math.round(sampleRate), true);
  dv.setUint32(28, Math.round(sampleRate) * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, 'data');
  dv.setUint32(40, dataBytes, true);
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    dv.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
  }
  return new Uint8Array(buf);
}

interface RustAudioSessionInfo {
  name: string;
  sample_rate: number;
  num_channels: number;
  duration_sec: number;
  total_frames: number;
  container: string;
  is_lossy: boolean;
  bits_per_sample?: number | null;
  start_utc?: string | null;
  coastal_reef_impulse_rate_hz?: number;
  excess_kurtosis_2_20khz?: number;
  snaps_per_min?: number;
  vessel_floor_db?: number;
  recommended_shrimp_veto?: boolean;
  sample_repr?: string;
  health_notes?: string[];
  waveform_min?: number[];
  waveform_max?: number[];
  minimap_rms?: number[];
  compute_ms?: number;
}

interface RustWaveformWindowResponse {
  t_start: number;
  t_end: number;
  min: number[];
  max: number[];
  rms: number[];
}

interface RustReefSnapEcology {
  timestamps_sec: number[];
  snaps_per_min_series: number[];
  mean_snaps_per_min: number;
  reef_spl_2_20khz_db: number;
  excess_kurtosis_2_20khz: number;
  day_db: number | null;
  night_db: number | null;
  day_night_shift_db: number;
  crepuscular_index: number;
}

interface RustClassifiedClick {
  click: {
    peak_time_sec: number;
    peak_freq_hz: number;
    pk_pk_amplitude: number;
    event: {
      snr_db: number;
      confidence: number;
    };
  };
  species_class: string;
  sweep_rate_khz_per_ms: number;
  train_id?: number | null;
  ici_ms?: number | null;
}

interface RustDetectorRunResponse {
  detections: Array<{
    start_sec: number;
    end_sec: number;
    low_freq_hz: number;
    high_freq_hz: number;
    peak_freq_hz?: number | null;
    snr_db: number;
    confidence: number;
    label: string;
    detector: string;
    notes: string;
  }>;
  classified_clicks?: RustClassifiedClick[];
  click_waveforms?: number[][];
  click_spectra_db?: number[][];
  click_freqs_khz?: number[];
  vetoed_shrimp_count?: number;
  sperm_ipi?: {
    ipi_ms: number;
    body_length_m: number;
    confidence: number;
    click_count: number;
  } | null;
  reef_ecology?: RustReefSnapEcology | null;
  bearings_deg?: Array<{ time_sec: number; bearing_deg: number; confidence: number; label: string }>;
  localization_2d?: {
    x_m: number;
    y_m: number;
    residual_ms: number;
    converged: boolean;
    iterations: number;
  } | null;
  compute_ms: number;
  summary: string;
}

interface RustSoundscapeDielResponse {
  percentiles: {
    freqs_hz: number[];
    l05_db: number[];
    l10_db: number[];
    l50_db: number[];
    l90_db: number[];
    l95_db: number[];
  };
  hms_bins: Array<{
    center_hz: number;
    low_hz?: number;
    high_hz?: number;
    level_db: number;
    center_freq_hz?: number;
    psd_db?: number;
  }>;
  fin_whale: {
    index_db: number[];
  };
  ecoacoustic?: {
    aci: number;
    adi: number;
    aei: number;
    bi: number;
    ndsi: number;
  };
  diel: {
    hourly_counts: number[];
  };
  reef_ecology?: RustReefSnapEcology;
  welch_mode?: string;
  welch_freqs_hz?: number[];
  welch_psd_db?: number[];
  compute_ms: number;
}

interface RustSelectionMetricsResponse {
  metrics: {
    peak_freq_hz: number;
    snr_db?: number;
    spl_rms_db?: number;
    center_freq_hz?: number;
    bw_90_hz?: number;
  };
  compute_ms: number;
}

interface RustFlowchartRunResponse {
  node_reports: Array<{
    node_id: number;
    title: string;
    elapsed_ms: number;
    items_produced: number;
    status: string;
  }>;
  detections: Array<{
    start_sec: number;
    end_sec: number;
    low_freq_hz: number;
    high_freq_hz: number;
    peak_freq_hz?: number | null;
    snr_db: number;
    confidence: number;
    label: string;
    detector: string;
    notes: string;
  }>;
  classified_clicks: unknown[];
  bearings_time_deg: Array<[number, number, string]>;
  compute_ms: number;
}

interface RustAiTrainResponse {
  arch: string;
  labels: string[];
  history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    train_acc: number;
    val_acc: number;
  }>;
  report: {
    accuracy: number;
    macro_f1: number;
    confusion_matrix: number[][];
  };
  cluster_pts: Array<{
    id: number;
    label: string;
    x: number;
    y: number;
    cluster: number;
    start_sec?: number;
  }>;
  compute_ms: number;
}

interface RustTelemetrySnapshot {
  cache_used_mb: number;
  total_budget_mb: number;
  system_ram_mb: number;
  last_dsp_ms: number;
  renderer: string;
}

interface WasmEngineHandle {
  open_audio_bytes: (name: string, bytes: Uint8Array) => string;
  close_audio: () => string;
  set_calibration: (
    enabled: boolean,
    sensitivity_db: number,
    preamp_gain_db: number,
    adc_v_peak: number,
    medium?: string,
  ) => string;
  load_tf_text: (name: string, text: string, medium?: string) => string;
  clear_calibration: () => string;
  get_waveform_window: (channel: number, start_sec: number, end_sec: number, bins: number) => string;
  compute_spectrogram_tile: (
    channel: number,
    start_sec: number,
    span_sec: number,
    nfft: number,
    window_len: number | undefined,
    overlap_pct: number,
    window_kind: string,
    filter_mode: string,
    filter_low_hz: number,
    filter_high_hz: number,
    shrimp_veto: boolean,
    denoise_enabled: boolean,
    denoise_strength: number,
    ab_bypass: boolean,
  ) => Uint8Array;
  compute_transform_tile: (
    kind: string,
    channel: number,
    start_sec: number,
    span_sec: number,
    nfft: number,
  ) => Uint8Array;
  get_playback_pcm: (
    channel: number,
    start_sec: number,
    span_sec: number,
    speed_factor: number,
    heterodyne: boolean,
    carrier_hz: number,
    filter_mode: string,
    filter_low_hz: number,
    filter_high_hz: number,
    shrimp_veto: boolean,
    denoise_enabled: boolean,
    ab_bypass: boolean,
    volume?: number,
  ) => Uint8Array;
  run_detector: (
    method: string,
    channel: number,
    start_sec: number,
    span_sec: number,
    low_hz: number,
    high_hz: number,
    snr_db: number,
    shrimp_veto: boolean,
    denoise_enabled: boolean,
  ) => string;
  compute_selection_metrics: (
    channel: number,
    start_sec: number,
    end_sec: number,
    low_hz: number,
    high_hz: number,
  ) => string;
  compute_soundscape_and_diel: (
    channel: number,
    selections_json: string,
    welch_mode?: string,
  ) => string;
  list_flowchart_presets: () => string;
  run_flowchart: (
    graph_json: string,
    channel: number,
    start_sec: number,
    span_sec: number,
  ) => string;
  train_ai_model: (
    arch: string,
    selections_json: string,
    channel: number,
    epochs: number,
  ) => string;
  build_similarity_and_pca: (selections_json: string, channel: number, k: number) => string;
  search_similar: (start_sec: number, end_sec: number, channel: number, top_k: number) => string;
  get_provenance_json: () => string;
  run_live_self_test: () => string;
  export_certificate_pdf_bytes: () => Uint8Array;
  export_references_text: (format: string) => string;
  build_repro_pack_zip_bytes: (selections_json: string, settings_json: string) => Uint8Array;
  export_selections_text: (format: string, selections_json: string) => string;
  get_telemetry: () => string;
  set_memory_budget: (budget_mb: number) => string;
  get_playback_pcm_chunk?: (
    channel: number,
    start_sec: number,
    span_sec: number,
    speed_factor: number,
    heterodyne: boolean,
    carrier_hz: number,
    filter_mode: string,
    filter_low_hz: number,
    filter_high_hz: number,
    shrimp_veto: boolean,
    denoise_enabled: boolean,
    ab_bypass: boolean,
    volume?: number,
    locked_dc?: number,
    locked_peak?: number,
  ) => Uint8Array;
  run_detector_chunked: (
    method: string,
    channel: number,
    start_sec: number,
    span_sec: number,
    low_hz: number,
    high_hz: number,
    snr_db: number,
    shrimp_veto: boolean,
    denoise_enabled: boolean,
    full_file: boolean,
    params_json?: string,
  ) => string;
  export_tpws_mat_bytes?: () => Uint8Array;
  cancel_active_operation: () => void;
  decimate_audio_wav_bytes: (channel: number, factor: number) => Uint8Array;
  run_live_detector_smoke_test: () => string;
}

function mapReefEcology(r: RustReefSnapEcology): ReefSnapEcology {
  return {
    timestampsSec: r.timestamps_sec ?? [],
    snapsPerMinSeries: r.snaps_per_min_series ?? [],
    meanSnapsPerMin: Number.isFinite(r.mean_snaps_per_min) ? r.mean_snaps_per_min : 0,
    reefSpl2To20kHzDb: Number.isFinite(r.reef_spl_2_20khz_db) ? r.reef_spl_2_20khz_db : -120,
    excessKurtosis2To20kHz: Number.isFinite(r.excess_kurtosis_2_20khz) ? r.excess_kurtosis_2_20khz : 0,
    dayDb: r.day_db !== null && Number.isFinite(r.day_db) ? r.day_db : null,
    nightDb: r.night_db !== null && Number.isFinite(r.night_db) ? r.night_db : null,
    dayNightShiftDb: Number.isFinite(r.day_night_shift_db) ? r.day_night_shift_db : 0,
    crepuscularIndex: Number.isFinite(r.crepuscular_index) ? r.crepuscular_index : 0,
  };
}

export function mapDetectorMethodName(detectorLabel: string): string {
  const s = detectorLabel.toLowerCase();
  if (s === 'xcorr_blue_bcall' || s.includes('blue_bcall') || s.includes('b-call')) return 'xcorr_blue_bcall';
  if (s === 'xcorr_fish') return 'xcorr_fish';
  if (s === 'click_template' || s.includes('matched-template') || s.includes('template_click')) return 'click_template';
  if (s === 'cti' || s.includes('click_train') || s.includes('click train')) return 'cti';
  if (s === 'chinese_whispers' || s.includes('whispers') || s === 'cw_cluster') return 'chinese_whispers';
  if (s === 'xcorr' || s.includes('xcorr') || s.includes('template')) return 'xcorr';
  if (s === 'beamformer' || s.includes('beamform') || s.includes('localize')) return 'beamformer';
  if (s.includes('reef') || s.includes('shrimp')) return 'reef_snap';
  if (s.includes('rocca')) return 'rocca';
  if (s.includes('whistle')) return 'whistle';
  if (s.includes('nbhf') || s.includes('porpoise')) return 'nbhf';
  if (s.includes('beaked')) return 'beaked';
  if (s.includes('click_classifier') || s.includes('pamguard_click')) return 'click_classifier';
  if (s.includes('spice') || s.includes('click')) return 'spice';
  if (s.includes('sperm') || s.includes('ipi')) return 'sperm_ipi';
  if (s.includes('fin')) return 'fin_whale';
  if (s.includes('right') || s.includes('upsweep') || s.includes('upcall')) return 'right_whale';
  if (s.includes('airgun')) return 'airgun';
  if (s.includes('ship') || s.includes('vessel')) return 'ship';
  if (s.includes('fish')) return 'fish_chorus';
  if (s.includes('gpl')) return 'gpl';
  if (s.includes('bearing') || s.includes('tdoa')) return 'bearing';
  if (s.includes('vad')) return 'vad';
  return 'bled';
}

function toRustSelectionRecords(selections: SelectionRow[], sourceName: string) {
  return selections.map((s, idx) => ({
    id: idx + 1,
    deployment_id: 'session',
    source_file: sourceName || 'session',
    channel: (s.channel ?? 0) + 1,
    begin_time_sec: s.beginTimeSec,
    end_time_sec: s.endTimeSec,
    low_freq_hz: s.lowFreqHz,
    high_freq_hz: s.highFreqHz,
    label: s.species && s.species !== 'Unassigned' ? s.species : s.label,
    confidence: s.confidence,
    detector_source: s.source,
    review_status:
      s.status === 'accepted' ? 'Accepted' : s.status === 'rejected' ? 'Rejected' : 'Unreviewed',
    spl_rms_db: s.snrDb,
    peak_freq_hz: s.peakFreqHz,
    notes: s.notes ?? '',
    created_utc: new Date().toISOString(),
  }));
}

const WASM_MAX_FILE_BYTES = 150 * 1024 * 1024;

export class SonicBackend {
  public readonly isTauri: boolean;
  public onError?: (source: string, message: string) => void;

  private wasmEngine: WasmEngineHandle | null = null;
  private initPromise: Promise<void> | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: AudioBufferSourceNode | null = null;
  private activeWebSources: AudioBufferSourceNode[] = [];
  private webChunkTimer: number | null = null;
  private playSessionId = 0;
  private gainNode: GainNode | null = null;
  private summary: AudioSummary | null = null;

  private playing = false;
  private paused = false;
  private pausedAtSec = 0;
  private playStartCtxTime = 0;
  private playStartWallMs = 0;
  private playStartOffsetSec = 0;
  private playEndSec = 0;
  private playSpeed = 1.0;
  private playLoop = false;
  private playChannel = 0;
  private lastPlayParams: DspParams | null = null;
  private lastOnEnded?: () => void;
  private tauriPlayTimer: number | null = null;

  constructor() {
    this.isTauri =
      typeof window !== 'undefined' &&
      Boolean((window as unknown as Record<string, unknown>).__TAURI_INTERNALS__);
  }

  public get engineMode(): 'tauri' | 'wasm' | 'web-dsp' {
    if (this.isTauri) return 'tauri';
    if (this.wasmEngine) return 'wasm';
    return 'web-dsp';
  }

  public isPlaybackPaused(): boolean {
    return this.paused;
  }

  public reportError(source: string, err: unknown): Error {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`[Soniclet:${source}]`, err);
    this.onError?.(source, msg);
    return err instanceof Error ? err : new Error(msg);
  }

  public async init(): Promise<void> {
    if (this.isTauri || this.wasmEngine) return;
    if (this.initPromise) {
      await this.initPromise;
      return;
    }
    this.initPromise = (async () => {
      try {
        const wasmUrl = new URL('./wasm/soniclet_wasm.js', window.location.href).href;
        const mod = await import(/* @vite-ignore */ wasmUrl);
        if (mod && typeof mod.default === 'function') {
          await mod.default();
        }
        if (mod && typeof mod.SonicletWasmEngine === 'function') {
          this.wasmEngine = new mod.SonicletWasmEngine() as WasmEngineHandle;
        } else {
          throw new Error('SonicletWasmEngine export missing from soniclet_wasm.js');
        }
      } catch (err) {
        this.wasmEngine = null;
        this.initPromise = null;
        this.reportError('WASM Init', err);
      }
    })();
    await this.initPromise;
  }

  private async invokeTauri<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
    const core = await import('@tauri-apps/api/core');
    return core.invoke<T>(cmd, args);
  }

  private requireWasm(): WasmEngineHandle {
    if (!this.wasmEngine) {
      throw new Error('Soniclet WASM engine is not initialized');
    }
    return this.wasmEngine;
  }

  private ensureAudioContext(): AudioContext {
    if (!this.audioCtx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new AC();
    }
    if (this.audioCtx.state === 'suspended') {
      void this.audioCtx.resume().catch((err) => this.reportError('AudioContext', err));
    }
    return this.audioCtx;
  }

  public getCurrentSummary(): AudioSummary | null {
    return this.summary;
  }

  private parseRustSessionInfo(
    rawJson: string,
    path: string,
    demoIndex?: 1 | 2 | 3,
  ): AudioSummary {
    const info = JSON.parse(rawJson) as RustAudioSessionInfo;
    const summary: AudioSummary = {
      id: demoIndex ? `demo-${demoIndex}` : `audio-${Date.now()}`,
      name: info.name,
      path,
      format: info.container || path.split('.').pop()?.toUpperCase() || 'AUDIO',
      sampleRateHz: info.sample_rate,
      channels: info.num_channels,
      totalSamples: info.total_frames,
      durationSec: info.duration_sec,
      bitDepth: info.bits_per_sample ?? 16,
      demoIndex,
      excessKurtosis2To20kHz: info.excess_kurtosis_2_20khz,
      snapsPerMin: info.snaps_per_min,
      coastalReefImpulseRateHz: info.coastal_reef_impulse_rate_hz,
      recommendedShrimpVeto: info.recommended_shrimp_veto,
      vesselFloorDb: info.vessel_floor_db,
      healthNotes: info.health_notes,
      sampleRepr: info.sample_repr,
      waveformMin: info.waveform_min,
      waveformMax: info.waveform_max,
      minimapRms: info.minimap_rms,
    };
    this.summary = summary;
    return summary;
  }

  public async openAudioPath(path: string): Promise<AudioSummary> {
    this.stopPlayback();
    try {
      const rawJson = await this.invokeTauri<string>('open_audio_path', { path });
      return this.parseRustSessionInfo(rawJson, path);
    } catch (err) {
      throw this.reportError('OpenAudioPath', err);
    }
  }

  public async openNativeFileDialog(): Promise<AudioSummary | null> {
    if (!this.isTauri) return null;
    try {
      const dialog = await import('@tauri-apps/plugin-dialog');
      const selected = await dialog.open({
        multiple: false,
        filters: [
          {
            name: 'Bioacoustic Audio & LTSA',
            extensions: ['wav', 'flac', 'ogg', 'mp3', 'xwav', 'ltsa', 'sud', 'hrp', 'aiff', 'm4a'],
          },
        ],
      });
      if (!selected || typeof selected !== 'string') return null;
      return await this.openAudioPath(selected);
    } catch (err) {
      throw this.reportError('OpenFileDialog', err);
    }
  }

  public async openNativeFolderDialog(): Promise<string | null> {
    if (!this.isTauri) return null;
    try {
      const dialog = await import('@tauri-apps/plugin-dialog');
      const selected = await dialog.open({ directory: true, multiple: false });
      return typeof selected === 'string' ? selected : null;
    } catch (err) {
      throw this.reportError('OpenFolderDialog', err);
    }
  }

  public async loadDemoClip(demoIndex: 1 | 2 | 3): Promise<AudioSummary> {
    const clip = DEMO_CLIPS.find((c) => c.index === demoIndex) ?? DEMO_CLIPS[0];
    this.stopPlayback();

    if (this.isTauri) {
      try {
        const rawJson = await this.invokeTauri<string>('load_demo_clip', { demoIndex });
        return this.parseRustSessionInfo(rawJson, clip.url, demoIndex);
      } catch (err) {
        throw this.reportError('LoadDemoClip', err);
      }
    }

    try {
      const resp = await fetch(clip.url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch demo clip '${clip.fileName}' (HTTP ${resp.status})`);
      }
      const arrBuf = await resp.arrayBuffer();
      const rawJson = this.requireWasm().open_audio_bytes(clip.fileName, new Uint8Array(arrBuf));
      return this.parseRustSessionInfo(rawJson, clip.url, demoIndex);
    } catch (err) {
      throw this.reportError('LoadDemoClip', err);
    }
  }

  public async loadLocalFile(file: File): Promise<AudioSummary> {
    this.stopPlayback();

    if (this.isTauri) {
      try {
        const nativePath = (file as unknown as { path?: string }).path;
        if (nativePath && typeof nativePath === 'string' && nativePath.length > 0) {
          return await this.openAudioPath(nativePath);
        }
        const buf = await file.arrayBuffer();
        const bytes = Array.from(new Uint8Array(buf));
        const rawJson = await this.invokeTauri<string>('open_audio_bytes', {
          name: file.name,
          bytes,
        });
        return this.parseRustSessionInfo(rawJson, file.name);
      } catch (err) {
        throw this.reportError('LoadLocalFile', err);
      }
    }

    if (file.size > WASM_MAX_FILE_BYTES) {
      throw this.reportError(
        'LoadLocalFile',
        `File '${file.name}' (${(file.size / (1024 * 1024)).toFixed(1)} MB) exceeds browser WASM 150 MB single-buffer limit; use native Soniclet Desktop for zero-copy multi-GB streaming.`,
      );
    }

    try {
      const buf = await file.arrayBuffer();
      const rawJson = this.requireWasm().open_audio_bytes(file.name, new Uint8Array(buf));
      return this.parseRustSessionInfo(rawJson, file.name);
    } catch (err) {
      throw this.reportError('LoadLocalFile', err);
    }
  }

  public async closeAudio(): Promise<void> {
    this.stopPlayback();
    this.summary = null;
    try {
      if (this.isTauri) {
        await this.invokeTauri<string>('close_audio');
      } else if (this.wasmEngine) {
        this.wasmEngine.close_audio();
      }
    } catch (err) {
      this.reportError('CloseAudio', err);
    }
  }

  public async setCalibration(cal: CalibrationState): Promise<void> {
    try {
      if (!cal.enabled) {
        await this.clearCalibration();
        return;
      }
      if (cal.tfFileName && cal.tfText) {
        await this.loadTfFile(cal.tfFileName, cal.tfText);
        return;
      }
      if (this.isTauri) {
        await this.invokeTauri<string>('set_calibration', {
          enabled: cal.enabled,
          sensitivityDb: cal.hydrophoneSensDb,
          preampGainDb: cal.preampGainDb,
          adcVPeak: cal.vPeakFullScale,
          medium: 'water',
        });
      } else if (this.wasmEngine) {
        this.wasmEngine.set_calibration(
          cal.enabled,
          cal.hydrophoneSensDb,
          cal.preampGainDb,
          cal.vPeakFullScale,
          'water',
        );
      }
    } catch (err) {
      throw this.reportError('Calibration', err);
    }
  }

  public async loadTfFile(name: string, text: string): Promise<{ pointCount: number; minHz: number; maxHz: number }> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('load_tf_text', { name, text, medium: 'water' })
        : this.requireWasm().load_tf_text(name, text, 'water');
      const parsed = JSON.parse(raw) as { point_count: number; min_hz: number; max_hz: number };
      return {
        pointCount: parsed.point_count,
        minHz: parsed.min_hz,
        maxHz: parsed.max_hz,
      };
    } catch (err) {
      throw this.reportError('LoadTF', err);
    }
  }

  public async clearCalibration(): Promise<void> {
    try {
      if (this.isTauri) {
        await this.invokeTauri<string>('clear_calibration');
      } else if (this.wasmEngine) {
        this.wasmEngine.clear_calibration();
      }
    } catch (err) {
      throw this.reportError('ClearCalibration', err);
    }
  }

  public async computeSpectrogramTile(
    channel: number,
    tStart: number,
    tEnd: number,
    params: DspParams,
    mode: 'stft' | 'wavelet' | 'cepstrogram' | 'ltsa' | 'mel' = 'stft',
  ): Promise<SpectrogramTile> {
    const spanSec = Math.max(0.05, tEnd - tStart);
    const filterMode = params.filterEnabled ? 'bandpass_fir' : 'off';

    try {
      const raw = this.isTauri
        ? mode === 'stft'
          ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('compute_spectrogram_tile', {
              channel,
              startSec: tStart,
              spanSec,
              nfft: params.nfft,
              windowLen: params.winLen,
              overlapPct: params.overlapPct,
              windowKind: params.windowType,
              filterMode,
              filterLowHz: params.filterLowHz,
              filterHighHz: params.filterHighHz,
              shrimpVeto: params.shrimpVetoEnabled,
              denoiseEnabled: params.denoiseEnabled,
              denoiseStrength: params.denoiseStrength,
              abBypass: params.bypassFilters,
            })
          : await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('compute_transform_tile', {
              kind: mode,
              channel,
              startSec: tStart,
              spanSec,
              nfft: params.nfft,
            })
        : mode === 'stft'
          ? this.requireWasm().compute_spectrogram_tile(
              channel,
              tStart,
              spanSec,
              params.nfft,
              params.winLen,
              params.overlapPct,
              params.windowType,
              filterMode,
              params.filterLowHz,
              params.filterHighHz,
              params.shrimpVetoEnabled,
              params.denoiseEnabled,
              params.denoiseStrength,
              params.bypassFilters,
            )
          : this.requireWasm().compute_transform_tile(mode, channel, tStart, spanSec, params.nfft);

      return decodeBinaryTile(toAlignedArrayBuffer(raw));
    } catch (err) {
      throw this.reportError('Spectrogram', err);
    }
  }

  public async getWaveformAsync(
    channel: number,
    tStart: number,
    tEnd: number,
    bins = 600,
  ): Promise<WaveformData> {
    try {
      const rawJson = this.isTauri
        ? await this.invokeTauri<string>('get_waveform_window', {
            channel,
            startSec: tStart,
            endSec: tEnd,
            bins,
          })
        : this.requireWasm().get_waveform_window(channel, tStart, tEnd, bins);

      const parsed = JSON.parse(rawJson) as RustWaveformWindowResponse;
      return {
        tStart: parsed.t_start,
        tEnd: parsed.t_end,
        min: new Float32Array(parsed.min),
        max: new Float32Array(parsed.max),
        rms: new Float32Array(parsed.rms),
      };
    } catch (err) {
      throw this.reportError('Waveform', err);
    }
  }

  public async computeSelectionMetrics(
    channel: number,
    startSec: number,
    endSec: number,
    lowHz: number,
    highHz: number,
  ): Promise<{ peakFreqHz: number; snrDb: number }> {
    try {
      const rawJson = this.isTauri
        ? await this.invokeTauri<string>('compute_selection_metrics', {
            channel,
            startSec,
            endSec,
            lowHz,
            highHz,
          })
        : this.requireWasm().compute_selection_metrics(channel, startSec, endSec, lowHz, highHz);
      const parsed = JSON.parse(rawJson) as RustSelectionMetricsResponse;
      const peakFreqHz = Number.isFinite(parsed.metrics.peak_freq_hz)
        ? Math.round(parsed.metrics.peak_freq_hz)
        : Math.round((lowHz + highHz) * 0.5);
      const snrDb = Number.isFinite(parsed.metrics.snr_db ?? parsed.metrics.spl_rms_db)
        ? Number((parsed.metrics.snr_db ?? parsed.metrics.spl_rms_db ?? 0).toFixed(1))
        : 0;
      return { peakFreqHz, snrDb };
    } catch (err) {
      throw this.reportError('SelectionMetrics', err);
    }
  }

  public startPlayback(
    startSec: number,
    endSec: number,
    channel: number,
    params: DspParams,
    loop: boolean,
    onEnded?: () => void,
  ): void {
    this.stopPlaybackInternal(false);
    if (!this.summary) return;
    const safeStart = Math.max(0, Math.min(this.summary.durationSec - 0.02, startSec));
    const safeEnd = Math.max(safeStart + 0.05, Math.min(this.summary.durationSec, endSec));
    const fullSpanSec = Math.max(0.05, safeEnd - safeStart);
    const speed = Math.max(0.05, Math.min(20.0, params.playbackSpeed));
    const filterMode = params.filterEnabled ? 'bandpass_fir' : 'off';

    this.paused = false;
    this.playLoop = loop;
    this.playChannel = channel;
    this.lastPlayParams = params;
    this.lastOnEnded = onEnded;
    this.playStartOffsetSec = safeStart;
    this.playEndSec = safeEnd;
    this.playSpeed = speed;
    const sessionId = ++this.playSessionId;

    if (this.isTauri) {
      this.playing = true;
      this.playStartWallMs = performance.now();

      void this.invokeTauri<string>('play_range', {
        channel,
        startSec: safeStart,
        spanSec: fullSpanSec,
        speedFactor: speed,
        heterodyne: params.heterodyneEnabled,
        carrierHz: params.heterodyneHz,
        filterMode,
        filterLowHz: params.filterLowHz,
        filterHighHz: params.filterHighHz,
        shrimpVeto: params.shrimpVetoEnabled,
        denoiseEnabled: params.denoiseEnabled,
        abBypass: params.bypassFilters,
        volume: params.volume,
        loopPlayback: loop,
      }).catch((err) => {
        if (this.playSessionId !== sessionId) return;
        this.playing = false;
        this.reportError('Playback', err);
        onEnded?.();
      });

      if (!loop) {
        const expectedMs = (fullSpanSec / speed) * 1000;
        if (expectedMs < 2_000_000_000) {
          this.tauriPlayTimer = window.setTimeout(() => {
            if (this.playSessionId !== sessionId) return;
            this.tauriPlayTimer = null;
            this.playing = false;
            onEnded?.();
          }, expectedMs + 150);
        }
      }
      return;
    }

    // WebAssembly rolling 8 s chunked Web Audio scheduler (continuous to EOF with locked constant gain!)
    try {
      const ctx = this.ensureAudioContext();
      const gain = ctx.createGain();
      gain.gain.value = Math.max(0, Math.min(1.5, params.volume));
      gain.connect(ctx.destination);
      this.gainNode = gain;
      this.playing = true;

      const chunkDurSrc = Math.min(8.0, Math.max(2.0, 8.0 * Math.min(speed, 2.0)));
      let cursorSec = safeStart;
      let lockedDc: number | undefined = undefined;
      let lockedPeak: number | undefined = undefined;
      let nextCtxTime = ctx.currentTime + 0.04;
      this.playStartCtxTime = nextCtxTime;

      const scheduleNextChunk = () => {
        if (this.playSessionId !== sessionId || !this.playing) return;
        if (cursorSec >= safeEnd - 1e-3) {
          if (loop) {
            cursorSec = safeStart;
          } else {
            return;
          }
        }
        const remaining = safeEnd - cursorSec;
        const thisSpan = Math.min(chunkDurSrc, remaining);
        const wasm = this.requireWasm();
        let targetSr = 48_000;
        let pcm: Float32Array;
        if (typeof wasm.get_playback_pcm_chunk === 'function') {
          const raw = wasm.get_playback_pcm_chunk(
            channel,
            cursorSec,
            thisSpan,
            speed,
            params.heterodyneEnabled,
            params.heterodyneHz,
            filterMode,
            params.filterLowHz,
            params.filterHighHz,
            params.shrimpVetoEnabled,
            params.denoiseEnabled,
            params.bypassFilters,
            1.0,
            lockedDc,
            lockedPeak,
          );
          const ab = toAlignedArrayBuffer(raw);
          if (ab.byteLength < 16) {
            return;
          }
          const dv = new DataView(ab);
          targetSr = dv.getUint32(0, true);
          if (lockedDc === undefined) {
            lockedDc = dv.getFloat32(4, true);
            lockedPeak = dv.getFloat32(8, true);
          }
          pcm = new Float32Array(ab, 12, Math.floor((ab.byteLength - 12) / 4));
        } else {
          const raw = wasm.get_playback_pcm(
            channel,
            cursorSec,
            thisSpan,
            speed,
            params.heterodyneEnabled,
            params.heterodyneHz,
            filterMode,
            params.filterLowHz,
            params.filterHighHz,
            params.shrimpVetoEnabled,
            params.denoiseEnabled,
            params.bypassFilters,
            1.0,
          );
          const ab = toAlignedArrayBuffer(raw);
          if (ab.byteLength < 8) return;
          const dv = new DataView(ab);
          targetSr = dv.getUint32(0, true);
          pcm = new Float32Array(ab, 4, Math.floor((ab.byteLength - 4) / 4));
        }

        const buf = ctx.createBuffer(1, pcm.length, targetSr);
        buf.getChannelData(0).set(pcm);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(gain);

        const startAtCtx = Math.max(ctx.currentTime + 0.01, nextCtxTime);
        src.start(startAtCtx);
        nextCtxTime = startAtCtx + buf.duration;
        cursorSec += thisSpan;

        const isFinalChunk = !loop && cursorSec >= safeEnd - 1e-3;
        this.activeWebSources.push(src);
        this.sourceNode = src;
        src.onended = () => {
          this.activeWebSources = this.activeWebSources.filter((s) => s !== src);
          if (this.playSessionId !== sessionId) return;
          if (isFinalChunk && this.activeWebSources.length === 0 && !this.paused) {
            this.playing = false;
            this.sourceNode = null;
            onEnded?.();
          }
        };

        if (!isFinalChunk) {
          const leadMs = Math.max(80, (nextCtxTime - ctx.currentTime - 1.5) * 1000);
          this.webChunkTimer = window.setTimeout(scheduleNextChunk, leadMs);
        }
      };

      scheduleNextChunk();
    } catch (err) {
      this.playing = false;
      this.reportError('Playback', err);
      onEnded?.();
    }
  }

  public pausePlayback(): number {
    const pos = this.getPlayheadSec() ?? this.playStartOffsetSec;
    this.pausedAtSec = pos;
    this.paused = true;
    this.stopPlaybackInternal(false);
    return pos;
  }

  public resumePlayback(): void {
    if (!this.paused || !this.lastPlayParams) return;
    this.startPlayback(
      this.pausedAtSec,
      this.playEndSec,
      this.playChannel,
      this.lastPlayParams,
      this.playLoop,
      this.lastOnEnded,
    );
  }

  private stopPlaybackInternal(resetPause: boolean): void {
    this.playSessionId++;
    if (this.tauriPlayTimer !== null) {
      window.clearTimeout(this.tauriPlayTimer);
      this.tauriPlayTimer = null;
    }
    if (this.webChunkTimer !== null) {
      window.clearTimeout(this.webChunkTimer);
      this.webChunkTimer = null;
    }
    if (this.isTauri && this.playing) {
      void this.invokeTauri('stop_playback').catch((err) => {
        this.reportError('StopPlayback', err);
      });
    }
    for (const src of this.activeWebSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch (err) {
        this.reportError('StopPlayback', err);
      }
    }
    this.activeWebSources = [];
    this.sourceNode = null;
    this.playing = false;
    if (resetPause) {
      this.paused = false;
    }
  }

  public stopPlayback(): void {
    this.stopPlaybackInternal(true);
  }

  public getPlayheadSec(): number | null {
    if (!this.playing || !this.summary) return null;
    const span = Math.max(0.01, this.playEndSec - this.playStartOffsetSec);
    const effectiveSpeed = Math.max(0.05, Math.min(20.0, this.playSpeed));
    if (this.isTauri) {
      const elapsedSec = ((performance.now() - this.playStartWallMs) / 1000) * effectiveSpeed;
      return this.playLoop
        ? this.playStartOffsetSec + (elapsedSec % span)
        : Math.min(this.playEndSec, this.playStartOffsetSec + elapsedSec);
    }
    if (!this.audioCtx) return null;
    const elapsed = Math.max(0, this.audioCtx.currentTime - this.playStartCtxTime) * effectiveSpeed;
    return this.playLoop
      ? this.playStartOffsetSec + (elapsed % span)
      : Math.min(this.playEndSec, this.playStartOffsetSec + elapsed);
  }

  public updatePlaybackVolume(volume: number): void {
    const v = Math.max(0, Math.min(1.5, volume));
    if (this.gainNode) {
      this.gainNode.gain.value = v;
    }
    if (this.isTauri && this.playing) {
      void this.invokeTauri('set_playback_volume', { volume: v }).catch((err) => {
        this.reportError('Volume', err);
      });
    }
  }

  public async runDetectorsAsync(
    detectorLabel: string,
    channel: number,
    tStart: number,
    tEnd: number,
    params: DspParams,
    snrDb = 6.0,
    opts?: { lowHz?: number; highHz?: number; fullFile?: boolean; paramsJson?: string },
  ): Promise<DetectorRunOutput> {
    const method = mapDetectorMethodName(detectorLabel);
    const spanSec = Math.max(0.1, tEnd - tStart);
    const nyq = (this.summary?.sampleRateHz ?? 48000) / 2;
    const reqLow = opts?.lowHz ?? params.filterLowHz;
    const reqHigh = opts?.highHz ?? params.filterHighHz;
    const lowHz = Math.max(1, Math.min(nyq * 0.94, reqLow));
    const highHz = Math.max(lowHz + 5, Math.min(nyq * 0.99, reqHigh));
    const fullFile = Boolean(opts?.fullFile);
    const paramsJson = opts?.paramsJson;

    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('run_detector_chunked', {
            method,
            channel,
            startSec: tStart,
            spanSec,
            lowHz,
            highHz,
            snrDb,
            shrimpVeto: params.shrimpVetoEnabled,
            denoiseEnabled: params.denoiseEnabled,
            fullFile,
            paramsJson: paramsJson ?? null,
          })
        : this.requireWasm().run_detector_chunked(
            method,
            channel,
            tStart,
            spanSec,
            lowHz,
            highHz,
            snrDb,
            params.shrimpVetoEnabled,
            params.denoiseEnabled,
            fullFile,
            paramsJson,
          );

      const resp = JSON.parse(raw) as RustDetectorRunResponse;
      const hits: DetectorHit[] = (resp.detections ?? []).map((d, idx) => ({
        id: `hit-${Date.now()}-${idx}`,
        detector: d.detector || detectorLabel,
        tStart: d.start_sec,
        tEnd: d.end_sec,
        fLow: d.low_freq_hz,
        fHigh: d.high_freq_hz,
        peakFreqHz: d.peak_freq_hz ?? Math.round((d.low_freq_hz + d.high_freq_hz) * 0.5),
        snrDb: Number((d.snr_db ?? 0).toFixed(1)),
        score: Number((d.confidence ?? 0.85).toFixed(2)),
        label: d.label || detectorLabel,
        notes: d.notes || '',
      }));

      const clicks: ClickQaItem[] = (resp.classified_clicks ?? []).map((cc, idx) => ({
        id: `clk-${idx}-${Math.round(cc.click.peak_time_sec * 1000)}`,
        index: idx,
        peakTimeSec: cc.click.peak_time_sec,
        peakFreqKhz: Number((cc.click.peak_freq_hz / 1000).toFixed(2)),
        snrDb: Number((cc.click.event?.snr_db ?? 0).toFixed(1)),
        speciesClass: cc.species_class || 'Click',
        sweepRateKhzPerMs: Number((cc.sweep_rate_khz_per_ms ?? 0).toFixed(2)),
        trainId: cc.train_id ?? null,
        iciMs: cc.ici_ms ?? null,
        status: 'unreviewed',
        waveform: resp.click_waveforms?.[idx] ?? [],
        spectrumDb: resp.click_spectra_db?.[idx] ?? [],
      }));

      const spermIpi: SpermIpiInfo | null = resp.sperm_ipi
        ? {
            ipiMs: resp.sperm_ipi.ipi_ms,
            bodyLengthM: resp.sperm_ipi.body_length_m,
            confidence: resp.sperm_ipi.confidence,
            clickCount: resp.sperm_ipi.click_count,
          }
        : null;

      const bearings: BearingTrackPoint[] = (resp.bearings_deg ?? []).map((b) => ({
        timeSec: b.time_sec,
        bearingDeg: b.bearing_deg,
        confidence: b.confidence,
        label: b.label,
      }));

      const localization2d: Localization2DInfo | null = resp.localization_2d
        ? {
            xM: resp.localization_2d.x_m,
            yM: resp.localization_2d.y_m,
            residualMs: resp.localization_2d.residual_ms,
            converged: resp.localization_2d.converged,
            iterations: resp.localization_2d.iterations,
          }
        : null;

      return {
        hits,
        clicks,
        clickFreqsKhz: resp.click_freqs_khz ?? [],
        vetoedShrimpCount: resp.vetoed_shrimp_count ?? 0,
        spermIpi,
        bearings,
        localization2d,
        reefEcology: resp.reef_ecology ? mapReefEcology(resp.reef_ecology) : undefined,
        computeMs: resp.compute_ms ?? 0,
        summary: resp.summary || `${detectorLabel} produced ${hits.length} detections`,
      };
    } catch (err) {
      throw this.reportError('Detector', err);
    }
  }

  public async computeSoundscapeAsync(
    channel: number,
    welchMode: 'mean' | 'median',
    selections: SelectionRow[],
  ): Promise<SoundscapeResult | null> {
    if (!this.summary) return null;

    const selectionsJson = JSON.stringify(toRustSelectionRecords(selections, this.summary.name));
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('compute_soundscape_and_diel', {
            channel,
            selectionsJson,
            welchMode,
          })
        : this.requireWasm().compute_soundscape_and_diel(channel, selectionsJson, welchMode);

      const r = JSON.parse(raw) as RustSoundscapeDielResponse;
      const p = r.percentiles;
      const step = Math.max(1, Math.floor((p.freqs_hz?.length ?? 0) / 64));
      const decimate = (arr: number[] | undefined) => (arr ?? []).filter((_, i) => i % step === 0);

      const hmsStep = Math.max(1, Math.floor((r.hms_bins?.length ?? 0) / 28));
      const hmsSampled = (r.hms_bins ?? []).filter((_, i) => i % hmsStep === 0);

      const finPeak = (r.fin_whale?.index_db ?? []).reduce(
        (acc, v) => (Number.isFinite(v) && v > acc ? v : acc),
        0,
      );
      const dielCounts =
        r.diel?.hourly_counts?.length === 24
          ? r.diel.hourly_counts
          : Array.from({ length: 24 }, () => 0);

      const welchStep = Math.max(1, Math.floor((r.welch_freqs_hz?.length ?? 0) / 96));

      return {
        freqsHz: decimate(p.freqs_hz),
        l05: decimate(p.l05_db),
        l10: decimate(p.l10_db),
        l50: decimate(p.l50_db),
        l90: decimate(p.l90_db),
        l95: decimate(p.l95_db),
        hmsBandsHz: hmsSampled.map((b) => Math.round(b.center_hz ?? b.center_freq_hz ?? 0)),
        hmsMedianDb: hmsSampled.map((b) => Number((b.level_db ?? b.psd_db ?? -120).toFixed(1))),
        welchFreqsHz: (r.welch_freqs_hz ?? []).filter((_, i) => i % welchStep === 0),
        welchPsdDb: (r.welch_psd_db ?? []).filter((_, i) => i % welchStep === 0),
        finWhale20HzIndexDb: Number(finPeak.toFixed(1)),
        aci: Number((r.ecoacoustic?.aci ?? 0).toFixed(2)),
        adi: Number((r.ecoacoustic?.adi ?? 0).toFixed(2)),
        bi: Number((r.ecoacoustic?.bi ?? 0).toFixed(2)),
        ndsi: Number((r.ecoacoustic?.ndsi ?? 0).toFixed(2)),
        dielHours: Array.from({ length: 24 }, (_, h) => h),
        dielCounts,
        reefEcology: r.reef_ecology ? mapReefEcology(r.reef_ecology) : undefined,
        welchMode: r.welch_mode === 'median' ? 'median' : 'mean',
        computeMs: r.compute_ms ?? 0,
      };
    } catch (err) {
      throw this.reportError('Soundscape', err);
    }
  }

  public async listFlowchartPresets(): Promise<RustFlowGraph[]> {
    try {
      await this.init();
      const raw = this.isTauri
        ? await this.invokeTauri<string>('list_flowchart_presets')
        : this.requireWasm().list_flowchart_presets();
      return JSON.parse(raw) as RustFlowGraph[];
    } catch (err) {
      throw this.reportError('FlowchartPresets', err);
    }
  }

  public async runFlowchart(
    graph: RustFlowGraph,
    channel: number,
    startSec: number,
    spanSec: number,
  ): Promise<FlowchartRunOutput> {
    try {
      const graphJson = JSON.stringify(graph);
      const raw = this.isTauri
        ? await this.invokeTauri<string>('run_flowchart', {
            graphJson,
            channel,
            startSec,
            spanSec,
          })
        : this.requireWasm().run_flowchart(graphJson, channel, startSec, spanSec);
      const parsed = JSON.parse(raw) as RustFlowchartRunResponse;
      const detections: DetectorHit[] = (parsed.detections ?? []).map((d, idx) => ({
        id: `flow-hit-${Date.now()}-${idx}`,
        detector: d.detector || 'Flowchart',
        tStart: d.start_sec,
        tEnd: d.end_sec,
        fLow: d.low_freq_hz,
        fHigh: d.high_freq_hz,
        peakFreqHz: d.peak_freq_hz ?? Math.round((d.low_freq_hz + d.high_freq_hz) * 0.5),
        snrDb: Number((d.snr_db ?? 0).toFixed(1)),
        score: Number((d.confidence ?? 0.85).toFixed(2)),
        label: d.label || 'Flowchart Event',
        notes: d.notes || '',
      }));
      return {
        nodeReports: parsed.node_reports ?? [],
        detections,
        bearingsCount: parsed.bearings_time_deg?.length ?? 0,
        clicksCount: parsed.classified_clicks?.length ?? 0,
        computeMs: parsed.compute_ms ?? 0,
      };
    } catch (err) {
      throw this.reportError('RunFlowchart', err);
    }
  }

  public async trainAiModel(
    arch: 'agile_mlp' | 'spec_cnn' | 'rocca_rf',
    selections: SelectionRow[],
    channel: number,
    epochs: number,
  ): Promise<AiTrainResult> {
    const selectionsJson = JSON.stringify(
      toRustSelectionRecords(selections, this.summary?.name ?? 'session'),
    );
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('train_ai_model', {
            arch,
            selectionsJson,
            channel,
            epochs,
          })
        : this.requireWasm().train_ai_model(arch, selectionsJson, channel, epochs);
      const r = JSON.parse(raw) as RustAiTrainResponse;
      return {
        modelType: arch,
        epochs: r.history.map((h) => h.epoch),
        trainLoss: r.history.map((h) => Number(h.train_loss.toFixed(4))),
        valAcc: r.history.map((h) => Number(h.val_acc.toFixed(4))),
        macroF1: r.report.macro_f1 ?? 0,
        accuracy: r.report.accuracy ?? 0,
        classes: r.labels ?? [],
        confusionMatrix: r.report.confusion_matrix ?? [],
        pcaPoints: (r.cluster_pts ?? []).map((pt, i) => {
          const p = pt as unknown as {
            id?: number;
            index?: number;
            label?: string;
            x?: number;
            y?: number;
            cluster?: number;
            cluster_id?: number;
            start_sec?: number;
          };
          return {
            id: `pt-${p.index ?? p.id ?? i}`,
            label: p.label ?? 'Clip',
            x: Number.isFinite(p.x) ? Number(p.x) : 0,
            y: Number.isFinite(p.y) ? Number(p.y) : 0,
            cluster: p.cluster_id ?? p.cluster ?? 0,
            tSec: Number.isFinite(p.start_sec)
              ? Number(p.start_sec)
              : (selections[i]?.beginTimeSec ?? 0),
          };
        }),
        heldOutMatches: [],
        computeMs: r.compute_ms ?? 0,
      };
    } catch (err) {
      throw this.reportError('AiTrain', err);
    }
  }

  public async buildSimilarityAndPca(
    selections: SelectionRow[],
    channel: number,
    k: number,
  ): Promise<{ count: number; pcaPoints: AiTrainResult['pcaPoints'] }> {
    const selectionsJson = JSON.stringify(
      toRustSelectionRecords(selections, this.summary?.name ?? 'session'),
    );
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('build_similarity_and_pca', {
            selectionsJson,
            channel,
            k,
          })
        : this.requireWasm().build_similarity_and_pca(selectionsJson, channel, k);
      const parsed = JSON.parse(raw) as {
        count: number;
        cluster_pts: Array<{
          id?: number;
          index?: number;
          label?: string;
          x?: number;
          y?: number;
          cluster?: number;
          cluster_id?: number;
          start_sec?: number;
        }>;
      };
      return {
        count: parsed.count,
        pcaPoints: (parsed.cluster_pts ?? []).map((pt, i) => ({
          id: `pca-${pt.index ?? pt.id ?? i}`,
          label: pt.label ?? 'Clip',
          x: Number.isFinite(pt.x) ? Number(pt.x) : 0,
          y: Number.isFinite(pt.y) ? Number(pt.y) : 0,
          cluster: pt.cluster_id ?? pt.cluster ?? 0,
          tSec: Number.isFinite(pt.start_sec)
            ? Number(pt.start_sec)
            : (selections[i]?.beginTimeSec ?? 0),
        })),
      };
    } catch (err) {
      throw this.reportError('SimilarityPCA', err);
    }
  }

  public async searchSimilar(
    startSec: number,
    endSec: number,
    channel: number,
    topK = 8,
  ): Promise<AiTrainResult['heldOutMatches']> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('search_similar', {
            startSec,
            endSec,
            channel,
            topK,
          })
        : this.requireWasm().search_similar(startSec, endSec, channel, topK);
      const parsed = JSON.parse(raw) as {
        hits: Array<{
          index?: number;
          id?: number;
          cosine_similarity?: number;
          similarity?: number;
          label?: string;
          start_sec?: number;
          low_freq_hz?: number;
          high_freq_hz?: number;
          item?: {
            id?: number;
            label?: string;
            start_sec?: number;
            low_freq_hz?: number;
            high_freq_hz?: number;
          };
        }>;
      };
      return (parsed.hits ?? []).map((h, i) => {
        const startSec = h.item?.start_sec ?? h.start_sec ?? 0;
        const lowHz = h.item?.low_freq_hz ?? h.low_freq_hz ?? 500;
        const highHz = h.item?.high_freq_hz ?? h.high_freq_hz ?? 4000;
        const sim = h.cosine_similarity ?? h.similarity ?? 0;
        return {
          id: `sim-${h.item?.id ?? h.index ?? h.id ?? i}`,
          tSec: Number.isFinite(startSec) ? startSec : 0,
          similarity: Number.isFinite(sim) ? sim : 0,
          predicted: h.item?.label ?? h.label ?? 'Match',
          fPeakHz: Math.round(((Number.isFinite(lowHz) ? lowHz : 0) + (Number.isFinite(highHz) ? highHz : 0)) * 0.5),
        };
      });
    } catch (err) {
      throw this.reportError('SimilaritySearch', err);
    }
  }

  public async getProvenanceReferences(): Promise<ReferenceItem[] | null> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('get_provenance_json')
        : this.wasmEngine
          ? this.wasmEngine.get_provenance_json()
          : null;
      if (!raw) return null;
      const prov = JSON.parse(raw) as {
        references?: Array<{
          id?: string;
          key?: string;
          category?: string;
          authors: string;
          year: number;
          title: string;
          venue?: string;
          journal?: string;
          doi?: string;
        }>;
      };
      if (!Array.isArray(prov.references) || prov.references.length === 0) return null;
      return prov.references.map((r, i) => ({
        id: r.id || `prov-ref-${i + 1}`,
        category: r.category || 'Bioacoustics',
        authors: r.authors,
        year: r.year,
        title: r.title,
        venue: r.venue || r.journal || '',
        doi: r.doi,
        bibtexKey: r.key || `ref${r.year}_${i + 1}`,
      }));
    } catch (err) {
      this.reportError('Provenance', err);
      return null;
    }
  }

  public async runLiveSelfTest(): Promise<SelfTestReport> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('run_live_self_test')
        : this.requireWasm().run_live_self_test();
      const cert = JSON.parse(raw) as {
        timestamp_utc: string;
        passed_count: number;
        total_count: number;
        total_elapsed_ms: number;
        checks: Array<{
          id: number;
          name: string;
          measured: string;
          threshold: string;
          passed: boolean;
          elapsed_ms: number;
          detail?: string;
        }>;
      };
      return {
        timestamp: cert.timestamp_utc,
        totalPassed: cert.passed_count,
        totalChecks: cert.total_count,
        totalDurationMs: Number(cert.total_elapsed_ms.toFixed(2)),
        checks: cert.checks.map((c) => ({
          id: c.id,
          name: c.name,
          category: c.id <= 5 ? 'DSP & Calibration' : c.id <= 8 ? 'Detectors & ONNX' : 'Regional & Array',
          measured: c.measured,
          reference: c.detail || 'ISO 18405 / SciPy / Triton',
          tolerance: c.threshold,
          passed: c.passed,
          durationMs: Number(c.elapsed_ms.toFixed(2)),
        })),
      };
    } catch (err) {
      throw this.reportError('SelfTest', err);
    }
  }

  public async exportCertificatePdf(): Promise<void> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('export_certificate_pdf_bytes')
        : this.requireWasm().export_certificate_pdf_bytes();
      const bytes = new Uint8Array(toAlignedArrayBuffer(raw));
      this.downloadBinaryFile('Soniclet_Verification_Certificate_v1.0.0.pdf', bytes, 'application/pdf');
    } catch (err) {
      throw this.reportError('ExportCertPDF', err);
    }
  }

  public exportCertificateJson(report: SelfTestReport): void {
    this.downloadTextFile(
      'Soniclet_Verification_Certificate_v1.0.0.json',
      JSON.stringify(report, null, 2),
      'application/json',
    );
  }

  public async exportReferencesFromBackend(format: 'bib' | 'ris' | 'md'): Promise<string> {
    try {
      const fmt = format === 'bib' ? 'bibtex' : format;
      return this.isTauri
        ? await this.invokeTauri<string>('export_references_text', { format: fmt })
        : this.requireWasm().export_references_text(fmt);
    } catch (err) {
      throw this.reportError('ExportReferences', err);
    }
  }

  public async exportReproducibilityPackZip(
    summary: AudioSummary | null,
    params: DspParams,
    calibration: CalibrationState,
    selections: SelectionRow[],
  ): Promise<void> {
    const selectionsJson = JSON.stringify(
      toRustSelectionRecords(selections, summary?.name ?? 'session'),
    );
    const settingsJson = JSON.stringify(
      {
        schema: 'soniclet.reproducibility_pack.v1',
        version: '1.0.0',
        generatedAtUtc: new Date().toISOString(),
        engineMode: this.engineMode,
        audio: summary,
        dspParams: params,
        calibration,
      },
      null,
      2,
    );
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('build_repro_pack_zip_bytes', {
            selectionsJson,
            settingsJson,
          })
        : this.requireWasm().build_repro_pack_zip_bytes(selectionsJson, settingsJson);
      const bytes = new Uint8Array(toAlignedArrayBuffer(raw));
      this.downloadBinaryFile(
        `Soniclet_Reproducibility_Pack_v1.0.0_${Date.now()}.zip`,
        bytes,
        'application/zip',
      );
    } catch (err) {
      throw this.reportError('ReproPackZIP', err);
    }
  }

  public async exportSelections(
    format: 'raven_tsv' | 'audacity' | 'csv' | 'json' | 'tethys_xml' | 'sqlite',
    selections: SelectionRow[],
  ): Promise<void> {
    const records = toRustSelectionRecords(selections, this.summary?.name ?? 'session');
    if (format === 'sqlite') {
      const esc = (s: string) => s.replace(/'/g, "''");
      const lines = [
        '-- Soniclet v1.0.0 SQLite Selection Export',
        'CREATE TABLE IF NOT EXISTS selections (id INTEGER PRIMARY KEY, source_file TEXT, channel INTEGER, begin_time_sec REAL, end_time_sec REAL, low_freq_hz REAL, high_freq_hz REAL, peak_freq_hz REAL, snr_db REAL, label TEXT, status TEXT, confidence REAL, notes TEXT);',
        ...records.map(
          (r) =>
            `INSERT INTO selections VALUES (${r.id}, '${esc(r.source_file)}', ${r.channel}, ${r.begin_time_sec}, ${r.end_time_sec}, ${r.low_freq_hz}, ${r.high_freq_hz}, ${r.peak_freq_hz}, ${r.spl_rms_db}, '${esc(r.label)}', '${esc(r.review_status)}', ${r.confidence}, '${esc(r.notes)}');`,
        ),
      ];
      this.downloadTextFile('soniclet_selections.sql', lines.join('\n'), 'application/sql');
      return;
    }

    const selectionsJson = JSON.stringify(records);
    try {
      const text = this.isTauri
        ? await this.invokeTauri<string>('export_selections_text', { format, selectionsJson })
        : this.requireWasm().export_selections_text(format, selectionsJson);

      const meta: Record<string, [string, string]> = {
        raven_tsv: ['soniclet_raven_selections.txt', 'text/tab-separated-values'],
        audacity: ['soniclet_audacity_labels.txt', 'text/plain'],
        csv: ['soniclet_selections.csv', 'text/csv'],
        json: ['soniclet_selections.json', 'application/json'],
        tethys_xml: ['soniclet_tethys_detections.xml', 'application/xml'],
      };
      const [filename, mime] = meta[format];
      this.downloadTextFile(filename, text, mime);
    } catch (err) {
      throw this.reportError('ExportSelections', err);
    }
  }

  public async exportSelectionWavClip(
    sel: SelectionRow,
    channel: number,
    params: DspParams,
  ): Promise<void> {
    if (!this.summary) {
      throw this.reportError('ExportWavClip', 'No audio loaded');
    }
    const span = Math.max(0.05, sel.endTimeSec - sel.beginTimeSec);
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('get_playback_pcm', {
            channel,
            startSec: sel.beginTimeSec,
            spanSec: span,
            speedFactor: 1.0,
            heterodyne: false,
            carrierHz: 0,
            filterMode: params.filterEnabled ? 'bandpass_fir' : 'off',
            filterLowHz: params.filterLowHz,
            filterHighHz: params.filterHighHz,
            shrimpVeto: params.shrimpVetoEnabled,
            denoiseEnabled: params.denoiseEnabled,
            abBypass: params.bypassFilters,
            volume: 1.0,
          })
        : this.requireWasm().get_playback_pcm(
            channel,
            sel.beginTimeSec,
            span,
            1.0,
            false,
            0,
            params.filterEnabled ? 'bandpass_fir' : 'off',
            params.filterLowHz,
            params.filterHighHz,
            params.shrimpVetoEnabled,
            params.denoiseEnabled,
            params.bypassFilters,
            1.0,
          );
      const ab = toAlignedArrayBuffer(raw);
      const dv = new DataView(ab);
      const sr = dv.getUint32(0, true);
      const pcm = new Float32Array(ab, 4, Math.floor((ab.byteLength - 4) / 4));
      const wavBytes = encodeWavMono16(pcm, sr);
      const safeLabel = (sel.species || sel.label || 'clip').replace(/[^a-zA-Z0-9_-]/g, '_');
      this.downloadBinaryFile(
        `soniclet_clip_${safeLabel}_${sel.beginTimeSec.toFixed(2)}s.wav`,
        wavBytes,
        'audio/wav',
      );
    } catch (err) {
      throw this.reportError('ExportWavClip', err);
    }
  }

  public async getTelemetry(): Promise<RustTelemetrySnapshot | null> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('get_telemetry')
        : this.wasmEngine
          ? this.wasmEngine.get_telemetry()
          : null;
      return raw ? (JSON.parse(raw) as RustTelemetrySnapshot) : null;
    } catch (err) {
      this.reportError('Telemetry', err);
      return null;
    }
  }

  public async setMemoryBudget(budgetMb: number): Promise<RustTelemetrySnapshot | null> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<string>('set_memory_budget', { budgetMb })
        : this.wasmEngine
          ? this.wasmEngine.set_memory_budget(budgetMb)
          : null;
      return raw ? (JSON.parse(raw) as RustTelemetrySnapshot) : null;
    } catch (err) {
      this.reportError('MemoryBudget', err);
      return null;
    }
  }

  public async openPopoutWindow(
    kind: string,
    title: string,
    view: ViewId,
    submode: SubModeId | undefined,
    theme: ThemeId,
  ): Promise<void> {
    if (this.isTauri) {
      try {
        await this.invokeTauri<string>('open_popout_window', {
          kind,
          title,
          view,
          submode: submode ?? null,
          theme,
        });
        return;
      } catch (err) {
        throw this.reportError('PopOut', err);
      }
    }
    const url = new URL(window.location.href);
    url.searchParams.set('popout', kind);
    url.searchParams.set('view', view);
    url.searchParams.set('theme', theme);
    if (submode) url.searchParams.set('submode', submode);
    window.open(url.toString(), `soniclet_${kind}`, 'width=1100,height=720');
  }

  public async openBundledPdf(filename: string): Promise<void> {
    if (this.isTauri) {
      try {
        await this.invokeTauri<string>('open_bundled_pdf', { filename });
        return;
      } catch (err) {
        throw this.reportError('OpenBundledPdf', err);
      }
    }
    window.open(`./docs/${filename}`, '_blank', 'noopener');
  }

  public async batchProcessFolder(
    folder: string,
    method: string,
  ): Promise<Array<{ file: string; duration_sec: number; detections_count: number; summary: string; error?: string | null }>> {
    try {
      const raw = await this.invokeTauri<string>('batch_process_folder', { folder, method });
      return JSON.parse(raw) as Array<{
        file: string;
        duration_sec: number;
        detections_count: number;
        summary: string;
        error?: string | null;
      }>;
    } catch (err) {
      throw this.reportError('BatchFolder', err);
    }
  }

  public async startLiveCaptureDesktop(): Promise<string> {
    try {
      return await this.invokeTauri<string>('start_live_capture');
    } catch (err) {
      throw this.reportError('LiveCapture', err);
    }
  }

  public async stopLiveCaptureDesktop(): Promise<void> {
    try {
      await this.invokeTauri<string>('stop_live_capture');
    } catch (err) {
      this.reportError('LiveCapture', err);
    }
  }

  public async pollLiveFrameDesktop(): Promise<LiveFrameData> {
    const raw = await this.invokeTauri<string>('poll_live_frame');
    const p = JSON.parse(raw) as {
      active: boolean;
      recording: boolean;
      recorded_sec: number;
      device_name: string;
      sample_rate: number;
      peak_dbfs: number;
      samples_tail: number[];
    };
    return {
      active: p.active,
      recording: p.recording,
      recordedSec: p.recorded_sec,
      deviceName: p.device_name,
      sampleRate: p.sample_rate,
      peakDbfs: p.peak_dbfs,
      samplesTail: p.samples_tail,
    };
  }

  public async startLiveRecordingDesktop(): Promise<void> {
    try {
      await this.invokeTauri<string>('start_live_recording');
    } catch (err) {
      throw this.reportError('LiveRecording', err);
    }
  }

  public async stopLiveRecordingDesktop(): Promise<{ sampleRate: number; samples: number; durationSec: number }> {
    try {
      const raw = await this.invokeTauri<string>('stop_live_recording');
      const p = JSON.parse(raw) as { sample_rate: number; samples: number; duration_sec: number };
      return { sampleRate: p.sample_rate, samples: p.samples, durationSec: p.duration_sec };
    } catch (err) {
      throw this.reportError('LiveRecording', err);
    }
  }

  public async saveLiveRecordingWavDesktop(): Promise<string | null> {
    try {
      const dialog = await import('@tauri-apps/plugin-dialog');
      const savePath = await dialog.save({
        defaultPath: `soniclet_live_${Date.now()}.wav`,
        filters: [{ name: 'WAV Audio', extensions: ['wav'] }],
      });
      if (!savePath) return null;
      return await this.invokeTauri<string>('save_live_recording_wav', { path: savePath });
    } catch (err) {
      throw this.reportError('SaveLiveWAV', err);
    }
  }

  public async loadLiveRecordingToWorkspaceDesktop(name?: string): Promise<AudioSummary> {
    try {
      const rawJson = await this.invokeTauri<string>('load_live_recording_to_workspace', {
        name: name ?? `live_capture_${Date.now()}.wav`,
      });
      return this.parseRustSessionInfo(rawJson, name ?? 'live_capture.wav');
    } catch (err) {
      throw this.reportError('OpenLiveRecording', err);
    }
  }

  public async cancelActiveOperation(): Promise<void> {
    try {
      if (this.isTauri) {
        await this.invokeTauri('cancel_active_operation');
      } else if (this.wasmEngine) {
        this.wasmEngine.cancel_active_operation();
      }
    } catch (err) {
      this.reportError('Cancel', err);
    }
  }

  public async exportTpwsMat(outName?: string): Promise<void> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('export_tpws_mat_bytes')
        : this.requireWasm().export_tpws_mat_bytes?.();
      if (!raw) {
        throw new Error('TPWS1.mat export unavailable — run SPICE Clicks first.');
      }
      const bytes = new Uint8Array(toAlignedArrayBuffer(raw));
      const base = (outName ?? this.summary?.name ?? 'soniclet').replace(/\.[^.]+$/, '');
      this.downloadBinaryFile(`${base}_TPWS1.mat`, bytes, 'application/octet-stream');
    } catch (err) {
      throw this.reportError('ExportTPWS', err);
    }
  }

  public async decimateAudioWav(channel: number, factor: number, outName?: string): Promise<void> {
    try {
      const raw = this.isTauri
        ? await this.invokeTauri<ArrayBuffer | Uint8Array | number[]>('decimate_audio_wav_bytes', {
            channel,
            factor,
          })
        : this.requireWasm().decimate_audio_wav_bytes(channel, factor);
      const bytes = new Uint8Array(toAlignedArrayBuffer(raw));
      const base = (outName ?? this.summary?.name ?? 'audio').replace(/\.[^.]+$/, '');
      this.downloadBinaryFile(`${base}_decim_${factor}x.wav`, bytes, 'audio/wav');
    } catch (err) {
      throw this.reportError('Decimate', err);
    }
  }

  public async getProvenanceCrossToolProof(): Promise<CrossToolProofEntry[]> {
    try {
      await this.init();
      const raw = this.isTauri
        ? await this.invokeTauri<string>('get_provenance_json')
        : this.requireWasm().get_provenance_json();
      const parsed = JSON.parse(raw) as { cross_tool_proof?: CrossToolProofEntry[] };
      return Array.isArray(parsed.cross_tool_proof) ? parsed.cross_tool_proof : [];
    } catch (err) {
      this.reportError('CrossToolProof', err);
      return [];
    }
  }

  public async getProvenanceDetectorValidations(): Promise<DetectorValidationEntry[]> {
    try {
      await this.init();
      const raw = this.isTauri
        ? await this.invokeTauri<string>('get_provenance_json')
        : this.requireWasm().get_provenance_json();
      const parsed = JSON.parse(raw) as { detector_validations?: DetectorValidationEntry[] };
      return Array.isArray(parsed.detector_validations) ? parsed.detector_validations : [];
    } catch (err) {
      this.reportError('DetectorValidations', err);
      return [];
    }
  }

  public async runLiveDetectorSmokeTest(): Promise<{
    passed: number;
    total: number;
    elapsed_ms: number;
    checks: Array<{ detector: string; passed: boolean; detail: string; ms: number }>;
  }> {
    try {
      await this.init();
      const raw = this.isTauri
        ? await this.invokeTauri<string>('run_live_detector_smoke_test')
        : this.requireWasm().run_live_detector_smoke_test();
      return JSON.parse(raw);
    } catch (err) {
      throw this.reportError('DetectorSmokeTest', err);
    }
  }

  public async openNativeFilesDialog(): Promise<string[]> {
    if (!this.isTauri) return [];
    try {
      const dialog = await import('@tauri-apps/plugin-dialog');
      const picked = await dialog.open({
        multiple: true,
        directory: false,
        filters: [
          {
            name: 'Bioacoustic Audio',
            extensions: ['wav', 'xwav', 'flac', 'ogg', 'mp3', 'm4a', 'aac', 'aiff', 'sud', 'hrp'],
          },
        ],
      });
      if (!picked) return [];
      return Array.isArray(picked) ? picked : [picked];
    } catch (err) {
      this.reportError('OpenFilesDialog', err);
      return [];
    }
  }

  public async batchProcessNativeFiles(
    paths: string[],
    method: string,
  ): Promise<Array<{ file: string; duration_sec: number; detections_count: number; summary: string; error?: string | null }>> {
    if (!this.isTauri) return [];
    try {
      const raw = await this.invokeTauri<string>('batch_process_files', { paths, method });
      return JSON.parse(raw);
    } catch (err) {
      throw this.reportError('BatchFiles', err);
    }
  }

  public downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  public downloadBinaryFile(filename: string, bytes: Uint8Array, mime: string): void {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const blob = new Blob([copy.buffer], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

export interface DetectorValidationEntry {
  id: string;
  index: number;
  detector_name: string;
  ecosystem_basis: string;
  dataset_or_signal: string;
  dataset_kind: string;
  independent_reference: string;
  measured_result: string;
  pass_criterion: string;
  proof_rationale: string;
  runtime_ms: number;
  passed: boolean;
}

export interface CrossToolProofEntry {
  id: string;
  tool_group: string;
  benchmark: string;
  tier: string;
  dataset: string;
  tp?: number;
  fp?: number;
  fn?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  primary_metric: string;
  proof_detail: string;
  passed: boolean;
}

export const sonicBackend = new SonicBackend();
