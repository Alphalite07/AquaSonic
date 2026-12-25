export type ThemeId = 'obsidian' | 'ocean' | 'daylight' | 'night';

export type ViewId =
  | 'welcome'
  | 'workspace'
  | 'flowchart'
  | 'clickqa'
  | 'soundscape'
  | 'ai'
  | 'live'
  | 'batch'
  | 'proof'
  | 'tutorial';

export type SubModeId =
  | 'studio'
  | 'ltsa'
  | 'multiline'
  | 'mel'
  | 'wavelet'
  | 'cepstrogram'
  | 'surface3d'
  | 'waveform'
  | 'welch'
  | 'triton'
  | 'raven';

export type HubTabId = 1 | 2 | 3 | 4 | 5;

export type ColormapId =
  | 'viridis'
  | 'magma'
  | 'inferno'
  | 'plasma'
  | 'ocean'
  | 'grayscale'
  | 'inverted_gray';

export type WindowType = 'hann' | 'hamming' | 'blackman' | 'blackman_harris' | 'kaiser';

export interface AudioSummary {
  id: string;
  name: string;
  path: string;
  format: string;
  sampleRateHz: number;
  channels: number;
  totalSamples: number;
  durationSec: number;
  bitDepth: number;
  isLtsa?: boolean;
  startUtc?: string;
  demoIndex?: 1 | 2 | 3;
  excessKurtosis2To20kHz?: number;
  snapsPerMin?: number;
  coastalReefImpulseRateHz?: number;
  recommendedShrimpVeto?: boolean;
  vesselFloorDb?: number;
  healthNotes?: string[];
  sampleRepr?: string;
  waveformMin?: number[];
  waveformMax?: number[];
  minimapRms?: number[];
}

export interface SpectrogramTile {
  cols: number;
  rows: number;
  tStart: number;
  tEnd: number;
  fMin: number;
  fMax: number;
  computeMs: number;
  /** Row-major (row = freq bin 0..rows-1, col = time frame 0..cols-1) dB matrix */
  data: Float32Array;
}

export interface WaveformData {
  tStart: number;
  tEnd: number;
  min: Float32Array;
  max: Float32Array;
  rms: Float32Array;
}

export interface DspParams {
  nfft: number;
  winLen: number;
  overlapPct: number;
  windowType: WindowType;
  minDb: number;
  maxDb: number;
  brightness: number;
  contrast: number;
  colormap: ColormapId;
  logFreq: boolean;
  harmonics: number; // 0 = off, 1..5
  bypassFilters: boolean;
  filterEnabled: boolean;
  filterLowHz: number;
  filterHighHz: number;
  shrimpVetoEnabled: boolean;
  denoiseEnabled: boolean;
  denoiseStrength: number;
  welchMode: 'mean' | 'median';
  heterodyneEnabled: boolean;
  heterodyneHz: number;
  playbackSpeed: number;
  volume: number;
  loopPlayback: boolean;
}

export interface CalibrationState {
  enabled: boolean;
  hydrophoneSensDb: number; // dB re 1 V / uPa (e.g. -172.0)
  preampGainDb: number;
  vPeakFullScale: number; // V_peak
  tfFileName: string | null;
  tfText?: string | null;
  standard: 'ISO 18405:2017' | 'Triton .tf' | 'Uncalibrated (dBFS)';
}

export interface SelectionRow {
  id: string;
  beginTimeSec: number;
  endTimeSec: number;
  lowFreqHz: number;
  highFreqHz: number;
  peakFreqHz: number;
  deltaTimeMs: number;
  deltaFreqHz: number;
  snrDb: number;
  label: string;
  species: string;
  status: 'unreviewed' | 'accepted' | 'rejected';
  confidence: number;
  source: 'manual' | 'detector' | 'ai';
  channel?: number;
  notes?: string;
}

export interface DetectorHit {
  id: string;
  detector: string;
  tStart: number;
  tEnd: number;
  fLow: number;
  fHigh: number;
  score: number;
  label: string;
  peakFreqHz?: number;
  snrDb?: number;
  notes?: string;
  bearingDeg?: number;
}

export interface ClickQaItem {
  id: string;
  index: number;
  peakTimeSec: number;
  peakFreqKhz: number;
  snrDb: number;
  speciesClass: string;
  sweepRateKhzPerMs: number;
  trainId: number | null;
  iciMs: number | null;
  status: 'unreviewed' | 'accepted' | 'rejected';
  waveform: number[];
  spectrumDb: number[];
}

export interface SpermIpiInfo {
  ipiMs: number;
  bodyLengthM: number;
  confidence: number;
  clickCount: number;
}

export interface BearingTrackPoint {
  timeSec: number;
  bearingDeg: number;
  confidence: number;
  label: string;
}

export interface Localization2DInfo {
  xM: number;
  yM: number;
  residualMs: number;
  converged: boolean;
  iterations: number;
}

export interface DetectorRunOutput {
  hits: DetectorHit[];
  clicks: ClickQaItem[];
  clickFreqsKhz: number[];
  vetoedShrimpCount: number;
  spermIpi: SpermIpiInfo | null;
  bearings: BearingTrackPoint[];
  localization2d: Localization2DInfo | null;
  reefEcology?: ReefSnapEcology;
  computeMs: number;
  summary: string;
}

export interface SpeciesPreset {
  id: string;
  common_name: string;
  scientific_name: string;
  region: string;
  low_freq_hz: number;
  high_freq_hz: number;
  recommended_sample_rate_hz: number;
  recommended_nfft: number;
  recommended_detector: string;
  recommend_shrimp_veto: boolean;
  call_duration_range_sec: [number, number];
  notes: string;
  citation: string;
}

export interface RegionalPresetPack {
  pack_id: string;
  name: string;
  short_name: string;
  region_summary: string;
  presets: SpeciesPreset[];
}

export interface TelemetryState {
  dspMs: number;
  cacheUsedMb: number;
  cacheLimitMb: number;
  engineMode: 'tauri' | 'wasm' | 'web-dsp';
  fps: number;
}

export interface DiagnosticEntry {
  id: string;
  ts: string;
  level: 'info' | 'warn' | 'error';
  source: string;
  message: string;
}

export interface SelfTestCheck {
  id: number;
  name: string;
  category: string;
  reference: string;
  measured: string;
  tolerance: string;
  passed: boolean;
  durationMs: number;
}

export interface SelfTestReport {
  timestamp: string;
  totalPassed: number;
  totalChecks: number;
  totalDurationMs: number;
  checks: SelfTestCheck[];
}

export interface ReefSnapEcology {
  timestampsSec: number[];
  snapsPerMinSeries: number[];
  meanSnapsPerMin: number;
  reefSpl2To20kHzDb: number;
  excessKurtosis2To20kHz: number;
  dayDb: number | null;
  nightDb: number | null;
  dayNightShiftDb: number;
  crepuscularIndex: number;
}

export interface SoundscapeResult {
  freqsHz: number[];
  l05: number[];
  l10: number[];
  l50: number[];
  l90: number[];
  l95: number[];
  hmsBandsHz: number[];
  hmsMedianDb: number[];
  welchFreqsHz: number[];
  welchPsdDb: number[];
  finWhale20HzIndexDb: number;
  aci: number;
  adi: number;
  bi: number;
  ndsi: number;
  dielHours: number[];
  dielCounts: number[];
  reefEcology?: ReefSnapEcology;
  welchMode: 'mean' | 'median';
  computeMs: number;
}

export interface AiTrainResult {
  modelType: 'agile_mlp' | 'spec_cnn' | 'rocca_rf';
  epochs: number[];
  trainLoss: number[];
  valAcc: number[];
  macroF1: number;
  accuracy: number;
  classes: string[];
  confusionMatrix: number[][];
  pcaPoints: { x: number; y: number; label: string; id: string; tSec: number; cluster: number }[];
  heldOutMatches: { id: string; tSec: number; similarity: number; predicted: string; fPeakHz: number }[];
  computeMs: number;
}

export interface ReferenceItem {
  id: string;
  category: string;
  authors: string;
  year: number;
  title: string;
  venue: string;
  doi?: string;
  bibtexKey: string;
}

export interface RustFlowNode {
  id: number;
  title: string;
  kind: string | Record<string, Record<string, unknown>>;
  pos: [number, number];
  enabled: boolean;
}

export interface RustFlowEdge {
  from_node: number;
  to_node: number;
}

export interface RustFlowGraph {
  name: string;
  nodes: RustFlowNode[];
  edges: RustFlowEdge[];
  next_id: number;
}

export interface RustNodeRunReport {
  node_id: number;
  title: string;
  elapsed_ms: number;
  items_produced: number;
  status: string;
}

export interface FlowchartRunOutput {
  nodeReports: RustNodeRunReport[];
  detections: DetectorHit[];
  bearingsCount: number;
  clicksCount: number;
  computeMs: number;
}

export interface LiveFrameData {
  active: boolean;
  recording: boolean;
  recordedSec: number;
  deviceName: string;
  sampleRate: number;
  peakDbfs: number;
  samplesTail: number[];
}

export interface PopoutSyncPayload {
  summary: AudioSummary | null;
  viewStartSec: number;
  viewEndSec: number;
  channel: number;
  params: DspParams;
  calibration: CalibrationState;
  selections: SelectionRow[];
  theme: ThemeId;
}
