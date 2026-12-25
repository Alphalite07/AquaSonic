import React, { useMemo, useState } from 'react';
import {
  AudioWaveform,
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  FolderOpen,
  Loader2,
  Maximize2,
  Play,
  Sliders,
  Sparkles,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import { DetectorConfigDrawer } from '../components/DetectorConfigDrawer';
import { SpectrogramCanvas } from '../components/SpectrogramCanvas';
import { Surface3DCanvas } from '../components/Surface3DCanvas';
import { WaveformStrip } from '../components/WaveformStrip';
import { buildDefaultDetectorParams } from '../data/detectorSchemas';
import type {
  AudioSummary,
  CalibrationState,
  DetectorHit,
  DspParams,
  SelectionRow,
  SpectrogramTile,
  SubModeId,
  WaveformData,
} from '../types/soniclet';

interface WorkspaceViewProps {
  submode: SubModeId;
  summary: AudioSummary | null;
  tile: SpectrogramTile | null;
  ltsaTile: SpectrogramTile | null;
  waveform: WaveformData | null;
  params: DspParams;
  calibration: CalibrationState;
  channel: number;
  viewStartSec: number;
  viewEndSec: number;
  playheadSec: number;
  selections: SelectionRow[];
  selectedRowId: string | null;
  hits: DetectorHit[];
  detectorBusy: boolean;
  onChangeSubmode: (m: SubModeId) => void;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (s: number, e: number) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onSelectSelection: (id: string) => void;
  onTriageSelection: (id: string, status: 'accepted' | 'rejected') => void;
  onDeleteSelection: (id: string) => void;
  onUpdateSelection: (id: string, patch: Partial<SelectionRow>) => void;
  onPlaySelection: (sel: SelectionRow) => void;
  onRunDetector: (
    detectorMethod?: string,
    snrDb?: number,
    opts?: { lowHz?: number; highHz?: number; fullFile?: boolean; paramsJson?: string },
  ) => void;
  onCancelDetector?: () => void;
  onExportRaven: () => void;
  onLoadDemo: (idx: 1 | 2 | 3) => void;
  onOpenFile: () => void;
}

const SUBMODES: { id: SubModeId; label: string }[] = [
  { id: 'studio', label: 'Spectrogram' },
  { id: 'ltsa', label: 'LTSA' },
  { id: 'multiline', label: 'Multi-Line' },
  { id: 'mel', label: 'Mel' },
  { id: 'wavelet', label: 'Wavelet' },
  { id: 'cepstrogram', label: 'Cepstrogram' },
  { id: 'surface3d', label: '3D Surface' },
  { id: 'waveform', label: 'Waveform' },
  { id: 'welch', label: 'Welch PSD' },
  { id: 'triton', label: 'Triton 4-Panel' },
  { id: 'raven', label: 'Raven Pro' },
];

const DETECTOR_OPTIONS: {
  id: string;
  label: string;
  defLowHz: number;
  defHighHz: number;
  defSnr: number;
  minNyqHz?: number;
}[] = [
  { id: 'bled', label: 'BLED Energy', defLowHz: 200, defHighHz: 4000, defSnr: 6 },
  { id: 'spice', label: 'SPICE Clicks', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'click_classifier', label: 'PAMGuard Click (Delphinid)', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'beaked', label: 'Beaked Whale Sweep', defLowHz: 20000, defHighHz: 60000, defSnr: 6, minNyqHz: 25000 },
  { id: 'nbhf', label: 'NBHF Porpoise / Kogia', defLowHz: 100000, defHighHz: 160000, defSnr: 6, minNyqHz: 110000 },
  { id: 'click_template', label: 'Matched-Template Click', defLowHz: 10000, defHighHz: 90000, defSnr: 7 },
  { id: 'cti', label: 'PAMGuard Click Train (CTI)', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'chinese_whispers', label: 'Chinese Whispers Cluster', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'whistle', label: 'Whistle & Moan', defLowHz: 1500, defHighHz: 20000, defSnr: 6 },
  { id: 'rocca', label: 'ROCCA 50-Feature RF', defLowHz: 1500, defHighHz: 20000, defSnr: 6 },
  { id: 'gpl', label: 'PAMGuard GPL Whale', defLowHz: 15, defHighHz: 400, defSnr: 5 },
  { id: 'airgun', label: 'Triton Airgun', defLowHz: 10, defHighHz: 500, defSnr: 6 },
  { id: 'fin_whale', label: 'Fin Whale 20Hz', defLowHz: 15, defHighHz: 30, defSnr: 3 },
  { id: 'ship', label: 'Ship Passage', defLowHz: 20, defHighHz: 500, defSnr: 5 },
  { id: 'fish_chorus', label: 'Fish Chorus', defLowHz: 100, defHighHz: 1200, defSnr: 6 },
  { id: 'sperm_ipi', label: 'Sperm Whale IPI', defLowHz: 2000, defHighHz: 16000, defSnr: 6 },
  { id: 'right_whale', label: 'Right Whale Upcall', defLowHz: 50, defHighHz: 250, defSnr: 6 },
  { id: 'xcorr', label: 'Spectrogram XCorr (Auto)', defLowHz: 100, defHighHz: 8000, defSnr: 9 },
  { id: 'xcorr_blue_bcall', label: 'XCorr Blue Whale B-Call', defLowHz: 35, defHighHz: 55, defSnr: 8 },
  { id: 'xcorr_fish', label: 'XCorr Fish Pulse', defLowHz: 100, defHighHz: 450, defSnr: 8 },
  { id: 'bearing', label: 'Stereo TDOA Bearing', defLowHz: 50, defHighHz: 4000, defSnr: 6 },
  { id: 'beamformer', label: '2D Localizer / Beamformer', defLowHz: 50, defHighHz: 4000, defSnr: 6 },
  { id: 'reef_snap', label: 'Reef Snap Ecology', defLowHz: 2000, defHighHz: 20000, defSnr: 6 },
  { id: 'vad', label: 'VAD Segmenter', defLowHz: 50, defHighHz: 12000, defSnr: 6 },
];

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  submode,
  summary,
  tile,
  ltsaTile,
  waveform,
  params,
  calibration,
  viewStartSec,
  viewEndSec,
  playheadSec,
  selections,
  selectedRowId,
  hits,
  detectorBusy,
  onChangeSubmode,
  onChangeParams,
  onChangeViewRange,
  onSeek,
  onAddSelection,
  onSelectSelection,
  onTriageSelection,
  onDeleteSelection,
  onPlaySelection,
  onRunDetector,
  onCancelDetector,
  onExportRaven,
  onLoadDemo,
  onOpenFile,
}) => {
  const [detectorMethod, setDetectorMethod] = useState('bled');
  const [detectorSnrDb, setDetectorSnrDb] = useState(6.0);
  const [detLowHz, setDetLowHz] = useState(200);
  const [detHighHz, setDetHighHz] = useState(4000);
  const [detFullFile, setDetFullFile] = useState(false);
  const [configDrawerOpen, setConfigDrawerOpen] = useState(false);
  const [detAdvancedParams, setDetAdvancedParams] = useState<Record<string, number | boolean | string>>(
    () => buildDefaultDetectorParams('bled'),
  );
  const [multiLineRows, setMultiLineRows] = useState(3);

  const nyqHz = Math.max(50, (summary?.sampleRateHz ?? 48000) * 0.5);

  const applyDetectorDefaults = (id: string, nyq: number) => {
    const opt = DETECTOR_OPTIONS.find((d) => d.id === id);
    if (!opt) return;
    const clampedLo = Math.max(1, Math.min(Math.round(nyq * 0.75), opt.defLowHz));
    const clampedHi = Math.max(clampedLo + 10, Math.min(Math.round(nyq * 0.98), opt.defHighHz));
    setDetLowHz(clampedLo);
    setDetHighHz(clampedHi);
    setDetectorSnrDb(opt.defSnr);
    setDetAdvancedParams(buildDefaultDetectorParams(id));
  };

  React.useEffect(() => {
    applyDetectorDefaults(detectorMethod, nyqHz);
  }, [detectorMethod, nyqHz]);

  const activeDetOpt = DETECTOR_OPTIONS.find((d) => d.id === detectorMethod);
  const nyqWarning = Boolean(activeDetOpt?.minNyqHz && nyqHz < activeDetOpt.minNyqHz);

  const totalDur = summary?.durationSec ?? 0;
  const title = summary?.name ?? 'Untitled Recording';

  // Compute Welch PSD profile from tile (Mean vs Unbiased Median-Welch +1.59 dB)
  const welchProfile = useMemo(() => {
    if (!tile || tile.cols === 0 || tile.rows === 0) return [];
    const pts: { f: number; meanDb: number; medianDb: number }[] = [];
    const step = Math.max(1, Math.floor(tile.rows / 64));
    for (let r = 0; r < tile.rows; r += step) {
      let linSum = 0;
      const colVals: number[] = [];
      for (let c = 0; c < tile.cols; c++) {
        const db = tile.data[r * tile.cols + c];
        if (Number.isFinite(db)) {
          linSum += Math.pow(10, db / 10);
          colVals.push(db);
        }
      }
      const meanDb = colVals.length > 0 ? 10 * Math.log10(linSum / colVals.length + 1e-20) : -120;
      colVals.sort((a, b) => a - b);
      const medRaw = colVals.length > 0 ? colVals[Math.floor(colVals.length * 0.5)] : -120;
      // Unbiased median-Welch correction: +1.5917 dB (-10 * log10(ln(2)))
      const medianDb = medRaw + 1.5917;
      pts.push({
        f: tile.fMin + (r / Math.max(1, tile.rows - 1)) * (tile.fMax - tile.fMin),
        meanDb,
        medianDb,
      });
    }
    return pts;
  }, [tile]);

  const multiLineSlices = useMemo(() => {
    if (!tile || submode !== 'multiline') return [];
    const count = Math.max(2, Math.min(6, multiLineRows));
    const sliceCols = Math.max(8, Math.floor(tile.cols / count));
    return Array.from({ length: count }, (_, idx) => {
      const c0 = idx * sliceCols;
      const c1 = idx === count - 1 ? tile.cols : Math.min(tile.cols, c0 + sliceCols);
      const w = Math.max(1, c1 - c0);
      const buf = new Float32Array(tile.rows * w);
      for (let r = 0; r < tile.rows; r++) {
        for (let c = 0; c < w; c++) {
          buf[r * w + c] = tile.data[r * tile.cols + (c0 + c)];
        }
      }
      const span = tile.tEnd - tile.tStart;
      return {
        cols: w,
        rows: tile.rows,
        tStart: tile.tStart + (c0 / tile.cols) * span,
        tEnd: tile.tStart + (c1 / tile.cols) * span,
        fMin: tile.fMin,
        fMax: tile.fMax,
        computeMs: tile.computeMs,
        data: buf,
      } satisfies SpectrogramTile;
    });
  }, [tile, submode, multiLineRows]);

  const zoomBy = (factor: number) => {
    if (!summary) return;
    const mid = (viewStartSec + viewEndSec) * 0.5;
    const nextSpan = Math.max(0.25, Math.min(totalDur, (viewEndSec - viewStartSec) * factor));
    const s = Math.max(0, Math.min(totalDur - nextSpan, mid - nextSpan * 0.5));
    onChangeViewRange(s, Math.min(totalDur, s + nextSpan));
  };

  const panBy = (dir: -1 | 1) => {
    if (!summary) return;
    const span = viewEndSec - viewStartSec;
    const s = Math.max(0, Math.min(totalDur - span, viewStartSec + dir * span * 0.3));
    onChangeViewRange(s, Math.min(totalDur, s + span));
  };

  if (!summary) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3">
        <AudioWaveform className="w-10 h-10 text-[var(--accent)] opacity-80" />
        <h2 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
          No Recording Loaded in Workspace
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a local WAV/FLAC/OGG/XWAV/LTSA recording or load one of the bundled real bioacoustic
          demo clips to inspect spectrograms, 3D surfaces, and detectors.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2 mt-2">
          <button
            type="button"
            onClick={onOpenFile}
            className="px-3 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[12px] font-semibold flex items-center gap-1.5"
          >
            <FolderOpen className="w-3.5 h-3.5" />
            Open Audio File
          </button>
          <button
            type="button"
            onClick={() => onLoadDemo(1)}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[12px] text-[var(--text-primary)]"
          >
            Load Demo #1 (Dolphin)
          </button>
          <button
            type="button"
            onClick={() => onLoadDemo(2)}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[12px] text-[var(--text-primary)]"
          >
            Load Demo #2 (Whale 2ch)
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col w-full h-full min-h-0 overflow-hidden bg-[var(--bg-app)]">
      {/* Sub-mode Tab Bar + Navigation + Detector Controls */}
      <div className="min-h-9 shrink-0 px-2.5 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 overflow-x-auto">
          {SUBMODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onChangeSubmode(m.id)}
              className={`px-2 py-1 rounded-sm text-[11px] font-medium whitespace-nowrap transition-colors ${
                submode === m.id
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] border border-transparent'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
          {submode === 'multiline' && (
            <label className="flex items-center gap-1 text-[10.5px] text-[var(--text-muted)]">
              Rows
              <select
                value={multiLineRows}
                onChange={(e) => setMultiLineRows(Number(e.target.value))}
                className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              >
                {[2, 3, 4, 5, 6].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          )}

          {/* Zoom & Pan Controls */}
          <div className="flex items-center gap-0.5 border-r border-[var(--border)] pr-1.5">
            <button
              type="button"
              onClick={() => panBy(-1)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Pan Left (←)"
              aria-label="Pan Left"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => zoomBy(0.5)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Zoom In 2×"
              aria-label="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => zoomBy(2.0)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Zoom Out 2×"
              aria-label="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onChangeViewRange(0, totalDur)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Fit Full File"
              aria-label="Reset Zoom"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => panBy(1)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Pan Right (→)"
              aria-label="Pan Right"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Detector Selector + Auto-Clamped Band + Threshold + Scope + Run/Cancel */}
          <select
            value={detectorMethod}
            onChange={(e) => setDetectorMethod(e.target.value)}
            aria-label="Select Detector"
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-1 text-[11px] text-[var(--text-primary)] outline-none max-w-[165px]"
          >
            {DETECTOR_OPTIONS.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
          <div className="flex items-center gap-0.5 text-[10px] font-mono-num text-[var(--text-muted)]" title="Detector Frequency Band (Hz, auto-clamped to Nyquist)">
            <input
              type="number"
              min={1}
              max={Math.round(nyqHz)}
              value={detLowHz}
              onChange={(e) => setDetLowHz(Number(e.target.value))}
              aria-label="Detector Low Hz"
              className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-1 text-[10.5px] text-[var(--text-primary)]"
            />
            <span>–</span>
            <input
              type="number"
              min={10}
              max={Math.round(nyqHz)}
              value={detHighHz}
              onChange={(e) => setDetHighHz(Number(e.target.value))}
              aria-label="Detector High Hz"
              className="w-16 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-1 text-[10.5px] text-[var(--text-primary)]"
            />
            <span className="hidden xl:inline">Hz</span>
          </div>
          <input
            type="number"
            step={1}
            min={1}
            max={30}
            value={detectorSnrDb}
            onChange={(e) => setDetectorSnrDb(Number(e.target.value))}
            title="Detector SNR / MAD Threshold"
            aria-label="Detector Threshold dB"
            className="w-11 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-1 font-mono-num text-[11px] text-[var(--text-primary)]"
          />
          <button
            type="button"
            onClick={() => setDetFullFile((v) => !v)}
            title="Toggle Detector Scope: Active Window vs Full File (Chunked Streaming)"
            className={`px-1.5 py-1 rounded-sm border text-[10.5px] font-mono-num ${
              detFullFile
                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-muted)]'
            }`}
          >
            {detFullFile ? 'Full File' : 'Window'}
          </button>
          {nyqWarning && (
            <span
              className="px-1.5 py-0.5 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)] text-[10px] font-mono-num"
              title={`File Nyquist (${(nyqHz / 1000).toFixed(1)} kHz) is below target band (${((activeDetOpt?.minNyqHz ?? 0) / 1000).toFixed(0)} kHz)`}
            >
              Nyq &lt; {((activeDetOpt?.minNyqHz ?? 0) / 1000).toFixed(0)}k
            </span>
          )}
          <button
            type="button"
            onClick={() => setConfigDrawerOpen(true)}
            title="Open 2-Tier Pro Detector Configuration (Commonly-Modified + Advanced + Save/Load JSON + TPWS1.mat)"
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1"
          >
            <Sliders className="w-3 h-3 text-[var(--accent)]" />
            Configure
          </button>
          <button
            type="button"
            disabled={detectorBusy}
            onClick={() =>
              onRunDetector(detectorMethod, detectorSnrDb, {
                lowHz: detLowHz,
                highHz: detHighHz,
                fullFile: detFullFile,
                paramsJson: JSON.stringify(detAdvancedParams),
              })
            }
            className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] disabled:opacity-50 text-[11px] font-semibold flex items-center gap-1.5"
          >
            {detectorBusy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Sparkles className="w-3 h-3" />
            )}
            {detectorBusy ? 'Running…' : 'Run Detector'}
          </button>
          {detectorBusy && onCancelDetector && (
            <button
              type="button"
              onClick={onCancelDetector}
              className="px-2 py-1 rounded-sm bg-[var(--err)] text-white text-[10.5px] font-semibold"
              title="Cancel active chunked scan"
            >
              Cancel
            </button>
          )}
        </div>
      </div>

      {/* Mode Content */}
      <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
        {(submode === 'studio' || submode === 'ltsa' || submode === 'mel') && (
          <>
            <WaveformStrip waveform={waveform} playheadSec={playheadSec} onSeek={onSeek} height={54} />
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                title={`${title}${submode !== 'studio' ? ` (${submode.toUpperCase()})` : ''}`}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
                onSelectSelection={onSelectSelection}
                onTriageSelection={onTriageSelection}
                onDeleteSelection={onDeleteSelection}
                onPlaySelection={onPlaySelection}
                onRunQuickDetector={() => onRunDetector(detectorMethod, detectorSnrDb)}
              />
            </div>
          </>
        )}

        {submode === 'waveform' && (
          <div className="flex-1 min-h-0 flex flex-col p-3 bg-[var(--bg-app)] gap-2">
            <div className="flex items-center justify-between text-[11px] font-mono-num text-[var(--text-muted)]">
              <span>Full-Resolution Amplitude &amp; RMS Waveform ({viewStartSec.toFixed(2)}–{viewEndSec.toFixed(2)} s)</span>
              <span>SR {summary.sampleRateHz.toLocaleString()} Hz · {summary.bitDepth}-bit</span>
            </div>
            <div className="flex-1 min-h-0 rounded-md border border-[var(--border)] overflow-hidden flex">
              <WaveformStrip waveform={waveform} playheadSec={playheadSec} onSeek={onSeek} fullHeight />
            </div>
          </div>
        )}

        {submode === 'welch' && (
          <div className="flex-1 min-h-0 flex flex-col p-4 bg-[var(--bg-app)] gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[13px] font-semibold text-[var(--text-primary)] m-0">
                  Welch Power Spectral Density — Mean vs. Unbiased Median-Welch (+1.59 dB)
                </h2>
                <p className="text-[11px] text-[var(--text-muted)] m-0">
                  Active mode: {params.welchMode === 'median' ? 'Unbiased Median (+1.59 dB)' : 'ISO Arithmetic Mean'} ·{' '}
                  {calibration.enabled ? 'dB re 1 μPa²/Hz' : 'dBFS/Hz'}
                </p>
              </div>
              <div className="flex items-center gap-1 p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px]">
                <button
                  type="button"
                  onClick={() => onChangeParams({ welchMode: 'mean' })}
                  className={`px-2 py-0.5 rounded-xs ${
                    params.welchMode === 'mean'
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)]'
                  }`}
                >
                  Mean
                </button>
                <button
                  type="button"
                  onClick={() => onChangeParams({ welchMode: 'median' })}
                  className={`px-2 py-0.5 rounded-xs ${
                    params.welchMode === 'median'
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)]'
                  }`}
                >
                  Median (+1.59 dB)
                </button>
              </div>
            </div>

            <div className="flex-1 min-h-0 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] p-3 flex flex-col">
              <svg viewBox="0 0 680 280" className="w-full flex-1 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const y = 20 + f * 220;
                  const db = params.maxDb - f * (params.maxDb - params.minDb);
                  return (
                    <g key={f}>
                      <line x1="48" y1={y} x2="660" y2={y} stroke="var(--border)" strokeDasharray="3 3" />
                      <text x="42" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9">
                        {db.toFixed(0)}
                      </text>
                    </g>
                  );
                })}
                {welchProfile.length > 1 && (
                  <>
                    <polyline
                      fill="none"
                      stroke="var(--text-muted)"
                      strokeWidth={params.welchMode === 'mean' ? 2.2 : 1.2}
                      strokeDasharray={params.welchMode === 'mean' ? undefined : '4 2'}
                      points={welchProfile
                        .map((pt, i) => {
                          const x = 48 + (i / (welchProfile.length - 1)) * 612;
                          const norm = (pt.meanDb - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                          const y = 240 - Math.max(0, Math.min(1, norm)) * 220;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ')}
                    />
                    <polyline
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth={params.welchMode === 'median' ? 2.4 : 1.3}
                      points={welchProfile
                        .map((pt, i) => {
                          const x = 48 + (i / (welchProfile.length - 1)) * 612;
                          const norm = (pt.medianDb - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                          const y = 240 - Math.max(0, Math.min(1, norm)) * 220;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ')}
                    />
                  </>
                )}
                <text x="354" y="268" textAnchor="middle" fill="var(--text-muted)" fontSize="10">
                  Frequency (0 – {((tile?.fMax ?? summary.sampleRateHz / 2) / 1000).toFixed(1)} kHz)
                </text>
              </svg>
              <div className="flex items-center gap-4 text-[11px] font-mono-num mt-2">
                <span className="text-[var(--text-muted)]">— Arithmetic Mean Welch</span>
                <span className="text-[var(--accent)]">— Unbiased Median-Welch (+1.59 dB)</span>
              </div>
            </div>
          </div>
        )}

        {submode === 'triton' && (
          <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 grid-rows-2 gap-px bg-[var(--border)]">
            {/* Panel 1: Real Rust LTSA Overview */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>1 · LONG-TERM SPECTRAL AVERAGE (LTSA)</span>
                <span>0.00–{totalDur.toFixed(1)} s</span>
              </div>
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={ltsaTile ?? tile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={0}
                  viewEndSec={totalDur}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  title={`${title} (LTSA)`}
                  showMinimap={false}
                  showColorbar={false}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                />
              </div>
            </div>

            {/* Panel 2: Mean / Median Welch Power Spectrum */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0 p-2.5">
              <div className="text-[10px] font-mono-num text-[var(--text-muted)] mb-2">
                2 · POWER SPECTRUM ({params.welchMode === 'median' ? 'MEDIAN +1.59 dB' : 'MEAN WELCH'})
              </div>
              <svg viewBox="0 0 260 150" className="w-full flex-1">
                <rect x="28" y="8" width="222" height="120" fill="var(--canvas-bg)" stroke="var(--border)" />
                {welchProfile.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="1.6"
                    points={welchProfile
                      .map((pt, i) => {
                        const x = 28 + (i / (welchProfile.length - 1)) * 222;
                        const db = params.welchMode === 'median' ? pt.medianDb : pt.meanDb;
                        const norm = (db - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                        const y = 128 - Math.max(0, Math.min(1, norm)) * 116;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(' ')}
                  />
                )}
                <text x="138" y="144" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                  Frequency (0 – {((tile?.fMax ?? 24000) / 1000).toFixed(1)} kHz)
                </text>
              </svg>
            </div>

            {/* Panel 3: High-Res Detail Spectrogram */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>3 · HIGH-RESOLUTION SPECTROGRAM (NFFT {params.nfft})</span>
                <span>{params.colormap.toUpperCase()}</span>
              </div>
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={tile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  title={`${title} (Triton Detail)`}
                  showMinimap={false}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                />
              </div>
            </div>

            {/* Panel 4: Synchronized Waveform & Telemetry */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] flex items-center text-[10px] font-mono-num text-[var(--text-muted)]">
                4 · TIME-SERIES WAVEFORM
              </div>
              <div className="flex-1 flex flex-col justify-center p-2">
                <WaveformStrip waveform={waveform} playheadSec={playheadSec} onSeek={onSeek} height={96} />
                <div className="mt-2 grid grid-cols-2 gap-1.5 text-[10px] font-mono-num text-[var(--text-muted)] px-1">
                  <div>SR: {summary.sampleRateHz.toLocaleString()} Hz</div>
                  <div>CH: {summary.channels}</div>
                  <div>Selections: {selections.length}</div>
                  <div>Hits: {hits.length}</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {submode === 'multiline' && (
          <div className="flex-1 min-h-0 flex flex-col gap-px bg-[var(--border)] overflow-hidden">
            {multiLineSlices.map((slice, i) => (
              <div key={i} className="flex-1 min-h-0 bg-[var(--bg-app)]">
                <SpectrogramCanvas
                  tile={slice}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={slice.tStart}
                  viewEndSec={slice.tEnd}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  title={`${title} Row ${i + 1}`}
                  showMinimap={false}
                  showColorbar={i === 0}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                />
              </div>
            ))}
          </div>
        )}

        {submode === 'raven' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="flex-[3] min-h-0 flex flex-col">
              <WaveformStrip waveform={waveform} playheadSec={playheadSec} onSeek={onSeek} height={46} />
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={tile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  title={`${title} (Raven Pro)`}
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                  onSelectSelection={onSelectSelection}
                  onTriageSelection={onTriageSelection}
                  onDeleteSelection={onDeleteSelection}
                  onPlaySelection={onPlaySelection}
                />
              </div>
            </div>
            <div className="flex-[2] min-h-[140px] border-t border-[var(--border-strong)] bg-[var(--bg-surface)] flex flex-col overflow-hidden">
              <div className="h-8 px-3 border-b border-[var(--border)] flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                  Raven Pro Selection Table ({selections.length} rows)
                </span>
                <button
                  type="button"
                  onClick={onExportRaven}
                  className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  Export .txt (Raven TSV)
                </button>
              </div>
              <div className="flex-1 overflow-auto">
                <table className="w-full text-left text-[11px] border-collapse">
                  <thead className="sticky top-0 bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] text-[var(--text-muted)] uppercase">
                    <tr>
                      <th className="py-1.5 px-2.5">#</th>
                      <th className="py-1.5 px-2.5">Begin (s)</th>
                      <th className="py-1.5 px-2.5">End (s)</th>
                      <th className="py-1.5 px-2.5">Low–High (Hz)</th>
                      <th className="py-1.5 px-2.5">Peak (Hz)</th>
                      <th className="py-1.5 px-2.5">Annotation</th>
                      <th className="py-1.5 px-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selections.map((s, idx) => (
                      <tr
                        key={s.id}
                        onClick={() => {
                          onSelectSelection(s.id);
                          onSeek(s.beginTimeSec);
                        }}
                        className={`border-b border-[var(--border)]/60 cursor-pointer ${
                          s.id === selectedRowId ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <td className="py-1 px-2.5 font-mono-num">{idx + 1}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.beginTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.endTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">
                          {s.lowFreqHz}–{s.highFreqHz}
                        </td>
                        <td className="py-1 px-2.5 font-mono-num">{s.peakFreqHz}</td>
                        <td className="py-1 px-2.5">{s.species !== 'Unassigned' ? s.species : s.label}</td>
                        <td className="py-1 px-2.5 text-right" onClick={(e) => e.stopPropagation()}>
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => onPlaySelection(s)}
                              className="p-0.5 text-[var(--accent)]"
                              title="Play Selection"
                            >
                              <Play className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriageSelection(s.id, 'accepted')}
                              className="p-0.5 text-[var(--ok)]"
                              title="Accept"
                            >
                              <Check className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriageSelection(s.id, 'rejected')}
                              className="p-0.5 text-[var(--err)]"
                              title="Reject"
                            >
                              <X className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteSelection(s.id)}
                              className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)]"
                              title="Delete"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {submode === 'surface3d' && (
          <div className="flex-1 min-h-0">
            <Surface3DCanvas tile={tile} params={params} />
          </div>
        )}

        {submode === 'wavelet' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="h-7 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>Morlet Continuous Wavelet Scalogram (Multi-Resolution Transient Analysis)</span>
              <span className="font-mono-num">ω₀ = 6.0 · Log-Scale</span>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                title={`${title} (Wavelet)`}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
              />
            </div>
          </div>
        )}

        {submode === 'cepstrogram' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="h-7 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>Power Cepstrogram (Quefrency Domain — Sperm Whale IPI &amp; Harmonic Pitch Tracking)</span>
              <span className="font-mono-num">Y-Axis: Quefrency (ms)</span>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                title={`${title} (Cepstrogram)`}
                yAxisUnit="ms"
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
              />
            </div>
          </div>
        )}
      </div>

      <DetectorConfigDrawer
        open={configDrawerOpen}
        detectorId={detectorMethod}
        params={detAdvancedParams}
        running={detectorBusy}
        onChangeParams={setDetAdvancedParams}
        onClose={() => setConfigDrawerOpen(false)}
        onRun={() =>
          onRunDetector(detectorMethod, detectorSnrDb, {
            lowHz: detLowHz,
            highHz: detHighHz,
            fullFile: detFullFile,
            paramsJson: JSON.stringify(detAdvancedParams),
          })
        }
        onExportTpws={() => void sonicBackend.exportTpwsMat(summary?.name)}
      />
    </div>
  );
};
