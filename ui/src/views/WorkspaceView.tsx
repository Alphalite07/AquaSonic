import React, { useMemo } from 'react';
import { Download, Sparkles } from 'lucide-react';
import { SpectrogramCanvas } from '../components/SpectrogramCanvas';
import { Surface3DCanvas } from '../components/Surface3DCanvas';
import { WaveformStrip } from '../components/WaveformStrip';
import type {
  AudioSummary,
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
  waveform: WaveformData | null;
  params: DspParams;
  viewStartSec: number;
  viewEndSec: number;
  playheadSec: number;
  selections: SelectionRow[];
  hits: DetectorHit[];
  onChangeSubmode: (m: SubModeId) => void;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (s: number, e: number) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onRunQuickDetector: () => void;
  onExportRaven: () => void;
}

const SUBMODES: { id: SubModeId; label: string }[] = [
  { id: 'studio', label: 'Studio Pro' },
  { id: 'triton', label: 'Triton 4-Panel' },
  { id: 'multiline', label: 'Multi-Line' },
  { id: 'raven', label: 'Raven Pro' },
  { id: 'surface3d', label: '3D Surface' },
  { id: 'wavelet', label: 'Wavelet' },
  { id: 'cepstrogram', label: 'Cepstrogram' },
];

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  submode,
  summary,
  tile,
  waveform,
  params,
  viewStartSec,
  viewEndSec,
  playheadSec,
  selections,
  hits,
  onChangeSubmode,
  onChangeParams,
  onChangeViewRange,
  onSeek,
  onAddSelection,
  onRunQuickDetector,
  onExportRaven,
}) => {
  const totalDur = summary?.durationSec ?? 6.0;
  const title = summary?.name ?? 'Untitled Recording';

  // Mean Power Spectrum profile for Triton 4-Panel
  const meanSpectrum = useMemo(() => {
    if (!tile) return [];
    const pts: { f: number; db: number }[] = [];
    const step = Math.max(1, Math.floor(tile.rows / 48));
    for (let r = 0; r < tile.rows; r += step) {
      let sum = 0;
      for (let c = 0; c < tile.cols; c++) sum += tile.data[r * tile.cols + c];
      pts.push({
        f: tile.fMin + (r / Math.max(1, tile.rows - 1)) * (tile.fMax - tile.fMin),
        db: sum / Math.max(1, tile.cols),
      });
    }
    return pts;
  }, [tile]);

  // Slice tile into 3 time rows for Multi-Line mode
  const multiLineSlices = useMemo(() => {
    if (!tile || submode !== 'multiline') return [];
    const sliceCols = Math.max(8, Math.floor(tile.cols / 3));
    return [0, 1, 2].map((idx) => {
      const c0 = idx * sliceCols;
      const c1 = idx === 2 ? tile.cols : Math.min(tile.cols, c0 + sliceCols);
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
  }, [tile, submode]);

  return (
    <div className="flex flex-col w-full h-full min-h-0 overflow-hidden bg-[var(--bg-app)]">
      {/* Sub-mode Tab Bar */}
      <div className="h-9 shrink-0 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 overflow-x-auto">
        <div className="flex items-center gap-1">
          {SUBMODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onChangeSubmode(m.id)}
              className={`px-2.5 py-1 rounded-sm text-[11px] font-medium whitespace-nowrap transition-colors ${
                submode === m.id
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] border border-transparent'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onRunQuickDetector}
            className="px-2.5 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
          >
            <Sparkles className="w-3 h-3 text-[var(--accent)]" />
            Run Detector
          </button>
        </div>
      </div>

      {/* Mode Content */}
      <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
        {submode === 'studio' && (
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
                hits={hits}
                title={title}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
                onRunQuickDetector={onRunQuickDetector}
              />
            </div>
          </>
        )}

        {submode === 'triton' && (
          <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 grid-rows-2 gap-px bg-[var(--border)]">
            {/* Panel 1: LTSA Overview */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>1 · LONG-TERM SPECTRAL AVERAGE (LTSA)</span>
                <span>0.00–{totalDur.toFixed(1)} s</span>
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

            {/* Panel 2: Mean Power Spectrum */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0 p-2.5">
              <div className="text-[10px] font-mono-num text-[var(--text-muted)] mb-2">
                2 · MEAN POWER SPECTRUM (WELCH)
              </div>
              <svg viewBox="0 0 260 150" className="w-full flex-1">
                <rect x="28" y="8" width="222" height="120" fill="var(--canvas-bg)" stroke="var(--border)" />
                {meanSpectrum.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="1.6"
                    points={meanSpectrum
                      .map((pt, i) => {
                        const x = 28 + (i / (meanSpectrum.length - 1)) * 222;
                        const norm = (pt.db - params.minDb) / Math.max(1, params.maxDb - params.minDb);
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
                  <div>SR: {(summary?.sampleRateHz ?? 48000).toLocaleString()} Hz</div>
                  <div>CH: {summary?.channels ?? 1}</div>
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
                  hits={hits}
                  title={`${title} (Raven Pro)`}
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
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
                      <th className="py-1.5 px-2.5">Selection</th>
                      <th className="py-1.5 px-2.5">Begin Time (s)</th>
                      <th className="py-1.5 px-2.5">End Time (s)</th>
                      <th className="py-1.5 px-2.5">Low Freq (Hz)</th>
                      <th className="py-1.5 px-2.5">High Freq (Hz)</th>
                      <th className="py-1.5 px-2.5">Peak Freq (Hz)</th>
                      <th className="py-1.5 px-2.5">Annotation</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selections.map((s, idx) => (
                      <tr key={s.id} className="border-b border-[var(--border)]/60 hover:bg-[var(--bg-hover)]">
                        <td className="py-1 px-2.5 font-mono-num">{idx + 1}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.beginTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.endTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.lowFreqHz}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.highFreqHz}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.peakFreqHz}</td>
                        <td className="py-1 px-2.5">{s.species !== 'Unassigned' ? s.species : s.label}</td>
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
    </div>
  );
};
