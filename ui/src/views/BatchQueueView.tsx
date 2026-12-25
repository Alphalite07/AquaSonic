import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FolderOpen,
  FolderPlus,
  Loader2,
  Play,
  Square,
  Trash2,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type { DspParams } from '../types/soniclet';

type BatchOperation =
  | 'BatchLTSA'
  | 'TriHyb HMS'
  | 'Flowchart'
  | 'Decimate'
  | 'Batch Clips'
  | 'BLED Detector'
  | 'SPICE Clicks'
  | 'Whistle & Moan'
  | 'Reef Snap Ecology';

interface BatchItem {
  id: string;
  fileName: string;
  sizeMb: string;
  file?: File;
  nativePath?: string;
  folderPath?: string;
  operation: BatchOperation;
  progress: number;
  hits: number;
  summary: string;
  error?: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
}

const OPERATIONS: BatchOperation[] = [
  'BatchLTSA',
  'TriHyb HMS',
  'Flowchart',
  'Decimate',
  'Batch Clips',
  'BLED Detector',
  'SPICE Clicks',
  'Whistle & Moan',
  'Reef Snap Ecology',
];

const BATCH_DSP_DEFAULTS: DspParams = {
  nfft: 1024,
  winLen: 1024,
  overlapPct: 50,
  windowType: 'hann',
  minDb: -90,
  maxDb: -20,
  brightness: 0,
  contrast: 1,
  colormap: 'ocean',
  logFreq: false,
  harmonics: 0,
  bypassFilters: false,
  filterEnabled: false,
  filterLowHz: 100,
  filterHighHz: 20000,
  shrimpVetoEnabled: false,
  denoiseEnabled: false,
  denoiseStrength: 0.5,
  welchMode: 'mean',
  heterodyneEnabled: false,
  heterodyneHz: 4000,
  playbackSpeed: 1,
  volume: 0.85,
  loopPlayback: false,
};

function opToDetectorMethod(op: BatchOperation): string {
  switch (op) {
    case 'SPICE Clicks':
      return 'spice';
    case 'Whistle & Moan':
      return 'whistle';
    case 'Reef Snap Ecology':
      return 'reef_snap';
    default:
      return 'bled';
  }
}

export const BatchQueueView: React.FC<{
  onLog?: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}> = ({ onLog }) => {
  const [queue, setQueue] = useState<BatchItem[]>([]);
  const [operation, setOperation] = useState<BatchOperation>('TriHyb HMS');
  const [running, setRunning] = useState(false);
  const [completionSummary, setCompletionSummary] = useState<string | null>(null);
  const cancelRef = useRef(false);

  const addFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const added: BatchItem[] = Array.from(files).map((f, idx) => ({
      id: `q-${Date.now()}-${idx}`,
      fileName: f.name,
      sizeMb: `${(f.size / (1024 * 1024)).toFixed(2)} MB`,
      file: f,
      operation,
      progress: 0,
      hits: 0,
      summary: 'Waiting in queue',
      status: 'queued',
    }));
    setQueue((prev) => [...prev, ...added]);
    setCompletionSummary(null);
  };

  const addNativeFilesDesktop = async () => {
    const paths = await sonicBackend.openNativeFilesDialog();
    if (!paths.length) return;
    const added: BatchItem[] = paths.map((p, idx) => ({
      id: `nat-${Date.now()}-${idx}`,
      fileName: p.split(/[\\/]/).pop() || p,
      sizeMb: 'Native Disk Stream',
      nativePath: p,
      operation,
      progress: 0,
      hits: 0,
      summary: 'Queued (zero-copy disk stream)',
      status: 'queued',
    }));
    setQueue((prev) => [...prev, ...added]);
    setCompletionSummary(null);
  };

  const addFolderDesktop = async () => {
    const folder = await sonicBackend.openNativeFolderDialog();
    if (!folder) return;
    setQueue((prev) => [
      ...prev,
      {
        id: `dir-${Date.now()}`,
        fileName: folder,
        sizeMb: 'Directory',
        folderPath: folder,
        operation,
        progress: 0,
        hits: 0,
        summary: 'Native survey directory',
        status: 'queued',
      },
    ]);
    setCompletionSummary(null);
  };

  const removeItem = (id: string) => {
    setQueue((prev) => prev.filter((item) => item.id !== id));
  };

  const clearQueue = () => {
    if (running) return;
    setQueue([]);
    setCompletionSummary(null);
  };

  const runBatch = async () => {
    if (queue.length === 0 || running) return;
    cancelRef.current = false;
    setRunning(true);
    setCompletionSummary(null);
    let succeeded = 0;
    let failed = 0;
    let totalHits = 0;

    for (const item of queue) {
      if (cancelRef.current) {
        setQueue((prev) =>
          prev.map((q) => (q.status === 'queued' ? { ...q, status: 'cancelled', summary: 'Cancelled' } : q)),
        );
        break;
      }

      setQueue((prev) =>
        prev.map((q) => (q.id === item.id ? { ...q, status: 'running', progress: 25, summary: `Running ${q.operation}…` } : q)),
      );

      try {
        if (item.nativePath && sonicBackend.isTauri) {
          const results = await sonicBackend.batchProcessNativeFiles(
            [item.nativePath],
            opToDetectorMethod(item.operation),
          );
          const r0 = results[0];
          const sumHits = r0?.detections_count ?? 0;
          totalHits += sumHits;
          succeeded++;
          setQueue((prev) =>
            prev.map((q) =>
              q.id === item.id
                ? {
                    ...q,
                    status: r0?.error ? 'error' : 'done',
                    progress: 100,
                    hits: sumHits,
                    error: r0?.error ?? undefined,
                    summary: r0?.error ? r0.error : (r0?.summary || `${sumHits} detections`),
                  }
                : q,
            ),
          );
        } else if (item.folderPath && sonicBackend.isTauri) {
          const results = await sonicBackend.batchProcessFolder(
            item.folderPath,
            opToDetectorMethod(item.operation),
          );
          const sumHits = results.reduce((s, r) => s + r.detections_count, 0);
          totalHits += sumHits;
          succeeded++;
          setQueue((prev) =>
            prev.map((q) =>
              q.id === item.id
                ? {
                    ...q,
                    status: 'done',
                    progress: 100,
                    hits: sumHits,
                    summary: `${results.length} files processed (${sumHits} hits)`,
                  }
                : q,
            ),
          );
        } else if (item.file) {
          const loaded = await sonicBackend.loadLocalFile(item.file);
          setQueue((prev) => prev.map((q) => (q.id === item.id ? { ...q, progress: 60 } : q)));
          const span = Math.min(loaded.durationSec, 30.0);
          let hitCount = 0;
          let msg = '';
          if (item.operation === 'BatchLTSA') {
            const tile = await sonicBackend.computeSpectrogramTile(0, 0, span, BATCH_DSP_DEFAULTS, 'ltsa');
            msg = `LTSA ${tile.cols}×${tile.rows} (${tile.computeMs.toFixed(1)} ms)`;
          } else if (item.operation === 'TriHyb HMS') {
            const sc = await sonicBackend.computeSoundscapeAsync(0, 'median', []);
            hitCount = sc?.hmsBandsHz.length ?? 0;
            msg = `HMS ${hitCount} bands, ACI ${sc?.aci.toFixed(1) ?? 0}`;
          } else if (item.operation === 'Flowchart') {
            const presets = await sonicBackend.listFlowchartPresets();
            const res = await sonicBackend.runFlowchart(presets[0], 0, 0, span);
            hitCount = res.detections.length;
            msg = `Flowchart: ${hitCount} detections (${res.computeMs.toFixed(1)} ms)`;
          } else if (item.operation === 'Decimate') {
            await sonicBackend.decimateAudioWav(0, 4, item.fileName);
            hitCount = 1;
            msg = `Decimated 4x WAV exported (${(loaded.sampleRateHz / 4000).toFixed(1)} kHz)`;
          } else if (item.operation === 'Batch Clips') {
            const res = await sonicBackend.runDetectorsAsync('bled', 0, 0, span, BATCH_DSP_DEFAULTS, 6.0);
            const clipHits = res.hits.slice(0, 5);
            for (const h of clipHits) {
              await sonicBackend.exportSelectionWavClip(
                {
                  id: h.id,
                  beginTimeSec: h.tStart,
                  endTimeSec: h.tEnd,
                  lowFreqHz: h.fLow,
                  highFreqHz: h.fHigh,
                  peakFreqHz: h.peakFreqHz ?? Math.round((h.fLow + h.fHigh) * 0.5),
                  deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
                  deltaFreqHz: Math.round(h.fHigh - h.fLow),
                  snrDb: h.snrDb ?? 0,
                  label: h.label,
                  species: h.label,
                  status: 'unreviewed',
                  confidence: h.score,
                  source: 'detector',
                },
                0,
                BATCH_DSP_DEFAULTS,
              );
            }
            hitCount = clipHits.length;
            msg = `Exported ${clipHits.length} WAV clip(s) from ${res.hits.length} detections`;
          } else {
            const res = await sonicBackend.runDetectorsAsync(
              opToDetectorMethod(item.operation),
              0,
              0,
              span,
              BATCH_DSP_DEFAULTS,
              6.0,
            );
            hitCount = res.hits.length;
            msg = res.summary;
          }
          totalHits += hitCount;
          succeeded++;
          setQueue((prev) =>
            prev.map((q) =>
              q.id === item.id ? { ...q, status: 'done', progress: 100, hits: hitCount, summary: msg } : q,
            ),
          );
        }
      } catch (err) {
        failed++;
        const errMsg = err instanceof Error ? err.message : String(err);
        setQueue((prev) =>
          prev.map((q) =>
            q.id === item.id
              ? { ...q, status: 'error', progress: 100, error: errMsg, summary: errMsg }
              : q,
          ),
        );
      }
    }

    setRunning(false);
    const summaryText = cancelRef.current
      ? `Batch cancelled: ${succeeded} completed, ${failed} failed.`
      : `Batch complete: ${succeeded}/${queue.length} succeeded, ${failed} failed, ${totalHits} total items/detections.`;
    setCompletionSummary(summaryText);
    onLog?.(summaryText, failed > 0 ? 'warn' : 'info');
  };

  const exportCsv = () => {
    const header = 'File,Size,Operation,Hits,Status,Summary\n';
    const rows = queue
      .map(
        (q) =>
          `"${q.fileName}","${q.sizeMb}","${q.operation}",${q.hits},${q.status},"${q.summary.replace(/"/g, '""')}"`,
      )
      .join('\n');
    sonicBackend.downloadTextFile('soniclet_batch_summary.csv', header + rows, 'text/csv');
  };

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Multi-File Batch Processing Queue
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            Queue local recordings or survey folders to run BatchLTSA, TriHyb HMS, Flowcharts,
            Decimation, Batch Clips, or detectors in Rust.
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <select
            value={operation}
            onChange={(e) => setOperation(e.target.value as BatchOperation)}
            aria-label="Batch Operation"
            className="bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11px] text-[var(--text-primary)]"
          >
            {OPERATIONS.map((op) => (
              <option key={op} value={op}>
                {op}
              </option>
            ))}
          </select>

          {sonicBackend.isTauri ? (
            <button
              type="button"
              onClick={() => void addNativeFilesDesktop()}
              className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1.5"
            >
              <FolderPlus className="w-3.5 h-3.5 text-[var(--accent)]" />
              Add Files
            </button>
          ) : (
            <label className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1.5 cursor-pointer">
              <FolderPlus className="w-3.5 h-3.5 text-[var(--accent)]" />
              Add Files
              <input
                type="file"
                multiple
                accept=".wav,.flac,.ogg,.mp3,.xwav,.ltsa"
                className="hidden"
                onChange={(e) => {
                  addFiles(e.target.files);
                  e.target.value = '';
                }}
              />
            </label>
          )}

          {sonicBackend.isTauri && (
            <button
              type="button"
              onClick={() => void addFolderDesktop()}
              className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1.5"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[var(--accent)]" />
              Add Folder
            </button>
          )}

          {running ? (
            <button
              type="button"
              onClick={() => {
                cancelRef.current = true;
              }}
              className="px-3 py-1.5 rounded-sm bg-[var(--err)] text-white text-[11px] font-semibold flex items-center gap-1"
            >
              <Square className="w-3 h-3" />
              Cancel
            </button>
          ) : (
            <button
              type="button"
              disabled={queue.length === 0}
              onClick={() => void runBatch()}
              className="px-3 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] disabled:opacity-40 text-[11px] font-semibold flex items-center gap-1"
            >
              <Play className="w-3 h-3" />
              Run Queue ({queue.length})
            </button>
          )}

          <button
            type="button"
            disabled={queue.length === 0 || running}
            onClick={clearQueue}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] disabled:opacity-40 text-[11px] flex items-center gap-1"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear Queue
          </button>

          <button
            type="button"
            disabled={queue.length === 0}
            onClick={exportCsv}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] disabled:opacity-40 text-[11px] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" />
            CSV
          </button>
        </div>
      </div>

      {completionSummary && (
        <div className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--accent)]/40 text-[11.5px] text-[var(--text-primary)] flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-[var(--ok)] shrink-0" />
          <span>{completionSummary}</span>
        </div>
      )}

      <div className="rounded-md bg-[var(--bg-surface)] border border-[var(--border)] overflow-x-auto">
        {queue.length === 0 ? (
          <div className="py-12 px-4 text-center text-[12px] text-[var(--text-muted)]">
            Batch queue is empty. Click <strong>Add Files</strong>
            {sonicBackend.isTauri ? ' or Add Folder' : ''} to queue recordings for processing.
          </div>
        ) : (
          <table className="w-full text-left text-[12px] border-collapse">
            <thead className="bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] uppercase text-[var(--text-muted)]">
              <tr>
                <th className="py-2 px-3">Recording / Folder</th>
                <th className="py-2 px-3">Size</th>
                <th className="py-2 px-3">Operation</th>
                <th className="py-2 px-3 w-40">Progress</th>
                <th className="py-2 px-3">Result</th>
                <th className="py-2 px-3 text-right">Status</th>
                <th className="py-2 px-3 text-right w-12">Remove</th>
              </tr>
            </thead>
            <tbody>
              {queue.map((item) => (
                <tr key={item.id} className="border-b border-[var(--border)]/60">
                  <td className="py-2 px-3 font-mono-num text-[11px] text-[var(--text-primary)]">
                    {item.fileName}
                  </td>
                  <td className="py-2 px-3 font-mono-num text-[11px] text-[var(--text-muted)]">
                    {item.sizeMb}
                  </td>
                  <td className="py-2 px-3 text-[11px] text-[var(--text-secondary)]">
                    {item.operation}
                  </td>
                  <td className="py-2 px-3">
                    <div className="h-2 rounded-full bg-[var(--bg-elevated)] border border-[var(--border)] overflow-hidden">
                      <div
                        className="h-full transition-all"
                        style={{
                          width: `${item.progress}%`,
                          background: item.status === 'error' ? 'var(--err)' : 'var(--accent)',
                        }}
                      />
                    </div>
                  </td>
                  <td className="py-2 px-3 text-[11px] text-[var(--text-muted)] max-w-[240px] truncate" title={item.summary}>
                    {item.summary}
                  </td>
                  <td className="py-2 px-3 text-right">
                    {item.status === 'done' ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[var(--ok)]">
                        <CheckCircle2 className="w-3.5 h-3.5" /> Done
                      </span>
                    ) : item.status === 'running' ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)]">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" /> Running
                      </span>
                    ) : item.status === 'error' ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[var(--err)]">
                        <AlertCircle className="w-3.5 h-3.5" /> Error
                      </span>
                    ) : (
                      <span className="text-[11px] text-[var(--text-muted)] capitalize">{item.status}</span>
                    )}
                  </td>
                  <td className="py-2 px-3 text-right">
                    <button
                      type="button"
                      disabled={running}
                      onClick={() => removeItem(item.id)}
                      aria-label={`Remove ${item.fileName}`}
                      title="Remove from Queue"
                      className="p-1 rounded-xs hover:bg-[var(--err-soft)] text-[var(--text-muted)] hover:text-[var(--err)] disabled:opacity-35"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
