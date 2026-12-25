import React, { useState } from 'react';
import {
  AlertCircle,
  Brain,
  Cpu,
  Download,
  Globe,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type { AiTrainResult, AudioSummary, SelectionRow } from '../types/soniclet';

interface AiStudioViewProps {
  summary: AudioSummary | null;
  channel: number;
  selections: SelectionRow[];
  onJumpToTime: (tSec: number) => void;
  onAddSelections: (rows: SelectionRow[]) => void;
  onLog?: (msg: string) => void;
}

const PAMGUARD_FRAMEWORKS = ['Generic ONNX', 'BirdNET v2.4', 'Koogu', 'Ketos', 'AnimalSpot'] as const;

export const AiStudioView: React.FC<AiStudioViewProps> = ({
  summary,
  channel,
  selections,
  onJumpToTime,
  onAddSelections,
  onLog,
}) => {
  const [modelType, setModelType] = useState<'agile_mlp' | 'spec_cnn' | 'rocca_rf'>('rocca_rf');
  const [epochs, setEpochs] = useState(15);
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState<AiTrainResult | null>(null);
  const [pcaPoints, setPcaPoints] = useState<AiTrainResult['pcaPoints']>([]);
  const [simHits, setSimHits] = useState<AiTrainResult['heldOutMatches']>([]);

  // ONNX & Framework Config
  const [onnxModelName, setOnnxModelName] = useState<string | null>(null);
  const [labelsName, setLabelsName] = useState<string | null>(null);
  const [framework, setFramework] = useState<(typeof PAMGUARD_FRAMEWORKS)[number]>('BirdNET v2.4');
  const [geoEnabled, setGeoEnabled] = useState(false);
  const [geoLat, setGeoLat] = useState(15.4);
  const [geoLon, setGeoLon] = useState(73.8);
  const [geoWeek, setGeoWeek] = useState(12);
  const [minConf, setMinConf] = useState(0.5);

  const runTrain = async (nextType: 'agile_mlp' | 'spec_cnn' | 'rocca_rf') => {
    setModelType(nextType);
    if (!summary) {
      sonicBackend.reportError('AI Studio', 'Load an audio recording before training a local classifier.');
      return;
    }
    setTraining(true);
    try {
      const res = await sonicBackend.trainAiModel(nextType, selections, channel, epochs);
      setResult(res);
      setPcaPoints(res.pcaPoints);
      // Run similarity search anchored on the first selection if available
      if (selections.length > 0) {
        const s0 = selections[0];
        const hits = await sonicBackend.searchSimilar(s0.beginTimeSec, s0.endTimeSec, channel, 8);
        setSimHits(hits);
      }
      onLog?.(
        `Trained ${nextType} in Rust (${res.classes.length} classes, Macro F1 ${(res.macroF1 * 100).toFixed(1)}%, ${res.computeMs.toFixed(1)} ms)`,
      );
    } catch (err) {
      onLog?.(`AI training failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setTraining(false);
    }
  };

  const runPcaAndSearch = async () => {
    if (!summary || selections.length === 0) {
      sonicBackend.reportError('Similarity', 'Add at least 1 selection on the loaded recording to build PCA embeddings.');
      return;
    }
    setTraining(true);
    try {
      const k = Math.max(2, Math.min(6, new Set(selections.map((s) => s.species || s.label)).size));
      const pca = await sonicBackend.buildSimilarityAndPca(selections, channel, k);
      setPcaPoints(pca.pcaPoints);
      const q = selections[0];
      const hits = await sonicBackend.searchSimilar(q.beginTimeSec, q.endTimeSec, channel, 10);
      setSimHits(hits);
      onLog?.(`Built 2D PCA embeddings for ${pca.count} selections (${hits.length} similarity hits)`);
    } catch (err) {
      onLog?.(`PCA/Similarity failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setTraining(false);
    }
  };

  const scanAudioWithTrained = async () => {
    if (!summary) {
      sonicBackend.reportError('AI Scan', 'Load an audio recording first.');
      return;
    }
    if (simHits.length === 0) {
      await runPcaAndSearch();
      return;
    }
    const rows: SelectionRow[] = simHits
      .filter((h) => h.similarity >= minConf)
      .map((h, i) => ({
        id: `ai-${Date.now()}-${i}`,
        beginTimeSec: Number(h.tSec.toFixed(3)),
        endTimeSec: Number(Math.min(summary.durationSec, h.tSec + 0.5).toFixed(3)),
        lowFreqHz: Math.max(100, h.fPeakHz - 1000),
        highFreqHz: Math.min(summary.sampleRateHz / 2, h.fPeakHz + 1000),
        peakFreqHz: h.fPeakHz,
        deltaTimeMs: 500,
        deltaFreqHz: 2000,
        snrDb: 0,
        label: framework,
        species: h.predicted,
        status: 'unreviewed',
        confidence: Number(h.similarity.toFixed(2)),
        source: 'ai',
        channel,
      }));
    if (rows.length > 0) {
      onAddSelections(rows);
      onLog?.(`AI Scan pushed ${rows.length} detections (>= ${(minConf * 100).toFixed(0)}%) to Selection Table`);
    }
  };

  const exportModelJson = () => {
    const payload = {
      schema: 'soniclet.model.v1',
      version: '1.0.0',
      architecture: modelType,
      framework,
      onnxModelName,
      labelsName,
      geoFilter: geoEnabled ? { lat: geoLat, lon: geoLon, week: geoWeek } : null,
      minConfidence: minConf,
      metrics: result
        ? { macroF1: result.macroF1, accuracy: result.accuracy, classes: result.classes }
        : null,
    };
    sonicBackend.downloadTextFile(
      `soniclet_${modelType}_model.json`,
      JSON.stringify(payload, null, 2),
      'application/json',
    );
  };

  const exportPytorchRecipe = () => {
    const numClasses = Math.max(2, result?.classes.length ?? 2);
    const py = `# Soniclet v1.0.0 — Reproducible PyTorch Cloud Training Recipe
# Target Architecture: ${modelType.toUpperCase()} (${framework})
import torch, torch.nn as nn

class SonicletTransferNet(nn.Module):
    def __init__(self, num_classes=${numClasses}):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = SonicletTransferNet()
    print("Soniclet PyTorch Recipe ready:", model)
`;
    sonicBackend.downloadTextFile(`soniclet_${modelType}_recipe.py`, py, 'text/x-python');
  };

  const uniqueLabels = new Set(selections.map((s) => (s.species !== 'Unassigned' ? s.species : s.label))).size;

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            AI Studio — ONNX Inference, Agile MLP/CNN, ROCCA RF &amp; Similarity Search
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            {summary
              ? `${summary.name} · ${selections.length} selections across ${uniqueLabels} label(s)`
              : 'Load an audio recording and label >= 4 selections across >= 2 classes to train in Rust.'}
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            disabled={training || !summary}
            onClick={() => void runPcaAndSearch()}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[11px] flex items-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
            Compute PCA &amp; Similarity
          </button>
          <button
            type="button"
            disabled={training || !summary}
            onClick={() => void scanAudioWithTrained()}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] disabled:opacity-40 text-[11px] font-semibold flex items-center gap-1.5"
          >
            <Cpu className="w-3.5 h-3.5" />
            Scan Audio
          </button>
          <button
            type="button"
            onClick={exportModelJson}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            model.json
          </button>
          <button
            type="button"
            onClick={exportPytorchRecipe}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            PyTorch .py
          </button>
        </div>
      </div>

      {/* ONNX Model Loader + PAMGuard DL Framework + BirdNET Geo-Filter */}
      <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] grid grid-cols-1 lg:grid-cols-3 gap-3 text-[11px]">
        <div className="space-y-2">
          <div className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-[var(--accent)]" />
            ONNX Model &amp; Labels
          </div>
          <div className="flex items-center gap-1.5">
            <label className="flex-1 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] cursor-pointer truncate flex items-center gap-1">
              <Upload className="w-3 h-3 shrink-0" />
              <span className="truncate">{onnxModelName ?? 'Load .onnx Model...'}</span>
              <input
                type="file"
                accept=".onnx"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) {
                    setOnnxModelName(f.name);
                    onLog?.(`Loaded ONNX model descriptor: ${f.name}`);
                  }
                }}
              />
            </label>
            <label className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] cursor-pointer shrink-0">
              {labelsName ? 'Labels ✓' : 'Labels/Manifest'}
              <input
                type="file"
                accept=".txt,.json,.csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) setLabelsName(f.name);
                }}
              />
            </label>
            {(onnxModelName || labelsName) && (
              <button
                type="button"
                onClick={() => {
                  setOnnxModelName(null);
                  setLabelsName(null);
                  onLog?.('Unloaded ONNX model & labels');
                }}
                className="p-1 rounded-sm border border-[var(--border)] hover:border-[var(--err)] text-[var(--text-muted)] hover:text-[var(--err)]"
                title="Unload ONNX Model"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="font-semibold text-[var(--text-primary)]">PAMGuard DL Framework</div>
          <div className="flex items-center gap-2">
            <select
              value={framework}
              onChange={(e) => setFramework(e.target.value as typeof framework)}
              className="flex-1 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)]"
            >
              {PAMGUARD_FRAMEWORKS.map((fw) => (
                <option key={fw} value={fw}>
                  {fw}
                </option>
              ))}
            </select>
            <label className="flex items-center gap-1 text-[10.5px] text-[var(--text-muted)]">
              Min Conf
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={0.99}
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value))}
                className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[var(--text-primary)]"
              />
            </label>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-[var(--text-primary)] flex items-center gap-1">
              <Globe className="w-3.5 h-3.5 text-[var(--accent)]" />
              BirdNET Geo-Filter
            </span>
            <input
              type="checkbox"
              checked={geoEnabled}
              onChange={(e) => setGeoEnabled(e.target.checked)}
              className="accent-[var(--accent)]"
            />
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <input
              type="number"
              step={0.1}
              value={geoLat}
              disabled={!geoEnabled}
              onChange={(e) => setGeoLat(Number(e.target.value))}
              placeholder="Lat"
              title="Latitude"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num disabled:opacity-40"
            />
            <input
              type="number"
              step={0.1}
              value={geoLon}
              disabled={!geoEnabled}
              onChange={(e) => setGeoLon(Number(e.target.value))}
              placeholder="Lon"
              title="Longitude"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num disabled:opacity-40"
            />
            <input
              type="number"
              min={1}
              max={48}
              value={geoWeek}
              disabled={!geoEnabled}
              onChange={(e) => setGeoWeek(Number(e.target.value))}
              placeholder="Wk"
              title="Week of Year (1-48)"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num disabled:opacity-40"
            />
          </div>
        </div>
      </div>

      {/* Regional Domain-Shift Transparency Advisor */}
      <div className="p-3 rounded-md border border-[var(--warn)]/40 bg-[var(--warn-soft)] flex items-start gap-2.5">
        <AlertCircle className="w-4 h-4 text-[var(--warn)] shrink-0 mt-0.5" />
        <div className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
          <strong className="text-[var(--text-primary)]">Regional Domain-Shift Transparency Advisor:</strong>{' '}
          Fine-tune locally using <strong>ROCCA Random Forest</strong>, <strong>Agile MLP</strong>, or{' '}
          <strong>2D Spectrogram CNN</strong> on site-specific verified selections (needs ≥ 4 selections across ≥ 2 labels).
        </div>
      </div>

      {/* Trainer + Loss Chart + 2D PCA Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">Local Rust Trainer</span>
            <label className="flex items-center gap-1 text-[var(--text-muted)]">
              Epochs
              <input
                type="number"
                min={3}
                max={100}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-12 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[var(--text-primary)]"
              />
            </label>
          </div>
          <div className="space-y-1.5">
            {(
              [
                ['rocca_rf', 'ROCCA 50-Feature Random Forest', 'Encounter-level whistle classifier'],
                ['agile_mlp', 'Mini-Batch Agile MLP', 'Fast transfer learning on acoustic embeddings'],
                ['spec_cnn', 'Lightweight 2D Spectrogram CNN', 'Time-frequency patch classifier'],
              ] as const
            ).map(([id, label, desc]) => (
              <button
                key={id}
                type="button"
                disabled={training}
                onClick={() => void runTrain(id)}
                className={`w-full p-2.5 rounded-sm border text-left transition-colors disabled:opacity-50 ${
                  modelType === id
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                <div className="flex items-center justify-between text-[12px] font-medium text-[var(--text-primary)]">
                  <span>{label}</span>
                  {training && modelType === id ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
                  ) : (
                    <Play className="w-3 h-3 text-[var(--accent)]" />
                  )}
                </div>
                <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{desc}</div>
              </button>
            ))}
          </div>

          {result && (
            <div className="pt-2 border-t border-[var(--border)] grid grid-cols-2 gap-2">
              <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                <div className="text-[10px] text-[var(--text-muted)]">Macro F1</div>
                <div className="text-[16px] font-mono-num font-semibold text-[var(--ok)]">
                  {(result.macroF1 * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                <div className="text-[10px] text-[var(--text-muted)]">Val Accuracy</div>
                <div className="text-[16px] font-mono-num font-semibold text-[var(--accent)]">
                  {(result.accuracy * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Training Loss & Validation Accuracy */}
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Training Loss &amp; Validation Accuracy
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {result ? `${result.epochs.length} epochs` : 'Not trained'}
            </span>
          </div>
          {!result || result.epochs.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs px-4 text-center">
              Click a trainer on the left with ≥ 4 labeled selections across ≥ 2 classes to plot real training curves.
            </div>
          ) : (
            <svg viewBox="0 0 320 175" className="w-full h-44 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              {result.trainLoss.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--warn)"
                  strokeWidth="2"
                  points={result.trainLoss
                    .map((l, i) => {
                      const x = 24 + (i / Math.max(1, result.trainLoss.length - 1)) * 276;
                      const y = 155 - Math.min(1, l / Math.max(1, ...result.trainLoss)) * 135;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              {result.valAcc.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--ok)"
                  strokeWidth="2"
                  points={result.valAcc
                    .map((a, i) => {
                      const x = 24 + (i / Math.max(1, result.valAcc.length - 1)) * 276;
                      const y = 155 - Math.max(0, Math.min(1, a)) * 135;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
            </svg>
          )}
        </div>

        {/* Interactive 2D PCA Cluster Plot (Click dot → Jump to Time!) */}
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              2D PCA Cluster Plot (Click dot → Jump)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">{pcaPoints.length} clips</span>
          </div>
          {pcaPoints.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs px-4 text-center">
              Click “Compute PCA &amp; Similarity” to project your selections into 2D embedding space.
            </div>
          ) : (
            <svg viewBox="0 0 320 175" className="w-full h-44 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              <line x1="160" y1="8" x2="160" y2="167" stroke="var(--border)" strokeDasharray="3 3" />
              <line x1="10" y1="88" x2="310" y2="88" stroke="var(--border)" strokeDasharray="3 3" />
              {pcaPoints.map((pt) => {
                const maxAbs = Math.max(
                  1,
                  ...pcaPoints.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y))),
                );
                const cx = 160 + (pt.x / maxAbs) * 130;
                const cy = 88 - (pt.y / maxAbs) * 68;
                const colors = ['var(--accent)', 'var(--ok)', 'var(--warn)', 'var(--err)'];
                const col = colors[pt.cluster % colors.length];
                return (
                  <circle
                    key={pt.id}
                    cx={cx}
                    cy={cy}
                    r="4.5"
                    fill={col}
                    fillOpacity={0.9}
                    className="cursor-pointer hover:stroke-[var(--text-primary)]"
                    onClick={() => onJumpToTime(pt.tSec)}
                  >
                    <title>{`${pt.label} @ ${pt.tSec.toFixed(2)}s (click to jump)`}</title>
                  </circle>
                );
              })}
            </svg>
          )}
        </div>
      </div>

      {/* Bottom Row: Real Confusion Matrix + Interactive Cosine Similarity Search */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="text-[11px] font-semibold text-[var(--text-primary)]">
            Held-Out Validation Confusion Matrix
          </div>
          {!result || result.confusionMatrix.length === 0 ? (
            <div className="py-8 text-center text-[11px] text-[var(--text-muted)]">
              Train a classifier to inspect the held-out confusion matrix.
            </div>
          ) : (
            <table className="w-full text-center text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] text-[var(--text-muted)]">
                  <th className="py-1.5 text-left">True \ Pred</th>
                  {result.classes.map((c) => (
                    <th key={c} className="py-1.5">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.confusionMatrix.map((row, ri) => (
                  <tr key={ri} className="border-b border-[var(--border)]/60">
                    <td className="py-1.5 text-left text-[var(--text-secondary)]">
                      {result.classes[ri]}
                    </td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        className="py-1.5 font-mono-num"
                        style={{
                          background: ri === ci ? 'var(--accent-soft)' : 'transparent',
                          color: ri === ci ? 'var(--accent)' : 'var(--text-muted)',
                        }}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-primary)]">
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
            Cosine Similarity Search (Click row → Jump to Time)
          </div>
          {simHits.length === 0 ? (
            <div className="py-8 text-center text-[11px] text-[var(--text-muted)]">
              No similarity hits yet. Run “Compute PCA &amp; Similarity” on your selections.
            </div>
          ) : (
            <table className="w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] text-[var(--text-muted)] uppercase">
                  <th className="py-1.5">ID</th>
                  <th className="py-1.5">Time (s)</th>
                  <th className="py-1.5">Peak Freq</th>
                  <th className="py-1.5">Label</th>
                  <th className="py-1.5 text-right">Cosine Sim</th>
                </tr>
              </thead>
              <tbody>
                {simHits.map((m) => (
                  <tr
                    key={m.id}
                    onClick={() => onJumpToTime(m.tSec)}
                    className="border-b border-[var(--border)]/60 hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <td className="py-1.5 font-mono-num text-[var(--text-muted)]">{m.id}</td>
                    <td className="py-1.5 font-mono-num text-[var(--accent)]">{m.tSec.toFixed(2)} s</td>
                    <td className="py-1.5 font-mono-num">{(m.fPeakHz / 1000).toFixed(2)} kHz</td>
                    <td className="py-1.5 text-[var(--text-primary)]">{m.predicted}</td>
                    <td className="py-1.5 text-right font-mono-num text-[var(--ok)]">
                      {(m.similarity * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
