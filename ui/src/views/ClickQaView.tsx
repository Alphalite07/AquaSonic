import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Check,
  Compass,
  Filter,
  Loader2,
  Play,
  Ruler,
  Tag,
  Trash2,
  Undo2,
  X,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AudioSummary,
  BearingTrackPoint,
  ClickQaItem,
  DspParams,
  Localization2DInfo,
  SelectionRow,
  SpermIpiInfo,
} from '../types/soniclet';

interface ClickQaViewProps {
  summary: AudioSummary | null;
  channel: number;
  params: DspParams;
  shrimpVetoEnabled: boolean;
  onToggleShrimpVeto: (v: boolean) => void;
  onPlayRange: (startSec: number, endSec: number) => void;
  onPushSelections: (rows: SelectionRow[]) => void;
  onLog?: (msg: string) => void;
}

export const ClickQaView: React.FC<ClickQaViewProps> = ({
  summary,
  channel,
  params,
  shrimpVetoEnabled,
  onToggleShrimpVeto,
  onPlayRange,
  onPushSelections,
  onLog,
}) => {
  const [preset, setPreset] = useState<'click_classifier' | 'beaked' | 'nbhf' | 'click_template'>('click_classifier');
  const [clicks, setClicks] = useState<ClickQaItem[]>([]);
  const [undoClicks, setUndoClicks] = useState<ClickQaItem[][]>([]);
  const [freqsKhz, setFreqsKhz] = useState<number[]>([]);
  const [vetoedShrimp, setVetoedShrimp] = useState(0);
  const [spermIpi, setSpermIpi] = useState<SpermIpiInfo | null>(null);
  const [bearings, setBearings] = useState<BearingTrackPoint[]>([]);
  const [loc2d, setLoc2d] = useState<Localization2DInfo | null>(null);
  const [selectedClickId, setSelectedClickId] = useState<string | null>(null);
  const [bulkIds, setBulkIds] = useState<Set<string>>(new Set());
  const [relabelText, setRelabelText] = useState('');
  const [loading, setLoading] = useState(false);

  const runAnalysis = useCallback(async () => {
    if (!summary) return;
    setLoading(true);
    try {
      // Bounded 15 s window & sequential execution to keep O(1) RAM & avoid concurrent spikes
      const span = Math.min(summary.durationSec, 15.0);
      const nyq = summary.sampleRateHz * 0.5;
      const band =
        preset === 'nbhf'
          ? { lowHz: 100_000, highHz: Math.min(nyq * 0.98, 160_000) }
          : preset === 'beaked'
            ? { lowHz: 20_000, highHz: Math.min(nyq * 0.98, 60_000) }
            : { lowHz: Math.min(nyq * 0.25, 10_000), highHz: Math.min(nyq * 0.98, 90_000) };
      const clkRes = await sonicBackend.runDetectorsAsync(preset, channel, 0, span, params, 5.0, band);
      setClicks(clkRes.clicks);
      setUndoClicks([]);
      setBulkIds(new Set());
      setSelectedClickId(clkRes.clicks[0]?.id ?? null);
      setFreqsKhz(clkRes.clickFreqsKhz);
      setVetoedShrimp(clkRes.vetoedShrimpCount);
      onLog?.(clkRes.summary);

      const ipiRes = await sonicBackend.runDetectorsAsync('sperm_ipi', channel, 0, span, params, 5.0, {
        lowHz: Math.min(nyq * 0.2, 2000),
        highHz: Math.min(nyq * 0.95, 16_000),
      });
      setSpermIpi(ipiRes.spermIpi);

      if (summary.channels >= 2) {
        const brgRes = await sonicBackend.runDetectorsAsync('bearing', channel, 0, span, params, 5.0);
        setBearings(brgRes.bearings);
        setLoc2d(brgRes.localization2d);
      } else {
        setBearings([]);
        setLoc2d(null);
      }
    } catch (err) {
      onLog?.(`Click QA analysis failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  }, [summary, preset, channel, params, onLog]);

  useEffect(() => {
    if (summary) {
      void runAnalysis();
    } else {
      setClicks([]);
      setSpermIpi(null);
      setBearings([]);
      setLoc2d(null);
      setVetoedShrimp(0);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [summary?.id, preset, shrimpVetoEnabled, channel]);

  const mutateClicks = (next: ClickQaItem[]) => {
    setUndoClicks((u) => [...u.slice(-19), clicks]);
    setClicks(next);
  };

  const handleUndoBulk = () => {
    if (undoClicks.length === 0) return;
    const prev = undoClicks[undoClicks.length - 1];
    setUndoClicks((u) => u.slice(0, -1));
    setClicks(prev);
  };

  const applyBulkStatus = (status: 'accepted' | 'rejected') => {
    if (bulkIds.size === 0) return;
    mutateClicks(clicks.map((c) => (bulkIds.has(c.id) ? { ...c, status } : c)));
  };

  const applyBulkDelete = () => {
    if (bulkIds.size === 0) return;
    mutateClicks(clicks.filter((c) => !bulkIds.has(c.id)));
    setBulkIds(new Set());
  };

  const applyBulkRelabel = () => {
    if (bulkIds.size === 0 || !relabelText.trim()) return;
    mutateClicks(clicks.map((c) => (bulkIds.has(c.id) ? { ...c, speciesClass: relabelText.trim() } : c)));
    setRelabelText('');
  };

  const activeClick = clicks.find((c) => c.id === selectedClickId) ?? clicks[0] ?? null;

  const meanSpectrumDb = useMemo(() => {
    if (clicks.length === 0 || freqsKhz.length === 0) return [];
    const n = freqsKhz.length;
    const acc = new Array<number>(n).fill(0);
    let cnt = 0;
    for (const c of clicks) {
      if (c.spectrumDb.length === n) {
        for (let i = 0; i < n; i++) acc[i] += c.spectrumDb[i];
        cnt++;
      }
    }
    return cnt > 0 ? acc.map((v) => v / cnt) : [];
  }, [clicks, freqsKhz]);

  const iciStats = useMemo(() => {
    const icis: number[] = [];
    for (let i = 1; i < clicks.length; i++) {
      const dtMs = (clicks[i].peakTimeSec - clicks[i - 1].peakTimeSec) * 1000;
      if (dtMs > 1 && dtMs < 500) icis.push(dtMs);
    }
    icis.sort((a, b) => a - b);
    const median = icis.length > 0 ? icis[Math.floor(icis.length / 2)] : 0;
    const bins = [10, 25, 50, 75, 100, 150, 200, 300, 500];
    const counts = bins.map(() => 0);
    for (const v of icis) {
      const idx = bins.findIndex((b) => v <= b);
      if (idx >= 0) counts[idx]++;
    }
    return { median, bins, counts };
  }, [clicks]);

  const meanPeakKhz = useMemo(() => {
    if (clicks.length === 0) return 0;
    return clicks.reduce((s, c) => s + c.peakFreqKhz, 0) / clicks.length;
  }, [clicks]);

  if (!summary) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-2">
        <Activity className="w-9 h-9 text-[var(--accent)] opacity-80" />
        <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
          Load an Audio Recording for Click &amp; DetEdit QA
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a recording or demo clip to run real Rust SPICE click detection, PAMGuard Click
          Classification, Sperm Whale Cepstral IPI, and Stereo TDOA Bearing Localization.
        </p>
      </div>
    );
  }

  const maxIciCnt = Math.max(...iciStats.counts, 1);
  const nyqKhz = summary.sampleRateHz / 2000;
  const specMin = meanSpectrumDb.length > 0 ? Math.min(...meanSpectrumDb) - 4 : -100;
  const specMax = meanSpectrumDb.length > 0 ? Math.max(...meanSpectrumDb) + 4 : 0;

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Click QA (DetEdit / LabelVis), Sperm Whale IPI &amp; Array Localization
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            Real Rust SPICE / PAMGuard click spectra (MSP), aligned waveform stack (MSN), ICI
            histogram, and GCC-PHAT bearings for <strong className="text-[var(--text-primary)]">{summary.name}</strong>.
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <select
            value={preset}
            onChange={(e) => setPreset(e.target.value as typeof preset)}
            className="bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="click_classifier">Delphinid Classifier</option>
            <option value="beaked">Beaked Whale Sweep</option>
            <option value="nbhf">NBHF Porpoise / Kogia</option>
            <option value="click_template">Matched-Template Click</option>
          </select>
          <button
            type="button"
            onClick={() => onToggleShrimpVeto(!shrimpVetoEnabled)}
            className={`px-2.5 py-1.5 rounded-sm border text-[11px] font-medium flex items-center gap-1.5 ${
              shrimpVetoEnabled
                ? 'border-[var(--ok)] bg-[var(--ok-soft)] text-[var(--ok)]'
                : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
            }`}
          >
            <Filter className="w-3.5 h-3.5" />
            Shrimp Veto: {shrimpVetoEnabled ? 'ON' : 'OFF'}
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => void runAnalysis()}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            Run Click QA
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          ['Detected Clicks', String(clicks.length), 'SPICE Teager-Kaiser'],
          ['Accepted', String(clicks.filter((c) => c.status === 'accepted').length), 'DetEdit QA'],
          ['Vetoed Shrimp', String(vetoedShrimp), shrimpVetoEnabled ? 'Alpheidae masked' : 'Veto off'],
          ['Mean Peak Freq', `${meanPeakKhz.toFixed(1)} kHz`, `0–${nyqKhz.toFixed(0)} kHz`],
          ['Median ICI', `${iciStats.median.toFixed(1)} ms`, 'Inter-click interval'],
        ].map(([k, v, sub]) => (
          <div key={k} className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--border)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">{k}</div>
            <div className="text-[17px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
              {v}
            </div>
            <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{sub}</div>
          </div>
        ))}
      </div>

      {/* Bulk DetEdit Toolbar */}
      <div className="p-2.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setBulkIds(new Set(clicks.map((c) => c.id)))}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)]"
          >
            Select All ({clicks.length})
          </button>
          <button
            type="button"
            onClick={() => setBulkIds(new Set())}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]"
          >
            Clear Selection
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={() => applyBulkStatus('accepted')}
            className="px-2 py-1 rounded-sm border border-[var(--ok)]/40 bg-[var(--ok-soft)] text-[var(--ok)] disabled:opacity-40 flex items-center gap-1"
          >
            <Check className="w-3 h-3" /> Confirm ({bulkIds.size})
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={() => applyBulkStatus('rejected')}
            className="px-2 py-1 rounded-sm border border-[var(--err)]/40 bg-[var(--err-soft)] text-[var(--err)] disabled:opacity-40 flex items-center gap-1"
          >
            <X className="w-3 h-3" /> Reject
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={applyBulkDelete}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] disabled:opacity-40 flex items-center gap-1"
          >
            <Trash2 className="w-3 h-3" /> Delete
          </button>
          <div className="flex items-center gap-1">
            <input
              value={relabelText}
              onChange={(e) => setRelabelText(e.target.value)}
              placeholder="Relabel selected..."
              className="w-32 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px]"
            />
            <button
              type="button"
              disabled={bulkIds.size === 0 || !relabelText.trim()}
              onClick={applyBulkRelabel}
              className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 flex items-center gap-1"
            >
              <Tag className="w-3 h-3" /> Apply
            </button>
          </div>
          <button
            type="button"
            disabled={undoClicks.length === 0}
            onClick={handleUndoBulk}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] disabled:opacity-40 flex items-center gap-1"
          >
            <Undo2 className="w-3 h-3" /> Undo
          </button>
        </div>

        <button
          type="button"
          disabled={clicks.length === 0}
          onClick={() => {
            const retained = clicks.filter((c) => c.status !== 'rejected');
            onPushSelections(
              retained.map((c) => ({
                id: `cqa-${Date.now()}-${c.index}`,
                beginTimeSec: Number(Math.max(0, c.peakTimeSec - 0.005).toFixed(3)),
                endTimeSec: Number((c.peakTimeSec + 0.005).toFixed(3)),
                lowFreqHz: Math.round(Math.max(100, c.peakFreqKhz * 1000 - 2000)),
                highFreqHz: Math.round(Math.min(summary.sampleRateHz / 2, c.peakFreqKhz * 1000 + 2000)),
                peakFreqHz: Math.round(c.peakFreqKhz * 1000),
                deltaTimeMs: 10,
                deltaFreqHz: 4000,
                snrDb: c.snrDb,
                label: 'DetEdit',
                species: c.speciesClass,
                status: c.status,
                confidence: 0.9,
                source: 'detector',
                channel,
              })),
            );
            onLog?.(`Pushed ${retained.length} DetEdit clicks to Selection Table`);
          }}
          className="px-2.5 py-1 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] font-medium disabled:opacity-40"
        >
          Push Retained to Selection Table
        </button>
      </div>

      {/* DetEdit 4-Panel Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Interactive Concatenated Click Spectra */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              1 · Concatenated Click Spectra (Click column to inspect)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">{clicks.length} clicks</span>
          </div>
          {clicks.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              No clicks detected in current window.
            </div>
          ) : (
            <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              {clicks.slice(0, 45).map((clk, ci) => {
                const colW = 360 / Math.max(1, Math.min(45, clicks.length));
                const isSel = clk.id === activeClick?.id;
                return (
                  <g
                    key={clk.id}
                    className="cursor-pointer"
                    onClick={() => setSelectedClickId(clk.id)}
                  >
                    {clk.spectrumDb.map((db, ri) => {
                      const norm = Math.max(0, Math.min(1, (db - specMin) / Math.max(1, specMax - specMin)));
                      const cellH = 140 / Math.max(1, clk.spectrumDb.length);
                      return (
                        <rect
                          key={ri}
                          x={ci * colW}
                          y={140 - (ri + 1) * cellH}
                          width={colW + 0.4}
                          height={cellH + 0.5}
                          fill="var(--accent)"
                          fillOpacity={0.1 + norm * 0.85}
                        />
                      );
                    })}
                    {isSel && (
                      <rect
                        x={ci * colW}
                        y={0}
                        width={colW}
                        height={140}
                        fill="none"
                        stroke="var(--warn)"
                        strokeWidth={1.5}
                      />
                    )}
                  </g>
                );
              })}
            </svg>
          )}
        </div>

        {/* 2. Individual Click & Mean Spectral Profile (MSP) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              2 · Mean (MSP) &amp; Selected Click Spectrum
            </span>
            {activeClick && (
              <button
                type="button"
                onClick={() =>
                  onPlayRange(
                    Math.max(0, activeClick.peakTimeSec - 0.15),
                    Math.min(summary.durationSec, activeClick.peakTimeSec + 0.15),
                  )
                }
                className="px-2 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[10px] flex items-center gap-1"
              >
                <Play className="w-2.5 h-2.5 text-[var(--accent)]" />
                Play Click #{activeClick.index + 1} ({activeClick.peakTimeSec.toFixed(3)}s)
              </button>
            )}
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            {meanSpectrumDb.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--accent)"
                strokeWidth="2"
                points={meanSpectrumDb
                  .map((db, i) => {
                    const x = 16 + (i / (meanSpectrumDb.length - 1)) * 328;
                    const y = 122 - ((db - specMin) / Math.max(1, specMax - specMin)) * 108;
                    return `${x.toFixed(1)},${Math.max(8, Math.min(126, y)).toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}
            {activeClick && activeClick.spectrumDb.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--warn)"
                strokeWidth="1.5"
                strokeDasharray="3 2"
                points={activeClick.spectrumDb
                  .map((db, i) => {
                    const x = 16 + (i / (activeClick.spectrumDb.length - 1)) * 328;
                    const y = 122 - ((db - specMin) / Math.max(1, specMax - specMin)) * 108;
                    return `${x.toFixed(1)},${Math.max(8, Math.min(126, y)).toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}
            <text x="180" y="136" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
              Frequency (0 – {nyqKhz.toFixed(1)} kHz)
            </text>
          </svg>
        </div>

        {/* 3. Individual Click Waveform (MSN) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              3 · Aligned Click Waveform (MSN)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {activeClick ? `${activeClick.speciesClass} · ${activeClick.peakFreqKhz} kHz` : '—'}
            </span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            <line x1="10" y1="70" x2="350" y2="70" stroke="var(--border)" />
            {activeClick && activeClick.waveform.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.8"
                points={activeClick.waveform
                  .map((v, i) => {
                    const x = 10 + (i / (activeClick.waveform.length - 1)) * 340;
                    const y = 70 - v * 54;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}
          </svg>
        </div>

        {/* 4. ICI Histogram */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              4 · Inter-Click Interval (ICI) Histogram
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              Median {iciStats.median.toFixed(1)} ms
            </span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            {iciStats.counts.map((cnt, i) => {
              const barW = 28;
              const x = 18 + i * 36;
              const h = (cnt / maxIciCnt) * 102;
              return (
                <g key={i}>
                  <rect x={x} y={120 - h} width={barW} height={h} rx={2} fill="var(--accent)" fillOpacity={0.85} />
                  <text x={x + barW / 2} y={133} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                    ≤{iciStats.bins[i]}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Bottom Row: Real Sperm Whale IPI Gauge + Real Bearing-Time & 2D Localizer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
            <Ruler className="w-4 h-4 text-[var(--accent)]" />
            Sperm Whale Cepstral IPI &amp; Body Length
          </div>
          {spermIpi ? (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Cepstral IPI</div>
                  <div className="text-xl font-mono-num font-semibold text-[var(--accent)]">
                    {spermIpi.ipiMs.toFixed(2)} ms
                  </div>
                </div>
                <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Est. Body Length</div>
                  <div className="text-xl font-mono-num font-semibold text-[var(--ok)]">
                    {spermIpi.bodyLengthM.toFixed(2)} m
                  </div>
                </div>
              </div>
              <p className="text-[11px] text-[var(--text-muted)] m-0">
                Growcott et al. (2011): L = 1.258 · IPI + 5.736 ({spermIpi.clickCount} multi-pulse clicks).
              </p>
            </>
          ) : (
            <div className="p-4 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-muted)]">
              No multi-pulse sperm whale click trains detected in this recording window.
            </div>
          )}
        </div>

        <div className="lg:col-span-7 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
              <Compass className="w-4 h-4 text-[var(--accent)]" />
              Bearing-Time Display (GCC-PHAT)
            </span>
            <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
              {loc2d ? `2D Pos (${loc2d.xM.toFixed(1)}m, ${loc2d.yM.toFixed(1)}m)` : `${summary.channels}ch · ${bearings.length} fixes`}
            </span>
          </div>
          {bearings.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              {summary.channels < 2
                ? 'Load a stereo or multi-channel recording (e.g. Demo #2) to compute GCC-PHAT bearings.'
                : 'No high-correlation stereo bearing fixes in this window.'}
            </div>
          ) : (
            <svg viewBox="0 0 460 150" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              {[30, 60, 90, 120, 150].map((deg) => {
                const y = 135 - (deg / 180) * 120;
                return (
                  <g key={deg}>
                    <line x1="30" y1={y} x2="448" y2={y} stroke="var(--border)" strokeDasharray="3 3" />
                    <text x="6" y={y + 3} fill="var(--text-muted)" fontSize="8">
                      {deg}°
                    </text>
                  </g>
                );
              })}
              {bearings.map((b, i) => {
                const x = 34 + (b.timeSec / Math.max(0.1, summary.durationSec)) * 408;
                const y = 135 - (b.bearingDeg / 180) * 120;
                return (
                  <circle
                    key={i}
                    cx={Math.max(34, Math.min(444, x))}
                    cy={Math.max(12, Math.min(138, y))}
                    r={3 + Math.min(2, b.confidence * 2)}
                    fill="var(--accent)"
                    fillOpacity={0.85}
                  />
                );
              })}
            </svg>
          )}
        </div>
      </div>
    </div>
  );
};
