import React, { useMemo, useState } from 'react';
import { Compass, Filter, Ruler } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';

interface ClickQaViewProps {
  shrimpVetoEnabled: boolean;
  onToggleShrimpVeto: (v: boolean) => void;
}

export const ClickQaView: React.FC<ClickQaViewProps> = ({
  shrimpVetoEnabled,
  onToggleShrimpVeto,
}) => {
  const [selectedClickClass, setSelectedClickClass] = useState<'all' | 'cetacean' | 'shrimp'>('all');
  const qa = useMemo(() => sonicBackend.computeClickQa(shrimpVetoEnabled), [shrimpVetoEnabled]);

  const maxIci = Math.max(...qa.iciHistogramCounts, 1);

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Click QA (DetEdit / LabelVis), Sperm Whale IPI &amp; Array Localization
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            Concatenated click spectra, mean spectral profile (MSP), aligned waveform stack, ICI
            histogram, and GCC-PHAT bearing tracks.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onToggleShrimpVeto(!shrimpVetoEnabled)}
            className={`px-2.5 py-1.5 rounded-sm border text-[11px] font-medium flex items-center gap-1.5 ${
              shrimpVetoEnabled
                ? 'border-[var(--ok)] bg-[var(--ok)]/15 text-[var(--ok)]'
                : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
            }`}
          >
            <Filter className="w-3.5 h-3.5" />
            Snapping-Shrimp Veto: {shrimpVetoEnabled ? 'ON' : 'OFF'}
          </button>
          <select
            value={selectedClickClass}
            onChange={(e) => setSelectedClickClass(e.target.value as 'all' | 'cetacean' | 'shrimp')}
            className="bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="all">All Detections ({qa.totalClicks})</option>
            <option value="cetacean">Retained Cetacean ({qa.retainedCetacean})</option>
            <option value="shrimp">Vetoed Shrimp ({qa.vetoedShrimp})</option>
          </select>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          ['Total Impulses', String(qa.totalClicks), 'SPICE Teager-Kaiser'],
          ['Retained Cetacean', String(qa.retainedCetacean), 'Passed Veto Gate'],
          ['Vetoed Shrimp', String(qa.vetoedShrimp), shrimpVetoEnabled ? 'Alpheidae suppressed' : 'Veto disabled'],
          ['Mean Peak Freq', `${qa.meanPeakFreqKhz.toFixed(1)} kHz`, 'MSP 3 dB peak'],
          ['Median ICI', `${qa.medianIciMs.toFixed(1)} ms`, 'Regular click train'],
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

      {/* DetEdit 4-Panel Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Concatenated Click Spectra */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              1 · Concatenated Click Spectra (DetEdit)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">36 aligned clicks</span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            {qa.concatSpectra.map((col, ci) =>
              col.map((val, ri) => (
                <rect
                  key={`${ci}-${ri}`}
                  x={ci * 10}
                  y={140 - (ri + 1) * (140 / col.length)}
                  width={10}
                  height={140 / col.length + 0.5}
                  fill={`rgba(56, 189, 248, ${(val * 0.92 + 0.05).toFixed(2)})`}
                />
              )),
            )}
          </svg>
        </div>

        {/* 2. Mean Spectral Profile (MSP) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              2 · Mean Spectral Profile (MSP)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">Peak {qa.meanPeakFreqKhz} kHz</span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            <polyline
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2"
              points={qa.meanSpectrumDb
                .map((db, i) => {
                  const x = 16 + (i / (qa.meanSpectrumDb.length - 1)) * 328;
                  const y = 126 - ((db + 75) / 60) * 112;
                  return `${x.toFixed(1)},${Math.max(8, Math.min(130, y)).toFixed(1)}`;
                })
                .join(' ')}
            />
            <text x="180" y="136" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
              Frequency (1 – 24 kHz)
            </text>
          </svg>
        </div>

        {/* 3. Aligned Waveform Stack */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              3 · Aligned Click Waveform Stack
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">±0.5 ms window</span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            {qa.waveformStack.map((wave, rIdx) => {
              const baseY = 14 + rIdx * 16;
              return (
                <polyline
                  key={rIdx}
                  fill="none"
                  stroke="var(--accent)"
                  strokeOpacity={0.35 + (rIdx / qa.waveformStack.length) * 0.65}
                  strokeWidth="1.2"
                  points={wave
                    .map((v, i) => {
                      const x = 10 + (i / (wave.length - 1)) * 340;
                      const y = baseY - v * 9;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              );
            })}
          </svg>
        </div>

        {/* 4. ICI Histogram */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              4 · Inter-Click Interval (ICI) Histogram
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">Median {qa.medianIciMs} ms</span>
          </div>
          <svg viewBox="0 0 360 140" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
            {qa.iciHistogramCounts.map((cnt, i) => {
              const barW = 22;
              const x = 18 + i * 27;
              const h = (cnt / maxIci) * 102;
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={120 - h}
                    width={barW}
                    height={h}
                    rx={2}
                    fill="var(--accent)"
                    fillOpacity={0.85}
                  />
                  <text x={x + barW / 2} y={133} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                    {qa.iciHistogramBinsMs[i]}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Bottom Row: Sperm Whale Cepstral IPI Gauge + Bearing-Time & 2D Array Localizer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
            <Ruler className="w-4 h-4 text-[var(--accent)]" />
            Sperm Whale Cepstral IPI &amp; Body Length Gauge
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
              <div className="text-[10px] text-[var(--text-muted)]">Cepstral IPI</div>
              <div className="text-xl font-mono-num font-semibold text-[var(--accent)]">
                {qa.spermIpiMs.toFixed(2)} ms
              </div>
            </div>
            <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
              <div className="text-[10px] text-[var(--text-muted)]">Est. Body Length</div>
              <div className="text-xl font-mono-num font-semibold text-[var(--ok)]">
                {qa.spermBodyLengthM.toFixed(2)} m
              </div>
            </div>
          </div>
          {/* Linear Gauge Bar (7m - 18m) */}
          <div className="space-y-1">
            <div className="h-2.5 w-full rounded-full bg-[var(--bg-elevated)] border border-[var(--border)] overflow-hidden">
              <div
                className="h-full bg-[var(--accent)]"
                style={{ width: `${Math.min(100, ((qa.spermBodyLengthM - 7) / 11) * 100)}%` }}
              />
            </div>
            <div className="flex justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
              <span>7 m (Juvenile)</span>
              <span>11.8 m (Adult)</span>
              <span>18 m (Large Bull)</span>
            </div>
          </div>
          <p className="text-[11px] text-[var(--text-muted)] m-0">
            Growcott et al. (2011) regression: L = 1.258 · IPI + 5.736 (confidence{' '}
            {(qa.spermConfidence * 100).toFixed(0)}%).
          </p>
        </div>

        <div className="lg:col-span-7 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
              <Compass className="w-4 h-4 text-[var(--accent)]" />
              Bearing-Time Display &amp; 2D Array Localizer (GCC-PHAT)
            </span>
            <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
              0°–180° · 0.18° RMSE
            </span>
          </div>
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
            {qa.bearings
              .filter((b) =>
                selectedClickClass === 'all'
                  ? true
                  : selectedClickClass === 'cetacean'
                    ? b.clickClass === 'Cetacean Click'
                    : b.clickClass !== 'Cetacean Click',
              )
              .map((b, i) => {
                const x = 34 + (b.tSec / 8.0) * 408;
                const y = 135 - (b.bearingDeg / 180) * 120;
                const isShrimp = b.clickClass !== 'Cetacean Click';
                return (
                  <circle
                    key={i}
                    cx={x}
                    cy={y}
                    r={2.5 + b.amplitude * 2.5}
                    fill={isShrimp ? 'var(--warn)' : 'var(--accent)'}
                    fillOpacity={0.85}
                  />
                );
              })}
          </svg>
        </div>
      </div>
    </div>
  );
};
