import React, { useMemo } from 'react';
import { Download } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type { CalibrationState } from '../types/soniclet';

export const SoundscapeView: React.FC<{ calibration: CalibrationState }> = ({ calibration }) => {
  const sc = useMemo(() => sonicBackend.computeSoundscape(calibration), [calibration]);

  const minDb = Math.min(...sc.l95) - 4;
  const maxDb = Math.max(...sc.l05) + 4;
  const mapY = (db: number) => 176 - ((db - minDb) / Math.max(1, maxDb - minDb)) * 156;
  const mapX = (i: number, len: number) => 36 + (i / Math.max(1, len - 1)) * 410;

  const polylinePts = (arr: number[]) =>
    arr.map((v, i) => `${mapX(i, arr.length).toFixed(1)},${mapY(v).toFixed(1)}`).join(' ');

  const exportHmsCsv = () => {
    const header = 'Band_Hz,Median_PSD_dB\n';
    const rows = sc.hmsBandsHz.map((f, i) => `${f},${sc.hmsMedianDb[i]}`).join('\n');
    sonicBackend.downloadTextFile('soniclet_hybrid_millidecade.csv', header + rows, 'text/csv');
  };

  const maxDiel = Math.max(...sc.dielCounts, 1);

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Soundscape Ecology, Hybrid Millidecades &amp; 24-Hour Diel Activity
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            ISO 18405 empirical exceedance percentiles (L5–L95), Martin et al. (2021) Hybrid
            Millidecade Spectra, and scikit-maad ecoacoustic indices.
          </p>
        </div>
        <button
          type="button"
          onClick={exportHmsCsv}
          className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
        >
          <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
          Export HMS CSV
        </button>
      </div>

      {/* Ecoacoustic & Fin Whale KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          ['20 Hz Fin Index', `+${sc.finWhale20HzIndexDb.toFixed(1)} dB`, '15–30 Hz excess (Širović)'],
          ['ACI', sc.aci.toFixed(1), 'Acoustic Complexity'],
          ['ADI', sc.adi.toFixed(2), 'Acoustic Diversity'],
          ['BI', sc.bi.toFixed(1), 'Bioacoustic Index'],
          ['NDSI', sc.ndsi.toFixed(2), 'Biophony vs Anthrophony'],
        ].map(([k, v, sub]) => (
          <div key={k} className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--border)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">{k}</div>
            <div className="text-[17px] font-mono-num font-semibold text-[var(--accent)] mt-0.5">
              {v}
            </div>
            <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{sub}</div>
          </div>
        ))}
      </div>

      {/* Main Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* L5-L95 Empirical Percentiles */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Empirical Spectral Percentiles (L5, L25, L50, L75, L95)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {calibration.enabled ? 'dB re 1 μPa²/Hz' : 'dBFS/Hz'}
            </span>
          </div>
          <svg viewBox="0 0 460 195" className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
            <polyline fill="none" stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3" points={polylinePts(sc.l95)} />
            <polyline fill="none" stroke="#64748B" strokeWidth="1.2" points={polylinePts(sc.l75)} />
            <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" points={polylinePts(sc.l50)} />
            <polyline fill="none" stroke="#34D399" strokeWidth="1.2" points={polylinePts(sc.l25)} />
            <polyline fill="none" stroke="#FBBF24" strokeWidth="1.2" strokeDasharray="4 2" points={polylinePts(sc.l05)} />
            <text x="240" y="190" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
              Log Frequency (10 Hz – 24 kHz)
            </text>
          </svg>
          <div className="flex flex-wrap gap-3 text-[10px] font-mono-num text-[var(--text-muted)]">
            <span style={{ color: '#FBBF24' }}>--- L05 (Loudest 5%)</span>
            <span style={{ color: '#34D399' }}>— L25</span>
            <span style={{ color: 'var(--accent)' }}>— L50 (Median)</span>
            <span style={{ color: '#64748B' }}>— L75</span>
            <span style={{ color: '#94A3B8' }}>--- L95 (Noise Floor)</span>
          </div>
        </div>

        {/* Hybrid Millidecade Spectra */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Hybrid Millidecade Spectra (HMS · Martin et al. 2021)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {sc.hmsBandsHz.length} decidecade bands
            </span>
          </div>
          <svg viewBox="0 0 460 195" className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
            {sc.hmsMedianDb.map((db, i) => {
              const barW = Math.max(8, 400 / sc.hmsMedianDb.length - 4);
              const x = 30 + (i / sc.hmsMedianDb.length) * 412;
              const y = mapY(db);
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={Math.max(2, 176 - y)}
                    fill="var(--accent)"
                    fillOpacity={0.78}
                    rx={1.5}
                  />
                  {i % 2 === 0 && (
                    <text x={x + barW / 2} y={190} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                      {sc.hmsBandsHz[i] >= 1000
                        ? `${sc.hmsBandsHz[i] / 1000}k`
                        : sc.hmsBandsHz[i]}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* 24-Hour Diel Activity Chart */}
      <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-[var(--text-primary)]">
            24-Hour Diel Vocalization Activity &amp; Dawn/Dusk Chorus Pattern
          </span>
          <span className="font-mono-num text-[var(--text-muted)]">UTC 00:00 – 23:00</span>
        </div>
        <svg viewBox="0 0 720 150" className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
          {/* Night shading (0-5h, 19-23h) */}
          <rect x="20" y="8" width="145" height="118" fill="rgba(56,189,248,0.06)" />
          <rect x="550" y="8" width="150" height="118" fill="rgba(56,189,248,0.06)" />
          {sc.dielCounts.map((cnt, h) => {
            const x = 24 + h * 28.5;
            const barH = (cnt / maxDiel) * 106;
            return (
              <g key={h}>
                <rect
                  x={x}
                  y={124 - barH}
                  width={20}
                  height={barH}
                  rx={2}
                  fill={h === 6 || h === 19 ? 'var(--ok)' : 'var(--accent)'}
                  fillOpacity={0.85}
                />
                <text x={x + 10} y={140} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                  {String(h).padStart(2, '0')}h
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
};
