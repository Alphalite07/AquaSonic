import React, { useEffect, useState } from 'react';
import { Download, Loader2, Waves } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AudioSummary,
  CalibrationState,
  SelectionRow,
  SoundscapeResult,
} from '../types/soniclet';

interface SoundscapeViewProps {
  calibration: CalibrationState;
  summary?: AudioSummary | null;
  channel?: number;
  selections?: SelectionRow[];
  welchMode?: 'mean' | 'median';
  onChangeWelchMode?: (mode: 'mean' | 'median') => void;
}

export const SoundscapeView: React.FC<SoundscapeViewProps> = ({
  calibration,
  summary = null,
  channel = 0,
  selections = [],
  welchMode = 'mean',
  onChangeWelchMode,
}) => {
  const [sc, setSc] = useState<SoundscapeResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  useEffect(() => {
    if (!summary) {
      setSc(null);
      setErrorMsg(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);
    void sonicBackend
      .computeSoundscapeAsync(channel, welchMode, selections)
      .then((res) => {
        if (!cancelled) {
          setSc(res);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
    // Decouple heavy LTSA/Welch/Ecoacoustic recomputation from every selection edit
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [calibration, summary?.id, channel, welchMode, retryTick]);

  // Update 24h diel counts locally whenever selections change without re-running Rust LTSA
  const liveDielCounts = React.useMemo(() => {
    const counts = Array.from({ length: 24 }, () => 0);
    if (selections.length > 0) {
      const baseHour = summary?.startUtc ? new Date(summary.startUtc).getUTCHours() : 0;
      for (const s of selections) {
        const h = Math.floor((baseHour + s.beginTimeSec / 3600) % 24);
        counts[((h % 24) + 24) % 24]++;
      }
      return counts;
    }
    return sc?.dielCounts ?? counts;
  }, [selections, summary?.startUtc, sc?.dielCounts]);

  if (!summary) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-2">
        <Waves className="w-9 h-9 text-[var(--accent)] opacity-80" />
        <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
          Load an Audio Recording for Soundscape &amp; Diel Ecology
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a recording or demo clip to compute real ISO 18405 L5–L95 exceedance percentiles,
          Martin et al. (2021) Hybrid Millidecade Spectra, ACI/ADI/BI/NDSI, and Reef Snap-Rate Ecology.
        </p>
      </div>
    );
  }

  if (errorMsg && !sc) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3">
        <div className="text-[13px] font-semibold text-[var(--err)]">
          Soundscape computation failed
        </div>
        <div className="text-[11.5px] font-mono-num text-[var(--text-secondary)] max-w-md bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-3 py-2">
          {errorMsg}
        </div>
        <button
          type="button"
          onClick={() => setRetryTick((t) => t + 1)}
          className="px-3 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11.5px] font-semibold"
        >
          Retry Soundscape Analysis
        </button>
      </div>
    );
  }

  if (!sc) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-[var(--bg-app)] text-[12px] text-[var(--text-muted)] gap-2">
        <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)]" />
        Computing soundscape percentiles &amp; Hybrid Millidecades in Rust…
      </div>
    );
  }

  const allY = [...sc.l95, ...sc.l05, ...sc.hmsMedianDb].filter(Number.isFinite);
  const minDb = allY.length > 0 ? Math.min(...allY) - 4 : -100;
  const maxDb = allY.length > 0 ? Math.max(...allY) + 4 : 0;
  const mapY = (db: number) => 176 - ((db - minDb) / Math.max(1, maxDb - minDb)) * 156;
  const mapX = (i: number, len: number) => 42 + (i / Math.max(1, len - 1)) * 404;

  const polylinePts = (arr: number[]) =>
    arr.map((v, i) => `${mapX(i, arr.length).toFixed(1)},${mapY(v).toFixed(1)}`).join(' ');

  const exportHmsCsv = () => {
    const header = 'Band_Hz,Median_PSD_dB\n';
    const rows = sc.hmsBandsHz.map((f, i) => `${f},${sc.hmsMedianDb[i]}`).join('\n');
    sonicBackend.downloadTextFile('soniclet_hybrid_millidecade.csv', header + rows, 'text/csv');
  };

  const exportReefCsv = () => {
    const eco = sc.reefEcology;
    if (!eco) return;
    const lines = [
      `# Soniclet Reef Snap-Rate & Diel Ecology (Lillis et al. 2017 / Everest et al. 1948)`,
      `# mean_snaps_per_min,${eco.meanSnapsPerMin.toFixed(2)}`,
      `# reef_spl_2_20khz_db,${eco.reefSpl2To20kHzDb.toFixed(2)}`,
      `# excess_kurtosis_2_20khz,${eco.excessKurtosis2To20kHz.toFixed(3)}`,
      `# day_night_shift_db,${eco.dayNightShiftDb.toFixed(2)}`,
      `# crepuscular_index,${eco.crepuscularIndex.toFixed(3)}`,
      'timestamp_sec,snaps_per_min',
      ...eco.timestampsSec.map(
        (t, i) => `${t.toFixed(3)},${(eco.snapsPerMinSeries[i] ?? 0).toFixed(2)}`,
      ),
    ];
    sonicBackend.downloadTextFile('soniclet_reef_snap_ecology.csv', lines.join('\n'), 'text/csv');
  };

  const maxDiel = Math.max(...liveDielCounts, 1);
  const eco = sc.reefEcology;

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Soundscape Ecology, Hybrid Millidecades &amp; 24-Hour Diel Activity
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            ISO 18405 empirical exceedance percentiles (L05, L10, L50, L90, L95), Martin et al.
            (2021) HMS, and real ecoacoustic indices for <strong className="text-[var(--text-primary)]">{summary.name}</strong>.
            {loading && <span className="ml-2 text-[var(--accent)]">Updating…</span>}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {onChangeWelchMode && (
            <div className="flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px]">
              <button
                type="button"
                onClick={() => onChangeWelchMode('mean')}
                className={`px-2 py-1 rounded-xs transition-colors ${
                  welchMode === 'mean'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                ISO Mean
              </button>
              <button
                type="button"
                onClick={() => onChangeWelchMode('median')}
                className={`px-2 py-1 rounded-xs transition-colors ${
                  welchMode === 'median'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                Robust Median (+1.59 dB)
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={exportHmsCsv}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            Export HMS CSV
          </button>
        </div>
      </div>

      {/* Real Ecoacoustic & Fin Whale KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          ['20 Hz Fin Index', `${sc.finWhale20HzIndexDb >= 0 ? '+' : ''}${sc.finWhale20HzIndexDb.toFixed(1)} dB`, '15–30 Hz excess (Širović)'],
          ['ACI', sc.aci.toFixed(2), 'Acoustic Complexity'],
          ['ADI', sc.adi.toFixed(2), 'Acoustic Diversity'],
          ['BI', sc.bi.toFixed(2), 'Bioacoustic Index'],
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

      {/* Reef Snap-Rate & Diel Ecology Card */}
      {eco && (
        <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Waves className="w-4 h-4 text-[var(--accent)]" />
              <div>
                <h2 className="text-[12.5px] font-semibold text-[var(--text-primary)] m-0">
                  Reef Snap-Rate &amp; Diel Ecology (Lillis et al. 2017 / Everest et al. 1948)
                </h2>
                <p className="text-[10.5px] text-[var(--text-muted)] m-0">
                  2–20 kHz Alpheidae cavitation metrics with 2–10 kHz LF anchor &amp; crepuscular
                  activity index.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={exportReefCsv}
              className="px-2.5 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
            >
              <Download className="w-3 h-3 text-[var(--accent)]" />
              Export Reef CSV
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Mean Snap Rate</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--accent)] mt-0.5">
                {eco.meanSnapsPerMin.toFixed(1)} /min
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Alpheidae snaps</div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">2–20 kHz Reef SPL</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.reefSpl2To20kHzDb.toFixed(1)} dB
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">
                {calibration.enabled ? 're 1 μPa' : 'uncalibrated'}
              </div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Excess Kurtosis (κ)</div>
              <div
                className={`text-[15px] font-mono-num font-semibold mt-0.5 ${
                  eco.excessKurtosis2To20kHz > 5 ? 'text-[var(--warn)]' : 'text-[var(--text-primary)]'
                }`}
              >
                {eco.excessKurtosis2To20kHz.toFixed(2)}
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Gaussian = 0, Reef &gt; 5</div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Day / Night Shift</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.dayNightShiftDb >= 0 ? '+' : ''}
                {eco.dayNightShiftDb.toFixed(1)} dB
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">
                {eco.dayDb !== null && eco.nightDb !== null
                  ? `D ${eco.dayDb.toFixed(0)} / N ${eco.nightDb.toFixed(0)} dB`
                  : 'Needs UTC multi-hour span'}
              </div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Crepuscular Index</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.crepuscularIndex.toFixed(2)}
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Dawn/dusk chorus ratio</div>
            </div>
          </div>
        </div>
      )}

      {/* Main Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* L05-L95 Empirical Percentiles */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Empirical Spectral Percentiles (L05, L10, L50, L90, L95)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {calibration.enabled ? 'dB re 1 μPa²/Hz' : 'dBFS/Hz'}
            </span>
          </div>
          <svg
            viewBox="0 0 460 195"
            className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
          >
            {[0, 0.5, 1].map((frac) => {
              const db = maxDb - frac * (maxDb - minDb);
              const y = 20 + frac * 156;
              return (
                <g key={frac}>
                  <line x1="42" y1={y} x2="446" y2={y} stroke="var(--border)" strokeDasharray="2 2" />
                  <text x="36" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="8">
                    {db.toFixed(0)}
                  </text>
                </g>
              );
            })}
            <polyline fill="none" stroke="var(--chart-l95)" strokeWidth="1" strokeDasharray="3 3" points={polylinePts(sc.l95)} />
            <polyline fill="none" stroke="var(--chart-l90)" strokeWidth="1.2" points={polylinePts(sc.l90)} />
            <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" points={polylinePts(sc.l50)} />
            <polyline fill="none" stroke="var(--chart-l10)" strokeWidth="1.3" points={polylinePts(sc.l10)} />
            <polyline fill="none" stroke="var(--chart-l05)" strokeWidth="1.4" strokeDasharray="4 2" points={polylinePts(sc.l05)} />
            <text x="244" y="190" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
              Frequency (0 – {(summary.sampleRateHz / 2000).toFixed(1)} kHz)
            </text>
          </svg>
          <div className="flex flex-wrap gap-3 text-[10px] font-mono-num text-[var(--text-muted)]">
            <span style={{ color: 'var(--chart-l05)' }}>--- L05 (Loudest 5%)</span>
            <span style={{ color: 'var(--chart-l10)' }}>— L10</span>
            <span style={{ color: 'var(--accent)' }}>— L50 (Median)</span>
            <span style={{ color: 'var(--chart-l90)' }}>— L90</span>
            <span style={{ color: 'var(--chart-l95)' }}>--- L95 (Noise Floor)</span>
          </div>
        </div>

        {/* Hybrid Millidecade Spectra */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Hybrid Millidecade Spectra (HMS · Martin et al. 2021)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {sc.hmsBandsHz.length} bands · {welchMode === 'median' ? 'Robust Median' : 'ISO Mean'}
            </span>
          </div>
          <svg
            viewBox="0 0 460 195"
            className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
          >
            {sc.hmsMedianDb.map((db, i) => {
              const barW = Math.max(6, 400 / Math.max(1, sc.hmsMedianDb.length) - 3);
              const x = 30 + (i / Math.max(1, sc.hmsMedianDb.length)) * 412;
              const y = mapY(db);
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={Math.max(2, 176 - y)}
                    fill="var(--accent)"
                    fillOpacity={0.82}
                    rx={1.5}
                  />
                  {i % 3 === 0 && (
                    <text x={x + barW / 2} y={190} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                      {sc.hmsBandsHz[i] >= 1000
                        ? `${(sc.hmsBandsHz[i] / 1000).toFixed(1)}k`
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
            24-Hour Diel Vocalization Activity (From Curated &amp; Detected Selections)
          </span>
          <span className="font-mono-num text-[var(--text-muted)]">
            {selections.length} selections · UTC 00:00 – 23:00
          </span>
        </div>
        <svg
          viewBox="0 0 720 150"
          className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
        >
          <rect x="20" y="8" width="145" height="118" fill="var(--accent-soft)" fillOpacity={0.35} />
          <rect x="550" y="8" width="150" height="118" fill="var(--accent-soft)" fillOpacity={0.35} />
          {liveDielCounts.map((cnt, h) => {
            const x = 24 + h * 28.5;
            const barH = (cnt / maxDiel) * 106;
            return (
              <g key={h}>
                <rect
                  x={x}
                  y={124 - barH}
                  width={20}
                  height={Math.max(0, barH)}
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
