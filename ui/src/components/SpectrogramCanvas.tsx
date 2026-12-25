import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Download, RotateCcw, Sparkles, Waves, ZoomIn } from 'lucide-react';
import type { DetectorHit, DspParams, SelectionRow, SpectrogramTile } from '../types/soniclet';
import {
  exportPublicationFigure,
  sampleColormapRgb,
  SpectrogramWebGL,
} from '../webgl/SpectrogramWebGL';

interface SpectrogramCanvasProps {
  tile: SpectrogramTile | null;
  params: DspParams;
  totalDurationSec: number;
  viewStartSec: number;
  viewEndSec: number;
  playheadSec: number;
  selections: SelectionRow[];
  hits: DetectorHit[];
  title: string;
  showMinimap?: boolean;
  showColorbar?: boolean;
  compact?: boolean;
  yAxisUnit?: 'Hz' | 'ms';
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (start: number, end: number) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onRunQuickDetector?: () => void;
}

export const SpectrogramCanvas: React.FC<SpectrogramCanvasProps> = ({
  tile,
  params,
  totalDurationSec,
  viewStartSec,
  viewEndSec,
  playheadSec,
  selections,
  hits,
  title,
  showMinimap = true,
  showColorbar = true,
  compact = false,
  yAxisUnit = 'Hz',
  onChangeParams,
  onChangeViewRange,
  onSeek,
  onAddSelection,
  onRunQuickDetector,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<SpectrogramWebGL | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const colorbarRef = useRef<HTMLDivElement | null>(null);

  const [hover, setHover] = useState<{ x: number; y: number; t: number; f: number; db: number } | null>(null);
  const [dragBox, setDragBox] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number } | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'min' | 'max' | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const r = new SpectrogramWebGL(canvas);
    rendererRef.current = r;
    return () => {
      r.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (tile && rendererRef.current) {
      rendererRef.current.uploadTile(tile);
      rendererRef.current.render({
        minDb: params.minDb,
        maxDb: params.maxDb,
        brightness: params.brightness,
        contrast: params.contrast,
        colormap: params.colormap,
        logFreq: params.logFreq,
      });
    }
  }, [tile]);

  useEffect(() => {
    if (!rendererRef.current || !tile) return;
    const raf = requestAnimationFrame(() => {
      rendererRef.current?.render({
        minDb: params.minDb,
        maxDb: params.maxDb,
        brightness: params.brightness,
        contrast: params.contrast,
        colormap: params.colormap,
        logFreq: params.logFreq,
      });
    });
    return () => cancelAnimationFrame(raf);
  }, [
    tile,
    params.minDb,
    params.maxDb,
    params.brightness,
    params.contrast,
    params.colormap,
    params.logFreq,
  ]);

  // Resize observer so WebGL2 canvas stays razor-sharp
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (tile && rendererRef.current) {
        rendererRef.current.render({
          minDb: params.minDb,
          maxDb: params.maxDb,
          brightness: params.brightness,
          contrast: params.contrast,
          colormap: params.colormap,
          logFreq: params.logFreq,
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [tile, params]);

  // Colorbar gradient CSS string
  const colorbarGradient = useMemo(() => {
    const stops: string[] = [];
    for (let i = 0; i <= 10; i++) {
      const t = 1 - i / 10;
      const [r, g, b] = sampleColormapRgb(t, params.colormap);
      stops.push(`rgb(${r},${g},${b}) ${i * 10}%`);
    }
    return `linear-gradient(to bottom, ${stops.join(', ')})`;
  }, [params.colormap]);

  const fMin = tile?.fMin ?? 0;
  const fMax = tile?.fMax ?? 24000;

  const yNormToFreq = (yNormFromBottom: number): number => {
    if (params.logFreq && yAxisUnit === 'Hz') {
      const lo = Math.max(10, fMin);
      const hi = Math.max(lo + 10, fMax);
      return lo * Math.pow(hi / lo, Math.max(0, Math.min(1, yNormFromBottom)));
    }
    return fMin + Math.max(0, Math.min(1, yNormFromBottom)) * (fMax - fMin);
  };

  const freqToYNormFromTop = (freq: number): number => {
    if (params.logFreq && yAxisUnit === 'Hz') {
      const lo = Math.max(10, fMin);
      const hi = Math.max(lo + 10, fMax);
      const ratio = Math.log(Math.max(lo, freq) / lo) / Math.log(hi / lo);
      return 1 - Math.max(0, Math.min(1, ratio));
    }
    const ratio = (freq - fMin) / Math.max(1, fMax - fMin);
    return 1 - Math.max(0, Math.min(1, ratio));
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    const xNorm = x / Math.max(1, rect.width);
    const yNormBottom = 1 - y / Math.max(1, rect.height);
    const t = viewStartSec + xNorm * (viewEndSec - viewStartSec);
    const f = yNormToFreq(yNormBottom);
    let db = params.minDb;
    if (tile) {
      const col = Math.min(tile.cols - 1, Math.max(0, Math.floor(xNorm * tile.cols)));
      const row = Math.min(tile.rows - 1, Math.max(0, Math.floor(((f - fMin) / Math.max(1, fMax - fMin)) * tile.rows)));
      db = tile.data[row * tile.cols + col] ?? params.minDb;
    }
    setHover({ x, y, t, f, db });
    if (dragBox) {
      setDragBox({ ...dragBox, x1: x, y1: y });
    }
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    setCtxMenu(null);
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setDragBox({ x0: x, y0: y, x1: x, y1: y });
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragBox) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const dx = Math.abs(dragBox.x1 - dragBox.x0);
    const dy = Math.abs(dragBox.y1 - dragBox.y0);
    if (dx < 6 && dy < 6) {
      const xNorm = dragBox.x1 / Math.max(1, rect.width);
      onSeek(viewStartSec + xNorm * (viewEndSec - viewStartSec));
    } else {
      const xA = Math.min(dragBox.x0, dragBox.x1) / Math.max(1, rect.width);
      const xB = Math.max(dragBox.x0, dragBox.x1) / Math.max(1, rect.width);
      const yTop = Math.min(dragBox.y0, dragBox.y1) / Math.max(1, rect.height);
      const yBot = Math.max(dragBox.y0, dragBox.y1) / Math.max(1, rect.height);
      const t0 = viewStartSec + xA * (viewEndSec - viewStartSec);
      const t1 = viewStartSec + xB * (viewEndSec - viewStartSec);
      const fHi = yNormToFreq(1 - yTop);
      const fLo = yNormToFreq(1 - yBot);
      onAddSelection({
        beginTimeSec: Number(t0.toFixed(3)),
        endTimeSec: Number(t1.toFixed(3)),
        lowFreqHz: Math.round(fLo),
        highFreqHz: Math.round(fHi),
        peakFreqHz: Math.round((fLo + fHi) * 0.5),
        deltaTimeMs: Math.round((t1 - t0) * 1000),
        deltaFreqHz: Math.round(fHi - fLo),
        snrDb: 14.2,
        label: 'Manual Selection',
        species: 'Unassigned',
        status: 'unreviewed',
        confidence: 1.0,
        source: 'manual',
      });
    }
    setDragBox(null);
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const span = viewEndSec - viewStartSec;
    const center = hover ? hover.t : (viewStartSec + viewEndSec) / 2;
    const factor = e.deltaY > 0 ? 1.2 : 0.82;
    const newSpan = Math.max(0.25, Math.min(totalDurationSec, span * factor));
    const ratio = (center - viewStartSec) / Math.max(1e-6, span);
    let nextStart = center - ratio * newSpan;
    let nextEnd = nextStart + newSpan;
    if (nextStart < 0) {
      nextEnd -= nextStart;
      nextStart = 0;
    }
    if (nextEnd > totalDurationSec) {
      nextStart = Math.max(0, nextStart - (nextEnd - totalDurationSec));
      nextEnd = totalDurationSec;
    }
    onChangeViewRange(nextStart, nextEnd);
  };

  // Draggable colorbar Min/Max dB handles
  useEffect(() => {
    if (!draggingHandle) return;
    const onMove = (ev: MouseEvent) => {
      const bar = colorbarRef.current;
      if (!bar) return;
      const rect = bar.getBoundingClientRect();
      const fracFromBottom = 1 - Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
      const dbVal = Math.round(-120 + fracFromBottom * 160);
      if (draggingHandle === 'min') {
        onChangeParams({ minDb: Math.min(params.maxDb - 10, Math.max(-120, dbVal)) });
      } else {
        onChangeParams({ maxDb: Math.max(params.minDb + 10, Math.min(40, dbVal)) });
      }
    };
    const onUp = () => setDraggingHandle(null);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [draggingHandle, params.minDb, params.maxDb, onChangeParams]);

  const yTicks = useMemo(() => {
    const count = compact ? 4 : 6;
    return Array.from({ length: count }, (_, i) => {
      const frac = i / (count - 1);
      const val = yNormToFreq(frac);
      return {
        fracTop: 1 - frac,
        label:
          yAxisUnit === 'ms'
            ? `${val.toFixed(1)} ms`
            : val >= 1000
              ? `${(val / 1000).toFixed(1)}k`
              : `${Math.round(val)}`,
      };
    });
  }, [fMin, fMax, params.logFreq, compact, yAxisUnit]);

  const xTicks = useMemo(() => {
    const count = compact ? 5 : 8;
    return Array.from({ length: count }, (_, i) => {
      const frac = i / (count - 1);
      const t = viewStartSec + frac * (viewEndSec - viewStartSec);
      return { frac, label: `${t.toFixed(2)}s` };
    });
  }, [viewStartSec, viewEndSec, compact]);

  const playheadPct =
    ((playheadSec - viewStartSec) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;

  const minHandleTopPct = (1 - (params.minDb + 120) / 160) * 100;
  const maxHandleTopPct = (1 - (params.maxDb + 120) / 160) * 100;

  const formatFreq = (hz: number) =>
    yAxisUnit === 'ms'
      ? `${hz.toFixed(2)} ms`
      : hz >= 1000
        ? `${(hz / 1000).toFixed(2)} kHz`
        : `${Math.round(hz)} Hz`;

  return (
    <div
      ref={containerRef}
      className="flex flex-col w-full h-full min-h-0 select-none bg-[var(--canvas-bg)]"
      onClick={() => ctxMenu && setCtxMenu(null)}
    >
      {/* Overview Minimap Scrubber */}
      {showMinimap && totalDurationSec > 0 && (
        <div
          className="h-5 shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] px-10 flex items-center relative cursor-pointer"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            const span = viewEndSec - viewStartSec;
            const center = frac * totalDurationSec;
            const s = Math.max(0, Math.min(totalDurationSec - span, center - span / 2));
            onChangeViewRange(s, Math.min(totalDurationSec, s + span));
          }}
          title="Overview Minimap Scrubber — click to jump viewport"
        >
          <div className="w-full h-2.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] relative overflow-hidden">
            <div
              className="absolute top-0 bottom-0 bg-[var(--accent-soft)] border-x border-[var(--accent)]"
              style={{
                left: `${(viewStartSec / totalDurationSec) * 100}%`,
                width: `${Math.max(2, ((viewEndSec - viewStartSec) / totalDurationSec) * 100)}%`,
              }}
            />
            <div
              className="absolute top-0 bottom-0 w-px bg-[var(--accent)]"
              style={{ left: `${(playheadSec / totalDurationSec) * 100}%` }}
            />
          </div>
          <span className="ml-2 text-[10px] font-mono-num text-[var(--text-muted)] shrink-0">
            {viewStartSec.toFixed(1)}–{viewEndSec.toFixed(1)}s / {totalDurationSec.toFixed(1)}s
          </span>
        </div>
      )}

      {/* Main Canvas Row: Y-Axis + WebGL2 + Colorbar */}
      <div className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* Y-Axis Ticks */}
        <div className="w-11 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] relative">
          {yTicks.map((tk, i) => (
            <span
              key={i}
              className="absolute right-1.5 text-[10px] font-mono-num text-[var(--text-muted)] -translate-y-1/2 pointer-events-none"
              style={{ top: `${Math.max(5, Math.min(95, tk.fracTop * 100))}%` }}
            >
              {tk.label}
            </span>
          ))}
        </div>

        {/* WebGL2 Canvas + Interactive Overlays */}
        <div
          className="flex-1 min-w-0 relative overflow-hidden cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHover(null)}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onWheel={handleWheel}
          onContextMenu={(e) => {
            e.preventDefault();
            setCtxMenu({ x: e.clientX, y: e.clientY });
          }}
        >
          <canvas ref={canvasRef} className="w-full h-full block" />

          {/* Selection Boxes Overlay */}
          {selections.map((sel) => {
            const left = ((sel.beginTimeSec - viewStartSec) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;
            const width = ((sel.endTimeSec - sel.beginTimeSec) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;
            const top = freqToYNormFromTop(sel.highFreqHz) * 100;
            const bottom = freqToYNormFromTop(sel.lowFreqHz) * 100;
            if (left + width < 0 || left > 100) return null;
            const strokeColor =
              sel.status === 'accepted'
                ? 'var(--ok)'
                : sel.status === 'rejected'
                  ? 'var(--err)'
                  : 'var(--accent)';
            return (
              <div
                key={sel.id}
                className="absolute pointer-events-none"
                style={{
                  left: `${left}%`,
                  width: `${Math.max(0.4, width)}%`,
                  top: `${top}%`,
                  height: `${Math.max(1, bottom - top)}%`,
                  border: `1.5px solid ${strokeColor}`,
                  background: 'rgba(56, 189, 248, 0.08)',
                }}
              >
                <span
                  className="absolute -top-4 left-0 text-[10px] font-mono-num px-1 rounded-sm whitespace-nowrap"
                  style={{ background: 'var(--bg-surface)', color: strokeColor, border: '1px solid var(--border)' }}
                >
                  {sel.species !== 'Unassigned' ? sel.species : sel.label}
                </span>
              </div>
            );
          })}

          {/* Detector Hits Overlay */}
          {hits.map((h) => {
            const left = ((h.tStart - viewStartSec) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;
            const width = ((h.tEnd - h.tStart) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;
            const top = freqToYNormFromTop(h.fHigh) * 100;
            const bottom = freqToYNormFromTop(h.fLow) * 100;
            if (left + width < 0 || left > 100) return null;
            return (
              <div
                key={h.id}
                className="absolute pointer-events-none border border-dashed border-[var(--warn)]"
                style={{
                  left: `${left}%`,
                  width: `${Math.max(0.4, width)}%`,
                  top: `${top}%`,
                  height: `${Math.max(1, bottom - top)}%`,
                }}
              />
            );
          })}

          {/* Playhead Line */}
          {playheadPct >= 0 && playheadPct <= 100 && (
            <div
              className="absolute top-0 bottom-0 w-px bg-[var(--accent)] pointer-events-none"
              style={{ left: `${playheadPct}%` }}
            />
          )}

          {/* Harmonic Overtone Cursor (1x-5x) */}
          {hover && params.harmonics > 0 && yAxisUnit === 'Hz' && (
            <>
              <div
                className="absolute top-0 bottom-0 w-px bg-white/25 pointer-events-none"
                style={{ left: hover.x }}
              />
              {Array.from({ length: params.harmonics }, (_, idx) => {
                const mult = idx + 1;
                const fh = hover.f * mult;
                if (fh > fMax) return null;
                const topPct = freqToYNormFromTop(fh) * 100;
                return (
                  <div
                    key={mult}
                    className="absolute left-0 right-0 border-t border-dashed border-white/40 pointer-events-none"
                    style={{ top: `${topPct}%` }}
                  >
                    <span className="absolute right-1.5 -top-3.5 text-[9px] font-mono-num text-white/80 bg-black/50 px-1 rounded-xs">
                      {mult}x · {formatFreq(fh)}
                    </span>
                  </div>
                );
              })}
            </>
          )}

          {/* Active Drag Selection Box + Live Δt | Δf Callout */}
          {dragBox && (
            <div
              className="absolute border border-[var(--accent)] bg-[var(--accent-soft)] pointer-events-none"
              style={{
                left: Math.min(dragBox.x0, dragBox.x1),
                top: Math.min(dragBox.y0, dragBox.y1),
                width: Math.abs(dragBox.x1 - dragBox.x0),
                height: Math.abs(dragBox.y1 - dragBox.y0),
              }}
            >
              {(() => {
                const w = canvasRef.current?.clientWidth || 1;
                const h = canvasRef.current?.clientHeight || 1;
                const dtMs = Math.abs((dragBox.x1 - dragBox.x0) / w) * (viewEndSec - viewStartSec) * 1000;
                const fA = yNormToFreq(1 - Math.min(dragBox.y0, dragBox.y1) / h);
                const fB = yNormToFreq(1 - Math.max(dragBox.y0, dragBox.y1) / h);
                const dfHz = Math.abs(fA - fB);
                return (
                  <div className="absolute -top-6 left-0 px-1.5 py-0.5 rounded-xs bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[10px] font-mono-num text-[var(--text-primary)] whitespace-nowrap shadow-sm">
                    Δt {dtMs.toFixed(1)} ms | Δf {dfHz.toFixed(0)} {yAxisUnit}
                  </div>
                );
              })()}
            </div>
          )}

          {/* Live Cursor Readout Pill */}
          {hover && !dragBox && (
            <div className="absolute top-2 left-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/90 border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] pointer-events-none">
              {hover.t.toFixed(3)} s · {formatFreq(hover.f)} · {hover.db.toFixed(1)} dB
            </div>
          )}
        </div>

        {/* Interactive Colorbar with Draggable Min/Max Handles */}
        {showColorbar && (
          <div className="w-12 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] flex flex-col items-center py-2 px-1">
            <span className="text-[9px] font-mono-num text-[var(--text-muted)] mb-1">
              {params.maxDb.toFixed(0)}
            </span>
            <div
              ref={colorbarRef}
              className="flex-1 w-3.5 rounded-xs border border-[var(--border-strong)] relative"
              style={{ background: colorbarGradient }}
              title="Drag handles to adjust Min/Max dB on GPU (0 FFT recompute)"
            >
              <button
                type="button"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setDraggingHandle('max');
                }}
                className="absolute -left-1.5 w-6 h-2 rounded-xs bg-[var(--text-primary)] border border-[var(--bg-app)] cursor-ns-resize"
                style={{ top: `${Math.max(0, Math.min(94, maxHandleTopPct))}%` }}
                aria-label="Drag Max dB Handle"
              />
              <button
                type="button"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setDraggingHandle('min');
                }}
                className="absolute -left-1.5 w-6 h-2 rounded-xs bg-[var(--accent)] border border-[var(--bg-app)] cursor-ns-resize"
                style={{ top: `${Math.max(4, Math.min(98, minHandleTopPct))}%` }}
                aria-label="Drag Min dB Handle"
              />
            </div>
            <span className="text-[9px] font-mono-num text-[var(--text-muted)] mt-1">
              {params.minDb.toFixed(0)}
            </span>
          </div>
        )}
      </div>

      {/* X-Axis Ticks */}
      <div className="h-5 shrink-0 border-t border-[var(--border)] bg-[var(--bg-surface)] flex items-center pl-11 pr-12 relative">
        {xTicks.map((tk, i) => (
          <span
            key={i}
            className="absolute text-[10px] font-mono-num text-[var(--text-muted)] -translate-x-1/2 pointer-events-none"
            style={{ left: `calc(44px + ${tk.frac * 100}% * 0.88)` }}
          >
            {tk.label}
          </span>
        ))}
      </div>

      {/* Right-Click Context Menu */}
      {ctxMenu && (
        <div
          className="fixed z-50 w-52 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[12px]"
          style={{ left: Math.min(window.innerWidth - 220, ctxMenu.x), top: Math.min(window.innerHeight - 220, ctxMenu.y) }}
          onClick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              onChangeViewRange(0, totalDurationSec);
              setCtxMenu(null);
            }}
          >
            <RotateCcw className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Reset Full Time View
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              const mid = (viewStartSec + viewEndSec) / 2;
              const half = Math.max(0.25, (viewEndSec - viewStartSec) * 0.25);
              onChangeViewRange(Math.max(0, mid - half), Math.min(totalDurationSec, mid + half));
              setCtxMenu(null);
            }}
          >
            <ZoomIn className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Zoom In 2×
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              onChangeParams({ harmonics: params.harmonics > 0 ? 0 : 4 });
              setCtxMenu(null);
            }}
          >
            <Waves className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            {params.harmonics > 0 ? 'Disable' : 'Enable'} Harmonic Cursor (1x–4x)
          </button>
          {onRunQuickDetector && (
            <button
              type="button"
              className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
              onClick={() => {
                onRunQuickDetector();
                setCtxMenu(null);
              }}
            >
              <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
              Run Regional Detector
            </button>
          )}
          <div className="my-1 border-t border-[var(--border)]" />
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              if (canvasRef.current && tile) {
                exportPublicationFigure(canvasRef.current, tile, params, title, 'png');
              }
              setCtxMenu(null);
            }}
          >
            <Download className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Export 300-DPI Figure (PNG)
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              if (canvasRef.current && tile) {
                exportPublicationFigure(canvasRef.current, tile, params, title, 'svg');
              }
              setCtxMenu(null);
            }}
          >
            <Download className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Export Vector Figure (SVG)
          </button>
        </div>
      )}
    </div>
  );
};
