import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { DspParams, SpectrogramTile } from '../types/soniclet';
import { type Surface3DMode, Surface3DWebGL } from '../webgl/Surface3DWebGL';

interface Surface3DCanvasProps {
  tile: SpectrogramTile | null;
  params: DspParams;
}

function getThemeClearRgb(): [number, number, number] {
  const hex = getComputedStyle(document.documentElement)
    .getPropertyValue('--canvas-bg')
    .trim();
  if (hex.startsWith('#') && hex.length === 7) {
    const r = parseInt(hex.slice(1, 3), 16) / 255;
    const g = parseInt(hex.slice(3, 5), 16) / 255;
    const b = parseInt(hex.slice(5, 7), 16) / 255;
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return [0.03, 0.045, 0.068];
}

export const Surface3DCanvas: React.FC<Surface3DCanvasProps> = ({ tile, params }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<Surface3DWebGL | null>(null);
  const [mode, setMode] = useState<Surface3DMode>('solid');
  const dragRef = useRef<{ active: boolean; x: number; y: number; shift: boolean }>({
    active: false,
    x: 0,
    y: 0,
    shift: false,
  });

  const renderNow = useCallback(
    (m: Surface3DMode) => {
      rendererRef.current?.render(m, getThemeClearRgb());
    },
    [],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const r = new Surface3DWebGL(canvas);
    rendererRef.current = r;
    return () => {
      r.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!tile || !rendererRef.current) return;
    rendererRef.current.updateSurface(tile, params.minDb, params.maxDb, params.colormap);
    renderNow(mode);
  }, [tile, params.minDb, params.maxDb, params.colormap, mode, renderNow]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => renderNow(mode));
    ro.observe(canvas);
    const mo = new MutationObserver(() => renderNow(mode));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      ro.disconnect();
      mo.disconnect();
    };
  }, [mode, renderNow]);

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    dragRef.current = { active: true, x: e.clientX, y: e.clientY, shift: e.shiftKey };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active || !rendererRef.current) return;
    const dx = e.clientX - dragRef.current.x;
    const dy = e.clientY - dragRef.current.y;
    dragRef.current.x = e.clientX;
    dragRef.current.y = e.clientY;
    if (dragRef.current.shift) {
      rendererRef.current.panX += dx * 0.004;
      rendererRef.current.panY -= dy * 0.004;
    } else {
      rendererRef.current.yaw += dx * 0.008;
      rendererRef.current.pitch = Math.max(0.05, Math.min(1.45, rendererRef.current.pitch + dy * 0.008));
    }
    renderNow(mode);
  };

  const handleMouseUp = () => {
    dragRef.current.active = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!rendererRef.current) return;
    rendererRef.current.distance = Math.max(
      1.6,
      Math.min(6.0, rendererRef.current.distance + e.deltaY * 0.002),
    );
    renderNow(mode);
  };

  const resetCamera = () => {
    if (!rendererRef.current) return;
    rendererRef.current.yaw = -0.62;
    rendererRef.current.pitch = 0.52;
    rendererRef.current.distance = 3.15;
    rendererRef.current.panX = 0;
    rendererRef.current.panY = -0.05;
    renderNow(mode);
  };

  return (
    <div className="relative w-full h-full bg-[var(--canvas-bg)] overflow-hidden">
      <canvas
        ref={canvasRef}
        className="w-full h-full block cursor-grab active:cursor-grabbing"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onWheel={handleWheel}
      />

      {/* Mode Switcher Toolbar */}
      <div className="absolute top-3 left-3 flex items-center gap-1 bg-[var(--bg-surface)]/95 border border-[var(--border)] rounded-md p-1 shadow-sm">
        {(['solid', 'wireframe', 'waterfall'] as Surface3DMode[]).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={`px-2.5 py-1 rounded-sm text-[11px] font-medium capitalize transition-colors ${
              mode === m
                ? 'bg-[var(--accent)] text-[var(--accent-text)]'
                : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            {m}
          </button>
        ))}
        <button
          type="button"
          onClick={resetCamera}
          className="ml-1 px-2 py-1 rounded-sm text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] flex items-center gap-1"
          title="Reset 3D Camera"
        >
          <RotateCcw className="w-3 h-3" />
          Reset
        </button>
      </div>

      {/* 3D Axis Legend */}
      <div className="absolute bottom-3 left-3 px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)]">
        X: Time ({tile ? `${tile.tStart.toFixed(1)}–${tile.tEnd.toFixed(1)} s` : '—'}) · Z: Freq (
        {tile ? `${(tile.fMin / 1000).toFixed(1)}–${(tile.fMax / 1000).toFixed(1)} kHz` : '—'}) · Y: Power (
        {params.minDb}..{params.maxDb} dB)
      </div>

      <div className="absolute bottom-3 right-3 px-2 py-1 rounded-sm bg-[var(--bg-surface)]/90 border border-[var(--border)] text-[10px] text-[var(--text-muted)]">
        Drag to Orbit · Shift+Drag to Pan · Scroll to Zoom
      </div>
    </div>
  );
};
