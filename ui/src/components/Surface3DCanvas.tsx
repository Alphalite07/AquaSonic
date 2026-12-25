import React, { useEffect, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { DspParams, SpectrogramTile } from '../types/soniclet';
import { type Surface3DMode, Surface3DWebGL } from '../webgl/Surface3DWebGL';

interface Surface3DCanvasProps {
  tile: SpectrogramTile | null;
  params: DspParams;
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
    rendererRef.current.render(mode);
  }, [tile, params.minDb, params.maxDb, params.colormap, mode]);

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
    rendererRef.current.render(mode);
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
    rendererRef.current.render(mode);
  };

  const resetCamera = () => {
    if (!rendererRef.current) return;
    rendererRef.current.yaw = -0.62;
    rendererRef.current.pitch = 0.52;
    rendererRef.current.distance = 3.15;
    rendererRef.current.panX = 0;
    rendererRef.current.panY = -0.05;
    rendererRef.current.render(mode);
  };

  return (
    <div className="relative w-full h-full bg-[#070B11] overflow-hidden">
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
      <div className="absolute top-3 left-3 flex items-center gap-1 bg-[var(--bg-surface)]/90 border border-[var(--border)] rounded-md p-1">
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
      <div className="absolute bottom-3 left-3 px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)]/90 border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)]">
        X: Time ({tile ? `${tile.tStart.toFixed(1)}–${tile.tEnd.toFixed(1)} s` : '—'}) · Z: Freq (
        {tile ? `${(tile.fMin / 1000).toFixed(1)}–${(tile.fMax / 1000).toFixed(1)} kHz` : '—'}) · Y: Power (
        {params.minDb}..{params.maxDb} dB)
      </div>

      <div className="absolute bottom-3 right-3 px-2 py-1 rounded-sm bg-[var(--bg-surface)]/80 border border-[var(--border)] text-[10px] text-[var(--text-muted)]">
        Drag to Orbit · Shift+Drag to Pan · Scroll to Zoom
      </div>
    </div>
  );
};
