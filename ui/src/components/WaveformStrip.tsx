import React, { useCallback, useEffect, useRef } from 'react';
import type { WaveformData } from '../types/soniclet';

interface WaveformStripProps {
  waveform: WaveformData | null;
  playheadSec: number;
  onSeek: (sec: number) => void;
  height?: number;
  fullHeight?: boolean;
}

export const WaveformStrip: React.FC<WaveformStripProps> = ({
  waveform,
  playheadSec,
  onSeek,
  height = 54,
  fullHeight = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const styles = getComputedStyle(document.documentElement);
    const bg = styles.getPropertyValue('--canvas-bg').trim() || '#070A0F';
    const accent = styles.getPropertyValue('--accent').trim() || '#38BDF8';
    const border = styles.getPropertyValue('--border').trim() || '#232C3D';
    const muted = styles.getPropertyValue('--text-muted').trim() || '#94A3B8';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const mid = h / 2;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    if (waveform && waveform.min.length > 0) {
      const n = waveform.min.length;
      let peak = 0.05;
      for (let i = 0; i < n; i++) {
        const a = Math.max(Math.abs(waveform.min[i]), Math.abs(waveform.max[i]));
        if (a > peak) peak = a;
      }

      ctx.save();
      ctx.globalAlpha = 0.35;
      ctx.fillStyle = muted;
      for (let i = 0; i < n; i++) {
        const x = (i / n) * w;
        const yTop = mid - (waveform.max[i] / peak) * (mid - 4);
        const yBot = mid - (waveform.min[i] / peak) * (mid - 4);
        ctx.fillRect(x, yTop, Math.max(1, w / n), Math.max(1, yBot - yTop));
      }
      ctx.restore();

      ctx.fillStyle = accent;
      for (let i = 0; i < n; i++) {
        const x = (i / n) * w;
        const rH = (waveform.rms[i] / peak) * (mid - 4);
        ctx.fillRect(x, mid - rH, Math.max(1, w / n), Math.max(1, rH * 2));
      }

      const span = Math.max(1e-6, waveform.tEnd - waveform.tStart);
      const px = ((playheadSec - waveform.tStart) / span) * w;
      if (px >= 0 && px <= w) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
      }
    }
  }, [waveform, playheadSec]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(canvas);
    const mo = new MutationObserver(() => draw());
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      ro.disconnect();
      mo.disconnect();
    };
  }, [draw]);

  return (
    <div
      className={`w-full border-b border-[var(--border)] flex bg-[var(--bg-surface)] ${
        fullHeight ? 'h-full flex-1 min-h-0' : 'shrink-0'
      }`}
      style={fullHeight ? undefined : { height }}
    >
      <div className="w-11 shrink-0 border-r border-[var(--border)] flex items-center justify-center text-[10px] font-mono-num text-[var(--text-muted)]">
        AMP
      </div>
      <div
        className="flex-1 min-w-0 cursor-pointer"
        onClick={(e) => {
          if (!waveform) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          onSeek(waveform.tStart + frac * (waveform.tEnd - waveform.tStart));
        }}
      >
        <canvas ref={canvasRef} className="w-full h-full block" />
      </div>
      <div className="w-12 shrink-0 border-l border-[var(--border)]" />
    </div>
  );
};
