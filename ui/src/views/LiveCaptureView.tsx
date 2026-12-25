import React, { useEffect, useRef, useState } from 'react';
import { Mic, MicOff, Radio } from 'lucide-react';

export const LiveCaptureView: React.FC = () => {
  const [capturing, setCapturing] = useState(false);
  const [sourceLabel, setSourceLabel] = useState('Idle — Click Start Live Capture');
  const [vuDb, setVuDb] = useState(-60);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);

  const stopCapture = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    ctxRef.current?.close().catch(() => {});
    ctxRef.current = null;
    setCapturing(false);
    setSourceLabel('Capture stopped');
  };

  useEffect(() => () => stopCapture(), []);

  const startCapture = async () => {
    stopCapture();
    setCapturing(true);
    let analyser: AnalyserNode | null = null;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      setSourceLabel(`Live Hardware Input (${ctx.sampleRate} Hz)`);
    } catch {
      setSourceLabel('Simulated Hydrophone Feed (48 kHz · No Mic Permission)');
    }

    const bins = new Uint8Array(256);
    let tick = 0;

    const draw = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx2d = canvas.getContext('2d');
        if (ctx2d) {
          const w = canvas.width;
          const h = canvas.height;
          // Scroll left by 2 px
          ctx2d.drawImage(canvas, -2, 0);

          if (analyser) {
            analyser.getByteFrequencyData(bins);
          } else {
            tick += 0.08;
            for (let i = 0; i < bins.length; i++) {
              const whistle = Math.exp(-Math.pow((i - (90 + 45 * Math.sin(tick))) / 10, 2)) * 210;
              bins[i] = Math.min(255, Math.floor(24 + Math.random() * 28 + whistle));
            }
          }

          let energy = 0;
          for (let i = 0; i < bins.length; i++) {
            const v = bins[i] / 255;
            energy += v * v;
            const y = h - Math.floor((i / bins.length) * h);
            const r = Math.round(12 + v * 65);
            const g = Math.round(35 + v * 175);
            const b = Math.round(68 + v * 180);
            ctx2d.fillStyle = `rgb(${r},${g},${b})`;
            ctx2d.fillRect(w - 2, y, 2, Math.max(2, h / bins.length + 1));
          }
          const rms = Math.sqrt(energy / bins.length);
          setVuDb(Math.max(-60, Math.round(20 * Math.log10(rms + 1e-4))));
        }
      }
      rafRef.current = requestAnimationFrame(draw);
    };
    rafRef.current = requestAnimationFrame(draw);
  };

  return (
    <div className="w-full h-full flex flex-col p-4 bg-[var(--bg-app)] gap-4 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Live Hydrophone &amp; Microphone Capture
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">{sourceLabel}</p>
        </div>

        <button
          type="button"
          onClick={capturing ? stopCapture : startCapture}
          className={`px-3 py-1.5 rounded-sm text-[12px] font-semibold flex items-center gap-1.5 ${
            capturing
              ? 'bg-[var(--err)] text-white'
              : 'bg-[var(--accent)] text-[var(--accent-text)]'
          }`}
        >
          {capturing ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
          {capturing ? 'Stop Capture' : 'Start Live Capture'}
        </button>
      </div>

      {/* VU Meter Strip */}
      <div className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] flex items-center gap-3">
        <Radio className={`w-4 h-4 ${capturing ? 'text-[var(--ok)]' : 'text-[var(--text-muted)]'}`} />
        <span className="text-[11px] font-mono-num text-[var(--text-muted)] w-16">INPUT VU</span>
        <div className="flex-1 h-2.5 rounded-full bg-[var(--bg-elevated)] border border-[var(--border)] overflow-hidden">
          <div
            className="h-full transition-all duration-75"
            style={{
              width: `${Math.max(2, Math.min(100, ((vuDb + 60) / 60) * 100))}%`,
              background: vuDb > -6 ? 'var(--err)' : vuDb > -18 ? 'var(--warn)' : 'var(--accent)',
            }}
          />
        </div>
        <span className="text-[12px] font-mono-num text-[var(--text-primary)] w-16 text-right">
          {vuDb} dBFS
        </span>
      </div>

      {/* Rolling Live Spectrogram */}
      <div className="flex-1 min-h-0 rounded-md bg-[var(--canvas-bg)] border border-[var(--border)] overflow-hidden relative">
        <canvas ref={canvasRef} width={960} height={360} className="w-full h-full block" />
        {!capturing && (
          <div className="absolute inset-0 flex items-center justify-center text-[12px] text-[var(--text-muted)]">
            Press Start Live Capture to stream real-time rolling STFT spectrogram.
          </div>
        )}
      </div>
    </div>
  );
};
