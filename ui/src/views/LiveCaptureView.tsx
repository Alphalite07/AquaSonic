import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  AudioWaveform,
  Circle,
  Download,
  Mic,
  MicOff,
  Radio,
  Square,
  Trash2,
} from 'lucide-react';
import { encodeWavMono16, sonicBackend } from '../backend/SonicBackend';
import type { AudioSummary } from '../types/soniclet';
import { sampleColormapRgb } from '../webgl/SpectrogramWebGL';

interface LiveCaptureViewProps {
  onOpenRecordedFile: (file: File) => void;
  onSummaryLoaded: (summary: AudioSummary) => void;
  onLog?: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}

export const LiveCaptureView: React.FC<LiveCaptureViewProps> = ({
  onOpenRecordedFile,
  onSummaryLoaded,
  onLog,
}) => {
  const [capturing, setCapturing] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordedSec, setRecordedSec] = useState(0);
  const [hasRecordedBuffer, setHasRecordedBuffer] = useState(false);
  const [sourceLabel, setSourceLabel] = useState('Idle — Click Start Monitoring');
  const [captureError, setCaptureError] = useState<string | null>(null);
  const [vuDb, setVuDb] = useState(-60);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const webChunksRef = useRef<Float32Array[]>([]);
  const webSrRef = useRef<number>(48000);
  const webRecordingRef = useRef<boolean>(false);

  const drawColumn = (magnitudes: number[]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      const bg = getComputedStyle(document.documentElement).getPropertyValue('--canvas-bg').trim() || '#070A0F';
      const c2d = canvas.getContext('2d');
      if (c2d) {
        c2d.fillStyle = bg;
        c2d.fillRect(0, 0, w, h);
      }
    }
    const ctx2d = canvas.getContext('2d');
    if (!ctx2d || magnitudes.length === 0) return;

    const shift = Math.max(2, Math.round(2 * dpr));
    ctx2d.drawImage(canvas, -shift, 0);
    const n = magnitudes.length;
    for (let i = 0; i < n; i++) {
      const v = Math.max(0, Math.min(1, magnitudes[i]));
      const y = h - Math.floor(((i + 1) / n) * h);
      const cellH = Math.max(2, Math.ceil(h / n) + 1);
      const [r, g, b] = sampleColormapRgb(v, 'ocean');
      ctx2d.fillStyle = `rgb(${r},${g},${b})`;
      ctx2d.fillRect(w - shift, y, shift, cellH);
    }
  };

  const stopMonitoring = async () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (sonicBackend.isTauri) {
      await sonicBackend.stopLiveCaptureDesktop();
    }
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (ctxRef.current) {
      try {
        await ctxRef.current.close();
      } catch (err) {
        onLog?.(`AudioContext close warning: ${err instanceof Error ? err.message : String(err)}`, 'warn');
      }
      ctxRef.current = null;
    }
    webRecordingRef.current = false;
    setCapturing(false);
    setRecording(false);
    setSourceLabel('Monitoring stopped');
  };

  useEffect(() => {
    return () => {
      void stopMonitoring();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const startMonitoring = async () => {
    await stopMonitoring();
    setCaptureError(null);

    if (sonicBackend.isTauri) {
      try {
        const dev = await sonicBackend.startLiveCaptureDesktop();
        setCapturing(true);
        setSourceLabel(`Native Desktop Input (cpal): ${dev}`);
        onLog?.(`Started native live capture: ${dev}`);
        pollTimerRef.current = window.setInterval(() => {
          void sonicBackend
            .pollLiveFrameDesktop()
            .then((snap) => {
              setVuDb(Math.max(-60, Math.round(snap.peakDbfs)));
              setRecording(snap.recording);
              setRecordedSec(snap.recordedSec);
              if (snap.samplesTail.length >= 64) {
                // Compute compact 64-bin magnitude spectrum via DFT on tail
                const n = Math.min(128, snap.samplesTail.length);
                const start = snap.samplesTail.length - n;
                const bins = new Array<number>(64);
                for (let k = 0; k < 64; k++) {
                  let re = 0;
                  let im = 0;
                  for (let t = 0; t < n; t++) {
                    const ang = (-2 * Math.PI * k * t) / n;
                    const s = snap.samplesTail[start + t];
                    re += s * Math.cos(ang);
                    im += s * Math.sin(ang);
                  }
                  const mag = Math.sqrt(re * re + im * im) / (n * 0.5);
                  const db = 20 * Math.log10(mag + 1e-6);
                  bins[k] = Math.max(0, Math.min(1, (db + 80) / 70));
                }
                drawColumn(bins);
              }
            })
            .catch((err) => {
              onLog?.(`Live frame poll error: ${err instanceof Error ? err.message : String(err)}`, 'error');
            });
        }, 50);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setCaptureError(`Hardware audio input unavailable: ${msg}`);
        setSourceLabel('Capture failed — no audio input device');
      }
      return;
    }

    // Browser / WASM real Web Audio microphone capture (NO fake sine wave fallback!)
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      const msg = 'Browser does not expose navigator.mediaDevices.getUserMedia (HTTPS or localhost required).';
      setCaptureError(msg);
      onLog?.(msg, 'error');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const ctx = new AudioContext();
      ctxRef.current = ctx;
      webSrRef.current = ctx.sampleRate;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);

      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (ev) => {
        if (webRecordingRef.current) {
          const ch0 = ev.inputBuffer.getChannelData(0);
          webChunksRef.current.push(new Float32Array(ch0));
          const totalSamples = webChunksRef.current.reduce((s, c) => s + c.length, 0);
          setRecordedSec(totalSamples / webSrRef.current);
        }
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      procRef.current = proc;

      setCapturing(true);
      setSourceLabel(`Live Hardware Input (${ctx.sampleRate} Hz)`);
      onLog?.(`Started Web Audio live capture at ${ctx.sampleRate} Hz`);

      const bins = new Uint8Array(analyser.frequencyBinCount);
      const draw = () => {
        analyser.getByteFrequencyData(bins);
        let energy = 0;
        const norm: number[] = new Array(bins.length);
        for (let i = 0; i < bins.length; i++) {
          const v = bins[i] / 255;
          energy += v * v;
          norm[i] = v;
        }
        const rms = Math.sqrt(energy / Math.max(1, bins.length));
        setVuDb(Math.max(-60, Math.round(20 * Math.log10(rms + 1e-4))));
        drawColumn(norm);
        rafRef.current = requestAnimationFrame(draw);
      };
      rafRef.current = requestAnimationFrame(draw);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setCaptureError(`Microphone access denied or unavailable: ${msg}`);
      setSourceLabel('Capture unavailable');
      onLog?.(`Microphone capture error: ${msg}`, 'error');
    }
  };

  const toggleRecording = async () => {
    if (!capturing) return;
    if (!recording) {
      if (sonicBackend.isTauri) {
        await sonicBackend.startLiveRecordingDesktop();
      } else {
        webChunksRef.current = [];
        webRecordingRef.current = true;
      }
      setRecording(true);
      setRecordedSec(0);
      setHasRecordedBuffer(false);
      onLog?.('Started live audio recording');
    } else {
      if (sonicBackend.isTauri) {
        const res = await sonicBackend.stopLiveRecordingDesktop();
        setRecordedSec(res.durationSec);
        setHasRecordedBuffer(res.samples > 0);
      } else {
        webRecordingRef.current = false;
        const total = webChunksRef.current.reduce((s, c) => s + c.length, 0);
        setHasRecordedBuffer(total > 0);
      }
      setRecording(false);
      onLog?.('Stopped live recording');
    }
  };

  const buildWebRecordedWav = (): Uint8Array | null => {
    const total = webChunksRef.current.reduce((s, c) => s + c.length, 0);
    if (total === 0) return null;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of webChunksRef.current) {
      merged.set(c, off);
      off += c.length;
    }
    return encodeWavMono16(merged, webSrRef.current);
  };

  const handleSaveWav = async () => {
    if (sonicBackend.isTauri) {
      const p = await sonicBackend.saveLiveRecordingWavDesktop();
      if (p) onLog?.(`Saved live WAV recording to ${p}`);
      return;
    }
    const wav = buildWebRecordedWav();
    if (!wav) return;
    sonicBackend.downloadBinaryFile(`soniclet_live_${Date.now()}.wav`, wav, 'audio/wav');
    onLog?.('Downloaded recorded WAV file');
  };

  const handleOpenInWorkspace = async () => {
    if (sonicBackend.isTauri) {
      const s = await sonicBackend.loadLiveRecordingToWorkspaceDesktop(`live_${Date.now()}.wav`);
      onSummaryLoaded(s);
      return;
    }
    const wav = buildWebRecordedWav();
    if (!wav) return;
    const copy = new Uint8Array(wav.byteLength);
    copy.set(wav);
    const file = new File([copy.buffer], `live_capture_${Date.now()}.wav`, { type: 'audio/wav' });
    onOpenRecordedFile(file);
  };

  const handleDiscard = () => {
    webChunksRef.current = [];
    setHasRecordedBuffer(false);
    setRecordedSec(0);
    onLog?.('Discarded recorded live buffer');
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

        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => void (capturing ? stopMonitoring() : startMonitoring())}
            className={`px-3 py-1.5 rounded-sm text-[11.5px] font-semibold flex items-center gap-1.5 ${
              capturing
                ? 'bg-[var(--bg-surface)] border border-[var(--err)] text-[var(--err)]'
                : 'bg-[var(--accent)] text-[var(--accent-text)]'
            }`}
          >
            {capturing ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
            {capturing ? 'Stop Monitoring' : 'Start Monitoring'}
          </button>

          <button
            type="button"
            disabled={!capturing}
            onClick={() => void toggleRecording()}
            className={`px-3 py-1.5 rounded-sm text-[11.5px] font-semibold flex items-center gap-1.5 disabled:opacity-40 ${
              recording
                ? 'bg-[var(--err)] text-white'
                : 'bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--err)] text-[var(--text-primary)]'
            }`}
          >
            {recording ? <Square className="w-3 h-3" /> : <Circle className="w-3 h-3 text-[var(--err)]" />}
            {recording ? `Stop Rec (${recordedSec.toFixed(1)}s)` : 'Record'}
          </button>

          {hasRecordedBuffer && (
            <>
              <button
                type="button"
                onClick={() => void handleSaveWav()}
                className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
                Save WAV
              </button>
              <button
                type="button"
                onClick={() => void handleOpenInWorkspace()}
                className="px-2.5 py-1.5 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] text-[11px] font-semibold flex items-center gap-1"
              >
                <AudioWaveform className="w-3.5 h-3.5" />
                Open Recording in Workspace
              </button>
              <button
                type="button"
                onClick={handleDiscard}
                className="px-2 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--err)] text-[var(--text-muted)] hover:text-[var(--err)] text-[11px] flex items-center gap-1"
                title="Discard Recording"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Discard
              </button>
            </>
          )}
        </div>
      </div>

      {captureError && (
        <div
          role="alert"
          className="p-3 rounded-md border flex items-center gap-2 text-[11.5px]"
          style={{
            background: 'var(--err-soft)',
            borderColor: 'var(--err)',
            color: 'var(--text-primary)',
          }}
        >
          <AlertCircle className="w-4 h-4 shrink-0" style={{ color: 'var(--err)' }} />
          <span>{captureError}</span>
        </div>
      )}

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
        <canvas ref={canvasRef} className="w-full h-full block" />
        {!capturing && (
          <div className="absolute inset-0 flex items-center justify-center text-[12px] text-[var(--text-muted)]">
            Press Start Monitoring to stream real-time rolling STFT spectrogram from your microphone or hydrophone.
          </div>
        )}
      </div>
    </div>
  );
};
