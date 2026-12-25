import React, { useState } from 'react';
import { AudioWaveform, FolderOpen, ShieldCheck, Upload } from 'lucide-react';
import { DEMO_CLIPS } from '../data/presets';

interface WelcomeViewProps {
  onOpenFile: (file: File) => void;
  onOpenNativeDialog: () => void;
  onLoadDemo: (index: 1 | 2 | 3) => void;
  onRunSelfTest: () => void;
  isTauri: boolean;
}

export const WelcomeView: React.FC<WelcomeViewProps> = ({
  onOpenFile,
  onOpenNativeDialog,
  onLoadDemo,
  onRunSelfTest,
  isTauri,
}) => {
  const [dragOver, setDragOver] = useState(false);

  return (
    <div
      className="w-full h-full overflow-y-auto flex flex-col items-center justify-center px-6 py-8 bg-[var(--bg-app)]"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        const file = e.dataTransfer.files?.[0];
        if (file) onOpenFile(file);
      }}
    >
      <div className="w-full max-w-4xl flex flex-col items-center">
        {/* Centered Logo & Subtle Drag-and-Drop Ring */}
        <div
          className={`flex flex-col items-center text-center px-8 py-6 rounded-xl border transition-colors mb-7 w-full max-w-xl ${
            dragOver
              ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
              : 'border-[var(--border)] bg-[var(--bg-surface)]/50'
          }`}
        >
          <img
            src="./assets/logo.svg"
            alt="Soniclet"
            className="w-14 h-14 mb-3 select-none"
          />
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)] m-0">
            Soniclet
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] mt-1 mb-0 max-w-md">
            Minimalist Pro Bioacoustic &amp; Underwater Acoustics Studio · ISO 18405 Metrology ·
            120 FPS WebGL2 DSP
          </p>
          <div className="mt-3 inline-flex items-center gap-1.5 text-[11px] text-[var(--text-muted)] font-mono-num">
            <Upload className="w-3.5 h-3.5 text-[var(--accent)]" />
            Drop WAV, FLAC, OGG, XWAV, LTSA, SUD, or Triton .tf anywhere
          </div>
        </div>

        {/* 3 Exact Equal-Height Monochrome Slate Cards with Bottom-Aligned Buttons */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 w-full items-stretch">
          {/* Card 1: Open Audio / LTSA / .tf */}
          <div className="flex flex-col justify-between p-5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border)] min-h-[216px]">
            <div>
              <div className="w-8 h-8 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] flex items-center justify-center mb-3">
                <FolderOpen className="w-4 h-4 text-[var(--accent)]" />
              </div>
              <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
                Open Audio / LTSA / .tf
              </h2>
              <p className="text-[12px] text-[var(--text-muted)] mt-1.5 leading-relaxed">
                Stream multi-GB WAV, FLAC, XWAV, SoundTrap SUD, HARP LTSA, or calibrated hydrophone
                transfer functions with zero memory bloat.
              </p>
            </div>
            <div className="pt-4 mt-2">
              {isTauri ? (
                <button
                  type="button"
                  onClick={onOpenNativeDialog}
                  className="w-full h-9 rounded-md bg-[var(--accent)] text-[var(--accent-text)] text-[12px] font-semibold hover:opacity-90 transition-opacity"
                >
                  Open Recording...
                </button>
              ) : (
                <label className="w-full h-9 rounded-md bg-[var(--accent)] text-[var(--accent-text)] text-[12px] font-semibold hover:opacity-90 transition-opacity flex items-center justify-center cursor-pointer">
                  Open Local File...
                  <input
                    type="file"
                    accept=".wav,.flac,.ogg,.mp3,.xwav,.ltsa,.sud,.hrp"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onOpenFile(f);
                    }}
                  />
                </label>
              )}
            </div>
          </div>

          {/* Card 2: Load Real Demo Clip */}
          <div className="flex flex-col justify-between p-5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border)] min-h-[216px]">
            <div>
              <div className="w-8 h-8 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] flex items-center justify-center mb-3">
                <AudioWaveform className="w-4 h-4 text-[var(--accent)]" />
              </div>
              <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
                Load Real Demo Clip
              </h2>
              <p className="text-[12px] text-[var(--text-muted)] mt-1.5 leading-relaxed">
                Launch immediately with bundled DCLDE odontocete whistles, Cape Cod stereo baleen
                whales, or scikit-maad forest bird chorus.
              </p>
            </div>
            <div className="pt-4 mt-2 grid grid-cols-3 gap-1.5">
              {DEMO_CLIPS.map((clip) => (
                <button
                  key={clip.index}
                  type="button"
                  onClick={() => onLoadDemo(clip.index)}
                  className="h-9 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] hover:border-[var(--accent)] text-[11px] font-medium text-[var(--text-primary)] transition-colors truncate px-1.5"
                  title={clip.title}
                >
                  {clip.index === 1 ? 'Dolphin' : clip.index === 2 ? 'Whale 2ch' : 'Birds'}
                </button>
              ))}
            </div>
          </div>

          {/* Card 3: Run Live 10-Check Self-Test */}
          <div className="flex flex-col justify-between p-5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border)] min-h-[216px]">
            <div>
              <div className="w-8 h-8 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] flex items-center justify-center mb-3">
                <ShieldCheck className="w-4 h-4 text-[var(--accent)]" />
              </div>
              <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
                Run Live 10-Check Self-Test
              </h2>
              <p className="text-[12px] text-[var(--text-muted)] mt-1.5 leading-relaxed">
                Verify Parseval FFT conservation, SciPy PSD parity, ISO 18405 calibration, HMS, and
                WebGL2 float texture integrity right now.
              </p>
            </div>
            <div className="pt-4 mt-2">
              <button
                type="button"
                onClick={onRunSelfTest}
                className="w-full h-9 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] hover:border-[var(--accent)] text-[12px] font-semibold text-[var(--text-primary)] transition-colors"
              >
                Run 10-Check Verification
              </button>
            </div>
          </div>
        </div>

        <div className="mt-6 text-[11px] text-[var(--text-muted)] font-mono-num">
          v1.0.0 · 100% Offline Typography · Press Ctrl+K for Command Palette
        </div>
      </div>
    </div>
  );
};
