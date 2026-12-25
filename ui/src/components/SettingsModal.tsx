import React, { useState } from 'react';
import { Calculator, Cpu, Keyboard, Palette, RotateCcw, X } from 'lucide-react';
import type { ThemeId } from '../types/soniclet';
import { STUDIO_SHORTCUTS } from './ShortcutsModal';

interface SettingsModalProps {
  open: boolean;
  theme: ThemeId;
  ramLimitMb: number;
  onChangeTheme: (t: ThemeId) => void;
  onChangeRamLimitMb: (mb: number) => void;
  onResetDefaults: () => void;
  onClose: () => void;
}

const THEMES: { id: ThemeId; name: string; desc: string; swatch: [string, string, string] }[] = [
  {
    id: 'obsidian',
    name: 'Obsidian Studio',
    desc: 'Default dark mastering slate with calm ocean cyan accent',
    swatch: ['#0A0D12', '#11161F', '#38BDF8'],
  },
  {
    id: 'ocean',
    name: 'Deep Ocean',
    desc: 'Abyssal marine navy with bioluminescent teal accent',
    swatch: ['#07131E', '#0D1E2E', '#2DD4BF'],
  },
  {
    id: 'daylight',
    name: 'Daylight Print',
    desc: 'High-contrast light studio theme for publications & sunlight',
    swatch: ['#F8FAFC', '#FFFFFF', '#0284C7'],
  },
  {
    id: 'night',
    name: 'Ship Bridge Night-Watch',
    desc: 'Dark-adapted crimson/amber palette for bridge & field watches',
    swatch: ['#0B0707', '#160D0D', '#F59E0B'],
  },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  theme,
  ramLimitMb,
  onChangeTheme,
  onChangeRamLimitMb,
  onResetDefaults,
  onClose,
}) => {
  const [vpp, setVpp] = useState('2.0');
  const [mvPa, setMvPa] = useState('0.251');

  if (!open) return null;

  const vPeak = (Number(vpp) || 0) / 2;
  const sensDb = Number(mvPa) > 0 ? 20 * Math.log10((Number(mvPa) * 1e-3) / 1e6) : -172;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl max-h-[86vh] rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Studio Settings"
      >
        <div className="h-11 px-4 border-b border-[var(--border)] flex items-center justify-between">
          <span className="text-[13px] font-semibold text-[var(--text-primary)]">
            Studio Settings &amp; Preferences
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onResetDefaults}
              className="px-2.5 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--warn)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-1"
              title="Reset Theme, DSP, Calibration & RAM Cache Budget to Defaults"
            >
              <RotateCcw className="w-3 h-3" />
              Reset to Defaults
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close settings"
              className="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-5">
          {/* 4 Refined Themes */}
          <section className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <Palette className="w-3.5 h-3.5 text-[var(--accent)]" />
              Appearance Theme
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {THEMES.map((t) => {
                const active = theme === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => onChangeTheme(t.id)}
                    className={`p-3 rounded-md border text-left transition-colors ${
                      active
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[12px] font-semibold text-[var(--text-primary)]">
                        {t.name}
                      </span>
                      <div className="flex items-center gap-1">
                        {t.swatch.map((hex) => (
                          <span
                            key={hex}
                            className="w-3 h-3 rounded-full border border-[var(--border-strong)]"
                            style={{ background: hex }}
                          />
                        ))}
                      </div>
                    </div>
                    <p className="text-[11px] text-[var(--text-muted)] m-0">{t.desc}</p>
                  </button>
                );
              })}
            </div>
          </section>

          {/* User-Configurable RAM Cache Budget */}
          <section className="space-y-2 pt-3 border-t border-[var(--border)]">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                <Cpu className="w-3.5 h-3.5 text-[var(--accent)]" />
                LRU Spectrogram Tile Cache Budget
              </span>
              <span className="font-mono-num text-[12px] text-[var(--accent)]">
                {ramLimitMb >= 1024 ? `${(ramLimitMb / 1024).toFixed(1)} GB` : `${ramLimitMb} MB`}
              </span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={512}
              max={32768}
              step={512}
              value={ramLimitMb}
              onChange={(e) => onChangeRamLimitMb(Number(e.target.value))}
            />
            <div className="flex justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
              <span>512 MB (Low-RAM Laptop)</span>
              <span>4 GB (Default)</span>
              <span>32 GB (Workstation)</span>
            </div>
          </section>

          {/* Calibration Unit Converter */}
          <section className="space-y-2 pt-3 border-t border-[var(--border)]">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <Calculator className="w-3.5 h-3.5 text-[var(--accent)]" />
              Calibration Unit Converter (ISO 18405)
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--text-secondary)] block">
                  ADC Full-Scale V_pp → V_peak
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    step={0.1}
                    value={vpp}
                    onChange={(e) => setVpp(e.target.value)}
                    className="w-24 bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[12px] text-[var(--text-primary)]"
                  />
                  <span className="font-mono-num text-[12px] text-[var(--accent)]">
                    = {vPeak.toFixed(3)} V_peak
                  </span>
                </div>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--text-secondary)] block">
                  Hydrophone mV/Pa → dB re 1 V/μPa
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    step={0.01}
                    value={mvPa}
                    onChange={(e) => setMvPa(e.target.value)}
                    className="w-24 bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[12px] text-[var(--text-primary)]"
                  />
                  <span className="font-mono-num text-[12px] text-[var(--accent)]">
                    = {sensDb.toFixed(2)} dB
                  </span>
                </div>
              </div>
            </div>
          </section>

          {/* Keyboard Shortcuts */}
          <section className="space-y-2 pt-3 border-t border-[var(--border)]">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <Keyboard className="w-3.5 h-3.5 text-[var(--accent)]" />
              Keyboard Shortcuts
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
              {STUDIO_SHORTCUTS.map(([keys, desc]) => (
                <div
                  key={keys}
                  className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px]"
                >
                  <span className="text-[var(--text-secondary)]">{desc}</span>
                  <kbd className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-app)] border border-[var(--border-strong)] font-mono-num text-[10px] text-[var(--text-primary)] shrink-0">
                    {keys}
                  </kbd>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
