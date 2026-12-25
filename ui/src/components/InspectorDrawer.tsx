import React, { useState } from 'react';
import {
  AlertTriangle,
  Calculator,
  ChevronDown,
  ChevronRight,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import type {
  AudioSummary,
  CalibrationState,
  ColormapId,
  DspParams,
  RegionalPresetPack,
  SpeciesPreset,
} from '../types/soniclet';

interface InspectorDrawerProps {
  open: boolean;
  summary?: AudioSummary | null;
  params: DspParams;
  calibration: CalibrationState;
  activePack: RegionalPresetPack;
  activeSpecies: SpeciesPreset | null;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeCalibration: (patch: Partial<CalibrationState>) => void;
  onLoadTfFile?: (name: string, text: string) => void;
  onClearTfFile?: () => void;
  onApplySpecies: (preset: SpeciesPreset) => void;
}

const COLORMAPS: { id: ColormapId; label: string }[] = [
  { id: 'viridis', label: 'Viridis' },
  { id: 'magma', label: 'Magma' },
  { id: 'inferno', label: 'Inferno' },
  { id: 'plasma', label: 'Plasma' },
  { id: 'ocean', label: 'Ocean' },
  { id: 'grayscale', label: 'Grayscale' },
  { id: 'inverted_gray', label: 'Inverted Gray' },
];

const SliderField: React.FC<{
  label: string;
  readout: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  onChange: (v: number) => void;
}> = ({ label, readout, min, max, step = 1, value, onChange }) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-[var(--text-secondary)]">{label}</span>
      <span className="font-mono-num text-[var(--text-primary)]">{readout}</span>
    </div>
    <input
      type="range"
      className="studio-slider"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    />
  </div>
);

export const InspectorDrawer: React.FC<InspectorDrawerProps> = ({
  open,
  summary,
  params,
  calibration,
  activePack,
  activeSpecies,
  onChangeParams,
  onChangeCalibration,
  onLoadTfFile,
  onClearTfFile,
  onApplySpecies,
}) => {
  const [showConverter, setShowConverter] = useState(false);
  const [vppInput, setVppInput] = useState('2.0');
  const [mvPaInput, setMvPaInput] = useState('0.251');

  if (!open) return null;

  const vPeakFromVpp = (Number(vppInput) || 0) / 2;
  const dbFromMvPa =
    Number(mvPaInput) > 0 ? 20 * Math.log10((Number(mvPaInput) * 1e-3) / 1e6) : -172.0;

  return (
    <aside className="w-[276px] shrink-0 h-full border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col overflow-hidden">
      <div className="h-9 shrink-0 px-3 border-b border-[var(--border)] flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          <SlidersHorizontal className="w-3.5 h-3.5 text-[var(--accent)]" />
          Context Inspector
        </div>
        <span className="text-[10px] font-mono-num text-[var(--text-muted)]">Ctrl+B</span>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3 space-y-4">
        {/* Automatic Coastal Reef Health & Shrimp Advisor Banner */}
        {(activeSpecies?.recommend_shrimp_veto ||
          summary?.recommendedShrimpVeto ||
          (summary?.excessKurtosis2To20kHz !== undefined && summary.excessKurtosis2To20kHz > 0)) && (
          <div
            className={`p-2.5 rounded-md border space-y-1.5 ${
              (activeSpecies?.recommend_shrimp_veto || summary?.recommendedShrimpVeto) &&
              !params.shrimpVetoEnabled
                ? 'border-[var(--warn)]/40 bg-[var(--warn)]/10'
                : 'border-[var(--border)] bg-[var(--bg-elevated)]'
            }`}
            title="Broadband 2–200 kHz snapping-shrimp cavitation physics & 2–10 kHz LF anchor preserving NBHF cetacean clicks (Au & Banks 1998, JASA 103(1); Versluis et al. 2000, Science 289)."
          >
            <div className="flex items-center justify-between gap-1.5 text-[11px] font-semibold text-[var(--warn)]">
              <span className="flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                Coastal Reef Health Advisor
              </span>
              {params.shrimpVetoEnabled && (
                <span className="text-[9.5px] font-mono-num px-1.5 py-0.5 rounded-xs bg-[var(--ok)]/15 text-[var(--ok)]">
                  VETO ON
                </span>
              )}
            </div>
            {summary &&
              (summary.excessKurtosis2To20kHz !== undefined || summary.snapsPerMin !== undefined) && (
                <div className="grid grid-cols-2 gap-1.5 pt-0.5 text-[10px] font-mono-num">
                  <div className="px-1.5 py-1 rounded-xs bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[var(--text-muted)] text-[9px]">2–20 kHz κ</div>
                    <div className="text-[var(--text-primary)] font-semibold">
                      {(summary.excessKurtosis2To20kHz ?? 0).toFixed(2)}
                    </div>
                  </div>
                  <div className="px-1.5 py-1 rounded-xs bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[var(--text-muted)] text-[9px]">Snap Rate</div>
                    <div className="text-[var(--text-primary)] font-semibold">
                      {(summary.snapsPerMin ?? 0).toFixed(1)} /min
                    </div>
                  </div>
                </div>
              )}
            {!params.shrimpVetoEnabled &&
              (activeSpecies?.recommend_shrimp_veto || summary?.recommendedShrimpVeto) && (
                <>
                  <p className="text-[11px] text-[var(--text-secondary)] leading-snug">
                    {summary?.recommendedShrimpVeto
                      ? 'High 2–20 kHz impulsive reef activity detected (Au & Banks 1998; Versluis et al. 2000). Enable impulse veto to suppress false alarms.'
                      : `${activeSpecies?.common_name} occurs in tropical snapping-shrimp habitat. Enable impulse veto to suppress broadband false alarms.`}
                  </p>
                  <button
                    type="button"
                    onClick={() => onChangeParams({ shrimpVetoEnabled: true })}
                    className="w-full py-1 rounded-sm bg-[var(--warn)] text-[#1A1002] text-[11px] font-semibold hover:opacity-90"
                  >
                    Enable Snapping-Shrimp Veto
                  </button>
                </>
              )}
          </div>
        )}

        {/* GPU Spectrogram Display */}
        <section className="space-y-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Display & GPU Colormap
          </div>
          <SliderField
            label="Min dB"
            readout={`${params.minDb.toFixed(0)} dB`}
            min={-140}
            max={120}
            value={params.minDb}
            onChange={(v) => onChangeParams({ minDb: Math.min(params.maxDb - 10, v) })}
          />
          <SliderField
            label="Max dB"
            readout={`${params.maxDb.toFixed(0)} dB`}
            min={-100}
            max={160}
            value={params.maxDb}
            onChange={(v) => onChangeParams({ maxDb: Math.max(params.minDb + 10, v) })}
          />
          <SliderField
            label="Brightness"
            readout={params.brightness.toFixed(2)}
            min={-0.5}
            max={0.5}
            step={0.02}
            value={params.brightness}
            onChange={(v) => onChangeParams({ brightness: v })}
          />
          <SliderField
            label="Contrast"
            readout={`${params.contrast.toFixed(2)}×`}
            min={0.5}
            max={2.5}
            step={0.05}
            value={params.contrast}
            onChange={(v) => onChangeParams({ contrast: v })}
          />

          <div className="grid grid-cols-2 gap-2 pt-1">
            <label className="space-y-1">
              <span className="text-[11px] text-[var(--text-secondary)] block">Colormap</span>
              <select
                value={params.colormap}
                onChange={(e) => onChangeParams({ colormap: e.target.value as ColormapId })}
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
              >
                {COLORMAPS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-[11px] text-[var(--text-secondary)] block">Harmonics</span>
              <select
                value={params.harmonics}
                onChange={(e) => onChangeParams({ harmonics: Number(e.target.value) })}
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
              >
                <option value={0}>Off</option>
                <option value={1}>1× Cursor</option>
                <option value={2}>1×–2×</option>
                <option value={3}>1×–3×</option>
                <option value={4}>1×–4×</option>
                <option value={5}>1×–5×</option>
              </select>
            </label>
          </div>

          <label className="flex items-center justify-between pt-1 cursor-pointer">
            <span className="text-[11px] text-[var(--text-secondary)]">Log Frequency Axis</span>
            <input
              type="checkbox"
              checked={params.logFreq}
              onChange={(e) => onChangeParams({ logFreq: e.target.checked })}
              className="accent-[var(--accent)]"
            />
          </label>
        </section>

        {/* STFT Parameters */}
        <section className="space-y-2.5 pt-3 border-t border-[var(--border)]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            STFT & Windowing
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-[11px] text-[var(--text-secondary)] block">NFFT</span>
              <select
                value={params.nfft}
                onChange={(e) => {
                  const n = Number(e.target.value);
                  onChangeParams({ nfft: n, winLen: Math.min(params.winLen, n) });
                }}
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] font-mono-num text-[var(--text-primary)] outline-none"
              >
                {[256, 512, 1024, 2048, 4096].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-[11px] text-[var(--text-secondary)] block">Window</span>
              <select
                value={params.windowType}
                onChange={(e) =>
                  onChangeParams({ windowType: e.target.value as DspParams['windowType'] })
                }
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none"
              >
                <option value="hann">Hann</option>
                <option value="hamming">Hamming</option>
                <option value="blackman">Blackman</option>
                <option value="blackman_harris">Blackman-Harris</option>
                <option value="kaiser">Kaiser</option>
              </select>
            </label>
          </div>
          <SliderField
            label="Window Length"
            readout={`${params.winLen} smp`}
            min={128}
            max={params.nfft}
            step={64}
            value={params.winLen}
            onChange={(v) => onChangeParams({ winLen: v })}
          />
          <SliderField
            label="Overlap"
            readout={`${params.overlapPct}%`}
            min={0}
            max={90}
            step={5}
            value={params.overlapPct}
            onChange={(v) => onChangeParams({ overlapPct: v })}
          />
          <div className="space-y-1 pt-1">
            <span className="text-[11px] text-[var(--text-secondary)] block">
              Welch PSD Averaging
            </span>
            <div className="grid grid-cols-2 gap-1 p-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <button
                type="button"
                onClick={() => onChangeParams({ welchMode: 'mean' })}
                className={`py-1 px-1.5 rounded-xs text-[10.5px] font-medium transition-colors ${
                  params.welchMode === 'mean'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
                title="Classical arithmetic mean across periodograms (ISO 18405 / SciPy / Triton)"
              >
                ISO Mean
              </button>
              <button
                type="button"
                onClick={() => onChangeParams({ welchMode: 'median' })}
                className={`py-1 px-1.5 rounded-xs text-[10.5px] font-medium transition-colors ${
                  params.welchMode === 'median'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
                title="Unbiased median / ln(2) (+1.59 dB correction) — immune to snapping-shrimp transients"
              >
                Median (+1.59 dB)
              </button>
            </div>
          </div>
        </section>

        {/* Active DSP Pipeline Toggles */}
        <section className="space-y-2 pt-3 border-t border-[var(--border)]">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Signal Conditioning
            </span>
            {params.bypassFilters && (
              <span className="text-[10px] font-mono-num text-[var(--warn)]">BYPASSED</span>
            )}
          </div>

          <label className="flex items-center justify-between p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] cursor-pointer">
            <span className="flex items-center gap-2 text-[11px] text-[var(--text-primary)]">
              <span
                className="w-2 h-2 rounded-full"
                style={{
                  background:
                    params.filterEnabled && !params.bypassFilters ? 'var(--ok)' : 'var(--border-strong)',
                }}
              />
              Zero-Phase Filter
            </span>
            <input
              type="checkbox"
              checked={params.filterEnabled}
              onChange={(e) => onChangeParams({ filterEnabled: e.target.checked })}
              className="accent-[var(--accent)]"
            />
          </label>
          {params.filterEnabled && (
            <div className="grid grid-cols-2 gap-1.5 pl-1">
              <label className="text-[10px] text-[var(--text-muted)]">
                Low (Hz)
                <input
                  type="number"
                  value={params.filterLowHz}
                  onChange={(e) => onChangeParams({ filterLowHz: Math.max(1, Number(e.target.value)) })}
                  className="mt-0.5 w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                />
              </label>
              <label className="text-[10px] text-[var(--text-muted)]">
                High (Hz)
                <input
                  type="number"
                  value={params.filterHighHz}
                  onChange={(e) => onChangeParams({ filterHighHz: Math.max(10, Number(e.target.value)) })}
                  className="mt-0.5 w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                />
              </label>
            </div>
          )}

          <label className="flex items-center justify-between p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] cursor-pointer">
            <span className="flex items-center gap-2 text-[11px] text-[var(--text-primary)]">
              <span
                className="w-2 h-2 rounded-full"
                style={{
                  background:
                    params.shrimpVetoEnabled && !params.bypassFilters
                      ? 'var(--ok)'
                      : 'var(--border-strong)',
                }}
              />
              Snapping-Shrimp Veto
            </span>
            <input
              type="checkbox"
              checked={params.shrimpVetoEnabled}
              onChange={(e) => onChangeParams({ shrimpVetoEnabled: e.target.checked })}
              className="accent-[var(--accent)]"
            />
          </label>

          <label className="flex items-center justify-between p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] cursor-pointer">
            <span className="flex items-center gap-2 text-[11px] text-[var(--text-primary)]">
              <span
                className="w-2 h-2 rounded-full"
                style={{
                  background:
                    params.denoiseEnabled && !params.bypassFilters
                      ? 'var(--ok)'
                      : 'var(--border-strong)',
                }}
              />
              Spectral Gating Denoise
            </span>
            <input
              type="checkbox"
              checked={params.denoiseEnabled}
              onChange={(e) => onChangeParams({ denoiseEnabled: e.target.checked })}
              className="accent-[var(--accent)]"
            />
          </label>
          {params.denoiseEnabled && (
            <SliderField
              label="Denoise Strength"
              readout={`${Math.round(params.denoiseStrength * 100)}%`}
              min={0.1}
              max={1.0}
              step={0.05}
              value={params.denoiseStrength}
              onChange={(v) => onChangeParams({ denoiseStrength: v })}
            />
          )}
        </section>

        {/* Calibration (.tf / ISO 18405) + Inline Unit Converter */}
        <section className="space-y-2 pt-3 border-t border-[var(--border)]">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <span
                className="w-2 h-2 rounded-full"
                style={{ background: calibration.enabled ? 'var(--ok)' : 'var(--border-strong)' }}
              />
              ISO 18405 Calibration
            </span>
            <input
              type="checkbox"
              checked={calibration.enabled}
              onChange={(e) => onChangeCalibration({ enabled: e.target.checked })}
              className="accent-[var(--accent)]"
            />
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <label className="text-[10px] text-[var(--text-muted)]">
              Sens (dB)
              <input
                type="number"
                step={0.5}
                value={calibration.hydrophoneSensDb}
                onChange={(e) => onChangeCalibration({ hydrophoneSensDb: Number(e.target.value) })}
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              />
            </label>
            <label className="text-[10px] text-[var(--text-muted)]">
              Gain (dB)
              <input
                type="number"
                step={1}
                value={calibration.preampGainDb}
                onChange={(e) => onChangeCalibration({ preampGainDb: Number(e.target.value) })}
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              />
            </label>
            <label className="text-[10px] text-[var(--text-muted)]">
              V_peak (V)
              <input
                type="number"
                step={0.1}
                min={0.01}
                value={calibration.vPeakFullScale}
                onChange={(e) =>
                  onChangeCalibration({ vPeakFullScale: Math.max(0.01, Number(e.target.value)) })
                }
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              />
            </label>
          </div>

          <div className="flex items-center gap-1.5">
            <label className="flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-sm border border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] text-[11px] text-[var(--text-secondary)] cursor-pointer truncate">
              <Upload className="w-3 h-3 shrink-0" />
              <span className="truncate">
                {calibration.tfFileName ? `.tf: ${calibration.tfFileName}` : 'Load Triton .tf Curve'}
              </span>
              <input
                type="file"
                accept=".tf,.txt,.csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) {
                    void f.text().then((text) => {
                      if (onLoadTfFile) {
                        onLoadTfFile(f.name, text);
                      } else {
                        onChangeCalibration({
                          enabled: true,
                          tfFileName: f.name,
                          tfText: text,
                          standard: 'Triton .tf',
                        });
                      }
                    });
                  }
                }}
              />
            </label>
            {(calibration.tfFileName || calibration.enabled) && (
              <button
                type="button"
                onClick={() => {
                  if (onClearTfFile) {
                    onClearTfFile();
                  } else {
                    onChangeCalibration({
                      enabled: false,
                      tfFileName: null,
                      tfText: null,
                      standard: 'Uncalibrated (dBFS)',
                    });
                  }
                }}
                className="px-2 py-1 rounded-sm border border-[var(--border)] bg-[var(--bg-elevated)] hover:border-[var(--err)] hover:text-[var(--err)] text-[11px] text-[var(--text-muted)] shrink-0"
                title="Unload .tf curve & reset to Uncalibrated (dBFS)"
              >
                Unload
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={() => setShowConverter(!showConverter)}
            className="w-full flex items-center justify-between text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] pt-0.5"
          >
            <span className="flex items-center gap-1">
              <Calculator className="w-3 h-3" />
              Unit Converter (V_pp / mV/Pa)
            </span>
            {showConverter ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
          </button>

          {showConverter && (
            <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] space-y-2 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-muted)]">V_pp</span>
                <input
                  type="number"
                  value={vppInput}
                  onChange={(e) => setVppInput(e.target.value)}
                  className="w-16 bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[11px]"
                />
                <span className="font-mono-num text-[var(--accent)]">→ {vPeakFromVpp.toFixed(2)} V_pk</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-muted)]">mV/Pa</span>
                <input
                  type="number"
                  step={0.01}
                  value={mvPaInput}
                  onChange={(e) => setMvPaInput(e.target.value)}
                  className="w-16 bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[11px]"
                />
                <span className="font-mono-num text-[var(--accent)]">→ {dbFromMvPa.toFixed(1)} dB</span>
              </div>
            </div>
          )}
        </section>

        {/* Regional Species Presets Quick-Apply */}
        <section className="space-y-2 pt-3 border-t border-[var(--border)]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            {activePack.short_name} Species Presets
          </div>
          <div className="space-y-1">
            {activePack.presets.map((p) => {
              const selected = activeSpecies?.id === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onApplySpecies(p)}
                  className={`w-full text-left px-2 py-1.5 rounded-sm border transition-colors ${
                    selected
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="text-[11px] font-medium text-[var(--text-primary)] truncate">
                    {p.common_name}
                  </div>
                  <div className="flex items-center justify-between text-[10px] text-[var(--text-muted)] font-mono-num">
                    <span className="italic truncate">{p.scientific_name}</span>
                    <span className="shrink-0 ml-1">
                      {p.low_freq_hz >= 1000 ? `${(p.low_freq_hz / 1000).toFixed(1)}k` : p.low_freq_hz}–
                      {p.high_freq_hz >= 1000 ? `${(p.high_freq_hz / 1000).toFixed(0)}k` : p.high_freq_hz} Hz
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>
    </aside>
  );
};
