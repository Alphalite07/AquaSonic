import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Download,
  FolderOpen,
  Play,
  RotateCcw,
  Save,
  Sliders,
  X,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import {
  buildDefaultDetectorParams,
  getDetectorSchema,
  type DetectorParamField,
} from '../data/detectorSchemas';

interface DetectorConfigDrawerProps {
  open: boolean;
  detectorId: string;
  params: Record<string, number | boolean | string>;
  running: boolean;
  onChangeParams: (next: Record<string, number | boolean | string>) => void;
  onClose: () => void;
  onRun: () => void;
  onExportTpws?: () => void;
}

export const DetectorConfigDrawer: React.FC<DetectorConfigDrawerProps> = ({
  open,
  detectorId,
  params,
  running,
  onChangeParams,
  onClose,
  onRun,
  onExportTpws,
}) => {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [guidedCsvText, setGuidedCsvText] = useState('');
  const loadInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const schema = getDetectorSchema(detectorId);

  const setField = (key: string, val: number | boolean | string) => {
    onChangeParams({ ...params, [key]: val });
  };

  const handleSaveJson = () => {
    const payload = {
      detector_id: detectorId,
      soniclet_version: '1.0.0',
      params,
    };
    sonicBackend.downloadTextFile(
      `soniclet_${detectorId}_params.json`,
      JSON.stringify(payload, null, 2),
      'application/json',
    );
  };

  const handleLoadJson = (file: File) => {
    void file.text().then((txt) => {
      try {
        const parsed = JSON.parse(txt) as { params?: Record<string, number | boolean | string> } & Record<string, number | boolean | string>;
        const obj = parsed.params && typeof parsed.params === 'object' ? parsed.params : parsed;
        onChangeParams({ ...buildDefaultDetectorParams(detectorId), ...obj });
      } catch (err) {
        sonicBackend.reportError('LoadDetectorParams', err);
      }
    });
  };

  const applyGuidedCsv = (raw: string) => {
    setGuidedCsvText(raw);
    const wins: Array<[number, number]> = [];
    for (const line of raw.split(/\r?\n/)) {
      const parts = line.trim().split(/[,\t\s]+/);
      if (parts.length >= 2) {
        const s = Number(parts[0]);
        const e = Number(parts[1]);
        if (Number.isFinite(s) && Number.isFinite(e) && e > s) {
          wins.push([s, e]);
        }
      }
    }
    const next: Record<string, unknown> = { ...params };
    if (wins.length > 0) {
      next.guided_windows = wins;
    } else {
      delete next.guided_windows;
    }
    onChangeParams(next as Record<string, number | boolean | string>);
  };

  const renderField = (field: DetectorParamField) => {
    const val = params[field.key] ?? field.defaultValue;
    if (field.kind === 'boolean') {
      return (
        <label
          key={field.key}
          className="flex items-center justify-between gap-2 py-1 px-2 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] cursor-pointer text-[11px]"
        >
          <span className="text-[var(--text-primary)]">{field.label}</span>
          <input
            type="checkbox"
            checked={Boolean(val)}
            onChange={(e) => setField(field.key, e.target.checked)}
            className="accent-[var(--accent)]"
          />
        </label>
      );
    }
    if (field.kind === 'select' && field.options) {
      return (
        <label key={field.key} className="block space-y-1 text-[11px]">
          <span className="text-[var(--text-muted)] text-[10px]">{field.label}</span>
          <select
            value={String(val)}
            onChange={(e) => setField(field.key, e.target.value)}
            className="w-full px-2 py-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
          >
            {field.options.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
      );
    }
    return (
      <label key={field.key} className="block space-y-0.5 text-[11px]">
        <div className="flex items-center justify-between text-[10px] text-[var(--text-muted)]">
          <span>{field.label}</span>
          {field.unit && <span className="font-mono-num">{field.unit}</span>}
        </div>
        <input
          type="number"
          value={Number(val)}
          min={field.min}
          max={field.max}
          step={field.step ?? 'any'}
          onChange={(e) => {
            const n = Number(e.target.value);
            if (Number.isFinite(n)) setField(field.key, n);
          }}
          className="w-full px-2 py-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
        />
      </label>
    );
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/50 flex justify-end" onClick={onClose}>
      <div
        className="w-full max-w-md h-full bg-[var(--bg-surface)] border-l border-[var(--border-strong)] shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-[var(--border)] flex items-start justify-between gap-2 bg-[var(--bg-elevated)]">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 text-[13px] font-semibold text-[var(--text-primary)]">
              <Sliders className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
              <span className="truncate">{schema.title}</span>
            </div>
            <div className="text-[10px] text-[var(--text-muted)] mt-0.5 truncate">
              {schema.basis}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            title="Close Configuration"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Save / Load / Reset Strip */}
        <div className="px-4 py-2 border-b border-[var(--border)] flex items-center gap-1.5 bg-[var(--bg-surface)] text-[11px]">
          <button
            type="button"
            onClick={handleSaveJson}
            className="px-2 py-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] flex items-center gap-1"
          >
            <Save className="w-3 h-3 text-[var(--accent)]" />
            Save Params (.json)
          </button>
          <button
            type="button"
            onClick={() => loadInputRef.current?.click()}
            className="px-2 py-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] flex items-center gap-1"
          >
            <FolderOpen className="w-3 h-3 text-[var(--accent)]" />
            Load Params (.json)
          </button>
          <input
            ref={loadInputRef}
            type="file"
            accept=".json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleLoadJson(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => onChangeParams(buildDefaultDetectorParams(detectorId))}
            className="ml-auto px-2 py-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--warn)] flex items-center gap-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            <RotateCcw className="w-3 h-3" />
            Defaults
          </button>
        </div>

        {/* Scrollable 2-Tier Config Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* Tier 1: Commonly-Modified */}
          <div className="p-3 rounded-md bg-[var(--bg-app)] border border-[var(--border)] space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--accent)]">
              Commonly-Modified Parameters
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              {schema.commonlyModified.map(renderField)}
            </div>
          </div>

          {/* Tier 2: Collapsible Modify with Caution (Advanced) */}
          <div className="rounded-md bg-[var(--bg-app)] border border-[var(--border)] overflow-hidden">
            <button
              type="button"
              onClick={() => setShowAdvanced(!showAdvanced)}
              className="w-full px-3 py-2 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[var(--warn)] hover:bg-[var(--bg-hover)]"
            >
              <span>Modify with Caution (Advanced)</span>
              {showAdvanced ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </button>
            {showAdvanced && (
              <div className="p-3 pt-1 border-t border-[var(--border)] space-y-3">
                <div className="grid grid-cols-2 gap-2.5">
                  {schema.advanced.map(renderField)}
                </div>
                {schema.supportsTpws && (
                  <label className="block space-y-1 text-[11px]">
                    <span className="text-[10px] text-[var(--text-muted)]">
                      Guided Detection Windows CSV (optional `start_sec,end_sec` per line)
                    </span>
                    <textarea
                      rows={3}
                      value={guidedCsvText}
                      onChange={(e) => applyGuidedCsv(e.target.value)}
                      placeholder="0.0, 10.0&#10;25.0, 45.0"
                      className="w-full px-2 py-1.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    />
                  </label>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Footer Actions */}
        <div className="px-4 py-3 border-t border-[var(--border)] bg-[var(--bg-elevated)] flex items-center justify-between gap-2">
          {schema.supportsTpws && onExportTpws ? (
            <button
              type="button"
              onClick={onExportTpws}
              className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] font-medium flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
              Export TPWS1.mat
            </button>
          ) : (
            <span className="text-[10px] text-[var(--text-muted)]">
              1-to-1 wired to Rust engine &amp; CLI
            </span>
          )}
          <button
            type="button"
            disabled={running}
            onClick={() => {
              onClose();
              onRun();
            }}
            className="px-3.5 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1.5 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'Running...' : 'Run Detector'}
          </button>
        </div>
      </div>
    </div>
  );
};
