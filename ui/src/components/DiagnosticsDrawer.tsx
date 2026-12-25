import React from 'react';
import { Trash2, X } from 'lucide-react';
import type { DiagnosticEntry } from '../types/soniclet';

interface DiagnosticsDrawerProps {
  open: boolean;
  entries: DiagnosticEntry[];
  onClear: () => void;
  onClose: () => void;
}

export const DiagnosticsDrawer: React.FC<DiagnosticsDrawerProps> = ({
  open,
  entries,
  onClear,
  onClose,
}) => {
  if (!open) return null;

  return (
    <div className="h-44 shrink-0 border-t border-[var(--border-strong)] bg-[var(--bg-surface)] flex flex-col">
      <div className="h-8 px-3 border-b border-[var(--border)] flex items-center justify-between">
        <span className="text-[11px] font-medium text-[var(--text-primary)]">
          Diagnostics & Telemetry Console ({entries.length})
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onClear}
            className="px-2 py-0.5 rounded-sm text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] flex items-center gap-1"
          >
            <Trash2 className="w-3 h-3" />
            Clear
          </button>
          <button
            type="button"
            onClick={onClose}
            className="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-1.5 font-mono-num text-[11px] space-y-1">
        {entries.length === 0 ? (
          <div className="text-[var(--text-muted)] py-4 text-center">No diagnostic messages.</div>
        ) : (
          entries.map((entry) => (
            <div key={entry.id} className="flex items-start gap-2 leading-snug">
              <span className="text-[var(--text-muted)] shrink-0">{entry.ts}</span>
              <span
                className="uppercase text-[10px] w-11 shrink-0 font-semibold"
                style={{
                  color:
                    entry.level === 'error'
                      ? 'var(--err)'
                      : entry.level === 'warn'
                        ? 'var(--warn)'
                        : 'var(--accent)',
                }}
              >
                {entry.level}
              </span>
              <span className="text-[var(--text-muted)] shrink-0">[{entry.source}]</span>
              <span className="text-[var(--text-secondary)]">{entry.message}</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
