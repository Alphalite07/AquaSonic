import React from 'react';
import { Check, Download, Redo2, Trash2, Undo2, X } from 'lucide-react';
import type { SelectionRow } from '../types/soniclet';

interface SelectionDrawerProps {
  open: boolean;
  selections: SelectionRow[];
  selectedId: string | null;
  canUndo: boolean;
  canRedo: boolean;
  onSelect: (id: string) => void;
  onTriage: (id: string, status: 'accepted' | 'rejected') => void;
  onDelete: (id: string) => void;
  onUndo: () => void;
  onRedo: () => void;
  onExportRaven: () => void;
  onExportCsv: () => void;
  onClose: () => void;
}

export const SelectionDrawer: React.FC<SelectionDrawerProps> = ({
  open,
  selections,
  selectedId,
  canUndo,
  canRedo,
  onSelect,
  onTriage,
  onDelete,
  onUndo,
  onRedo,
  onExportRaven,
  onExportCsv,
  onClose,
}) => {
  if (!open) return null;

  return (
    <div className="h-56 shrink-0 border-t border-[var(--border-strong)] bg-[var(--bg-surface)] flex flex-col">
      <div className="h-8 px-3 border-b border-[var(--border)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[11px] font-medium text-[var(--text-primary)]">
          <span>Selection Table ({selections.length})</span>
          <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
            Active Learning: Y = Accept · N = Reject · Ctrl+Z / Ctrl+Y
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            className="p-1 rounded-sm hover:bg-[var(--bg-hover)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={onRedo}
            className="p-1 rounded-sm hover:bg-[var(--bg-hover)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Redo (Ctrl+Y)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onExportRaven}
            className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[11px] text-[var(--text-secondary)] flex items-center gap-1"
          >
            <Download className="w-3 h-3" />
            Raven TSV
          </button>
          <button
            type="button"
            onClick={onExportCsv}
            className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[11px] text-[var(--text-secondary)] flex items-center gap-1"
          >
            <Download className="w-3 h-3" />
            CSV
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

      <div className="flex-1 overflow-auto">
        {selections.length === 0 ? (
          <div className="h-full flex items-center justify-center text-[12px] text-[var(--text-muted)]">
            Drag on the spectrogram canvas or run a detector to populate selections.
          </div>
        ) : (
          <table className="w-full text-left border-collapse text-[11px]">
            <thead className="sticky top-0 bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] uppercase text-[var(--text-muted)]">
              <tr>
                <th className="py-1.5 px-2.5">#</th>
                <th className="py-1.5 px-2.5">Begin (s)</th>
                <th className="py-1.5 px-2.5">End (s)</th>
                <th className="py-1.5 px-2.5">Δt (ms)</th>
                <th className="py-1.5 px-2.5">Low–High (Hz)</th>
                <th className="py-1.5 px-2.5">Species / Label</th>
                <th className="py-1.5 px-2.5">Status</th>
                <th className="py-1.5 px-2.5 text-right">Triage</th>
              </tr>
            </thead>
            <tbody>
              {selections.map((row, idx) => {
                const isSel = row.id === selectedId;
                return (
                  <tr
                    key={row.id}
                    onClick={() => onSelect(row.id)}
                    className={`border-b border-[var(--border)]/60 cursor-pointer ${
                      isSel ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <td className="py-1 px-2.5 font-mono-num text-[var(--text-muted)]">{idx + 1}</td>
                    <td className="py-1 px-2.5 font-mono-num">{row.beginTimeSec.toFixed(3)}</td>
                    <td className="py-1 px-2.5 font-mono-num">{row.endTimeSec.toFixed(3)}</td>
                    <td className="py-1 px-2.5 font-mono-num">{row.deltaTimeMs}</td>
                    <td className="py-1 px-2.5 font-mono-num">
                      {row.lowFreqHz}–{row.highFreqHz}
                    </td>
                    <td className="py-1 px-2.5 text-[var(--text-primary)]">
                      {row.species !== 'Unassigned' ? row.species : row.label}
                    </td>
                    <td className="py-1 px-2.5">
                      <span
                        className="px-1.5 py-0.5 rounded-xs text-[10px] font-mono-num uppercase"
                        style={{
                          color:
                            row.status === 'accepted'
                              ? 'var(--ok)'
                              : row.status === 'rejected'
                                ? 'var(--err)'
                                : 'var(--text-muted)',
                        }}
                      >
                        {row.status}
                      </span>
                    </td>
                    <td className="py-1 px-2.5 text-right">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onTriage(row.id, 'accepted');
                          }}
                          className="p-0.5 rounded-xs hover:bg-[var(--ok)]/20 text-[var(--ok)]"
                          title="Accept (Y)"
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onTriage(row.id, 'rejected');
                          }}
                          className="p-0.5 rounded-xs hover:bg-[var(--err)]/20 text-[var(--err)]"
                          title="Reject (N)"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDelete(row.id);
                          }}
                          className="p-0.5 rounded-xs hover:bg-[var(--bg-elevated)] text-[var(--text-muted)]"
                          title="Delete"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
