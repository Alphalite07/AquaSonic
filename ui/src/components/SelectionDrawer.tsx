import React, { useMemo, useState } from 'react';
import {
  ArrowUpDown,
  Check,
  Download,
  Edit3,
  FileAudio,
  Play,
  Redo2,
  Search,
  Trash2,
  Undo2,
  Upload,
  X,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type { SelectionRow } from '../types/soniclet';

interface SelectionDrawerProps {
  open: boolean;
  selections: SelectionRow[];
  selectedId: string | null;
  canUndo: boolean;
  canRedo: boolean;
  hasAudio: boolean;
  onSelect: (id: string) => void;
  onJump: (sel: SelectionRow) => void;
  onPlay: (sel: SelectionRow) => void;
  onUpdate: (id: string, patch: Partial<SelectionRow>) => void;
  onTriage: (id: string, status: 'accepted' | 'rejected') => void;
  onDelete: (id: string) => void;
  onDeleteMany: (ids: string[]) => void;
  onClearAll: () => void;
  onImportSelections: (rows: SelectionRow[]) => void;
  onUndo: () => void;
  onRedo: () => void;
  onExportFormat: (fmt: 'raven_tsv' | 'audacity' | 'csv' | 'json' | 'tethys_xml' | 'sqlite') => void;
  onExportWavClip: (sel: SelectionRow) => void;
  onClose: () => void;
}

type SortKey = 'beginTimeSec' | 'deltaTimeMs' | 'lowFreqHz' | 'snrDb' | 'species' | 'status';

function parseImportedSelections(filename: string, text: string): SelectionRow[] {
  const ext = filename.split('.').pop()?.toLowerCase() ?? '';
  if (ext === 'json') {
    const raw = JSON.parse(text) as Array<Record<string, unknown>>;
    if (!Array.isArray(raw)) throw new Error('Expected JSON array of selections');
    return raw.map((r, i) => {
      const b = Number(r.beginTimeSec ?? r.begin_time_sec ?? 0);
      const e = Number(r.endTimeSec ?? r.end_time_sec ?? b + 0.5);
      const lo = Number(r.lowFreqHz ?? r.low_freq_hz ?? 100);
      const hi = Number(r.highFreqHz ?? r.high_freq_hz ?? 4000);
      const lbl = String(r.species ?? r.label ?? 'Imported');
      return {
        id: `imp-${Date.now()}-${i}`,
        beginTimeSec: b,
        endTimeSec: e,
        lowFreqHz: lo,
        highFreqHz: hi,
        peakFreqHz: Number(r.peakFreqHz ?? r.peak_freq_hz ?? Math.round((lo + hi) * 0.5)),
        deltaTimeMs: Math.max(1, Math.round((e - b) * 1000)),
        deltaFreqHz: Math.max(1, Math.round(hi - lo)),
        snrDb: Number(r.snrDb ?? r.spl_rms_db ?? 0),
        label: lbl,
        species: lbl,
        status: 'unreviewed',
        confidence: Number(r.confidence ?? 1.0),
        source: 'manual',
        notes: String(r.notes ?? ''),
      };
    });
  }

  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) return [];
  const delim = lines[0].includes('\t') ? '\t' : ',';
  const firstCols = lines[0].split(delim).map((c) => c.trim().toLowerCase());
  const hasHeader = firstCols.some((c) => c.includes('begin') || c.includes('selection') || c.includes('freq'));
  const dataLines = hasHeader ? lines.slice(1) : lines;

  const idxOf = (matchers: string[], fallback: number) => {
    const found = firstCols.findIndex((c) => matchers.some((m) => c.includes(m)));
    return found >= 0 ? found : fallback;
  };

  const iBegin = hasHeader ? idxOf(['begin'], 3) : 0;
  const iEnd = hasHeader ? idxOf(['end'], 4) : 1;
  const iLow = hasHeader ? idxOf(['low'], -1) : -1;
  const iHigh = hasHeader ? idxOf(['high'], -1) : -1;
  const iLabel = hasHeader ? idxOf(['annotation', 'species', 'label'], firstCols.length - 1) : 2;

  return dataLines
    .map((line, i): SelectionRow | null => {
      const cols = line.split(delim).map((c) => c.trim().replace(/^"|"$/g, ''));
      const b = Number(cols[iBegin]);
      const e = Number(cols[iEnd]);
      if (!Number.isFinite(b) || !Number.isFinite(e)) return null;
      const lo = iLow >= 0 && Number.isFinite(Number(cols[iLow])) ? Number(cols[iLow]) : 100;
      const hi = iHigh >= 0 && Number.isFinite(Number(cols[iHigh])) ? Number(cols[iHigh]) : 8000;
      const lbl = cols[iLabel] || 'Imported';
      return {
        id: `imp-${Date.now()}-${i}`,
        beginTimeSec: b,
        endTimeSec: Math.max(b + 0.01, e),
        lowFreqHz: lo,
        highFreqHz: Math.max(lo + 10, hi),
        peakFreqHz: Math.round((lo + hi) * 0.5),
        deltaTimeMs: Math.max(1, Math.round((e - b) * 1000)),
        deltaFreqHz: Math.max(1, Math.round(hi - lo)),
        snrDb: 0,
        label: lbl,
        species: lbl,
        status: 'unreviewed',
        confidence: 1.0,
        source: 'manual',
        notes: '',
      };
    })
    .filter((r): r is SelectionRow => r !== null);
}

export const SelectionDrawer: React.FC<SelectionDrawerProps> = ({
  open,
  selections,
  selectedId,
  canUndo,
  canRedo,
  hasAudio,
  onSelect,
  onJump,
  onPlay,
  onUpdate,
  onTriage,
  onDelete,
  onDeleteMany,
  onClearAll,
  onImportSelections,
  onUndo,
  onRedo,
  onExportFormat,
  onExportWavClip,
  onClose,
}) => {
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | 'unreviewed' | 'accepted' | 'rejected'>('all');
  const [sortKey, setSortKey] = useState<SortKey>('beginTimeSec');
  const [sortAsc, setSortAsc] = useState(true);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<Partial<SelectionRow>>({});
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [pageIdx, setPageIdx] = useState(0);
  const PAGE_SIZE = 100;

  const visibleRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = selections.filter((s) => {
      if (statusFilter !== 'all' && s.status !== statusFilter) return false;
      if (!q) return true;
      return (
        s.species.toLowerCase().includes(q) ||
        s.label.toLowerCase().includes(q) ||
        (s.notes ?? '').toLowerCase().includes(q)
      );
    });
    return [...list].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      const cmp =
        typeof av === 'number' && typeof bv === 'number'
          ? av - bv
          : String(av).localeCompare(String(bv));
      return sortAsc ? cmp : -cmp;
    });
  }, [selections, query, statusFilter, sortKey, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(visibleRows.length / PAGE_SIZE));
  const safePage = Math.min(pageIdx, totalPages - 1);
  const pagedRows = useMemo(
    () => visibleRows.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE),
    [visibleRows, safePage],
  );

  if (!open) return null;

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortAsc((v) => !v);
    else {
      setSortKey(k);
      setSortAsc(true);
    }
  };

  const startEdit = (row: SelectionRow) => {
    setEditingId(row.id);
    setEditDraft({
      species: row.species !== 'Unassigned' ? row.species : row.label,
      beginTimeSec: row.beginTimeSec,
      endTimeSec: row.endTimeSec,
      lowFreqHz: row.lowFreqHz,
      highFreqHz: row.highFreqHz,
      notes: row.notes ?? '',
    });
  };

  const commitEdit = () => {
    if (!editingId) return;
    onUpdate(editingId, {
      ...editDraft,
      label: editDraft.species || 'Selection',
    });
    setEditingId(null);
    setEditDraft({});
  };

  return (
    <div
      className="h-64 shrink-0 border-t border-[var(--border-strong)] bg-[var(--bg-surface)] flex flex-col"
      onClick={() => exportMenuOpen && setExportMenuOpen(false)}
    >
      {/* Toolbar */}
      <div className="h-9 px-3 border-b border-[var(--border)] flex items-center justify-between gap-2 overflow-x-auto">
        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[11px] font-semibold text-[var(--text-primary)]">
            Selections ({visibleRows.length}/{selections.length})
          </span>
          {totalPages > 1 && (
            <div className="flex items-center gap-1 text-[10.5px] font-mono-num text-[var(--text-muted)]">
              <button
                type="button"
                disabled={safePage <= 0}
                onClick={() => setPageIdx((p) => Math.max(0, p - 1))}
                className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] disabled:opacity-35"
              >
                Prev
              </button>
              <span>
                {safePage + 1}/{totalPages}
              </span>
              <button
                type="button"
                disabled={safePage >= totalPages - 1}
                onClick={() => setPageIdx((p) => Math.min(totalPages - 1, p + 1))}
                className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] disabled:opacity-35"
              >
                Next
              </button>
            </div>
          )}
          <div className="relative">
            <Search className="w-3 h-3 text-[var(--text-muted)] absolute left-2 top-1/2 -translate-y-1/2" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter label/notes..."
              className="pl-6 pr-2 py-0.5 w-36 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
          </div>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as typeof statusFilter)}
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 text-[11px] text-[var(--text-secondary)] outline-none"
          >
            <option value="all">All Status</option>
            <option value="unreviewed">Unreviewed</option>
            <option value="accepted">Accepted</option>
            <option value="rejected">Rejected</option>
          </select>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {checkedIds.size > 0 && (
            <button
              type="button"
              onClick={() => {
                onDeleteMany(Array.from(checkedIds));
                setCheckedIds(new Set());
              }}
              className="px-2 py-0.5 rounded-sm border border-[var(--err)]/50 bg-[var(--err-soft)] text-[var(--err)] text-[11px] flex items-center gap-1"
            >
              <Trash2 className="w-3 h-3" />
              Delete Selected ({checkedIds.size})
            </button>
          )}
          {selections.length > 0 && (
            <button
              type="button"
              onClick={() => {
                onClearAll();
                setCheckedIds(new Set());
              }}
              className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] text-[11px] text-[var(--text-muted)]"
              title="Clear All Selections (Undoable via Ctrl+Z)"
            >
              Clear All
            </button>
          )}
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
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>

          {/* Import Raven / Audacity / CSV / JSON */}
          <label className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-secondary)] flex items-center gap-1 cursor-pointer">
            <Upload className="w-3 h-3" />
            Import
            <input
              type="file"
              accept=".txt,.tsv,.csv,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (!f) return;
                void f.text().then((txt) => {
                  try {
                    const parsed = parseImportedSelections(f.name, txt);
                    onImportSelections(parsed);
                  } catch (err) {
                    sonicBackend.reportError('ImportSelections', err);
                  }
                });
              }}
            />
          </label>

          {/* Multi-Format Export Menu */}
          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setExportMenuOpen((v) => !v)}
              className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-secondary)] flex items-center gap-1"
            >
              <Download className="w-3 h-3" />
              Export
            </button>
            {exportMenuOpen && (
              <div className="absolute right-0 bottom-full mb-1 w-44 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11px] z-50">
                {(
                  [
                    ['raven_tsv', 'Raven Pro TSV (.txt)'],
                    ['audacity', 'Audacity Labels (.txt)'],
                    ['csv', 'CSV Table (.csv)'],
                    ['json', 'JSON Array (.json)'],
                    ['tethys_xml', 'Tethys XML (.xml)'],
                    ['sqlite', 'SQLite Dump (.sql)'],
                  ] as const
                ).map(([fmt, lbl]) => (
                  <button
                    key={fmt}
                    type="button"
                    onClick={() => {
                      setExportMenuOpen(false);
                      onExportFormat(fmt);
                    }}
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close selection drawer"
            className="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Table */}
      <div className="flex-1 overflow-auto">
        {visibleRows.length === 0 ? (
          <div className="h-full flex items-center justify-center text-[12px] text-[var(--text-muted)]">
            {selections.length === 0
              ? 'Drag on the spectrogram canvas, import a Raven/Audacity file, or run a detector to populate selections.'
              : 'No selections match the current search or status filter.'}
          </div>
        ) : (
          <table className="w-full text-left border-collapse text-[11px]">
            <thead className="sticky top-0 bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] uppercase text-[var(--text-muted)] z-10">
              <tr>
                <th className="py-1.5 px-2 w-7">
                  <input
                    type="checkbox"
                    checked={checkedIds.size === visibleRows.length && visibleRows.length > 0}
                    onChange={(e) =>
                      setCheckedIds(e.target.checked ? new Set(visibleRows.map((r) => r.id)) : new Set())
                    }
                    className="accent-[var(--accent)]"
                  />
                </th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('beginTimeSec')}>
                  <span className="inline-flex items-center gap-0.5">
                    Begin–End (s) <ArrowUpDown className="w-2.5 h-2.5" />
                  </span>
                </th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('deltaTimeMs')}>
                  Δt (ms)
                </th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('lowFreqHz')}>
                  Low–High (Hz)
                </th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('snrDb')}>
                  SNR
                </th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('species')}>
                  Species / Label
                </th>
                <th className="py-1.5 px-2">Notes</th>
                <th className="py-1.5 px-2 cursor-pointer" onClick={() => toggleSort('status')}>
                  Status
                </th>
                <th className="py-1.5 px-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {pagedRows.map((row) => {
                const isSel = row.id === selectedId;
                const isEditing = editingId === row.id;
                return (
                  <tr
                    key={row.id}
                    onClick={() => {
                      onSelect(row.id);
                      if (!isEditing) onJump(row);
                    }}
                    className={`border-b border-[var(--border)]/60 cursor-pointer ${
                      isSel ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <td className="py-1 px-2" onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        checked={checkedIds.has(row.id)}
                        onChange={(e) => {
                          const next = new Set(checkedIds);
                          if (e.target.checked) next.add(row.id);
                          else next.delete(row.id);
                          setCheckedIds(next);
                        }}
                        className="accent-[var(--accent)]"
                      />
                    </td>
                    <td className="py-1 px-2 font-mono-num" onClick={(e) => isEditing && e.stopPropagation()}>
                      {isEditing ? (
                        <div className="flex items-center gap-1">
                          <input
                            type="number"
                            step={0.01}
                            value={editDraft.beginTimeSec ?? row.beginTimeSec}
                            onChange={(e) => setEditDraft((d) => ({ ...d, beginTimeSec: Number(e.target.value) }))}
                            className="w-16 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[10.5px]"
                          />
                          <span>–</span>
                          <input
                            type="number"
                            step={0.01}
                            value={editDraft.endTimeSec ?? row.endTimeSec}
                            onChange={(e) => setEditDraft((d) => ({ ...d, endTimeSec: Number(e.target.value) }))}
                            className="w-16 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[10.5px]"
                          />
                        </div>
                      ) : (
                        `${row.beginTimeSec.toFixed(3)}–${row.endTimeSec.toFixed(3)}`
                      )}
                    </td>
                    <td className="py-1 px-2 font-mono-num">{row.deltaTimeMs}</td>
                    <td className="py-1 px-2 font-mono-num" onClick={(e) => isEditing && e.stopPropagation()}>
                      {isEditing ? (
                        <div className="flex items-center gap-1">
                          <input
                            type="number"
                            value={editDraft.lowFreqHz ?? row.lowFreqHz}
                            onChange={(e) => setEditDraft((d) => ({ ...d, lowFreqHz: Number(e.target.value) }))}
                            className="w-16 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[10.5px]"
                          />
                          <span>–</span>
                          <input
                            type="number"
                            value={editDraft.highFreqHz ?? row.highFreqHz}
                            onChange={(e) => setEditDraft((d) => ({ ...d, highFreqHz: Number(e.target.value) }))}
                            className="w-16 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[10.5px]"
                          />
                        </div>
                      ) : (
                        `${row.lowFreqHz}–${row.highFreqHz}`
                      )}
                    </td>
                    <td className="py-1 px-2 font-mono-num text-[var(--text-muted)]">{row.snrDb.toFixed(1)}</td>
                    <td className="py-1 px-2" onClick={(e) => isEditing && e.stopPropagation()}>
                      {isEditing ? (
                        <input
                          value={editDraft.species ?? ''}
                          onChange={(e) => setEditDraft((d) => ({ ...d, species: e.target.value }))}
                          onKeyDown={(e) => e.key === 'Enter' && commitEdit()}
                          className="w-32 bg-[var(--bg-app)] border border-[var(--accent)] rounded-xs px-1.5 py-0.5 text-[11px]"
                        />
                      ) : (
                        <span className="text-[var(--text-primary)]">
                          {row.species !== 'Unassigned' ? row.species : row.label}
                        </span>
                      )}
                    </td>
                    <td className="py-1 px-2" onClick={(e) => isEditing && e.stopPropagation()}>
                      {isEditing ? (
                        <input
                          value={editDraft.notes ?? ''}
                          onChange={(e) => setEditDraft((d) => ({ ...d, notes: e.target.value }))}
                          onKeyDown={(e) => e.key === 'Enter' && commitEdit()}
                          placeholder="Notes..."
                          className="w-28 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1.5 py-0.5 text-[11px]"
                        />
                      ) : (
                        <span className="text-[var(--text-muted)] truncate max-w-[120px] inline-block">
                          {row.notes || '—'}
                        </span>
                      )}
                    </td>
                    <td className="py-1 px-2">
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
                    <td className="py-1 px-2 text-right" onClick={(e) => e.stopPropagation()}>
                      <div className="inline-flex items-center gap-0.5">
                        {isEditing ? (
                          <button
                            type="button"
                            onClick={commitEdit}
                            className="px-1.5 py-0.5 rounded-xs bg-[var(--accent)] text-[var(--accent-text)] text-[10px] font-semibold"
                          >
                            Save
                          </button>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={!hasAudio}
                              onClick={() => onPlay(row)}
                              className="p-0.5 rounded-xs hover:bg-[var(--bg-elevated)] text-[var(--accent)] disabled:opacity-35"
                              title="Play Selection"
                            >
                              <Play className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => startEdit(row)}
                              className="p-0.5 rounded-xs hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)]"
                              title="Inline Edit"
                            >
                              <Edit3 className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              disabled={!hasAudio}
                              onClick={() => onExportWavClip(row)}
                              className="p-0.5 rounded-xs hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)] disabled:opacity-35"
                              title="Export WAV Clip"
                            >
                              <FileAudio className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriage(row.id, 'accepted')}
                              className="p-0.5 rounded-xs hover:bg-[var(--ok-soft)] text-[var(--ok)]"
                              title="Accept (Y)"
                            >
                              <Check className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriage(row.id, 'rejected')}
                              className="p-0.5 rounded-xs hover:bg-[var(--err-soft)] text-[var(--err)]"
                              title="Reject (N)"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onDelete(row.id)}
                              className="p-0.5 rounded-xs hover:bg-[var(--err-soft)] text-[var(--text-muted)] hover:text-[var(--err)]"
                              title="Delete"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </>
                        )}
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
