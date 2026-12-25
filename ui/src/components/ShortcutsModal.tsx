import React from 'react';
import { Keyboard, X } from 'lucide-react';

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

export const STUDIO_SHORTCUTS: [string, string][] = [
  ['Space', 'Play / Pause Audio Transport'],
  ['B', 'Toggle A/B Filter, Denoise & Shrimp-Veto Bypass'],
  ['Ctrl+K / ⌘K', 'Open Command Palette'],
  ['Ctrl+B', 'Toggle Context Inspector Drawer'],
  ['Ctrl+O', 'Open Audio / LTSA File'],
  ['Ctrl+Z', 'Undo Selection Table / Flowchart Edit'],
  ['Ctrl+Shift+Z / Ctrl+Y', 'Redo Selection Table / Flowchart Edit'],
  ['Delete / Backspace', 'Delete Selected Selection / Flowchart Node or Wire'],
  ['Y / N', 'Confirm / Reject Selected Annotation'],
  ['← / →', 'Pan Spectrogram Viewport Left / Right'],
  ['Esc', 'Cancel Drag Box or Close Active Modal / Menu'],
  ['?', 'Open Keyboard Shortcuts Reference'],
  ['Mouse Wheel', 'Zoom Time Axis at Cursor'],
  ['Right-Click Canvas', 'Spectrogram / Selection Context Menu & 300-DPI Export'],
];

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Keyboard Shortcuts"
      >
        <div className="h-11 px-4 border-b border-[var(--border)] flex items-center justify-between">
          <span className="flex items-center gap-2 text-[13px] font-semibold text-[var(--text-primary)]">
            <Keyboard className="w-4 h-4 text-[var(--accent)]" />
            Keyboard Shortcuts
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close shortcuts modal"
            className="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-[75vh] overflow-y-auto">
          {STUDIO_SHORTCUTS.map(([keys, desc]) => (
            <div
              key={keys}
              className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px]"
            >
              <span className="text-[var(--text-secondary)]">{desc}</span>
              <kbd className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-app)] border border-[var(--border-strong)] font-mono-num text-[10px] text-[var(--text-primary)] shrink-0">
                {keys}
              </kbd>
            </div>
          ))}
        </div>

        <div className="px-4 py-2.5 border-t border-[var(--border)] bg-[var(--bg-elevated)] text-[10.5px] text-[var(--text-muted)] flex items-center justify-between">
          <span>Shortcuts automatically pause while typing inside text inputs.</span>
          <button
            type="button"
            onClick={onClose}
            className="px-2.5 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)]"
          >
            Close (Esc)
          </button>
        </div>
      </div>
    </div>
  );
};
