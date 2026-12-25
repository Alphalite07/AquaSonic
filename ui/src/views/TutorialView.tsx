import React, { useEffect, useMemo, useState } from 'react';
import { BookOpen, Download, ExternalLink, FileText, Search } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import { TUTORIAL_CHAPTERS } from '../data/presets';

const PDF_DOCS = [
  { file: 'Tutorial.pdf', label: 'Complete Tutorial (PDF)' },
  { file: 'Verification_Dossier.pdf', label: 'Verification Dossier (PDF)' },
  { file: 'Engineering_Chronicle.pdf', label: 'Engineering Chronicle (PDF)' },
];

export const TutorialView: React.FC<{
  initialPdf?: string;
  initialMode?: 'guide' | 'pdf';
}> = ({ initialPdf = 'Tutorial.pdf', initialMode = 'guide' }) => {
  const [mode, setMode] = useState<'guide' | 'pdf'>(initialMode);
  const [activeChapterId, setActiveChapterId] = useState(TUTORIAL_CHAPTERS[0].id);
  const [query, setQuery] = useState('');
  const [activePdf, setActivePdf] = useState(initialPdf);

  useEffect(() => {
    setActivePdf(initialPdf);
    setMode(initialMode);
  }, [initialPdf, initialMode]);

  const filteredChapters = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return TUTORIAL_CHAPTERS;
    return TUTORIAL_CHAPTERS.filter(
      (ch) =>
        ch.title.toLowerCase().includes(q) ||
        ch.summary.toLowerCase().includes(q) ||
        ch.sections.some((s) => s.heading.toLowerCase().includes(q) || s.body.toLowerCase().includes(q)),
    );
  }, [query]);

  const currentChapter =
    filteredChapters.find((c) => c.id === activeChapterId) ?? filteredChapters[0] ?? TUTORIAL_CHAPTERS[0];

  return (
    <div className="w-full h-full flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Top Bar */}
      <div className="min-h-10 shrink-0 px-4 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setMode('guide')}
            className={`px-2.5 py-1 rounded-sm text-[11px] font-medium flex items-center gap-1.5 ${
              mode === 'guide'
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-hover)] border border-transparent'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            10-Chapter Interactive Guide
          </button>
          <button
            type="button"
            onClick={() => setMode('pdf')}
            className={`px-2.5 py-1 rounded-sm text-[11px] font-medium flex items-center gap-1.5 ${
              mode === 'pdf'
                ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-hover)] border border-transparent'
            }`}
          >
            <FileText className="w-3.5 h-3.5" />
            Native PDF Manuals
          </button>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {PDF_DOCS.map((doc) => (
            <button
              key={doc.file}
              type="button"
              onClick={() => {
                setActivePdf(doc.file);
                setMode('pdf');
              }}
              className={`px-2 py-1 rounded-sm text-[11px] border ${
                mode === 'pdf' && activePdf === doc.file
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {doc.file.replace('.pdf', '').replace(/_/g, ' ')}
            </button>
          ))}
          <button
            type="button"
            onClick={() => void sonicBackend.openBundledPdf(activePdf)}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1"
            title="Open PDF in System Reader"
          >
            <ExternalLink className="w-3 h-3 text-[var(--accent)]" />
            Open External
          </button>
          <a
            href={`./docs/${activePdf}`}
            download={activePdf}
            className="px-2 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 no-underline"
          >
            <Download className="w-3 h-3" />
            Download PDF
          </a>
        </div>
      </div>

      {/* Body */}
      {mode === 'guide' ? (
        <div className="flex-1 min-h-0 flex overflow-hidden">
          {/* Chapter Sidebar */}
          <aside className="w-72 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col overflow-hidden">
            <div className="p-2.5 border-b border-[var(--border)]">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search 10 chapters..."
                  className="w-full pl-8 pr-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                />
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {filteredChapters.map((ch) => (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => setActiveChapterId(ch.id)}
                  className={`w-full text-left px-2.5 py-2 rounded-sm border transition-colors ${
                    currentChapter.id === ch.id
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-transparent hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                    <span>CHAPTER {String(ch.number).padStart(2, '0')}</span>
                    <span>{ch.readTime}</span>
                  </div>
                  <div className="text-[12px] font-medium text-[var(--text-primary)] mt-0.5">
                    {ch.title}
                  </div>
                </button>
              ))}
            </div>
          </aside>

          {/* Chapter Content */}
          <main className="flex-1 overflow-y-auto p-6">
            <div className="max-w-3xl space-y-5">
              <div>
                <div className="text-[11px] font-mono-num uppercase text-[var(--accent)]">
                  Chapter {String(currentChapter.number).padStart(2, '0')} · {currentChapter.readTime} read
                </div>
                <h1 className="text-xl font-semibold text-[var(--text-primary)] mt-1 mb-1">
                  {currentChapter.title}
                </h1>
                <p className="text-[13px] text-[var(--text-muted)] m-0">{currentChapter.summary}</p>
              </div>

              {currentChapter.sections.map((sec) => (
                <section
                  key={sec.heading}
                  className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2"
                >
                  <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
                    {sec.heading}
                  </h2>
                  <p className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed m-0">
                    {sec.body}
                  </p>
                  {sec.tip && (
                    <div className="p-2.5 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/30 text-[11.5px] text-[var(--text-primary)]">
                      <strong>Studio Tip:</strong> {sec.tip}
                    </div>
                  )}
                </section>
              ))}
            </div>
          </main>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col">
          <iframe
            key={activePdf}
            title={activePdf}
            src={`./docs/${activePdf}`}
            className="w-full h-full border-0 bg-[var(--bg-app)]"
          />
        </div>
      )}
    </div>
  );
};
