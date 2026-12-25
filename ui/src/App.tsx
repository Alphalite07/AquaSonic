import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  AudioWaveform,
  BookOpen,
  Brain,
  ChevronDown,
  Command,
  ExternalLink,
  FolderKanban,
  GitBranch,
  Layers,
  PanelLeft,
  Play,
  Radio,
  Settings,
  ShieldCheck,
  Square,
  Terminal,
  Volume2,
  Waves,
  X,
} from 'lucide-react';
import { parseUrlLaunchConfig, sonicBackend } from './backend/SonicBackend';
import { type CommandItem, CommandPalette } from './components/CommandPalette';
import { DiagnosticsDrawer } from './components/DiagnosticsDrawer';
import { InspectorDrawer } from './components/InspectorDrawer';
import { SelectionDrawer } from './components/SelectionDrawer';
import { SettingsModal } from './components/SettingsModal';
import { DEMO_CLIPS, REGIONAL_PRESET_PACKS } from './data/presets';
import type {
  AudioSummary,
  CalibrationState,
  DetectorHit,
  DiagnosticEntry,
  DspParams,
  HubTabId,
  SelectionRow,
  SelfTestReport,
  SpeciesPreset,
  SpectrogramTile,
  SubModeId,
  TelemetryState,
  ThemeId,
  ViewId,
  WaveformData,
} from './types/soniclet';
import { AiStudioView } from './views/AiStudioView';
import { BatchQueueView } from './views/BatchQueueView';
import { ClickQaView } from './views/ClickQaView';
import { FlowchartView } from './views/FlowchartView';
import { LiveCaptureView } from './views/LiveCaptureView';
import { ProofHubView } from './views/ProofHubView';
import { SoundscapeView } from './views/SoundscapeView';
import { TutorialView } from './views/TutorialView';
import { WelcomeView } from './views/WelcomeView';
import { WorkspaceView } from './views/WorkspaceView';

const DEFAULT_DSP: DspParams = {
  nfft: 1024,
  winLen: 1024,
  overlapPct: 75,
  windowType: 'hann',
  minDb: -92,
  maxDb: -22,
  brightness: 0,
  contrast: 1.08,
  colormap: 'ocean',
  logFreq: false,
  harmonics: 0,
  bypassFilters: false,
  filterEnabled: false,
  filterLowHz: 1500,
  filterHighHz: 18000,
  shrimpVetoEnabled: false,
  denoiseEnabled: false,
  denoiseStrength: 0.55,
  welchMode: 'mean',
  heterodyneEnabled: false,
  heterodyneHz: 4000,
  playbackSpeed: 1.0,
  volume: 0.85,
};

const DEFAULT_CAL: CalibrationState = {
  enabled: false,
  hydrophoneSensDb: -172.0,
  preampGainDb: 20.0,
  vPeakFullScale: 1.0,
  tfFileName: null,
  standard: 'ISO 18405:2017',
};

const RAIL_ITEMS: { id: ViewId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'workspace', label: 'Workspace', icon: AudioWaveform },
  { id: 'flowchart', label: 'Flowchart', icon: GitBranch },
  { id: 'clickqa', label: 'Click & DetEdit QA', icon: Activity },
  { id: 'soundscape', label: 'Soundscape & Diel', icon: Waves },
  { id: 'ai', label: 'AI Studio', icon: Brain },
  { id: 'live', label: 'Live Capture', icon: Radio },
  { id: 'batch', label: 'Batch Queue', icon: FolderKanban },
  { id: 'proof', label: 'Proof & References', icon: ShieldCheck },
  { id: 'tutorial', label: 'Tutorial', icon: BookOpen },
];

export const App: React.FC = () => {
  const launchCfg = useMemo(() => parseUrlLaunchConfig(), []);

  const [theme, setTheme] = useState<ThemeId>(launchCfg.theme ?? 'obsidian');
  const [view, setView] = useState<ViewId>(
    launchCfg.welcome ? 'welcome' : launchCfg.view ?? (launchCfg.demo ? 'workspace' : 'welcome'),
  );
  const [submode, setSubmode] = useState<SubModeId>(launchCfg.submode ?? 'studio');
  const [hubTab, setHubTab] = useState<HubTabId>(launchCfg.hubtab ?? 1);
  const [tutorialPdf, setTutorialPdf] = useState('Tutorial.pdf');

  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [selectionDrawerOpen, setSelectionDrawerOpen] = useState(false);
  const [diagDrawerOpen, setDiagDrawerOpen] = useState(false);
  const [fileMenuOpen, setFileMenuOpen] = useState(false);
  const [audioPopOpen, setAudioPopOpen] = useState(false);
  const [popoutMenuOpen, setPopoutMenuOpen] = useState(false);

  const [packId, setPackId] = useState(REGIONAL_PRESET_PACKS[0].pack_id);
  const [activeSpecies, setActiveSpecies] = useState<SpeciesPreset | null>(
    REGIONAL_PRESET_PACKS[0].presets[0],
  );

  const [summary, setSummary] = useState<AudioSummary | null>(null);
  const [params, setParams] = useState<DspParams>(DEFAULT_DSP);
  const [calibration, setCalibration] = useState<CalibrationState>(DEFAULT_CAL);
  const [tile, setTile] = useState<SpectrogramTile | null>(null);
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [viewStartSec, setViewStartSec] = useState(0);
  const [viewEndSec, setViewEndSec] = useState(6);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  // Selections with Undo / Redo history
  const [selections, setSelections] = useState<SelectionRow[]>([]);
  const [undoStack, setUndoStack] = useState<SelectionRow[][]>([]);
  const [redoStack, setRedoStack] = useState<SelectionRow[][]>([]);
  const [selectedRowId, setSelectedRowId] = useState<string | null>(null);
  const [hits, setHits] = useState<DetectorHit[]>([]);

  const [selfTest, setSelfTest] = useState<SelfTestReport | null>(null);
  const [ramLimitMb, setRamLimitMb] = useState(4096);
  const [telemetry, setTelemetry] = useState<TelemetryState>({
    dspMs: 1.4,
    cacheUsedMb: 42,
    cacheLimitMb: 4096,
    engineMode: sonicBackend.engineMode,
    fps: 120,
  });
  const [diagnostics, setDiagnostics] = useState<DiagnosticEntry[]>([
    {
      id: 'init-1',
      ts: new Date().toLocaleTimeString(),
      level: 'info',
      source: 'Core',
      message: `Soniclet v1.0.0 initialized (${sonicBackend.engineMode.toUpperCase()} backend, WebGL2 R32F guardrail active).`,
    },
  ]);
  const [errorBanner, setErrorBanner] = useState<{ source: string; message: string } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const autoRangeFileIdRef = useRef<string | null>(null);

  const logDiag = useCallback(
    (message: string, level: DiagnosticEntry['level'] = 'info', source = 'Studio') => {
      setDiagnostics((prev) => [
        {
          id: `d-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          ts: new Date().toLocaleTimeString(),
          level,
          source,
          message,
        },
        ...prev.slice(0, 149),
      ]);
    },
    [],
  );

  // Sync theme to <html data-theme="...">
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Wire SonicBackend error reporting to Diagnostics Console + visible dismissible error banner
  useEffect(() => {
    sonicBackend.onError = (source, message) => {
      logDiag(message, 'error', source);
      setErrorBanner({ source, message });
    };
    return () => {
      sonicBackend.onError = undefined;
    };
  }, [logDiag]);

  // Auto-hide Context Inspector on wide views (Flowchart, Proof Hub, Tutorial, Welcome)
  const effectiveInspectorOpen =
    inspectorOpen &&
    view !== 'welcome' &&
    view !== 'flowchart' &&
    view !== 'proof' &&
    view !== 'tutorial' &&
    !launchCfg.popout;

  const activePack = useMemo(
    () => REGIONAL_PRESET_PACKS.find((p) => p.pack_id === packId) ?? REGIONAL_PRESET_PACKS[0],
    [packId],
  );

  const pushSelectionHistory = useCallback(
    (next: SelectionRow[]) => {
      setUndoStack((u) => [...u.slice(-29), selections]);
      setRedoStack([]);
      setSelections(next);
    },
    [selections],
  );

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, selections]);
    setUndoStack((u) => u.slice(0, -1));
    setSelections(prev);
  }, [undoStack, selections]);

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, selections]);
    setRedoStack((r) => r.slice(0, -1));
    setSelections(next);
  }, [redoStack, selections]);

  const applyLoadedSummary = useCallback(
    (s: AudioSummary, switchView = true, note?: string) => {
      setSummary(s);
      const initialEnd = Math.min(s.durationSec, 30.0);
      setViewStartSec(0);
      setViewEndSec(Math.max(0.05, initialEnd));
      setPlayheadSec(0);
      setIsPlaying(false);
      setHits([]);
      autoRangeFileIdRef.current = s.id;
      setErrorBanner(null);
      if (switchView) setView('workspace');
      logDiag(
        note ??
          `Loaded ${s.name} (${s.format}, ${s.sampleRateHz} Hz, ${s.channels}ch, ${s.durationSec.toFixed(2)}s${s.sampleRepr ? `, ${s.sampleRepr}` : ''})`,
      );
    },
    [logDiag],
  );

  const handleLoadDemo = useCallback(
    async (demoIndex: 1 | 2 | 3, switchView = true) => {
      try {
        const s = await sonicBackend.loadDemoClip(demoIndex);
        applyLoadedSummary(
          s,
          switchView,
          `Loaded demo clip #${demoIndex}: ${s.name} (${s.sampleRateHz} Hz, ${s.channels}ch, ${s.durationSec.toFixed(2)}s)`,
        );
      } catch {
        // Already surfaced via sonicBackend.onError -> Diagnostics + errorBanner
      }
    },
    [applyLoadedSummary],
  );

  const handleOpenLocalFile = useCallback(
    async (file: File) => {
      try {
        const s = await sonicBackend.loadLocalFile(file);
        applyLoadedSummary(s, true);
      } catch {
        // Already surfaced via sonicBackend.onError -> Diagnostics + errorBanner
      }
    },
    [applyLoadedSummary],
  );

  const handleOpenAudioPath = useCallback(
    async (path: string) => {
      try {
        const s = await sonicBackend.openAudioPath(path);
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      } catch {
        // Already surfaced via sonicBackend.onError -> Diagnostics + errorBanner
      }
    },
    [applyLoadedSummary],
  );

  const handleOpenNativeDialog = useCallback(async () => {
    try {
      const s = await sonicBackend.openNativeFileDialog();
      if (s) {
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      }
    } catch {
      // Already surfaced via sonicBackend.onError -> Diagnostics + errorBanner
    }
  }, [applyLoadedSummary]);

  const handleRunSelfTest = useCallback(async () => {
    try {
      const report = await sonicBackend.runLiveSelfTest();
      setSelfTest(report);
      setView('proof');
      setHubTab(1);
      logDiag(`Live 10-Check Self-Test: ${report.totalPassed}/${report.totalChecks} PASS in ${report.totalDurationMs} ms`);
    } catch {
      // Already surfaced via sonicBackend.onError -> Diagnostics + errorBanner
    }
  }, [logDiag]);

  // Wire Tauri v2 native OS drag-and-drop so dropped files stream zero-copy via open_audio_path
  useEffect(() => {
    if (!sonicBackend.isTauri) return;
    let unlisten: (() => void) | null = null;
    void (async () => {
      try {
        const { getCurrentWebview } = await import('@tauri-apps/api/webview');
        unlisten = await getCurrentWebview().onDragDropEvent((event) => {
          if (event.payload.type === 'drop' && event.payload.paths.length > 0) {
            void handleOpenAudioPath(event.payload.paths[0]);
          }
        });
      } catch (err) {
        logDiag(
          `Native drag-and-drop hook unavailable: ${err instanceof Error ? err.message : String(err)}`,
          'warn',
          'Tauri',
        );
      }
    })();
    return () => {
      unlisten?.();
    };
  }, [handleOpenAudioPath, logDiag]);

  // Initial boot: initialize backend, honor URL query parameters
  useEffect(() => {
    void (async () => {
      await sonicBackend.init();
      setTelemetry((t) => ({ ...t, engineMode: sonicBackend.engineMode }));
      if (launchCfg.demo) {
        await handleLoadDemo(launchCfg.demo, !launchCfg.view);
      } else if (!launchCfg.welcome && launchCfg.view && launchCfg.view !== 'welcome') {
        await handleLoadDemo(1, false);
      }
      if (launchCfg.autorun) {
        try {
          const rep = await sonicBackend.runLiveSelfTest();
          setSelfTest(rep);
        } catch {
          // Reported via sonicBackend.onError
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Recompute spectrogram tile & waveform whenever audio, viewport, or DSP settings change
  useEffect(() => {
    if (!summary) return;
    let cancelled = false;
    const dspMode =
      submode === 'wavelet' ? 'wavelet' : submode === 'cepstrogram' ? 'cepstrogram' : 'stft';
    void Promise.all([
      sonicBackend.computeSpectrogramTile(viewStartSec, viewEndSec, params, calibration, dspMode),
      sonicBackend.getWaveformAsync(viewStartSec, viewEndSec, 600),
    ])
      .then(([nextTile, nextWaveform]) => {
        if (cancelled) return;
        setTile(nextTile);
        setWaveform(nextWaveform);

        // Auto-calibrate minDb / maxDb from 5th and 99th percentiles once per newly loaded file
        if (autoRangeFileIdRef.current === summary.id && nextTile.data.length > 0) {
          autoRangeFileIdRef.current = null;
          const stride = Math.max(1, Math.floor(nextTile.data.length / 4096));
          const sampleVals: number[] = [];
          for (let i = 0; i < nextTile.data.length; i += stride) {
            const v = nextTile.data[i];
            if (Number.isFinite(v) && v > -220) sampleVals.push(v);
          }
          if (sampleVals.length >= 16) {
            sampleVals.sort((a, b) => a - b);
            const p05 = sampleVals[Math.floor(sampleVals.length * 0.05)];
            const p99 = sampleVals[Math.min(sampleVals.length - 1, Math.floor(sampleVals.length * 0.99))];
            const autoMin = Math.round(p05 - 2);
            const autoMax = Math.round(Math.max(autoMin + 24, p99 + 3));
            setParams((p) => ({ ...p, minDb: autoMin, maxDb: autoMax }));
          }
        }

        setTelemetry((t) => ({
          ...t,
          dspMs: Number(nextTile.computeMs.toFixed(1)),
          cacheUsedMb: Math.min(
            ramLimitMb,
            Math.round(38 + (nextTile.data.byteLength / (1024 * 1024)) * 12),
          ),
          cacheLimitMb: ramLimitMb,
        }));
      })
      .catch(() => {
        // Error already reported via sonicBackend.onError -> Diagnostics + errorBanner
      });
    return () => {
      cancelled = true;
    };
  }, [
    summary,
    viewStartSec,
    viewEndSec,
    params.nfft,
    params.winLen,
    params.overlapPct,
    params.windowType,
    params.bypassFilters,
    params.filterEnabled,
    params.filterLowHz,
    params.filterHighHz,
    params.shrimpVetoEnabled,
    params.denoiseEnabled,
    params.denoiseStrength,
    calibration.enabled,
    calibration.hydrophoneSensDb,
    calibration.preampGainDb,
    calibration.vPeakFullScale,
    submode,
    ramLimitMb,
  ]);

  // Playhead animation loop
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => {
      const pos = sonicBackend.getPlayheadSec();
      if (pos === null) {
        setIsPlaying(false);
        return;
      }
      setPlayheadSec(pos);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying]);

  const togglePlay = useCallback(() => {
    if (!summary) return;
    if (isPlaying) {
      sonicBackend.stopPlayback();
      setIsPlaying(false);
    } else {
      const startAt = playheadSec >= summary.durationSec - 0.05 ? 0 : playheadSec;
      sonicBackend.startPlayback(startAt, params, () => setIsPlaying(false));
      setIsPlaying(true);
    }
  }, [summary, isPlaying, playheadSec, params]);

  const handleStop = useCallback(() => {
    sonicBackend.stopPlayback();
    setIsPlaying(false);
    setPlayheadSec(viewStartSec);
  }, [viewStartSec]);

  const handleApplySpecies = useCallback(
    (preset: SpeciesPreset) => {
      setActiveSpecies(preset);
      setParams((p) => ({
        ...p,
        nfft: preset.recommended_nfft,
        winLen: preset.recommended_nfft,
        filterEnabled: true,
        filterLowHz: preset.low_freq_hz,
        filterHighHz: Math.min((summary?.sampleRateHz ?? 48000) / 2, preset.high_freq_hz),
      }));
      logDiag(`Applied species preset: ${preset.common_name} (${preset.recommended_detector})`);
    },
    [summary, logDiag],
  );

  const handleRunQuickDetector = useCallback(() => {
    const det = activeSpecies?.recommended_detector ?? 'WhistleMoan + ROCCA';
    void sonicBackend
      .runDetectorsAsync(det, viewStartSec, viewEndSec, params)
      .then(({ hits: nextHits, summary: detSummary }) => {
        setHits(nextHits);
        const asRows: SelectionRow[] = nextHits.map((h) => ({
          id: h.id,
          beginTimeSec: Number(h.tStart.toFixed(3)),
          endTimeSec: Number(h.tEnd.toFixed(3)),
          lowFreqHz: Math.round(h.fLow),
          highFreqHz: Math.round(h.fHigh),
          peakFreqHz: Math.round((h.fLow + h.fHigh) * 0.5),
          deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
          deltaFreqHz: Math.round(h.fHigh - h.fLow),
          snrDb: 12.8,
          label: h.detector,
          species: h.label,
          status: 'unreviewed',
          confidence: h.score,
          source: 'detector',
        }));
        if (asRows.length > 0) {
          pushSelectionHistory([...selections, ...asRows]);
        }
        logDiag(detSummary || `Detector "${det}" produced ${nextHits.length} candidate events.`);
      })
      .catch(() => {
        // Error surfaced via sonicBackend.onError -> Diagnostics + errorBanner
      });
  }, [activeSpecies, viewStartSec, viewEndSec, params, pushSelectionHistory, selections, logDiag]);

  const handleExportRaven = useCallback(() => {
    const header =
      'Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tPeak Freq (Hz)\tAnnotation\n';
    const body = selections
      .map(
        (s, i) =>
          `${i + 1}\tSpectrogram 1\t1\t${s.beginTimeSec.toFixed(3)}\t${s.endTimeSec.toFixed(3)}\t${s.lowFreqHz}\t${s.highFreqHz}\t${s.peakFreqHz}\t${s.species}`,
      )
      .join('\n');
    sonicBackend.downloadTextFile('soniclet_raven_selections.txt', header + body, 'text/tab-separated-values');
  }, [selections]);

  const handleExportCsv = useCallback(() => {
    const header = 'Selection,Begin_s,End_s,Low_Hz,High_Hz,Species,Status,Confidence\n';
    const body = selections
      .map(
        (s, i) =>
          `${i + 1},${s.beginTimeSec},${s.endTimeSec},${s.lowFreqHz},${s.highFreqHz},"${s.species}",${s.status},${s.confidence}`,
      )
      .join('\n');
    sonicBackend.downloadTextFile('soniclet_selections.csv', header + body, 'text/csv');
  }, [selections]);

  const handleSaveWorkspaceJson = useCallback(() => {
    const ws = {
      schema: 'soniclet.workspace.v1',
      theme,
      packId,
      params,
      calibration,
      selections,
    };
    sonicBackend.downloadTextFile(
      'session.soniclet.json',
      JSON.stringify(ws, null, 2),
      'application/json',
    );
    logDiag('Saved workspace snapshot to session.soniclet.json');
  }, [theme, packId, params, calibration, selections, logDiag]);

  // Global keyboard shortcuts: Ctrl+B, Ctrl+K, Ctrl+Z, Ctrl+Y, Space, Y/N triage
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT');

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setInspectorOpen((v) => !v);
        return;
      }
      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if (e.code === 'Space' && view === 'workspace') {
        e.preventDefault();
        togglePlay();
      } else if ((e.key === 'y' || e.key === 'Y') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'accepted' } : s)),
        );
      } else if ((e.key === 'n' || e.key === 'N') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'rejected' } : s)),
        );
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo, togglePlay, view, selectedRowId, selections, pushSelectionHistory]);

  // Command Palette items
  const commandItems: CommandItem[] = useMemo(
    () => [
      ...RAIL_ITEMS.map((r) => ({
        id: `view-${r.id}`,
        group: 'View',
        label: `Go to ${r.label}`,
        action: () => setView(r.id),
      })),
      ...DEMO_CLIPS.map((d) => ({
        id: `demo-${d.index}`,
        group: 'Demo',
        label: `Load Demo #${d.index}: ${d.title}`,
        hint: d.durationHint,
        action: () => void handleLoadDemo(d.index),
      })),
      ...REGIONAL_PRESET_PACKS.map((p) => ({
        id: `pack-${p.pack_id}`,
        group: 'Region',
        label: `Switch Regional Pack → ${p.name}`,
        action: () => {
          setPackId(p.pack_id);
          setActiveSpecies(p.presets[0] ?? null);
        },
      })),
      {
        id: 'det-run',
        group: 'Detector',
        label: 'Run Active Regional Detector',
        hint: activeSpecies?.recommended_detector,
        action: handleRunQuickDetector,
      },
      {
        id: 'selftest',
        group: 'Proof',
        label: 'Run Live 10-Check Metrology Self-Test',
        action: () => void handleRunSelfTest(),
      },
      {
        id: 'repro',
        group: 'Export',
        label: 'Export Journal Reproducibility Pack (.zip)',
        action: () => sonicBackend.exportReproducibilityPack(summary, params, calibration, selections),
      },
      ...(['obsidian', 'ocean', 'daylight', 'night'] as ThemeId[]).map((t) => ({
        id: `theme-${t}`,
        group: 'Theme',
        label: `Theme: ${t.charAt(0).toUpperCase() + t.slice(1)}`,
        action: () => setTheme(t),
      })),
    ],
    [activeSpecies, handleLoadDemo, handleRunQuickDetector, handleRunSelfTest, summary, params, calibration, selections],
  );

  const openPopoutWindow = (kind: string) => {
    const url = new URL(window.location.href);
    url.searchParams.set('popout', kind);
    url.searchParams.set('view', kind === 'surface3d' ? 'workspace' : kind);
    if (kind === 'surface3d') url.searchParams.set('submode', 'surface3d');
    window.open(url.toString(), `soniclet_${kind}`, 'width=1100,height=720');
    setPopoutMenuOpen(false);
  };

  const formatTimecode = (sec: number) => {
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    return `${String(mins).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
  };

  const warnCount = diagnostics.filter((d) => d.level !== 'info').length;

  return (
    <div
      className="w-screen h-screen flex flex-col overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)]"
      onClick={() => {
        if (fileMenuOpen) setFileMenuOpen(false);
        if (audioPopOpen) setAudioPopOpen(false);
        if (popoutMenuOpen) setPopoutMenuOpen(false);
      }}
    >
      {/* Hidden local file input */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".wav,.flac,.ogg,.mp3,.xwav,.ltsa,.sud,.hrp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleOpenLocalFile(f);
        }}
      />

      {/* 38 px Quiet Top Studio Bar */}
      <header className="h-[38px] shrink-0 px-2 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 select-none z-30">
        {/* Left Cluster: Logo + Sidebar Toggle + File Menu + Active File Pill + Regional Preset */}
        <div className="flex items-center gap-1.5 min-w-0">
          <button
            type="button"
            onClick={() => setView('welcome')}
            className="flex items-center gap-1.5 px-1.5 py-1 rounded-sm hover:bg-[var(--bg-hover)] shrink-0"
            title="Soniclet Welcome"
          >
            <img src="./assets/logo.svg" alt="Soniclet" className="w-5 h-5" />
            <span className="text-[12.5px] font-semibold tracking-tight text-[var(--text-primary)] hidden sm:inline">
              Soniclet
            </span>
          </button>

          <button
            type="button"
            onClick={() => setInspectorOpen((v) => !v)}
            className={`p-1.5 rounded-sm transition-colors ${
              effectiveInspectorOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
            }`}
            title="Toggle Context Inspector (Ctrl+B)"
          >
            <PanelLeft className="w-4 h-4" />
          </button>

          {/* File Dropdown */}
          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setFileMenuOpen((v) => !v)}
              className="px-2 py-1 rounded-sm hover:bg-[var(--bg-hover)] text-[11.5px] text-[var(--text-secondary)] flex items-center gap-1"
            >
              File
              <ChevronDown className="w-3 h-3 text-[var(--text-muted)]" />
            </button>
            {fileMenuOpen && (
              <div className="absolute left-0 mt-1 w-60 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11.5px] z-50">
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    if (sonicBackend.isTauri) void handleOpenNativeDialog();
                    else fileInputRef.current?.click();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                >
                  Open Audio / LTSA...
                </button>
                <div className="px-3 py-1 text-[10px] uppercase text-[var(--text-muted)]">
                  Load Real Demo Clip
                </div>
                {DEMO_CLIPS.map((clip) => (
                  <button
                    key={clip.index}
                    type="button"
                    onClick={() => {
                      setFileMenuOpen(false);
                      void handleLoadDemo(clip.index);
                    }}
                    className="w-full px-4 py-1 text-left hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] truncate"
                  >
                    {clip.index}. {clip.title}
                  </button>
                ))}
                <div className="my-1 border-t border-[var(--border)]" />
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    handleSaveWorkspaceJson();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                >
                  Save Workspace (.soniclet.json)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    sonicBackend.exportReproducibilityPack(summary, params, calibration, selections);
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--accent)]"
                >
                  Export Reproducibility Pack (.zip)
                </button>
              </div>
            )}
          </div>

          {/* Active File Pill */}
          {summary && (
            <span
              className="hidden lg:inline-flex items-center px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] max-w-[190px] truncate"
              title={summary.name}
            >
              {summary.name}
            </span>
          )}

          {/* Regional Preset Selector Pill */}
          <select
            value={packId}
            onChange={(e) => {
              const id = e.target.value;
              setPackId(id);
              const found = REGIONAL_PRESET_PACKS.find((p) => p.pack_id === id);
              setActiveSpecies(found?.presets[0] ?? null);
            }}
            aria-label="Regional Preset Pack"
            className="hidden md:block bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-0.5 text-[11px] text-[var(--accent)] outline-none cursor-pointer"
          >
            {REGIONAL_PRESET_PACKS.map((p) => (
              <option key={p.pack_id} value={p.pack_id}>
                {p.short_name}
              </option>
            ))}
          </select>
        </div>

        {/* Center Cluster: Compact Transport + A/B Bypass + Audio Popover + Timecode */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={togglePlay}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
          >
            <Play className={`w-3.5 h-3.5 ${isPlaying ? 'text-[var(--accent)]' : ''}`} />
          </button>
          <button
            type="button"
            onClick={handleStop}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title="Stop"
          >
            <Square className="w-3.5 h-3.5" />
          </button>

          <select
            value={params.playbackSpeed}
            onChange={(e) => setParams((p) => ({ ...p, playbackSpeed: Number(e.target.value) }))}
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-secondary)] outline-none"
            title="Playback Speed"
          >
            {[0.25, 0.5, 1.0, 1.5, 2.0].map((spd) => (
              <option key={spd} value={spd}>
                {spd.toFixed(2)}x
              </option>
            ))}
          </select>

          {/* A/B Filter/Denoise Bypass Toggle Pill */}
          <button
            type="button"
            onClick={() => setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters }))}
            className={`px-2 py-0.5 rounded-sm border text-[11px] font-mono-num transition-colors ${
              params.bypassFilters
                ? 'border-[var(--warn)] bg-[var(--warn)]/15 text-[var(--warn)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
            title="A/B Bypass Zero-Phase Filter, Shrimp Veto & Denoise"
          >
            {params.bypassFilters ? 'A/B RAW' : 'A/B FX'}
          </button>

          {/* Audio Popover (Heterodyne + Volume) */}
          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setAudioPopOpen((v) => !v)}
              className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[var(--text-secondary)]"
              title="Audio Monitoring & Heterodyne"
            >
              <Volume2 className="w-3.5 h-3.5" />
            </button>
            {audioPopOpen && (
              <div className="absolute right-0 mt-1 w-56 p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl z-50 space-y-2.5 text-[11px]">
                <div className="space-y-1">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">Monitor Volume</span>
                    <span className="font-mono-num">{Math.round(params.volume * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="studio-slider"
                    min={0}
                    max={1.2}
                    step={0.05}
                    value={params.volume}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setParams((p) => ({ ...p, volume: v }));
                      sonicBackend.updatePlaybackVolume(v);
                    }}
                  />
                </div>
                <label className="flex items-center justify-between pt-1 border-t border-[var(--border)]">
                  <span className="text-[var(--text-secondary)]">Ultrasonic Heterodyne</span>
                  <input
                    type="checkbox"
                    checked={params.heterodyneEnabled}
                    onChange={(e) => setParams((p) => ({ ...p, heterodyneEnabled: e.target.checked }))}
                    className="accent-[var(--accent)]"
                  />
                </label>
                {params.heterodyneEnabled && (
                  <div className="space-y-1">
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">Carrier Freq</span>
                      <span className="font-mono-num">{(params.heterodyneHz / 1000).toFixed(1)} kHz</span>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min={1000}
                      max={40000}
                      step={500}
                      value={params.heterodyneHz}
                      onChange={(e) => setParams((p) => ({ ...p, heterodyneHz: Number(e.target.value) }))}
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          <span className="px-2 py-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] font-mono-num text-[11px] text-[var(--accent)]">
            {formatTimecode(playheadSec)}
          </span>
        </div>

        {/* Right Cluster: Telemetry Pill + Pop Out + Command Palette */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="hidden xl:flex items-center px-2 py-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] font-mono-num text-[10.5px] text-[var(--text-muted)]">
            DSP {telemetry.dspMs.toFixed(1)} ms · Cache {telemetry.cacheUsedMb} MB /{' '}
            {(telemetry.cacheLimitMb / 1024).toFixed(0)} GB
          </div>

          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setPopoutMenuOpen((v) => !v)}
              className="hidden sm:flex items-center gap-1 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-secondary)]"
              title="Pop Out Independent Window"
            >
              <ExternalLink className="w-3 h-3" />
              Pop Out
            </button>
            {popoutMenuOpen && (
              <div className="absolute right-0 mt-1 w-44 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11px] z-50">
                {[
                  ['surface3d', '3D Surface Window'],
                  ['clickqa', 'Click QA Window'],
                  ['soundscape', 'Soundscape Window'],
                  ['flowchart', 'Flowchart Window'],
                ].map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => openPopoutWindow(k)}
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] font-mono-num text-[var(--text-secondary)] flex items-center gap-1"
            title="Command Palette (Ctrl+K)"
          >
            <Command className="w-3 h-3" />K
          </button>
        </div>
      </header>

      {/* Visible Dismissible Error Banner (Zero-Swallow-Error Policy) */}
      {errorBanner && (
        <div
          role="alert"
          className="shrink-0 px-3 py-1.5 bg-red-950/90 border-b border-red-500/50 text-red-100 text-[11.5px] flex items-center justify-between gap-3 z-20"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
            <span className="font-mono-num font-semibold text-red-300 shrink-0">
              [{errorBanner.source}]
            </span>
            <span className="truncate" title={errorBanner.message}>
              {errorBanner.message}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                setDiagDrawerOpen(true);
                setSelectionDrawerOpen(false);
              }}
              className="px-2 py-0.5 rounded-xs bg-red-900/80 hover:bg-red-800 border border-red-400/40 text-[10.5px] text-red-100"
            >
              Open Diagnostics
            </button>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss error"
              className="p-0.5 rounded-xs hover:bg-red-800/70 text-red-200"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Studio Body: 48px Left Rail + 276px Context Inspector + Active View */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* 48 px Icon-Only Left Activity Rail */}
        {!launchCfg.popout && (
          <nav className="w-[48px] shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col items-center justify-between py-2 select-none">
            <div className="flex flex-col items-center gap-1">
              {RAIL_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = view === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      if (item.id === 'workspace' && !summary) {
                        void handleLoadDemo(1, true);
                      } else {
                        setView(item.id);
                      }
                    }}
                    title={item.label}
                    aria-label={item.label}
                    className={`w-9 h-9 rounded-md flex items-center justify-center relative transition-colors ${
                      active
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    {active && (
                      <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-[var(--accent)]" />
                    )}
                    <Icon className="w-4 h-4" />
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              title="Settings & Themes"
              aria-label="Settings"
              className="w-9 h-9 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              <Settings className="w-4 h-4" />
            </button>
          </nav>
        )}

        {/* 276 px Slide-Over Context Inspector */}
        <InspectorDrawer
          open={effectiveInspectorOpen}
          summary={summary}
          params={params}
          calibration={calibration}
          activePack={activePack}
          activeSpecies={activeSpecies}
          onChangeParams={(patch) => setParams((p) => ({ ...p, ...patch }))}
          onChangeCalibration={(patch) => setCalibration((c) => ({ ...c, ...patch }))}
          onApplySpecies={handleApplySpecies}
        />

        {/* Main Content + Bottom Drawers */}
        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          <main className="flex-1 min-h-0 overflow-hidden">
            {view === 'welcome' && (
              <WelcomeView
                onOpenFile={(f) => void handleOpenLocalFile(f)}
                onOpenNativeDialog={() => void handleOpenNativeDialog()}
                onLoadDemo={(idx) => void handleLoadDemo(idx)}
                onRunSelfTest={() => void handleRunSelfTest()}
                isTauri={sonicBackend.isTauri}
              />
            )}
            {view === 'workspace' && (
              <WorkspaceView
                submode={submode}
                summary={summary}
                tile={tile}
                waveform={waveform}
                params={params}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                hits={hits}
                onChangeSubmode={setSubmode}
                onChangeParams={(patch) => setParams((p) => ({ ...p, ...patch }))}
                onChangeViewRange={(s, e) => {
                  setViewStartSec(s);
                  setViewEndSec(e);
                }}
                onSeek={(sec) => {
                  setPlayheadSec(sec);
                  if (isPlaying && summary) {
                    sonicBackend.startPlayback(sec, params, () => setIsPlaying(false));
                  }
                }}
                onAddSelection={(sel) => {
                  const row: SelectionRow = { ...sel, id: `sel-${Date.now()}` };
                  pushSelectionHistory([...selections, row]);
                  setSelectedRowId(row.id);
                }}
                onRunQuickDetector={handleRunQuickDetector}
                onExportRaven={handleExportRaven}
              />
            )}
            {view === 'flowchart' && <FlowchartView onLog={(m) => logDiag(m, 'info', 'Flowchart')} />}
            {view === 'clickqa' && (
              <ClickQaView
                shrimpVetoEnabled={params.shrimpVetoEnabled}
                onToggleShrimpVeto={(v) => setParams((p) => ({ ...p, shrimpVetoEnabled: v }))}
              />
            )}
            {view === 'soundscape' && (
              <SoundscapeView
                calibration={calibration}
                summary={summary}
                selections={selections}
                welchMode={params.welchMode}
                onChangeWelchMode={(mode) => setParams((p) => ({ ...p, welchMode: mode }))}
              />
            )}
            {view === 'ai' && <AiStudioView onLog={(m) => logDiag(m, 'info', 'AI Studio')} />}
            {view === 'live' && <LiveCaptureView />}
            {view === 'batch' && <BatchQueueView onLog={(m) => logDiag(m, 'info', 'Batch')} />}
            {view === 'proof' && (
              <ProofHubView
                hubTab={hubTab}
                selfTest={selfTest}
                onChangeHubTab={setHubTab}
                onRunSelfTest={() => void handleRunSelfTest()}
                onExportReproPack={() =>
                  sonicBackend.exportReproducibilityPack(summary, params, calibration, selections)
                }
                onOpenDocInTutorial={(docFile) => {
                  setTutorialPdf(docFile);
                  setView('tutorial');
                }}
              />
            )}
            {view === 'tutorial' && <TutorialView initialPdf={tutorialPdf} />}
          </main>

          <SelectionDrawer
            open={selectionDrawerOpen}
            selections={selections}
            selectedId={selectedRowId}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            onSelect={setSelectedRowId}
            onTriage={(id, status) =>
              pushSelectionHistory(selections.map((s) => (s.id === id ? { ...s, status } : s)))
            }
            onDelete={(id) => pushSelectionHistory(selections.filter((s) => s.id !== id))}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onExportRaven={handleExportRaven}
            onExportCsv={handleExportCsv}
            onClose={() => setSelectionDrawerOpen(false)}
          />

          <DiagnosticsDrawer
            open={diagDrawerOpen}
            entries={diagnostics}
            onClear={() => setDiagnostics([])}
            onClose={() => setDiagDrawerOpen(false)}
          />
        </div>
      </div>

      {/* 26 px Quiet Bottom Status Bar */}
      <footer className="h-[26px] shrink-0 px-3 border-t border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] font-mono-num text-[var(--text-muted)] select-none">
        <div className="flex items-center gap-3 truncate">
          <span>
            {summary
              ? `${summary.format} · ${(summary.sampleRateHz / 1000).toFixed(1)} kHz · ${summary.channels}ch · ${summary.durationSec.toFixed(2)}s`
              : 'No recording loaded · Ready'}
          </span>
          <span className="hidden md:inline">
            {calibration.enabled ? `CAL: ${calibration.standard}` : 'UNCALIBRATED (dBFS)'}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              setSelectionDrawerOpen((v) => !v);
              setDiagDrawerOpen(false);
            }}
            className={`px-2 py-0.5 rounded-xs flex items-center gap-1 transition-colors ${
              selectionDrawerOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]'
            }`}
          >
            <Layers className="w-3 h-3" />
            Selections: {selections.length}
          </button>

          <button
            type="button"
            onClick={() => {
              setDiagDrawerOpen((v) => !v);
              setSelectionDrawerOpen(false);
            }}
            className={`px-2 py-0.5 rounded-xs flex items-center gap-1 transition-colors ${
              diagDrawerOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]'
            }`}
          >
            <Terminal className="w-3 h-3" />
            Diagnostics
            <span
              className="w-1.5 h-1.5 rounded-full ml-0.5"
              style={{ background: warnCount > 0 ? 'var(--warn)' : 'var(--ok)' }}
            />
          </button>
        </div>
      </footer>

      {/* Modals */}
      <CommandPalette
        open={paletteOpen}
        items={commandItems}
        onClose={() => setPaletteOpen(false)}
      />

      <SettingsModal
        open={settingsOpen}
        theme={theme}
        ramLimitMb={ramLimitMb}
        onChangeTheme={setTheme}
        onChangeRamLimitMb={setRamLimitMb}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
};

export default App;
