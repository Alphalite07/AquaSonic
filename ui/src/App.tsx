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
  HelpCircle,
  Layers,
  PanelLeft,
  Pause,
  Play,
  Radio,
  Repeat,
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
import { PanelErrorBoundary } from './components/ErrorBoundary';
import { InspectorDrawer } from './components/InspectorDrawer';
import { SelectionDrawer } from './components/SelectionDrawer';
import { SettingsModal } from './components/SettingsModal';
import { ShortcutsModal } from './components/ShortcutsModal';
import { DEMO_CLIPS, REGIONAL_PRESET_PACKS } from './data/presets';
import type {
  AudioSummary,
  CalibrationState,
  DetectorHit,
  DiagnosticEntry,
  DspParams,
  HubTabId,
  PopoutSyncPayload,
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
  loopPlayback: false,
};

const DEFAULT_CAL: CalibrationState = {
  enabled: false,
  hydrophoneSensDb: -172.0,
  preampGainDb: 20.0,
  vPeakFullScale: 1.0,
  tfFileName: null,
  tfText: null,
  standard: 'Uncalibrated (dBFS)',
};

const SPEED_OPTIONS = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 20.0];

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

const SESSION_STORAGE_KEY = 'soniclet.session.v1';

interface SavedSessionSnapshot {
  theme?: ThemeId;
  packId?: string;
  params?: Partial<DspParams>;
  calibration?: Partial<CalibrationState>;
  selections?: SelectionRow[];
  ramLimitMb?: number;
  lastNativePath?: string | null;
}

function loadSavedSession(): SavedSessionSnapshot {
  try {
    if (typeof localStorage === 'undefined') return {};
    const raw = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as SavedSessionSnapshot;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

export const App: React.FC = () => {
  const launchCfg = useMemo(() => parseUrlLaunchConfig(), []);
  const savedSession = useMemo(() => loadSavedSession(), []);

  const [theme, setTheme] = useState<ThemeId>(launchCfg.theme ?? savedSession.theme ?? 'obsidian');
  const [view, setView] = useState<ViewId>(
    launchCfg.welcome ? 'welcome' : launchCfg.view ?? (launchCfg.demo ? 'workspace' : 'welcome'),
  );
  const [submode, setSubmode] = useState<SubModeId>(launchCfg.submode ?? 'studio');
  const [hubTab, setHubTab] = useState<HubTabId>(launchCfg.hubtab ?? 1);
  const [tutorialPdf, setTutorialPdf] = useState('Tutorial.pdf');
  const [tutorialMode, setTutorialMode] = useState<'guide' | 'pdf'>('guide');

  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [selectionDrawerOpen, setSelectionDrawerOpen] = useState(false);
  const [diagDrawerOpen, setDiagDrawerOpen] = useState(false);
  const [fileMenuOpen, setFileMenuOpen] = useState(false);
  const [audioPopOpen, setAudioPopOpen] = useState(false);
  const [popoutMenuOpen, setPopoutMenuOpen] = useState(false);

  const [packId, setPackId] = useState(savedSession.packId ?? REGIONAL_PRESET_PACKS[0].pack_id);
  const [activeSpecies, setActiveSpecies] = useState<SpeciesPreset | null>(
    REGIONAL_PRESET_PACKS[0].presets[0],
  );

  const [summary, setSummary] = useState<AudioSummary | null>(null);
  const [activeChannel, setActiveChannel] = useState(0);
  const [params, setParams] = useState<DspParams>(() => ({
    ...DEFAULT_DSP,
    ...(savedSession.params ?? {}),
  }));
  const [calibration, setCalibration] = useState<CalibrationState>(() => ({
    ...DEFAULT_CAL,
    ...(savedSession.calibration ?? {}),
  }));
  const [calVersion, setCalVersion] = useState(0);
  const [tile, setTile] = useState<SpectrogramTile | null>(null);
  const [ltsaTile, setLtsaTile] = useState<SpectrogramTile | null>(null);
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [viewStartSec, setViewStartSec] = useState(0);
  const [viewEndSec, setViewEndSec] = useState(6);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [detectorBusy, setDetectorBusy] = useState(false);
  const [toastBanner, setToastBanner] = useState<{ kind: 'ok' | 'info' | 'warn'; text: string } | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  // Selections with bounded Undo / Redo history (auto-restored across reload!)
  const [selections, setSelections] = useState<SelectionRow[]>(() =>
    Array.isArray(savedSession.selections) ? savedSession.selections : [],
  );
  const [undoStack, setUndoStack] = useState<SelectionRow[][]>([]);
  const [redoStack, setRedoStack] = useState<SelectionRow[][]>([]);
  const [selectedRowId, setSelectedRowId] = useState<string | null>(null);
  const [hits, setHits] = useState<DetectorHit[]>([]);

  const [selfTest, setSelfTest] = useState<SelfTestReport | null>(null);
  const [ramLimitMb, setRamLimitMb] = useState(savedSession.ramLimitMb ?? 4096);
  const [lastNativePath, setLastNativePath] = useState<string | null>(savedSession.lastNativePath ?? null);
  const [telemetry, setTelemetry] = useState<TelemetryState>({
    dspMs: 0,
    cacheUsedMb: 0,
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
  const workspaceInputRef = useRef<HTMLInputElement | null>(null);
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

  const showToast = useCallback((text: string, kind: 'ok' | 'info' | 'warn' = 'info') => {
    setToastBanner({ kind, text });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToastBanner(null), 6500);
  }, []);

  // Auto-persist session state across reloads (selections capped safely to 2,000 for quota safety)
  useEffect(() => {
    try {
      if (typeof localStorage === 'undefined') return;
      const snap: SavedSessionSnapshot = {
        theme,
        packId,
        params,
        calibration: { ...calibration, tfText: null },
        selections: selections.slice(-2000),
        ramLimitMb,
        lastNativePath,
      };
      localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(snap));
    } catch {
      // Storage quota exceeded in private browsing; ignore without crashing
    }
  }, [theme, packId, params, calibration, selections, ramLimitMb, lastNativePath]);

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

  // Multi-monitor Pop-Out live sync via BroadcastChannel
  useEffect(() => {
    if (typeof BroadcastChannel === 'undefined') return;
    const ch = new BroadcastChannel('soniclet-sync-v1');
    if (launchCfg.popout) {
      ch.onmessage = (ev: MessageEvent<PopoutSyncPayload>) => {
        const d = ev.data;
        if (!d) return;
        setTheme(d.theme);
        setParams(d.params);
        setCalibration(d.calibration);
        setSelections(d.selections);
        setActiveChannel(d.channel);
        setViewStartSec(d.viewStartSec);
        setViewEndSec(d.viewEndSec);
        if (d.summary) setSummary(d.summary);
      };
      ch.postMessage({ requestSync: true });
      return () => ch.close();
    }
    ch.onmessage = (ev: MessageEvent<{ requestSync?: boolean }>) => {
      if (ev.data?.requestSync) {
        ch.postMessage({
          summary,
          viewStartSec,
          viewEndSec,
          channel: activeChannel,
          params,
          calibration,
          selections,
          theme,
        } satisfies PopoutSyncPayload);
      }
    };
    ch.postMessage({
      summary,
      viewStartSec,
      viewEndSec,
      channel: activeChannel,
      params,
      calibration,
      selections,
      theme,
    } satisfies PopoutSyncPayload);
    return () => ch.close();
  }, [launchCfg.popout, summary, viewStartSec, viewEndSec, activeChannel, params, calibration, selections, theme]);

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
      // Bound undo stack memory cleanly so 50k+ click sessions never OOM
      if (selections.length <= 5000) {
        setUndoStack((u) => [...u.slice(-11), selections]);
      }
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
      setActiveChannel(0);
      const initialEnd = Math.min(s.durationSec, 30.0);
      setViewStartSec(0);
      setViewEndSec(Math.max(0.05, initialEnd));
      setPlayheadSec(0);
      setIsPlaying(false);
      setIsPaused(false);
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

  const handleCloseFile = useCallback(async () => {
    await sonicBackend.closeAudio();
    setSummary(null);
    setActiveChannel(0);
    setTile(null);
    setLtsaTile(null);
    setWaveform(null);
    setHits([]);
    setIsPlaying(false);
    setIsPaused(false);
    setPlayheadSec(0);
    setView('welcome');
    logDiag('Closed active recording and freed audio/tile caches.');
  }, [logDiag]);

  const handleLoadDemo = useCallback(
    async (demoIndex: 1 | 2 | 3, switchView = true) => {
      try {
        const s = await sonicBackend.loadDemoClip(demoIndex);
        applyLoadedSummary(
          s,
          switchView,
          `Loaded demo clip #${demoIndex}: ${s.name} (${s.sampleRateHz} Hz, ${s.channels}ch, ${s.durationSec.toFixed(2)}s)`,
        );
      } catch (err) {
        logDiag(`Demo load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Demo');
      }
    },
    [applyLoadedSummary, logDiag],
  );

  const handleOpenLocalFile = useCallback(
    async (file: File) => {
      try {
        const s = await sonicBackend.loadLocalFile(file);
        applyLoadedSummary(s, true);
      } catch (err) {
        logDiag(`Local file load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
      }
    },
    [applyLoadedSummary, logDiag],
  );

  const handleOpenAudioPath = useCallback(
    async (path: string) => {
      try {
        const s = await sonicBackend.openAudioPath(path);
        setLastNativePath(path);
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      } catch (err) {
        logDiag(`Native file load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
      }
    },
    [applyLoadedSummary, logDiag],
  );

  const handleOpenNativeDialog = useCallback(async () => {
    try {
      const s = await sonicBackend.openNativeFileDialog();
      if (s) {
        if (s.path) setLastNativePath(s.path);
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      }
    } catch (err) {
      logDiag(`File dialog failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
    }
  }, [applyLoadedSummary, logDiag]);

  const triggerOpenFile = useCallback(() => {
    if (sonicBackend.isTauri) {
      void handleOpenNativeDialog();
    } else {
      fileInputRef.current?.click();
    }
  }, [handleOpenNativeDialog]);

  const handleChangeCalibration = useCallback(
    (patch: Partial<CalibrationState>) => {
      setCalibration((prev) => {
        const next: CalibrationState = {
          ...prev,
          ...patch,
          standard:
            patch.enabled === false
              ? 'Uncalibrated (dBFS)'
              : patch.standard ?? (prev.tfFileName ? 'Triton .tf' : 'ISO 18405:2017'),
        };
        void sonicBackend
          .setCalibration(next)
          .then(() => {
            setCalVersion((v) => v + 1);
            logDiag(
              next.enabled
                ? `Calibration applied: ${next.standard} (Sens ${next.hydrophoneSensDb} dB, Gain ${next.preampGainDb} dB, V_pk ${next.vPeakFullScale} V)`
                : 'Calibration set to Uncalibrated (dBFS)',
              'info',
              'Metrology',
            );
          })
          .catch((err) => {
            logDiag(`Calibration update failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
          });
        return next;
      });
    },
    [logDiag],
  );

  const handleLoadTfFile = useCallback(
    (name: string, text: string) => {
      void sonicBackend
        .loadTfFile(name, text)
        .then((info) => {
          setCalibration((prev) => ({
            ...prev,
            enabled: true,
            tfFileName: name,
            tfText: text,
            standard: 'Triton .tf',
          }));
          setCalVersion((v) => v + 1);
          logDiag(
            `Loaded Triton .tf '${name}' (${info.pointCount} pts, ${info.minHz.toFixed(0)}–${info.maxHz.toFixed(0)} Hz)`,
            'info',
            'Metrology',
          );
        })
        .catch((err) => {
          logDiag(`Failed to parse .tf '${name}': ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
        });
    },
    [logDiag],
  );

  const handleClearTfFile = useCallback(() => {
    void sonicBackend
      .clearCalibration()
      .then(() => {
        setCalibration(DEFAULT_CAL);
        setCalVersion((v) => v + 1);
        logDiag('Unloaded calibration curve; reverted to Uncalibrated (dBFS)', 'info', 'Metrology');
      })
      .catch((err) => {
        logDiag(`Clear calibration failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
      });
  }, [logDiag]);

  const handleChangeRamLimitMb = useCallback(
    (mb: number) => {
      setRamLimitMb(mb);
      void sonicBackend.setMemoryBudget(mb).then((snap) => {
        if (snap) {
          setTelemetry((t) => ({
            ...t,
            cacheUsedMb: Number(snap.cache_used_mb.toFixed(1)),
            cacheLimitMb: snap.total_budget_mb,
          }));
        }
        logDiag(`LRU cache budget updated to ${mb} MB`, 'info', 'Memory');
      });
    },
    [logDiag],
  );

  const handleResetDefaults = useCallback(() => {
    setTheme('obsidian');
    setParams(DEFAULT_DSP);
    setCalibration(DEFAULT_CAL);
    handleChangeRamLimitMb(4096);
    void sonicBackend.clearCalibration().then(() => setCalVersion((v) => v + 1));
    logDiag('Reset all Studio Settings (Theme, DSP, Calibration, RAM Budget) to defaults.', 'info', 'Settings');
  }, [handleChangeRamLimitMb, logDiag]);

  const handleRunSelfTest = useCallback(async () => {
    try {
      const report = await sonicBackend.runLiveSelfTest();
      setSelfTest(report);
      setView('proof');
      setHubTab(1);
      logDiag(`Live 10-Check Self-Test: ${report.totalPassed}/${report.totalChecks} PASS in ${report.totalDurationMs} ms`);
    } catch (err) {
      logDiag(`Self-test failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'SelfTest');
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
      } else if (!launchCfg.welcome && launchCfg.view && launchCfg.view !== 'welcome' && !launchCfg.popout) {
        await handleLoadDemo(1, false);
      }
      if (launchCfg.autorun) {
        try {
          const rep = await sonicBackend.runLiveSelfTest();
          setSelfTest(rep);
        } catch (err) {
          logDiag(`Autorun self-test failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'SelfTest');
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Recompute spectrogram tile, optional LTSA tile (for Triton 4-Panel), & waveform
  useEffect(() => {
    if (!summary) return;
    let cancelled = false;
    const dspMode =
      submode === 'wavelet'
        ? 'wavelet'
        : submode === 'cepstrogram'
          ? 'cepstrogram'
          : submode === 'ltsa'
            ? 'ltsa'
            : submode === 'mel'
              ? 'mel'
              : 'stft';

    const jobs: [
      Promise<SpectrogramTile>,
      Promise<WaveformData>,
      Promise<SpectrogramTile | null>,
    ] = [
      sonicBackend.computeSpectrogramTile(activeChannel, viewStartSec, viewEndSec, params, dspMode),
      sonicBackend.getWaveformAsync(activeChannel, viewStartSec, viewEndSec, 600),
      submode === 'triton'
        ? sonicBackend.computeSpectrogramTile(activeChannel, 0, summary.durationSec, params, 'ltsa')
        : Promise.resolve(null),
    ];

    void Promise.all(jobs)
      .then(async ([nextTile, nextWaveform, nextLtsa]) => {
        if (cancelled) return;
        setTile(nextTile);
        setWaveform(nextWaveform);
        if (nextLtsa) setLtsaTile(nextLtsa);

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

        const snap = await sonicBackend.getTelemetry();
        if (!cancelled) {
          setTelemetry((t) => ({
            ...t,
            dspMs: Number(nextTile.computeMs.toFixed(1)),
            cacheUsedMb: snap ? Number(snap.cache_used_mb.toFixed(1)) : t.cacheUsedMb,
            cacheLimitMb: snap ? snap.total_budget_mb : ramLimitMb,
          }));
        }
      })
      .catch((err) => {
        if (!cancelled) {
          logDiag(`Tile compute failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'DSP');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    summary,
    activeChannel,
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
    calVersion,
    submode,
    ramLimitMb,
    logDiag,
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
      const pos = sonicBackend.pausePlayback();
      setPlayheadSec(pos);
      setIsPlaying(false);
      setIsPaused(true);
    } else if (isPaused) {
      sonicBackend.resumePlayback();
      setIsPlaying(true);
      setIsPaused(false);
    } else {
      const startAt =
        playheadSec >= summary.durationSec - 0.05 || playheadSec < 0
          ? viewStartSec
          : playheadSec;
      sonicBackend.startPlayback(
        startAt,
        summary.durationSec,
        activeChannel,
        params,
        params.loopPlayback,
        () => {
          setIsPlaying(false);
          setIsPaused(false);
        },
      );
      setIsPlaying(true);
      setIsPaused(false);
    }
  }, [summary, isPlaying, isPaused, playheadSec, viewStartSec, viewEndSec, activeChannel, params]);

  const handlePlayRange = useCallback(
    (startSec: number, endSec: number) => {
      if (!summary) return;
      setPlayheadSec(startSec);
      sonicBackend.startPlayback(
        startSec,
        endSec,
        activeChannel,
        params,
        false,
        () => {
          setIsPlaying(false);
          setIsPaused(false);
        },
      );
      setIsPlaying(true);
      setIsPaused(false);
    },
    [summary, activeChannel, params],
  );

  const handleStop = useCallback(() => {
    sonicBackend.stopPlayback();
    setIsPlaying(false);
    setIsPaused(false);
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

  const handleRunDetector = useCallback(
    (
      detectorMethod?: string,
      snrDb = 6.0,
      opts?: { lowHz?: number; highHz?: number; fullFile?: boolean; paramsJson?: string },
    ) => {
      if (!summary) {
        setErrorBanner({ source: 'Detector', message: 'Load an audio file before running a detector.' });
        return;
      }
      const det = detectorMethod ?? activeSpecies?.recommended_detector ?? 'WhistleMoan + ROCCA';
      setDetectorBusy(true);
      void sonicBackend
        .runDetectorsAsync(det, activeChannel, viewStartSec, viewEndSec, params, snrDb, opts)
        .then((res) => {
          setHits(res.hits);
          const asRows: SelectionRow[] = res.hits.map((h) => ({
            id: h.id,
            beginTimeSec: Number(h.tStart.toFixed(3)),
            endTimeSec: Number(h.tEnd.toFixed(3)),
            lowFreqHz: Math.round(h.fLow),
            highFreqHz: Math.round(h.fHigh),
            peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
            deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
            deltaFreqHz: Math.round(h.fHigh - h.fLow),
            snrDb: h.snrDb ?? 0,
            label: h.detector,
            species: h.label,
            status: 'unreviewed',
            confidence: h.score,
            source: 'detector',
            channel: activeChannel,
            notes: h.notes ?? '',
          }));
          if (asRows.length > 0) {
            pushSelectionHistory([...selections, ...asRows]);
            showToast(`${res.summary} (${res.computeMs.toFixed(1)} ms)`, 'ok');
          } else {
            showToast(
              `${res.summary} (${res.computeMs.toFixed(1)} ms) — try lowering threshold or widening band`,
              'warn',
            );
          }
          logDiag(`${res.summary} [${res.computeMs.toFixed(1)} ms]`, 'info', 'Detector');
        })
        .catch((err) => {
          logDiag(`Detector failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Detector');
        })
        .finally(() => {
          setDetectorBusy(false);
        });
    },
    [summary, activeSpecies, activeChannel, viewStartSec, viewEndSec, params, pushSelectionHistory, selections, logDiag, showToast],
  );

  const handleAddSelection = useCallback(
    (sel: Omit<SelectionRow, 'id'>) => {
      const id = `sel-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`;
      const row: SelectionRow = { ...sel, id, channel: activeChannel };
      pushSelectionHistory([...selections, row]);
      setSelectedRowId(id);
      if (summary) {
        void sonicBackend
          .computeSelectionMetrics(activeChannel, row.beginTimeSec, row.endTimeSec, row.lowFreqHz, row.highFreqHz)
          .then(({ peakFreqHz, snrDb }) => {
            setSelections((prev) =>
              prev.map((s) => (s.id === id ? { ...s, peakFreqHz, snrDb } : s)),
            );
          })
          .catch((err) => {
            logDiag(`Selection metrics failed: ${err instanceof Error ? err.message : String(err)}`, 'warn', 'Metrics');
          });
      }
    },
    [activeChannel, pushSelectionHistory, selections, summary, logDiag],
  );

  const handleUpdateSelection = useCallback(
    (id: string, patch: Partial<SelectionRow>) => {
      pushSelectionHistory(
        selections.map((s) => {
          if (s.id !== id) return s;
          const next = { ...s, ...patch };
          next.deltaTimeMs = Math.max(1, Math.round((next.endTimeSec - next.beginTimeSec) * 1000));
          next.deltaFreqHz = Math.max(1, Math.round(next.highFreqHz - next.lowFreqHz));
          return next;
        }),
      );
    },
    [pushSelectionHistory, selections],
  );

  const handleJumpToTime = useCallback(
    (tSec: number, spanSec?: number) => {
      if (!summary) return;
      const span = Math.min(summary.durationSec, Math.max(0.5, spanSec ?? Math.min(4, viewEndSec - viewStartSec)));
      const s = Math.max(0, Math.min(summary.durationSec - span, tSec - span * 0.5));
      const e = Math.min(summary.durationSec, s + span);
      setViewStartSec(s);
      setViewEndSec(e);
      setPlayheadSec(tSec);
      setView('workspace');
    },
    [summary, viewStartSec, viewEndSec],
  );

  const handleSaveWorkspaceJson = useCallback(() => {
    const ws = {
      schema: 'soniclet.workspace.v1',
      version: '1.0.0',
      theme,
      packId,
      activeChannel,
      viewStartSec,
      viewEndSec,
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
  }, [theme, packId, activeChannel, viewStartSec, viewEndSec, params, calibration, selections, logDiag]);

  const handleLoadWorkspaceFile = useCallback(
    async (file: File) => {
      try {
        const text = await file.text();
        const ws = JSON.parse(text) as {
          theme?: ThemeId;
          packId?: string;
          activeChannel?: number;
          viewStartSec?: number;
          viewEndSec?: number;
          params?: Partial<DspParams>;
          calibration?: Partial<CalibrationState>;
          selections?: SelectionRow[];
        };
        if (ws.theme) setTheme(ws.theme);
        if (ws.packId) setPackId(ws.packId);
        if (typeof ws.activeChannel === 'number') setActiveChannel(ws.activeChannel);
        if (typeof ws.viewStartSec === 'number' && typeof ws.viewEndSec === 'number' && ws.viewEndSec > ws.viewStartSec) {
          setViewStartSec(ws.viewStartSec);
          setViewEndSec(ws.viewEndSec);
        }
        if (ws.params) setParams((p) => ({ ...p, ...ws.params }));
        if (ws.calibration) {
          const nextCal: CalibrationState = { ...DEFAULT_CAL, ...ws.calibration };
          setCalibration(nextCal);
          await sonicBackend.setCalibration(nextCal);
          setCalVersion((v) => v + 1);
        }
        if (Array.isArray(ws.selections)) {
          pushSelectionHistory(ws.selections);
        }
        logDiag(`Restored workspace from ${file.name} (${ws.selections?.length ?? 0} selections)`);
      } catch (err) {
        sonicBackend.reportError('LoadWorkspace', err);
      }
    },
    [pushSelectionHistory, logDiag],
  );

  // Global keyboard shortcuts with bulletproof input/textarea/select/contentEditable guard
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        Boolean(target) &&
        (target!.tagName === 'INPUT' ||
          target!.tagName === 'TEXTAREA' ||
          target!.tagName === 'SELECT' ||
          target!.isContentEditable);

      if (e.key === 'Escape') {
        setPaletteOpen(false);
        setSettingsOpen(false);
        setShortcutsOpen(false);
        setFileMenuOpen(false);
        setAudioPopOpen(false);
        setPopoutMenuOpen(false);
        return;
      }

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
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        triggerOpenFile();
        return;
      }
      if (inInput) return;

      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && e.shiftKey) {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleUndo();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      if (e.code === 'Space' && view === 'workspace') {
        e.preventDefault();
        togglePlay();
      } else if ((e.key === 'b' || e.key === 'B') && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters }));
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedRowId && view !== 'flowchart') {
        e.preventDefault();
        pushSelectionHistory(selections.filter((s) => s.id !== selectedRowId));
        setSelectedRowId(null);
      } else if ((e.key === 'y' || e.key === 'Y') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'accepted' } : s)),
        );
      } else if ((e.key === 'n' || e.key === 'N') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'rejected' } : s)),
        );
      } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && view === 'workspace' && summary) {
        e.preventDefault();
        const span = viewEndSec - viewStartSec;
        const delta = span * 0.25 * (e.key === 'ArrowRight' ? 1 : -1);
        const nextStart = Math.max(0, Math.min(summary.durationSec - span, viewStartSec + delta));
        setViewStartSec(nextStart);
        setViewEndSec(Math.min(summary.durationSec, nextStart + span));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    handleUndo,
    handleRedo,
    togglePlay,
    triggerOpenFile,
    view,
    selectedRowId,
    selections,
    pushSelectionHistory,
    summary,
    viewStartSec,
    viewEndSec,
  ]);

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
        action: () => handleRunDetector(),
      },
      {
        id: 'ab-toggle',
        group: 'DSP',
        label: 'Toggle A/B Filter & Denoise Bypass',
        hint: 'B',
        action: () => setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters })),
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
        action: () => void sonicBackend.exportReproducibilityPackZip(summary, params, calibration, selections),
      },
      {
        id: 'shortcuts',
        group: 'Help',
        label: 'Open Keyboard Shortcuts Reference',
        hint: '?',
        action: () => setShortcutsOpen(true),
      },
      ...(summary
        ? [
            {
              id: 'close-file',
              group: 'File',
              label: 'Close Active Recording',
              action: () => void handleCloseFile(),
            },
          ]
        : []),
      ...(['obsidian', 'ocean', 'daylight', 'night'] as ThemeId[]).map((t) => ({
        id: `theme-${t}`,
        group: 'Theme',
        label: `Theme: ${t.charAt(0).toUpperCase() + t.slice(1)}`,
        action: () => setTheme(t),
      })),
    ],
    [
      activeSpecies,
      handleLoadDemo,
      handleRunDetector,
      handleRunSelfTest,
      handleCloseFile,
      summary,
      params,
      calibration,
      selections,
    ],
  );

  const openPopout = (kind: string, label: string) => {
    const targetView: ViewId = kind === 'surface3d' ? 'workspace' : (kind as ViewId);
    const targetSub: SubModeId | undefined = kind === 'surface3d' ? 'surface3d' : undefined;
    void sonicBackend.openPopoutWindow(kind, `Soniclet — ${label}`, targetView, targetSub, theme);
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
      {/* Hidden local audio & workspace file inputs */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".wav,.flac,.ogg,.mp3,.xwav,.ltsa,.sud,.hrp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) void handleOpenLocalFile(f);
        }}
      />
      <input
        ref={workspaceInputRef}
        type="file"
        accept=".json,.soniclet.json"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) void handleLoadWorkspaceFile(f);
        }}
      />

      {/* 38 px Quiet Top Studio Bar */}
      <header className="h-[38px] shrink-0 px-2 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 select-none z-30">
        {/* Left Cluster: Logo + Sidebar Toggle + File Menu + Active File Pill + Channel + Regional Preset */}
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
              <div className="absolute left-0 mt-1 w-64 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11.5px] z-50">
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    triggerOpenFile();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)] flex justify-between"
                >
                  <span>Open Audio / LTSA...</span>
                  <span className="text-[10px] font-mono-num text-[var(--text-muted)]">Ctrl+O</span>
                </button>
                {summary && (
                  <button
                    type="button"
                    onClick={() => {
                      setFileMenuOpen(false);
                      void handleCloseFile();
                    }}
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--err)]"
                  >
                    Close Active Recording
                  </button>
                )}
                <div className="my-1 border-t border-[var(--border)]" />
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
                    workspaceInputRef.current?.click();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                >
                  Load Workspace (.soniclet.json)...
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    void sonicBackend.exportReproducibilityPackZip(summary, params, calibration, selections);
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--accent)]"
                >
                  Export Reproducibility Pack (.zip)
                </button>
              </div>
            )}
          </div>

          {/* Active File Pill + Close Button */}
          {summary && (
            <span
              className="hidden lg:inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] max-w-[190px]"
              title={summary.name}
            >
              <span className="truncate">{summary.name}</span>
              <button
                type="button"
                onClick={() => void handleCloseFile()}
                aria-label="Close active recording"
                title="Close Recording"
                className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] hover:text-[var(--err)] text-[var(--text-muted)] shrink-0"
              >
                <X className="w-3 h-3" />
              </button>
            </span>
          )}

          {/* Multi-Channel Selector */}
          {summary && summary.channels > 1 && (
            <select
              value={activeChannel}
              onChange={(e) => setActiveChannel(Number(e.target.value))}
              aria-label="Active Audio Channel"
              title="Switch Active Channel"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--accent)] outline-none cursor-pointer"
            >
              {Array.from({ length: summary.channels }, (_, ch) => (
                <option key={ch} value={ch}>
                  Ch {ch + 1}
                </option>
              ))}
            </select>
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

        {/* Center Cluster: Compact Transport + Loop + Speed + A/B Bypass + Audio Popover + Timecode */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={togglePlay}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title={isPlaying ? 'Pause (Space)' : isPaused ? 'Resume (Space)' : 'Play Window (Space)'}
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? (
              <Pause className="w-3.5 h-3.5 text-[var(--accent)]" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
          </button>
          <button
            type="button"
            onClick={handleStop}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title="Stop"
            aria-label="Stop"
          >
            <Square className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setParams((p) => ({ ...p, loopPlayback: !p.loopPlayback }))}
            disabled={!summary}
            className={`p-1.5 rounded-sm border disabled:opacity-40 transition-colors ${
              params.loopPlayback
                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
            title="Toggle Loop Playback"
            aria-label="Loop Playback"
          >
            <Repeat className="w-3.5 h-3.5" />
          </button>

          <select
            value={params.playbackSpeed}
            onChange={(e) => setParams((p) => ({ ...p, playbackSpeed: Number(e.target.value) }))}
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-secondary)] outline-none"
            title="Playback Speed (0.05x – 20x)"
            aria-label="Playback Speed"
          >
            {SPEED_OPTIONS.map((spd) => (
              <option key={spd} value={spd}>
                {spd < 1 ? spd.toFixed(2) : spd % 1 === 0 ? `${spd.toFixed(0)}` : spd.toFixed(1)}x
              </option>
            ))}
          </select>

          {/* A/B Filter/Denoise Bypass Toggle Pill */}
          <button
            type="button"
            onClick={() => setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters }))}
            className={`px-2 py-0.5 rounded-sm border text-[11px] font-mono-num transition-colors ${
              params.bypassFilters
                ? 'border-[var(--warn)] bg-[var(--warn-soft)] text-[var(--warn)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
            title="A/B Bypass Zero-Phase Filter, Shrimp Veto & Denoise (B)"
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
                      max={90000}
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

        {/* Right Cluster: Telemetry Pill + Pop Out + Shortcuts (?) + Command Palette */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="hidden xl:flex items-center px-2 py-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] font-mono-num text-[10.5px] text-[var(--text-muted)]">
            DSP {telemetry.dspMs.toFixed(1)} ms · Cache {telemetry.cacheUsedMb.toFixed(0)} MB /{' '}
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
                    onClick={() => openPopout(k, label)}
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
            onClick={() => setShortcutsOpen(true)}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[var(--text-secondary)]"
            title="Keyboard Shortcuts (?)"
            aria-label="Keyboard Shortcuts"
          >
            <HelpCircle className="w-3.5 h-3.5" />
          </button>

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

      {/* Theme-Safe Visible Dismissible Error Banner */}
      {errorBanner && (
        <div
          role="alert"
          className="shrink-0 px-3 py-1.5 border-b text-[11.5px] flex items-center justify-between gap-3 z-20"
          style={{
            background: 'var(--err-soft)',
            borderColor: 'var(--err)',
            color: 'var(--text-primary)',
          }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertCircle className="w-4 h-4 shrink-0" style={{ color: 'var(--err)' }} />
            <span className="font-mono-num font-semibold shrink-0" style={{ color: 'var(--err)' }}>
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
              className="px-2 py-0.5 rounded-xs bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] border border-[var(--border-strong)] text-[10.5px] text-[var(--text-primary)]"
            >
              Open Diagnostics
            </button>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss error"
              className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Visible Auto-Dismissing Detector & Action Toast */}
      {toastBanner && (
        <div
          role="status"
          className="shrink-0 px-3 py-1.5 border-b text-[11.5px] flex items-center justify-between gap-3 z-20"
          style={{
            background:
              toastBanner.kind === 'ok'
                ? 'var(--ok-soft)'
                : toastBanner.kind === 'warn'
                  ? 'var(--warn-soft)'
                  : 'var(--accent-soft)',
            borderColor:
              toastBanner.kind === 'ok'
                ? 'var(--ok)'
                : toastBanner.kind === 'warn'
                  ? 'var(--warn)'
                  : 'var(--accent)',
            color: 'var(--text-primary)',
          }}
        >
          <span className="font-mono-num truncate" title={toastBanner.text}>
            {toastBanner.text}
          </span>
          <button
            type="button"
            onClick={() => setToastBanner(null)}
            aria-label="Dismiss notification"
            className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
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
                    onClick={() => setView(item.id)}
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
          onChangeCalibration={handleChangeCalibration}
          onLoadTfFile={handleLoadTfFile}
          onClearTfFile={handleClearTfFile}
          onApplySpecies={handleApplySpecies}
        />

        {/* Main Content + Bottom Drawers */}
        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          <main className="flex-1 min-h-0 overflow-hidden">
            <PanelErrorBoundary
              key={view}
              panelName={view.toUpperCase()}
              onErrorLog={(panel, msg) => logDiag(msg, 'error', `ErrorBoundary:${panel}`)}
            >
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
                ltsaTile={ltsaTile}
                waveform={waveform}
                params={params}
                calibration={calibration}
                channel={activeChannel}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                detectorBusy={detectorBusy}
                onChangeSubmode={setSubmode}
                onChangeParams={(patch) => setParams((p) => ({ ...p, ...patch }))}
                onChangeViewRange={(s, e) => {
                  setViewStartSec(s);
                  setViewEndSec(e);
                }}
                onSeek={(sec) => {
                  setPlayheadSec(sec);
                  if (isPlaying && summary) {
                    sonicBackend.startPlayback(
                      sec,
                      viewEndSec,
                      activeChannel,
                      params,
                      params.loopPlayback,
                      () => {
                        setIsPlaying(false);
                        setIsPaused(false);
                      },
                    );
                  }
                }}
                onAddSelection={handleAddSelection}
                onSelectSelection={setSelectedRowId}
                onTriageSelection={(id, status) =>
                  pushSelectionHistory(selections.map((s) => (s.id === id ? { ...s, status } : s)))
                }
                onDeleteSelection={(id) => {
                  pushSelectionHistory(selections.filter((s) => s.id !== id));
                  if (selectedRowId === id) setSelectedRowId(null);
                }}
                onUpdateSelection={handleUpdateSelection}
                onPlaySelection={(sel) => handlePlayRange(sel.beginTimeSec, sel.endTimeSec)}
                onRunDetector={handleRunDetector}
                onCancelDetector={() => void sonicBackend.cancelActiveOperation()}
                onExportRaven={() => void sonicBackend.exportSelections('raven_tsv', selections)}
                onLoadDemo={(idx) => void handleLoadDemo(idx)}
                onOpenFile={triggerOpenFile}
              />
            )}
            {view === 'flowchart' && (
              <FlowchartView
                summary={summary}
                channel={activeChannel}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                onAddDetections={(detHits) => {
                  setHits(detHits);
                  const rows: SelectionRow[] = detHits.map((h) => ({
                    id: h.id,
                    beginTimeSec: Number(h.tStart.toFixed(3)),
                    endTimeSec: Number(h.tEnd.toFixed(3)),
                    lowFreqHz: Math.round(h.fLow),
                    highFreqHz: Math.round(h.fHigh),
                    peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
                    deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
                    deltaFreqHz: Math.round(h.fHigh - h.fLow),
                    snrDb: h.snrDb ?? 0,
                    label: h.detector,
                    species: h.label,
                    status: 'unreviewed',
                    confidence: h.score,
                    source: 'detector',
                    channel: activeChannel,
                    notes: h.notes ?? '',
                  }));
                  if (rows.length > 0) pushSelectionHistory([...selections, ...rows]);
                }}
                onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'Flowchart')}
              />
            )}
            {view === 'clickqa' && (
              <ClickQaView
                summary={summary}
                channel={activeChannel}
                params={params}
                shrimpVetoEnabled={params.shrimpVetoEnabled}
                onToggleShrimpVeto={(v) => setParams((p) => ({ ...p, shrimpVetoEnabled: v }))}
                onPlayRange={handlePlayRange}
                onPushSelections={(rows) => pushSelectionHistory([...selections, ...rows])}
                onLog={(m) => logDiag(m, 'info', 'ClickQA')}
              />
            )}
            {view === 'soundscape' && (
              <SoundscapeView
                calibration={calibration}
                summary={summary}
                channel={activeChannel}
                selections={selections}
                welchMode={params.welchMode}
                onChangeWelchMode={(mode) => setParams((p) => ({ ...p, welchMode: mode }))}
              />
            )}
            {view === 'ai' && (
              <AiStudioView
                summary={summary}
                channel={activeChannel}
                selections={selections}
                onJumpToTime={handleJumpToTime}
                onAddSelections={(rows) => pushSelectionHistory([...selections, ...rows])}
                onLog={(m) => logDiag(m, 'info', 'AI Studio')}
              />
            )}
            {view === 'live' && (
              <LiveCaptureView
                onOpenRecordedFile={(f) => void handleOpenLocalFile(f)}
                onSummaryLoaded={(s) => applyLoadedSummary(s, true, `Opened live recording: ${s.name}`)}
                onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'LiveCapture')}
              />
            )}
            {view === 'batch' && (
              <BatchQueueView onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'Batch')} />
            )}
            {view === 'proof' && (
              <ProofHubView
                hubTab={hubTab}
                selfTest={selfTest}
                onChangeHubTab={setHubTab}
                onRunSelfTest={() => void handleRunSelfTest()}
                onExportReproPack={() =>
                  void sonicBackend.exportReproducibilityPackZip(summary, params, calibration, selections)
                }
                onOpenDocInTutorial={(docFile) => {
                  setTutorialPdf(docFile);
                  setTutorialMode('pdf');
                  setView('tutorial');
                }}
              />
            )}
            {view === 'tutorial' && (
              <TutorialView initialPdf={tutorialPdf} initialMode={tutorialMode} />
            )}
            </PanelErrorBoundary>
          </main>

          <SelectionDrawer
            open={selectionDrawerOpen}
            selections={selections}
            selectedId={selectedRowId}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            hasAudio={Boolean(summary)}
            onSelect={setSelectedRowId}
            onJump={(sel) =>
              handleJumpToTime(
                (sel.beginTimeSec + sel.endTimeSec) * 0.5,
                Math.max(1.0, (sel.endTimeSec - sel.beginTimeSec) * 4),
              )
            }
            onPlay={(sel) => handlePlayRange(sel.beginTimeSec, sel.endTimeSec)}
            onUpdate={handleUpdateSelection}
            onTriage={(id, status) =>
              pushSelectionHistory(selections.map((s) => (s.id === id ? { ...s, status } : s)))
            }
            onDelete={(id) => {
              pushSelectionHistory(selections.filter((s) => s.id !== id));
              if (selectedRowId === id) setSelectedRowId(null);
            }}
            onDeleteMany={(ids) => {
              const set = new Set(ids);
              pushSelectionHistory(selections.filter((s) => !set.has(s.id)));
              if (selectedRowId && set.has(selectedRowId)) setSelectedRowId(null);
            }}
            onClearAll={() => {
              pushSelectionHistory([]);
              setSelectedRowId(null);
            }}
            onImportSelections={(rows) => {
              pushSelectionHistory([...selections, ...rows]);
              logDiag(`Imported ${rows.length} selections`, 'info', 'Selections');
            }}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onExportFormat={(fmt) => void sonicBackend.exportSelections(fmt, selections)}
            onExportWavClip={(sel) => void sonicBackend.exportSelectionWavClip(sel, activeChannel, params)}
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
              ? `${summary.format} · ${(summary.sampleRateHz / 1000).toFixed(1)} kHz · ${summary.channels}ch (Ch ${activeChannel + 1}) · ${summary.durationSec.toFixed(2)}s`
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
        onChangeRamLimitMb={handleChangeRamLimitMb}
        onResetDefaults={handleResetDefaults}
        onClose={() => setSettingsOpen(false)}
      />

      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
    </div>
  );
};

export default App;
