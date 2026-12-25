import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  addEdge,
  Background,
  Controls,
  type Edge,
  Handle,
  MiniMap,
  type Node,
  type NodeProps,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
} from '@xyflow/react';
import {
  Copy,
  Download,
  LayoutGrid,
  Loader2,
  Maximize2,
  Play,
  Plus,
  Power,
  Redo2,
  RotateCcw,
  Trash2,
  Undo2,
  Unlink,
  Upload,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AudioSummary,
  DetectorHit,
  RustFlowGraph,
  RustFlowNode,
} from '../types/soniclet';

type NodeKindKey =
  | 'AudioInput'
  | 'Decimator'
  | 'BandpassFilter'
  | 'Spectrogram'
  | 'LtsaBuilder'
  | 'ShrimpVeto'
  | 'SpectralDenoise'
  | 'BledDetector'
  | 'SpiceClick'
  | 'PamGuardClickClassifier'
  | 'WhistleMoan'
  | 'GplDetector'
  | 'AirgunDetector'
  | 'FinWhaleIndex'
  | 'ShipDetector'
  | 'FishChorus'
  | 'SpermIpi'
  | 'RightWhaleUpsweep'
  | 'RoccaClassifier'
  | 'OnnxModel'
  | 'TdoaBearing'
  | 'Beamformer2D'
  | 'SelectionSink';

interface NodeCatalogEntry {
  kindKey: NodeKindKey;
  label: string;
  category: 'Input' | 'DSP' | 'Veto' | 'Detector' | 'Classifier' | 'Localization' | 'Export';
  defaultParams: Record<string, number | string | boolean>;
}

const NODE_CATALOG: NodeCatalogEntry[] = [
  { kindKey: 'AudioInput', label: 'Audio Input', category: 'Input', defaultParams: {} },
  { kindKey: 'Decimator', label: 'Decimator', category: 'DSP', defaultParams: { factor: 4 } },
  { kindKey: 'BandpassFilter', label: 'Bandpass Filter', category: 'DSP', defaultParams: { low_hz: 1500, high_hz: 20000, order: 4 } },
  { kindKey: 'Spectrogram', label: 'Spectrogram (STFT)', category: 'DSP', defaultParams: { nfft: 1024, overlap_pct: 50 } },
  { kindKey: 'LtsaBuilder', label: 'LTSA Builder', category: 'DSP', defaultParams: { tave_sec: 1.0, nfft: 1024 } },
  { kindKey: 'ShrimpVeto', label: 'Snapping-Shrimp Veto', category: 'Veto', defaultParams: { mad_multiplier: 6.5, attenuation_db: 24.0 } },
  { kindKey: 'SpectralDenoise', label: 'Wiener Spectral Denoise', category: 'DSP', defaultParams: { nfft: 1024, oversubtraction: 1.5 } },
  { kindKey: 'BledDetector', label: 'BLED Detector', category: 'Detector', defaultParams: { low_hz: 50, high_hz: 500, snr_db: 6.0, label: 'BLED_Event' } },
  { kindKey: 'SpiceClick', label: 'SPICE Clicks', category: 'Detector', defaultParams: { low_hz: 2000, high_hz: 22000, mad_mult: 6.0 } },
  { kindKey: 'PamGuardClickClassifier', label: 'PAMGuard Click Classifier', category: 'Classifier', defaultParams: { preset: 'Delphinid', run_cti: true } },
  { kindKey: 'WhistleMoan', label: 'Whistle & Moan', category: 'Detector', defaultParams: { low_hz: 1500, high_hz: 18000, snr_db: 6.0 } },
  { kindKey: 'GplDetector', label: 'PAMGuard GPL', category: 'Detector', defaultParams: { low_hz: 20, high_hz: 500, nu: 2.0, thresh_mult: 3.5 } },
  { kindKey: 'AirgunDetector', label: 'Triton Airgun', category: 'Detector', defaultParams: { low_hz: 10, high_hz: 250, mad_mult: 6.0 } },
  { kindKey: 'FinWhaleIndex', label: 'Fin Whale 20Hz Index', category: 'Detector', defaultParams: { threshold_db: 4.0 } },
  { kindKey: 'ShipDetector', label: 'Triton Ship LTSA', category: 'Detector', defaultParams: { snr_db: 5.0, min_dur_sec: 2.0 } },
  { kindKey: 'FishChorus', label: 'Fish Chorus Remora', category: 'Detector', defaultParams: { low_hz: 100, high_hz: 2000, snr_db: 5.0 } },
  { kindKey: 'SpermIpi', label: 'Sperm Whale Cepstral IPI', category: 'Detector', defaultParams: {} },
  { kindKey: 'RightWhaleUpsweep', label: 'Right Whale Upsweep', category: 'Detector', defaultParams: { min_score: 0.35 } },
  { kindKey: 'RoccaClassifier', label: 'ROCCA 50-Feature RF', category: 'Classifier', defaultParams: {} },
  { kindKey: 'OnnxModel', label: 'AI / BirdNET ONNX', category: 'Classifier', defaultParams: { min_confidence: 0.5 } },
  { kindKey: 'TdoaBearing', label: 'Stereo TDOA Bearing', category: 'Localization', defaultParams: { hydrophone_spacing_m: 1.5, sound_speed_mps: 1500 } },
  { kindKey: 'Beamformer2D', label: '2D Delay-Sum Beamformer', category: 'Localization', defaultParams: { hydrophone_spacing_m: 1.5, sound_speed_mps: 1500, steering_deg: 90 } },
  { kindKey: 'SelectionSink', label: 'Selection Table Sink', category: 'Export', defaultParams: {} },
];

interface FlowNodeData extends Record<string, unknown> {
  numId: number;
  label: string;
  kindKey: NodeKindKey;
  category: NodeCatalogEntry['category'];
  enabled: boolean;
  params: Record<string, number | string | boolean>;
  timingMs: number;
  hits: number;
  status: string;
}

function summarizeParams(params: Record<string, number | string | boolean>): string {
  const entries = Object.entries(params);
  if (entries.length === 0) return 'Default configuration';
  return entries
    .slice(0, 3)
    .map(([k, v]) => `${k}=${v}`)
    .join(' · ');
}

function parseRustKind(kind: RustFlowNode['kind']): {
  kindKey: NodeKindKey;
  params: Record<string, number | string | boolean>;
} {
  if (typeof kind === 'string') {
    const key = kind as NodeKindKey;
    const cat = NODE_CATALOG.find((c) => c.kindKey === key);
    return { kindKey: key, params: { ...(cat?.defaultParams ?? {}) } };
  }
  const [rawKey, rawVal] = Object.entries(kind)[0] ?? ['BledDetector', {}];
  const key = rawKey as NodeKindKey;
  const cat = NODE_CATALOG.find((c) => c.kindKey === key);
  return {
    kindKey: key,
    params: { ...(cat?.defaultParams ?? {}), ...(rawVal as Record<string, number | string | boolean>) },
  };
}

function serializeRustKind(
  kindKey: NodeKindKey,
  params: Record<string, number | string | boolean>,
): RustFlowNode['kind'] {
  if (
    kindKey === 'AudioInput' ||
    kindKey === 'RoccaClassifier' ||
    kindKey === 'SpermIpi' ||
    kindKey === 'SelectionSink'
  ) {
    return kindKey;
  }
  return { [kindKey]: params };
}

function rustGraphToReactFlow(graph: RustFlowGraph): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  const nodes: Node<FlowNodeData>[] = graph.nodes.map((n, idx) => {
    const { kindKey, params } = parseRustKind(n.kind);
    const cat = NODE_CATALOG.find((c) => c.kindKey === kindKey);
    return {
      id: `n${n.id}`,
      type: 'studioNode',
      position: {
        x: Number.isFinite(n.pos?.[0]) ? n.pos[0] : 40 + (idx % 4) * 260,
        y: Number.isFinite(n.pos?.[1]) ? n.pos[1] : 80 + Math.floor(idx / 4) * 160,
      },
      data: {
        numId: n.id,
        label: n.title || cat?.label || kindKey,
        kindKey,
        category: cat?.category ?? 'Detector',
        enabled: n.enabled !== false,
        params,
        timingMs: 0,
        hits: 0,
        status: n.enabled === false ? 'Bypassed' : 'Ready',
      },
    };
  });
  const edges: Edge[] = graph.edges.map((e, i) => ({
    id: `e-${e.from_node}-${e.to_node}-${i}`,
    source: `n${e.from_node}`,
    target: `n${e.to_node}`,
    animated: true,
  }));
  return { nodes, edges };
}

function reactFlowToRustGraph(
  name: string,
  nodes: Node<FlowNodeData>[],
  edges: Edge[],
): RustFlowGraph {
  const idMap = new Map<string, number>();
  let nextId = 1;
  const rustNodes: RustFlowNode[] = nodes.map((n) => {
    const numId = n.data.numId || nextId;
    nextId = Math.max(nextId, numId + 1);
    idMap.set(n.id, numId);
    return {
      id: numId,
      title: n.data.label,
      kind: serializeRustKind(n.data.kindKey, n.data.params),
      pos: [Math.round(n.position.x), Math.round(n.position.y)],
      enabled: n.data.enabled,
    };
  });
  const rustEdges = edges
    .map((e) => {
      const from = idMap.get(e.source);
      const to = idMap.get(e.target);
      return from && to ? { from_node: from, to_node: to } : null;
    })
    .filter((x): x is { from_node: number; to_node: number } => x !== null);
  return { name, nodes: rustNodes, edges: rustEdges, next_id: nextId };
}

const StudioFlowNode: React.FC<NodeProps<Node<FlowNodeData>>> = ({ data, selected }) => (
  <div
    className={`w-56 rounded-md bg-[var(--bg-surface)] border transition-colors shadow-sm ${
      selected
        ? 'border-[var(--accent)] ring-1 ring-[var(--accent)]'
        : 'border-[var(--border-strong)]'
    } ${data.enabled ? '' : 'opacity-60 border-dashed'}`}
  >
    <Handle type="target" position={Position.Left} className="!w-2.5 !h-2.5 !bg-[var(--accent)]" />
    <div className="px-2.5 py-1.5 border-b border-[var(--border)] flex items-center justify-between gap-1">
      <span className="text-[10px] font-mono-num uppercase text-[var(--accent)] truncate">
        {data.category}
      </span>
      <div className="flex items-center gap-1.5 shrink-0">
        {!data.enabled && (
          <span className="text-[9px] font-mono-num px-1 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)]">
            BYPASS
          </span>
        )}
        <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
          {data.timingMs.toFixed(1)} ms
        </span>
      </div>
    </div>
    <div className="px-2.5 py-2">
      <div className="text-[12px] font-semibold text-[var(--text-primary)] truncate">{data.label}</div>
      <div className="text-[10px] text-[var(--text-muted)] mt-0.5 truncate">
        {summarizeParams(data.params)}
      </div>
    </div>
    <div className="px-2.5 py-1 border-t border-[var(--border)] bg-[var(--bg-elevated)] flex items-center justify-between text-[10px] font-mono-num">
      <span className="text-[var(--text-muted)] truncate">{data.status}</span>
      <span className="text-[var(--ok)] shrink-0">{data.hits} items</span>
    </div>
    <Handle type="source" position={Position.Right} className="!w-2.5 !h-2.5 !bg-[var(--accent)]" />
  </div>
);

const nodeTypes = { studioNode: StudioFlowNode };

interface FlowchartViewProps {
  summary: AudioSummary | null;
  channel: number;
  viewStartSec: number;
  viewEndSec: number;
  onAddDetections?: (hits: DetectorHit[]) => void;
  onLog?: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}

interface GraphSnapshot {
  nodes: Node<FlowNodeData>[];
  edges: Edge[];
}

const DEFAULT_FALLBACK_GRAPH: RustFlowGraph = {
  name: 'Arabian Sea Coastal PAM + Shrimp Veto + ROCCA',
  next_id: 7,
  nodes: [
    { id: 1, title: 'Audio Input', kind: 'AudioInput', pos: [40, 120], enabled: true },
    { id: 2, title: 'Bandpass Filter', kind: { BandpassFilter: { low_hz: 1500, high_hz: 20000, order: 4 } }, pos: [300, 120], enabled: true },
    { id: 3, title: 'Snapping-Shrimp Veto', kind: { ShrimpVeto: { mad_multiplier: 6.5, attenuation_db: 24.0 } }, pos: [560, 120], enabled: true },
    { id: 4, title: 'Whistle & Moan', kind: { WhistleMoan: { low_hz: 1500, high_hz: 18000, snr_db: 6.0 } }, pos: [820, 120], enabled: true },
    { id: 5, title: 'ROCCA 50-Feature RF', kind: 'RoccaClassifier', pos: [1080, 120], enabled: true },
    { id: 6, title: 'Selection Sink', kind: 'SelectionSink', pos: [1340, 120], enabled: true },
  ],
  edges: [
    { from_node: 1, to_node: 2 },
    { from_node: 2, to_node: 3 },
    { from_node: 3, to_node: 4 },
    { from_node: 4, to_node: 5 },
    { from_node: 5, to_node: 6 },
  ],
};

const FlowchartCanvasInner: React.FC<FlowchartViewProps> = ({
  summary,
  channel,
  viewStartSec,
  viewEndSec,
  onAddDetections,
  onLog,
}) => {
  const rf = useReactFlow();
  const [presets, setPresets] = useState<RustFlowGraph[]>([DEFAULT_FALLBACK_GRAPH]);
  const [presetIdx, setPresetIdx] = useState(0);
  const initial = useMemo(() => rustGraphToReactFlow(DEFAULT_FALLBACK_GRAPH), []);

  const [nodes, setNodes, onNodesChange] = useNodesState<Node<FlowNodeData>>(initial.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initial.edges);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(initial.nodes[0]?.id ?? null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [addKind, setAddKind] = useState<NodeKindKey>('SpiceClick');
  const [running, setRunning] = useState(false);

  const [undoStack, setUndoStack] = useState<GraphSnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<GraphSnapshot[]>([]);

  const pushHistory = useCallback(
    (nextNodes: Node<FlowNodeData>[], nextEdges: Edge[]) => {
      setUndoStack((u) => [...u.slice(-24), { nodes, edges }]);
      setRedoStack([]);
      setNodes(nextNodes);
      setEdges(nextEdges);
    },
    [nodes, edges, setNodes, setEdges],
  );

  // Load persisted flowchart from localStorage or canonical Rust presets on mount
  useEffect(() => {
    let restored = false;
    try {
      const saved = typeof localStorage !== 'undefined' ? localStorage.getItem('soniclet.flowchart.v1') : null;
      if (saved) {
        const parsed = JSON.parse(saved) as { nodes?: Node<FlowNodeData>[]; edges?: Edge[] };
        if (Array.isArray(parsed.nodes) && parsed.nodes.length > 0 && Array.isArray(parsed.edges)) {
          setNodes(parsed.nodes);
          setEdges(parsed.edges);
          setSelectedNodeId(parsed.nodes[0]?.id ?? null);
          restored = true;
        }
      }
    } catch {
      // Fallback to Rust preset
    }
    void sonicBackend
      .listFlowchartPresets()
      .then((list) => {
        if (list.length > 0) {
          setPresets(list);
          if (!restored) {
            setPresetIdx(0);
            const conv = rustGraphToReactFlow(list[0]);
            setNodes(conv.nodes);
            setEdges(conv.edges);
            setSelectedNodeId(conv.nodes[0]?.id ?? null);
          }
        }
      })
      .catch((err) => {
        onLog?.(`Using fallback flowchart preset (${err instanceof Error ? err.message : String(err)})`, 'warn');
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Auto-persist flowchart edits across reloads
  useEffect(() => {
    try {
      if (typeof localStorage !== 'undefined' && nodes.length > 0) {
        localStorage.setItem('soniclet.flowchart.v1', JSON.stringify({ nodes, edges }));
      }
    } catch {
      // Quota exceeded; ignore
    }
  }, [nodes, edges]);

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, { nodes, edges }]);
    setUndoStack((u) => u.slice(0, -1));
    setNodes(prev.nodes);
    setEdges(prev.edges);
  }, [undoStack, nodes, edges, setNodes, setEdges]);

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, { nodes, edges }]);
    setRedoStack((r) => r.slice(0, -1));
    setNodes(next.nodes);
    setEdges(next.edges);
  }, [redoStack, nodes, edges, setNodes, setEdges]);

  const onConnect = useCallback(
    (connection: Parameters<typeof addEdge>[0]) => {
      const nextEdges = addEdge({ ...connection, animated: true }, edges);
      pushHistory(nodes, nextEdges);
    },
    [edges, nodes, pushHistory],
  );

  const deleteSelectedNode = useCallback(
    (idToDelete?: string) => {
      const targetId = idToDelete ?? selectedNodeId;
      if (!targetId) return;
      const nextNodes = nodes.filter((n) => n.id !== targetId);
      const nextEdges = edges.filter((e) => e.source !== targetId && e.target !== targetId);
      pushHistory(nextNodes, nextEdges);
      if (selectedNodeId === targetId) setSelectedNodeId(null);
      onLog?.(`Deleted flowchart node ${targetId}`);
    },
    [selectedNodeId, nodes, edges, pushHistory, onLog],
  );

  const deleteEdgeById = useCallback(
    (edgeId?: string) => {
      const targetId = edgeId ?? selectedEdgeId;
      if (!targetId) return;
      const nextEdges = edges.filter((e) => e.id !== targetId);
      pushHistory(nodes, nextEdges);
      if (selectedEdgeId === targetId) setSelectedEdgeId(null);
      onLog?.(`Disconnected wire ${targetId}`);
    },
    [selectedEdgeId, edges, nodes, pushHistory, onLog],
  );

  const duplicateSelectedNode = useCallback(() => {
    const src = nodes.find((n) => n.id === selectedNodeId);
    if (!src) return;
    const maxNum = nodes.reduce((m, n) => Math.max(m, n.data.numId), 0);
    const numId = maxNum + 1;
    const newId = `n${numId}`;
    const copy: Node<FlowNodeData> = {
      ...src,
      id: newId,
      selected: false,
      position: { x: src.position.x + 40, y: src.position.y + 80 },
      data: {
        ...src.data,
        numId,
        label: `${src.data.label} (Copy)`,
        params: { ...src.data.params },
      },
    };
    pushHistory([...nodes, copy], edges);
    setSelectedNodeId(newId);
    onLog?.(`Duplicated node "${src.data.label}"`);
  }, [nodes, edges, selectedNodeId, pushHistory, onLog]);

  const toggleBypassSelected = useCallback(
    (id?: string) => {
      const targetId = id ?? selectedNodeId;
      if (!targetId) return;
      const nextNodes = nodes.map((n) =>
        n.id === targetId
          ? {
              ...n,
              data: {
                ...n.data,
                enabled: !n.data.enabled,
                status: !n.data.enabled ? 'Ready' : 'Bypassed',
              },
            }
          : n,
      );
      pushHistory(nextNodes, edges);
    },
    [selectedNodeId, nodes, edges, pushHistory],
  );

  const addNodeOfKind = useCallback(
    (kindKey: NodeKindKey) => {
      const cat = NODE_CATALOG.find((c) => c.kindKey === kindKey) ?? NODE_CATALOG[0];
      const maxNum = nodes.reduce((m, n) => Math.max(m, n.data.numId), 0);
      const numId = maxNum + 1;
      const id = `n${numId}`;
      const nextNode: Node<FlowNodeData> = {
        id,
        type: 'studioNode',
        position: { x: 100 + (nodes.length % 3) * 260, y: 260 + Math.floor(nodes.length / 6) * 140 },
        data: {
          numId,
          label: cat.label,
          kindKey: cat.kindKey,
          category: cat.category,
          enabled: true,
          params: { ...cat.defaultParams },
          timingMs: 0,
          hits: 0,
          status: 'Ready',
        },
      };
      pushHistory([...nodes, nextNode], edges);
      setSelectedNodeId(id);
      setSelectedEdgeId(null);
      setTimeout(() => rf.fitView({ padding: 0.2 }), 30);
      onLog?.(`Added flowchart node: ${cat.label}`);
    },
    [nodes, edges, pushHistory, rf, onLog],
  );

  const autoLayout = useCallback(() => {
    const inDeg = new Map<string, number>();
    const adj = new Map<string, string[]>();
    nodes.forEach((n) => {
      inDeg.set(n.id, 0);
      adj.set(n.id, []);
    });
    edges.forEach((e) => {
      if (adj.has(e.source) && inDeg.has(e.target)) {
        adj.get(e.source)!.push(e.target);
        inDeg.set(e.target, (inDeg.get(e.target) ?? 0) + 1);
      }
    });
    const colOf = new Map<string, number>();
    const queue: string[] = [];
    inDeg.forEach((deg, id) => {
      if (deg === 0) {
        queue.push(id);
        colOf.set(id, 0);
      }
    });
    while (queue.length > 0) {
      const u = queue.shift()!;
      const c = colOf.get(u) ?? 0;
      for (const v of adj.get(u) ?? []) {
        colOf.set(v, Math.max(colOf.get(v) ?? 0, c + 1));
        const d = (inDeg.get(v) ?? 1) - 1;
        inDeg.set(v, d);
        if (d <= 0) queue.push(v);
      }
    }
    const perCol = new Map<number, number>();
    const nextNodes = nodes.map((n) => {
      const c = colOf.get(n.id) ?? 0;
      const r = perCol.get(c) ?? 0;
      perCol.set(c, r + 1);
      return { ...n, position: { x: 40 + c * 270, y: 60 + r * 155 } };
    });
    pushHistory(nextNodes, edges);
    setTimeout(() => rf.fitView({ padding: 0.15 }), 30);
  }, [nodes, edges, pushHistory, rf]);

  const clearGraph = useCallback(() => {
    const minimal = rustGraphToReactFlow({
      name: 'Blank Pipeline',
      next_id: 3,
      nodes: [
        { id: 1, title: 'Audio Input', kind: 'AudioInput', pos: [60, 140], enabled: true },
        { id: 2, title: 'Selection Sink', kind: 'SelectionSink', pos: [380, 140], enabled: true },
      ],
      edges: [{ from_node: 1, to_node: 2 }],
    });
    pushHistory(minimal.nodes, minimal.edges);
    setSelectedNodeId(minimal.nodes[0]?.id ?? null);
    setSelectedEdgeId(null);
    onLog?.('Cleared flowchart to minimal Input → Selection Sink');
  }, [pushHistory, onLog]);

  const loadPreset = useCallback(
    (idx: number) => {
      const p = presets[idx];
      if (!p) return;
      setPresetIdx(idx);
      const conv = rustGraphToReactFlow(p);
      pushHistory(conv.nodes, conv.edges);
      setSelectedNodeId(conv.nodes[0]?.id ?? null);
      setSelectedEdgeId(null);
      setTimeout(() => rf.fitView({ padding: 0.15 }), 30);
      onLog?.(`Loaded flowchart preset: ${p.name}`);
    },
    [presets, pushHistory, rf, onLog],
  );

  const runPipeline = useCallback(async () => {
    if (!summary) {
      sonicBackend.reportError('Flowchart', 'Load an audio recording before running the flowchart pipeline.');
      return;
    }
    setRunning(true);
    try {
      const rustGraph = reactFlowToRustGraph(presets[presetIdx]?.name ?? 'Custom Pipeline', nodes, edges);
      const span = Math.max(0.25, viewEndSec - viewStartSec);
      const res = await sonicBackend.runFlowchart(rustGraph, channel, viewStartSec, span);
      const reportByNumId = new Map(res.nodeReports.map((r) => [r.node_id, r]));
      setNodes((nds) =>
        nds.map((n) => {
          const rep = reportByNumId.get(n.data.numId);
          if (!rep) return n;
          return {
            ...n,
            data: {
              ...n.data,
              timingMs: Number(rep.elapsed_ms.toFixed(2)),
              hits: rep.items_produced,
              status: rep.status,
            },
          };
        }),
      );
      if (res.detections.length > 0 && onAddDetections) {
        onAddDetections(res.detections);
      }
      onLog?.(
        `Executed Rust flowchart (${res.nodeReports.length} stages, ${res.detections.length} detections, ${res.computeMs.toFixed(1)} ms)`,
      );
    } catch (err) {
      onLog?.(`Flowchart execution failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setRunning(false);
    }
  }, [summary, presets, presetIdx, nodes, edges, viewStartSec, viewEndSec, channel, setNodes, onAddDetections, onLog]);

  // Keyboard shortcuts inside Flowchart: Delete/Backspace, Ctrl+Z, Ctrl+Shift+Z/Ctrl+Y
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        Boolean(target) &&
        (target!.tagName === 'INPUT' ||
          target!.tagName === 'TEXTAREA' ||
          target!.tagName === 'SELECT' ||
          target!.isContentEditable);
      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && e.shiftKey) {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedEdgeId) {
          e.preventDefault();
          deleteEdgeById(selectedEdgeId);
        } else if (selectedNodeId) {
          e.preventDefault();
          deleteSelectedNode(selectedNodeId);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo, selectedEdgeId, selectedNodeId, deleteEdgeById, deleteSelectedNode]);

  const saveFlow = () => {
    const rustGraph = reactFlowToRustGraph(presets[presetIdx]?.name ?? 'soniclet_flow', nodes, edges);
    sonicBackend.downloadTextFile(
      `${rustGraph.name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.sletflow.json`,
      JSON.stringify(rustGraph, null, 2),
      'application/json',
    );
    onLog?.('Saved flowchart to .sletflow.json');
  };

  const loadFlowFile = (file: File) => {
    void file.text().then((txt) => {
      try {
        const parsed = JSON.parse(txt) as Partial<RustFlowGraph> & {
          nodes?: unknown[];
          edges?: unknown[];
        };
        if (Array.isArray(parsed.nodes) && Array.isArray(parsed.edges)) {
          // Detect Rust FlowGraph format vs ReactFlow format
          const first = parsed.nodes[0] as unknown as Record<string, unknown> | undefined;
          if (first && 'kind' in first) {
            const conv = rustGraphToReactFlow(parsed as RustFlowGraph);
            pushHistory(conv.nodes, conv.edges);
          } else {
            pushHistory(parsed.nodes as Node<FlowNodeData>[], parsed.edges as Edge[]);
          }
          onLog?.(`Loaded flowchart from ${file.name}`);
        } else {
          throw new Error('Missing nodes/edges arrays');
        }
      } catch (err) {
        sonicBackend.reportError('LoadFlowchart', `Invalid .sletflow.json (${file.name}): ${err instanceof Error ? err.message : String(err)}`);
      }
    });
  };

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) ?? null;
  const selectedEdge = edges.find((e) => e.id === selectedEdgeId) ?? null;
  const connectedEdges = useMemo(
    () => (selectedNodeId ? edges.filter((e) => e.source === selectedNodeId || e.target === selectedNodeId) : []),
    [edges, selectedNodeId],
  );
  const totalMs = nodes.reduce((acc, n) => acc + n.data.timingMs, 0);

  return (
    <div className="w-full h-full flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Top Pipeline CRUD Toolbar */}
      <div className="min-h-10 shrink-0 px-3 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-[12px] font-semibold text-[var(--text-primary)] whitespace-nowrap">
            Flowchart Builder
          </span>
          <select
            value={presetIdx}
            onChange={(e) => loadPreset(Number(e.target.value))}
            aria-label="Flowchart Preset"
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none max-w-[210px]"
          >
            {presets.map((p, i) => (
              <option key={p.name + i} value={i}>
                {p.name}
              </option>
            ))}
          </select>

          <div className="flex items-center gap-1 border-l border-[var(--border)] pl-2">
            <select
              value={addKind}
              onChange={(e) => setAddKind(e.target.value as NodeKindKey)}
              aria-label="Select Node Type to Add"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-1 text-[11px] text-[var(--text-primary)] outline-none max-w-[165px]"
            >
              {NODE_CATALOG.map((c) => (
                <option key={c.kindKey} value={c.kindKey}>
                  [{c.category}] {c.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => addNodeOfKind(addKind)}
              className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
              title="Add Selected Node Type"
            >
              <Plus className="w-3.5 h-3.5 text-[var(--accent)]" />
              Add Node
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0 flex-wrap">
          <button
            type="button"
            disabled={!selectedNode}
            onClick={duplicateSelectedNode}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Duplicate Selected Node"
            aria-label="Duplicate Node"
          >
            <Copy className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={!selectedNode}
            onClick={() => toggleBypassSelected()}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--warn)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Toggle Node Bypass / Enable"
            aria-label="Toggle Node Bypass"
          >
            <Power className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={!selectedNode}
            onClick={() => deleteSelectedNode()}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] disabled:opacity-35 text-[11px] flex items-center gap-1 text-[var(--text-secondary)]"
            title="Delete Selected Node (Delete / Backspace)"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Delete Node
          </button>
          <button
            type="button"
            disabled={!selectedEdge}
            onClick={() => deleteEdgeById()}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] disabled:opacity-35 text-[11px] flex items-center gap-1 text-[var(--text-secondary)]"
            title="Delete Selected Wire (Delete)"
          >
            <Unlink className="w-3.5 h-3.5" />
            Delete Wire
          </button>

          <div className="w-px h-4 bg-[var(--border)] mx-0.5" />

          <button
            type="button"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
            className="p-1.5 rounded-sm hover:bg-[var(--bg-hover)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={redoStack.length === 0}
            onClick={handleRedo}
            className="p-1.5 rounded-sm hover:bg-[var(--bg-hover)] disabled:opacity-35 text-[var(--text-secondary)]"
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={autoLayout}
            className="p-1.5 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            title="Auto-Layout Graph"
            aria-label="Auto-Layout"
          >
            <LayoutGrid className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => rf.fitView({ padding: 0.15 })}
            className="p-1.5 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            title="Fit View"
            aria-label="Fit View"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={clearGraph}
            className="p-1.5 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            title="Clear Graph"
            aria-label="Clear Graph"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <div className="w-px h-4 bg-[var(--border)] mx-0.5" />

          <span className="text-[10.5px] font-mono-num text-[var(--text-muted)] mr-1">
            {totalMs.toFixed(1)} ms
          </span>
          <button
            type="button"
            disabled={running}
            onClick={() => void runPipeline()}
            className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50"
          >
            {running ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
            Run Pipeline
          </button>
          <button
            type="button"
            onClick={saveFlow}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[11px] flex items-center gap-1"
            title="Save .sletflow.json"
          >
            <Download className="w-3.5 h-3.5" />
            Save
          </button>
          <label className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[11px] flex items-center gap-1 cursor-pointer">
            <Upload className="w-3.5 h-3.5" />
            Load
            <input
              type="file"
              accept=".json,.sletflow.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (f) loadFlowFile(f);
              }}
            />
          </label>
        </div>
      </div>

      {/* Main Split: ReactFlow Canvas + Typed Node & Wire Inspector */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 min-w-0 h-full">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) => {
              setSelectedNodeId(node.id);
              setSelectedEdgeId(null);
            }}
            onEdgeClick={(_, edge) => {
              setSelectedEdgeId(edge.id);
              setSelectedNodeId(null);
            }}
            onPaneClick={() => {
              setSelectedNodeId(null);
              setSelectedEdgeId(null);
            }}
            deleteKeyCode={null}
            snapToGrid
            snapGrid={[16, 16]}
            fitView
          >
            <Background gap={20} size={1} color="var(--border)" />
            <Controls />
            <MiniMap
              nodeColor="var(--accent)"
              maskColor="var(--minimap-mask)"
              pannable
              zoomable
            />
          </ReactFlow>
        </div>

        {/* Right Node / Edge Inspector */}
        <aside className="w-72 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] p-3 overflow-y-auto space-y-3">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            {selectedEdge ? 'Wire Inspector' : 'Node Inspector'}
          </div>

          {selectedEdge ? (
            <div className="space-y-3">
              <div className="p-2.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num">
                <div>Wire ID: {selectedEdge.id}</div>
                <div className="text-[var(--text-muted)] mt-1">
                  {selectedEdge.source} → {selectedEdge.target}
                </div>
              </div>
              <button
                type="button"
                onClick={() => deleteEdgeById(selectedEdge.id)}
                className="w-full py-1.5 rounded-sm border border-[var(--err)] bg-[var(--err-soft)] text-[var(--err)] text-[11px] font-semibold flex items-center justify-center gap-1.5"
              >
                <Unlink className="w-3.5 h-3.5" />
                Disconnect Wire (Delete)
              </button>
            </div>
          ) : selectedNode ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-mono-num px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[var(--accent)]">
                  {selectedNode.data.kindKey}
                </span>
                <label className="flex items-center gap-1.5 text-[11px] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedNode.data.enabled}
                    onChange={() => toggleBypassSelected(selectedNode.id)}
                    className="accent-[var(--accent)]"
                  />
                  <span>{selectedNode.data.enabled ? 'Enabled' : 'Bypassed'}</span>
                </label>
              </div>

              <label className="block space-y-1">
                <span className="text-[11px] text-[var(--text-muted)]">Node Title</span>
                <input
                  value={selectedNode.data.label}
                  onChange={(e) =>
                    setNodes((nds) =>
                      nds.map((n) =>
                        n.id === selectedNode.id
                          ? { ...n, data: { ...n.data, label: e.target.value } }
                          : n,
                      ),
                    )
                  }
                  className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[12px] text-[var(--text-primary)]"
                />
              </label>

              {/* Typed Parameter Controls for EVERY field of the selected FlowNodeKind */}
              <div className="space-y-2 pt-2 border-t border-[var(--border)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Stage Parameters
                </div>
                {Object.keys(selectedNode.data.params).length === 0 ? (
                  <p className="text-[11px] text-[var(--text-muted)] m-0">
                    This stage uses automatic parameters from the audio stream.
                  </p>
                ) : (
                  Object.entries(selectedNode.data.params).map(([key, val]) => (
                    <label key={key} className="block space-y-0.5">
                      <span className="text-[10.5px] font-mono-num text-[var(--text-secondary)]">
                        {key}
                      </span>
                      {typeof val === 'boolean' ? (
                        <div className="flex items-center gap-2 pt-0.5">
                          <input
                            type="checkbox"
                            checked={val}
                            onChange={(e) =>
                              setNodes((nds) =>
                                nds.map((n) =>
                                  n.id === selectedNode.id
                                    ? {
                                        ...n,
                                        data: {
                                          ...n.data,
                                          params: { ...n.data.params, [key]: e.target.checked },
                                        },
                                      }
                                    : n,
                                ),
                              )
                            }
                            className="accent-[var(--accent)]"
                          />
                          <span className="text-[11px] text-[var(--text-muted)]">
                            {val ? 'Active' : 'Off'}
                          </span>
                        </div>
                      ) : key === 'preset' ? (
                        <select
                          value={String(val)}
                          onChange={(e) =>
                            setNodes((nds) =>
                              nds.map((n) =>
                                n.id === selectedNode.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        params: { ...n.data.params, [key]: e.target.value },
                                      },
                                    }
                                  : n,
                              ),
                            )
                          }
                          className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)]"
                        >
                          <option value="Delphinid">Delphinid</option>
                          <option value="BeakedWhaleSweep">BeakedWhaleSweep</option>
                          <option value="NbhfPorpoiseKogia">NbhfPorpoiseKogia</option>
                        </select>
                      ) : typeof val === 'number' ? (
                        <input
                          type="number"
                          step={key.includes('hz') ? 50 : 0.1}
                          value={val}
                          onChange={(e) =>
                            setNodes((nds) =>
                              nds.map((n) =>
                                n.id === selectedNode.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        params: { ...n.data.params, [key]: Number(e.target.value) },
                                      },
                                    }
                                  : n,
                              ),
                            )
                          }
                          className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[11px] text-[var(--text-primary)]"
                        />
                      ) : (
                        <input
                          value={String(val)}
                          onChange={(e) =>
                            setNodes((nds) =>
                              nds.map((n) =>
                                n.id === selectedNode.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        params: { ...n.data.params, [key]: e.target.value },
                                      },
                                    }
                                  : n,
                              ),
                            )
                          }
                          className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[11px] text-[var(--text-primary)]"
                        />
                      )}
                    </label>
                  ))
                )}
              </div>

              {/* Connected Wires with Individual Disconnect Buttons */}
              <div className="space-y-1.5 pt-2 border-t border-[var(--border)]">
                <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Connected Wires ({connectedEdges.length})
                </div>
                {connectedEdges.length === 0 ? (
                  <p className="text-[10.5px] text-[var(--text-muted)] m-0">No connected wires.</p>
                ) : (
                  connectedEdges.map((ce) => (
                    <div
                      key={ce.id}
                      className="flex items-center justify-between px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[10.5px] font-mono-num"
                    >
                      <span className="truncate">
                        {ce.source} → {ce.target}
                      </span>
                      <button
                        type="button"
                        onClick={() => deleteEdgeById(ce.id)}
                        className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)]"
                        title="Disconnect Wire"
                      >
                        <Unlink className="w-3 h-3" />
                      </button>
                    </div>
                  ))
                )}
              </div>

              {/* Metrics + Delete / Duplicate Actions */}
              <div className="grid grid-cols-2 gap-2 pt-2 border-t border-[var(--border)]">
                <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Stage Latency</div>
                  <div className="text-[13px] font-mono-num text-[var(--text-primary)]">
                    {selectedNode.data.timingMs.toFixed(1)} ms
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Stage Output</div>
                  <div className="text-[13px] font-mono-num text-[var(--ok)]">
                    {selectedNode.data.hits}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5 pt-1">
                <button
                  type="button"
                  onClick={duplicateSelectedNode}
                  className="py-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center justify-center gap-1"
                >
                  <Copy className="w-3 h-3" />
                  Duplicate
                </button>
                <button
                  type="button"
                  onClick={() => deleteSelectedNode(selectedNode.id)}
                  className="py-1.5 rounded-sm border border-[var(--err)] bg-[var(--err-soft)] text-[var(--err)] text-[11px] font-semibold flex items-center justify-center gap-1"
                >
                  <Trash2 className="w-3 h-3" />
                  Delete Node
                </button>
              </div>
            </div>
          ) : (
            <p className="text-[11px] text-[var(--text-muted)]">
              Click any node or wire to edit parameters, toggle bypass, duplicate, or delete.
            </p>
          )}
        </aside>
      </div>
    </div>
  );
};

export const FlowchartView: React.FC<FlowchartViewProps> = (props) => (
  <ReactFlowProvider>
    <FlowchartCanvasInner {...props} />
  </ReactFlowProvider>
);
