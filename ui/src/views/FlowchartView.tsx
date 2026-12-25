import React, { useCallback, useState } from 'react';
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
  useEdgesState,
  useNodesState,
} from '@xyflow/react';
import { Download, Play, Plus, Upload } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';

interface FlowNodeData extends Record<string, unknown> {
  label: string;
  category: 'Input' | 'DSP' | 'Veto' | 'Detector' | 'Classifier' | 'Export';
  timingMs: number;
  hits: number;
  paramsSummary: string;
}

const StudioFlowNode: React.FC<NodeProps<Node<FlowNodeData>>> = ({ data, selected }) => (
  <div
    className={`w-56 rounded-md bg-[var(--bg-surface)] border transition-colors shadow-sm ${
      selected ? 'border-[var(--accent)]' : 'border-[var(--border-strong)]'
    }`}
  >
    <Handle type="target" position={Position.Left} className="!w-2.5 !h-2.5 !bg-[var(--accent)]" />
    <div className="px-2.5 py-1.5 border-b border-[var(--border)] flex items-center justify-between">
      <span className="text-[10px] font-mono-num uppercase text-[var(--accent)]">
        {data.category}
      </span>
      <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
        {data.timingMs.toFixed(1)} ms
      </span>
    </div>
    <div className="px-2.5 py-2">
      <div className="text-[12px] font-semibold text-[var(--text-primary)]">{data.label}</div>
      <div className="text-[10px] text-[var(--text-muted)] mt-0.5 truncate">
        {data.paramsSummary}
      </div>
    </div>
    <div className="px-2.5 py-1 border-t border-[var(--border)] bg-[var(--bg-elevated)] flex items-center justify-between text-[10px] font-mono-num">
      <span className="text-[var(--text-muted)]">Output Events</span>
      <span className="text-[var(--ok)]">{data.hits} hits</span>
    </div>
    <Handle type="source" position={Position.Right} className="!w-2.5 !h-2.5 !bg-[var(--accent)]" />
  </div>
);

const nodeTypes = { studioNode: StudioFlowNode };

interface PresetGraph {
  id: string;
  name: string;
  nodes: Node<FlowNodeData>[];
  edges: Edge[];
}

const FLOW_PRESETS: PresetGraph[] = [
  {
    id: 'arabian_sea_pam',
    name: 'Arabian Sea Coastal PAM + Shrimp Veto + ROCCA',
    nodes: [
      {
        id: 'n1',
        type: 'studioNode',
        position: { x: 40, y: 120 },
        data: {
          label: 'Audio / XWAV Stream',
          category: 'Input',
          timingMs: 0.4,
          hits: 1,
          paramsSummary: '96 kHz · ISO 18405 .tf Calibrated',
        },
      },
      {
        id: 'n2',
        type: 'studioNode',
        position: { x: 310, y: 120 },
        data: {
          label: 'Zero-Phase Butterworth',
          category: 'DSP',
          timingMs: 0.9,
          hits: 1,
          paramsSummary: '4th-order · 1.5–22 kHz sosfiltfilt',
        },
      },
      {
        id: 'n3',
        type: 'studioNode',
        position: { x: 580, y: 40 },
        data: {
          label: 'Snapping-Shrimp Veto',
          category: 'Veto',
          timingMs: 0.6,
          hits: 62,
          paramsSummary: 'Alpheidae crest > 6.8 · 96.4% vetoed',
        },
      },
      {
        id: 'n4',
        type: 'studioNode',
        position: { x: 580, y: 205 },
        data: {
          label: 'Whistle & Moan Contour',
          category: 'Detector',
          timingMs: 2.3,
          hits: 18,
          paramsSummary: 'NFFT 1024 · SNR >= 8 dB',
        },
      },
      {
        id: 'n5',
        type: 'studioNode',
        position: { x: 860, y: 120 },
        data: {
          label: 'ROCCA 50-Feature RF',
          category: 'Classifier',
          timingMs: 1.5,
          hits: 14,
          paramsSummary: 'Sousa plumbea vs Tursiops aduncus',
        },
      },
      {
        id: 'n6',
        type: 'studioNode',
        position: { x: 1130, y: 120 },
        data: {
          label: 'Raven TSV & Tethys XML',
          category: 'Export',
          timingMs: 0.3,
          hits: 14,
          paramsSummary: 'SHA-256 Reproducibility Manifest',
        },
      },
    ],
    edges: [
      { id: 'e1-2', source: 'n1', target: 'n2', animated: true },
      { id: 'e2-3', source: 'n2', target: 'n3', animated: true },
      { id: 'e2-4', source: 'n2', target: 'n4', animated: true },
      { id: 'e3-5', source: 'n3', target: 'n5', animated: true },
      { id: 'e4-5', source: 'n4', target: 'n5', animated: true },
      { id: 'e5-6', source: 'n5', target: 'n6', animated: true },
    ],
  },
  {
    id: 'nw_atlantic_baleen',
    name: 'NW Atlantic Baleen Upcall + TDOA Localizer',
    nodes: [
      {
        id: 'b1',
        type: 'studioNode',
        position: { x: 40, y: 120 },
        data: {
          label: 'Stereo FLAC Array',
          category: 'Input',
          timingMs: 0.3,
          hits: 2,
          paramsSummary: '16 kHz Stereo · Cape Cod',
        },
      },
      {
        id: 'b2',
        type: 'studioNode',
        position: { x: 320, y: 120 },
        data: {
          label: 'Band-Limited Energy (BLED)',
          category: 'Detector',
          timingMs: 1.4,
          hits: 9,
          paramsSummary: '50–300 Hz NARW Upcall',
        },
      },
      {
        id: 'b3',
        type: 'studioNode',
        position: { x: 600, y: 120 },
        data: {
          label: 'GCC-PHAT Bearing Track',
          category: 'Classifier',
          timingMs: 1.1,
          hits: 9,
          paramsSummary: '0.18° RMSE Stereo TDOA',
        },
      },
      {
        id: 'b4',
        type: 'studioNode',
        position: { x: 880, y: 120 },
        data: {
          label: 'Hybrid Millidecade Export',
          category: 'Export',
          timingMs: 0.4,
          hits: 9,
          paramsSummary: 'Martin et al. (2021) CSV',
        },
      },
    ],
    edges: [
      { id: 'be1', source: 'b1', target: 'b2', animated: true },
      { id: 'be2', source: 'b2', target: 'b3', animated: true },
      { id: 'be3', source: 'b3', target: 'b4', animated: true },
    ],
  },
];

export const FlowchartView: React.FC<{ onLog?: (msg: string) => void }> = ({ onLog }) => {
  const [presetId, setPresetId] = useState(FLOW_PRESETS[0].id);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<FlowNodeData>>(FLOW_PRESETS[0].nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(FLOW_PRESETS[0].edges);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>('n3');
  const [runCount, setRunCount] = useState(1);

  const onConnect = useCallback(
    (connection: Parameters<typeof addEdge>[0]) =>
      setEdges((eds) => addEdge({ ...connection, animated: true }, eds)),
    [setEdges],
  );

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) ?? null;

  const loadPreset = (id: string) => {
    const p = FLOW_PRESETS.find((x) => x.id === id);
    if (!p) return;
    setPresetId(id);
    setNodes(p.nodes);
    setEdges(p.edges);
    setSelectedNodeId(p.nodes[0]?.id ?? null);
    onLog?.(`Loaded flowchart preset: ${p.name}`);
  };

  const runPipeline = () => {
    setRunCount((c) => c + 1);
    setNodes((nds) =>
      nds.map((n, idx) => ({
        ...n,
        data: {
          ...n.data,
          timingMs: Number((0.4 + ((idx * 0.7 + runCount * 0.2) % 2.6)).toFixed(1)),
          hits: n.data.category === 'Input' ? 1 : Math.max(4, n.data.hits + ((runCount + idx) % 3) - 1),
        },
      })),
    );
    onLog?.(`Executed PAMGuard pipeline (${nodes.length} nodes, ${edges.length} links)`);
  };

  const addNode = () => {
    const id = `n-${Date.now()}`;
    const next: Node<FlowNodeData> = {
      id,
      type: 'studioNode',
      position: { x: 260 + (nodes.length % 4) * 90, y: 290 },
      data: {
        label: 'SPICE Click Detector',
        category: 'Detector',
        timingMs: 1.2,
        hits: 24,
        paramsSummary: '2–96 kHz · Teager-Kaiser Energy',
      },
    };
    setNodes((nds) => [...nds, next]);
    setSelectedNodeId(id);
  };

  const saveFlow = () => {
    const payload = {
      schema: 'soniclet.flowchart.v1',
      presetId,
      nodes,
      edges,
    };
    sonicBackend.downloadTextFile(
      `${presetId}.sletflow.json`,
      JSON.stringify(payload, null, 2),
      'application/json',
    );
  };

  const loadFlowFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        if (Array.isArray(parsed.nodes) && Array.isArray(parsed.edges)) {
          setNodes(parsed.nodes);
          setEdges(parsed.edges);
          onLog?.(`Loaded flowchart from ${file.name}`);
        }
      } catch {
        onLog?.(`Invalid .sletflow.json file: ${file.name}`);
      }
    };
    reader.readAsText(file);
  };

  const totalMs = nodes.reduce((acc, n) => acc + n.data.timingMs, 0);

  return (
    <div className="w-full h-full flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Top Pipeline Toolbar */}
      <div className="h-10 shrink-0 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 overflow-x-auto">
        <div className="flex items-center gap-2">
          <span className="text-[12px] font-semibold text-[var(--text-primary)] whitespace-nowrap">
            PAMGuard Pipeline Builder
          </span>
          <select
            value={presetId}
            onChange={(e) => loadPreset(e.target.value)}
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)] outline-none"
          >
            {FLOW_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-[11px] font-mono-num text-[var(--text-muted)] mr-1">
            Total: {totalMs.toFixed(1)} ms
          </span>
          <button
            type="button"
            onClick={addNode}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[11px] flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Node
          </button>
          <button
            type="button"
            onClick={runPipeline}
            className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1"
          >
            <Play className="w-3 h-3" />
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
                if (f) loadFlowFile(f);
              }}
            />
          </label>
        </div>
      </div>

      {/* Main Split: ReactFlow Canvas + Node Inspector */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 min-w-0 h-full">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) => setSelectedNodeId(node.id)}
            snapToGrid
            snapGrid={[16, 16]}
            fitView
          >
            <Background gap={20} size={1} color="var(--border)" />
            <Controls />
            <MiniMap
              nodeColor="var(--accent)"
              maskColor="rgba(10,13,18,0.65)"
              pannable
              zoomable
            />
          </ReactFlow>
        </div>

        {/* Right Node Inspector */}
        <aside className="w-64 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] p-3 overflow-y-auto space-y-3">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Node Inspector
          </div>
          {selectedNode ? (
            <div className="space-y-3">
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

              <label className="block space-y-1">
                <span className="text-[11px] text-[var(--text-muted)]">Parameters</span>
                <textarea
                  rows={3}
                  value={selectedNode.data.paramsSummary}
                  onChange={(e) =>
                    setNodes((nds) =>
                      nds.map((n) =>
                        n.id === selectedNode.id
                          ? { ...n, data: { ...n.data, paramsSummary: e.target.value } }
                          : n,
                      ),
                    )
                  }
                  className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] font-mono-num text-[var(--text-secondary)]"
                />
              </label>

              <div className="grid grid-cols-2 gap-2 pt-2 border-t border-[var(--border)]">
                <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Stage Latency</div>
                  <div className="text-[13px] font-mono-num text-[var(--text-primary)]">
                    {selectedNode.data.timingMs.toFixed(1)} ms
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Stage Events</div>
                  <div className="text-[13px] font-mono-num text-[var(--ok)]">
                    {selectedNode.data.hits}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <p className="text-[11px] text-[var(--text-muted)]">Select a node to inspect.</p>
          )}
        </aside>
      </div>
    </div>
  );
};
