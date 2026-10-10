import {
  Background, Controls, MiniMap, Position, ReactFlow, ReactFlowProvider,
  type Edge, type Node,
  useReactFlow,
} from "@xyflow/react";
import { useMemo, useState } from "react";
import "@xyflow/react/dist/style.css";

type Tensor = {
  name: string; element_type?: string; shape?: Array<{ kind: "fixed" | "symbolic" | "unknown"; value?: number | string }> | null;
};
type GraphNode = {
  id: string; name: string; display_name: string; operator: string;
  inputs: Tensor[]; outputs: Tensor[]; attributes: Array<Record<string, unknown>>;
  quantization: "floating_point" | "quantized" | "unknown";
  initializer_inputs: Array<Record<string, unknown>>; warnings: string[];
};
export type GraphInspection = {
  schema_version: number; graph_name: string; model_sha256: string;
  node_count: number; edge_count: number; quantization_status: string;
  graph_inputs: Tensor[]; graph_outputs: Tensor[]; nodes: GraphNode[];
  edges: Array<{ id: string; source: string; target: string; tensor: string }>;
  warnings: string[];
};

const RENDER_LIMIT = 1500;
const dims = (shape: Tensor["shape"]) => shape == null ? "unknown shape" : `[${shape.map((dimension) => dimension.kind === "fixed" ? dimension.value : dimension.kind === "symbolic" ? dimension.value : "?").join(", ")}]`;

function GraphCanvas({ graph, search, operator, onSelect }: {
  graph: GraphInspection; search: string; operator: string; onSelect: (node: GraphNode | null) => void;
}) {
  const { fitView } = useReactFlow();
  const { nodes, edges } = useMemo(() => {
    const sourceNodes = graph.nodes;
    const query = search.trim().toLowerCase();
    const matching = sourceNodes.filter((node) => (!operator || node.operator === operator) &&
      (!query || [node.name, node.display_name, node.operator, ...node.inputs.map((tensor) => tensor.name), ...node.outputs.map((tensor) => tensor.name)].some((value) => value.toLowerCase().includes(query))));
    const matchIds = new Set(matching.slice(0, RENDER_LIMIT).map((node) => node.id));
    const visibleIds = new Set(matchIds);
    for (const edge of graph.edges) {
      if (visibleIds.size < RENDER_LIMIT && matchIds.has(edge.source)) visibleIds.add(edge.target);
      if (visibleIds.size < RENDER_LIMIT && matchIds.has(edge.target)) visibleIds.add(edge.source);
    }
    const displayed = sourceNodes.filter((node) => visibleIds.has(node.id)).slice(0, RENDER_LIMIT);
    const rank = new Map<string, number>();
    const rowsPerRank = new Map<number, number>();
    const incomingNodes = new Map<string, string[]>();
    for (const edge of graph.edges) {
      const values = incomingNodes.get(edge.target) ?? [];
      values.push(edge.source);
      incomingNodes.set(edge.target, values);
    }
    for (const node of sourceNodes) {
      const previous = (incomingNodes.get(node.id) ?? []).map((source) => rank.get(source) ?? 0);
      const layer = previous.length ? Math.max(...previous) + 1 : 1;
      rank.set(node.id, layer);
    }
    const positioned: Node[] = displayed.map((node) => {
      const layer = rank.get(node.id) ?? 1;
      const row = rowsPerRank.get(layer) ?? 0;
      rowsPerRank.set(layer, row + 1);
      return {
        id: node.id, type: "default", position: { x: layer * 290, y: row * 132 },
        sourcePosition: Position.Right, targetPosition: Position.Left,
        data: { label: `${node.display_name}\n${node.operator}\n${node.quantization.replaceAll("_", " ")}` },
        style: { background: node.quantization === "quantized" ? "#28231a" : node.quantization === "floating_point" ? "#151515" : "#1e1e1e", color: "#eee", border: `1px solid ${node.quantization === "quantized" ? "#74613a" : "#444"}`, borderRadius: 10, padding: 12, width: 190, whiteSpace: "pre-line", font: "11px var(--mono)" },
      };
    });
    if (!query && !operator) {
      for (const [index, tensor] of graph.graph_inputs.entries()) {
        positioned.push({ id: `input:${tensor.name}`, type: "input", position: { x: 0, y: index * 90 }, data: { label: `${tensor.name}\n${tensor.element_type} ${dims(tensor.shape)}` } });
      }
      const lastLayer = Math.max(1, ...rank.values()) + 1;
      for (const [index, tensor] of graph.graph_outputs.entries()) {
        positioned.push({ id: `output:${tensor.name}`, type: "output", position: { x: lastLayer * 290, y: index * 90 }, data: { label: `${tensor.name}\n${tensor.element_type} ${dims(tensor.shape)}` } });
      }
    }
    const ids = new Set(positioned.map((node) => node.id));
    const visibleEdges: Edge[] = graph.edges.filter((edge) => ids.has(edge.source) && ids.has(edge.target)).map((edge) => ({
      id: edge.id, source: edge.source, target: edge.target, label: edge.tensor,
      animated: false, style: { stroke: "#666", strokeWidth: 1 }, labelStyle: { fill: "#888", fontSize: 9 },
    }));
    return { nodes: positioned, edges: visibleEdges };
  }, [graph, operator, search]);
  return <section className="graph-canvas" aria-label="Interactive ONNX computation graph">
    <div className="graph-canvas-toolbar"><span>{nodes.length} / {graph.node_count} nodes shown</span><button className="pill secondary" type="button" onClick={() => void fitView({ padding: 0.2, duration: 200 })}>Fit graph</button></div>
    <ReactFlow nodes={nodes} edges={edges} fitView fitViewOptions={{ padding: 0.2 }} minZoom={0.08} maxZoom={2.2} nodesFocusable elementsSelectable onNodeClick={(_, node) => onSelect(graph.nodes.find((item) => item.id === node.id) ?? null)} onPaneClick={() => onSelect(null)} aria-label="ONNX graph canvas">
      <Background color="#303030" gap={24} size={1} /><MiniMap pannable zoomable nodeColor={(node) => String((node.style as Record<string, unknown> | undefined)?.background ?? "#303030")} /><Controls showInteractive={false} />
    </ReactFlow>
  </section>;
}

function GraphExplorerContent({ graph }: { graph: GraphInspection }) {
  const [search, setSearch] = useState("");
  const [operator, setOperator] = useState("");
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const operators = [...new Set(graph.nodes.map((node) => node.operator))].sort();
  return <div className="panel graph-panel">
    <div className="panel-title"><div><h3>ONNX computation graph</h3><p>{graph.graph_name || "Unnamed graph"} · {graph.node_count.toLocaleString()} nodes · {graph.edge_count.toLocaleString()} tensor edges · {graph.quantization_status.replaceAll("_", " ")}</p></div><span className="mono graph-hash">{graph.model_sha256.slice(0, 12)}</span></div>
    <div className="graph-toolbar"><label className="field graph-search"><span>Find node, operator, or tensor</span><input aria-label="Search ONNX graph" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search graph" /></label><label className="field graph-filter"><span>Operator type</span><select aria-label="Filter by operator" value={operator} onChange={(event) => setOperator(event.target.value)}><option value="">All operators</option>{operators.map((value) => <option key={value}>{value}</option>)}</select></label></div>
    <div className="graph-legend"><span><i className="legend-float" />Floating point</span><span><i className="legend-quant" />Quantized operator</span><span><i className="legend-unknown" />Unknown evidence</span></div>
    {graph.node_count > RENDER_LIMIT && <p className="graph-warning" role="status">Large graph: at most {RENDER_LIMIT.toLocaleString()} nodes are rendered at once. Search or filter to focus the view.</p>}
    {graph.warnings.map((warning) => <p key={warning} className="graph-warning">{warning}</p>)}
    <div className="graph-layout"><GraphCanvas graph={graph} search={search} operator={operator} onSelect={setSelected} />
      <aside className="graph-inspector" aria-label="Selected node details"><h4>{selected?.display_name ?? "Select a node"}</h4>{selected ? <><p className="mono">{selected.operator} · {selected.quantization.replaceAll("_", " ")}</p><dl><dt>Original name</dt><dd>{selected.name || "Unnamed"}</dd><dt>Inputs</dt><dd>{selected.inputs.length ? selected.inputs.map((tensor) => <code key={tensor.name}>{tensor.name} · {tensor.element_type} {dims(tensor.shape)}</code>) : "None"}</dd><dt>Outputs</dt><dd>{selected.outputs.length ? selected.outputs.map((tensor) => <code key={tensor.name}>{tensor.name} · {tensor.element_type} {dims(tensor.shape)}</code>) : "None"}</dd><dt>Attributes</dt><dd><pre>{JSON.stringify(selected.attributes, null, 2)}</pre></dd><dt>Initializers</dt><dd><pre>{JSON.stringify(selected.initializer_inputs, null, 2)}</pre></dd>{selected.warnings.length > 0 && <><dt>Warnings</dt><dd>{selected.warnings.join(" ")}</dd></>}</dl></> : <p>Choose a graph node to inspect its declared tensors, operator attributes, weights, and quantization evidence.</p>}
      <div className="graph-io"><b>Graph inputs</b>{graph.graph_inputs.map((tensor) => <code key={tensor.name}>{tensor.name} · {tensor.element_type} {dims(tensor.shape)}</code>)}<b>Graph outputs</b>{graph.graph_outputs.map((tensor) => <code key={tensor.name}>{tensor.name} · {tensor.element_type} {dims(tensor.shape)}</code>)}</div></aside>
    </div>
  </div>;
}

export function GraphExplorer({ graph }: { graph: GraphInspection }) {
  return <ReactFlowProvider><GraphExplorerContent graph={graph} /></ReactFlowProvider>;
}
