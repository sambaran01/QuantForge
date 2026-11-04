import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GraphExplorer, type GraphInspection, type OperatorProfile } from "./GraphExplorer";

vi.mock("@xyflow/react", () => ({
  Background: () => null,
  Controls: () => null,
  MiniMap: () => null,
  Position: { Left: "left", Right: "right" },
  ReactFlowProvider: ({ children }: { children: React.ReactNode }) => children,
  useReactFlow: () => ({ fitView: vi.fn() }),
  ReactFlow: ({ nodes, edges, onNodeClick }: { nodes: Array<{ id: string; type?: string; data: { label: string }; style?: React.CSSProperties }>; edges: Array<{ label?: string }>; onNodeClick: (event: unknown, node: { id: string }) => void }) => <section aria-label="ONNX graph canvas">{nodes.map((node) => <button type="button" data-node-type={node.type} style={node.style} key={node.id} onClick={(event) => onNodeClick(event, node)}>{node.data.label}</button>)}<output>{edges.map((edge) => edge.label).join(",")}</output></section>,
}));

afterEach(cleanup);

const graph: GraphInspection = {
  schema_version: 1, graph_name: "fixture", model_sha256: "a".repeat(64),
  node_count: 2, edge_count: 2, quantization_status: "floating_point",
  graph_inputs: [{ name: "features", element_type: "float", shape: [{ kind: "symbolic", value: "batch" }, { kind: "fixed", value: 3 }] }],
  graph_outputs: [{ name: "scores", element_type: "float", shape: [{ kind: "symbolic", value: "batch" }, { kind: "fixed", value: 2 }] }],
  nodes: [
    { id: "node-000000", name: "", display_name: "MatMul_0", operator: "MatMul", inputs: [{ name: "features", element_type: "float", shape: null }], outputs: [{ name: "hidden", element_type: "float", shape: null }], attributes: [], quantization: "floating_point", initializer_inputs: [], warnings: [] },
    { id: "node-000001", name: "scores-node", display_name: "scores-node", operator: "Softmax", inputs: [{ name: "hidden", element_type: "float", shape: null }], outputs: [{ name: "scores", element_type: "float", shape: null }], attributes: [{ name: "axis", kind: "int", value: 1 }], quantization: "floating_point", initializer_inputs: [], warnings: [] },
  ],
  edges: [{ id: "input:features->node-000000", source: "input:features", target: "node-000000", tensor: "features" }, { id: "node-000000->node-000001:hidden", source: "node-000000", target: "node-000001", tensor: "hidden" }, { id: "node-000001->output:scores", source: "node-000001", target: "output:scores", tensor: "scores" }],
  warnings: [],
};

describe("ONNX graph explorer", () => {
  it("keeps graph input and output labels readable on dark boundary nodes", () => {
    render(<GraphExplorer graph={graph} />);
    const canvas = screen.getByRole("region", { name: "ONNX graph canvas" });
    const input = canvas.querySelector<HTMLButtonElement>(
      'button[data-node-type="input"]',
    );
    const output = canvas.querySelector<HTMLButtonElement>(
      'button[data-node-type="output"]',
    );
    expect(input).not.toBeNull();
    expect(output).not.toBeNull();

    for (const node of [input as HTMLButtonElement, output as HTMLButtonElement]) {
      expect(node.style.background).toBe("rgb(29, 37, 46)");
      expect(node.style.color).toBe("rgb(241, 243, 245)");
      expect(node.style.border).toBe("1px solid rgb(83, 96, 108)");
    }
  });

  it("searches actual operators and shows selected node tensors and attributes", () => {
    render(<GraphExplorer graph={graph} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Search ONNX graph" }), { target: { value: "Softmax" } });
    const node = screen.getByRole("button", { name: /Softmax/ });
    expect(node).toBeTruthy();
    fireEvent.click(node);
    expect(screen.getAllByText("scores-node").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/axis/)).toBeTruthy();
    expect(screen.getByText(/hidden · float/)).toBeTruthy();
  });

  it("displays declared symbolic dimensions and graph quantization state", () => {
    render(<GraphExplorer graph={graph} />);
    expect(screen.getAllByText(/floating point/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/batch/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("All operators").length).toBeGreaterThanOrEqual(1);
  });

  it("shows measured operator hotspots and timing units", () => {
    const profile: OperatorProfile = { schema_version: 1, unit: "microseconds", total_operator_duration_us: 12,
      operators: [{ node_name: "scores-node", node_identity: "1", operator_type: "Softmax", execution_provider: "CPUExecutionProvider", invocation_count: 3, total_duration_us: 12, average_duration_us: 4, minimum_duration_us: 2, maximum_duration_us: 6, percentage_of_operator_time: 100 }], unmatched_events: [] };
    const { container } = render(<GraphExplorer graph={graph} profile={profile} />);
    expect(screen.getByRole("region", { name: "Operator profiling summary" })).toBeTruthy();
    expect(screen.getByText(/12\.00 µs · 3 calls/)).toBeTruthy();
    const canvas = container.querySelector('[aria-label="ONNX graph canvas"]');
    fireEvent.click(within(canvas as HTMLElement).getByRole("button", { name: /Softmax/ }));
    expect(within(container).getByText("4.00 µs / 3")).toBeTruthy();
    expect(screen.getByRole("button", { name: /2\.00–6\.00 µs range/ })).toBeTruthy();
  });

  it("preserves ambiguous and fused runtime events as unmatched instead of guessing by operator type", () => {
    const duplicateGraph: GraphInspection = { ...graph, nodes: [
      { ...graph.nodes[0], name: "duplicate", display_name: "duplicate-a" },
      { ...graph.nodes[0], id: "node-000001", name: "duplicate", display_name: "duplicate-b" },
    ] };
    const profile: OperatorProfile = { schema_version: 1, unit: "microseconds", operators: [
      { node_name: "Fused_MatMul_kernel_time", node_identity: "optimized-fused-17", operator_type: "MatMul", execution_provider: "CPUExecutionProvider", invocation_count: 1, total_duration_us: 7, average_duration_us: 7 },
    ], unmatched_events: [] };
    render(<GraphExplorer graph={duplicateGraph} profile={profile} />);
    expect(screen.getByText(/Unmatched or fused events \(1\)/)).toBeTruthy();
    expect(screen.getByText(/not mapped to an unrelated node/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Fused_MatMul/ })).toHaveProperty("disabled", true);
  });

  it("keeps a 3,000-node graph searchable and safely maps only unique operator names", () => {
    const nodes = Array.from({ length: 3000 }, (_, index) => ({
      ...graph.nodes[0], id: `node-${String(index).padStart(6, "0")}`,
      name: `LargeNode-${index}`, display_name: `LargeNode-${index}`,
    }));
    const largeGraph: GraphInspection = { ...graph, node_count: nodes.length, edge_count: nodes.length - 1,
      nodes, edges: nodes.slice(1).map((node, index) => ({ id: `e-${index}`, source: nodes[index].id, target: node.id, tensor: `tensor-${index}` })) };
    const profile: OperatorProfile = { schema_version: 1, unit: "microseconds", operators: [
      { node_name: "LargeNode-2999", node_identity: "optimized-2999", operator_type: "MatMul", execution_provider: "CPUExecutionProvider", invocation_count: 2, total_duration_us: 20, average_duration_us: 10 },
    ], unmatched_events: [] };
    render(<GraphExplorer graph={largeGraph} profile={profile} />);
    expect(screen.getByText(/at most 1,500 nodes are rendered/)).toBeTruthy();
    fireEvent.change(screen.getByRole("textbox", { name: "Search ONNX graph" }), { target: { value: "LargeNode-2999" } });
    const node = within(screen.getByRole("region", { name: "ONNX graph canvas" })).getByRole("button", { name: /LargeNode-2999/ });
    fireEvent.click(node);
    expect(screen.getByRole("heading", { name: "LargeNode-2999" })).toBeTruthy();
    expect(screen.getByText("exact")).toBeTruthy();
  });
});
