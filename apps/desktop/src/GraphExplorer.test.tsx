import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { GraphExplorer, type GraphInspection, type OperatorProfile } from "./GraphExplorer";

vi.mock("@xyflow/react", () => ({
  Background: () => null,
  Controls: () => null,
  MiniMap: () => null,
  Position: { Left: "left", Right: "right" },
  ReactFlowProvider: ({ children }: { children: React.ReactNode }) => children,
  useReactFlow: () => ({ fitView: vi.fn() }),
  ReactFlow: ({ nodes, edges, onNodeClick }: { nodes: Array<{ id: string; data: { label: string } }>; edges: Array<{ label?: string }>; onNodeClick: (event: unknown, node: { id: string }) => void }) => <section aria-label="ONNX graph canvas">{nodes.map((node) => <button type="button" key={node.id} onClick={(event) => onNodeClick(event, node)}>{node.data.label}</button>)}<output>{edges.map((edge) => edge.label).join(",")}</output></section>,
}));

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
      operators: [{ node_name: "scores-node", node_identity: "1", operator_type: "Softmax", execution_provider: "CPUExecutionProvider", invocation_count: 3, total_duration_us: 12, average_duration_us: 4 }], unmatched_events: [] };
    const { container } = render(<GraphExplorer graph={graph} profile={profile} />);
    expect(screen.getByRole("region", { name: "Operator profiling summary" })).toBeTruthy();
    expect(screen.getByText(/12\.00 µs · 3 calls/)).toBeTruthy();
    const canvas = container.querySelector('[aria-label="ONNX graph canvas"]');
    fireEvent.click(within(canvas as HTMLElement).getByRole("button", { name: /Softmax/ }));
    expect(within(container).getByText("4.00 µs / 3")).toBeTruthy();
  });
});
