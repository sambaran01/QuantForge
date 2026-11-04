import {
	Background,
	Controls,
	MiniMap,
	Position,
	ReactFlow,
	ReactFlowProvider,
	type Edge,
	type Node,
	useReactFlow,
} from "@xyflow/react";
import { memo, useMemo, useState } from "react";
import "@xyflow/react/dist/style.css";

type Tensor = {
	name: string;
	element_type?: string;
	shape?: Array<{
		kind: "fixed" | "symbolic" | "unknown";
		value?: number | string;
	}> | null;
};
type GraphNode = {
	id: string;
	name: string;
	display_name: string;
	operator: string;
	inputs: Tensor[];
	outputs: Tensor[];
	attributes: Array<Record<string, unknown>>;
	quantization: "floating_point" | "quantized" | "unknown";
	initializer_inputs: Array<Record<string, unknown>>;
	warnings: string[];
};
export type GraphInspection = {
	schema_version: number;
	graph_name: string;
	model_sha256: string;
	node_count: number;
	edge_count: number;
	quantization_status: string;
	graph_inputs: Tensor[];
	graph_outputs: Tensor[];
	nodes: GraphNode[];
	edges: Array<{ id: string; source: string; target: string; tensor: string }>;
	warnings: string[];
};
export type OperatorProfile = {
	schema_version: number;
	unit?: string;
	total_operator_duration_us?: number;
	model_sha256?: string;
	candidate_id?: string;
	operators: Array<{
		node_name: string;
		node_identity?: string;
		operator_type: string;
		execution_provider: string;
		invocation_count: number;
		total_duration_us: number;
		average_duration_us: number;
		minimum_duration_us?: number;
		maximum_duration_us?: number;
		percentage_of_operator_time?: number;
	}>;
	unmatched_events?: Array<{ event_name?: string; reason?: string }>;
};

const RENDER_LIMIT = 1500;
const boundaryNodeStyle = {
	background: "#1d252e",
	color: "#f1f3f5",
	border: "1px solid #53606c",
	borderRadius: 6,
	padding: 10,
	width: 240,
	whiteSpace: "pre-line" as const,
	overflowWrap: "anywhere" as const,
	lineHeight: 1.45,
	font: "13px var(--mono)",
};
const dims = (shape: Tensor["shape"]) =>
	shape == null
		? "unknown shape"
		: `[${shape.map((dimension) => (dimension.kind === "fixed" ? dimension.value : dimension.kind === "symbolic" ? dimension.value : "?")).join(", ")}]`;

const GraphCanvas = memo(function GraphCanvas({
	graph,
	search,
	operator,
	timingsByNodeId,
	nodeById,
	onSelect,
}: {
	graph: GraphInspection;
	search: string;
	operator: string;
	timingsByNodeId: Map<string, OperatorProfile["operators"][number]>;
	nodeById: Map<string, GraphNode>;
	onSelect: (node: GraphNode | null) => void;
}) {
	const { fitView } = useReactFlow();
	const nodeLayout = useMemo(() => {
		const rank = new Map<string, number>();
		const rowsPerRank = new Map<number, number>();
		const incomingNodes = new Map<string, string[]>();
		for (const edge of graph.edges) {
			const values = incomingNodes.get(edge.target);
			if (values) values.push(edge.source);
			else incomingNodes.set(edge.target, [edge.source]);
		}
		const positions = new Map<string, { x: number; y: number }>();
		let maxRank = 1;
		for (const node of graph.nodes) {
			let layer = 1;
			for (const source of incomingNodes.get(node.id) ?? [])
				layer = Math.max(layer, (rank.get(source) ?? 0) + 1);
			rank.set(node.id, layer);
			maxRank = Math.max(maxRank, layer);
			const row = rowsPerRank.get(layer) ?? 0;
			rowsPerRank.set(layer, row + 1);
			positions.set(node.id, { x: layer * 290, y: row * 132 });
		}
		return { positions, maxRank };
	}, [graph]);
	const { nodes, edges } = useMemo(() => {
		const sourceNodes = graph.nodes;
		const query = search.trim().toLowerCase();
		const matching = sourceNodes.filter(
			(node) =>
				(!operator || node.operator === operator) &&
				(!query ||
					[
						node.name,
						node.display_name,
						node.operator,
						...node.inputs.map((tensor) => tensor.name),
						...node.outputs.map((tensor) => tensor.name),
					].some((value) => value.toLowerCase().includes(query))),
		);
		const matchIds = new Set(
			matching.slice(0, RENDER_LIMIT).map((node) => node.id),
		);
		const visibleIds = new Set(matchIds);
		for (const edge of graph.edges) {
			if (visibleIds.size < RENDER_LIMIT && matchIds.has(edge.source))
				visibleIds.add(edge.target);
			if (visibleIds.size < RENDER_LIMIT && matchIds.has(edge.target))
				visibleIds.add(edge.source);
		}
		const displayed = sourceNodes
			.filter((node) => visibleIds.has(node.id))
			.slice(0, RENDER_LIMIT);
		const maxOperatorTime = Math.max(
			0,
			...[...timingsByNodeId.values()].map((item) => item.total_duration_us),
		);
		const positioned: Node[] = displayed.map((node) => {
			const position = nodeLayout.positions.get(node.id) ?? { x: 290, y: 0 };
			const timing = timingsByNodeId.get(node.id);
			const heat =
				timing && maxOperatorTime
					? timing.total_duration_us / maxOperatorTime
					: 0;
			const background =
				heat > 0
					? `rgb(${Math.round(42 + heat * 54)}, ${Math.round(38 + heat * 34)}, ${Math.round(30 + heat * 16)})`
					: node.quantization === "quantized"
						? "#382d1d"
						: node.quantization === "floating_point"
							? "#202932"
							: "#252d35";
			return {
				id: node.id,
				type: "default",
				position,
				sourcePosition: Position.Right,
				targetPosition: Position.Left,
				data: {
					label: `${node.display_name}\n${node.operator}\n${node.quantization.replaceAll("_", " ")}`,
				},
				style: {
					background,
					color: "#f1f3f5",
					border: `1px solid ${heat > 0 ? "#d8a657" : node.quantization === "quantized" ? "#927340" : "#53606c"}`,
					borderRadius: 6,
					padding: 12,
					width: 200,
					whiteSpace: "pre-line",
					font: "12px var(--mono)",
				},
			};
		});
		if (!query && !operator) {
			for (const [index, tensor] of graph.graph_inputs.entries()) {
				positioned.push({
					id: `input:${tensor.name}`,
					type: "input",
					position: { x: 0, y: index * 90 },
					style: boundaryNodeStyle,
					data: {
						label: `${tensor.name}\n${tensor.element_type} ${dims(tensor.shape)}`,
					},
				});
			}
			const lastLayer = nodeLayout.maxRank + 1;
			for (const [index, tensor] of graph.graph_outputs.entries()) {
				positioned.push({
					id: `output:${tensor.name}`,
					type: "output",
					position: { x: lastLayer * 290, y: index * 90 },
					style: boundaryNodeStyle,
					data: {
						label: `${tensor.name}\n${tensor.element_type} ${dims(tensor.shape)}`,
					},
				});
			}
		}
		const ids = new Set(positioned.map((node) => node.id));
		const visibleEdges: Edge[] = graph.edges
			.filter((edge) => ids.has(edge.source) && ids.has(edge.target))
			.map((edge) => ({
				id: edge.id,
				source: edge.source,
				target: edge.target,
				label: edge.tensor,
				animated: false,
				style: { stroke: "#697783", strokeWidth: 1 },
				labelStyle: { fill: "#a7b1bc", fontSize: 11 },
			}));
		return { nodes: positioned, edges: visibleEdges };
	}, [graph, nodeLayout, operator, search, timingsByNodeId]);
	return (
		<section
			className="graph-canvas"
			aria-label="Interactive ONNX computation graph"
		>
			<div className="graph-canvas-toolbar">
				<span>
					{nodes.length} / {graph.node_count} nodes shown
				</span>
				<button
					className="pill secondary"
					type="button"
					onClick={() => void fitView({ padding: 0.2, duration: 200 })}
				>
					Fit graph
				</button>
			</div>
			<ReactFlow
				nodes={nodes}
				edges={edges}
				fitView
				fitViewOptions={{ padding: 0.2 }}
				minZoom={0.08}
				maxZoom={2.2}
				onlyRenderVisibleElements
				nodesFocusable
				elementsSelectable
				onNodeClick={(_, node) => onSelect(nodeById.get(node.id) ?? null)}
				onPaneClick={() => onSelect(null)}
				aria-label="ONNX graph canvas"
			>
				<Background color="#303030" gap={24} size={1} />
				<MiniMap
					pannable
					zoomable
					nodeColor={(node) =>
						String(
							(node.style as Record<string, unknown> | undefined)?.background ??
								"#303030",
						)
					}
				/>
				<Controls showInteractive={false} />
			</ReactFlow>
		</section>
	);
});

function GraphExplorerContent({
	graph,
	profile,
	profiles,
}: {
	graph: GraphInspection;
	profile?: OperatorProfile | null;
	profiles?: OperatorProfile[];
}) {
	const [search, setSearch] = useState("");
	const [operator, setOperator] = useState("");
	const [minimumOperatorUs, setMinimumOperatorUs] = useState(0);
	const [operatorSort, setOperatorSort] = useState<"time" | "calls">("time");
	const [selected, setSelected] = useState<GraphNode | null>(null);
	const nodeById = useMemo(
		() => new Map(graph.nodes.map((node) => [node.id, node])),
		[graph],
	);
	const operators = useMemo(
		() => [...new Set(graph.nodes.map((node) => node.operator))].sort(),
		[graph],
	);
	const profileMapping = useMemo(() => {
		const byName = new Map<string, GraphNode[]>();
		const byIdentity = new Map<string, GraphNode[]>();
		for (const [index, node] of graph.nodes.entries()) {
			for (const identity of new Set([
				node.id,
				String(index),
				`node-${String(index).padStart(6, "0")}`,
			])) {
				const matches = byIdentity.get(identity);
				if (matches) matches.push(node);
				else byIdentity.set(identity, [node]);
			}
			for (const name of new Set(
				[node.name, node.display_name].filter(Boolean),
			)) {
				const key = `${node.operator}\0${name}`;
				const matches = byName.get(key);
				if (matches) matches.push(node);
				else byName.set(key, [node]);
			}
		}
		const timings = new Map<string, OperatorProfile["operators"][number]>();
		const statuses = new Map<
			OperatorProfile["operators"][number],
			"exact" | "derived" | "unmatched"
		>();
		for (const timing of profile?.operators ?? []) {
			const identity = timing.node_identity
				? (byIdentity
						.get(timing.node_identity)
						?.filter((node) => node.operator === timing.operator_type) ?? [])
				: [];
			if (identity.length === 1) {
				timings.set(identity[0].id, timing);
				statuses.set(
					timing,
					identity[0].id === timing.node_identity ? "exact" : "derived",
				);
				continue;
			}
			const derivedName = timing.node_name.replace(/_kernel_time$/, "");
			const exact =
				byName.get(`${timing.operator_type}\0${timing.node_name}`) ?? [];
			const derived = exact.length
				? exact
				: (byName.get(`${timing.operator_type}\0${derivedName}`) ?? []);
			const matches = exact.length ? exact : derived;
			if (matches.length === 1) {
				timings.set(matches[0].id, timing);
				statuses.set(timing, exact.length ? "exact" : "derived");
			} else statuses.set(timing, "unmatched");
		}
		return { timings, statuses };
	}, [graph, profile]);
	const selectedTiming = selected
		? profileMapping.timings.get(selected.id)
		: undefined;
	const unmatchedOperators = useMemo(
		() =>
			profile?.operators.filter(
				(timing) => profileMapping.statuses.get(timing) === "unmatched",
			) ?? [],
		[profile, profileMapping],
	);
	const priorProfile =
		profiles && profiles.length > 1 ? profiles[profiles.length - 2] : undefined;
	const comparedProfile =
		profiles && profiles.length > 1 ? profiles[profiles.length - 1] : undefined;
	const profileChanges = useMemo(() => {
		const priorByIdentity = new Map(
			(priorProfile?.operators ?? []).map((item) => [
				`${item.node_identity}:${item.node_name}:${item.operator_type}`,
				item,
			]),
		);
		return (comparedProfile?.operators ?? [])
			.flatMap((current) => {
				const previous = priorByIdentity.get(
					`${current.node_identity}:${current.node_name}:${current.operator_type}`,
				);
				return previous
					? [
							{
								current,
								previous,
								delta: current.total_duration_us - previous.total_duration_us,
							},
						]
					: [];
			})
			.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))
			.slice(0, 20);
	}, [priorProfile, comparedProfile]);
	const visibleTimings = useMemo(
		() =>
			(profile?.operators ?? [])
				.filter(
					(item) =>
						item.total_duration_us >= minimumOperatorUs &&
						(!operator || item.operator_type === operator),
				)
				.sort((a, b) =>
					operatorSort === "time"
						? b.total_duration_us - a.total_duration_us
						: b.invocation_count - a.invocation_count,
				)
				.slice(0, 100),
		[profile, minimumOperatorUs, operator, operatorSort],
	);
	return (
		<div className="panel graph-panel">
			<div className="panel-title">
				<div>
					<h3>ONNX computation graph</h3>
					<p>
						{graph.graph_name || "Unnamed graph"} ·{" "}
						{graph.node_count.toLocaleString()} nodes ·{" "}
						{graph.edge_count.toLocaleString()} tensor edges ·{" "}
						{graph.quantization_status.replaceAll("_", " ")}
					</p>
				</div>
				<span className="mono graph-hash">
					{graph.model_sha256.slice(0, 12)}
				</span>
			</div>
			<div className="graph-toolbar">
				<label className="field graph-search">
					<span>Find node, operator, or tensor</span>
					<input
						aria-label="Search ONNX graph"
						value={search}
						onChange={(event) => setSearch(event.target.value)}
						placeholder="Search graph"
					/>
				</label>
				<label className="field graph-filter">
					<span>Operator type</span>
					<select
						aria-label="Filter by operator"
						value={operator}
						onChange={(event) => setOperator(event.target.value)}
					>
						<option value="">All operators</option>
						{operators.map((value) => (
							<option key={value}>{value}</option>
						))}
					</select>
				</label>
			</div>
			<div className="graph-legend">
				<span>
					<i className="legend-float" />
					Floating point
				</span>
				<span>
					<i className="legend-quant" />
					Quantized operator
				</span>
				<span>
					<i className="legend-unknown" />
					Unknown evidence
				</span>
			</div>
			{graph.node_count > RENDER_LIMIT && (
				<p className="graph-warning" role="status">
					Large graph: at most {RENDER_LIMIT.toLocaleString()} nodes are
					rendered at once. Search or filter to focus the view.
				</p>
			)}
			{graph.warnings.map((warning) => (
				<p key={warning} className="graph-warning">
					{warning}
				</p>
			))}
			{profile && (
				<section
					className="panel graph-profile"
					aria-label="Operator profiling summary"
				>
					<h4>Measured ONNX Runtime operators</h4>
					<p>
						{profile.operators.length} groups ·{" "}
						{((profile.total_operator_duration_us ?? 0) / 1000).toFixed(3)} ms
						summed operator time · {profile.unit ?? "microseconds"}. This is
						instrumented operator time, not wall-clock latency.
					</p>
					<div className="two-fields">
						<label className="field">
							<span>Minimum operator total (µs)</span>
							<input
								aria-label="Minimum operator latency in microseconds"
								type="number"
								min="0"
								value={minimumOperatorUs}
								onChange={(event) =>
									setMinimumOperatorUs(
										Math.max(0, Number(event.target.value) || 0),
									)
								}
							/>
						</label>
						<label className="field">
							<span>Sort operator table</span>
							<select
								aria-label="Sort operator table"
								value={operatorSort}
								onChange={(event) =>
									setOperatorSort(event.target.value as "time" | "calls")
								}
							>
								<option value="time">Total execution time</option>
								<option value="calls">Invocation count</option>
							</select>
						</label>
					</div>
					<ol>
						{visibleTimings.map((item) => {
							const mapping = profileMapping.statuses.get(item) ?? "unmatched";
							const node = [...profileMapping.timings].find(
								([, timing]) => timing === item,
							)?.[0];
							return (
								<li
									key={`${item.node_identity}:${item.node_name}:${item.operator_type}`}
								>
									<button
										type="button"
										className="graph-hotspot"
										disabled={!node}
										onClick={() => {
											const target = node ? nodeById.get(node) : null;
											if (target) {
												setSelected(target);
												setOperator("");
												setSearch(target.name || target.display_name);
											}
										}}
									>
										{item.node_name} · {item.operator_type} ·{" "}
										{item.total_duration_us.toFixed(2)} µs ·{" "}
										{item.invocation_count} calls · {mapping}
										{item.minimum_duration_us !== undefined &&
										item.maximum_duration_us !== undefined
											? ` · ${item.minimum_duration_us.toFixed(2)}–${item.maximum_duration_us.toFixed(2)} µs range`
											: ""}
									</button>
								</li>
							);
						})}
					</ol>
					{unmatchedOperators.length + (profile.unmatched_events?.length ?? 0) >
						0 && (
						<details>
							<summary>
								Unmatched or fused events (
								{unmatchedOperators.length +
									(profile.unmatched_events?.length ?? 0)}
								)
							</summary>
							<ul>
								{unmatchedOperators.slice(0, 100).map((item) => (
									<li key={`operator:${item.node_identity}:${item.node_name}`}>
										{item.node_name} · {item.operator_type} · no unique
										name-and-type match; not mapped to an unrelated node
									</li>
								))}
								{profile.unmatched_events?.slice(0, 100).map((item) => (
									<li
										key={`${item.event_name ?? "unknown"}:${item.reason ?? "none"}`}
									>
										{item.event_name ?? "Unknown event"} ·{" "}
										{item.reason ?? "No graph match"}
									</li>
								))}
							</ul>
						</details>
					)}
				</section>
			)}
			{profileChanges.length > 0 && (
				<section
					className="panel graph-profile"
					aria-label="Operator profile comparison"
				>
					<h4>Profile comparison · exact runtime identities</h4>
					<p>
						{priorProfile?.candidate_id ?? "Earlier"} →{" "}
						{comparedProfile?.candidate_id ?? "Later"}. Only identical node
						identity, name, and operator type are compared; fused or renamed
						events are omitted.
					</p>
					<ul>
						{profileChanges.map(({ current, previous, delta }) => (
							<li
								key={`${current.node_identity}:${current.node_name}:${current.operator_type}`}
							>
								{current.node_name} · {delta >= 0 ? "+" : ""}
								{delta.toFixed(2)} µs · {previous.total_duration_us.toFixed(2)}{" "}
								→ {current.total_duration_us.toFixed(2)} µs
							</li>
						))}
					</ul>
				</section>
			)}
			<div className="graph-layout">
				<GraphCanvas
					graph={graph}
					search={search}
					operator={operator}
					timingsByNodeId={profileMapping.timings}
					nodeById={nodeById}
					onSelect={setSelected}
				/>
				<aside className="graph-inspector" aria-label="Selected node details">
					<h4>{selected?.display_name ?? "Select a node"}</h4>
					{selected ? (
						<>
							<p className="mono">
								{selected.operator} ·{" "}
								{selected.quantization.replaceAll("_", " ")}
							</p>
							{selectedTiming && (
								<dl>
									<dt>Profile mapping</dt>
									<dd>
										{profileMapping.statuses.get(selectedTiming) ?? "unmatched"}
									</dd>
									<dt>Profile total</dt>
									<dd>
										{selectedTiming.total_duration_us.toFixed(2)} µs (
										{(selectedTiming.percentage_of_operator_time ?? 0).toFixed(
											1,
										)}
										%)
									</dd>
									<dt>Average / calls</dt>
									<dd>
										{selectedTiming.average_duration_us.toFixed(2)} µs /{" "}
										{selectedTiming.invocation_count}
									</dd>
									{selectedTiming.minimum_duration_us !== undefined && (
										<>
											<dt>Minimum / maximum</dt>
											<dd>
												{selectedTiming.minimum_duration_us.toFixed(2)} /{" "}
												{(selectedTiming.maximum_duration_us ?? 0).toFixed(2)}{" "}
												µs
											</dd>
										</>
									)}
									<dt>Provider</dt>
									<dd>{selectedTiming.execution_provider}</dd>
								</dl>
							)}
							<dl>
								<dt>Original name</dt>
								<dd>{selected.name || "Unnamed"}</dd>
								<dt>Inputs</dt>
								<dd>
									{selected.inputs.length
										? selected.inputs.map((tensor) => (
												<code key={tensor.name}>
													{tensor.name} · {tensor.element_type}{" "}
													{dims(tensor.shape)}
												</code>
											))
										: "None"}
								</dd>
								<dt>Outputs</dt>
								<dd>
									{selected.outputs.length
										? selected.outputs.map((tensor) => (
												<code key={tensor.name}>
													{tensor.name} · {tensor.element_type}{" "}
													{dims(tensor.shape)}
												</code>
											))
										: "None"}
								</dd>
								<dt>Attributes</dt>
								<dd>
									<pre>{JSON.stringify(selected.attributes, null, 2)}</pre>
								</dd>
								<dt>Initializers</dt>
								<dd>
									<pre>
										{JSON.stringify(selected.initializer_inputs, null, 2)}
									</pre>
								</dd>
								{selected.warnings.length > 0 && (
									<>
										<dt>Warnings</dt>
										<dd>{selected.warnings.join(" ")}</dd>
									</>
								)}
							</dl>
						</>
					) : (
						<p>
							Choose a graph node to inspect its declared tensors, operator
							attributes, weights, and quantization evidence.
						</p>
					)}
					<div className="graph-io">
						<b>Graph inputs</b>
						{graph.graph_inputs.map((tensor) => (
							<code key={tensor.name}>
								{tensor.name} · {tensor.element_type} {dims(tensor.shape)}
							</code>
						))}
						<b>Graph outputs</b>
						{graph.graph_outputs.map((tensor) => (
							<code key={tensor.name}>
								{tensor.name} · {tensor.element_type} {dims(tensor.shape)}
							</code>
						))}
					</div>
				</aside>
			</div>
		</div>
	);
}

export function GraphExplorer({
	graph,
	profile,
	profiles,
}: {
	graph: GraphInspection;
	profile?: OperatorProfile | null;
	profiles?: OperatorProfile[];
}) {
	return (
		<ReactFlowProvider>
			<GraphExplorerContent
				graph={graph}
				profile={profile}
				profiles={profiles}
			/>
		</ReactFlowProvider>
	);
}
