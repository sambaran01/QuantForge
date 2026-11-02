import {
	act,
	cleanup,
	fireEvent,
	render,
	screen,
	waitFor,
	within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const invokeMock = vi.hoisted(() => vi.fn());
const listenMock = vi.hoisted(() => vi.fn());
const openMock = vi.hoisted(() => vi.fn());
const saveMock = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/api/event", () => ({ listen: listenMock }));
vi.mock("@tauri-apps/plugin-dialog", () => ({
	open: openMock,
	save: saveMock,
}));

describe("QuantForge desktop navigation", () => {
	beforeEach(() => {
		listenMock.mockResolvedValue(vi.fn());
		saveMock.mockReset();
		invokeMock.mockResolvedValue({
			cpu_vendor: "GenuineIntel",
			cpu_model: "Test CPU",
			physical_cores: 4,
			logical_processors: 8,
			avx2: true,
			avx512: [],
			vnni: [],
			installed_memory_bytes: null,
			available_memory_bytes: null,
			windows_version: "Windows test host",
		});
	});

	afterEach(() => {
		cleanup();
		vi.unstubAllGlobals();
		localStorage.clear();
	});

	it("renders the core screens and supports keyboard navigation", async () => {
		const user = userEvent.setup();
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		const overview = navigation.getByRole("button", { name: /Overview/ });
		const models = navigation.getByRole("button", { name: /Models/ });

		overview.focus();
		await user.keyboard("{Tab}");
		expect(document.activeElement).toBe(models);
		await user.keyboard("{Enter}");
		expect(screen.getByRole("heading", { name: "Models" })).toBeTruthy();

		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		expect(screen.getByRole("heading", { name: "Autopilot" })).toBeTruthy();
		await user.click(navigation.getByRole("button", { name: /Benchmarks/ }));
		expect(screen.getByRole("heading", { name: "Benchmarks" })).toBeTruthy();
		await user.click(navigation.getByRole("button", { name: /Reports/ }));
		expect(screen.getByRole("heading", { name: "Reports" })).toBeTruthy();
	});

	it("routes a typed tensor payload from Models through the v2 inference command", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "typed_infer")
				return Promise.resolve({
					execution_provider: "CPUExecutionProvider",
					outputs: [{ name: "scores", shape: [1, 2] }],
				});
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\multi-input.onnx")
			.mockResolvedValueOnce("C:\\data\\typed-payload.json");
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Models/ }));
		await user.click(screen.getByRole("button", { name: "Browse" }));
		await user.click(screen.getByRole("button", { name: "Typed inference" }));
		const typedCall = invokeMock.mock.calls.find(
			([command]) => command === "typed_infer",
		);
		expect(typedCall?.[1]).toEqual({
			modelPath: "C:\\models\\multi-input.onnx",
			payloadPath: "C:\\data\\typed-payload.json",
		});
		expect(await screen.findByText("Typed inference outputs")).toBeTruthy();
	});

	it("profiles into the selected store after switching away from a prior run", async () => {
		const user = userEvent.setup();
		vi.stubGlobal(
			"ResizeObserver",
			class {
				observe() {}
				unobserve() {}
				disconnect() {}
			},
		);
		const selectedWorkspace = "C:\\experiments\\selected-store";
		const staleOutput = "C:\\experiments\\previous-autopilot-output";
		localStorage.setItem("qf-workspace", "C:\\experiments\\initial-store");
		invokeMock.mockReset();
		openMock.mockReset();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "run_optimization")
				return Promise.resolve({
					experiment_id: "previous-experiment",
					comparison: { selected_candidate_id: "previous-candidate" },
					candidates: [],
				});
			if (command === "typed_profile")
				return Promise.resolve({
					profiling: { schema_version: 1, operators: [] },
				});
			if (command === "inspect_model_graph")
				return Promise.resolve({
					status: "ok",
					result: {
						schema_version: 1,
						graph_name: "profile-test",
						model_sha256: "a".repeat(64),
						node_count: 0,
						edge_count: 0,
						quantization_status: "floating_point",
						graph_inputs: [],
						graph_outputs: [],
						nodes: [],
						edges: [],
						warnings: [],
					},
				});
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\model.onnx")
			.mockResolvedValueOnce("C:\\data\\samples.csv")
			.mockResolvedValueOnce("C:\\data\\calibration.json")
			.mockResolvedValueOnce("C:\\data\\validation.json")
			.mockResolvedValueOnce("C:\\data\\preprocess.json")
			.mockResolvedValueOnce(staleOutput)
			.mockResolvedValueOnce(selectedWorkspace)
			.mockResolvedValueOnce("C:\\data\\typed-payload.json");

		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		for (const label of [
			"ONNX model",
			"Dataset root or CSV",
			"Calibration contract",
			"Held-out manifest",
			"Input / preprocessing contract",
			"Experiment output folder",
		]) {
			await user.click(screen.getByRole("button", { name: `Browse ${label}` }));
		}
		await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
		await screen.findByText(/Experiment finished/);

		await user.click(screen.getByRole("button", { name: /EXPERIMENT STORE/ }));
		await waitFor(() =>
			expect(localStorage.getItem("qf-workspace")).toBe(selectedWorkspace),
		);

		await user.click(navigation.getByRole("button", { name: /Models/ }));
		await user.click(screen.getByRole("button", { name: "Profile operators" }));
		const profileCall = invokeMock.mock.calls.find(
			([command]) => command === "typed_profile",
		);
		expect(profileCall?.[1]).toEqual({
			modelPath: "C:\\models\\model.onnx",
			payloadPath: "C:\\data\\typed-payload.json",
			outputDirectory: selectedWorkspace,
			experimentId: undefined,
			candidateId: "baseline",
		});
	});

	it("shows elapsed time emitted by the local optimizer while it runs", async () => {
		const user = userEvent.setup();
		let finishOptimization:
			| ((report: Record<string, unknown>) => void)
			| undefined;
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "run_optimization") {
				return new Promise<Record<string, unknown>>((resolve) => {
					finishOptimization = resolve;
				});
			}
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\model.onnx")
			.mockResolvedValueOnce("C:\\data")
			.mockResolvedValueOnce("C:\\data\\calibration.json")
			.mockResolvedValueOnce("C:\\data\\validation.json")
			.mockResolvedValueOnce("C:\\data\\input-contract.json")
			.mockResolvedValueOnce("C:\\experiments");
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		const browse = async (label: string) =>
			user.click(screen.getByRole("button", { name: `Browse ${label}` }));
		await browse("ONNX model");
		await browse("Dataset root or CSV");
		await browse("Calibration contract");
		await browse("Held-out manifest");
		await browse("Input / preprocessing contract");
		await browse("Experiment output folder");
		await user.type(
			screen.getByRole("textbox", { name: "CPU thread counts (optional)" }),
			"1",
		);
		await user.type(
			screen.getByRole("textbox", {
				name: "Graph optimization levels (optional)",
			}),
			"disable",
		);
		await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
		const optimizeCall = invokeMock.mock.calls.find(
			([command]) => command === "run_optimization",
		);
		expect(optimizeCall?.[1].request.time_budget).toBe("30m");
		expect(optimizeCall?.[1].request.candidate_timeout).toBe("10m");
		expect(optimizeCall?.[1].request.max_candidates).toBe(35);
		expect(optimizeCall?.[1].request.thread_counts).toBe("1");
		expect(optimizeCall?.[1].request.graph_optimization_levels).toBe("disable");

		const onProgress = listenMock.mock.calls[0]?.[1] as
			| ((event: {
					payload: {
						status: string;
						elapsed_ms: number;
						experiment_id?: string;
						candidate_id?: string;
						candidate_stage?: string;
						stage?: string;
						records_processed?: number;
						total_records?: number;
						percentage?: number;
						throughput_records_per_second?: number;
						active_batch_size?: number;
						memory_bytes?: number;
					};
			  }) => void)
			| undefined;
		expect(onProgress).toBeTruthy();
		act(() =>
			onProgress?.({
				payload: {
					status: "running",
					elapsed_ms: 65_000,
					experiment_id: "run-progress-test",
					candidate_id: "dynamic-int8",
					candidate_stage: "quantizing",
					stage: "onnx_inference",
					records_processed: 50_000,
					total_records: 1_000_000,
					percentage: 5,
					throughput_records_per_second: 12_500,
					active_batch_size: 256,
					memory_bytes: 32 * 1024 * 1024,
				},
			}),
		);
		expect(screen.getByRole("status").textContent).toContain(
			"Optimizer running · onnx_inference · elapsed 01:05 · experiment run-progress-test · dynamic-int8: quantizing",
		);
		expect(screen.getByRole("status").textContent).toContain(
			`${(50_000).toLocaleString()} / ${(1_000_000).toLocaleString()} records · 5.0% · ${(12_500).toLocaleString()} rows/s · batch 256 · worker 32.0 MiB`,
		);

		finishOptimization?.({ experiment_id: "run-progress-test" });
		expect(
			await screen.findByRole("heading", { name: "Reports" }),
		).toBeTruthy();
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		expect(screen.getByText(/Optimizer completed/)).toBeTruthy();
		expect(screen.getByText(/experiment run-progress-test/)).toBeTruthy();
	});

	it("preserves optimizer failure details while refreshing experiment history", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "run_optimization")
				return Promise.reject(
					"invalid Autopilot configuration: candidate budget is too small",
				);
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\model.onnx")
			.mockResolvedValueOnce("C:\\data")
			.mockResolvedValueOnce("C:\\data\\calibration.json")
			.mockResolvedValueOnce("C:\\data\\validation.json")
			.mockResolvedValueOnce("C:\\data\\input-contract.json")
			.mockResolvedValueOnce("C:\\experiments");
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		for (const label of [
			"ONNX model",
			"Dataset root or CSV",
			"Calibration contract",
			"Held-out manifest",
			"Input / preprocessing contract",
			"Experiment output folder",
		]) {
			await user.click(screen.getByRole("button", { name: `Browse ${label}` }));
		}
		await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
		expect((await screen.findByRole("alert")).textContent).toContain(
			"candidate budget is too small",
		);
		expect(screen.getByText("Optimizer failed · elapsed 00:00")).toBeTruthy();
	});

	it("prepares a custom CSV classification dataset and passes its generated contracts to Autopilot", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "inspect_dataset")
				return Promise.resolve({
					format: "csv",
					row_count: 12,
					columns: [
						{ name: "f0", dtype: "float64" },
						{ name: "f1", dtype: "float64" },
						{ name: "label", dtype: "int64" },
					],
				});
			if (command === "prepare_dataset")
				return Promise.resolve({
					prepared_directory: "C:\\experiments\\dataset-inputs",
					sample_count: 12,
					calibration_count: 9,
					evaluation_count: 3,
				});
			if (command === "run_optimization")
				return Promise.resolve({
					experiment_id: "custom-data-run",
					experiment_status: "succeeded",
				});
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\model.onnx")
			.mockResolvedValueOnce("C:\\experiments")
			.mockResolvedValueOnce("C:\\datasets\\classes.csv");
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		await user.click(screen.getByRole("button", { name: "Browse ONNX model" }));
		await user.click(
			screen.getByRole("button", { name: "Browse Experiment output folder" }),
		);
		await user.click(
			screen.getByRole("button", {
				name: "Browse Dataset file or image manifest",
			}),
		);
		expect(await screen.findByText("CSV · 12 rows")).toBeTruthy();
		await user.clear(
			screen.getByRole("textbox", { name: "Ordered feature columns" }),
		);
		await user.type(
			screen.getByRole("textbox", { name: "Ordered feature columns" }),
			"f0, f1",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Target column" }),
			"label",
		);
		await user.clear(screen.getByRole("spinbutton", { name: "Split seed" }));
		await user.type(
			screen.getByRole("spinbutton", { name: "Split seed" }),
			"77",
		);
		await user.clear(
			screen.getByRole("spinbutton", { name: "Held-out fraction" }),
		);
		await user.type(
			screen.getByRole("spinbutton", { name: "Held-out fraction" }),
			"0.25",
		);
		await user.click(
			screen.getByRole("button", { name: "Prepare split for Autopilot" }),
		);
		expect(
			await screen.findByText(/Prepared 12 samples: 9 calibration, 3 held-out/),
		).toBeTruthy();
		const preparation = invokeMock.mock.calls.find(
			([command]) => command === "prepare_dataset",
		);
		expect(preparation?.[1]).toMatchObject({
			sourcePath: "C:\\datasets\\classes.csv",
			modelPath: "C:\\models\\model.onnx",
			settings: {
				feature_columns: ["f0", "f1"],
				target_column: "label",
				seed: 77,
				validation_fraction: 0.25,
				preprocessing: { kind: "none" },
			},
		});
		await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
		const optimization = invokeMock.mock.calls.find(
			([command]) => command === "run_optimization",
		);
		expect(optimization?.[1].request).toMatchObject({
			dataset: "C:\\experiments\\dataset-inputs",
			calibration: "C:\\experiments\\dataset-inputs\\calibration-contract.json",
			validation: "C:\\experiments\\dataset-inputs\\validation-manifest.json",
			preprocess: "C:\\experiments\\dataset-inputs\\input-contract.json",
		});
	});

	it("inspects selected NPZ arrays and passes their names to the dataset reader", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation(
			(command: string, args?: { settings?: Record<string, string> }) => {
				if (command === "hardware_profile")
					return Promise.resolve({ logical_processors: 8 });
				if (command === "list_experiments") return Promise.resolve([]);
				if (command === "inspect_dataset") {
					const selected = args?.settings;
					if (
						selected?.feature_array === "features" &&
						selected.label_array === "labels"
					) {
						return Promise.resolve({
							format: "npz",
							row_count: 30,
							columns: [
								{ name: "features", dtype: "float32" },
								{ name: "labels", dtype: "int64" },
							],
						});
					}
					return Promise.resolve({
						format: "npz",
						row_count: null,
						columns: [
							{ name: "features", dtype: "float32" },
							{ name: "labels", dtype: "int64" },
						],
					});
				}
				return Promise.resolve({});
			},
		);
		openMock.mockResolvedValueOnce("C:\\datasets\\classes.npz");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.click(
			screen.getByRole("button", {
				name: "Browse Dataset file or image manifest",
			}),
		);
		expect(await screen.findByText("NPZ · null rows")).toBeTruthy();
		await user.type(
			screen.getByRole("textbox", { name: "Feature array key" }),
			"features",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Label array key" }),
			"labels",
		);
		await user.click(screen.getByRole("button", { name: "Inspect dataset" }));
		expect(await screen.findByText("NPZ · 30 rows")).toBeTruthy();
		const inspection = invokeMock.mock.calls
			.filter(([command]) => command === "inspect_dataset")
			.at(-1);
		expect(inspection?.[1]).toMatchObject({
			sourcePath: "C:\\datasets\\classes.npz",
			settings: { feature_array: "features", label_array: "labels" },
		});
	});

	it("configures, persists, restores, and prepares the bounded CSV stream path", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "inspect_dataset")
				return Promise.resolve({
					format: "csv",
					row_count: 1_000_000,
					columns: [
						{ name: "f0", dtype: "float32" },
						{ name: "f1", dtype: "float32" },
						{ name: "f2", dtype: "float32" },
						{ name: "label", dtype: "int64" },
					],
				});
			if (command === "prepare_dataset")
				return Promise.resolve({
					prepared_directory: "C:\\experiments\\streamed",
					sample_count: 1_000_000,
					calibration_count: 800_000,
					evaluation_count: 200_000,
				});
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\stream.onnx")
			.mockResolvedValueOnce("C:\\experiments")
			.mockResolvedValueOnce("C:\\datasets\\million.csv");
		const first = render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.click(screen.getByRole("button", { name: "Browse ONNX model" }));
		await user.click(
			screen.getByRole("button", { name: "Browse Experiment output folder" }),
		);
		await user.click(
			screen.getByRole("button", {
				name: "Browse Dataset file or image manifest",
			}),
		);
		await user.type(
			screen.getByRole("textbox", { name: "Configuration name" }),
			"Streamed CSV",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Ordered feature columns" }),
			"f0, f1, f2",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Target column" }),
			"label",
		);
		const contract = {
			schema_version: 2,
			inputs: [
				{
					name: "input",
					element_type: "float32",
					shape: ["batch", 3],
					layout: "nc",
					source: "f0,f1,f2",
				},
			],
			outputs: [
				{
					name: "output",
					element_type: "float32",
					shape: ["batch", 2],
					layout: "nc",
				},
			],
			output_adapter: {
				kind: "scores",
				tensor: "output",
				class_dimension: 1,
				labels: ["zero", "one"],
				logits: true,
				top_k: 1,
			},
		};
		fireEvent.change(
			screen.getByRole("textbox", {
				name: "Typed tensor mapping contract JSON",
			}),
			{ target: { value: JSON.stringify(contract) } },
		);
		await user.click(
			screen.getByRole("checkbox", {
				name: /Stream dataset in bounded batches/,
			}),
		);
		await user.clear(
			screen.getByRole("spinbutton", { name: "Streaming batch size" }),
		);
		await user.type(
			screen.getByRole("spinbutton", { name: "Streaming batch size" }),
			"128",
		);
		await user.clear(
			screen.getByRole("spinbutton", { name: "Memory budget (MiB)" }),
		);
		await user.type(
			screen.getByRole("spinbutton", { name: "Memory budget (MiB)" }),
			"32",
		);
		await user.click(
			screen.getByRole("button", { name: "Save dataset configuration" }),
		);
		const saved = JSON.parse(
			localStorage.getItem("qf-dataset-configurations") ?? "[]",
		);
		expect(saved[0].settings).toMatchObject({
			streaming: true,
			batch_size: 128,
			memory_budget_bytes: 32 * 1024 * 1024,
			calibration_sample_limit: 64,
			calibration_seed: 42,
			calibration_sampling_strategy: "reservoir_uniform",
		});
		first.unmount();
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.selectOptions(
			screen.getByRole("combobox", { name: "Saved dataset configuration" }),
			"Streamed CSV",
		);
		openMock
			.mockResolvedValueOnce("C:\\models\\stream.onnx")
			.mockResolvedValueOnce("C:\\experiments");
		await user.click(screen.getByRole("button", { name: "Browse ONNX model" }));
		await user.click(
			screen.getByRole("button", { name: "Browse Experiment output folder" }),
		);
		expect(
			(
				screen.getByRole("checkbox", {
					name: /Stream dataset in bounded batches/,
				}) as HTMLInputElement
			).checked,
		).toBe(true);
		expect(screen.getByDisplayValue("128")).toBeTruthy();
		expect(screen.getByDisplayValue("32")).toBeTruthy();
		expect(screen.getByDisplayValue("64")).toBeTruthy();
		expect(screen.getAllByDisplayValue("42")).toHaveLength(2);
		await user.click(
			screen.getByRole("button", { name: "Prepare split for Autopilot" }),
		);
		expect(await screen.findByText(/Prepared 1000000 samples/)).toBeTruthy();
		const prepared = invokeMock.mock.calls.find(
			([command]) => command === "prepare_dataset",
		);
		expect(prepared?.[1].settings).toMatchObject({
			streaming: true,
			batch_size: 128,
			memory_budget_bytes: 32 * 1024 * 1024,
			calibration_sample_limit: 64,
			calibration_seed: 42,
			typed_contract: contract,
		});
	});

	it("saves and reloads an explicit dataset mapping on this device", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "inspect_dataset")
				return Promise.resolve({
					format: "csv",
					row_count: 12,
					columns: [
						{ name: "f0", dtype: "float64" },
						{ name: "f1", dtype: "float64" },
						{ name: "f2", dtype: "float64" },
						{ name: "class", dtype: "int64" },
					],
				});
			return Promise.resolve({});
		});
		openMock.mockResolvedValueOnce("C:\\datasets\\reusable.csv");
		const first = render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		await user.click(
			screen.getByRole("button", {
				name: "Browse Dataset file or image manifest",
			}),
		);
		await user.type(
			screen.getByRole("textbox", { name: "Configuration name" }),
			"Reusable table",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Ordered feature columns" }),
			"f2, f0, f1",
		);
		await user.type(
			screen.getByRole("textbox", { name: "Target column" }),
			"class",
		);
		const typedContract =
			'{"schema_version":2,"inputs":[{"name":"features","element_type":"float32","shape":["batch",3],"layout":"nc","source":"f0,f1,f2"}],"outputs":[{"name":"scores","element_type":"float32","shape":["batch",2],"layout":"nc"}],"output_adapter":{"kind":"scores","tensor":"scores","class_dimension":1,"labels":["no","yes"],"logits":true,"top_k":1}}';
		fireEvent.change(
			screen.getByRole("textbox", {
				name: "Typed tensor mapping contract JSON",
			}),
			{ target: { value: typedContract } },
		);
		await user.click(
			screen.getByRole("button", { name: "Save dataset configuration" }),
		);
		expect(
			JSON.parse(localStorage.getItem("qf-dataset-configurations") ?? "[]"),
		).toMatchObject([
			{
				name: "Reusable table",
				source: "C:\\datasets\\reusable.csv",
				settings: {
					feature_columns: ["f2", "f0", "f1"],
					target_column: "class",
					typed_contract: {
						schema_version: 2,
						inputs: [{ name: "features", source: "f0,f1,f2" }],
					},
				},
			},
		]);

		first.unmount();
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.selectOptions(
			screen.getByRole("combobox", { name: "Saved dataset configuration" }),
			"Reusable table",
		);
		expect(await screen.findByDisplayValue("f2, f0, f1")).toBeTruthy();
		expect(
			(
				screen.getByRole("textbox", {
					name: "Typed tensor mapping contract JSON",
				}) as HTMLTextAreaElement
			).value,
		).toContain('"schema_version": 2');
		expect(screen.getByDisplayValue("class")).toBeTruthy();
		expect(
			screen.getByText("Loaded saved dataset configuration “Reusable table”."),
		).toBeTruthy();
	});

	it("invokes the backend model export for the persisted selected experiment", async () => {
		const user = userEvent.setup();
		const report = {
			experiment_id: "export-run",
			baseline: { model_sha256: "baseline-hash", external_tensor_data: [] },
			candidates: [
				{
					candidate_id: "winner",
					artifact_sha256: "winner-hash",
					state: "feasible",
				},
			],
			comparison: { selected_candidate_id: "winner" },
		};
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments")
				return Promise.resolve([{ id: "export-run", status: "succeeded" }]);
			if (command === "read_report") return Promise.resolve(report);
			if (command === "export_model")
				return Promise.resolve({
					path: "C:\\exports\\winner.onnx",
					sha256: "winner-hash",
					artifact_bytes: 128,
					external_tensor_files: 0,
				});
			return Promise.resolve({});
		});
		localStorage.setItem("qf-workspace", "C:\\experiments");
		saveMock.mockResolvedValue("C:\\exports\\winner.onnx");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Reports/ }),
		);
		await user.selectOptions(
			screen.getByRole("combobox", { name: "Report experiment" }),
			"export-run",
		);
		await screen.findByText(/Experiment report · persisted evidence/);
		await user.click(
			screen.getByRole("button", { name: "Export selected model" }),
		);
		const exportCall = invokeMock.mock.calls.find(
			([command]) => command === "export_model",
		);
		expect(exportCall?.[1]).toMatchObject({
			outputDir: "C:\\experiments",
			experimentId: "export-run",
			destination: "C:\\exports\\winner.onnx",
			sourceModel: null,
		});
		expect(await screen.findByText(/winner.onnx · 128 bytes/)).toBeTruthy();
	});

	it("renders missing metrics as unavailable and shows persisted rejection evidence", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments")
				return Promise.resolve([{ id: "compare-run", status: "succeeded" }]);
			if (command === "compare_experiment")
				return Promise.resolve({
					comparison: { selected_candidate_id: "baseline" },
					candidates: [
						{
							candidate_id: "baseline",
							state: "feasible",
							accuracy: 0.9,
							median_latency_us: 10,
							p95_latency_us: 12,
							artifact_bytes: 99,
							constraint_outcomes: ["feasible"],
							rejection_reasons: [],
						},
						{
							candidate_id: "dynamic-int8",
							state: "unsupported",
							accuracy: null,
							median_latency_us: null,
							p95_latency_us: null,
							artifact_bytes: null,
							constraint_outcomes: [],
							rejection_reasons: ["no supported integer operators"],
						},
					],
				});
			return Promise.resolve({});
		});
		localStorage.setItem("qf-workspace", "C:\\experiments");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Benchmarks/ }),
		);
		await user.selectOptions(
			screen.getByRole("combobox", { name: "Experiment" }),
			"compare-run",
		);
		expect(
			await screen.findByText((_, element) =>
				Boolean(
					element?.classList.contains("winner-tag") &&
						element.textContent?.includes("baseline"),
				),
			),
		).toBeTruthy();
		expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(3);
		await user.click(
			screen.getByRole("button", { name: /Inspect candidate dynamic-int8/ }),
		);
		expect(screen.getByText("no supported integer operators")).toBeTruthy();
	});

	it("routes cancellation to the backend and retains the cancelled terminal state", async () => {
		const user = userEvent.setup();
		let cancelOptimization: (() => void) | undefined;
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "run_optimization")
				return new Promise((_resolve, reject) => {
					cancelOptimization = () => reject("optimization cancelled by user");
				});
			if (command === "cancel_optimization") {
				cancelOptimization?.();
				return Promise.resolve();
			}
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\model.onnx")
			.mockResolvedValueOnce("C:\\data")
			.mockResolvedValueOnce("C:\\data\\calibration.json")
			.mockResolvedValueOnce("C:\\data\\validation.json")
			.mockResolvedValueOnce("C:\\data\\input-contract.json")
			.mockResolvedValueOnce("C:\\experiments");
		render(<App />);
		const navigation = within(
			screen.getByRole("navigation", { name: "Main navigation" }),
		);
		await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
		for (const label of [
			"ONNX model",
			"Dataset root or CSV",
			"Calibration contract",
			"Held-out manifest",
			"Input / preprocessing contract",
			"Experiment output folder",
		]) {
			await user.click(screen.getByRole("button", { name: `Browse ${label}` }));
		}
		await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
		await user.click(await screen.findByRole("button", { name: "Cancel" }));
		expect(
			invokeMock.mock.calls.some(
				([command]) => command === "cancel_optimization",
			),
		).toBe(true);
		expect(await screen.findByText(/Optimizer cancelled/)).toBeTruthy();
		expect(
			await screen.findByText(
				"Experiment cancelled. Completed evidence has been preserved.",
			),
		).toBeTruthy();
	});

	it("persists and restores an image manifest root and preprocessing in the Autopilot workflow", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation(
			(command: string, args?: { settings?: Record<string, unknown> }) => {
				if (command === "hardware_profile")
					return Promise.resolve({ logical_processors: 8 });
				if (command === "list_experiments") return Promise.resolve([]);
				if (command === "inspect_dataset")
					return Promise.resolve(
						args?.settings?.image_manifest
							? {
									format: "image_manifest",
									row_count: 8,
									classes: ["bright", "dark"],
									class_counts: { bright: 4, dark: 4 },
								}
							: {
									format: "csv",
									row_count: 8,
									columns: [{ name: "image_path" }, { name: "label" }],
								},
					);
				if (command === "prepare_dataset")
					return Promise.resolve({
						prepared_directory: "C:\\experiments\\image-inputs",
						sample_count: 8,
						calibration_count: 6,
						evaluation_count: 2,
					});
				return Promise.resolve({});
			},
		);
		openMock
			.mockResolvedValueOnce("C:\\datasets\\images.csv")
			.mockResolvedValueOnce("C:\\datasets\\images");
		const first = render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.click(
			screen.getByRole("button", {
				name: "Browse Dataset file or image manifest",
			}),
		);
		await user.click(
			screen.getByRole("checkbox", {
				name: /CSV is an image path and label manifest/,
			}),
		);
		await user.click(
			screen.getByRole("button", {
				name: "Browse Image manifest image root (optional)",
			}),
		);
		await user.click(screen.getByRole("button", { name: "Inspect dataset" }));
		expect(await screen.findByText("IMAGE_MANIFEST · 8 rows")).toBeTruthy();
		await user.type(
			screen.getByRole("textbox", { name: "Configuration name" }),
			"Image manifest",
		);
		const contract = {
			schema_version: 2,
			inputs: [
				{
					name: "pixels",
					element_type: "float32",
					shape: ["batch", 1, 4, 4],
					layout: "nchw",
					source: "image",
				},
			],
			outputs: [
				{
					name: "scores",
					element_type: "float32",
					shape: ["batch", 2],
					layout: "nc",
				},
			],
			output_adapter: {
				kind: "scores",
				tensor: "scores",
				class_dimension: 1,
				labels: ["bright", "dark"],
				logits: true,
				top_k: 1,
			},
		};
		fireEvent.change(
			screen.getByRole("textbox", {
				name: "Typed tensor mapping contract JSON",
			}),
			{ target: { value: JSON.stringify(contract) } },
		);
		await user.click(
			screen.getByRole("button", { name: "Save dataset configuration" }),
		);
		expect(
			JSON.parse(localStorage.getItem("qf-dataset-configurations") ?? "[]")[0]
				.settings,
		).toMatchObject({
			image_manifest: true,
			image_root: "C:\\datasets\\images",
			typed_contract: contract,
		});
		first.unmount();
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.selectOptions(
			screen.getByRole("combobox", { name: "Saved dataset configuration" }),
			"Image manifest",
		);
		expect(await screen.findByText("IMAGE_MANIFEST · 8 rows")).toBeTruthy();
		const restoreInspect = invokeMock.mock.calls
			.filter(([command]) => command === "inspect_dataset")
			.at(-1);
		expect(restoreInspect?.[1].settings).toMatchObject({
			image_manifest: true,
			image_root: "C:\\datasets\\images",
		});
	});

	it("requests cancellation while image dataset preparation is active", async () => {
		const user = userEvent.setup();
		let cancelPrepare: (() => void) | undefined;
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "inspect_dataset")
				return Promise.resolve({
					format: "image_folder",
					row_count: 8,
					classes: ["bright", "dark"],
					class_counts: { bright: 4, dark: 4 },
				});
			if (command === "prepare_dataset")
				return new Promise((_resolve, reject) => {
					cancelPrepare = () =>
						reject("image dataset preparation cancelled by user");
				});
			if (command === "cancel_dataset_preparation") {
				cancelPrepare?.();
				return Promise.resolve();
			}
			return Promise.resolve({});
		});
		openMock
			.mockResolvedValueOnce("C:\\models\\image.onnx")
			.mockResolvedValueOnce("C:\\experiments")
			.mockResolvedValueOnce("C:\\datasets\\images");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		await user.click(screen.getByRole("button", { name: "Browse ONNX model" }));
		await user.click(
			screen.getByRole("button", { name: "Browse Experiment output folder" }),
		);
		await user.click(
			screen.getByRole("button", { name: "Choose image folder" }),
		);
		fireEvent.change(
			screen.getByRole("textbox", {
				name: "Typed tensor mapping contract JSON",
			}),
			{
				target: {
					value: JSON.stringify({
						schema_version: 2,
						inputs: [
							{
								name: "image",
								element_type: "float32",
								shape: ["batch", 3, 1, 1],
								layout: "nchw",
								source: "image",
							},
						],
						outputs: [
							{
								name: "scores",
								element_type: "float32",
								shape: ["batch", 2],
								layout: "nc",
							},
						],
						output_adapter: {
							kind: "scores",
							tensor: "scores",
							class_dimension: 1,
							labels: [],
							logits: true,
							top_k: 1,
						},
					}),
				},
			},
		);
		await user.click(
			screen.getByRole("button", { name: "Prepare split for Autopilot" }),
		);
		await user.click(
			await screen.findByRole("button", { name: "Cancel dataset preparation" }),
		);
		expect(
			invokeMock.mock.calls.some(
				([command]) => command === "cancel_dataset_preparation",
			),
		).toBe(true);
		expect(await screen.findByRole("alert")).toBeTruthy();
	});

	it("shows measured ONNX file size and readable tensor metadata", async () => {
		const user = userEvent.setup();
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([]);
			if (command === "inspect_model")
				return Promise.resolve({
					status: "ok",
					file_bytes: 1_310_720,
					result: {
						runtime_version: "1.30.0",
						execution_provider: "CPUExecutionProvider",
						inputs: [
							{
								name: "image_pixels",
								kind: "tensor",
								element_type: "float32",
								shape: [1, 3, null, null],
							},
						],
						outputs: [
							{ name: "scores", element_type: "float32", shape: [1, 1000] },
						],
					},
				});
			return Promise.resolve({});
		});
		openMock.mockResolvedValueOnce("C:\\models\\classifier.onnx");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Models/ }),
		);
		await user.click(screen.getByRole("button", { name: "Browse" }));
		await user.click(screen.getByRole("button", { name: "Validate model" }));
		expect(
			await screen.findByRole("heading", { name: "Model interface" }),
		).toBeTruthy();
		expect(screen.getByText("1.25 MiB")).toBeTruthy();
		expect(screen.getByRole("cell", { name: "image_pixels" })).toBeTruthy();
		expect(screen.getByRole("cell", { name: "[1, 3, ?, ?]" })).toBeTruthy();
		expect(screen.getAllByRole("cell", { name: "float32" })).toHaveLength(2);
	});

	it("opens searchable experiment history and updates candidate evidence on selection", async () => {
		const user = userEvent.setup();
		const experiment = {
			id: "history-run",
			status: "succeeded",
			created_at_unix_ms: 1_760_000_000_000,
			updated_at_unix_ms: 1_760_000_100_000,
			configuration: { source_model_path: "C:\\models\\classifier.onnx" },
			source_model_sha256: "a".repeat(64),
			validation_manifest_sha256: "b".repeat(64),
			calibration_manifest_sha256: "c".repeat(64),
		};
		const comparisonEvidence = {
			comparison: { selected_candidate_id: "fast-int8" },
			candidates: [
				{
					candidate_id: "baseline",
					state: "feasible",
					accuracy: 0.9,
					baseline_accuracy: 0.9,
					median_latency_us: 1000,
					p95_latency_us: 1200,
					artifact_bytes: 1000,
					artifact_sha256: "d".repeat(64),
					transformation_configuration: '{"family":"baseline"}',
					constraint_outcomes: ["feasible"],
					rejection_reasons: [],
				},
				{
					candidate_id: "fast-int8",
					state: "feasible",
					accuracy: 0.89,
					baseline_accuracy: 0.9,
					median_latency_us: 800,
					p95_latency_us: 900,
					artifact_bytes: 500,
					artifact_sha256: "e".repeat(64),
					transformation_configuration:
						'{"family":"dynamic-int8","weight_type":"QInt8"}',
					benchmark_configuration: {
						execution_provider: "CPUExecutionProvider",
						intra_op_threads: 2,
					},
					benchmark_sample_count: 500,
					constraint_outcomes: ["feasible"],
					rejection_reasons: [],
				},
			],
		};
		invokeMock.mockImplementation((command: string) => {
			if (command === "hardware_profile")
				return Promise.resolve({ logical_processors: 8 });
			if (command === "list_experiments") return Promise.resolve([experiment]);
			if (command === "compare_experiment")
				return Promise.resolve(comparisonEvidence);
			if (command === "read_report")
				return Promise.resolve({
					experiment_id: "history-run",
					baseline: {
						model_sha256: "d".repeat(64),
						external_tensor_data: [],
					},
					...comparisonEvidence,
				});
			return Promise.resolve({});
		});
		localStorage.setItem("qf-workspace", "C:\\experiments");
		render(<App />);
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /History/ }),
		);
		expect(await screen.findByText("history-run")).toBeTruthy();
		const historySearch = screen.getByRole("textbox", {
			name: "Search experiment history",
		});
		await user.type(historySearch, "classifier");
		expect(screen.getByText("classifier.onnx")).toBeTruthy();
		await user.clear(historySearch);
		await user.click(screen.getByRole("button", { name: "Compare" }));
		await user.click(
			await screen.findByRole("button", { name: /Inspect candidate baseline/ }),
		);
		expect(screen.getByRole("heading", { name: "baseline" })).toBeTruthy();
		expect(
			within(
				screen.getByRole("region", { name: "Evidence for baseline" }),
			).getByText("90.00%"),
		).toBeTruthy();
		await user.click(
			screen.getByRole("button", { name: /Inspect candidate fast-int8/ }),
		);
		expect(screen.getByRole("heading", { name: "fast-int8" })).toBeTruthy();
		const selectedEvidence = screen.getByRole("region", {
			name: "Evidence for fast-int8",
		});
		expect(within(selectedEvidence).getByText("89.00%")).toBeTruthy();
		expect(within(selectedEvidence).getByText("-1.00 pp")).toBeTruthy();
		expect(within(selectedEvidence).getByText("50.00%")).toBeTruthy();
		expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(3);
		await user.click(
			screen.getByText(
				"Inspect candidate configuration and benchmark provenance",
			),
		);
		expect(
			screen.getByText(/"execution_provider": "CPUExecutionProvider"/),
		).toBeTruthy();
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /History/ }),
		);
		await user.click(screen.getByRole("button", { name: "Open report" }));
		expect(
			await screen.findByRole("heading", { name: "Export selected model" }),
		).toBeTruthy();
		await user.click(
			within(
				screen.getByRole("navigation", { name: "Main navigation" }),
			).getByRole("button", { name: /Autopilot/ }),
		);
		expect(
			await screen.findByRole("heading", { name: "Experiment history-run" }),
		).toBeTruthy();
		expect(
			screen.getByRole("heading", { name: "Candidate comparison" }),
		).toBeTruthy();
	});
});
