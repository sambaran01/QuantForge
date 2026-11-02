import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
	GraphExplorer,
	type GraphInspection,
	type OperatorProfile,
} from "./GraphExplorer";
import {
	Activity,
	ArrowDownToLine,
	ArrowRight,
	ChartNoAxesCombined,
	Check,
	CheckCircle2,
	ChevronDown,
	CircleAlert,
	Cpu,
	Database,
	FileBox,
	FileCheck2,
	FilePlus2,
	Gauge,
	HardDrive,
	History,
	LayoutDashboard,
	LoaderCircle,
	Play,
	Radar,
	RefreshCw,
	Search,
	Settings2,
	ShieldCheck,
	SlidersHorizontal,
	Square,
	X,
} from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useState } from "react";

type View =
	| "Overview"
	| "Models"
	| "Autopilot"
	| "Benchmarks"
	| "History"
	| "Reports";
type Hardware = {
	cpu_vendor: string | null;
	cpu_model: string | null;
	physical_cores: number | null;
	logical_processors: number;
	avx2: boolean;
	avx512: string[];
	vnni: string[];
	installed_memory_bytes: number | null;
	available_memory_bytes: number | null;
	windows_version: string | null;
};
type Experiment = {
	id: string;
	status: string;
	created_at_unix_ms: number;
	updated_at_unix_ms: number;
	configuration: Record<string, unknown>;
	source_model_sha256: string;
	validation_manifest_sha256: string;
	calibration_manifest_sha256: string | null;
};
const sourceModelPath = (experiment: Experiment) => {
	const value = experiment.configuration.source_model_path;
	return typeof value === "string" ? value : "";
};
const sourceModelName = (experiment: Experiment) => {
	const path = sourceModelPath(experiment);
	return path.split(/[\\/]/).at(-1) || path || "Model name not recorded";
};
type Candidate = Record<string, unknown> & {
	candidate_id?: string;
	state?: string;
	accuracy?: number;
	median_latency_ms?: number;
	p95_latency_ms?: number;
	median_latency_us?: number;
	p95_latency_us?: number;
	artifact_bytes?: number;
	artifact_sha256?: string;
	rejection_reasons?: string[];
	constraint_outcomes?: string[];
};
type OptimizationRequest = {
	model: string;
	dataset: string;
	calibration: string;
	validation: string;
	preprocess: string;
	output: string;
	candidates: string;
	max_candidates: number;
	max_accuracy_loss: string;
	max_size: string;
	time_budget: string;
	candidate_timeout: string;
	thread_counts: string;
	graph_optimization_levels: string;
	autopilot: boolean;
};
type OptimizationProgress = {
	status: string;
	elapsed_ms: number;
	experiment_id?: string | null;
	candidate_id?: string | null;
	candidate_stage?: string | null;
	stage?: string | null;
	records_processed?: number | null;
	total_records?: number | null;
	percentage?: number | null;
	throughput_records_per_second?: number | null;
	active_batch_size?: number | null;
	memory_bytes?: number | null;
};
type SavedDatasetConfiguration = {
	name: string;
	source: string;
	labels: string;
	settings: Record<string, unknown>;
};
const readDatasetConfigurations = (): SavedDatasetConfiguration[] => {
	try {
		const value: unknown = JSON.parse(
			localStorage.getItem("qf-dataset-configurations") ?? "[]",
		);
		return Array.isArray(value)
			? value.filter(
					(item): item is SavedDatasetConfiguration =>
						item != null &&
						typeof item === "object" &&
						typeof item.name === "string" &&
						typeof item.source === "string" &&
						typeof item.settings === "object",
				)
			: [];
	} catch {
		return [];
	}
};
const readRecentModels = (): string[] => {
	try {
		const value: unknown = JSON.parse(
			localStorage.getItem("qf-recent-models") ?? "[]",
		);
		return Array.isArray(value)
			? value
					.filter((item): item is string => typeof item === "string")
					.slice(0, 5)
			: [];
	} catch {
		return [];
	}
};
const navigation: {
	name: View;
	icon: typeof LayoutDashboard;
	caption: string;
}[] = [
	{ name: "Overview", icon: LayoutDashboard, caption: "Workspace" },
	{ name: "Models", icon: FileBox, caption: "Library" },
	{ name: "Autopilot", icon: Radar, caption: "Experiments" },
	{ name: "Benchmarks", icon: ChartNoAxesCombined, caption: "Measurements" },
	{ name: "History", icon: History, caption: "Experiment store" },
	{ name: "Reports", icon: FilePlus2, caption: "Exports" },
];
const emptyRequest: OptimizationRequest = {
	model: "",
	dataset: "",
	calibration: "",
	validation: "",
	preprocess: "",
	output: "",
	candidates: "baseline,static-int8,dynamic-int8",
	max_candidates: 35,
	max_accuracy_loss: "1pp",
	max_size: "256MiB",
	time_budget: "30m",
	candidate_timeout: "10m",
	thread_counts: "",
	graph_optimization_levels: "",
	autopilot: true,
};
const fmtBytes = (value?: number | null) =>
	value == null
		? "—"
		: value >= 1024 ** 3
			? `${(value / 1024 ** 3).toFixed(1)} GB`
			: value >= 1024 ** 2
				? `${(value / 1024 ** 2).toFixed(1)} MiB`
				: `${(value / 1024).toFixed(1)} KiB`;
const fmtFileBytes = (value?: number | null) => {
	if (value == null || !Number.isFinite(value)) return "Not reported";
	if (value >= 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(2)} MiB`;
	if (value >= 1024) return `${(value / 1024).toFixed(1)} KiB`;
	return `${value} B`;
};
const fmtTime = (value: number) => new Date(value).toLocaleString();
const fmtElapsed = (value: number) => {
	const seconds = Math.floor(value / 1000);
	return `${Math.floor(seconds / 60)
		.toString()
		.padStart(2, "0")}:${(seconds % 60).toString().padStart(2, "0")}`;
};

export default function App() {
	const [view, setView] = useState<View>("Overview");
	const [hardware, setHardware] = useState<Hardware | null>(null);
	const [workspace, setWorkspace] = useState(
		localStorage.getItem("qf-workspace") ?? "",
	);
	const [experiments, setExperiments] = useState<Experiment[]>([]);
	const [selectedModel, setSelectedModel] = useState("");
	const [recentModels, setRecentModels] = useState<string[]>(readRecentModels);
	const [modelInspection, setModelInspection] = useState<Record<
		string,
		unknown
	> | null>(null);
	const [typedInference, setTypedInference] = useState<Record<
		string,
		unknown
	> | null>(null);
	const [modelGraph, setModelGraph] = useState<GraphInspection | null>(null);
	const [operatorProfile, setOperatorProfile] =
		useState<OperatorProfile | null>(null);
	const [operatorProfiles, setOperatorProfiles] = useState<OperatorProfile[]>(
		[],
	);
	const [graphBusy, setGraphBusy] = useState(false);
	const [datasetSource, setDatasetSource] = useState("");
	const [datasetLabels, setDatasetLabels] = useState("");
	const [datasetPreview, setDatasetPreview] = useState<Record<
		string,
		unknown
	> | null>(null);
	const [typedContractJson, setTypedContractJson] = useState("");
	const [imageManifest, setImageManifest] = useState(false);
	const [imageManifestRoot, setImageManifestRoot] = useState("");
	const [imagePreprocessingJson, setImagePreprocessingJson] = useState(
		'{"preset":"imagenet","resize":[224,224],"color":"rgb","layout":"nchw","dtype":"float32","scale":"zero_one"}',
	);
	const [datasetFeatureColumns, setDatasetFeatureColumns] = useState("");
	const [datasetTarget, setDatasetTarget] = useState("");
	const [datasetFeatureArray, setDatasetFeatureArray] = useState("");
	const [datasetLabelArray, setDatasetLabelArray] = useState("");
	const [datasetLabelMapping, setDatasetLabelMapping] = useState("{}");
	const [datasetPreprocessing, setDatasetPreprocessing] = useState("none");
	const [datasetMissingPolicy, setDatasetMissingPolicy] = useState("reject");
	const [datasetImputeValue, setDatasetImputeValue] = useState("0");
	const [datasetSeed, setDatasetSeed] = useState("42");
	const [datasetValidationFraction, setDatasetValidationFraction] =
		useState("0.2");
	const [streamingEnabled, setStreamingEnabled] = useState(false);
	const [streamBatchSize, setStreamBatchSize] = useState("256");
	const [streamMemoryBudgetMiB, setStreamMemoryBudgetMiB] = useState("64");
	const [calibrationSampleLimit, setCalibrationSampleLimit] = useState("64");
	const [calibrationSampleSeed, setCalibrationSampleSeed] = useState("42");
	const [datasetConfigName, setDatasetConfigName] = useState("");
	const [savedDatasetConfigurations, setSavedDatasetConfigurations] = useState<
		SavedDatasetConfiguration[]
	>(readDatasetConfigurations);
	const [datasetBusy, setDatasetBusy] = useState(false);
	const [preparingDataset, setPreparingDataset] = useState(false);
	const [request, setRequest] = useState<OptimizationRequest>(emptyRequest);
	const [running, setRunning] = useState(false);
	const [progress, setProgress] = useState<OptimizationProgress | null>(null);
	const [progressEvents, setProgressEvents] = useState<OptimizationProgress[]>(
		[],
	);
	const [activeReport, setActiveReport] = useState<Record<
		string,
		unknown
	> | null>(null);
	const [comparison, setComparison] = useState<{
		comparison?: { selected_candidate_id?: string | null };
		candidates?: Candidate[];
	} | null>(null);
	const [comparisonExperimentId, setComparisonExperimentId] = useState("");
	const [reportExperimentId, setReportExperimentId] = useState("");
	const [exportBusy, setExportBusy] = useState(false);
	const [exportResult, setExportResult] = useState<{
		path: string;
		sha256: string;
		artifact_bytes: number;
		external_tensor_files: number;
	} | null>(null);
	const [search, setSearch] = useState("");
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState("");
	const [notice, setNotice] = useState("");

	const refresh = useCallback(
		async (clearError = true) => {
			if (clearError) setError("");
			try {
				const detected = await invoke<Hardware>("hardware_profile");
				setHardware(detected);
				if (workspace) {
					const rows = await invoke<Experiment[]>("list_experiments", {
						outputDir: workspace,
					});
					setExperiments(rows);
				}
			} catch (cause) {
				setError(String(cause));
			}
		},
		[workspace],
	);
	useEffect(() => {
		void refresh();
	}, [refresh]);
	useEffect(() => {
		localStorage.setItem("qf-workspace", workspace);
	}, [workspace]);
	useEffect(() => {
		localStorage.setItem(
			"qf-dataset-configurations",
			JSON.stringify(savedDatasetConfigurations),
		);
	}, [savedDatasetConfigurations]);
	useEffect(() => {
		localStorage.setItem("qf-recent-models", JSON.stringify(recentModels));
	}, [recentModels]);
	useEffect(() => {
		let disposed = false;
		let unlisten: (() => void) | undefined;
		void listen<OptimizationProgress>("optimization-progress", (event) => {
			const next = event.payload;
			setProgress(next);
			setProgressEvents((current) => {
				const last = current.at(-1);
				const sameStage =
					last &&
					last.status === next.status &&
					last.stage === next.stage &&
					last.candidate_id === next.candidate_id &&
					last.candidate_stage === next.candidate_stage;
				return sameStage
					? [...current.slice(0, -1), next]
					: [...current, next].slice(-12);
			});
		}).then((stop) => {
			if (disposed) stop();
			else unlisten = stop;
		});
		return () => {
			disposed = true;
			unlisten?.();
		};
	}, []);
	const rememberModel = (path: string) => {
		if (!path) return;
		setSelectedModel(path);
		setRequest((current) => ({ ...current, model: path }));
		setRecentModels((current) =>
			[path, ...current.filter((item) => item !== path)].slice(0, 5),
		);
		setModelInspection(null);
		setModelGraph(null);
		setTypedInference(null);
		setOperatorProfile(null);
		setOperatorProfiles([]);
	};

	const choosePath = async (options: Parameters<typeof open>[0]) => {
		const selected = await open(options);
		return Array.isArray(selected) ? (selected[0] ?? "") : (selected ?? "");
	};
	const pickWorkspace = async () => {
		const path = await choosePath({
			directory: true,
			multiple: false,
			title: "Choose experiment folder",
		});
		if (!path) return;
		if (path !== workspace) {
			setExperiments([]);
			setActiveReport(null);
			setComparison(null);
			setComparisonExperimentId("");
			setReportExperimentId("");
			setExportResult(null);
			setOperatorProfile(null);
			setOperatorProfiles([]);
			setProgress(null);
			setProgressEvents([]);
			setError("");
			setNotice("");
		}
		setWorkspace(path);
	};
	const inspect = async (path = selectedModel) => {
		if (!path) return;
		setBusy(true);
		setError("");
		setModelInspection(null);
		try {
			const result = await invoke<Record<string, unknown>>("inspect_model", {
				modelPath: path,
			});
			setModelInspection(result);
			setNotice("Model inspection completed using ONNX Runtime CPU.");
		} catch (cause) {
			setError(String(cause));
		} finally {
			setBusy(false);
		}
	};
	const runTypedInference = async () => {
		if (!selectedModel) return;
		const payloadPath = await choosePath({
			multiple: false,
			title: "Choose typed tensor payload JSON",
			filters: [{ name: "QuantForge tensor payload", extensions: ["json"] }],
		});
		if (!payloadPath) return;
		setBusy(true);
		setError("");
		setTypedInference(null);
		try {
			const result = await invoke<Record<string, unknown>>("typed_infer", {
				modelPath: selectedModel,
				payloadPath,
			});
			setTypedInference(result);
			setNotice(
				"Typed ONNX inference completed with the version 2 tensor protocol.",
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setBusy(false);
		}
	};
	const runTypedProfile = async () => {
		if (!selectedModel) return;
		const payloadPath = await choosePath({
			multiple: false,
			title: "Choose typed tensor payload JSON to profile",
			filters: [{ name: "QuantForge tensor payload", extensions: ["json"] }],
		});
		if (!payloadPath) return;
		const outputDirectory = workspace || request.output;
		if (!outputDirectory) {
			setError(
				"Choose an experiment workspace before saving an operator profile.",
			);
			return;
		}
		setBusy(true);
		setError("");
		try {
			const reportComparison = activeReport?.comparison as
				| { selected_candidate_id?: string | null }
				| undefined;
			const result = await invoke<Record<string, unknown>>("typed_profile", {
				modelPath: selectedModel,
				payloadPath,
				outputDirectory,
				experimentId:
					typeof activeReport?.experiment_id === "string"
						? activeReport.experiment_id
						: undefined,
				candidateId: reportComparison?.selected_candidate_id ?? "baseline",
			});
			const profile = result.profiling as OperatorProfile | undefined;
			if (!profile || !Array.isArray(profile.operators))
				throw new Error("Profile response did not contain operator events.");
			setOperatorProfile(profile);
			setOperatorProfiles((previous) => [...previous, profile]);
			if (!modelGraph && !(await inspectGraph(selectedModel))) {
				throw new Error(
					"Profile data was captured, but the graph could not be loaded for node mapping.",
				);
			}
			setNotice(
				"Measured ONNX Runtime operator profile captured. Instrumented timings are separate from benchmark latency.",
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setBusy(false);
		}
	};
	const inspectGraph = async (path = selectedModel) => {
		if (!path) return false;
		setGraphBusy(true);
		setError("");
		setModelGraph(null);
		try {
			const envelope = await invoke<{
				status: string;
				result?: GraphInspection;
				error?: { message?: string };
			}>("inspect_model_graph", { modelPath: path });
			if (envelope.status !== "ok" || !envelope.result)
				throw new Error(
					envelope.error?.message ??
						"Graph inspection did not return metadata.",
				);
			setModelGraph(envelope.result);
			setNotice("ONNX graph metadata was extracted from the model protobuf.");
			return true;
		} catch (cause) {
			setError(String(cause));
			return false;
		} finally {
			setGraphBusy(false);
		}
	};
	const datasetSettings = () => {
		const seed = Number(datasetSeed);
		const validationFraction = Number(datasetValidationFraction);
		if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
			throw new Error("Split seed must be a uint32 integer.");
		if (
			!Number.isFinite(validationFraction) ||
			validationFraction < 0.05 ||
			validationFraction > 0.5
		)
			throw new Error("Held-out fraction must be between 0.05 and 0.5.");
		const settings: Record<string, unknown> = {
			seed,
			validation_fraction: validationFraction,
			preprocessing: { kind: datasetPreprocessing },
			missing_value_policy: datasetMissingPolicy,
		};
		if (typedContractJson.trim()) {
			let contract: unknown;
			try {
				contract = JSON.parse(typedContractJson);
			} catch {
				throw new Error("Typed tensor contract must be valid JSON.");
			}
			if (
				!contract ||
				typeof contract !== "object" ||
				(contract as { schema_version?: number }).schema_version !== 2 ||
				!Array.isArray((contract as { inputs?: unknown }).inputs) ||
				!Array.isArray((contract as { outputs?: unknown }).outputs) ||
				!(contract as { output_adapter?: unknown }).output_adapter
			)
				throw new Error(
					"Typed tensor contract must declare schema_version 2, named inputs/outputs, and an output_adapter.",
				);
			settings.typed_contract = contract;
		}
		if (streamingEnabled) {
			if (
				![
					"csv",
					"parquet",
					"npy",
					"npz",
					"image_folder",
					"image_manifest",
				].includes(String(datasetPreview?.format)) ||
				(imageManifest &&
					!["csv", "image_manifest"].includes(String(datasetPreview?.format)))
			)
				throw new Error(
					"Out-of-core mode supports numeric CSV/Parquet/NPY/NPZ and JPEG/PNG image folders or manifests.",
				);
			const contract = settings.typed_contract as
				| { inputs?: Array<{ element_type?: string; shape?: unknown[] }> }
				| undefined;
			const supportedTypes = new Set([
				"float32",
				"float16",
				"float64",
				"int32",
				"int64",
				"uint8",
				"int8",
				"bool",
			]);
			if (
				!contract?.inputs?.length ||
				contract.inputs.some(
					(input) =>
						!supportedTypes.has(String(input.element_type)) ||
						!Array.isArray(input.shape) ||
						input.shape.length < 2 ||
						(input.shape[0] !== "batch" && !Number.isInteger(input.shape[0])),
				)
			)
				throw new Error(
					"Out-of-core mode requires supported typed inputs with a batch dimension and static per-sample shapes.",
				);
			const batchSize = Number(streamBatchSize);
			const budgetMiB = Number(streamMemoryBudgetMiB);
			if (
				!Number.isInteger(batchSize) ||
				batchSize < 1 ||
				batchSize > 1024 ||
				!Number.isInteger(budgetMiB) ||
				budgetMiB < 1 ||
				budgetMiB > 64
			)
				throw new Error(
					"Streaming batch size must be 1–1024 and memory budget 1–64 MiB.",
				);
			const sampleLimit = Number(calibrationSampleLimit);
			const sampleSeed = Number(calibrationSampleSeed);
			if (
				!Number.isInteger(sampleLimit) ||
				sampleLimit < 1 ||
				sampleLimit > 10000 ||
				!Number.isInteger(sampleSeed) ||
				sampleSeed < 0 ||
				sampleSeed > 0xffffffff
			)
				throw new Error(
					"Calibration sample limit must be 1–10,000 and calibration seed must be a uint32 integer.",
				);
			if (datasetMissingPolicy !== "reject")
				throw new Error(
					"Streaming tensor mappings currently reject null/missing values; choose Reject missing values.",
				);
			if (
				contract.inputs.some(
					(input) =>
						typeof input.shape?.[0] === "number" &&
						input.shape[0] !== batchSize,
				)
			)
				throw new Error(
					"Streaming batch size must match every fixed model batch dimension.",
				);
			settings.streaming = true;
			settings.batch_size = batchSize;
			settings.memory_budget_bytes = budgetMiB * 1024 * 1024;
			settings.calibration_sample_limit = sampleLimit;
			settings.calibration_seed = sampleSeed;
			settings.calibration_sampling_strategy = "reservoir_uniform";
		}
		if (
			datasetPreview?.format === "image_folder" ||
			datasetPreview?.format === "image_manifest" ||
			imageManifest
		) {
			if (!typedContractJson.trim())
				throw new Error(
					"Image datasets require an explicit typed model input contract.",
				);
			try {
				settings.image_preprocessing = JSON.parse(imagePreprocessingJson);
			} catch {
				throw new Error("Image preprocessing must be valid JSON.");
			}
			if (imageManifest) {
				settings.image_manifest = true;
				if (imageManifestRoot.trim())
					settings.image_root = imageManifestRoot.trim();
			}
		}
		if (datasetMissingPolicy === "impute") {
			const value = Number(datasetImputeValue);
			if (!Number.isFinite(value))
				throw new Error(
					"Missing-value imputation requires a finite numeric value.",
				);
			settings.impute_value = value;
		}
		if (/\.csv$/i.test(datasetSource) || /\.parquet$/i.test(datasetSource)) {
			settings.feature_columns = datasetFeatureColumns
				.split(",")
				.map((name) => name.trim())
				.filter(Boolean);
			settings.target_column = datasetTarget.trim();
		}
		if (/\.npz$/i.test(datasetSource)) {
			settings.feature_array = datasetFeatureArray.trim();
			settings.label_array = datasetLabelArray.trim();
		}
		try {
			settings.label_mapping = JSON.parse(datasetLabelMapping);
		} catch {
			throw new Error("Class label mapping must be valid JSON.");
		}
		return settings;
	};
	const saveDatasetConfiguration = () => {
		const name = datasetConfigName.trim();
		if (!name || !datasetSource || !datasetPreview) {
			setError(
				"Inspect a dataset and enter a name before saving its configuration.",
			);
			return;
		}
		try {
			const configuration = {
				name,
				source: datasetSource,
				labels: datasetLabels,
				settings: datasetSettings(),
			};
			const next = [
				...savedDatasetConfigurations.filter((item) => item.name !== name),
				configuration,
			].sort((left, right) => left.name.localeCompare(right.name));
			setSavedDatasetConfigurations(next);
			setNotice(`Saved dataset configuration “${name}” on this device.`);
			setError("");
		} catch (cause) {
			setError(String(cause));
		}
	};
	const loadDatasetConfiguration = async (name: string) => {
		const configuration = savedDatasetConfigurations.find(
			(item) => item.name === name,
		);
		if (!configuration) return;
		const settings = configuration.settings;
		const preprocessing = settings.preprocessing as
			| { kind?: string }
			| undefined;
		setDatasetSource(configuration.source);
		setDatasetLabels(configuration.labels);
		setDatasetConfigName(configuration.name);
		setDatasetFeatureColumns(
			Array.isArray(settings.feature_columns)
				? settings.feature_columns.join(", ")
				: "",
		);
		setDatasetTarget(
			typeof settings.target_column === "string" ? settings.target_column : "",
		);
		setDatasetFeatureArray(
			typeof settings.feature_array === "string" ? settings.feature_array : "",
		);
		setDatasetLabelArray(
			typeof settings.label_array === "string" ? settings.label_array : "",
		);
		setDatasetLabelMapping(JSON.stringify(settings.label_mapping ?? {}));
		setTypedContractJson(
			settings.typed_contract
				? JSON.stringify(settings.typed_contract, null, 2)
				: "",
		);
		setImageManifest(settings.image_manifest === true);
		setImageManifestRoot(
			typeof settings.image_root === "string" ? settings.image_root : "",
		);
		setStreamingEnabled(settings.streaming === true);
		setStreamBatchSize(String(settings.batch_size ?? 256));
		setStreamMemoryBudgetMiB(
			String(
				Math.ceil(
					Number(settings.memory_budget_bytes ?? 64 * 1024 * 1024) /
						(1024 * 1024),
				),
			),
		);
		setCalibrationSampleLimit(String(settings.calibration_sample_limit ?? 64));
		setCalibrationSampleSeed(
			String(settings.calibration_seed ?? settings.seed ?? 42),
		);
		if (settings.image_preprocessing)
			setImagePreprocessingJson(
				JSON.stringify(settings.image_preprocessing, null, 2),
			);
		setDatasetPreprocessing(
			typeof preprocessing?.kind === "string" ? preprocessing.kind : "none",
		);
		setDatasetMissingPolicy(
			typeof settings.missing_value_policy === "string"
				? settings.missing_value_policy
				: "reject",
		);
		setDatasetImputeValue(String(settings.impute_value ?? "0"));
		setDatasetSeed(String(settings.seed ?? 42));
		setDatasetValidationFraction(String(settings.validation_fraction ?? 0.2));
		setDatasetBusy(true);
		setDatasetPreview(null);
		setError("");
		try {
			const inspectSettings = /\.npz$/i.test(configuration.source)
				? {
						feature_array: settings.feature_array ?? "",
						label_array: settings.label_array ?? "",
					}
				: settings.image_manifest === true
					? {
							image_manifest: true,
							...(typeof settings.image_root === "string"
								? { image_root: settings.image_root }
								: {}),
						}
					: {};
			const preview = await invoke<Record<string, unknown>>("inspect_dataset", {
				sourcePath: configuration.source,
				labelsPath: configuration.labels || null,
				settings: inspectSettings,
			});
			setDatasetPreview(preview);
			setNotice(`Loaded saved dataset configuration “${name}”.`);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setDatasetBusy(false);
		}
	};
	const importDataset = async () => {
		const source = await choosePath({
			multiple: false,
			title: "Choose classification dataset",
			filters: [
				{
					name: "Supported datasets",
					extensions: ["csv", "parquet", "npy", "npz"],
				},
			],
		});
		if (!source) return;
		setDatasetSource(source);
		setDatasetPreview(null);
		setError("");
		setDatasetBusy(true);
		try {
			let labelsPath = datasetLabels;
			if (/\.npy$/i.test(source) && !labelsPath) {
				labelsPath = await choosePath({
					multiple: false,
					title: "Choose the matching NPY labels array",
					filters: [{ name: "NumPy array", extensions: ["npy"] }],
				});
				if (!labelsPath)
					throw new Error(
						"An explicit labels NPY file is required for feature NPY input.",
					);
				setDatasetLabels(labelsPath);
			}
			const settings = /\.npz$/i.test(source)
				? { feature_array: datasetFeatureArray, label_array: datasetLabelArray }
				: /\.csv$/i.test(source) && imageManifest
					? {
							image_manifest: true,
							...(imageManifestRoot ? { image_root: imageManifestRoot } : {}),
						}
					: {};
			const result = await invoke<Record<string, unknown>>("inspect_dataset", {
				sourcePath: source,
				labelsPath: labelsPath || null,
				settings,
			});
			setDatasetPreview(result);
			if (/\.csv$/i.test(source) || /\.parquet$/i.test(source))
				setDatasetFeatureColumns("");
			setNotice(
				`Dataset schema read from ${String(result.format)} (${String(result.row_count)} rows).`,
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setDatasetBusy(false);
		}
	};
	const importImageFolder = async () => {
		const source = await choosePath({
			directory: true,
			multiple: false,
			title: "Choose image-folder dataset",
		});
		if (!source) return;
		setDatasetSource(source);
		setImageManifest(false);
		setDatasetPreview(null);
		setDatasetBusy(true);
		setError("");
		try {
			const result = await invoke<Record<string, unknown>>("inspect_dataset", {
				sourcePath: source,
				labelsPath: null,
				settings: {},
			});
			setDatasetPreview(result);
			setNotice(
				`Image dataset inspected: ${String(result.row_count)} files across ${Array.isArray(result.classes) ? result.classes.length : 0} classes.`,
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setDatasetBusy(false);
		}
	};
	const inspectSelectedDataset = async () => {
		if (!datasetSource) return;
		setDatasetBusy(true);
		setError("");
		try {
			const settings = /\.npz$/i.test(datasetSource)
				? { feature_array: datasetFeatureArray, label_array: datasetLabelArray }
				: /\.csv$/i.test(datasetSource) && imageManifest
					? {
							image_manifest: true,
							...(imageManifestRoot ? { image_root: imageManifestRoot } : {}),
						}
					: {};
			const result = await invoke<Record<string, unknown>>("inspect_dataset", {
				sourcePath: datasetSource,
				labelsPath: datasetLabels || null,
				settings,
			});
			setDatasetPreview(result);
			setNotice(
				`Dataset schema read from ${String(result.format)} (${String(result.row_count)} rows).`,
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setDatasetBusy(false);
		}
	};
	const prepareCustomDataset = async () => {
		if (!datasetSource || !request.model || !request.output) {
			setError(
				"Select a dataset, ONNX model, and experiment output folder first.",
			);
			return;
		}
		setDatasetBusy(true);
		setPreparingDataset(true);
		setError("");
		setNotice("");
		try {
			const prepared = await invoke<{
				prepared_directory: string;
				sample_count: number;
				calibration_count: number;
				evaluation_count: number;
				input_shape?: number[];
			}>("prepare_dataset", {
				sourcePath: datasetSource,
				modelPath: request.model,
				labelsPath: datasetLabels || null,
				outputPath: request.output,
				settings: datasetSettings(),
			});
			const root = prepared.prepared_directory;
			setRequest((current) => ({
				...current,
				dataset: root,
				calibration: `${root}\\calibration-contract.json`,
				validation: `${root}\\validation-manifest.json`,
				preprocess: `${root}\\input-contract.json`,
			}));
			setNotice(
				`Prepared ${prepared.sample_count} samples: ${prepared.calibration_count} calibration, ${prepared.evaluation_count} held-out${prepared.input_shape ? ` · model input [${prepared.input_shape.join(", ")}]` : ""}. Input paths and split evidence are ready for Autopilot.`,
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setDatasetBusy(false);
			setPreparingDataset(false);
		}
	};
	const cancelDatasetPreparation = async () => {
		try {
			await invoke("cancel_dataset_preparation");
			setNotice("Dataset preparation cancellation requested.");
		} catch (cause) {
			setError(String(cause));
		}
	};
	const run = async () => {
		let optimizerCompleted = false;
		setError("");
		setNotice("");
		setRunning(true);
		setProgress(null);
		setProgressEvents([]);
		setActiveReport(null);
		try {
			const result = await invoke<Record<string, unknown>>("run_optimization", {
				request,
			});
			optimizerCompleted = true;
			const terminalProgress = {
				status: "completed",
				elapsed_ms: progress?.elapsed_ms ?? 0,
				experiment_id:
					typeof result.experiment_id === "string"
						? result.experiment_id
						: progress?.experiment_id,
			};
			setProgress(terminalProgress);
			setProgressEvents((current) => [...current, terminalProgress].slice(-12));
			setActiveReport(result);
			setReportExperimentId(String(result.experiment_id ?? ""));
			setExportResult(null);
			setWorkspace(request.output);
			setNotice(
				"Experiment finished. Measurements below came from the QuantForge workers.",
			);
			try {
				setExperiments(
					await invoke<Experiment[]>("list_experiments", {
						outputDir: request.output,
					}),
				);
			} catch (cause) {
				setError(
					`Experiment completed, but history could not be refreshed: ${String(cause)}`,
				);
			}
			setView("Reports");
		} catch (cause) {
			const message = String(cause);
			if (/cancel(?:led|ed)/i.test(message)) {
				setNotice(
					"Experiment cancelled. Completed evidence has been preserved.",
				);
			} else {
				setNotice("");
			}
			if (!optimizerCompleted) {
				const lastProgress = progressEvents.at(-1) ?? progress;
				const terminal = {
					status: /cancel(?:led|ed)/i.test(message) ? "cancelled" : "failed",
					elapsed_ms: lastProgress?.elapsed_ms ?? 0,
					experiment_id: lastProgress?.experiment_id,
					candidate_id: lastProgress?.candidate_id,
					candidate_stage: lastProgress?.candidate_stage,
				};
				setProgress(terminal);
				setProgressEvents((events) => [...events, terminal].slice(-12));
			}
			setError(message);
		} finally {
			setRunning(false);
			void refresh(false);
		}
	};
	const cancel = async () => {
		try {
			await invoke("cancel_optimization");
		} catch (cause) {
			setError(String(cause));
		}
	};
	const loadComparison = async (id: string) => {
		if (!workspace || !id) return;
		setComparisonExperimentId(id);
		setComparison(null);
		setBusy(true);
		setError("");
		try {
			setComparison(
				await invoke("compare_experiment", {
					outputDir: workspace,
					experimentId: id,
				}),
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setBusy(false);
		}
	};
	const loadReport = async (id: string) => {
		if (!workspace || !id) return;
		setReportExperimentId(id);
		setBusy(true);
		setError("");
		try {
			const report = await invoke<Record<string, unknown>>("read_report", {
				outputDir: workspace,
				experimentId: id,
			});
			setActiveReport(report);
			setExportResult(null);
			const profiles = report.operator_profiles as
				| OperatorProfile[]
				| undefined;
			setOperatorProfiles(profiles ?? []);
			setOperatorProfile(profiles?.at(-1) ?? null);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setBusy(false);
		}
	};
	const exportReport = async () => {
		if (!activeReport) return;
		const path = await save({
			title: "Export reproducibility report",
			defaultPath: "quantforge-report.json",
			filters: [{ name: "JSON report", extensions: ["json"] }],
		});
		if (!path) return;
		try {
			await invoke("export_report", {
				outputDir: workspace,
				experimentId: String(activeReport.experiment_id),
				destination: path,
			});
			setNotice(`Report exported to ${path}`);
		} catch (cause) {
			setError(String(cause));
		}
	};
	const exportModel = async () => {
		if (!activeReport?.experiment_id || !workspace) return;
		const path = await save({
			title: "Export selected ONNX model",
			defaultPath: "quantforge-model.onnx",
			filters: [{ name: "ONNX model", extensions: ["onnx"] }],
		});
		if (!path) return;
		let sourceModel: string | undefined;
		const selectedId = (
			activeReport.comparison as
				| { selected_candidate_id?: string | null }
				| undefined
		)?.selected_candidate_id;
		const selectedCandidate = (
			activeReport.candidates as Candidate[] | undefined
		)?.find((candidate) => candidate.candidate_id === selectedId);
		const baseline = activeReport.baseline as
			| { model_sha256?: string; external_tensor_data?: unknown[] }
			| undefined;
		if (
			selectedCandidate?.artifact_sha256 === baseline?.model_sha256 &&
			(baseline?.external_tensor_data?.length ?? 0) > 0
		) {
			sourceModel = request.model || selectedModel;
			if (!sourceModel) {
				sourceModel = await choosePath({
					multiple: false,
					title: "Locate the original ONNX model and its external tensor files",
					filters: [{ name: "ONNX model", extensions: ["onnx"] }],
				});
				if (!sourceModel) return;
			}
		}
		try {
			setError("");
			setExportBusy(true);
			setExportResult(null);
			const result = await invoke<{
				path: string;
				sha256: string;
				artifact_bytes: number;
				external_tensor_files: number;
			}>("export_model", {
				outputDir: workspace,
				experimentId: String(activeReport.experiment_id),
				destination: path,
				sourceModel: sourceModel || null,
			});
			setExportResult(result);
			setNotice(
				`Selected model exported to ${result.path} · ${result.artifact_bytes} bytes · SHA-256 ${result.sha256}`,
			);
		} catch (cause) {
			setError(String(cause));
		} finally {
			setExportBusy(false);
		}
	};
	const datasetSetup = (
		<div className="dataset-setup">
			<div className="panel-title">
				<div>
					<h3>Custom classification dataset</h3>
					<p>
						Supported here: CSV, Parquet, NPY, NPZ, JPEG/PNG folders, and image
						manifests. Other dataset families are not offered by this workflow.
					</p>
				</div>
				<Database size={16} />
			</div>
			<div className="two-fields">
				<label className="field">
					<span>Configuration name</span>
					<input
						value={datasetConfigName}
						onChange={(event) => setDatasetConfigName(event.target.value)}
						placeholder="My image classifier"
					/>
				</label>
				<label className="field">
					<span>Saved configurations</span>
					<select
						aria-label="Saved dataset configuration"
						value=""
						onChange={(event) =>
							void loadDatasetConfiguration(event.target.value)
						}
					>
						<option value="">Load saved mapping</option>
						{savedDatasetConfigurations.map((item) => (
							<option key={item.name} value={item.name}>
								{item.name}
							</option>
						))}
					</select>
				</label>
			</div>
			<button
				type="button"
				className="pill secondary"
				disabled={!datasetPreview || !datasetConfigName.trim()}
				onClick={saveDatasetConfiguration}
			>
				Save dataset configuration
			</button>
			<div className="form-actions">
				<PathField
					label="Dataset file or image manifest"
					value={datasetSource}
					onBrowse={() => void importDataset()}
				/>
				<button
					type="button"
					className="pill secondary"
					onClick={() => void importImageFolder()}
				>
					Choose image folder
				</button>
			</div>
			<div className="form-actions">
				<button
					type="button"
					className="pill secondary"
					disabled={!datasetSource || datasetBusy}
					onClick={() => void inspectSelectedDataset()}
				>
					{datasetBusy ? (
						<LoaderCircle className="spin" size={14} />
					) : (
						<Search size={14} />
					)}{" "}
					Inspect dataset
				</button>
			</div>
			{datasetPreview && (
				<div className="dataset-preview" role="status">
					<b>
						{String(datasetPreview.format).toUpperCase()} ·{" "}
						{String(datasetPreview.row_count)} rows
					</b>
					<span>
						{(Array.isArray(datasetPreview.columns)
							? (datasetPreview.columns as { name: string; dtype?: string }[])
							: []
						)
							.map((column) => `${column.name} (${column.dtype ?? "array"})`)
							.join(" · ")}
					</span>
					{typeof datasetPreview.class_counts === "object" &&
						datasetPreview.class_counts !== null && (
							<span>
								Classes:{" "}
								{Object.entries(
									datasetPreview.class_counts as Record<string, number>,
								)
									.map(([name, count]) => `${name} ${count}`)
									.join(" · ")}
							</span>
						)}
				</div>
			)}
			{((/\.csv$/i.test(datasetSource) && !imageManifest) ||
				/\.parquet$/i.test(datasetSource)) && (
				<>
					<label className="field">
						<span>Ordered feature columns</span>
						<input
							value={datasetFeatureColumns}
							onChange={(event) => setDatasetFeatureColumns(event.target.value)}
							placeholder="feature_a, feature_b, feature_c"
						/>
					</label>
					<label className="field">
						<span>Target column</span>
						<input
							value={datasetTarget}
							onChange={(event) => setDatasetTarget(event.target.value)}
							placeholder="label"
						/>
					</label>
				</>
			)}
			{/\.npy$/i.test(datasetSource) && (
				<PathField
					label="Labels NPY"
					value={datasetLabels}
					onBrowse={async () =>
						setDatasetLabels(
							await choosePath({
								multiple: false,
								filters: [{ name: "NumPy labels", extensions: ["npy"] }],
							}),
						)
					}
				/>
			)}
			{/\.npz$/i.test(datasetSource) && (
				<div className="two-fields">
					<label className="field">
						<span>Feature array key</span>
						<input
							value={datasetFeatureArray}
							onChange={(event) => setDatasetFeatureArray(event.target.value)}
						/>
					</label>
					<label className="field">
						<span>Label array key</span>
						<input
							value={datasetLabelArray}
							onChange={(event) => setDatasetLabelArray(event.target.value)}
						/>
					</label>
				</div>
			)}
			{datasetPreview && (
				<>
					{datasetPreview.format === "csv" && (
						<label className="field">
							<span>
								<input
									type="checkbox"
									checked={imageManifest}
									onChange={(event) => {
										setImageManifest(event.target.checked);
										if (event.target.checked) setStreamingEnabled(false);
									}}
								/>{" "}
								CSV is an image path and label manifest
							</span>
						</label>
					)}
					{(datasetPreview.format === "csv" ||
						datasetPreview.format === "parquet" ||
						datasetPreview.format === "npy" ||
						datasetPreview.format === "npz" ||
						datasetPreview.format === "image_folder" ||
						datasetPreview.format === "image_manifest") && (
						<>
							<label className="field">
								<span>
									<input
										type="checkbox"
										checked={streamingEnabled}
										onChange={(event) =>
											setStreamingEnabled(event.target.checked)
										}
									/>{" "}
									Stream dataset in bounded batches
								</span>
							</label>
							{streamingEnabled && (
								<>
									<div className="two-fields">
										<label className="field">
											<span>Streaming batch size</span>
											<input
												type="number"
												min="1"
												max="1024"
												value={streamBatchSize}
												onChange={(event) =>
													setStreamBatchSize(event.target.value)
												}
											/>
										</label>
										<label className="field">
											<span>Memory budget (MiB)</span>
											<input
												type="number"
												min="1"
												max="64"
												value={streamMemoryBudgetMiB}
												onChange={(event) =>
													setStreamMemoryBudgetMiB(event.target.value)
												}
											/>
										</label>
									</div>
									<div className="two-fields">
										<label className="field">
											<span>Calibration sample limit</span>
											<input
												type="number"
												min="1"
												max="10000"
												value={calibrationSampleLimit}
												onChange={(event) =>
													setCalibrationSampleLimit(event.target.value)
												}
											/>
										</label>
										<label className="field">
											<span>Calibration sampling seed</span>
											<input
												type="number"
												min="0"
												max="4294967295"
												value={calibrationSampleSeed}
												onChange={(event) =>
													setCalibrationSampleSeed(event.target.value)
												}
											/>
										</label>
									</div>
									<small role="note">
										Float32 streams use bounded reservoir sampling for static
										INT8 calibration. Other input dtypes remain inference-only
										for the current static quantizer.
									</small>
								</>
							)}
						</>
					)}
					{imageManifest && (
						<PathField
							label="Image manifest image root (optional)"
							value={imageManifestRoot}
							onBrowse={async () =>
								setImageManifestRoot(
									await choosePath({
										directory: true,
										multiple: false,
										title: "Choose image manifest root",
									}),
								)
							}
						/>
					)}{" "}
					{(datasetPreview.format === "image_folder" ||
						datasetPreview.format === "image_manifest" ||
						imageManifest) && (
						<label className="field">
							<span>Image preprocessing · JSON</span>
							<textarea
								rows={5}
								value={imagePreprocessingJson}
								onChange={(event) =>
									setImagePreprocessingJson(event.target.value)
								}
								aria-label="Image preprocessing configuration"
							/>
						</label>
					)}
					<label className="field">
						<span>Typed named-tensor contract · JSON (optional)</span>
						<textarea
							rows={10}
							value={typedContractJson}
							onChange={(event) => setTypedContractJson(event.target.value)}
							placeholder={
								'{"schema_version":2,"inputs":[{"name":"features","element_type":"float32","shape":["batch",3],"layout":"nc","source":"f0,f1,f2"}],"outputs":[{"name":"scores","element_type":"float32","shape":["batch",2],"layout":"nc"}],"output_adapter":{"kind":"scores","tensor":"scores","class_dimension":1,"labels":["no","yes"],"logits":true,"top_k":1}}'
							}
							aria-label="Typed tensor mapping contract JSON"
						/>
					</label>
					{typedContractJson.trim() && (
						<small>
							Map each ONNX input source to dataset fields. Named input/output
							metadata and shape/dtype compatibility are validated during
							preparation.
						</small>
					)}
					<label className="field">
						<span>String class mapping · JSON</span>
						<input
							value={datasetLabelMapping}
							onChange={(event) => setDatasetLabelMapping(event.target.value)}
							aria-label="String class label mapping JSON"
						/>
					</label>
					<label className="field">
						<span>Preprocessing</span>
						<select
							value={datasetPreprocessing}
							onChange={(event) => setDatasetPreprocessing(event.target.value)}
						>
							<option value="none">None</option>
							<option value="standardize">
								Standardize using calibration partition
							</option>
							<option value="min_max">
								Min-max using calibration partition
							</option>
						</select>
					</label>
					<div className="two-fields">
						<label className="field">
							<span>Missing feature values</span>
							<select
								value={datasetMissingPolicy}
								onChange={(event) =>
									setDatasetMissingPolicy(event.target.value)
								}
							>
								<option value="reject">Reject missing values</option>
								<option value="impute">Impute with a constant</option>
							</select>
						</label>
						{datasetMissingPolicy === "impute" && (
							<label className="field">
								<span>Imputation constant</span>
								<input
									type="number"
									value={datasetImputeValue}
									onChange={(event) =>
										setDatasetImputeValue(event.target.value)
									}
								/>
							</label>
						)}
					</div>
					<button
						type="button"
						className="pill secondary"
						disabled={
							datasetBusy ||
							!datasetSource ||
							!request.model ||
							!request.output ||
							(/\.csv$|\.parquet$/i.test(datasetSource) &&
								!imageManifest &&
								(!datasetTarget.trim() || !datasetFeatureColumns.trim()))
						}
						onClick={() => void prepareCustomDataset()}
					>
						{datasetBusy ? (
							<LoaderCircle className="spin" size={14} />
						) : (
							<Check size={14} />
						)}{" "}
						Prepare split for Autopilot
					</button>
					{preparingDataset && (
						<button
							type="button"
							className="pill secondary"
							onClick={() => void cancelDatasetPreparation()}
						>
							Cancel dataset preparation
						</button>
					)}
					<div className="two-fields">
						<label className="field">
							<span>Split seed</span>
							<input
								type="number"
								min="0"
								max="4294967295"
								step="1"
								value={datasetSeed}
								onChange={(event) => setDatasetSeed(event.target.value)}
							/>
						</label>
						<label className="field">
							<span>Held-out fraction</span>
							<input
								type="number"
								min="0.05"
								max="0.5"
								step="0.05"
								value={datasetValidationFraction}
								onChange={(event) =>
									setDatasetValidationFraction(event.target.value)
								}
							/>
						</label>
					</div>
					<small>
						Calibration and held-out membership is deterministic; sample hashes
						are checked for overlap.
					</small>
				</>
			)}
		</div>
	);
	const filteredExperiments = useMemo(
		() =>
			experiments.filter((row) =>
				row.id.toLowerCase().includes(search.toLowerCase()),
			),
		[experiments, search],
	);
	const updateRequest = (
		key: keyof OptimizationRequest,
		value: string | number | boolean,
	) => {
		setRequest((current) => ({ ...current, [key]: value }));
		if (key === "model" && typeof value === "string") {
			setSelectedModel(value);
			if (value)
				setRecentModels((current) =>
					[value, ...current.filter((item) => item !== value)].slice(0, 5),
				);
		}
	};

	return (
		<div className="app-shell">
			<aside className="sidebar">
				<div className="brand">
					<div className="brand-mark">
						<Activity size={18} strokeWidth={2.4} />
					</div>
					<div>
						<strong>QUANTFORGE</strong>
						<span>CPU OPTIMIZATION</span>
					</div>
				</div>
				<div className="nav-label">WORKSPACE</div>
				<nav aria-label="Main navigation">
					{navigation.map(({ name, icon: Icon, caption }) => (
						<button
							type="button"
							key={name}
							className={`nav-item ${view === name ? "active" : ""}`}
							onClick={() => setView(name)}
							title={name}
							aria-current={view === name ? "page" : undefined}
						>
							<Icon size={17} />
							<span>{name}</span>
							<small>{caption}</small>
							{view === name && <span className="nav-indicator" />}
						</button>
					))}
				</nav>
				<div className="sidebar-spacer" />
				<button
					type="button"
					className="workspace-picker"
					onClick={() => void pickWorkspace()}
					title={workspace || "Choose experiment store folder"}
				>
					<Database size={16} />
					<span>
						<b>EXPERIMENT STORE</b>
						<small>
							{workspace ? workspace.split(/[\\/]/).at(-1) : "Choose a folder"}
						</small>
					</span>
					<ChevronDown size={14} />
				</button>
				<div className="sidebar-footer">
					<span className="online-dot" /> OFFLINE · LOCAL ONLY{" "}
					<span className="version">0.1.0</span>
				</div>
			</aside>

			<main className="main-area">
				<header className="topbar">
					<div className="breadcrumb">
						<span>QUANTFORGE</span>
						<ArrowRight size={12} />
						<b>{view.toUpperCase()}</b>
					</div>
					<div className="top-actions">
						<span className="runtime">
							<span className="online-dot" /> CPUExecutionProvider
							<span className="runtime-divider" /> OFFLINE
						</span>
						<button
							type="button"
							className="icon-button"
							aria-label="Refresh workspace"
							onClick={() => void refresh()}
						>
							<RefreshCw size={16} />
						</button>
					</div>
				</header>
				<div className="content">
					{error && (
						<div role="alert" className="alert error">
							<CircleAlert size={17} />
							<span>{error}</span>
							<button
								type="button"
								onClick={() => setError("")}
								aria-label="Dismiss error"
							>
								<X size={15} />
							</button>
						</div>
					)}
					{notice && (
						<div role="status" className="alert success">
							<Check size={16} />
							<span>{notice}</span>
							<button
								type="button"
								onClick={() => setNotice("")}
								aria-label="Dismiss message"
							>
								<X size={15} />
							</button>
						</div>
					)}
					{view === "Overview" && (
						<Overview
							hardware={hardware}
							experiments={filteredExperiments}
							search={search}
							setSearch={setSearch}
							recentModels={recentModels}
							onNavigate={setView}
							onOpenModel={(path) => {
								rememberModel(path);
								setView("Models");
							}}
							onOpenExperiment={(id) => {
								void loadReport(id);
								setView("Reports");
							}}
							onViewHistory={() => setView("History")}
							onChooseWorkspace={() => void pickWorkspace()}
						/>
					)}
					{view === "Models" && (
						<section>
							<PageHeading
								eyebrow="MODEL LIBRARY"
								title="Models"
								detail="Inspect model inputs and explore the real ONNX computation graph."
							/>
							<div className="panel model-import">
								<div className="import-icon">
									<FileBox size={24} />
								</div>
								<div className="import-copy">
									<h3>
										{selectedModel
											? selectedModel.split(/[\\/]/).at(-1)
											: "Import an ONNX model"}
									</h3>
									<p title={selectedModel || undefined}>
										{selectedModel ||
											"Select a local .onnx file. Model contents stay on this machine."}
									</p>
								</div>
								<button
									type="button"
									className="pill secondary"
									onClick={async () => {
										const path = await choosePath({
											multiple: false,
											title: "Import ONNX model",
											filters: [{ name: "ONNX model", extensions: ["onnx"] }],
										});
										if (path) {
											rememberModel(path);
										}
									}}
								>
									<FilePlus2 size={15} /> Browse
								</button>
								<button
									type="button"
									className="pill secondary"
									disabled={!selectedModel || busy || graphBusy}
									onClick={() => void inspect()}
								>
									{busy ? (
										<LoaderCircle className="spin" size={15} />
									) : (
										<ShieldCheck size={15} />
									)}{" "}
									Validate model
								</button>
								<button
									type="button"
									className="pill secondary"
									disabled={!selectedModel || busy || graphBusy}
									onClick={() => void runTypedInference()}
								>
									<Play size={15} /> Typed inference
								</button>
								<button
									type="button"
									className="pill primary"
									disabled={!selectedModel || graphBusy}
									onClick={() => void inspectGraph()}
								>
									{graphBusy ? (
										<LoaderCircle className="spin" size={15} />
									) : (
										<Radar size={15} />
									)}{" "}
									Explore graph
								</button>
							</div>
							{modelInspection && (
								<ModelInspectionPanel
									inspection={modelInspection}
									graph={modelGraph}
								/>
							)}
							{typedInference && (
								<JsonPanel
									title="Typed inference outputs"
									value={typedInference}
								/>
							)}
							<button
								type="button"
								className="pill secondary"
								disabled={!selectedModel || busy || graphBusy}
								onClick={() => void runTypedProfile()}
							>
								<Radar size={15} /> Profile operators
							</button>
							{modelGraph && (
								<div className="model-graph-context" role="status">
									<span>
										<b>{modelGraph.node_count.toLocaleString()}</b> operators
									</span>
									<span>
										<b>{modelGraph.edge_count.toLocaleString()}</b> tensor edges
									</span>
									<span className="mono">
										SHA-256 {modelGraph.model_sha256}
									</span>
								</div>
							)}
							{modelGraph && (
								<GraphExplorer
									graph={modelGraph}
									profile={operatorProfile}
									profiles={operatorProfiles}
								/>
							)}
						</section>
					)}
					{view === "Autopilot" && (
						<section>
							<PageHeading
								eyebrow="DETERMINISTIC SEARCH"
								title="Autopilot"
								detail="Run the production optimizer against a held-out dataset and a separate calibration contract."
							/>
							<div className="autopilot-layout">
								<div className="panel form-panel">
									<div className="panel-title">
										<div>
											<h3>Experiment inputs</h3>
											<p>
												All paths are passed as separate arguments to the local
												CLI.
											</p>
										</div>
										<Settings2 size={17} />
									</div>
									{datasetSetup}
									<label className="autopilot-toggle">
										<input
											type="checkbox"
											checked={request.autopilot}
											onChange={(event) =>
												updateRequest("autopilot", event.target.checked)
											}
										/>
										<span>
											<b>Deterministic Autopilot search</b>
											<small>
												Explore the configured candidate and CPU runtime grid.
											</small>
										</span>
									</label>
									<PathField
										label="ONNX model"
										value={request.model}
										onBrowse={async () =>
											updateRequest(
												"model",
												await choosePath({
													multiple: false,
													filters: [
														{ name: "ONNX model", extensions: ["onnx"] },
													],
												}),
											)
										}
									/>
									<PathField
										label="Dataset root or CSV"
										value={request.dataset}
										onBrowse={async () =>
											updateRequest(
												"dataset",
												await choosePath({
													directory: true,
													multiple: false,
													title: "Choose dataset folder",
												}),
											)
										}
									/>
									<button
										type="button"
										className="csv-picker"
										onClick={async () => {
											const path = await choosePath({
												multiple: false,
												title: "Choose validation CSV",
												filters: [{ name: "CSV dataset", extensions: ["csv"] }],
											});
											if (path) updateRequest("dataset", path);
										}}
									>
										Choose a pinned-adapter CSV instead
									</button>
									<div className="two-fields">
										<PathField
											label="Calibration contract"
											value={request.calibration}
											onBrowse={async () =>
												updateRequest(
													"calibration",
													await choosePath({
														multiple: false,
														filters: [
															{ name: "JSON contract", extensions: ["json"] },
														],
													}),
												)
											}
										/>
										<PathField
											label="Held-out manifest"
											value={request.validation}
											onBrowse={async () =>
												updateRequest(
													"validation",
													await choosePath({
														multiple: false,
														title: "Choose held-out manifest",
														filters: [
															{ name: "JSON manifest", extensions: ["json"] },
														],
													}),
												)
											}
										/>
									</div>
									<PathField
										label="Input / preprocessing contract"
										value={request.preprocess}
										onBrowse={async () =>
											updateRequest(
												"preprocess",
												await choosePath({
													multiple: false,
													filters: [
														{ name: "JSON contract", extensions: ["json"] },
													],
												}),
											)
										}
									/>
									<PathField
										label="Experiment output folder"
										value={request.output}
										onBrowse={async () =>
											updateRequest(
												"output",
												await choosePath({
													directory: true,
													multiple: false,
													title: "Choose experiment output folder",
												}),
											)
										}
									/>
									<div className="two-fields">
										<label className="field">
											<span>Candidate families</span>
											<input
												value={request.candidates}
												onChange={(e) =>
													updateRequest("candidates", e.target.value)
												}
											/>
										</label>
										<label className="field">
											<span>Candidate budget</span>
											<input
												type="number"
												min={1}
												max={40}
												value={request.max_candidates}
												onChange={(e) =>
													updateRequest(
														"max_candidates",
														Number(e.target.value),
													)
												}
											/>
										</label>
									</div>
									<div className="two-fields">
										<label className="field">
											<span>Maximum accuracy loss</span>
											<input
												value={request.max_accuracy_loss}
												onChange={(e) =>
													updateRequest("max_accuracy_loss", e.target.value)
												}
											/>
										</label>
										<label className="field">
											<span>Maximum artifact size</span>
											<input
												value={request.max_size}
												onChange={(e) =>
													updateRequest("max_size", e.target.value)
												}
											/>
										</label>
									</div>
									<div className="two-fields">
										<label className="field">
											<span>Experiment time budget</span>
											<input
												value={request.time_budget}
												onChange={(e) =>
													updateRequest("time_budget", e.target.value)
												}
											/>
										</label>
										<label className="field">
											<span>Candidate timeout</span>
											<input
												value={request.candidate_timeout}
												onChange={(e) =>
													updateRequest("candidate_timeout", e.target.value)
												}
											/>
										</label>
									</div>
									<div className="two-fields">
										<label className="field">
											<span>CPU thread counts (optional)</span>
											<input
												value={request.thread_counts}
												onChange={(e) =>
													updateRequest("thread_counts", e.target.value)
												}
												placeholder="1,2,4"
											/>
										</label>
										<label className="field">
											<span>Graph optimization levels (optional)</span>
											<input
												value={request.graph_optimization_levels}
												onChange={(e) =>
													updateRequest(
														"graph_optimization_levels",
														e.target.value,
													)
												}
												placeholder="disable,basic,extended,all"
											/>
										</label>
									</div>
									<div className="form-footnote">
										<ShieldCheck size={14} /> Absolute percentage-point
										tolerance · measured median latency objective
									</div>
									<div className="form-actions">
										<button
											type="button"
											className="pill primary large"
											disabled={
												running ||
												!request.model ||
												!request.dataset ||
												!request.calibration ||
												!request.validation ||
												!request.preprocess ||
												!request.output
											}
											onClick={() => void run()}
										>
											{running ? (
												<>
													<LoaderCircle className="spin" size={16} /> Running
													experiment
												</>
											) : (
												<>
													<Play size={15} fill="currentColor" /> Start{" "}
													{request.autopilot ? "Autopilot" : "optimization"}
												</>
											)}
										</button>
										{running && (
											<button
												type="button"
												className="pill danger"
												onClick={() => void cancel()}
											>
												<Square size={13} fill="currentColor" /> Cancel
											</button>
										)}
									</div>
									{(running || progress) && (
										<div className="progress-copy" role="status">
											{progress ? (
												<>
													<span>
														Optimizer {progress.status}
														{progress.stage ? ` · ${progress.stage}` : ""} ·
														elapsed {fmtElapsed(progress.elapsed_ms)}
														{progress.experiment_id
															? ` · experiment ${progress.experiment_id}`
															: ""}
														{progress.candidate_id
															? ` · ${progress.candidate_id}${progress.candidate_stage ? `: ${progress.candidate_stage}` : ""}`
															: ""}
													</span>
													{progress.records_processed != null && (
														<span>
															{progress.records_processed.toLocaleString()}
															{progress.total_records != null
																? ` / ${progress.total_records.toLocaleString()} records${progress.percentage != null ? ` · ${progress.percentage.toFixed(1)}%` : ""}`
																: " records"}
															{progress.throughput_records_per_second != null
																? ` · ${Math.round(progress.throughput_records_per_second).toLocaleString()} rows/s`
																: ""}
															{progress.active_batch_size != null
																? ` · batch ${progress.active_batch_size}`
																: ""}
															{progress.memory_bytes != null
																? ` · worker ${fmtBytes(progress.memory_bytes)}`
																: ""}
														</span>
													)}
												</>
											) : (
												"Preparing local optimizer…"
											)}
										</div>
									)}
								</div>
								<AutopilotTimeline
									running={running}
									progress={progress}
									events={progressEvents}
									candidateFamilies={request.candidates}
								/>
							</div>
							{activeReport &&
								Array.isArray(activeReport.candidates) &&
								activeReport.candidates.length > 0 && (
									<section
										className="autopilot-results"
										aria-labelledby="autopilot-results-heading"
									>
										<div className="autopilot-results-heading">
											<span className="eyebrow">
												PERSISTED CANDIDATE EVIDENCE
											</span>
											<h2 id="autopilot-results-heading">
												Experiment {String(activeReport.experiment_id ?? "")}
											</h2>
											<p>
												Select a candidate to inspect its validation status,
												measured metrics, constraints, and runtime
												configuration.
											</p>
										</div>
										<ComparisonTable
											comparison={{
												comparison: activeReport.comparison as
													| { selected_candidate_id?: string | null }
													| undefined,
												candidates: activeReport.candidates as Candidate[],
											}}
										/>
									</section>
								)}
						</section>
					)}
					{view === "Benchmarks" && (
						<section>
							<PageHeading
								eyebrow="MEASUREMENTS"
								title="Benchmarks"
								detail="Compare persisted candidate results from a completed experiment."
							/>
							<div className="toolbar">
								<label className="select-wrap">
									<Database size={15} />
									<select
										aria-label="Experiment"
										value={comparisonExperimentId}
										onChange={(event) =>
											void loadComparison(event.target.value)
										}
									>
										<option value="" disabled>
											Select experiment
										</option>
										{experiments.map((item) => (
											<option key={item.id} value={item.id}>
												{item.id} · {item.status}
											</option>
										))}
									</select>
									<ChevronDown size={14} />
								</label>
								{busy && <LoaderCircle className="spin muted" size={16} />}
							</div>
							{comparison ? (
								<ComparisonTable comparison={comparison} />
							) : (
								<EmptyState
									icon={Gauge}
									title="No comparison loaded"
									detail="Choose an experiment to inspect measured latency, accuracy, size, and feasibility."
								/>
							)}
						</section>
					)}
					{view === "History" && (
						<ExperimentHistory
							experiments={experiments}
							search={search}
							setSearch={setSearch}
							busy={busy}
							onChooseWorkspace={() => void pickWorkspace()}
							onOpenReport={(id) => {
								void loadReport(id);
								setView("Reports");
							}}
							onOpenComparison={(id) => {
								void loadComparison(id);
								setView("Benchmarks");
							}}
						/>
					)}
					{view === "Reports" && (
						<section>
							<PageHeading
								eyebrow="REPRODUCIBILITY"
								title="Reports"
								detail="Open or export persisted experiment evidence and the selected feasible model."
							/>
							<div className="toolbar">
								<label className="select-wrap">
									<FileBox size={15} />
									<select
										aria-label="Report experiment"
										value={reportExperimentId}
										onChange={(event) => void loadReport(event.target.value)}
									>
										<option value="" disabled>
											Select experiment
										</option>
										{experiments.map((item) => (
											<option key={item.id} value={item.id}>
												{item.id} · {item.status}
											</option>
										))}
									</select>
									<ChevronDown size={14} />
								</label>
								{busy && <LoaderCircle className="spin muted" size={16} />}
							</div>
							{(
								activeReport?.quantization_eligibility as
									| { eligible?: boolean; reason?: string }
									| undefined
							)?.eligible === false && (
								<div className="dataset-preview" role="status">
									<b>INT8 quantization unavailable for this typed contract</b>
									<span>
										{String(
											(
												activeReport?.quantization_eligibility as
													| { reason?: string }
													| undefined
											)?.reason ??
												"This model contract is supported for inference only.",
										)}
									</span>
								</div>
							)}
							{activeReport ? (
								<>
									<ExportSummary
										report={activeReport}
										exportBusy={exportBusy}
										exportResult={exportResult}
										onExportModel={() => void exportModel()}
										onExportReport={() => void exportReport()}
									/>
									<details className="raw-report">
										<summary>Inspect full persisted JSON report</summary>
										<JsonPanel
											title="Experiment report · persisted evidence"
											value={activeReport}
										/>
									</details>
								</>
							) : (
								<EmptyState
									icon={FilePlus2}
									title="No report selected"
									detail="Select an experiment with an optimization.json report or finish a run."
								/>
							)}
						</section>
					)}
				</div>
			</main>
		</div>
	);
}

function PageHeading({
	eyebrow,
	title,
	detail,
}: {
	eyebrow: string;
	title: string;
	detail: string;
}) {
	return (
		<div className="page-heading">
			<span className="eyebrow">{eyebrow}</span>
			<h1>{title}</h1>
			<p>{detail}</p>
		</div>
	);
}
function PathField({
	label,
	value,
	onBrowse,
}: {
	label: string;
	value: string;
	onBrowse: () => void;
}) {
	const id = useId();
	return (
		<div className="path-field">
			<label htmlFor={id}>{label}</label>
			<div>
				<input
					id={id}
					readOnly
					value={value}
					title={value || undefined}
					placeholder="Choose a file or folder"
					onFocus={(event) => event.currentTarget.select()}
				/>
				<button type="button" onClick={onBrowse} aria-label={`Browse ${label}`}>
					<Search size={14} />
				</button>
			</div>
		</div>
	);
}
function JsonPanel({ title, value }: { title: string; value: unknown }) {
	return (
		<div className="panel json-panel">
			<div className="panel-title">
				<div>
					<h3>{title}</h3>
					<p>Source: QuantForge local backend</p>
				</div>
				<span className="tag">JSON</span>
			</div>
			<pre>{JSON.stringify(value, null, 2)}</pre>
		</div>
	);
}
function ModelInspectionPanel({
	inspection,
	graph,
}: {
	inspection: Record<string, unknown>;
	graph: GraphInspection | null;
}) {
	type TensorMetadata = {
		name?: string;
		kind?: string;
		element_type?: string;
		shape?: unknown[];
	};
	const payload =
		inspection.result && typeof inspection.result === "object"
			? (inspection.result as Record<string, unknown>)
			: inspection;
	const inputs = Array.isArray(payload.inputs)
		? (payload.inputs as TensorMetadata[])
		: [];
	const outputs = Array.isArray(payload.outputs)
		? (payload.outputs as TensorMetadata[])
		: [];
	const shapeLabel = (shape?: unknown[]) =>
		shape
			? `[${shape.map((dimension) => (dimension == null ? "?" : String(dimension))).join(", ")}]`
			: "Not reported";
	const tensors = (label: string, values: TensorMetadata[]) => (
		<section className="tensor-section" aria-label={`${label} tensor metadata`}>
			<h3>{label}</h3>
			{values.length ? (
				<div className="technical-table-scroll">
					<table className="data-table tensor-table">
						<thead>
							<tr>
								<th scope="col">Name</th>
								<th scope="col">Element type</th>
								<th scope="col">Shape</th>
							</tr>
						</thead>
						<tbody>
							{values.map((tensor) => (
								<tr
									key={
										tensor.name ??
										`${tensor.kind ?? "tensor"}:${tensor.element_type ?? "unknown"}:${shapeLabel(tensor.shape)}`
									}
								>
									<td
										className="mono tensor-name"
										title={tensor.name ?? "Unnamed tensor"}
									>
										{tensor.name || "Unnamed tensor"}
									</td>
									<td className="mono">
										{tensor.element_type ?? tensor.kind ?? "Not reported"}
									</td>
									<td className="mono">{shapeLabel(tensor.shape)}</td>
								</tr>
							))}
						</tbody>
					</table>
				</div>
			) : (
				<p className="muted">
					No {label.toLowerCase()} are declared by this model.
				</p>
			)}
		</section>
	);
	return (
		<section
			className="inspection-panel"
			aria-label="ONNX model inspection results"
		>
			<div className="inspection-heading">
				<div>
					<span className="eyebrow">ONNX RUNTIME INSPECTION</span>
					<h2>Model interface</h2>
				</div>
				<div className="runtime-meta">
					<span>
						{String(payload.execution_provider ?? "Provider not reported")}
					</span>
					<span>
						Runtime {String(payload.runtime_version ?? "version not reported")}
					</span>
				</div>
			</div>
			<div className="spec-strip">
				<SpecValue
					label="Primary ONNX file"
					value={fmtFileBytes(
						typeof inspection.file_bytes === "number"
							? inspection.file_bytes
							: undefined,
					)}
					detail="External tensor files are separate."
				/>
				<SpecValue
					label="Inputs"
					value={String(inputs.length)}
					detail="Declared model inputs"
				/>
				<SpecValue
					label="Outputs"
					value={String(outputs.length)}
					detail="Declared model outputs"
				/>
				<SpecValue
					label="Graph operators"
					value={graph ? graph.node_count.toLocaleString() : "Not inspected"}
					detail={
						graph
							? `${graph.edge_count.toLocaleString()} tensor edges`
							: "Explore graph to inspect operator counts."
					}
				/>
			</div>
			<div className="tensor-grid">
				{tensors("Inputs", inputs)}
				{tensors("Outputs", outputs)}
			</div>
			<details className="raw-inspection">
				<summary>Inspect raw ONNX Runtime response</summary>
				<JsonPanel title="ONNX Runtime inspection" value={inspection} />
			</details>
		</section>
	);
}
function SpecValue({
	label,
	value,
	detail,
}: {
	label: string;
	value: string;
	detail: string;
}) {
	return (
		<div className="spec-value">
			<span>{label}</span>
			<strong title={value}>{value}</strong>
			<small>{detail}</small>
		</div>
	);
}
function Overview({
	hardware,
	experiments,
	search,
	setSearch,
	recentModels,
	onNavigate,
	onOpenModel,
	onOpenExperiment,
	onChooseWorkspace,
	onViewHistory,
}: {
	hardware: Hardware | null;
	experiments: Experiment[];
	search: string;
	setSearch: (value: string) => void;
	recentModels: string[];
	onNavigate: (view: View) => void;
	onOpenModel: (path: string) => void;
	onOpenExperiment: (id: string) => void;
	onChooseWorkspace: () => void;
	onViewHistory: () => void;
}) {
	const completed = experiments.filter(
		(item) => item.status === "succeeded",
	).length;
	return (
		<section>
			<PageHeading
				eyebrow="LOCAL OPTIMIZATION WORKSPACE"
				title="Overview"
				detail="Measure what your model does on this machine. Every result is recorded locally."
			/>
			<div className="metric-grid">
				<Metric
					icon={Cpu}
					label="CPU"
					value={hardware?.cpu_model ?? "Detecting host…"}
					detail={`${hardware?.physical_cores ?? "—"} physical · ${hardware?.logical_processors ?? "—"} logical cores`}
				/>
				<Metric
					icon={Activity}
					label="INSTRUCTION SET"
					value={
						hardware
							? hardware.avx2
								? "AVX2 available"
								: "AVX2 unavailable"
							: "Detecting host…"
					}
					detail={`${hardware?.avx512?.length ?? 0} AVX-512 flags · ${hardware?.vnni?.length ?? 0} VNNI flags`}
				/>
				<Metric
					icon={HardDrive}
					label="MEMORY"
					value={fmtBytes(hardware?.available_memory_bytes)}
					detail={`${fmtBytes(hardware?.installed_memory_bytes)} installed`}
				/>
				<Metric
					icon={Database}
					label="EXPERIMENTS"
					value={String(experiments.length)}
					detail={`${completed} succeeded in selected store`}
				/>
			</div>
			<div className="overview-grid">
				<div className="panel history-panel">
					<div className="panel-title">
						<div>
							<h3>Recent experiments</h3>
							<p>Loaded from the selected SQLite experiment store.</p>
						</div>
						<div className="history-tools">
							<label className="history-search">
								<Search size={13} />
								<input
									aria-label="Search experiments"
									placeholder="Search ID"
									value={search}
									onChange={(event) => setSearch(event.target.value)}
								/>
							</label>
							<button
								type="button"
								className="text-button"
								onClick={onViewHistory}
							>
								View full history <ArrowRight size={14} />
							</button>
						</div>
					</div>
					{!experiments.length ? (
						<EmptyState
							icon={Database}
							title="No experiment history"
							detail="Choose a folder containing experiments.sqlite or start an experiment."
							action={onChooseWorkspace}
							actionLabel="Choose store"
						/>
					) : (
						<>
							<div className="table-head">
								<span>EXPERIMENT</span>
								<span>STATUS</span>
								<span>UPDATED</span>
								<span />
							</div>
							{experiments.slice(0, 6).map((item) => (
								<button
									type="button"
									className="history-row"
									key={item.id}
									onClick={() => onOpenExperiment(item.id)}
								>
									<span className="mono">{item.id}</span>
									<Status value={item.status} />
									<time>{fmtTime(item.updated_at_unix_ms)}</time>
									<ArrowRight size={14} />
								</button>
							))}
						</>
					)}
				</div>
				<div className="panel quick-panel">
					<div className="panel-title">
						<div>
							<h3>Quick start</h3>
							<p>
								Start with a real model and a reproducible dataset contract.
							</p>
						</div>
						<SlidersHorizontal size={17} />
					</div>
					<button
						type="button"
						className="quick-action"
						onClick={() => onNavigate("Models")}
					>
						<span className="quick-icon">
							<FileBox size={17} />
						</span>
						<span>
							<b>Inspect a model</b>
							<small>Read ONNX graph metadata</small>
						</span>
						<ArrowRight size={15} />
					</button>
					<button
						type="button"
						className="quick-action"
						onClick={() => onNavigate("Autopilot")}
					>
						<span className="quick-icon">
							<Radar size={17} />
						</span>
						<span>
							<b>Run Autopilot</b>
							<small>Search measured candidates</small>
						</span>
						<ArrowRight size={15} />
					</button>
					<div className="offline-note">
						<span className="online-dot" /> Models and reports stay on this
						device.
					</div>
					<div className="recent-models">
						<div className="recent-models-heading">
							<h4>Recent models</h4>
							{recentModels.length > 0 && <span>{recentModels.length}</span>}
						</div>
						{recentModels.length ? (
							recentModels.slice(0, 3).map((path) => (
								<button
									key={path}
									type="button"
									className="recent-model-row"
									title={path}
									onClick={() => onOpenModel(path)}
								>
									<FileBox size={15} />
									<span>{path.split(/[\\/]/).at(-1) || path}</span>
									<ArrowRight size={13} />
								</button>
							))
						) : (
							<p className="recent-model-empty">
								No local model selected yet. Choose one to inspect its tensors
								and graph.
							</p>
						)}
					</div>
				</div>
			</div>
			<div className="bottom-line">
				<span>HOST PROFILE</span>
				<b>
					{hardware?.cpu_vendor ?? "—"} ·{" "}
					{hardware?.windows_version ?? "Windows host"}
				</b>
				<span className="line" />
				<span>EXECUTION PROVIDER</span>
				<b>CPUExecutionProvider</b>
			</div>
		</section>
	);
}
function ExperimentHistory({
	experiments,
	search,
	setSearch,
	busy,
	onChooseWorkspace,
	onOpenReport,
	onOpenComparison,
}: {
	experiments: Experiment[];
	search: string;
	setSearch: (value: string) => void;
	busy: boolean;
	onChooseWorkspace: () => void;
	onOpenReport: (id: string) => void;
	onOpenComparison: (id: string) => void;
}) {
	const [sort, setSort] = useState<"updated-desc" | "updated-asc" | "status">(
		"updated-desc",
	);
	const rows = useMemo(() => {
		const query = search.trim().toLowerCase();
		const filtered = experiments.filter((row) =>
			[row.id, row.status, sourceModelName(row), row.source_model_sha256].some(
				(value) => value.toLowerCase().includes(query),
			),
		);
		return filtered.sort((left, right) => {
			if (sort === "status")
				return (
					left.status.localeCompare(right.status) ||
					right.updated_at_unix_ms - left.updated_at_unix_ms
				);
			return sort === "updated-asc"
				? left.updated_at_unix_ms - right.updated_at_unix_ms
				: right.updated_at_unix_ms - left.updated_at_unix_ms;
		});
	}, [experiments, search, sort]);
	return (
		<section>
			<PageHeading
				eyebrow="LOCAL EXPERIMENT STORE"
				title="History"
				detail="Search, reopen, and compare saved experiments from the selected SQLite store."
			/>
			<div className="history-toolbar">
				<label className="search-control">
					<Search size={16} />
					<span className="sr-only">Search experiment history</span>
					<input
						aria-label="Search experiment history"
						placeholder="Search ID, status, model name, or hash"
						value={search}
						onChange={(event) => setSearch(event.target.value)}
					/>
				</label>
				<label className="sort-control">
					<span>Sort</span>
					<select
						aria-label="Sort experiment history"
						value={sort}
						onChange={(event) => setSort(event.target.value as typeof sort)}
					>
						<option value="updated-desc">Recently updated</option>
						<option value="updated-asc">Oldest updated</option>
						<option value="status">Status</option>
					</select>
				</label>
				{busy && (
					<span className="loading-label" role="status">
						<LoaderCircle className="spin" size={15} /> Loading experiment
					</span>
				)}
			</div>
			{!experiments.length ? (
				<div className="panel history-empty">
					<EmptyState
						icon={Database}
						title="No experiment store loaded"
						detail="Choose a folder containing your local experiments.sqlite database."
						action={onChooseWorkspace}
						actionLabel="Choose experiment store"
					/>
				</div>
			) : rows.length ? (
				<div className="panel history-table-panel">
					<div className="history-result-count">
						{rows.length} of {experiments.length} experiments
					</div>
					<div className="technical-table-scroll">
						<table className="data-table experiment-table">
							<thead>
								<tr>
									<th scope="col">Experiment</th>
									<th scope="col">Source model</th>
									<th scope="col">Status</th>
									<th scope="col">Updated</th>
									<th scope="col">Actions</th>
								</tr>
							</thead>
							<tbody>
								{rows.map((row) => (
									<tr key={row.id}>
										<td className="mono experiment-id" title={row.id}>
											{row.id}
										</td>
										<td className="hash-cell">
											<div className="source-model-cell">
												<strong title={sourceModelPath(row)}>
													{sourceModelName(row)}
												</strong>
												<code title={row.source_model_sha256}>
													{row.source_model_sha256 ||
														"Fingerprint not recorded"}
												</code>
											</div>
										</td>
										<td>
											<Status value={row.status} />
										</td>
										<td>
											<time
												title={new Date(row.updated_at_unix_ms).toISOString()}
											>
												{fmtTime(row.updated_at_unix_ms)}
											</time>
										</td>
										<td>
											<div className="row-actions">
												<button
													type="button"
													className="text-button"
													onClick={() => onOpenReport(row.id)}
												>
													Open report
												</button>
												<button
													type="button"
													className="text-button"
													onClick={() => onOpenComparison(row.id)}
												>
													Compare
												</button>
											</div>
										</td>
									</tr>
								))}
							</tbody>
						</table>
					</div>
				</div>
			) : (
				<div className="panel history-empty">
					<EmptyState
						icon={Search}
						title="No matching experiments"
						detail="Adjust the search text to include an experiment ID, status, model name, or hash."
					/>
				</div>
			)}
		</section>
	);
}
function AutopilotTimeline({
	running,
	progress,
	events,
	candidateFamilies,
}: {
	running: boolean;
	progress: OptimizationProgress | null;
	events: OptimizationProgress[];
	candidateFamilies: string;
}) {
	const currentStage =
		progress?.candidate_stage ??
		progress?.stage ??
		(running ? "Starting local workers" : "Waiting for a run");
	return (
		<aside
			className="panel search-panel"
			aria-label="Autopilot execution status"
		>
			<div className="execution-heading">
				<div className="execution-mark">
					<Radar size={18} />
				</div>
				<div>
					<span className="eyebrow">LOCAL EXECUTION</span>
					<h3>
						{running
							? "Optimization in progress"
							: progress
								? `Run ${progress.status}`
								: "Ready for configuration"}
					</h3>
				</div>
			</div>
			<div className="execution-current" aria-live="polite">
				<span
					className={`execution-indicator ${running ? "is-running" : ""}`}
				/>
				<div>
					<small>CURRENT STAGE</small>
					<b title={currentStage}>{currentStage}</b>
				</div>
				{progress && <time>{fmtElapsed(progress.elapsed_ms)}</time>}
			</div>
			{progress && progress.records_processed != null && (
				<div className="dataset-progress">
					<div>
						<span>Dataset processing</span>
						<b>
							{progress.records_processed.toLocaleString()}
							{progress.total_records != null
								? ` / ${progress.total_records.toLocaleString()}`
								: " records"}
						</b>
					</div>
					{progress.percentage != null &&
						Number.isFinite(progress.percentage) && (
							<progress
								aria-label="Dataset processing progress"
								max={100}
								value={Math.min(100, Math.max(0, progress.percentage))}
							/>
						)}
					<div className="execution-facts">
						{progress.throughput_records_per_second != null && (
							<span>
								{Math.round(
									progress.throughput_records_per_second,
								).toLocaleString()}{" "}
								rows/s
							</span>
						)}
						{progress.active_batch_size != null && (
							<span>Batch {progress.active_batch_size}</span>
						)}
						{progress.memory_bytes != null && (
							<span>Worker {fmtBytes(progress.memory_bytes)}</span>
						)}
					</div>
				</div>
			)}
			<div className="observed-timeline">
				<div className="timeline-heading">
					<h4>Observed execution events</h4>
					<span>{events.length}</span>
				</div>
				{events.length ? (
					<ol aria-label="Observed optimizer events">
						{events.map((event, index) => (
							<li
								key={`${event.status}:${event.stage ?? ""}:${event.candidate_id ?? ""}:${event.candidate_stage ?? ""}:${event.elapsed_ms}`}
								className={index === events.length - 1 ? "current" : ""}
							>
								<span className="timeline-marker" />
								<div>
									<b>{event.candidate_stage ?? event.stage ?? event.status}</b>
									<small>
										{[
											event.candidate_id,
											event.stage && event.candidate_stage
												? event.stage
												: undefined,
										]
											.filter(Boolean)
											.join(" · ") || event.status}
									</small>
								</div>
								<time>{fmtElapsed(event.elapsed_ms)}</time>
							</li>
						))}
					</ol>
				) : (
					<p className="timeline-empty">
						Backend progress events will appear here during an optimization run.
					</p>
				)}
			</div>
			<div className="search-space">
				<h4>Configured candidate families</h4>
				<p className="mono">
					{candidateFamilies
						.split(",")
						.map((value) => value.trim())
						.filter(Boolean)
						.join(" · ") || "None configured"}
				</p>
				<p className="search-space-note">
					Candidate generation may overlap. Native benchmark execution remains
					serial on this machine.
				</p>
			</div>
		</aside>
	);
}
function Metric({
	icon: Icon,
	label,
	value,
	detail,
}: {
	icon: typeof Cpu;
	label: string;
	value: string;
	detail: string;
}) {
	return (
		<div className="panel metric-card">
			<div className="metric-label">
				<Icon size={15} />
				<span>{label}</span>
			</div>
			<strong title={value}>{value}</strong>
			<small>{detail}</small>
		</div>
	);
}
function Status({ value }: { value: string }) {
	const normalized = value.toLowerCase();
	return (
		<span className={`status status-${normalized}`}>
			<i />
			{value}
		</span>
	);
}
function EmptyState({
	icon: Icon,
	title,
	detail,
	action,
	actionLabel,
}: {
	icon: typeof Gauge;
	title: string;
	detail: string;
	action?: () => void;
	actionLabel?: string;
}) {
	return (
		<div className="empty-state">
			<Icon size={22} />
			<b>{title}</b>
			<p>{detail}</p>
			{action && (
				<button type="button" className="pill secondary" onClick={action}>
					{actionLabel}
				</button>
			)}
		</div>
	);
}
function numberFrom(
	record: Record<string, unknown> | undefined,
	...keys: string[]
): number | undefined {
	for (const key of keys) {
		const value = record?.[key];
		if (typeof value === "number" && Number.isFinite(value)) return value;
	}
	return undefined;
}
function ExportSummary({
	report,
	exportBusy,
	exportResult,
	onExportModel,
	onExportReport,
}: {
	report: Record<string, unknown>;
	exportBusy: boolean;
	exportResult: {
		path: string;
		sha256: string;
		artifact_bytes: number;
		external_tensor_files: number;
	} | null;
	onExportModel: () => void;
	onExportReport: () => void;
}) {
	const comparison = report.comparison as
		| { selected_candidate_id?: string | null }
		| undefined;
	const selectedId = comparison?.selected_candidate_id ?? "";
	const candidates = Array.isArray(report.candidates)
		? (report.candidates as Candidate[])
		: [];
	const selected = candidates.find(
		(candidate) => candidate.candidate_id === selectedId,
	);
	const baseline =
		report.baseline && typeof report.baseline === "object"
			? (report.baseline as Record<string, unknown>)
			: undefined;
	const baselineCandidate = candidates.find(
		(candidate) => candidate.candidate_id === "baseline",
	);
	const baselineHash = String(
		baseline?.model_sha256 ?? baselineCandidate?.artifact_sha256 ?? "",
	);
	const selectedHash =
		typeof selected?.artifact_sha256 === "string"
			? selected.artifact_sha256
			: "";
	const primaryBytes = numberFrom(baseline, "onnx_file_bytes");
	const externalBytes = numberFrom(baseline, "external_tensor_data_bytes");
	const baselineBytes =
		numberFrom(baselineCandidate, "artifact_bytes") ??
		numberFrom(baseline, "artifact_bytes", "total_bytes", "model_bytes") ??
		(primaryBytes != null && externalBytes != null
			? primaryBytes + externalBytes
			: primaryBytes);
	const isOriginal = Boolean(
		selectedHash && baselineHash && selectedHash === baselineHash,
	);
	const selectedState = String(selected?.state ?? "not selected");
	const digestMatches = Boolean(
		exportResult &&
			selectedHash &&
			exportResult.sha256.toLowerCase() === selectedHash.toLowerCase(),
	);
	const digestDiffers = Boolean(exportResult && selectedHash && !digestMatches);
	return (
		<section
			className="export-workflow"
			aria-label="Selected artifact and export"
		>
			<div className="export-heading">
				<div>
					<span className="eyebrow">VALIDATED ARTIFACT</span>
					<h2>Export selected model</h2>
					<p>
						The chosen artifact comes from persisted Autopilot selection. Export
						preserves the backend's selected candidate.
					</p>
				</div>
				<div
					className={`selection-badge ${selected?.state === "feasible" ? "is-feasible" : ""}`}
				>
					<CheckCircle2 size={16} />
					<span>
						{selected
							? selectedState.replaceAll("_", " ")
							: "No candidate selected"}
					</span>
				</div>
			</div>
			<div className="artifact-comparison">
				<div className="artifact-source">
					<div className="artifact-label">
						<span>ORIGINAL MODEL</span>
						<FileBox size={17} />
					</div>
					<b>
						{baselineHash
							? `${baselineHash.slice(0, 12)}…`
							: "Fingerprint not recorded"}
					</b>
					<small title={baselineHash}>
						{baselineHash || "No baseline digest in this report"}
					</small>
					<span className="artifact-size">
						{baselineBytes == null
							? "Size not recorded"
							: fmtFileBytes(baselineBytes)}
					</span>
				</div>
				<div className="artifact-link" aria-hidden="true">
					<ArrowRight size={17} />
				</div>
				<div className="artifact-selected">
					<div className="artifact-label">
						<span>SELECTED ARTIFACT</span>
						<FileCheck2 size={17} />
					</div>
					<b>
						{selectedId || "No feasible candidate"}
						{isOriginal ? " · original retained" : ""}
					</b>
					<small title={selectedHash}>
						{selectedHash || "Selected artifact digest not recorded"}
					</small>
					<span className="artifact-size">
						{selected?.artifact_bytes == null
							? "Size not recorded"
							: fmtFileBytes(selected.artifact_bytes)}
					</span>
				</div>
			</div>
			{selected && (
				<div className="artifact-decision">
					<span>
						<b>Decision</b>
						{selected?.state === "feasible"
							? "Fully validated and eligible"
							: `Candidate state: ${selectedState}`}
					</span>
					{Array.isArray(selected.constraint_outcomes) &&
						selected.constraint_outcomes.length > 0 && (
							<span>
								<b>Constraints</b>
								{selected.constraint_outcomes.join(" · ")}
							</span>
						)}
					{Array.isArray(selected.rejection_reasons) &&
						selected.rejection_reasons.length > 0 && (
							<span className="reason-copy">
								<b>Decision details</b>
								{selected.rejection_reasons.join(" · ")}
							</span>
						)}
				</div>
			)}
			<div className="export-actions">
				<div>
					<h3>Export destination</h3>
					<p>
						Choose a local ONNX destination. QuantForge checks the exported
						artifact before returning its digest.
					</p>
				</div>
				<button
					type="button"
					className="pill primary"
					disabled={selected?.state !== "feasible" || exportBusy}
					onClick={onExportModel}
				>
					{exportBusy ? (
						<>
							<LoaderCircle className="spin" size={15} /> Exporting model
						</>
					) : (
						<>
							<ArrowDownToLine size={15} /> Export selected model
						</>
					)}
				</button>
				<button
					type="button"
					className="pill secondary"
					disabled={exportBusy}
					onClick={onExportReport}
				>
					<ArrowDownToLine size={15} /> Export JSON report
				</button>
			</div>
			{exportBusy && (
				<div className="export-progress" role="status">
					<LoaderCircle className="spin" size={15} /> Writing and validating the
					selected ONNX artifact…
				</div>
			)}
			{exportResult && (
				<div
					className={`export-confirmation ${digestDiffers ? "has-error" : ""}`}
					role={digestDiffers ? "alert" : "status"}
				>
					<div className="confirmation-icon">
						{digestDiffers ? (
							<CircleAlert size={18} />
						) : (
							<CheckCircle2 size={18} />
						)}
					</div>
					<div>
						<b>
							{digestDiffers
								? "Export digest differs from the persisted candidate"
								: "Model export complete"}
						</b>
						<code title={exportResult.path}>{exportResult.path}</code>
						<small>
							{fmtFileBytes(exportResult.artifact_bytes)} ·{" "}
							{exportResult.external_tensor_files} external tensor file(s) ·
							SHA-256 {exportResult.sha256}
						</small>
						<span>
							{digestMatches
								? "Export hash matches the selected candidate artifact."
								: digestDiffers
									? "Review the exported file before using it."
									: "The backend returned an export digest; this report has no selected artifact digest for comparison."}
						</span>
					</div>
				</div>
			)}
		</section>
	);
}
function ComparisonTable({
	comparison,
}: {
	comparison: {
		comparison?: { selected_candidate_id?: string | null };
		candidates?: Candidate[];
	};
}) {
	const candidates = comparison.candidates ?? [];
	const winnerId = comparison.comparison?.selected_candidate_id ?? "";
	const firstCandidateId = String(candidates[0]?.candidate_id ?? "");
	const [selectedId, setSelectedId] = useState(winnerId || firstCandidateId);
	useEffect(
		() => setSelectedId(winnerId || firstCandidateId),
		[winnerId, firstCandidateId],
	);
	const selected = candidates.find(
		(candidate) => candidate.candidate_id === selectedId,
	);
	const baseline = candidates.find(
		(candidate) => candidate.candidate_id === "baseline",
	);
	const baselineAccuracy =
		numberFrom(selected, "baseline_accuracy") ??
		numberFrom(baseline, "accuracy");
	const selectedAccuracy = numberFrom(selected, "accuracy");
	const accuracyDelta =
		selectedAccuracy != null && baselineAccuracy != null
			? (selectedAccuracy - baselineAccuracy) * 100
			: undefined;
	const p50 = (candidate?: Candidate) => {
		const us = numberFrom(candidate, "median_latency_us", "p50_latency_us");
		return us != null
			? us / 1000
			: numberFrom(candidate, "median_latency_ms", "p50_latency_ms");
	};
	const p95 = (candidate?: Candidate) => {
		const us = numberFrom(candidate, "p95_latency_us");
		return us != null ? us / 1000 : numberFrom(candidate, "p95_latency_ms");
	};
	const p99 = (candidate?: Candidate) => {
		const us = numberFrom(candidate, "p99_latency_us");
		return us != null ? us / 1000 : numberFrom(candidate, "p99_latency_ms");
	};
	const baselineBytes = numberFrom(baseline, "artifact_bytes");
	const selectedBytes = numberFrom(selected, "artifact_bytes");
	const sizeReduction =
		baselineBytes != null && selectedBytes != null && baselineBytes > 0
			? ((baselineBytes - selectedBytes) / baselineBytes) * 100
			: undefined;
	const selectedThroughput = numberFrom(
		selected,
		"throughput_items_per_second",
		"throughput_records_per_second",
	);
	const selectedMemory = numberFrom(
		selected,
		"peak_working_set_bytes",
		"memory_peak_bytes",
		"memory_bytes",
	);
	const selectedP50 = p50(selected);
	const selectedP95 = p95(selected);
	const selectedP99 = p99(selected);
	return (
		<div className="panel comparison-panel">
			<div className="panel-title">
				<div>
					<h3>Candidate comparison</h3>
					<p>
						Persisted measurements. Select any row to inspect its evidence and
						decision.
					</p>
				</div>
				<span className="winner-tag">
					{winnerId ? (
						<>
							<Check size={14} /> Autopilot selection · <b>{winnerId}</b>
						</>
					) : (
						<>
							<CircleAlert size={14} /> No candidate selected
						</>
					)}
				</span>
			</div>
			{candidates.length ? (
				<div className="technical-table-scroll comparison-scroll">
					<table className="data-table comparison-data">
						<thead>
							<tr>
								<th scope="col">Candidate</th>
								<th scope="col">Status</th>
								<th scope="col">Accuracy</th>
								<th scope="col">Delta</th>
								<th scope="col">p50</th>
								<th scope="col">p95</th>
								<th scope="col">p99</th>
								<th scope="col">Model size</th>
							</tr>
						</thead>
						<tbody>
							{candidates.map((candidate, index) => {
								const id = String(
									candidate.candidate_id ?? `candidate-${index}`,
								);
								const candidateBaseAccuracy =
									numberFrom(candidate, "baseline_accuracy") ??
									numberFrom(baseline, "accuracy");
								const candidateAccuracy = numberFrom(candidate, "accuracy");
								const candidateP50 = p50(candidate);
								const candidateP95 = p95(candidate);
								const candidateP99 = p99(candidate);
								const candidateDelta =
									candidateAccuracy != null && candidateBaseAccuracy != null
										? (candidateAccuracy - candidateBaseAccuracy) * 100
										: undefined;
								return (
									<tr
										key={id}
										className={
											selectedId === id
												? "candidate-row selected"
												: "candidate-row"
										}
									>
										<td>
											<button
												type="button"
												className="candidate-select"
												aria-label={`Inspect candidate ${id}`}
												aria-pressed={selectedId === id}
												title={`Inspect candidate ${id}`}
												onClick={() => setSelectedId(id)}
											>
												{id}
												{id === winnerId && <span>SELECTED</span>}
											</button>
										</td>
										<td>
											<Status value={String(candidate.state ?? "unknown")} />
										</td>
										<td className="mono">
											{candidate.accuracy == null
												? "—"
												: `${(candidate.accuracy * 100).toFixed(2)}%`}
										</td>
										<td className="mono">
											{candidateDelta == null
												? "—"
												: `${candidateDelta > 0 ? "+" : ""}${candidateDelta.toFixed(2)} pp`}
										</td>
										<td className="mono">
											{candidateP50 == null
												? "—"
												: `${candidateP50.toFixed(3)} ms`}
										</td>
										<td className="mono">
											{candidateP95 == null
												? "—"
												: `${candidateP95.toFixed(3)} ms`}
										</td>
										<td className="mono">
											{candidateP99 == null
												? "—"
												: `${candidateP99.toFixed(3)} ms`}
										</td>
										<td className="mono">
											{candidate.artifact_bytes == null
												? "—"
												: fmtFileBytes(candidate.artifact_bytes)}
										</td>
									</tr>
								);
							})}
						</tbody>
					</table>
				</div>
			) : (
				<EmptyState
					icon={Gauge}
					title="No candidate evidence"
					detail="This experiment has no persisted candidate comparison records."
				/>
			)}
			{selected && (
				<section
					className="candidate-inspector"
					aria-label={`Evidence for ${selected.candidate_id ?? "selected candidate"}`}
				>
					<div className="candidate-inspector-heading">
						<div>
							<span className="eyebrow">CANDIDATE EVIDENCE</span>
							<h3 title={String(selected.candidate_id ?? "unknown")}>
								{selected.candidate_id ?? "unknown"}
							</h3>
						</div>
						<div className="candidate-selection-state">
							<Status value={String(selected.state ?? "unknown")} />
							<span>
								{selected.candidate_id === winnerId
									? "Persisted Autopilot selection"
									: "Local inspection selection"}
							</span>
						</div>
					</div>
					<div className="evidence-grid">
						<EvidenceMetric
							label="Top-1 accuracy"
							value={
								selected.accuracy == null
									? "—"
									: `${(selected.accuracy * 100).toFixed(2)}%`
							}
						/>
						<EvidenceMetric
							label="Accuracy delta"
							value={
								accuracyDelta == null
									? "—"
									: `${accuracyDelta > 0 ? "+" : ""}${accuracyDelta.toFixed(2)} pp`
							}
						/>
						<EvidenceMetric
							label="p50 latency"
							value={selectedP50 == null ? "—" : `${selectedP50.toFixed(3)} ms`}
						/>
						<EvidenceMetric
							label="p95 latency"
							value={selectedP95 == null ? "—" : `${selectedP95.toFixed(3)} ms`}
						/>
						<EvidenceMetric
							label="p99 latency"
							value={selectedP99 == null ? "—" : `${selectedP99.toFixed(3)} ms`}
						/>
						<EvidenceMetric
							label="Model size"
							value={selectedBytes == null ? "—" : fmtFileBytes(selectedBytes)}
						/>
						<EvidenceMetric
							label="Size reduction"
							value={
								sizeReduction == null ? "—" : `${sizeReduction.toFixed(2)}%`
							}
						/>
						<EvidenceMetric
							label="Throughput"
							value={
								selectedThroughput == null
									? "—"
									: `${selectedThroughput.toFixed(2)} items/s`
							}
						/>
						<EvidenceMetric
							label="Peak worker memory"
							value={selectedMemory == null ? "—" : fmtBytes(selectedMemory)}
						/>
					</div>
					<div className="comparison-bars">
						<ComparisonBar
							label="p50 latency"
							baseline={p50(baseline)}
							candidate={p50(selected)}
							format={(value) => `${value.toFixed(3)} ms`}
						/>
						<ComparisonBar
							label="Model size"
							baseline={baselineBytes}
							candidate={selectedBytes}
							format={(value) => fmtFileBytes(value)}
						/>
					</div>
					<div className="candidate-decision">
						<b>Decision details</b>
						{selected.candidate_id === winnerId ? (
							<p>
								Marked as the selected candidate in the persisted comparison
								report.
							</p>
						) : selected.state === "feasible" ? (
							<p>
								Feasible candidate; Autopilot's persisted selection remains{" "}
								{winnerId || "unset"}.
							</p>
						) : (
							<p>
								Candidate is not eligible for export unless the persisted report
								marks it selected and fully feasible.
							</p>
						)}
						{Array.isArray(selected.constraint_outcomes) &&
							selected.constraint_outcomes.length > 0 && (
								<p>
									<strong>Constraint outcomes:</strong>{" "}
									{selected.constraint_outcomes.join(" · ")}
								</p>
							)}
						{Array.isArray(selected.rejection_reasons) &&
							selected.rejection_reasons.length > 0 && (
								<ul>
									{selected.rejection_reasons.map((reason) => (
										<li key={reason}>{reason}</li>
									))}
								</ul>
							)}
					</div>
					<div className="candidate-digest">
						<span>Artifact SHA-256</span>
						<code title={selected.artifact_sha256}>
							{selected.artifact_sha256 ?? "Not recorded"}
						</code>
					</div>
					<details className="candidate-configuration">
						<summary>
							Inspect candidate configuration and benchmark provenance
						</summary>
						<JsonPanel
							title="Persisted candidate configuration"
							value={{
								transformation_configuration:
									selected.transformation_configuration ?? null,
								benchmark_configuration:
									selected.benchmark_configuration ?? null,
								hardware_profile: selected.hardware_profile ?? null,
								benchmark_sample_count: selected.benchmark_sample_count ?? null,
							}}
						/>
					</details>
				</section>
			)}
		</div>
	);
}
function EvidenceMetric({ label, value }: { label: string; value: string }) {
	return (
		<div className="evidence-metric">
			<span>{label}</span>
			<b title={value}>{value}</b>
		</div>
	);
}
function ComparisonBar({
	label,
	baseline,
	candidate,
	format,
}: {
	label: string;
	baseline?: number;
	candidate?: number;
	format: (value: number) => string;
}) {
	const max = Math.max(baseline ?? 0, candidate ?? 0);
	return (
		<fieldset className="comparison-bar">
			<legend>{label}</legend>
			{(
				[
					["Baseline", baseline],
					["Inspected", candidate],
				] as const
			).map(([name, value]) => (
				<div key={name} className="bar-row">
					<span>{name}</span>
					<div className="bar-track" aria-hidden="true">
						<i
							className={name === "Inspected" ? "selected" : ""}
							style={{
								width:
									value != null && max > 0
										? `${Math.max(1, (value / max) * 100)}%`
										: "0%",
							}}
						/>
					</div>
					<b>{value == null ? "—" : format(value)}</b>
				</div>
			))}
		</fieldset>
	);
}
