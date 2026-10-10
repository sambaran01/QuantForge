import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const invokeMock = vi.hoisted(() => vi.fn());
const listenMock = vi.hoisted(() => vi.fn());
const openMock = vi.hoisted(() => vi.fn());
const saveMock = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/api/event", () => ({ listen: listenMock }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: openMock, save: saveMock }));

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
    localStorage.clear();
  });

  it("renders the core screens and supports keyboard navigation", async () => {
    const user = userEvent.setup();
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Main navigation" }));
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

  it("shows elapsed time emitted by the local optimizer while it runs", async () => {
    const user = userEvent.setup();
    let finishOptimization: ((report: Record<string, unknown>) => void) | undefined;
    invokeMock.mockImplementation((command: string) => {
      if (command === "hardware_profile") return Promise.resolve({ logical_processors: 8 });
      if (command === "list_experiments") return Promise.resolve([]);
      if (command === "run_optimization") {
        return new Promise<Record<string, unknown>>((resolve) => { finishOptimization = resolve; });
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
    const navigation = within(screen.getByRole("navigation", { name: "Main navigation" }));
    await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
    const browse = async (label: string) => user.click(screen.getByRole("button", { name: `Browse ${label}` }));
    await browse("ONNX model");
    await browse("Dataset root or CSV");
    await browse("Calibration contract");
    await browse("Held-out manifest");
    await browse("Input / preprocessing contract");
    await browse("Experiment output folder");
    await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
    const optimizeCall = invokeMock.mock.calls.find(([command]) => command === "run_optimization");
    expect(optimizeCall?.[1].request.time_budget).toBe("30m");
    expect(optimizeCall?.[1].request.candidate_timeout).toBe("10m");
    expect(optimizeCall?.[1].request.max_candidates).toBe(35);

    const onProgress = listenMock.mock.calls[0]?.[1] as ((event: { payload: { status: string; elapsed_ms: number; experiment_id?: string; candidate_id?: string; candidate_stage?: string } }) => void) | undefined;
    expect(onProgress).toBeTruthy();
    act(() => onProgress?.({ payload: { status: "running", elapsed_ms: 65_000, experiment_id: "run-progress-test", candidate_id: "dynamic-int8", candidate_stage: "quantizing" } }));
    expect(screen.getByText("Optimizer running · elapsed 01:05 · experiment run-progress-test · dynamic-int8: quantizing")).toBeTruthy();

    finishOptimization?.({ experiment_id: "run-progress-test" });
    expect(await screen.findByRole("heading", { name: "Reports" })).toBeTruthy();
    await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
    expect(screen.getByText(/Optimizer completed/)).toBeTruthy();
    expect(screen.getByText(/experiment run-progress-test/)).toBeTruthy();
  });

  it("invokes the backend model export for the persisted selected experiment", async () => {
    const user = userEvent.setup();
    const report = {
      experiment_id: "export-run",
      baseline: { model_sha256: "baseline-hash", external_tensor_data: [] },
      candidates: [{ candidate_id: "winner", artifact_sha256: "winner-hash" }],
      comparison: { selected_candidate_id: "winner" },
    };
    invokeMock.mockImplementation((command: string) => {
      if (command === "hardware_profile") return Promise.resolve({ logical_processors: 8 });
      if (command === "list_experiments") return Promise.resolve([{ id: "export-run", status: "succeeded" }]);
      if (command === "read_report") return Promise.resolve(report);
      if (command === "export_model") return Promise.resolve({ path: "C:\\exports\\winner.onnx", sha256: "winner-hash", artifact_bytes: 128, external_tensor_files: 0 });
      return Promise.resolve({});
    });
    localStorage.setItem("qf-workspace", "C:\\experiments");
    saveMock.mockResolvedValue("C:\\exports\\winner.onnx");
    render(<App />);
    await user.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", { name: /Reports/ }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Report experiment" }), "export-run");
    await screen.findByText(/Experiment report · persisted evidence/);
    await user.click(screen.getByRole("button", { name: "Export selected model" }));
    const exportCall = invokeMock.mock.calls.find(([command]) => command === "export_model");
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
      if (command === "hardware_profile") return Promise.resolve({ logical_processors: 8 });
      if (command === "list_experiments") return Promise.resolve([{ id: "compare-run", status: "succeeded" }]);
      if (command === "compare_experiment") return Promise.resolve({
        comparison: { selected_candidate_id: "baseline" },
        candidates: [
          { candidate_id: "baseline", state: "feasible", accuracy: 0.9, median_latency_us: 10, p95_latency_us: 12, artifact_bytes: 99, constraint_outcomes: ["feasible"], rejection_reasons: [] },
          { candidate_id: "dynamic-int8", state: "unsupported", accuracy: null, median_latency_us: null, p95_latency_us: null, artifact_bytes: null, constraint_outcomes: [], rejection_reasons: ["no supported integer operators"] },
        ],
      });
      return Promise.resolve({});
    });
    localStorage.setItem("qf-workspace", "C:\\experiments");
    render(<App />);
    await user.click(within(screen.getByRole("navigation", { name: "Main navigation" })).getByRole("button", { name: /Benchmarks/ }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Experiment" }), "compare-run");
    expect(await screen.findByText("Winner · baseline")).toBeTruthy();
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(3);
    expect(screen.getByText("no supported integer operators")).toBeTruthy();
  });

  it("routes cancellation to the backend and retains the cancelled terminal state", async () => {
    const user = userEvent.setup();
    let cancelOptimization: (() => void) | undefined;
    invokeMock.mockImplementation((command: string) => {
      if (command === "hardware_profile") return Promise.resolve({ logical_processors: 8 });
      if (command === "list_experiments") return Promise.resolve([]);
      if (command === "run_optimization") return new Promise((_resolve, reject) => { cancelOptimization = () => reject("optimization cancelled by user"); });
      if (command === "cancel_optimization") { cancelOptimization?.(); return Promise.resolve(); }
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
    const navigation = within(screen.getByRole("navigation", { name: "Main navigation" }));
    await user.click(navigation.getByRole("button", { name: /Autopilot/ }));
    for (const label of ["ONNX model", "Dataset root or CSV", "Calibration contract", "Held-out manifest", "Input / preprocessing contract", "Experiment output folder"]) {
      await user.click(screen.getByRole("button", { name: `Browse ${label}` }));
    }
    await user.click(screen.getByRole("button", { name: "Start Autopilot" }));
    await user.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(invokeMock.mock.calls.some(([command]) => command === "cancel_optimization")).toBe(true);
    expect(await screen.findByText(/Optimizer cancelled/)).toBeTruthy();
    expect(await screen.findByText("Experiment cancelled. Completed evidence has been preserved.")).toBeTruthy();
  });
});
