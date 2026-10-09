import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const invokeMock = vi.hoisted(() => vi.fn());
const listenMock = vi.hoisted(() => vi.fn());
const openMock = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/api/event", () => ({ listen: listenMock }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: openMock, save: vi.fn() }));

describe("QuantForge desktop navigation", () => {
  beforeEach(() => {
    listenMock.mockResolvedValue(vi.fn());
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

    const onProgress = listenMock.mock.calls[0]?.[1] as ((event: { payload: { status: string; elapsed_ms: number; experiment_id?: string; candidate_id?: string; candidate_stage?: string } }) => void) | undefined;
    expect(onProgress).toBeTruthy();
    act(() => onProgress?.({ payload: { status: "running", elapsed_ms: 65_000, experiment_id: "run-progress-test", candidate_id: "dynamic-int8", candidate_stage: "quantizing" } }));
    expect(screen.getByRole("status").textContent).toContain("Optimizer running · elapsed 01:05 · dynamic-int8: quantizing");

    finishOptimization?.({ experiment_id: "run-progress-test" });
    expect(await screen.findByRole("heading", { name: "Reports" })).toBeTruthy();
  });
});
