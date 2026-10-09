import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const invokeMock = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

describe("QuantForge desktop navigation", () => {
  beforeEach(() => {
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
});
