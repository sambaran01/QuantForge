"""Reduce raw native trial files to a small, reviewable JSON result document."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(name: str, model_path: Path, evaluation_path: Path) -> dict:
    report = read(evaluation_path)
    benchmark = report["benchmark"]
    rounds = benchmark["round_latencies_ms"]
    trial_stats = []
    for number, samples in enumerate(rounds, 1):
        trial_stats.append({"trial": number, "timed_samples": len(samples),
            "p50_ms": percentile(samples, .50), "p95_ms": percentile(samples, .95),
            "p99_ms": percentile(samples, .99), "mean_ms": statistics.mean(samples),
            "throughput_images_per_second": len(samples) * 1000 / sum(samples)})
    return {"candidate": name, "model_bytes": model_path.stat().st_size,
        "validation_images": report["sample_count"], "correct": report["correct_count"],
        "imagenette_subset_top1_accuracy": report["top1_accuracy"],
        "inference": {"p50_ms": benchmark["p50_latency_ms"], "p95_ms": benchmark["p95_latency_ms"],
            "p99_ms": benchmark["p99_latency_ms"],
            "mean_ms": statistics.mean(sample for trial in rounds for sample in trial),
            "throughput_images_per_second": benchmark["throughput_items_per_second"],
            "warmup_iterations": benchmark["warmup_runs"], "timed_iterations": benchmark["sample_count"],
            "batch_size": benchmark["batch_size"], "intra_op_threads": benchmark["intra_op_threads"],
            "graph_optimization_level": benchmark["graph_optimization_level"],
            "execution_provider": benchmark["execution_provider"], "runtime_version": benchmark["runtime_version"],
            "trials": trial_stats},
        "dataset_evaluation": {"native_worker_duration_ms": report["streaming_evidence"]["evaluation_duration_ms"],
            "native_worker_throughput_images_per_second": report["streaming_evidence"]["rows_per_second"],
            "peak_native_worker_working_set_bytes": report["streaming_evidence"]["peak_working_set_bytes"]}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    staging = args.staging
    candidates = {
        "FP32": (args.model, staging / "quantforge-baseline-evaluation.json"),
        "INT8 QDQ Conv+Gemm": (staging / "qdq-conv-gemm" / "quantized.onnx", staging / "qdq-conv-gemm-evaluation.json"),
        "INT8 QOperator Conv+Gemm": (staging / "qoperator-conv-gemm" / "quantized.onnx", staging / "qoperator-conv-gemm-evaluation.json"),
    }
    output = {"metric": "Imagenette subset top-1 accuracy", "dataset_provenance": "provided-dataset evaluation; original train/evaluation history unknown",
              "candidates": {}}
    for name, (model_path, evaluation_path) in candidates.items():
        if model_path.is_file() and evaluation_path.is_file() and evaluation_path.stat().st_size:
            output["candidates"][name] = summarize(name, model_path, evaluation_path)
    baseline_accuracy = output["candidates"]["FP32"]["imagenette_subset_top1_accuracy"]
    for candidate in output["candidates"].values():
        candidate["accuracy_delta_percentage_points"] = (candidate["imagenette_subset_top1_accuracy"] - baseline_accuracy) * 100
        candidate["meets_default_accuracy_constraint"] = candidate["imagenette_subset_top1_accuracy"] >= baseline_accuracy - .01
    subset_evaluation = staging / "qoperator-conv-gemm-evaluation-1000.json"
    if subset_evaluation.is_file() and subset_evaluation.stat().st_size:
        subset_paths = {row["image_path"] for row in csv.DictReader(
            (staging / "validation-1000" / "validation-images.csv").open(newline="", encoding="utf-8"))}
        baseline_rows = list(csv.DictReader(
            (staging / "reference-predictions.csv").open(newline="", encoding="utf-8")))
        baseline_subset_correct = sum(int(row["correct"]) for row in baseline_rows if row["image_path"] in subset_paths)
        if len(subset_paths) != 1000:
            raise ValueError("the deterministic validation subset differs from the recorded reference")
        candidate = summarize("INT8 QOperator Conv+Gemm", staging / "qoperator-conv-gemm" / "quantized.onnx", subset_evaluation)
        reference = read(staging / "qoperator-reference-1000.json")
        if candidate["correct"] != reference["correct"] or candidate["validation_images"] != 1000:
            raise ValueError("packaged QOperator output differs from independent ONNX Runtime")
        candidate["accuracy_delta_percentage_points"] = (candidate["correct"] - baseline_subset_correct) / 10
        candidate["meets_default_accuracy_constraint"] = candidate["correct"] >= baseline_subset_correct - 10
        candidate["comparison_baseline"] = {"candidate": "FP32", "validation_images": 1000,
            "correct": baseline_subset_correct, "imagenette_subset_top1_accuracy": baseline_subset_correct / 1000}
        output["candidates"]["INT8 QOperator Conv+Gemm (validation subset)"] = candidate
    autopilot = staging / "autopilot-gui" / "optimization.json"
    if autopilot.is_file():
        report = read(autopilot)
        output["desktop_autopilot"] = {"experiment_id": report["experiment_id"],
            "status": report["experiment_status"], "comparison": report["comparison"],
            "candidates": [{key: item.get(key) for key in ("candidate_id", "state", "accuracy",
                "artifact_bytes", "median_latency_us", "p95_latency_us", "rejection_reasons")}
                for item in report["candidates"]], "process_tree_memory": report["process_tree_memory"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
