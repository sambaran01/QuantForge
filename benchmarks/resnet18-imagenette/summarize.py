"""Reduce raw native trial files to a small, reviewable JSON result document."""
from __future__ import annotations

import argparse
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
