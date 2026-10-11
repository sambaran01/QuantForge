"""Run serial packaged QuantForge Autopilot searches for generated fixtures."""

import json
import subprocess
import sys
import time
from pathlib import Path

import onnxruntime as ort


root = Path(sys.argv[1]).resolve(strict=True)
cli = Path(sys.argv[2]).resolve(strict=True)
records = json.loads((root / "training.json").read_text())["records"]
summaries = []
for record in records:
    name = record["name"]
    prepared = root / f"{name}_prepared_v2"
    output = root / f"{name}_autopilot_v2"
    command = [str(cli), "autopilot", "--model", str(root / record["model_path"]),
               "--dataset", str(root / record["holdout_csv"]),
               "--calibration", str(prepared / "calibration-contract.json"),
               "--validation", str(prepared / "validation-manifest.json"),
               "--preprocess", str(prepared / "input-contract.json"),
               "--metric", "top1-accuracy", "--output", str(output),
               "--candidates", "baseline,static-int8,dynamic-int8",
               "--max-candidates", "12" if name not in {"tinyshakespeare"} else "3",
               "--thread-counts", "1,2" if name not in {"tinyshakespeare"} else "1",
               "--graph-optimization-levels", "disable,basic" if name not in {"tinyshakespeare"} else "disable",
               "--time-budget", "10m", "--candidate-timeout", "3m", "--json"]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=900)
    wall = time.perf_counter() - started
    if result.returncode:
        summary = {"name": name, "status": "failed", "error": result.stderr[-1500:], "wall_seconds": wall}
    else:
        report = json.loads(result.stdout)
        selected = report["comparison"]["selected_candidate_id"]
        candidates = [{"candidate_id": c["candidate_id"], "state": c["state"],
                       "accuracy": c["accuracy"], "artifact_bytes": c["artifact_bytes"],
                       "artifact_sha256": c["artifact_sha256"],
                       "median_latency_us": c["median_latency_us"], "p95_latency_us": c["p95_latency_us"],
                       "benchmark_sample_count": c["benchmark_sample_count"],
                       "rejection_reasons": c["rejection_reasons"]} for c in report["candidates"]]
        chosen = next((c for c in candidates if c["candidate_id"] == selected), None)
        reload_status = None
        if chosen and chosen["artifact_sha256"]:
            digest = chosen["artifact_sha256"]
            artifact = output / "artifacts" / digest[:2] / digest
            try:
                session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
                reload_status = {"status": "passed", "output_names": [x.name for x in session.get_outputs()]}
            except Exception as error:
                reload_status = {"status": "failed", "error": str(error)}
        summary = {"name": name, "status": report["experiment_status"],
                   "selected_candidate_id": selected, "selected_artifact_reload": reload_status,
                   "quantization_eligibility": report["quantization_eligibility"],
                   "baseline": report["baseline"], "candidates": candidates, "wall_seconds": wall}
    summaries.append(summary)
    (root / "optimization_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(name, summary["status"], summary.get("selected_candidate_id"), wall, flush=True)
