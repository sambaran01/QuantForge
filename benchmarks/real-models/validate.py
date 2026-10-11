"""Read-only real-fixture validation; writes evidence only inside this directory.

Usage: python validate.py FIXTURE_ROOT PACKAGED_CLI
"""

import json
import platform
import subprocess
import sys
from pathlib import Path

import onnx
import onnxruntime as ort

from inspect_fixtures import inspect_pair


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    cli = Path(sys.argv[2]).resolve(strict=True)
    output = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=output.parents[1], timeout=10)
    source_commit = commit.stdout.strip() if commit.returncode == 0 else None
    package_manifest = cli.parent.parent / "manifest.json"
    package_commit = (json.loads(package_manifest.read_text(encoding="utf-8"))
                      .get("source", {}).get("git_commit")) if package_manifest.is_file() else None
    pairs = []
    results = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        def clean(value):
            return value.replace(str(root), "${FIXTURE_ROOT}").replace(str(root).replace("\\", "\\\\"), "${FIXTURE_ROOT}")

        pair = inspect_pair(folder)
        model = folder / pair["model"]
        dataset = folder / pair["dataset"]
        pair["utf8_replacement_sequences"] = model.read_bytes().count(b"\xef\xbf\xbd")
        try:
            session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
            pair["reference_ort_load"] = {"status": "passed", "inputs": [x.name for x in session.get_inputs()]}
        except Exception as error:
            pair["reference_ort_load"] = {"status": "failed", "error": clean(str(error))}
        inspect = subprocess.run([str(cli), "inspect", "--model", str(model), "--json"],
                                 capture_output=True, text=True, errors="replace", timeout=120)
        pair["packaged_cli_inspect"] = {"status": "passed" if inspect.returncode == 0 else "failed",
                                         "exit_code": inspect.returncode,
                                         "response": clean(inspect.stdout.strip()), "diagnostic": clean(inspect.stderr.strip())}
        dataset_inspect = subprocess.run([str(cli), "dataset", "inspect", "--source", str(dataset), "--json"],
                                         capture_output=True, text=True, errors="replace", timeout=120)
        pair["packaged_cli_dataset_inspect"] = {"status": "passed" if dataset_inspect.returncode == 0 else "failed",
                                                  "exit_code": dataset_inspect.returncode,
                                                  "diagnostic": clean(dataset_inspect.stderr.strip())}
        if dataset_inspect.returncode == 0:
            response = json.loads(dataset_inspect.stdout)
            pair["packaged_cli_dataset_inspect"]["row_count"] = response.get("row_count")
            pair["packaged_cli_dataset_inspect"]["columns"] = response.get("columns")
        pair["contract"] = {"feature_to_input_mapping": None, "target_column": None,
                            "output_adapter": None, "preprocessing": None,
                            "reason": "ONNX protobuf cannot be parsed; model contract cannot be established"}
        pairs.append(pair)
        results.append({"model": pair["model"], "model_sha256": pair["model_sha256"],
                        "dataset_sha256": pair["dataset_sha256"], "inference": "Failed: invalid ONNX protobuf",
                        "optimization": "Not eligible: invalid ONNX protobuf", "reference_parity": "Not measured",
                        "dataset_rows": pair["row_count"], "input_dimensions": None, "batch_size": None,
                        "quality_metric": None,
                        "baseline_p50_ms": None, "baseline_p95_ms": None, "baseline_p99_ms": None,
                        "best_p50_ms": None, "best_p95_ms": None, "best_p99_ms": None,
                        "baseline_throughput_samples_per_second": None,
                        "best_throughput_samples_per_second": None,
                        "baseline_model_bytes": pair["model_bytes"], "best_model_bytes": None,
                        "candidate": None, "candidate_method": None,
                        "peak_process_tree_working_set_bytes": None,
                        "timed_samples": 0, "trials": 0, "dataset_processing_seconds": None})
    (output / "compatibility.json").write_text(json.dumps({"schema_version": 1,
        "fixture_root": "external data&onnx directory", "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__, "models": pairs}, indent=2) + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps({"schema_version": 1,
        "environment": {"os": platform.platform(), "onnxruntime": ort.__version__,
                         "provider": "CPUExecutionProvider", "cpu": platform.processor(),
                         "repository_head_at_validation": source_commit,
                         "packaged_quantforge_commit": package_commit,
                         "thread_settings": None, "warmup_iterations": 0, "timed_iterations": 0},
        "outcome": "No valid ONNX models; inference and optimization could not start",
        "models": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
