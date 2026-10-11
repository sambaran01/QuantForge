"""Exercise generated models through reference ORT and packaged QuantForge.

Usage: python run_replacements.py RUN_DIR PACKAGED_CLI
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def run(command, timeout=600):
    result = subprocess.run([str(x) for x in command], capture_output=True, text=True,
                            errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {result.stderr[-1500:]}")
    return json.loads(result.stdout)


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    cli = Path(sys.argv[2]).resolve(strict=True)
    records = json.loads((root / "training.json").read_text())["records"]
    results = []
    for record in records:
        name = record["name"]
        model = root / record["model_path"]
        onnx.checker.check_model(str(model))
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        prepared = root / f"{name}_prepared_v2"
        config = json.loads((root / f"{name}_config.json").read_text())
        start = time.perf_counter()
        prep = run([cli, "dataset", "prepare", "--source", root / record["holdout_csv"],
                    "--model", model, "--config", root / f"{name}_config.json",
                    "--output", prepared, "--json"])
        prep_wall = time.perf_counter() - start
        start = time.perf_counter()
        evaluation = run([cli, "evaluate", "typed", "--model", model,
                          "--manifest", prepared / "validation-manifest.json",
                          "--contract", prepared / "input-contract.json",
                          "--input-root", prepared, "--batch-size", 128, "--json"])
        eval_wall = time.perf_counter() - start
        count = evaluation["sample_count"]
        features = len(record["features"])
        x = np.fromfile(prepared / "validation-input-0.bin", dtype="<f4").reshape(count, features)
        y = np.fromfile(prepared / "validation-labels-u32.bin", dtype="<u4")
        probabilities = np.concatenate([session.run(["probabilities"], {"input": batch})[0]
                                        for batch in np.array_split(x, max(1, (len(x) + 127) // 128))])
        reference_correct = int((probabilities.argmax(axis=1) == y).sum())
        contract = config["typed_contract"]
        payload_file = root / f"{name}_infer_payload.json"
        native_batches = []
        for offset in range(0, len(x), 128):
            batch = x[offset:offset + 128]
            payload = {"contract": contract,
                       "tensors": [{"name": "input", "element_type": "float32", "shape": list(batch.shape),
                                    "layout": "nc", "data": batch.reshape(-1).tolist()}],
                       "labels": y[offset:offset + len(batch)].tolist()}
            payload_file.write_text(json.dumps(payload))
            inferred = run([cli, "infer", "--model", model, "--payload", payload_file, "--json"])
            native = next(item for item in inferred["outputs"] if item["name"] == "probabilities")
            native_batches.append(np.asarray(native["data"], dtype=np.float32).reshape(len(batch), -1))
        native_scores = np.concatenate(native_batches)
        diff = float(np.max(np.abs(native_scores - probabilities)))
        result = {"name": name, "model_sha256": record["model_sha256"],
                  "onnx_checker": "passed", "dataset_rows": prep["sample_count"],
                  "calibration_rows": prep["calibration_count"], "evaluation_rows": count,
                  "reference_correct": reference_correct,
                  "quantforge_correct": evaluation["correct_count"],
                  "reference_parity_max_abs_diff": diff,
                  "reference_parity_allclose": bool(np.allclose(native_scores, probabilities, rtol=1e-5, atol=1e-6)),
                  "quality_metric": "top-1 accuracy on generated holdout partition",
                  "top1_accuracy": evaluation["top1_accuracy"],
                  "preparation_wall_seconds": prep_wall, "evaluation_wall_seconds": eval_wall,
                  "benchmark": evaluation["benchmark"],
                  "streaming_evidence": evaluation["streaming_evidence"]}
        results.append(result)
        (root / "reference_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, count, reference_correct, evaluation["correct_count"], diff,
              evaluation["benchmark"]["p50_latency_ms"], flush=True)


if __name__ == "__main__":
    main()
