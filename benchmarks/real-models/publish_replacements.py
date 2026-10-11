"""Copy verified replacement-run evidence and export selected artifacts."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import onnx
import onnxruntime as ort


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


root = Path(sys.argv[1]).resolve(strict=True)
destination = Path(__file__).resolve().parent
training = json.loads((root / "training.json").read_text())
references = json.loads((root / "reference_results.json").read_text())
optimizations = json.loads((root / "optimization_summary.json").read_text())
records = []
for train, reference, optimization in zip(training["records"], references, optimizations, strict=True):
    name = train["name"]
    assert name == reference["name"] == optimization["name"]
    assert reference["onnx_checker"] == "passed" and reference["reference_parity_allclose"]
    assert reference["reference_correct"] == reference["quantforge_correct"]
    assert optimization["status"] == "succeeded"
    selected = next(c for c in optimization["candidates"]
                    if c["candidate_id"] == optimization["selected_candidate_id"])
    source = root / f"{name}_autopilot_v2" / "artifacts" / selected["artifact_sha256"][:2] / selected["artifact_sha256"]
    exported = root / f"{name}_selected.onnx"
    shutil.copyfile(source, exported)
    assert digest(exported) == selected["artifact_sha256"]
    onnx.checker.check_model(str(exported))
    reloaded = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    records.append({"name": name, "training": train, "reference": reference,
                    "optimization": optimization,
                    "selected_export": {"path_in_run_directory": exported.name, "sha256": digest(exported),
                                        "onnx_checker": "passed", "onnxruntime_reload": "passed",
                                        "outputs": [x.name for x in reloaded.get_outputs()]},
                    "best_p99_ms": None,
                    "best_p99_reason": "Autopilot candidate summary stores p50/p95 but not p99/raw samples for tuned candidates"})
package = json.loads((Path(sys.argv[2]).resolve(strict=True).parent.parent / "manifest.json").read_text())
report = {"schema_version": 1, "kind": "newly trained replacement fixtures, not original-model compatibility",
          "training_dependencies": {"numpy": "2.5.3", "scikit_learn": "1.9.1", "skl2onnx": "1.20.0",
                                    "onnx": onnx.__version__, "onnxruntime": ort.__version__},
          "packaged_quantforge_commit": package["source"]["git_commit"],
          "seed": training["seed"], "records": records}
(destination / "replacement-results.json").write_text(json.dumps(report, indent=2) + "\n")
print([(r["name"], r["selected_export"]["onnxruntime_reload"]) for r in records])
