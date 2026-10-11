"""Write explicit QuantForge tensor contracts for generated replacement models."""

import json
import sys
from pathlib import Path


root = Path(sys.argv[1])
records = json.loads((root / "training.json").read_text())["records"]
for record in records:
    name = record["name"]
    classes = record["classes"]
    contract = {"schema_version": 2,
        "inputs": [{"name": "input", "element_type": "float32",
                    "shape": ["batch", len(record["features"])], "layout": "nc",
                    "source": ",".join(record["features"])}],
        "outputs": [{"name": "label", "element_type": "int64", "shape": ["batch"],
                     "layout": "unspecified"},
                    {"name": "probabilities", "element_type": "float32",
                     "shape": ["batch", len(classes)], "layout": "nc"}],
        "output_adapter": {"kind": "scores", "tensor": "probabilities", "class_dimension": 1,
                           "labels": [str(c) for c in classes], "logits": False, "top_k": 1}}
    config = {"streaming": True, "typed_contract": contract,
              "feature_columns": record["features"], "target_column": "target",
              "seed": 42, "validation_fraction": 0.5, "batch_size": 128,
              "memory_budget_bytes": 1024 * 1024,
              "calibration_sample_limit": 100, "calibration_seed": 42,
              "preprocessing": {"kind": "none"}}
    (root / f"{name}_config.json").write_text(json.dumps(config, indent=2) + "\n")
