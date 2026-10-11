"""Train distinct, reproducible replacement classifiers from the supplied CSVs.

These models are never represented as repairs of the corrupted original ONNX files.
Requires numpy, pandas, scikit-learn, skl2onnx, and onnx in the Python environment.
Usage: python train_replacements.py FIXTURE_ROOT OUTPUT_DIR
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


SEED = 42
FILES = {
    "digits": "digits.csv", "iris": "iris.csv", "letter": "letter_recognition.csv",
    "pendigits": "pendigits.csv", "tinyshakespeare": "tinyshakespeare_windows.csv",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root, output = map(Path, sys.argv[1:3])
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, filename in FILES.items():
        source = root / name / filename
        frame = pd.read_csv(source)
        features = [c for c in frame if c != "target" and c not in {"species", "letter", "split"}]
        if name in {"pendigits", "tinyshakespeare"}:
            train = frame[frame["split"] == "train"]
            holdout = frame[frame["split"] == ("test" if name == "pendigits" else "val")]
        else:
            train, holdout = train_test_split(frame, test_size=0.25, random_state=SEED,
                                              stratify=frame["target"])
        observed_classes = sorted(map(int, train["target"].unique()))
        unseen_holdout = int((~holdout["target"].isin(observed_classes)).sum())
        holdout = holdout[holdout["target"].isin(observed_classes)].copy()
        class_to_index = {label: index for index, label in enumerate(observed_classes)}
        train = train.copy()
        train["target"] = train["target"].map(class_to_index)
        holdout["target"] = holdout["target"].map(class_to_index)
        # A fresh model is trained only on train. The holdout is split into
        # disjoint quantization calibration and final evaluation partitions.
        calibration, evaluation = train_test_split(holdout, test_size=0.75, random_state=SEED)
        holdout[[*features, "target"]].to_csv(output / f"{name}_holdout.csv", index=False)
        x_train = train[features].to_numpy(dtype=np.float32)
        y_train = train["target"].to_numpy(dtype=np.int64)
        if name in {"digits", "iris", "tinyshakespeare"}:
            estimator = RandomForestClassifier(n_estimators=32 if name != "tinyshakespeare" else 12,
                                               max_depth=12 if name != "iris" else 8,
                                               n_jobs=1, random_state=SEED)
        else:
            estimator = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80, early_stopping=True,
                n_iter_no_change=8, random_state=SEED))
        estimator.fit(x_train, y_train)
        graph = convert_sklearn(estimator, initial_types=[("input", FloatTensorType([None, len(features)]))],
                                options={"zipmap": False}, target_opset={"": 17, "ai.onnx.ml": 3})
        model_path = output / f"{name}_replacement.onnx"
        model_path.write_bytes(graph.SerializeToString())
        for label, subset in [("calibration", calibration), ("evaluation", evaluation)]:
            subset[[*features, "target"]].to_csv(output / f"{name}_{label}.csv", index=False)
        records.append({"name": name, "source_sha256": digest(source), "model_sha256": digest(model_path),
                        "model_bytes": model_path.stat().st_size, "features": features,
                        "train_rows": len(train), "calibration_rows": len(calibration),
                        "evaluation_rows": len(evaluation), "classes": observed_classes,
                        "unseen_holdout_rows_excluded": unseen_holdout,
                        "estimator": str(estimator), "model_path": model_path.name,
                        "holdout_csv": f"{name}_holdout.csv",
                        "evaluation_csv": f"{name}_evaluation.csv", "calibration_csv": f"{name}_calibration.csv"})
        print(name, len(train), len(calibration), len(evaluation), model_path.stat().st_size, flush=True)
    (output / "training.json").write_text(json.dumps({"seed": SEED, "records": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
