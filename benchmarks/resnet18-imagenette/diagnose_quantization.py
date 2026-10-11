"""Reproduce a static quantizer failure with the staged calibration tensors."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static


class Reader:
    def __init__(self, root: Path, rows: list[dict]):
        self.root = root
        self.rows = iter(rows)

    def get_next(self):
        sample = next(self.rows, None)
        if sample is None:
            return None
        path = self.root / sample["inputs"]["data"]["path"]
        return {"data": np.fromfile(path, dtype="<f4").reshape(1, 3, 224, 224)}

    def rewind(self):
        raise RuntimeError("rewind is unsupported")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--format", choices=["QDQ", "QOperator"], required=True)
    args = parser.parse_args()
    contract = json.loads((args.staging / "calibration-contract.json").read_text())
    rows = contract["samples"]
    try:
        quantize_static(str(args.model), str(args.staging / f"diagnostic-{args.format}.onnx"), Reader(args.staging, rows),
                        quant_format=getattr(QuantFormat, args.format), activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
                        calibrate_method=CalibrationMethod.MinMax)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
