"""Read-only inspection of the five external ONNX/CSV fixtures."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import onnx


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value_info(info):
    typ = info.type
    if typ.HasField("tensor_type"):
        tensor = typ.tensor_type
        return {"name": info.name, "kind": "tensor", "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
                "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param if d.HasField("dim_param") else None
                          for d in tensor.shape.dim]}
    return {"name": info.name, "kind": str(typ).strip()}


def inspect_pair(folder):
    model_path = next(folder.glob("*.onnx"))
    csv_path = next(folder.glob("*.csv"))
    try:
        model = onnx.load(str(model_path), load_external_data=False)
        try:
            onnx.checker.check_model(model)
            checker = "valid"
        except Exception as exc:
            checker = f"invalid: {exc}"
    except Exception as exc:
        model = None
        checker = f"unreadable: {type(exc).__name__}: {exc}"
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        head = next(reader)
        first = next(reader)
        rows = [first, *reader]
    widths = Counter(map(len, rows))
    columns = [dict(name=name, missing=sum(not r[i].strip() for r in rows if i < len(r)),
                    sample_values=list(dict.fromkeys(r[i] for r in rows[:100] if i < len(r)))[:8],
                    unique_count=len({r[i] for r in rows if i < len(r)})) for i, name in enumerate(head)]
    for i, column in enumerate(columns):
        values = [r[i] for r in rows if i < len(r) and r[i].strip()]
        try:
            for value in values:
                int(value)
            column["inferred_dtype"] = "int64"
        except ValueError:
            try:
                for value in values:
                    float(value)
                column["inferred_dtype"] = "float64"
            except ValueError:
                column["inferred_dtype"] = "string"
        if column["name"] in {"target", "species", "letter", "split"}:
            column["value_counts"] = dict(sorted(Counter(values).items()))
    return {"model": model_path.name, "model_bytes": model_path.stat().st_size, "model_sha256": sha256(model_path),
            "dataset": csv_path.name, "dataset_bytes": csv_path.stat().st_size, "dataset_sha256": sha256(csv_path),
            "onnx_checker": checker, "ir_version": model.ir_version if model else None,
            "opsets": [{"domain": o.domain, "version": o.version} for o in model.opset_import] if model else [],
            "inputs": [value_info(x) for x in model.graph.input] if model else [], "outputs": [value_info(x) for x in model.graph.output] if model else [],
            "operators": dict(Counter((n.domain or "ai.onnx") + ":" + n.op_type for n in model.graph.node)) if model else {},
            "node_tail": [{"name": n.name, "op": n.op_type, "inputs": list(n.input), "outputs": list(n.output)} for n in model.graph.node[-5:]] if model else [],
            "initializers": len(model.graph.initializer) if model else None, "row_count": len(rows), "csv_widths": dict(widths),
            "columns": columns, "first_row": first}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps([inspect_pair(p) for p in sorted(root.iterdir()) if p.is_dir()], indent=2))
