"""Stage a deterministic stratified validation subset from the existing tensor stream.

This preserves the independent preprocessing output and keeps every selected
image disjoint from the train-only calibration manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SAMPLE_BYTES = 3 * 224 * 224 * 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = list(csv.DictReader((args.staging / "validation-images.csv").open(newline="", encoding="utf-8")))
    by_class: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_class[row["synset"]].append(index)
    rng = random.Random(args.seed)
    selected = []
    for synset in sorted(by_class):
        population = by_class[synset]
        if 0 in population:
            # Keep the first full-validation tensor as the benchmark input so
            # the candidate timing workload matches the existing full runs.
            selected.extend([0, *rng.sample(population[1:], args.per_class - 1)])
        else:
            selected.extend(rng.sample(population, args.per_class))
    chosen = sorted(selected)
    args.output.mkdir(parents=True, exist_ok=True)
    input_path = args.output / "validation-input-0.bin"
    labels_path = args.output / "validation-labels-u32.bin"
    source_inputs = args.staging / "validation-input-0.bin"
    source_labels = args.staging / "validation-labels-u32.bin"
    with source_inputs.open("rb") as source, source_labels.open("rb") as labels, input_path.open("wb") as target, labels_path.open("wb") as label_target:
        for index in chosen:
            source.seek(index * SAMPLE_BYTES)
            target.write(source.read(SAMPLE_BYTES))
            labels.seek(index * 4)
            label_target.write(labels.read(4))
    with (args.output / "validation-images.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["image_path", "synset", "imagenet_index"])
        writer.writeheader()
        writer.writerows(rows[index] for index in chosen)
    manifest = json.loads((args.staging / "validation-manifest.json").read_text(encoding="utf-8"))
    stream = manifest["stream"]
    stream["sample_count"] = len(chosen)
    stream["inputs"][0]["sha256"] = sha256(input_path)
    stream["labels_sha256"] = sha256(labels_path)
    (args.output / "validation-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"selected {len(chosen)} held-out images; manifest {args.output / 'validation-manifest.json'}")


if __name__ == "__main__":
    main()
