"""Measure source-metadata associations using only SD v1.4 train and validation."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .manifest import read_manifest
from .report import metric_values


def compare(train, validation, feature, category):
    counts = {
        name: defaultdict(Counter) for name in ("train", "validation")
    }
    for name, rows in (("train", train), ("validation", validation)):
        for row in rows:
            counts[name][category(row)][row["label"]] += 1

    train_categories = counts["train"]
    positive_rates = {
        key: labels[1] / labels.total() for key, labels in train_categories.items()
    }
    prior = sum(row["label"] for row in train) / len(train)
    scores = np.asarray([
        positive_rates.get(category(row), prior) for row in validation
    ])
    labels = np.asarray([row["label"] for row in validation])
    stats = metric_values(labels, scores, (scores > 0.5).astype(int))
    return {
        "feature": feature,
        "split": "validation",
        "generator": "sd14",
        "train_examples": len(train),
        **stats,
        **{
            f"{name}_category_label_counts": json.dumps(values, sort_keys=True)
            for name, values in counts.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclude-validation-ids-from", type=Path,
                        help="Exclude validation images seen anywhere in the supplied manifest.")
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    train = [row for row in rows if row["split"] == "train"]
    excluded = (
        {row["sample_id"] for row in read_manifest(args.exclude_validation_ids_from)}
        if args.exclude_validation_ids_from else set()
    )
    validation = [row for row in rows if row["split"] == "validation" and row["sample_id"] not in excluded]
    if any({row["label"] for row in split} != {0, 1} for split in (train, validation)):
        parser.error("Training and validation must each contain both labels.")
    metrics = [
        compare(train, validation, "source_format", lambda row: row["format"]),
        compare(train, validation, "original_512x512", lambda row: (
            "512x512" if row["width"] == row["height"] == 512 else "other"
        )),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for row in metrics:
        print(f"{row['feature']}: validation n={row['n']:,}, "
              f"balanced accuracy={row['balanced_accuracy']:.2%}, "
              f"ROC-AUC={row['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
