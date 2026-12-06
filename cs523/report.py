"""Summarize saved binary detector predictions without refitting models."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


PREDICTION_FIELDS = (
    "sample_id", "group_id", "generator", "split", "label", "model", "seed",
    "condition", "positive_score", "predicted_label",
)
COHORT_FIELDS = ("split", "generator", "model", "seed", "condition")
METRICS = ("balanced_accuracy", "accuracy", "precision", "recall", "f1", "roc_auc")
CI_METRICS = ("balanced_accuracy", "roc_auc")
CI_FIELDS = tuple(f"{metric}_ci_{edge}" for metric in CI_METRICS for edge in ("low", "high"))
METRIC_FIELDS = (*COHORT_FIELDS, "n", *METRICS, "tn", "fp", "fn", "tp", *CI_FIELDS)
DIFFERENCE_FIELDS = (
    "kind", "split", "model", "seed", "reference_generator", "comparison_generator",
    "comparison_condition", "metric", "difference_pp", "ci_low_pp", "ci_high_pp",
)
SEED_FIELDS = (
    "split", "generator", "model", "condition", "metric", "n_seeds", "seeds", "mean", "std",
)
CONDITIONS = ("clean", "jpeg75", "jpeg50", "blur", "downsample")


@dataclass(frozen=True)
class Prediction:
    group_id: str
    label: int
    score: float
    predicted_label: int


def load_predictions(paths: list[Path]) -> dict:
    cohorts = defaultdict(dict)
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = set(PREDICTION_FIELDS) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
            for row in reader:
                try:
                    if any(not row[field] or not row[field].strip() for field in PREDICTION_FIELDS):
                        raise ValueError("required prediction field is empty")
                    split, generator, model, seed, condition = (row[field] for field in COHORT_FIELDS)
                    seed = int(seed)
                    if split not in {"validation", "test"}:
                        raise ValueError(f"invalid split {split!r}")
                    if condition not in CONDITIONS:
                        raise ValueError(f"invalid condition {condition!r}")
                    label, predicted = int(row["label"]), int(row["predicted_label"])
                    if label not in (0, 1) or predicted not in (0, 1):
                        raise ValueError("labels must be 0 or 1")
                    score = float(row["positive_score"])
                    if not np.isfinite(score):
                        raise ValueError("positive score must be finite")
                    cohort = cohorts[split, generator, model, seed, condition]
                    sample_id = row["sample_id"]
                    if sample_id in cohort:
                        raise ValueError(f"duplicate sample ID {sample_id!r} in one cohort")
                    cohort[sample_id] = Prediction(row["group_id"], label, score, predicted)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if not cohorts:
        raise ValueError("no predictions were found")

    expected = {}
    sample_metadata = {}
    group_splits = {}
    for key, cohort in sorted(cohorts.items()):
        split, generator, model, seed, condition = key
        metadata = {sample_id: (row.label, row.group_id) for sample_id, row in cohort.items()}
        if {label for label, _ in metadata.values()} != {0, 1}:
            raise ValueError(f"both label classes are required for {key}")
        if expected.setdefault((split, generator), metadata) != metadata:
            raise ValueError(f"sample IDs, labels or group IDs differ within {split}/{generator}: {key}")
        if (split, generator, model, seed, "clean") not in cohorts:
            raise ValueError(f"missing clean predictions for {key}")
        for sample_id, (label, group_id) in metadata.items():
            identity = split, generator, label, group_id
            if sample_metadata.setdefault(sample_id, identity) != identity:
                raise ValueError(f"sample ID {sample_id!r} has conflicting metadata")
            if group_splits.setdefault(group_id, split) != split:
                raise ValueError(f"original group {group_id!r} appears in validation and test")
    return dict(cohorts)


def metric_values(labels: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> dict:
    tn, fp, fn, tp = (int(value) for value in np.bincount(2 * labels + predicted, minlength=4))
    recall = tp / (tp + fn)
    return {
        "n": len(labels),
        "balanced_accuracy": (recall + tn / (tn + fp)) / 2,
        "accuracy": (tn + tp) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def bootstrap_values(
    labels: np.ndarray, group_ids: list[str], scores: dict, predictions: dict, draws: int, seed: int,
) -> dict:
    """Draw original groups by label once per iteration for every condition."""
    group_labels = {}
    for group_id, label in zip(group_ids, labels):
        if group_labels.setdefault(group_id, label) != label:
            raise ValueError(f"bootstrap group {group_id!r} spans both label classes")

    groups_by_class = []
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        unique_groups, inverse = np.unique([group_ids[index] for index in indices], return_inverse=True)
        groups_by_class.append((indices, inverse, len(unique_groups)))

    correct = {condition: labels == predicted for condition, predicted in predictions.items()}
    result = {condition: {metric: np.empty(draws) for metric in CI_METRICS} for condition in scores}
    rng = np.random.default_rng(seed)
    weights = np.zeros(len(labels), dtype=np.int64)
    for draw in range(draws):
        for indices, inverse, group_count in groups_by_class:
            sampled = rng.integers(0, group_count, group_count)
            weights[indices] = np.bincount(sampled, minlength=group_count)[inverse]
        for condition, condition_scores in scores.items():
            result[condition]["balanced_accuracy"][draw] = np.mean([
                np.average(correct[condition][indices], weights=weights[indices])
                for indices, _, _ in groups_by_class
            ])
            result[condition]["roc_auc"][draw] = roc_auc_score(labels, condition_scores, sample_weight=weights)
    return result


def summarize(cohorts: dict, draws: int, bootstrap_seed: int) -> tuple[list, list, list]:
    by_run = defaultdict(dict)
    for (*run, condition), cohort in cohorts.items():
        by_run[tuple(run)][condition] = cohort

    metrics, differences, errors = [], [], []
    for run, conditions in sorted(by_run.items()):
        split, generator, model, seed = run
        clean_cohort = conditions["clean"]
        sample_ids = sorted(clean_cohort)
        labels = np.array([clean_cohort[sample_id].label for sample_id in sample_ids])
        group_ids = [clean_cohort[sample_id].group_id for sample_id in sample_ids]
        keys = [condition for condition in CONDITIONS if condition in conditions]
        scores = {key: np.array([conditions[key][sample_id].score for sample_id in sample_ids]) for key in keys}
        predicted = {
            key: np.array([conditions[key][sample_id].predicted_label for sample_id in sample_ids]) for key in keys
        }
        samples = bootstrap_values(labels, group_ids, scores, predicted, draws, bootstrap_seed) if draws else {}
        clean = None
        for condition in keys:
            metadata = dict(zip(COHORT_FIELDS, (*run, condition)))
            values = metric_values(labels, scores[condition], predicted[condition])
            row = {**metadata, **values}
            if samples:
                for metric in CI_METRICS:
                    low, high = np.quantile(samples[condition][metric], [0.025, 0.975])
                    row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = low, high
            metrics.append(row)

            for label, error in ((0, "false_positive"), (1, "false_negative")):
                misclassified = np.flatnonzero((labels == label) & (predicted[condition] != label))
                ordered = sorted(misclassified, key=lambda index: scores[condition][index], reverse=label == 0)
                for index in ordered[:5]:
                    errors.append({
                        **metadata, "error": error, "sample_id": sample_ids[index], "group_id": group_ids[index],
                        "label": label, "predicted_label": int(predicted[condition][index]),
                        "positive_score": float(scores[condition][index]),
                    })

            if condition == "clean":
                clean = values
                continue
            for metric in METRICS:
                difference = {
                    "kind": "corruption_drop", "split": split, "model": model, "seed": seed,
                    "reference_generator": generator, "comparison_generator": generator,
                    "comparison_condition": condition, "metric": metric,
                    "difference_pp": 100 * (clean[metric] - values[metric]),
                }
                if samples and metric in CI_METRICS:
                    paired = samples["clean"][metric] - samples[condition][metric]
                    low, high = np.quantile(paired, [0.025, 0.975])
                    difference["ci_low_pp"], difference["ci_high_pp"] = 100 * low, 100 * high
                differences.append(difference)

    sd14_test = {
        (row["model"], row["seed"]): row for row in metrics
        if (row["split"], row["generator"], row["condition"]) == ("test", "sd14", "clean")
    }
    for row in metrics:
        split, generator, model, seed, condition = (row[field] for field in COHORT_FIELDS)
        reference = sd14_test.get((model, seed))
        if split != "test" or generator == "sd14" or condition != "clean" or reference is None:
            continue
        for metric in METRICS:
            differences.append({
                "kind": "generalization_gap", "split": split, "model": model, "seed": seed,
                "reference_generator": "sd14", "comparison_generator": generator,
                "comparison_condition": condition, "metric": metric,
                "difference_pp": 100 * (reference[metric] - row[metric]),
            })
    return metrics, differences, errors


def seed_summary(metrics: list, cohorts: dict) -> list:
    grouped = defaultdict(list)
    for row in metrics:
        grouped[tuple(row[field] for field in ("split", "generator", "model", "condition"))].append(row)
    rows = []
    for (split, generator, model, condition), runs in sorted(grouped.items()):
        if model in {"fft", "clip", "majority"} and len(runs) > 1:
            distinct_cohorts, distinct_runs = [], []
            for run in runs:
                cohort = cohorts[split, generator, model, run["seed"], condition]
                if cohort not in distinct_cohorts:
                    distinct_cohorts.append(cohort)
                    distinct_runs.append(run)
            runs = distinct_runs
        for metric in METRICS:
            values = [row[metric] for row in runs]
            rows.append({
                "split": split, "generator": generator, "model": model, "condition": condition,
                "metric": metric, "n_seeds": len(runs), "seeds": ",".join(str(row["seed"]) for row in runs),
                "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(runs) > 1 else "",
            })
    return rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(columns: tuple[str, ...], rows) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (columns, ("---",) * len(columns), *rows)]


def write_markdown(path: Path, metrics: list, differences: list, seeds: list, draws: int, seed: int) -> None:
    heading = "# GenImage detector results"
    notes = [
        "Metrics are percentages. Differences are clean reference minus comparison in percentage points (pp).",
        "Precision, recall, F1 and ROC-AUC use generated images as the positive class.",
        "Confusion matrix entries are TN, FP, FN and TP in row-major order.",
    ]
    if draws:
        notes.append(
            f"95% percentile intervals use {draws} bootstrap draws with seed {seed}. Each generator and split "
            "resamples original groups within each label and retains all member IDs. Corruption intervals use "
            "the same draw for clean and degraded originals. Generator results use separate samples, and "
            "seed standard deviations measure variation across training runs."
        )
    metric_columns = ("Generator", "Method", "Seed", "Condition", "N", "Balanced accuracy", "Accuracy",
                      "Precision", "Recall", "F1", "ROC-AUC", "TN / FP / FN / TP")
    sections = [heading, " ".join(notes)]
    for split, title in (("validation", "Pilot validation"), ("test", "Final test")):
        selected = [row for row in metrics if row["split"] == split]
        if not selected:
            continue
        formatted = []
        for row in selected:
            display = []
            for metric in METRICS:
                value = f"{100 * row[metric]:.2f}"
                if f"{metric}_ci_low" in row:
                    value += f" [{100 * row[f'{metric}_ci_low']:.2f}, {100 * row[f'{metric}_ci_high']:.2f}]"
                display.append(value)
            formatted.append((
                *(str(row[field]) for field in ("generator", "model", "seed", "condition", "n")), *display,
                " / ".join(str(row[field]) for field in ("tn", "fp", "fn", "tp")),
            ))
        sections.extend((f"## {title}", "\n".join(markdown_table(metric_columns, formatted))))
    if differences:
        sections.extend(("## Generalization gaps and corruption drops", "\n".join(markdown_table(
            ("Split", "Comparison", "Method", "Seed", "Clean generator", "Other generator", "Condition",
             "Metric", "Difference (pp)", "Paired 95% CI (pp)"),
            [(
                *(str(row[field]) for field in (
                    "split", "kind", "model", "seed", "reference_generator", "comparison_generator",
                    "comparison_condition", "metric",
                )),
                f"{row['difference_pp']:.2f}",
                f"[{row['ci_low_pp']:.2f}, {row['ci_high_pp']:.2f}]" if "ci_low_pp" in row else "",
            ) for row in differences],
        ))))
    multiple_seeds = [row for row in seeds if row["n_seeds"] > 1]
    if multiple_seeds:
        sections.extend(("## Variation across seeds", "\n".join(markdown_table(
            ("Split", "Generator", "Method", "Condition", "Metric", "Seeds", "Mean (%)", "SD (pp)"),
            [(
                *(str(row[field]) for field in ("split", "generator", "model", "condition", "metric", "seeds")),
                f"{100 * row['mean']:.2f}", f"{100 * row['std']:.2f}",
            ) for row in multiple_seeds],
        ))))
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def paired_transitions(cohorts):
    rows = []
    for key, degraded in sorted(cohorts.items()):
        if key[-1] == "clean":
            continue
        clean = cohorts[(*key[:-1], "clean")]
        counts = Counter(
            (row.label, clean[sample_id].predicted_label, row.predicted_label)
            for sample_id, row in degraded.items()
        )
        for label in (0, 1):
            rows.append({
                **dict(zip(COHORT_FIELDS, key)),
                "true_label": label,
                **{
                    f"clean_{before}_degraded_{after}": counts[label, before, after]
                    for before in (0, 1) for after in (0, 1)
                },
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, nargs="+", type=Path, help="Saved prediction CSV files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the report and CSV tables.")
    parser.add_argument("--bootstrap", type=int, default=0, help="Number of stratified bootstrap draws (0 skips CIs).")
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="Random seed for bootstrap resampling.")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.bootstrap_seed < 0:
        parser.error("bootstrap draws and seed must be nonnegative")
    try:
        cohorts = load_predictions(args.predictions)
        metrics, differences, errors = summarize(cohorts, args.bootstrap, args.bootstrap_seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    seeds = seed_summary(metrics, cohorts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "metrics.csv", METRIC_FIELDS, metrics)
    write_csv(args.output_dir / "differences.csv", DIFFERENCE_FIELDS, differences)
    write_csv(args.output_dir / "paired_transitions.csv", (
        *COHORT_FIELDS, "true_label", "clean_0_degraded_0", "clean_0_degraded_1",
        "clean_1_degraded_0", "clean_1_degraded_1",
    ), paired_transitions(cohorts))
    write_csv(args.output_dir / "seed_summary.csv", SEED_FIELDS, seeds)
    write_csv(args.output_dir / "errors.csv", (
        *COHORT_FIELDS, "error", "sample_id", "group_id", "label", "predicted_label", "positive_score",
    ), errors)
    write_markdown(args.output_dir / "report.md", metrics, differences, seeds, args.bootstrap, args.bootstrap_seed)


if __name__ == "__main__":
    main()
