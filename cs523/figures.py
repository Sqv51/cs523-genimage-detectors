"""Plot detector metrics and inspect paired errors from saved predictions."""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from cs523.images import ImageRows
from cs523.manifest import read_manifest


CONDITION_LABELS = {
    "clean": "Clean", "jpeg75": "JPEG Q75", "jpeg50": "JPEG Q50",
    "blur": "Gaussian blur", "downsample": "Downsample",
}
GENERATOR_LABELS = {"sd14": "SD v1.4", "adm": "ADM", "biggan": "BigGAN", "midjourney": "Midjourney"}
MODEL_LABELS = {"fft": "FFT + SVM", "resnet": "ResNet-50", "clip": "CLIP + LR", "majority": "Majority"}
MODEL_COLORS = {"fft": "#227e9c", "resnet": "#bc572b", "clip": "#496c4b", "majority": "#787b83"}
METRIC_LABELS = {"balanced_accuracy": "Balanced accuracy", "roc_auc": "ROC-AUC"}
SPLIT_LABELS = {"validation": "Pilot validation", "test": "Final test"}
METRIC_FIELDS = ("split", "generator", "model", "seed", "condition", "n", *METRIC_LABELS)
ERROR_FIELDS = (
    "split", "generator", "model", "seed", "condition", "sample_id", "group_id", "label",
    "predicted_label", "positive_score", "error",
)


def read_rows(path, fields):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def read_metrics(path, split):
    metrics = {}
    for row in read_rows(path, METRIC_FIELDS):
        if row["split"] != split:
            continue
        generator, model, condition = (row[field] for field in ("generator", "model", "condition"))
        if generator not in GENERATOR_LABELS or model not in MODEL_LABELS or condition not in CONDITION_LABELS:
            raise ValueError(f"Unknown generator, model or condition in {path}: {(generator, model, condition)}")
        key = generator, model, int(row["seed"]), condition
        if key in metrics:
            raise ValueError(f"Duplicate metric row for {key} in {path}")
        row["n"] = int(row["n"])
        for metric in METRIC_LABELS:
            row[metric] = float(row[metric])
            if not 0 <= row[metric] <= 1:
                raise ValueError(f"Expected an unscaled {metric} in [0, 1] for {key}")
        metrics[key] = row
    if not metrics:
        raise ValueError(f"No {split} metric rows found in {path}")
    return metrics


def new_figure(figsize):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def save_figure(figure, path, private=False):
    if private:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".figure-", suffix=".png", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            figure.savefig(temporary, format="png", dpi=180)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        figure.savefig(path, format="png", dpi=240)
    print(path)


def grouped_metrics(metrics, models, categories, titles, get_category, output):
    grouped = defaultdict(list)
    for (generator, model, _, condition), row in metrics.items():
        category = get_category(generator, condition)
        if category is not None:
            grouped[model, category].append(row)
    figure = new_figure((10.4, 4.35))
    axes = figure.subplots(1, len(METRIC_LABELS), sharey=True)
    figure.suptitle(titles[0], fontsize=14, fontweight="bold")
    positions = np.arange(len(categories))
    width = 0.76 / len(models)
    has_variation = any(len(rows) > 1 for rows in grouped.values())
    handles = []
    for metric_index, (axis, (metric, label)) in enumerate(zip(axes, METRIC_LABELS.items())):
        for index, model in enumerate(models):
            offsets = positions + (index - (len(models) - 1) / 2) * width
            series = [[100 * row[metric] for row in grouped[model, category]] for category in categories]
            heights = [fmean(values) if values else np.nan for values in series]
            errors = [stdev(values) if len(values) > 1 else 0.0 for values in series]
            bars = axis.bar(
                offsets, heights, width, yerr=errors if has_variation else None,
                color=MODEL_COLORS[model], label=MODEL_LABELS[model],
                error_kw={"elinewidth": 0.9, "capsize": 2.5},
            )
            if metric_index == 0:
                handles.append(bars)
        axis.axhline(50, color="#777777", linewidth=1, linestyle="--", zorder=0)
        axis.set_title(label)
        axis.set_ylim(0, 106)
        axis.set_yticks((0, 25, 50, 75, 100))
        axis.set_xticks(positions, [titles[1][category] for category in categories], fontsize=9)
        axis.set_axisbelow(True)
        axis.yaxis.grid(color="#dfdfdf", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score (%)")
    legend_title = "Mean across seeds with SD whiskers" if has_variation else "Detector"
    figure.legend(handles=handles, loc="outside lower center", ncols=len(models), frameon=False, title=legend_title)
    save_figure(figure, output)


def shown_models(metrics):
    return [model for model in MODEL_LABELS if any(key[1] == model for key in metrics)]


def plot_validation(metrics, output_dir):
    conditions = [condition for condition in ("clean", "jpeg75") if any(key[3] == condition for key in metrics)]
    if not conditions:
        raise ValueError("Validation figure requires clean or JPEG Q75 metrics")
    grouped_metrics(
        metrics, shown_models(metrics), conditions,
        ("Pilot validation · SD v1.4", CONDITION_LABELS),
        lambda generator, condition: condition if generator == "sd14" and condition in conditions else None,
        output_dir / "validation_metrics.png",
    )


def plot_test(metrics, output_dir):
    generators = [generator for generator in GENERATOR_LABELS if any(
        key[0] == generator and key[3] == "clean" for key in metrics
    )]
    if not generators:
        raise ValueError("Final test figures require clean metrics")
    models = shown_models(metrics)
    grouped_metrics(
        metrics, models, generators, ("Final test · Clean cross-generator detection", GENERATOR_LABELS),
        lambda generator, condition: generator if condition == "clean" else None,
        output_dir / "test_generalization.png",
    )

    differences = defaultdict(list)
    for (generator, model, seed, condition), row in metrics.items():
        if condition == "clean":
            continue
        reference = metrics.get((generator, model, seed, "clean"))
        if reference is None or reference["n"] != row["n"]:
            raise ValueError(f"No matching clean cohort for {(generator, model, seed, condition)}")
        for metric in METRIC_LABELS:
            differences[generator, model, condition, metric].append(100 * (reference[metric] - row[metric]))
    if not differences:
        return

    conditions = [condition for condition in CONDITION_LABELS if condition != "clean" and any(
        key[2] == condition for key in differences
    )]
    groups = [(generator, model) for generator in generators for model in models if any(
        key[:2] == (generator, model) for key in differences
    )]
    matrices = []
    for metric in METRIC_LABELS:
        matrix = np.full((len(groups), len(conditions)), np.nan)
        for row_index, (generator, model) in enumerate(groups):
            for col_index, condition in enumerate(conditions):
                values = differences.get((generator, model, condition, metric))
                if values:
                    matrix[row_index, col_index] = fmean(values)
        matrices.append(matrix)
    largest = max(1, math.ceil(np.nanmax(np.abs(np.stack(matrices)))))
    figure = new_figure((11.6, max(4.0, 0.42 * len(groups) + 1.9)))
    axes = figure.subplots(1, len(METRIC_LABELS), sharey=True)
    figure.suptitle("Final test · Change under image corruption", fontsize=14, fontweight="bold")
    group_labels = [f"{GENERATOR_LABELS[generator]} · {MODEL_LABELS[model]}" for generator, model in groups]
    for axis, label, matrix in zip(axes, METRIC_LABELS.values(), matrices):
        heatmap = axis.imshow(matrix, vmin=-largest, vmax=largest, cmap="RdBu_r", aspect="auto")
        axis.set_title(label)
        axis.set_yticks(range(len(groups)), group_labels, fontsize=9)
        axis.set_xticks(range(len(conditions)), [CONDITION_LABELS[key] for key in conditions],
                        rotation=25, ha="right", fontsize=9)
        axis.tick_params(length=0)
        for (row_index, col_index), value in np.ndenumerate(matrix):
            missing = np.isnan(value)
            axis.text(
                col_index, row_index, "—" if missing else f"{value:+.1f}", ha="center", va="center",
                color="white" if not missing and abs(value) > 0.69 * largest else "#232323", fontsize=8,
            )
    figure.colorbar(heatmap, ax=list(axes), shrink=0.75, label="Mean clean minus degraded (pp)")
    save_figure(figure, output_dir / "test_corruption.png")


def contact_sheet(args, metrics):
    matching = {key[2] for key in metrics if (key[0], key[1], key[3]) == (
        args.error_generator, args.error_model, args.error_condition,
    )}
    if not matching:
        raise ValueError("The requested error cohort has no saved evaluation metrics")
    seed = args.error_seed if args.error_seed is not None else min(matching)
    key = args.error_generator, args.error_model, seed
    if (*key, args.error_condition) not in metrics or (*key, "clean") not in metrics:
        raise ValueError(f"Both clean and {args.error_condition} results must exist for {key}")

    errors = [row for row in read_rows(args.errors, ERROR_FIELDS) if (
        row["split"], row["generator"], row["model"], int(row["seed"]), row["condition"]
    ) == (args.split, *key, args.error_condition)]
    selected = []
    for label, error in ((0, "false_positive"), (1, "false_negative")):
        candidates = [row for row in errors if row["error"] == error]
        candidates.sort(key=lambda row: (
            (-1 if label == 0 else 1) * float(row["positive_score"]), row["sample_id"],
        ))
        for row in candidates[: args.examples_per_error]:
            if (int(row["label"]), int(row["predicted_label"])) != (label, 1 - label):
                raise ValueError(f"Invalid labels for saved error {row['sample_id']}")
            selected.append(row)
    if not selected:
        print("No saved false positives or false negatives match the requested cohort.")
        return

    manifest = [row for row in read_manifest(args.manifest) if (
        row["split"], row["generator"],
    ) == (args.split, args.error_generator)]
    if any(len(manifest) != metrics[(*key, condition)]["n"] for condition in ("clean", args.error_condition)):
        raise ValueError(f"Manifest cohort count differs from saved metric counts for {key}")
    by_id = {row["sample_id"]: row for row in manifest}
    image_rows = []
    for error in selected:
        row = by_id.get(error["sample_id"])
        if row is None or (row["label"], row["group_id"]) != (int(error["label"]), error["group_id"]):
            raise ValueError(f"Saved error does not match its manifest metadata: {error['sample_id']}")
        image_rows.append(row)

    figure = new_figure((7.5, 2.75 * len(image_rows) + 1.1))
    axes = figure.subplots(len(image_rows), 2, squeeze=False)
    figure.suptitle(
        f"{SPLIT_LABELS[args.split]} · {GENERATOR_LABELS[args.error_generator]} · "
        f"{MODEL_LABELS[args.error_model]} · Seed {seed}\n"
        "Highest-scoring false positives and lowest-scoring false negatives",
        fontsize=12, fontweight="bold",
    )
    for column, condition in enumerate(("clean", args.error_condition)):
        dataset = ImageRows(image_rows, args.data_root, condition)
        for index, (axis_row, manifest_row, error) in enumerate(zip(axes, image_rows, selected)):
            axis = axis_row[column]
            rgb, label = dataset[index]
            axis.imshow(rgb)
            axis.set_axis_off()
            if column == 0:
                caption = (
                    f"Clean crop · {manifest_row['format']} {manifest_row['width']} × {manifest_row['height']} px\n"
                    f"ID {manifest_row['sample_id'][:16]}"
                )
            else:
                truth = "real" if label == 0 else "generated"
                predicted = "generated" if label == 0 else "real"
                caption = (f"{CONDITION_LABELS[condition]} · True {truth} → predicted {predicted}\n"
                           f"Generated-class score {float(error['positive_score']):.4f}")
            axis.set_title(caption, fontsize=9)
    figure.supxlabel(
        "GenImage (Zhu et al., 2023) · CC BY-NC-SA 4.0 and upstream dataset terms · Project research use",
        fontsize=8,
    )
    path = args.output_dir / (
        f"{args.split}_{args.error_generator}_{args.error_model}_{seed}_{args.error_condition}_failures.png"
    )
    save_figure(figure, path, private=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path, help="Input metrics.csv from cs523.report.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for PNG figures.")
    parser.add_argument("--split", choices=tuple(SPLIT_LABELS), default="validation", help="Evaluation stage to plot.")
    parser.add_argument("--errors", type=Path, help="Saved errors.csv. Enables the private failure contact sheet.")
    parser.add_argument("--manifest", type=Path, help="Image manifest for the selected evaluation stage.")
    parser.add_argument("--data-root", type=Path, help="Root of the manifest's relative image paths.")
    parser.add_argument("--error-generator", choices=tuple(GENERATOR_LABELS), default="sd14")
    parser.add_argument("--error-model", choices=("fft", "resnet", "clip"), default="fft")
    parser.add_argument("--error-seed", type=int, help="Training seed for examples. Defaults to the lowest evaluated seed.")
    parser.add_argument("--error-condition", choices=tuple(CONDITION_LABELS)[1:], default="jpeg75")
    parser.add_argument("--examples-per-error", type=int, choices=range(1, 6), default=2)
    args = parser.parse_args()
    supplied = [args.errors is not None, args.manifest is not None, args.data_root is not None]
    if any(supplied) and not all(supplied):
        parser.error("--errors, --manifest and --data-root must be supplied together")
    try:
        metrics = read_metrics(args.metrics, args.split)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cache = Path(os.environ.get("MPLCONFIGDIR", Path.cwd() / ".cache" / "matplotlib"))
        cache.mkdir(parents=True, exist_ok=True)
        if not os.access(cache, os.W_OK):
            raise ValueError(f"Matplotlib cache is not writable: {cache}")
        os.environ["MPLCONFIGDIR"] = str(cache.resolve())
        if args.split == "validation":
            plot_validation(metrics, args.output_dir)
        else:
            plot_test(metrics, args.output_dir)
        if args.errors is not None:
            contact_sheet(args, metrics)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
