"""Estimate the CS523 main run and optionally time a short validation preflight."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import random


MODELS = ("fft", "resnet", "clip")
GPU_SCENARIOS = {"resnet": (100, 350), "clip": (100, 300)}
OVERHEAD_MINUTES = (10, 30)
PILOT_PER_LABEL = 48
RATE_COLUMN = "validation_feature_or_inference_examples_per_second"


def workload(manifest, config):
    with manifest.open(newline="", encoding="utf-8") as handle:
        counts = Counter(row["split"] for row in csv.DictReader(handle))
    if not all(counts[split] for split in ("train", "validation", "test")):
        raise ValueError("ETA needs a main manifest with train, validation, and test images.")
    conditions = config["conditions"]
    methods = [model for model in MODELS if model in config["methods"]]
    if not methods or "clean" not in conditions or not config["seeds"]:
        raise ValueError("ETA needs an image-based method, a clean condition, and at least one seed.")

    fit, test = {}, {}
    for method in methods:
        # ResNet extracts both train and validation backbones and then scores
        # validation again for each configured seed. FFT and CLIP run once.
        copies = len(config["seeds"]) if method == "resnet" else 1
        validation = counts["validation"] * (2 if method == "resnet" else 1)
        fit[method, "clean"] = (counts["train"] + validation) * copies
        for condition in conditions:
            test[method, condition] = counts["test"] * copies
    return fit, test


def scenario_rates(work, pilot_report):
    if any(method == "fft" for method, _ in work):
        with pilot_report.open(newline="", encoding="utf-8") as handle:
            fft_rates = {
                row["condition"]: float(row[RATE_COLUMN])
                for row in csv.DictReader(handle)
                if row["model"] == "fft"
            }
        if not fft_rates:
            raise ValueError(f"No FFT throughput in {pilot_report}.")
        print(
            "ETA scenario rates are in decoded images/s. FFT uses castWave CPU pilot rates "
            "with a 0.8–1.1× allowance.",
            flush=True,
        )
    scenarios = {}
    for method, condition in work:
        if method == "fft":
            rate = fft_rates.get(condition, min(fft_rates.values()))
            scenarios[method, condition] = (rate * 0.8, rate * 1.1)
        else:
            low, high = GPU_SCENARIOS[method]
            scenarios[method, condition] = low, high
    for method, (low, high) in GPU_SCENARIOS.items():
        if any(candidate == method for candidate, _ in work):
            print(f"ETA {method} GPU throughput assumption: {low}–{high} images/s.", flush=True)
    return scenarios


def benchmark_rates(work, config, args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from threadpoolctl import threadpool_limits

    from .manifest import read_manifest
    from .models import _resnet, extract_features, load_resnet, make_feature_extractor, predict_resnet

    torch.set_num_threads(args.cpu_threads)
    by_label = {0: [], 1: []}
    for row in read_manifest(args.pilot_dir / "manifest.csv"):
        if row["split"] == "validation":
            by_label[row["label"]].append(row)
    count = min(PILOT_PER_LABEL, *(len(rows) for rows in by_label.values()))
    if count == 0:
        raise ValueError("ETA benchmark needs both classes in pilot validation.")
    rng = random.Random(42)
    rows = [row for group in by_label.values() for row in rng.sample(group, count)]
    rng.shuffle(rows)

    batch_size = config["batch_size"]
    settings = {"batch_size": batch_size, "workers": args.workers}
    print(
        f"ETA preflight: timing {len(rows)} real pilot validation images per condition "
        f"with batch size {batch_size} and {args.workers} workers.",
        flush=True,
    )
    rates = {}
    with threadpool_limits(limits=args.cpu_threads):
        for method in MODELS:
            conditions = [condition for condition in config["conditions"] if (method, condition) in work]
            if not conditions:
                continue
            if method == "resnet":
                checkpoint = args.pilot_dir / "models" / "resnet-42.pt"
                if checkpoint.is_file():
                    model = load_resnet(checkpoint, device=args.device)
                else:
                    model = _resnet(torch, pretrained=True).to(args.device)
                    print("ETA ResNet timing uses the pinned ImageNet backbone.", flush=True)
                predict_resnet(
                    model, rows[:batch_size], args.pilot_data_root, "clean", device=args.device, **settings
                )
                for condition in conditions:
                    _, _, timing = predict_resnet(
                        model, rows, args.pilot_data_root, condition, device=args.device, **settings
                    )
                    rates[method, condition] = timing["examples_per_second"]
                del model
            else:
                extractor = make_feature_extractor(method, device=args.device)
                extract_features(extractor, rows[:batch_size], args.pilot_data_root, "clean", **settings)
                for condition in conditions:
                    _, timing = extract_features(extractor, rows, args.pilot_data_root, condition, **settings)
                    rates[method, condition] = timing["examples_per_second"]
                del extractor
            measured = ", ".join(f"{item} {rates[method, item]:.0f}" for item in conditions)
            print(f"ETA measured {method} decoded images/s: {measured}.", flush=True)
    return rates


def duration(work, rates):
    lower = sum(count / rates[key][1] for key, count in work.items()) / 60
    upper = sum(count / rates[key][0] for key, count in work.items()) / 60
    return lower, upper


def minutes(bounds):
    return f"{math.floor(bounds[0])}–{math.ceil(bounds[1])} min"


def print_estimate(fit, test, rates, measured_device=None):
    fit_time = duration(fit, rates)
    test_time = duration(test, rates)
    total = tuple(sum(terms) for terms in zip(fit_time, test_time, OVERHEAD_MINUTES, strict=True))
    for method in MODELS:
        if (method, "clean") in fit:
            n_test = sum(count for (name, _), count in test.items() if name == method)
            print(f"ETA workload {method}: {fit[method, 'clean']:,} fit and {n_test:,} test image passes.")
    print(f"ETA fit traversal: {minutes(fit_time)}.", flush=True)
    print(f"ETA held-out evaluation traversal: {minutes(test_time)}.", flush=True)
    print(f"ETA extra budget for fitting, output, and bootstrap report: {minutes(OVERHEAD_MINUTES)}.", flush=True)
    if measured_device is not None and not measured_device.startswith("cuda"):
        print(f"ETA full run on {measured_device}: {minutes(total)}.", flush=True)
    else:
        print(f"ETA full run after GPU allocation: {minutes(total)}. GPU wait time is unknown.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/main/manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("artifacts/pilot"))
    parser.add_argument("--pilot-data-root", type=Path, default=Path("data/genimage-pilot"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--benchmark", action="store_true", help="Measure the allocated device on pilot validation.")
    args = parser.parse_args(argv)
    if args.workers < 0 or args.cpu_threads < 1:
        parser.error("--workers must be nonnegative and --cpu-threads must be positive.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    fit, test = workload(args.manifest, config)
    work = fit.keys() | test.keys()
    if args.benchmark:
        rates = benchmark_rates(work, config, args)
        print(
            "ETA extrapolates warm pilot throughput with a 0.65–1.15× allowance for data and load variation.",
            flush=True,
        )
        scenarios = {key: (rate * 0.65, rate * 1.15) for key, rate in rates.items()}
    else:
        scenarios = scenario_rates(work, args.pilot_dir / "report" / "compute.csv")
    print_estimate(fit, test, scenarios, args.device if args.benchmark else None)


if __name__ == "__main__":
    main()
