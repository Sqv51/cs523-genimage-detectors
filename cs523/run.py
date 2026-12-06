"""Train and evaluate the CS523 detectors on an audited GenImage manifest."""

import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .images import CONDITIONS
from .manifest import read_manifest
from .models import (
    extract_features,
    fit_feature_classifier,
    fit_resnet,
    load_resnet,
    make_feature_extractor,
    model_metadata,
    predict_feature_classifier,
    predict_resnet,
)

METHODS = ("fft", "resnet", "clip", "majority")
FIELDS = (
    "sample_id", "group_id", "generator", "split", "label", "model", "seed",
    "condition", "positive_score", "predicted_label",
)


def event(action, **details):
    print(json.dumps({"event": action, **details}, default=str, sort_keys=True), flush=True)


def atomic(path, callback):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        callback(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, details):
    atomic(path, lambda temporary: temporary.write_text(
        json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    ))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(value):
    return digest(json.dumps(value, sort_keys=True).encode("utf-8"))


def implementation():
    root = Path(__file__).parent
    return {
        name: digest((root / name).read_bytes())
        for name in ("run.py", "manifest.py", "models.py", "images.py")
    }


def get_protocol(args):
    path = args.output_dir / "protocol.json"
    manifest_hash = digest(args.manifest.read_bytes())
    versions = implementation()
    if args.stage == "test":
        if not path.is_file():
            raise ValueError("Run the fit stage before evaluating held-out partitions")
        protocol = json.loads(path.read_text(encoding="utf-8"))
        if protocol["fit_stage"] != "fit":
            raise ValueError("Held-out evaluation requires a protocol created with --stage fit")
        if protocol["manifest_sha256"] != manifest_hash or protocol["implementation"] != versions:
            raise ValueError("The manifest or model pipeline differs from the frozen protocol")
        return protocol
    protocol = {
        "fit_stage": args.stage,
        "manifest_sha256": manifest_hash,
        "implementation": versions,
        "methods": args.methods,
        "seeds": args.seeds,
        "conditions": args.conditions,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "specifications": {
            method: model_metadata(method)
            if method != "majority" else {
                "classifier": "Training majority; ties choose label 0",
                "positive_score": "Constant training fraction of label 1",
            }
            for method in args.methods
        },
    }
    if path.exists():
        if signature(json.loads(path.read_text(encoding="utf-8"))) != signature(protocol):
            raise ValueError(
                "This output directory has a different frozen protocol. Use a new output directory."
            )
    else:
        write_json(path, protocol)
    return protocol


def runtime(args):
    packages = {}
    for name in ("numpy", "pillow", "scikit-learn", "torch", "torchvision", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    details = {
        "host": platform.node(), "platform": platform.platform(),
        "processor": platform.processor(), "python": sys.executable, "packages": packages,
        "device": args.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "precision": "float32 model inference/training",
        "cpu_threads": args.cpu_threads, "workers": args.workers,
        "data_root": str(args.data_root.resolve()), "model_cache": str(args.weights_dir.resolve()),
    }
    if args.device.startswith("cuda"):
        import torch

        probe = torch.ones(1, device=args.device)
        if probe.item() != 1:
            raise RuntimeError("CUDA tensor probe returned an unexpected result")
        details["gpu"] = torch.cuda.get_device_name(probe.device)
        details["torch_cuda"] = torch.version.cuda
    return details


class FeatureCache:
    def __init__(self, args, protocol):
        self.args = args
        self.protocol = protocol
        self.extractors = {}

    def get(self, method, rows, condition):
        ids = [row["sample_id"] for row in rows]
        specification = self.protocol["specifications"][method]
        metadata = {
            "model": specification,
            "condition": condition,
            "source_id_digest": signature([
                (row["sample_id"], row["rgb_sha256"]) for row in rows
            ]),
            "implementation": self.protocol["implementation"],
            "device": "cpu" if method == "fft" else self.args.device,
            "features_dtype": "float32",
        }
        key = signature(metadata)
        path = self.args.output_dir / "features" / method / (key + ".npz")
        encoded_metadata = json.dumps(metadata, sort_keys=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                if cache["ids"].tolist() != ids or cache["metadata"].item() != encoded_metadata:
                    raise ValueError(f"Feature cache ID or metadata mismatch: {path}")
                features = cache["features"]
            expected = (len(ids), specification["feature_dimension"])
            if features.shape != expected or not np.isfinite(features).all():
                raise ValueError(f"Invalid cached features in {path}")
            event("reuse_features", method=method, condition=condition, count=len(ids), path=path)
            return features
        if method not in self.extractors:
            self.extractors[method] = make_feature_extractor(
                method, device=self.args.device, cache_dir=self.args.weights_dir,
            )
        features, timing = extract_features(
            self.extractors[method], rows, self.args.data_root, condition,
            batch_size=self.protocol["batch_size"], workers=self.args.workers,
        )

        def save(temporary):
            with temporary.open("wb") as handle:
                np.savez(handle, ids=np.asarray(ids), metadata=encoded_metadata, features=features)

        atomic(path, save)
        event("extract_features", method=method, condition=condition, path=path, **timing)
        write_json(path.with_suffix(".timing.json"), timing)
        return features


def estimator_for(method, train, seed, args, feature_cache, fit):
    path = args.output_dir / "models" / f"{method}-{seed}.joblib"
    if path.exists():
        return joblib.load(path)
    if not fit:
        raise FileNotFoundError(f"Missing fitted classifier {path}")
    features = feature_cache.get(method, train, "clean")
    start = perf_counter()
    estimator = fit_feature_classifier(
        method, features, [row["label"] for row in train], seed=seed,
    )
    elapsed = perf_counter() - start
    atomic(path, lambda temporary: joblib.dump(estimator, temporary))
    write_json(path.with_suffix(".timing.json"), {"classifier_fit_seconds": elapsed})
    event("fit_classifier", method=method, seed=seed, classifier_fit_seconds=elapsed)
    return estimator


def predictions_match(path, rows, method, seed, condition):
    with path.open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    expected = [
        tuple(str(row[key]) for key in FIELDS[:5]) + (method, str(seed), condition)
        for row in rows
    ]
    received = [tuple(row[key] for key in FIELDS[:8]) for row in saved]
    if expected != received:
        raise ValueError(f"Existing predictions do not match manifest IDs and metadata: {path}")
    if any(
        row["predicted_label"] not in {"0", "1"} or not np.isfinite(float(row["positive_score"]))
        for row in saved
    ):
        raise ValueError(f"Existing predictions contain invalid scores or labels: {path}")


def write_predictions(path, rows, method, seed, condition, scores, predicted):
    scores = np.asarray(scores)
    predicted = np.asarray(predicted)
    if (
        scores.shape != (len(rows),) or predicted.shape != scores.shape
        or not np.isfinite(scores).all() or not np.isin(predicted, (0, 1)).all()
    ):
        raise ValueError(f"Invalid prediction output for {method}/{condition}")

    def save(temporary):
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            for row, score, label in zip(rows, scores, predicted, strict=True):
                writer.writerow([
                    *(row[key] for key in FIELDS[:5]), method, seed,
                    condition, format(float(score), ".17g"), int(label),
                ])

    atomic(path, save)
    predictions_match(path, rows, method, seed, condition)


def run(args):
    rows = read_manifest(args.manifest)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if any({row["label"] for row in subset} != {0, 1} for subset in (train, validation)):
        raise ValueError("Training and validation must both contain both labels")
    protocol = get_protocol(args)
    details = runtime(args)
    write_json(args.output_dir / f"runtime-{args.stage}.json", details)
    event("runtime", **details)
    target_split = "test" if args.stage == "test" else "validation"
    cohorts = defaultdict(list)
    for row in rows:
        if row["split"] == target_split:
            cohorts[row["generator"]].append(row)
    if args.stage == "test" and set(cohorts) != {"sd14", "adm", "biggan", "midjourney"}:
        raise ValueError("Held-out manifest must contain all four requested generators")
    conditions = ("clean",) if args.stage == "fit" else protocol["conditions"]
    feature_cache = FeatureCache(args, protocol)
    for method in protocol["methods"]:
        seeds = protocol["seeds"] if method == "resnet" else protocol["seeds"][:1]
        for seed in seeds:
            checkpoint = args.output_dir / "models" / f"{method}-{seed}.pt"
            event("model_start", method=method, seed=seed, stage=args.stage)
            if method == "resnet":
                if args.stage == "test":
                    completed = checkpoint.with_suffix(".complete.json")
                    if not completed.is_file() or json.loads(
                        completed.read_text(encoding="utf-8")
                    )["protocol"] != signature(protocol):
                        raise ValueError(f"Missing completed ResNet fit for seed {seed}")
                    model = load_resnet(checkpoint, device=args.device)
                else:
                    model, timing = fit_resnet(
                        train, validation, args.data_root, seed=seed,
                        batch_size=protocol["batch_size"], epochs=protocol["epochs"],
                        learning_rate=protocol["learning_rate"], device=args.device,
                        workers=args.workers, cache_dir=args.weights_dir,
                        checkpoint_path=checkpoint, run_identity=signature(protocol),
                    )
                    write_json(checkpoint.with_suffix(".complete.json"), {
                        "protocol": signature(protocol), "timing": timing,
                    })
                    event("fit_resnet", method=method, seed=seed, **timing)
            if method in {"fft", "clip"}:
                estimator = estimator_for(
                    method, train, seed, args, feature_cache, args.stage != "test",
                )
            for generator, subset in cohorts.items():
                for condition in conditions:
                    path = args.output_dir / "predictions" / target_split / (
                        f"{generator}-{method}-{seed}-{condition}.csv"
                    )
                    if path.exists():
                        predictions_match(path, subset, method, seed, condition)
                        event("reuse_predictions", path=path, count=len(subset))
                        continue
                    if method == "resnet":
                        scores, labels, timing = predict_resnet(
                            model, subset, args.data_root, condition,
                            batch_size=protocol["batch_size"], device=args.device,
                            workers=args.workers,
                        )
                    elif method in {"fft", "clip"}:
                        features = feature_cache.get(method, subset, condition)
                        start = perf_counter()
                        scores, labels = predict_feature_classifier(estimator, features)
                        timing = {"classifier_prediction_seconds": perf_counter() - start}
                    else:
                        fraction = sum(row["label"] for row in train) / len(train)
                        scores = np.full(len(subset), fraction)
                        labels = np.full(len(subset), int(fraction > 0.5))
                        timing = {}
                    write_predictions(path, subset, method, seed, condition, scores, labels)
                    write_json(path.with_suffix(".timing.json"), timing)
                    event("predictions", path=path, count=len(subset), **timing)
            if method == "resnet":
                del model
    event("completed", stage=args.stage, cohorts={key: len(value) for key, value in cohorts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/genimage"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--weights-dir", type=Path, default=Path(".cache/weights"))
    parser.add_argument("--stage", choices=("validation", "fit", "test"), default="validation")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=["clean", "jpeg75"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, mps, cuda:0")
    args = parser.parse_args()
    if "clean" not in args.conditions or len(args.conditions) != len(set(args.conditions)):
        parser.error("Conditions must be unique and include clean")
    if len(args.methods) != len(set(args.methods)) or len(args.seeds) != len(set(args.seeds)):
        parser.error("Methods and seeds must each be unique")
    if min(args.cpu_threads, args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("Threads, epochs and batch size must be positive, and workers non-negative")
    if any(method in {"resnet", "clip"} for method in args.methods) or args.stage == "test":
        import torch

        torch.set_num_threads(args.cpu_threads)
    with threadpool_limits(limits=args.cpu_threads):
        run(args)


if __name__ == "__main__":
    main()
