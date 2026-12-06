"""FFT/SVM, frozen-backbone ResNet-50, and frozen CLIP detectors."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from .images import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD
from .images import PREPROCESSING, SIZE, ImageRows

FFT_BINS = 48
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "bfc19449bc6f18c54292b85378cbccc3ad91a24e"
RESNET_WEIGHTS = "ResNet50_Weights.IMAGENET1K_V2"
RESNET_URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
_CACHE_ROOT = Path(".cache/weights")
_NORM_SPEC = {
    "resnet": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "clip": {"mean": CLIP_MEAN, "std": CLIP_STD},
}

_y, _x = np.indices((SIZE, SIZE)) - SIZE // 2
_radius = np.hypot(_y, _x)
_bins = np.minimum(np.floor(_radius * FFT_BINS / _radius.max()), FFT_BINS - 1)
_RADIAL_INDEX = _bins.astype(np.intp).ravel()
_RADIAL_COUNTS = np.bincount(_RADIAL_INDEX, minlength=FFT_BINS)


def model_metadata(method):
    """Describe feature identity, normalization, and label-1 score orientation."""
    specifications = {
        "fft": {
            "feature_dimension": FFT_BINS,
            "feature": "BT.601 RGB luminance; remove mean; fftshift(log1p(abs(fft2))); radial mean",
            "classifier": "StandardScaler then LinearSVC(C=1, dual=False, max_iter=10000)",
            "positive_score": "LinearSVC decision margin for class 1",
            "threshold": 0.0,
            "deterministic_fit": True,
        },
        "resnet": {
            "weights": RESNET_WEIGHTS,
            "url": RESNET_URL,
            "classifier": "Train 2048-to-2 linear head; Adam; cross-entropy",
            "checkpoint_rule": "Highest clean validation balanced accuracy, earliest ties",
            "positive_score": "Softmax probability of class 1",
            "threshold": 0.5,
            "deterministic_fit": False,
        },
        "clip": {
            "weights": CLIP_MODEL,
            "revision": CLIP_REVISION,
            "weights_format": "safetensors",
            "feature_dimension": 512,
            "feature": "L2-normalized projected visual embedding",
            "classifier": "LogisticRegression(C=1, lbfgs, max_iter=2000)",
            "positive_score": "Logistic regression probability of class 1",
            "threshold": 0.5,
            "deterministic_fit": True,
        },
    }
    if method not in specifications:
        raise ValueError(f"Unknown model: {method!r}")
    return {
        "method": method,
        "preprocessing": dict(PREPROCESSING),
        "normalization": _NORM_SPEC.get(method, "FFT luminance scaled to [0, 1]"),
        **specifications[method],
    }


def _fft_features(rgb):
    luma = rgb.astype(np.float32) @ np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    luma = luma / np.float32(255)
    spectrum = np.fft.fftshift(np.fft.fft2(luma - luma.mean()))
    magnitude = np.log1p(np.abs(spectrum)).ravel()
    pooled = np.bincount(_RADIAL_INDEX, weights=magnitude, minlength=FFT_BINS)
    return (pooled / _RADIAL_COUNTS).astype(np.float32)


@dataclass
class FeatureExtractor:
    method: str
    device: str
    model: object = None
    weights_load_seconds: float = 0.0


def make_feature_extractor(method, *, device="cpu", cache_dir=None):
    if method == "fft":
        return FeatureExtractor(method, "cpu")
    if method != "clip":
        raise ValueError(f"Feature extraction is supported for fft and clip, got {method!r}")

    import torch
    from transformers import CLIPVisionModelWithProjection

    start = perf_counter()
    cache = Path(cache_dir) if cache_dir is not None else _CACHE_ROOT
    model, info = CLIPVisionModelWithProjection.from_pretrained(
        CLIP_MODEL,
        revision=CLIP_REVISION,
        use_safetensors=True,
        cache_dir=cache / "hf",
        output_loading_info=True,
        dtype=torch.float32,
    )
    failures = {key: info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    if failures:
        raise RuntimeError(f"CLIP vision weights did not load strictly: {failures}")
    model.requires_grad_(False)
    model = model.to(device).eval()
    _synchronize(torch, device)
    return FeatureExtractor(method, str(device), model, perf_counter() - start)


def _synchronize(torch, device):
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()


def _start_timing(torch=None, device="cpu"):
    if torch is not None:
        _synchronize(torch, device)
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def _timing(start, count, torch=None, device="cpu"):
    peak = None
    if torch is not None:
        _synchronize(torch, device)
        if torch.device(device).type == "cuda":
            peak = torch.cuda.max_memory_allocated(device)
    seconds = perf_counter() - start
    return {
        "seconds": seconds,
        "examples": count,
        "examples_per_second": count / seconds if seconds > 0 else None,
        "peak_gpu_allocated_bytes": peak,
        "device": str(device),
        "precision": "float32",
        "includes_decoding": True,
    }


def _image_loader(rows, data_root, condition, method, batch_size, workers, torch, device):
    dataset = ImageRows(rows, data_root, condition, **_NORM_SPEC[method])
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.device(device).type == "cuda",
    )


def _finish_features(batches, count, dimension):
    features = np.concatenate(batches, axis=0)
    if features.shape != (count, dimension) or not np.isfinite(features).all():
        raise ValueError(f"Expected {count} finite feature rows with {dimension} columns, got {features.shape}")
    return features


def extract_features(extractor, rows, data_root, condition, *, batch_size=32, workers=0):
    """Return one feature row per input row, preserving the manifest order."""
    if not rows or batch_size < 1 or workers < 0:
        raise ValueError("Feature extraction needs rows, a positive batch size and non-negative workers")
    if extractor.method == "fft":
        dataset = ImageRows(rows, data_root, condition)
        start = _start_timing()
        if workers:
            with ThreadPoolExecutor(workers) as pool:
                batches = [
                    np.stack(list(pool.map(_fft_features, (dataset[i][0] for i in batch))))
                    for batch in _batches(len(dataset), batch_size)
                ]
        else:
            batches = [
                np.stack([_fft_features(dataset[i][0]) for i in batch])
                for batch in _batches(len(dataset), batch_size)
            ]
        return _finish_features(batches, len(rows), FFT_BINS), _timing(start, len(rows))

    import torch

    device = extractor.device
    start = _start_timing(torch, device)
    loader = _image_loader(rows, data_root, condition, "clip", batch_size, workers, torch, device)
    batches = []
    with torch.inference_mode():
        for batch_index, (images, _) in enumerate(loader, start=1):
            outputs = extractor.model(pixel_values=images.to(device, non_blocking=True))
            embeddings = torch.nn.functional.normalize(outputs.image_embeds.float(), dim=1)
            batches.append(embeddings.cpu().numpy())
            _log_progress("CLIP features", batch_index, len(loader))
    timing = _timing(start, len(rows), torch, device)
    timing["weights_load_seconds"] = extractor.weights_load_seconds
    return _finish_features(batches, len(rows), 512), timing


def _batches(count, batch_size):
    for start in range(0, count, batch_size):
        yield range(start, min(start + batch_size, count))


def _log_progress(stage, batch_index, batch_count):
    if batch_index == 1 or batch_index % 100 == 0 or batch_index == batch_count:
        print(f"{stage}: batch {batch_index}/{batch_count}", flush=True)


def _both_labels(labels, purpose):
    labels = np.asarray(labels)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError(f"{purpose} requires both binary labels, real=0 and generated=1")
    return labels


def fit_feature_classifier(method, features, labels, *, seed=42):
    """Fit a fresh classifier after verifying that both classes are represented."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    targets = _both_labels(labels, f"{method} training")
    if method == "fft":
        estimator = make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, dual=False, max_iter=10_000, random_state=seed),
        )
    elif method == "clip":
        estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2_000, random_state=seed)
    else:
        raise ValueError(f"Unknown feature classifier: {method!r}")
    return estimator.fit(features, targets)


def predict_feature_classifier(estimator, features):
    """Return label-1 scores and thresholded binary predictions."""
    if list(estimator.classes_) != [0, 1]:
        raise ValueError(f"Unexpected estimator classes: {estimator.classes_}")
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(features)[:, 1]
        return scores, (scores > 0.5).astype(np.int64)
    scores = estimator.decision_function(features)
    return scores, (scores > 0.0).astype(np.int64)


def _resnet(torch, *, pretrained, cache_dir=None):
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=None)
    if pretrained:
        weights = ResNet50_Weights.IMAGENET1K_V2
        if weights.url != RESNET_URL:
            raise RuntimeError(f"Unexpected ResNet-50 weight URL: {weights.url}")
        cache = Path(cache_dir) if cache_dir is not None else _CACHE_ROOT
        state = torch.hub.load_state_dict_from_url(
            weights.url,
            model_dir=cache / "torch" / "hub" / "checkpoints",
            check_hash=True,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model.eval()


def _resnet_backbone_features(torch, model, rows, data_root, batch_size, workers, device, stage):
    backbone = torch.nn.Sequential(*list(model.children())[:-1]).eval()
    loader = _image_loader(rows, data_root, "clean", "resnet", batch_size, workers, torch, device)
    features, labels = [], []
    with torch.no_grad():
        for batch_index, (images, target) in enumerate(loader, start=1):
            pooled = backbone(images.to(device, non_blocking=True)).flatten(1)
            features.append(pooled.cpu())
            labels.append(target)
            _log_progress(stage, batch_index, len(loader))
    return torch.cat(features), torch.cat(labels)


def _resnet_identity(train_rows, validation_rows, data_root, seed, batch_size, epochs, learning_rate, run_identity):
    settings = {
        "run_identity": run_identity,
        "data_root": str(Path(data_root).resolve()),
        "seed": seed,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "model": model_metadata("resnet"),
        "train": _row_fingerprint(train_rows),
        "validation": _row_fingerprint(validation_rows),
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _row_fingerprint(rows):
    payload = [(row.get("sample_id"), row["path"], int(row["label"])) for row in rows]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _save_checkpoint(torch, path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=path.name + ".", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(checkpoint, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fit_resnet(
    train_rows, validation_rows, data_root, *, seed=42, batch_size=32, epochs=3,
    learning_rate=0.001, device="cpu", workers=0, cache_dir=None, checkpoint_path=None,
    run_identity=None,
):
    """Train the binary head over fixed pretrained features and select on validation."""
    import torch
    from sklearn.metrics import balanced_accuracy_score

    _both_labels([int(row["label"]) for row in train_rows], "ResNet training")
    _both_labels([int(row["label"]) for row in validation_rows], "ResNet validation")
    if batch_size < 1 or workers < 0 or epochs < 1 or learning_rate <= 0:
        raise ValueError("ResNet needs positive batch size, epochs and learning rate, and non-negative workers")
    torch.manual_seed(seed)
    path = Path(checkpoint_path) if checkpoint_path is not None else None
    identity = _resnet_identity(
        train_rows, validation_rows, data_root, seed, batch_size, epochs, learning_rate, run_identity,
    )
    previous = torch.load(path, map_location="cpu", weights_only=True) if path and path.exists() else None
    if previous is not None and previous.get("identity") != identity:
        raise ValueError(f"Checkpoint {path} belongs to a different dataset or training configuration")
    setup_start = perf_counter()
    model = _resnet(torch, pretrained=previous is None, cache_dir=cache_dir)
    if previous is not None:
        model.load_state_dict(previous["model_state"], strict=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    _synchronize(torch, device)
    setup_seconds = perf_counter() - setup_start

    start = _start_timing(torch, device)
    history = previous["history"] if previous else []
    best_head = previous["best_head"] if previous else None
    best_metric = previous["best_metric"] if previous else -1.0
    best_epoch = previous["best_epoch"] if previous else 0
    completed = previous["completed_epochs"] if previous else 0
    if previous:
        optimizer.load_state_dict(previous["optimizer_state"])
    backbone_seconds = 0.0
    if completed < epochs:
        feature_start = perf_counter()
        train_data = _resnet_backbone_features(
            torch, model, train_rows, data_root, batch_size, workers, device, "ResNet train features",
        )
        valid_data = _resnet_backbone_features(
            torch, model, validation_rows, data_root, batch_size, workers, device, "ResNet validation features",
        )
        _synchronize(torch, device)
        backbone_seconds = perf_counter() - feature_start
        valid_features, valid_labels = valid_data
    for epoch in range(completed + 1, epochs + 1):
        epoch_start = perf_counter()
        dataset = torch.utils.data.TensorDataset(*train_data)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        model.fc.train()
        total_loss = 0.0
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.fc(features), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(targets)
        _synchronize(torch, device)
        train_seconds = perf_counter() - epoch_start

        eval_start = perf_counter()
        model.fc.eval()
        with torch.inference_mode():
            valid_predictions = torch.cat([
                model.fc(batch.to(device)).argmax(dim=1).cpu()
                for batch in valid_features.split(batch_size)
            ])
        balanced = float(balanced_accuracy_score(valid_labels, valid_predictions))
        validation_seconds = perf_counter() - eval_start
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(train_rows),
            "validation_balanced_accuracy": balanced,
            "head_fit_seconds": train_seconds,
            "validation_head_seconds": validation_seconds,
        })
        if balanced > best_metric:
            best_metric, best_epoch = balanced, epoch
            best_head = {key: value.detach().cpu().clone() for key, value in model.fc.state_dict().items()}
        if path is not None:
            _save_checkpoint(torch, path, {
                "identity": identity,
                "weights": RESNET_WEIGHTS,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_head": best_head,
                "best_metric": best_metric,
                "best_epoch": best_epoch,
                "completed_epochs": epoch,
                "history": history,
            })
        print(
            f"ResNet epoch {epoch}/{epochs}: loss {total_loss / len(train_rows):.4f}, "
            f"validation balanced accuracy {balanced:.4f}",
            flush=True,
        )

    model.fc.load_state_dict(best_head)
    model.eval()
    timing = _timing(start, len(train_rows) + len(validation_rows), torch, device)
    timing.update({
        "setup_seconds": setup_seconds,
        "pretrained_weights": RESNET_WEIGHTS,
        "backbone_feature_seconds": backbone_seconds,
        "training_head_seconds": sum(entry["head_fit_seconds"] for entry in history),
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_balanced_accuracy": best_metric,
        "resumed_completed_epochs": completed,
    })
    if completed == epochs:
        timing["examples"] = 0
        timing["examples_per_second"] = None
    return model, timing


def load_resnet(checkpoint_path, *, device="cpu"):
    """Restore fixed backbone weights and the validation-selected head."""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("weights") != RESNET_WEIGHTS:
        raise ValueError(f"Unexpected pretrained weights in {checkpoint_path}")
    model = _resnet(torch, pretrained=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.fc.load_state_dict(checkpoint["best_head"])
    return model.to(device).eval()


def predict_resnet(model, rows, data_root, condition, *, batch_size=32, device="cpu", workers=0):
    """Score the positive class on a fixed model in the incoming image order."""
    import torch

    if not rows:
        raise ValueError("ResNet inference needs at least one image")
    start = _start_timing(torch, device)
    loader = _image_loader(rows, data_root, condition, "resnet", batch_size, workers, torch, device)
    scores, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for batch_index, (images, _) in enumerate(loader, start=1):
            logits = model(images.to(device, non_blocking=True))
            scores.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            _log_progress(f"ResNet inference ({condition})", batch_index, len(loader))
    return np.concatenate(scores), np.concatenate(predictions), _timing(start, len(rows), torch, device)
