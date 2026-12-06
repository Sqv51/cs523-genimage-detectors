"""Restore the frozen CS523 inputs from their pinned public sources."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from itertools import repeat
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import pyarrow as pa
import pyarrow.ipc as ipc

from .acquire import REVISION, fetch


FROZEN = Path(__file__).resolve().parent.parent / "configs/frozen"
METADATA_MEMBERS = {
    "artifacts/main/frozen_checksums.sha256",
    "artifacts/main/manifest.csv",
    "artifacts/main/manifest.audit.json",
    "artifacts/main/manifest.counts.csv",
    "artifacts/main/manifest.formats.csv",
    "artifacts/main/source_test_real_overlap.csv",
    "artifacts/pilot/manifest.csv",
    "artifacts/pilot/manifest.audit.json",
    "artifacts/pilot/manifest.counts.csv",
    "artifacts/pilot/manifest.formats.csv",
    "artifacts/pilot/report/compute.csv",
}


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".runpod-part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def install_metadata(root):
    with tarfile.open(FROZEN / "manifests.tar.gz") as archive:
        members = archive.getmembers()
        if len(members) != len(METADATA_MEMBERS) or {
            member.name for member in members if member.isfile()
        } != METADATA_MEMBERS:
            raise ValueError("Unexpected frozen manifest archive contents")
        payloads = {member.name: archive.extractfile(member).read() for member in members}
    for name, payload in payloads.items():
        path = root / name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Existing frozen metadata differs: {path}")
    for name, payload in payloads.items():
        path = root / name
        if not path.exists():
            atomic_write(path, payload)
    subprocess.run(
        ["sha256sum", "-c", "artifacts/main/frozen_checksums.sha256"], check=True, cwd=root,
    )


def image_path(root, relative):
    path = PurePosixPath(relative)
    if path.parts[:2] not in (("data", "genimage"), ("data", "genimage-pilot")) or (
        ".." in path.parts or not (root / path).resolve().is_relative_to(root / "data")
    ):
        raise ValueError(f"Unexpected frozen image path: {relative}")
    return root / path


def image_matches(path, size, digest):
    return (
        path.is_file() and path.stat().st_size == size
        and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    )


def restore_shard(shard, root, cache, discard):
    entry = shard["entry"]
    relative = PurePosixPath(entry["path"])
    if len(relative.parts) != 4 or relative.parts[0] != "data" or (
        relative.parts[1] not in {"train", "test"} or ".." in relative.parts
        or relative.suffix != ".arrow"
    ):
        raise ValueError(f"Unexpected shard path: {relative}")
    pending = defaultdict(list)
    for name, source_id, number, label, size, digest in shard["rows"]:
        target = image_path(root, name)
        if not image_matches(target, size, digest):
            pending[number].append((target, source_id, label, size, digest))
    download = cache / REVISION / Path(*relative.parts[1:])
    if not pending:
        if discard:
            download.unlink(missing_ok=True)
            download.with_suffix(".arrow.part").unlink(missing_ok=True)
        print(f"Verified existing subset of {entry['path']}", flush=True)
        return

    expected = sum(map(len, pending.values()))
    download.parent.mkdir(parents=True, exist_ok=True)
    downloaded = fetch((entry, download))
    offset = 0
    with pa.memory_map(str(downloaded), "r") as source, ipc.open_stream(source) as stream:
        for batch in stream:
            for index in range(batch.num_rows):
                selected = pending.pop(offset + index, None)
                if selected is None:
                    continue
                payload = batch["image"][index].as_py()
                source_id = batch["image_path"][index].as_py()
                label = batch["label"][index].as_py()
                digest = hashlib.sha256(payload).hexdigest()
                for path, expected_id, expected_label, size, expected_digest in selected:
                    if (source_id, label, len(payload), digest) != (
                        expected_id, expected_label, size, expected_digest,
                    ):
                        raise ValueError(f"Source row changed for frozen image {path}")
                    atomic_write(path, payload)
            if not pending:
                break
            offset += batch.num_rows
    if pending:
        raise ValueError(f"Missing frozen image rows from {entry['path']}")
    if discard:
        downloaded.unlink()
    print(f"Restored {expected:,} images from {entry['path']}", flush=True)


def restore_weights(root):
    from huggingface_hub import hf_hub_download
    import torch

    from .models import CLIP_MODEL, CLIP_REVISION, _resnet

    cache = root / ".cache/weights"
    for name in ("config.json", "model.safetensors"):
        hf_hub_download(CLIP_MODEL, name, revision=CLIP_REVISION, cache_dir=cache / "hf")
    _resnet(torch, pretrained=True, cache_dir=cache)
    print("Pinned CLIP and ResNet weights are ready.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument("--cache-dir", type=Path, help="Reuse and preserve an existing Arrow cache.")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dataset-only", action="store_true", help="Skip pretrained model weights.")
    parser.add_argument("--plan", action="store_true", help="Print the frozen transfer size.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with gzip.open(FROZEN / "sources.json.gz", "rt", encoding="utf-8") as handle:
        recipe = json.load(handle)
    if recipe["revision"] != REVISION:
        raise ValueError("Frozen selection revision differs from the downloader revision")
    shards = recipe["shards"]
    rows = [row for shard in shards for row in shard["rows"]]
    if len(rows) != 40500 or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected 40,000 main and 500 pilot image paths")
    source_size = sum(shard["entry"]["size"] for shard in shards) / 1e9
    local_size = sum(row[4] for row in rows) / 1e9
    print(
        f"{len(shards)} pinned shards ({source_size:.2f} GB source), "
        f"{len(rows):,} selected images ({local_size:.2f} GB on disk).",
        flush=True,
    )
    if args.plan:
        return

    root = args.output_root.resolve()
    install_metadata(root)
    cache = args.cache_dir.resolve() if args.cache_dir else root / ".cache/runpod-source"
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for _ in executor.map(
            restore_shard, shards, repeat(root), repeat(cache), repeat(args.cache_dir is None),
        ):
            pass
    print("Frozen GenImage selection is ready.", flush=True)
    if not args.dataset_only:
        os.environ.setdefault("HF_HOME", str(root / ".cache/weights/hf-home"))
        restore_weights(root)


if __name__ == "__main__":
    main()
