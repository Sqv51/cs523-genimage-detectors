"""Stage original GenImage image bytes from selected, revision-pinned Arrow shards."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import urllib.request

import pyarrow as pa
import pyarrow.ipc as ipc


REPO = "nebula/GenImage-arrow"
REVISION = "3f4b9f921a673be09a93b335ed728cea0c6ecf33"
HUB = "https://huggingface.co"
GENERATORS = {
    "sd14": "stable_diffusion_v_1_4",
    "adm": "ADM",
    "biggan": "BigGAN",
    "midjourney": "Midjourney",
}
LABEL_FOLDERS = {0: "nature", 1: "ai"}


def write_text(path, content):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def leaf_shards(cache, generator, split):
    leaf = f"data/{split}/{GENERATORS[generator]}"
    target = cache / REVISION / split / GENERATORS[generator]
    target.mkdir(parents=True, exist_ok=True)
    index = target / "tree.json"
    if not index.is_file():
        url = f"{HUB}/api/datasets/{REPO}/tree/{REVISION}/{leaf}?limit=1000"
        with urllib.request.urlopen(url, timeout=30) as response:
            tree = json.load(response)
        write_text(index, json.dumps(tree))
    else:
        tree = json.loads(index.read_text(encoding="utf-8"))

    shards = sorted(
        (entry for entry in tree if entry["path"].endswith(".arrow")),
        key=lambda entry: entry["path"],
    )
    if not shards or any("lfs" not in entry for entry in shards):
        raise ValueError(f"Could not verify Arrow shard metadata for {leaf}")
    expected_count = int(shards[0]["path"].rsplit("-of-", 1)[-1].split(".")[0])
    if len(shards) != expected_count:
        raise ValueError(f"Expected {expected_count} complete shard entries for {leaf}")
    return [(entry, target / PurePosixPath(entry["path"]).name) for entry in shards]


def choose_shards(shards, profile, train_shards, seed):
    if profile == "pilot":
        return [min(shards, key=lambda item: item[0]["size"])]
    if profile == "test":
        return shards
    if not 2 <= train_shards <= len(shards):
        raise ValueError(f"--train-shards must be between 2 and {len(shards)}")
    rng = random.Random(seed)
    # Cover the full shuffled upstream partition, including the pilot shard.
    usable = len(shards) - 1
    strata = train_shards - 1
    selected = [
        shards[rng.randrange(i * usable // strata, (i + 1) * usable // strata)]
        for i in range(strata)
    ]
    return [*selected, shards[-1]]


def valid_shard(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == entry["lfs"]["oid"]


def fetch(item):
    entry, path = item
    if valid_shard(path, entry):
        print(f"Verified cached {entry['path']}", flush=True)
        return path
    partial = path.with_suffix(".arrow.part")
    if not valid_shard(partial, entry):
        if partial.is_file() and partial.stat().st_size >= entry["size"]:
            partial.unlink()
        url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{entry['path']}?download=true"
        subprocess.run(
            [
                "curl", "--fail", "--location", "--silent", "--show-error",
                "--retry", "3", "--connect-timeout", "20", "--continue-at", "-",
                "--output", str(partial), url,
            ],
            check=True,
        )
        if not valid_shard(partial, entry):
            raise ValueError(f"Downloaded shard failed size or SHA-256 check: {partial}")
    partial.replace(path)
    print(f"Downloaded and verified {entry['path']} ({entry['size']:,} bytes)", flush=True)
    return path


def stage_shard(arrow_path, generator, split, data_root, records):
    counts = Counter()
    categories = defaultdict(set)
    offset = 0
    official_split = "val" if split == "test" else "train"
    with pa.memory_map(str(arrow_path), "r") as source, ipc.open_stream(source) as stream:
        expected = {"image_path", "image", "generator", "label"}
        schema = stream.schema
        if not expected.issubset(schema.names) or schema.field("image").type != pa.binary():
            raise ValueError(f"Unexpected Arrow schema in {arrow_path}")
        features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
        if features["label"]["names"] != ["real", "fake"]:
            raise ValueError(f"Unexpected label mapping in {arrow_path}")
        generator_id = features["generator"]["names"].index(GENERATORS[generator])
        for batch in stream:
            labels = batch["label"].to_pylist()
            source_paths = batch["image_path"].to_pylist()
            generator_ids = batch["generator"].to_pylist()
            image_bytes = batch["image"]
            for number, (label, original_path, row_generator) in enumerate(
                zip(labels, source_paths, generator_ids, strict=True)
            ):
                original = PurePosixPath(original_path)
                if (
                    row_generator != generator_id
                    or original.is_absolute()
                    or ".." in original.parts
                    or len(original.parts) < 4
                    or original.parts[-3] not in {split, official_split}
                    or original.parts[-2] != LABEL_FOLDERS.get(label)
                ):
                    raise ValueError(f"Unexpected generator, source split, or label: {original_path}")
                relative = Path(generator, official_split, LABEL_FOLDERS[label], original.name)
                target = data_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = image_bytes[number].as_py()
                if not payload:
                    raise ValueError(f"Missing image bytes for {original_path}")
                raw_hash = hashlib.sha256(payload).hexdigest()
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != raw_hash:
                        raise ValueError(f"Conflicting source bytes for {target}")
                else:
                    temporary = target.with_suffix(target.suffix + ".part")
                    temporary.write_bytes(payload)
                    temporary.replace(target)
                key = relative.as_posix()
                records[key] = {
                    "path": key,
                    "source_id": original.as_posix(),
                    "source_revision": REVISION,
                    "source_repository": REPO,
                    "source_shard": arrow_path.name,
                    "source_row": offset + number,
                    "source_sha256": raw_hash,
                }
                counts[label] += 1
                categories[label].add(original.stem.split("_", 1)[0])
            offset += len(labels)
    return {
        "shard": arrow_path.name,
        "label_counts": dict(counts),
        "distinct_filename_class_prefixes": {
            label: len(prefixes) for label, prefixes in categories.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "main-train", "test"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/genimage"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/genimage"))
    parser.add_argument("--train-shards", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--plan", action="store_true", help="List transfers without fetching image shards")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    split = "test" if args.profile == "test" else "train"
    generators = GENERATORS if split == "test" else ("sd14",)
    plans = {
        generator: choose_shards(
            leaf_shards(args.cache_dir, generator, split),
            args.profile,
            args.train_shards,
            args.seed,
        )
        for generator in generators
    }
    total = sum(entry["size"] for tasks in plans.values() for entry, _ in tasks)
    downloads = sum(
        entry["size"] for tasks in plans.values() for entry, path in tasks
        if not path.is_file() or path.stat().st_size != entry["size"]
    )
    storage = shutil.disk_usage(args.cache_dir)
    print(
        f"{args.profile}: {sum(map(len, plans.values()))} shards, "
        f"{total / 1e9:.2f} GB source, {downloads / 1e9:.2f} GB new transfer, "
        f"{(downloads + total) / 1e9:.2f} GB conservative additional space, "
        f"{storage.free / 1e9:.2f} GB cache filesystem free",
        flush=True,
    )
    if args.plan:
        for generator, tasks in plans.items():
            print(generator, [path.name for _, path in tasks])
        return
    args.data_root.mkdir(parents=True, exist_ok=True)
    destination = shutil.disk_usage(args.data_root)
    if min(storage.free, destination.free) < downloads + total:
        raise OSError("Insufficient space for cached shards and staged originals")
    source_index = args.data_root / "source_index.jsonl"
    records = {}
    if source_index.is_file():
        for line in source_index.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            records[row["path"]] = row
    audit = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for generator, tasks in plans.items():
            audit[generator] = []
            for path in pool.map(fetch, tasks):
                summary = stage_shard(path, generator, split, args.data_root, records)
                print(generator, json.dumps(summary), flush=True)
                audit[generator].append(summary)
                write_text(
                    source_index,
                    "".join(json.dumps(records[key], sort_keys=True) + "\n" for key in sorted(records)),
                )
    write_text(
        args.data_root / f"acquisition_{args.profile}.json",
        json.dumps({
            "profile": args.profile,
            "source_repository": REPO,
            "source_revision": REVISION,
            "selection_seed": args.seed,
            "source_bytes": total,
            "shards": audit,
        }, indent=2) + "\n",
    )


if __name__ == "__main__":
    main()
