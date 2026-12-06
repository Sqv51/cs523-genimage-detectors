"""Select balanced GenImage splits and audit decoded image overlap."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps


GENERATORS = {
    "sd14": {"sd14", "stablediffusionv14", "stablediffusion14", "sdv14"},
    "adm": {"adm"},
    "biggan": {"biggan"},
    "midjourney": {"midjourney"},
}
LABEL_DIRS = {0: "nature", 1: "ai"}
EVAL_DIRS = ("val", "test", "validation")
IMAGE_SUFFIXES = {
    ".avif", ".bmp", ".gif", ".heic", ".jfif", ".jpe", ".jpeg",
    ".jpg", ".png", ".ppm", ".tif", ".tiff", ".webp",
}
FIELDS = (
    "sample_id", "path", "generator", "official_split", "split", "label",
    "group_id", "format", "width", "height", "source_id", "source_revision",
    "rgb_sha256", "phash",
)
PHASH_DISTANCE = 6
THUMBNAIL_RMSE = 12.0
LANCZOS = getattr(Image, 'Resampling', Image).LANCZOS


@dataclass
class Candidate:
    row: dict
    phash: int
    thumbnail: np.ndarray


def normalized_name(name):
    return "".join(char for char in name.casefold() if char.isalnum())


def stable_hash(*parts):
    return hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).hexdigest()


def is_partition(path):
    labels = [path / name for name in LABEL_DIRS.values()]
    return not path.is_symlink() and all(label.is_dir() and not label.is_symlink() for label in labels)


def generator_directories(root, requested):
    matches = defaultdict(list)
    for wanted in requested:
        if normalized_name(root.name) in GENERATORS[wanted]:
            matches[wanted].append(root)
    for level_one in sorted(root.iterdir()):
        if level_one.is_symlink() or not level_one.is_dir():
            continue
        name = normalized_name(level_one.name)
        for wanted in requested:
            if name in GENERATORS[wanted]:
                matches[wanted].append(level_one)
    result = {}
    for wanted in requested:
        paths = matches[wanted]
        if len(paths) != 1:
            details = ", ".join(map(str, paths)) or "none"
            raise ValueError(f"Expected one directory for {wanted}; found {details} under {root}")
        result[wanted] = paths[0]
    return result


def partition_directory(generator_root, official_split):
    names = ("train",) if official_split == "train" else EVAL_DIRS

    def match(parent):
        return next((parent / name for name in names if is_partition(parent / name)), None)

    partition = match(generator_root)
    if partition is not None:
        return partition
    parents = [
        path for path in sorted(generator_root.iterdir())
        if path.is_dir() and not path.is_symlink() and path.name not in ("train", *EVAL_DIRS)
    ]
    partitions = [path for parent in parents if (path := match(parent)) is not None]
    if len(partitions) != 1:
        details = ", ".join(map(str, partitions)) or "none"
        raise ValueError(
            f"Expected one GenImage {official_split} partition under {generator_root}; found {details}"
        )
    return partitions[0]


def image_paths(class_dir):
    paths = []
    for parent, directories, filenames in os.walk(class_dir):
        directories[:] = [
            name for name in directories if not (Path(parent) / name).is_symlink()
        ]
        for filename in filenames:
            path = Path(parent) / filename
            if path.suffix.casefold() in IMAGE_SUFFIXES and not path.is_symlink():
                paths.append(path)
    return sorted(paths)


def read_source_index(path):
    if path is None:
        return {}
    index = {}
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["path"]
            if key in index:
                raise ValueError(f"Duplicate path in source index at line {number}: {key}")
            if not row.get("source_id"):
                raise ValueError(f"Missing source_id in source index at line {number}")
            index[key] = row
    return index


def dct_matrix():
    coordinates = np.arange(32) + 0.5
    frequencies = np.arange(8)[:, None]
    matrix = np.cos((math.pi / 32) * frequencies * coordinates) * math.sqrt(2 / 32)
    matrix[0] /= math.sqrt(2)
    return matrix


def fingerprint(path, dct):
    with Image.open(path) as source:
        image_format = source.format or "unknown"
        width, height = source.size
        image = ImageOps.exif_transpose(source).convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}\0".encode("ascii"))
    digest.update(image.tobytes())
    thumbnail = image.resize((32, 32), LANCZOS)
    gray = np.asarray(thumbnail.convert("L"), dtype=np.float64)
    low_frequencies = np.round((dct @ gray @ dct.T).flatten()[1:], decimals=8)
    phash = 0
    for flag in low_frequencies > np.median(low_frequencies):
        phash = (phash << 1) | int(flag)
    return image_format, width, height, digest.hexdigest(), phash, np.asarray(thumbnail)


def decode_candidate(path, root, partition, key, source_index, dct):
    generator, official_split, label = key
    relpath = path.relative_to(root).as_posix()
    original_path = path.relative_to(partition).as_posix()
    source = source_index.get(relpath, {})
    identity = source.get("source_id", f"{generator}/{official_split}/{original_path}")
    image_format, width, height, exact, phash, thumbnail = fingerprint(path, dct)
    row = {
        "sample_id": stable_hash(generator, official_split, label, identity),
        "path": relpath,
        "generator": generator,
        "official_split": official_split,
        "label": label,
        "format": image_format,
        "width": width,
        "height": height,
        "source_id": identity,
        "source_revision": source.get("source_revision") or "",
        "rgb_sha256": exact,
        "phash": f"{phash:016x}",
    }
    return Candidate(row, phash, thumbnail)


class CandidatePool:
    def __init__(self, key, partition, seed):
        self.key = key
        self.partition = partition
        self.inventory = image_paths(partition / LABEL_DIRS[key[-1]])
        selection_rng = random.Random(f"{seed}:{key[0]}:{key[1]}:{key[2]}")
        selection_rng.shuffle(self.inventory)
        self.cursor = 0
        self.candidates = []

    def extend(self, amount, root, source_index, dct, unreadable):
        target = len(self.candidates) + amount
        start = self.cursor
        while len(self.candidates) < target and self.cursor < len(self.inventory):
            path = self.inventory[self.cursor]
            self.cursor += 1
            try:
                candidate = decode_candidate(path, root, self.partition, self.key, source_index, dct)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                unreadable.append({
                    "path": path.relative_to(root).as_posix(),
                    "generator": self.key[0],
                    "official_split": self.key[1],
                    "label": self.key[2],
                    "error": f"{type(error).__name__}: {error}",
                })
                continue
            self.candidates.append(candidate)
        return self.cursor > start


class DuplicateGroups:
    def __init__(self, size):
        self.parents = list(range(size))
        self.sizes = [1] * size

    def find(self, index):
        while index != self.parents[index]:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, first, second):
        first, second = self.find(first), self.find(second)
        if first == second:
            return
        if self.sizes[first] < self.sizes[second]:
            first, second = second, first
        self.parents[second] = first
        self.sizes[first] += self.sizes[second]


def phash_bands(value):
    return tuple((value >> offset) & 0xFFFF for offset in (0, 16, 32, 48))


def verified_duplicate(first, second):
    if (first.phash ^ second.phash).bit_count() > PHASH_DISTANCE:
        return False
    difference = first.thumbnail.astype(np.float32) - second.thumbnail
    return float(np.mean(difference * difference)) <= THUMBNAIL_RMSE ** 2


def group_candidates(candidates):
    duplicate_groups = DuplicateGroups(len(candidates))
    by_rgb = {}
    by_band = [defaultdict(list) for _ in range(4)]
    one_bit_masks = (0,) + tuple(1 << bit for bit in range(16))
    exact_duplicates = 0
    near_duplicate_links = []
    for index, candidate in enumerate(candidates):
        exact = candidate.row["rgb_sha256"]
        if exact in by_rgb:
            duplicate_groups.join(index, by_rgb[exact])
            exact_duplicates += 1
            continue
        by_rgb[exact] = index
        bands = phash_bands(candidate.phash)
        nearby = set()
        # Distance <= 6 across four bands implies at least one band differs by <= 1.
        for table, band in zip(by_band, bands):
            for mask in one_bit_masks:
                nearby.update(table.get(band ^ mask, ()))
        for other in sorted(nearby):
            if duplicate_groups.find(index) != duplicate_groups.find(other) and verified_duplicate(
                candidate, candidates[other]
            ):
                duplicate_groups.join(index, other)
                near_duplicate_links.append((candidate.row["sample_id"], candidates[other].row["sample_id"]))
        for table, band in zip(by_band, bands):
            table[band].append(index)

    grouped = defaultdict(list)
    for index, candidate in enumerate(candidates):
        grouped[duplicate_groups.find(index)].append(candidate.row)
    return list(grouped.values()), exact_duplicates, near_duplicate_links


def select_rows(pools, targets, counts):
    candidates = [candidate for pool in pools.values() for candidate in pool.candidates]
    groups, exact_duplicates, near_links = group_candidates(candidates)
    excluded = {}
    group_summaries = []
    source_seen = set()
    for group in groups:
        fingerprint_id = min(row["rgb_sha256"] for row in group)
        group_id = stable_hash("genimage-rgb-group", fingerprint_id)
        labels = {row["label"] for row in group}
        official_splits = {row["official_split"] for row in group}
        for row in group:
            if row["sample_id"] in source_seen:
                raise ValueError(f"Duplicate source identity: {row['source_id']}")
            source_seen.add(row["sample_id"])
            row["group_id"] = group_id
            if len(labels) > 1:
                excluded[row["sample_id"]] = "conflicting_labels"
            elif len(official_splits) > 1 and row["official_split"] == "train":
                excluded[row["sample_id"]] = "heldout_overlap"
        if len(group) > 1:
            group_summaries.append({
                "group_id": group_id,
                "members": [
                    {key: row[key] for key in ("sample_id", "path", "generator", "official_split", "label", "rgb_sha256")}
                    for row in group
                ],
            })

    rows = []
    deficits = {}
    for key, target in targets.items():
        generator, official_split, label = key
        kept_groups = set()
        selected = []
        for candidate in pools[key].candidates:
            row = candidate.row
            if row["sample_id"] in excluded:
                continue
            if row["group_id"] in kept_groups:
                excluded[row["sample_id"]] = "within_partition_duplicate"
                continue
            kept_groups.add(row["group_id"])
            selected.append(row)
            if len(selected) == target:
                break
        if len(selected) < target:
            deficits[key] = target - len(selected)
        for index, row in enumerate(selected):
            if official_split == "val":
                split = "test"
            else:
                split = "train" if index < counts["train"] // 2 else "validation"
            rows.append({**row, "split": split})

    details = {
        "exact_duplicate_rows": exact_duplicates,
        "verified_near_duplicate_links": near_links,
        "duplicate_groups": group_summaries,
        "duplicate_exclusions": excluded,
        "unfilled_strata": {
            f"{generator}/{official_split}/{label}": missing
            for (generator, official_split, label), missing in deficits.items()
        },
    }
    return rows, deficits, details


def inspect_selection(rows, audit):
    ids = set()
    group_splits = defaultdict(set)
    real_test = defaultdict(list)
    inspection = defaultdict(list)
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in ids:
            raise ValueError(f"Duplicate manifest ID: {sample_id}")
        ids.add(sample_id)
        group_splits[row["group_id"]].add(row["split"])
        if row["split"] == "test" and row["label"] == 0:
            real_test[row["group_id"]].append(row)
        stratum = f"{row['generator']}/{row['split']}/{row['label']}"
        if len(inspection[stratum]) < 3:
            inspection[stratum].append({
                name: row[name] for name in ("sample_id", "path", "format", "width", "height")
            })
    cross_split = [key for key, values in group_splits.items() if len(values) > 1]
    if cross_split:
        raise ValueError(f"Duplicate groups cross splits: {cross_split[:3]}")
    shared_real = {}
    pairs = Counter()
    for group_id, members in real_test.items():
        generators = sorted({row["generator"] for row in members})
        if len(generators) < 2:
            continue
        shared_real[group_id] = {
            "generators": generators,
            "sample_ids": [row["sample_id"] for row in members],
            "all_decoded_rgb_identical": len({row["rgb_sha256"] for row in members}) == 1,
        }
        for i, first in enumerate(generators):
            for second in generators[i + 1:]:
                pairs[f"{first}/{second}"] += 1
    audit.update({
        "selected_unique_ids": len(ids),
        "selected_groups_crossing_project_splits": len(cross_split),
        "selected_shared_test_real_groups": shared_real,
        "selected_shared_test_real_counts_by_generator_pair": dict(pairs),
        "inspection_examples": dict(inspection),
    })


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", delete=False,
        ) as file:
            temp_path = Path(file.name)
            write(file)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(file):
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def write_counts(path, rows, fields):
    counts = Counter(tuple(row[key] for key in fields) for row in rows)
    output_rows = [
        {**dict(zip(fields, key)), "count": counts[key]}
        for key in sorted(counts)
    ]
    write_csv(path, (*fields, "count"), output_rows)


def read_manifest(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = FIELDS[:10]
        missing = set(required).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest columns missing: {', '.join(sorted(missing))}")
        for row in reader:
            for key in ("label", "width", "height"):
                row[key] = int(row[key])
            relpath = PurePosixPath(row["path"])
            if relpath.is_absolute() or ".." in relpath.parts or not relpath.parts:
                raise ValueError(f"Image path must be relative to data root: {row['path']}")
            if not row["sample_id"] or not row["group_id"]:
                raise ValueError("Manifest sample and group IDs must be non-empty")
            if row["label"] not in LABEL_DIRS or row["generator"] not in GENERATORS:
                raise ValueError(f"Invalid manifest label or generator: {row}")
            if row["split"] not in ("train", "validation", "test"):
                raise ValueError(f"Invalid project split: {row['split']}")
            expected_official = "val" if row["split"] == "test" else "train"
            if row["official_split"] != expected_official:
                raise ValueError(f"Project split does not match official partition: {row['sample_id']}")
            if row["split"] != "test" and row["generator"] != "sd14":
                raise ValueError("Training and validation must come from SD v1.4")
            rows.append(row)
    if not rows:
        raise ValueError("Manifest is empty")
    inspect_selection(rows, {})
    return rows


def build_manifest(root, output, source_path, profile, seed, counts, source_name):
    root = root.resolve()
    source_index = read_source_index(source_path)
    requested = ["sd14"] if profile == "pilot" else list(GENERATORS)
    generators = generator_directories(root, requested)
    targets = {}
    for label in LABEL_DIRS:
        targets["sd14", "train", label] = (counts["train"] + counts["validation"]) // 2
    if profile == "main":
        for generator in requested:
            for label in LABEL_DIRS:
                targets[generator, "val", label] = counts["test"] // 2
    pools = {}
    unreadable = []
    dct = dct_matrix()
    for key, target in targets.items():
        generator, official_split, _ = key
        partition = partition_directory(generators[generator], official_split)
        pool = CandidatePool(key, partition, seed)
        pool.extend(target + max(15, min(500, target // 10)), root, source_index, dct, unreadable)
        pools[key] = pool
    while True:
        rows, deficits, audit = select_rows(pools, targets, counts)
        if not deficits:
            break
        added = [
            pools[key].extend(max(32, missing * 2), root, source_index, dct, unreadable)
            for key, missing in deficits.items()
        ]
        if not any(added):
            break
    rows.sort(key=lambda row: (row["split"], row["generator"], row["label"], row["sample_id"]))
    audit.update({
        "profile": profile,
        "seed": seed,
        "source": source_name,
        "source_revisions": sorted({row["source_revision"] for row in rows if row["source_revision"]}),
        "audit_scope": "Seeded candidates from each required stratum and all selected manifest rows.",
        "near_duplicate_method": (
            "63-bit DCT pHash on 32x32 luminance with Hamming distance <= 6, "
            "verified by 32x32 RGB thumbnail RMSE <= 12; groups are transitive."
        ),
        "partition_policy": (
            "Exclude training-source candidates overlapping a held-out candidate. "
            "Exclude groups with conflicting labels. Keep at most one image per group "
            "per generator and official partition."
        ),
        "strata": [
            {
                "generator": key[0],
                "official_split": key[1],
                "label": key[2],
                "partition_path": pool.partition.relative_to(root).as_posix(),
                "inventory_count": len(pool.inventory),
                "attempted_count": pool.cursor,
                "decoded_candidates": len(pool.candidates),
                "requested_count": targets[key],
            }
            for key, pool in pools.items()
        ],
        "unreadable_images": unreadable,
    })
    inspect_selection(rows, audit)
    audit_path = output.with_suffix(".audit.json")
    if deficits:
        failed_audit_path = output.with_suffix(".failed.audit.json")
        atomic_write(failed_audit_path, lambda file: json.dump(audit, file, indent=2))
        missing = ", ".join(f"{key}: {value}" for key, value in audit["unfilled_strata"].items())
        raise ValueError(f"Not enough unique, decodable candidates ({missing}). See {failed_audit_path}")
    atomic_write(audit_path, lambda file: json.dump(audit, file, indent=2))
    strata_fields = ("split", "generator", "label")
    write_counts(output.with_suffix(".counts.csv"), rows, strata_fields)
    write_counts(
        output.with_suffix(".formats.csv"), rows,
        (*strata_fields, "format", "width", "height"),
    )
    write_csv(output, FIELDS, rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root of unpacked GenImage files.")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest CSV path.")
    parser.add_argument("--profile", choices=("pilot", "main"), default="pilot")
    parser.add_argument("--seed", type=int, default=42, help="Candidate selection seed.")
    parser.add_argument("--source-index", type=Path, help="Optional provenance JSONL keyed by relative path.")
    parser.add_argument("--source", default="GenImage", help="Dataset or distribution name for the audit.")
    parser.add_argument("--train-count", type=int, help="Balanced training count across both labels.")
    parser.add_argument("--validation-count", type=int, help="Balanced validation count across both labels.")
    parser.add_argument("--test-count", type=int, help="Balanced count per held-out generator.")
    args = parser.parse_args(argv)
    defaults = (400, 100, 0) if args.profile == "pilot" else (18000, 2000, 5000)
    counts = {
        key: default if value is None else value
        for key, default, value in zip(
            ("train", "validation", "test"), defaults,
            (args.train_count, args.validation_count, args.test_count),
        )
    }
    if any(value < 0 or value % 2 for value in counts.values()):
        parser.error("Counts must be nonnegative even numbers.")
    if not counts["train"] or not counts["validation"]:
        parser.error("Training and validation counts must be positive.")
    if (counts["test"] > 0) != (args.profile == "main"):
        parser.error("A positive test count is required for the main profile only.")
    if args.output.suffix.casefold() != ".csv":
        parser.error("The output path must end in .csv.")
    try:
        rows = build_manifest(
            args.data_root, args.output, args.source_index, args.profile,
            args.seed, counts, args.source,
        )
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(rows):,} unique images to {args.output}")


if __name__ == "__main__":
    main()
