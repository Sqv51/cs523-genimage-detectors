"""Pack only the frozen GenImage subset and model inputs for a RunPod transfer."""

import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent.parent
CLIP_REVISION = "bfc19449bc6f18c54292b85378cbccc3ad91a24e"
CLIP_SNAPSHOT = (
    f".cache/weights/hf/models--openai--clip-vit-base-patch32/snapshots/{CLIP_REVISION}"
)
TRANSFER_FILES = (
    "artifacts/main/frozen_checksums.sha256",
    "artifacts/main/manifest.audit.json",
    "artifacts/main/manifest.counts.csv",
    "artifacts/main/manifest.formats.csv",
    "artifacts/main/source_test_real_overlap.csv",
    "artifacts/pilot/manifest.audit.json",
    "artifacts/pilot/manifest.counts.csv",
    "artifacts/pilot/models/resnet-42.pt",
    "artifacts/pilot/report/compute.csv",
    ".cache/weights/torch/hub/checkpoints/resnet50-11ad3fa6.pth",
    f"{CLIP_SNAPSHOT}/config.json",
    f"{CLIP_SNAPSHOT}/model.safetensors",
)


def image_members(manifest, data_root, expected):
    names = set()
    sample_ids = set()
    with (ROOT / manifest).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            path = PurePosixPath(row["path"])
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"Invalid manifest path: {path}")
            names.add((PurePosixPath(data_root) / path).as_posix())
            sample_ids.add(row["sample_id"])
    if len(names) != expected or len(sample_ids) != expected:
        raise ValueError(f"Expected {expected:,} unique paths and IDs in {manifest}")
    return names | {manifest}


def transfer_members():
    names = set(TRANSFER_FILES)
    names.update(image_members("artifacts/main/manifest.csv", "data/genimage", 40000))
    names.update(image_members("artifacts/pilot/manifest.csv", "data/genimage-pilot", 500))
    members = []
    for name in sorted(names):
        path = (ROOT / name).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise ValueError(f"Expected a regular file in the project for {name}")
        members.append((name, path))
    return members


def bundle_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack(output, members):
    checksum = output.with_name(output.name + ".sha256")
    if output.exists() or checksum.exists():
        raise FileExistsError(f"Transfer output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".packing-", delete=False) as file:
        temporary = Path(file.name)
    try:
        with tarfile.open(temporary, "w") as archive:
            for name, path in members:
                info = archive.gettarinfo(str(path), arcname=name)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o600
                with path.open("rb") as file:
                    archive.addfile(info, file)
        digest = bundle_digest(temporary)
        temporary.rename(output)
        with checksum.open("x", encoding="utf-8") as file:
            file.write(f"{digest}  {output.name}\n")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output} ({output.stat().st_size / 1e9:.3f} GB)")
    print(f"SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/runpod/cs523-transfer.tar")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and report size.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix != ".tar":
        parser.error("--output must end in .tar")
    subprocess.run(
        ["sha256sum", "-c", "artifacts/main/frozen_checksums.sha256"], cwd=ROOT, check=True,
    )
    members = transfer_members()
    payload = sum(path.stat().st_size for _, path in members)
    print(f"{len(members):,} files, {payload / 1e9:.3f} GB payload", flush=True)
    if not args.dry_run:
        pack(output, members)


if __name__ == "__main__":
    main()
