#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

if [[ "$*" == "--help" || "$*" == "-h" ]]; then
    printf 'Usage: bash scripts/runpod_setup.sh [PATH_TO_TRANSFER_TAR]\n'
    printf 'With no archive argument, download the frozen inputs from the original sources.\n'
    exit
fi
if [[ $# -gt 1 ]]; then
    printf 'Expected one transfer archive. See --help.\n' >&2
    exit 2
fi

mkdir -p .cache/runpod .cache/tmp .cache/pip
exec 8>.cache/runpod/setup.lock
flock -n 8 || { printf 'A CS523 setup is already active.\n' >&2; exit 1; }
export TMPDIR="$PWD/.cache/tmp" PIP_CACHE_DIR="$PWD/.cache/pip"
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

if [[ $# -eq 1 ]]; then
    cs523_bundle="$(realpath -- "$1")"
    read -r cs523_expected _ < "$cs523_bundle.sha256"
    read -r cs523_actual _ < <(sha256sum -- "$cs523_bundle")
    if [[ "$cs523_actual" != "$cs523_expected" ]]; then
        printf 'Transfer archive SHA-256 mismatch.\n' >&2
        exit 1
    fi
    cs523_imported=.cache/runpod/imported_sha256
    if [[ -s "$cs523_imported" ]]; then
        if [[ "$(cat -- "$cs523_imported")" != "$cs523_actual" ]]; then
            printf 'A different transfer archive was already imported into this checkout.\n' >&2
            exit 1
        fi
    else
        if [[ -e artifacts/main/protocol.json ]]; then
            printf 'Existing experiment state found. Import the archive in a fresh checkout.\n' >&2
            exit 1
        fi
        tar --extract --file "$cs523_bundle" --no-same-owner --no-same-permissions
        sha256sum -c artifacts/main/frozen_checksums.sha256
        printf '%s\n' "$cs523_actual" > "$cs523_imported"
    fi
fi

cs523_python="${CS523_PYTHON:-python3}"
"$cs523_python" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10–3.12"'
if [[ ! -x .venv-cuda/bin/python ]]; then
    "$cs523_python" -m venv .venv-cuda
fi
.venv-cuda/bin/python -m pip install -r requirements-vision.txt
.venv-cuda/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0 torchvision==0.21.0
.venv-cuda/bin/python -m pip check
export CUDA_CACHE_PATH="$PWD/.cache/nvidia"
mkdir -p "$CUDA_CACHE_PATH"
.venv-cuda/bin/python -B -c \
    'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda:0").item())'

if [[ $# -eq 0 ]]; then
    export HF_HOME="$PWD/.cache/weights/hf-home" HF_HUB_DISABLE_XET=1
    HF_HUB_OFFLINE=0 .venv-cuda/bin/python -B -u -m cs523.runpod_inputs \
        --jobs "${CS523_DOWNLOAD_JOBS:-4}"
fi
sha256sum -c artifacts/main/frozen_checksums.sha256
