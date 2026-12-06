#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

case "$*" in
    ''|--foreground) ;;
    -h|--help)
        printf 'Usage: bash scripts/runpod_run.sh [--foreground]\n'
        printf 'The default launch is detached. Follow logs/runpod-main.log.\n'
        exit
        ;;
    *) printf 'Unexpected argument. See --help.\n' >&2; exit 2 ;;
esac

mkdir -p .cache/runpod .cache/tmp .cache/nvidia logs
export TMPDIR="$PWD/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH="$PWD/.cache/nvidia"
export HF_HOME="$PWD/.cache/weights/hf-home" HF_HUB_OFFLINE=1

if [[ ! -x .venv-cuda/bin/python || ! -s artifacts/main/manifest.csv ]]; then
    printf 'Run scripts/runpod_setup.sh to prepare the data and CUDA environment.\n' >&2
    exit 1
fi
if ! command -v flock >/dev/null; then
    printf 'Install util-linux on the Pod to use the experiment lock.\n' >&2
    exit 1
fi

cs523_lock=.cache/runpod/experiment.lock
if [[ $# -eq 0 ]]; then
    flock -n "$cs523_lock" true || { printf 'A CS523 RunPod worker is already active.\n' >&2; exit 1; }
    nohup bash scripts/runpod_run.sh --foreground >>logs/runpod-main.log 2>&1 </dev/null &
    printf 'Started worker PID %s. Follow with tail -F logs/runpod-main.log\n' "$!"
    exit
fi

exec 9>"$cs523_lock"
flock -n 9 || { printf 'A CS523 RunPod worker is already active.\n' >&2; exit 1; }
trap 'cs523_exit=$?; printf "RunPod worker exit=%s\n" "$cs523_exit"' EXIT
sha256sum -c artifacts/main/frozen_checksums.sha256
.venv-cuda/bin/python -B -c \
    'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda:0").item())'
.venv-cuda/bin/python -B -u -m cs523.full --device cuda:0 --estimate-runtime
.venv-cuda/bin/python -B -m cs523.figures --split test \
    --metrics artifacts/main/report/metrics.csv --output-dir artifacts/main/figures \
    --errors artifacts/main/report/errors.csv --manifest artifacts/main/manifest.csv \
    --data-root data/genimage
