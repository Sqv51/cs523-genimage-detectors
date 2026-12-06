#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
cs523_socket="$PWD/.cache/tmux.sock"
mkdir -p .cache/tmp logs
export TMPDIR="$PWD/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/.cache/weights/hf-home" HF_HUB_OFFLINE=1

if [[ $# -eq 1 && "$1" == "worker" ]]; then
    exec > >(tee -a logs/main.log) 2>&1
    trap 'cs523_exit=$?; printf "Main worker exit=%s\n" "$cs523_exit"' EXIT
    while [[ ! -s artifacts/main/manifest.csv ]]; do
        if [[ -s logs/prepare-main.log ]]; then
            if ! grep -qx 'exit=0' logs/prepare-main.log; then
                printf 'Data preparation failed. See logs/genimage-main-test.log and logs/manifest-main.log.\n' >&2
                exit 1
            fi
            printf 'Data preparation exited without a main manifest.\n' >&2
            exit 1
        fi
        printf '[%s] Waiting for the audited main manifest.\n' "$(date --iso-8601=seconds)"
        sleep 20
    done
    .venv-cuda/bin/python -B -c 'import torch; assert torch.version.cuda; print(f"CUDA runtime: {torch.__version__}; CUDA {torch.version.cuda}")'
    if ! .venv/bin/python -B -u -m cs523.eta; then
        printf 'Could not generate the pre-run runtime estimate.\n' >&2
    fi
    .venv/bin/python -B -u -m cs523.gpu_wait --python .venv-cuda/bin/python \
        --interval 30 -- -B -m cs523.full --output-dir artifacts/main --estimate-runtime
    .venv/bin/python -B -m cs523.figures --split test \
        --metrics artifacts/main/report/metrics.csv --output-dir artifacts/main/figures \
        --errors artifacts/main/report/errors.csv --manifest artifacts/main/manifest.csv \
        --data-root data/genimage
    exit
fi

touch logs/main.log logs/manifest-main.log
if ! tmux -S "$cs523_socket" has-session -t '=cs523' 2>/dev/null; then
    tmux -S "$cs523_socket" new-session -d -s cs523 -n main -c "$PWD" \
        'tail -n 80 -F logs/main.log'
    tmux -S "$cs523_socket" new-window -d -t '=cs523' -n data -c "$PWD" \
        'tail -n 12 -F logs/genimage-main-train.log logs/genimage-main-test.log logs/manifest-main.log'
    tmux -S "$cs523_socket" new-window -d -t '=cs523' -n pilot -c "$PWD" \
        'tail -n 45 -F logs/pilot.log'
fi
if ! tmux -S "$cs523_socket" list-windows -t '=cs523' -F '#{window_name}' | grep -Fxq eta; then
    tmux -S "$cs523_socket" new-window -d -t '=cs523' -n eta -c "$PWD" \
        'tail -n +1 -F logs/main.log | grep --line-buffered "^ETA "'
fi
if ! tmux -S "$cs523_socket" has-session -t '=main-run' 2>/dev/null; then
    tmux -S "$cs523_socket" new-session -d -s main-run -n worker -c "$PWD" \
        'bash scripts/queue_main.sh worker'
fi
tmux -S "$cs523_socket" list-windows -t '=cs523'
printf 'Monitor: env -u TMUX tmux -S %q attach-session -t %q\n' "$cs523_socket" '=cs523'
