"""Wait for an eligible idle NVIDIA GPU and launch a CS523 experiment."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCK_DIRECTORY = PROJECT_ROOT / ".cache" / "gpu_wait"
MAX_IDLE_MEMORY_MIB = 256
QUERY = (
    "--query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
)
CUDA_PROBE = """
import sys
try:
    import torch
except (ImportError, OSError) as error:
    print(f"Could not import PyTorch: {error}", file=sys.stderr)
    sys.exit(2)
if torch.version.cuda is None:
    print(f"PyTorch {torch.__version__} has no NVIDIA CUDA build", file=sys.stderr)
    sys.exit(2)
result = torch.ones(1, device="cuda:0").item()
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
      f"{torch.cuda.get_device_name(0)}, cuda:0 tensor result {result}")
"""


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    pci_bus_id: tuple
    name: str
    memory_used_mib: int | None
    memory_total_mib: int | None
    utilization_percent: int | None

    @property
    def idle(self):
        return (
            self.memory_used_mib is not None
            and self.memory_used_mib <= MAX_IDLE_MEMORY_MIB
            and self.utilization_percent == 0
        )


def log(message):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def optional_int(value):
    return int(value) if value.isdecimal() else None


def query_gpus(nvidia_smi):
    try:
        completed = subprocess.run(
            [nvidia_smi, *QUERY], capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=True, timeout=15,
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or error.stdout.strip()
        raise RuntimeError(details or f"nvidia-smi exited {error.returncode}") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("nvidia-smi timed out after 15 seconds") from error
    gpus = []
    for row in csv.reader(completed.stdout.splitlines(), skipinitialspace=True):
        if row:
            index, uuid, bus, name, memory_used, memory_total, utilization = map(str.strip, row)
            bus_id = tuple(int(part, 16) for part in bus.replace(".", ":").split(":"))
            gpus.append(GPU(
                int(index), uuid, bus_id, name, optional_int(memory_used),
                optional_int(memory_total), optional_int(utilization),
            ))
    if not gpus:
        raise RuntimeError("nvidia-smi did not return any physical GPUs")
    return gpus


def inherited_visibility(environment):
    mask = environment.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return None
    tokens = mask.split(",")
    if tokens == [""] or tokens[0] == "-1":
        raise ValueError("The inherited CUDA_VISIBLE_DEVICES mask hides all GPUs.")
    if any(not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F][0-9a-fA-F-]*", token) for token in tokens):
        raise ValueError("The inherited CUDA_VISIBLE_DEVICES mask has an unsupported device identifier.")
    if any(token.isdecimal() for token in tokens) and environment.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError(
            "Numeric CUDA_VISIBLE_DEVICES requires an inherited CUDA_DEVICE_ORDER=PCI_BUS_ID "
            "for safe mapping to nvidia-smi indices."
        )
    return tokens


def eligible_devices(gpus, requested_indices, visibility):
    if visibility is None:
        allowed = {gpu.uuid for gpu in gpus}
    else:
        allowed = set()
        ordered = sorted(gpus, key=lambda gpu: gpu.pci_bus_id)
        for token in visibility:
            if token.isdecimal():
                index = int(token)
                if index >= len(ordered):
                    raise ValueError(f"Inherited CUDA ordinal {index} is absent from nvidia-smi.")
                matches = [ordered[index]]
            else:
                matches = [gpu for gpu in gpus if gpu.uuid.casefold().startswith(token.casefold())]
                if len(matches) != 1:
                    raise ValueError(f"CUDA UUID {token!r} has {len(matches)} matches in nvidia-smi.")
            if matches[0].uuid in allowed:
                raise ValueError("The inherited CUDA visibility mask refers to one GPU multiple times.")
            allowed.add(matches[0].uuid)

    indexed = {gpu.index: gpu for gpu in gpus if gpu.uuid in allowed}
    if requested_indices is None:
        return [indexed[index] for index in sorted(indexed)]
    eligible = [indexed[index] for index in requested_indices if index in indexed]
    if not eligible:
        requested = ", ".join(map(str, requested_indices))
        visible = ", ".join(map(str, sorted(indexed))) or "none"
        raise ValueError(f"No permitted GPU matches requested nvidia-smi indices {requested}. Visible indices: {visible}.")
    return eligible


def lock_identity(command):
    output = None
    for index, argument in enumerate(command):
        flag, separator, value = argument.partition("=")
        if flag in ("--output", "--output-dir"):
            if not separator:
                if index + 1 == len(command):
                    break
                value = command[index + 1]
            output = value
    if output is not None:
        return f"output {Path(output).resolve()}"
    return json.dumps([str(Path.cwd()), command])


def lock_path(kind, identifier):
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
    return LOCK_DIRECTORY / f"{kind}-{digest}.lock"


@contextmanager
def try_lock(path):
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield descriptor
    finally:
        os.close(descriptor)


def probe_cuda(executable, environment):
    try:
        completed = subprocess.run(
            [executable, "-c", CUDA_PROBE], env=environment, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=90,
        )
    except subprocess.TimeoutExpired:
        log("The CUDA tensor probe timed out after 90 seconds.")
        return False
    for line in (completed.stdout + completed.stderr).splitlines():
        log(f"CUDA probe {line}")
    if completed.returncode == 2:
        raise ValueError(f"The selected project Python cannot load NVIDIA CUDA PyTorch at {executable}.")
    if completed.returncode:
        log(f"The CUDA tensor probe exited {completed.returncode}. Returning to polling.")
        return False
    return True


def wait_for_gpu(nvidia_smi, executable, command, requested, interval, visibility, run_fd):
    previously_idle = set()
    while True:
        try:
            gpus = query_gpus(nvidia_smi)
        except (RuntimeError, ValueError) as error:
            log(f"GPU inventory unavailable. {error}")
            previously_idle.clear()
            time.sleep(interval)
            continue

        choices = eligible_devices(gpus, requested, visibility)
        idle = {gpu.uuid for gpu in choices if gpu.idle}
        for gpu in choices:
            memory = gpu.memory_used_mib if gpu.memory_used_mib is not None else "unknown"
            total = gpu.memory_total_mib if gpu.memory_total_mib is not None else "unknown"
            utilization = gpu.utilization_percent if gpu.utilization_percent is not None else "unknown"
            utilization = f"{utilization}%" if isinstance(utilization, int) else utilization
            status = "idle" if gpu.idle else "busy or unavailable"
            log(f"GPU {gpu.index} {gpu.name} {gpu.uuid}, {memory}/{total} MiB, {utilization} utilization, {status}.")

        for gpu in choices:
            if gpu.uuid not in idle or gpu.uuid not in previously_idle:
                continue
            with try_lock(lock_path("gpu", gpu.uuid)) as gpu_fd:
                if gpu_fd is None:
                    log(f"GPU {gpu.index} is reserved by another CS523 waiter or run.")
                    continue
                cuda_cache = PROJECT_ROOT / ".cache" / "nvidia"
                cuda_cache.mkdir(parents=True, exist_ok=True)
                environment = {
                    **os.environ,
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "CUDA_VISIBLE_DEVICES": gpu.uuid,
                    "CUDA_CACHE_PATH": str(cuda_cache),
                }
                log(f"GPU {gpu.index} passed two idle polls. Probing cuda:0.")
                if not probe_cuda(executable, environment):
                    idle.discard(gpu.uuid)
                    continue
                os.set_inheritable(run_fd, True)
                os.set_inheritable(gpu_fd, True)
                log(f"Launching {json.dumps([executable, *command])} on {gpu.uuid} as cuda:0.")
                os.execve(executable, [executable, *command], environment)

        previously_idle = idle
        time.sleep(interval)


def stop_waiter(signum, _frame):
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for the CUDA probe and run.")
    parser.add_argument(
        "--gpu", type=int, action="append",
        help="Restrict to an nvidia-smi index. Repeat for several. Default: all eligible GPUs."
    )
    parser.add_argument("--interval", type=float, default=60, help="Seconds between probes. Default 60.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Python arguments after --.")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Pass the Python experiment arguments after --.")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive finite number of seconds.")
    requested = None if args.gpu is None else list(dict.fromkeys(args.gpu))
    if requested is not None and any(index < 0 for index in requested):
        parser.error("--gpu indices must be nonnegative.")
    executable = shutil.which(args.python)
    if executable is None:
        parser.error(f"Python interpreter is missing or not executable: {args.python}")
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        parser.error("nvidia-smi was not found in PATH.")
    if not LOCK_DIRECTORY.resolve().is_relative_to(PROJECT_ROOT):
        parser.error("The GPU lock directory must be inside the CS523 project.")
    # Preserve venv interpreter symlinks so Python loads that venv's packages.
    executable = os.path.abspath(executable)
    try:
        visibility = inherited_visibility(os.environ)
        LOCK_DIRECTORY.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGTERM, stop_waiter)
        with try_lock(lock_path("run", lock_identity(command))) as descriptor:
            if descriptor is None:
                parser.exit(1, "This CS523 experiment already has an active waiter or run.\n")
            scope = "all eligible NVIDIA GPUs" if requested is None else f"eligible NVIDIA GPU indices {requested}"
            log(f"Polling {scope} every {args.interval:g} seconds.")
            wait_for_gpu(nvidia_smi, executable, command, requested, args.interval, visibility, descriptor)
    except KeyboardInterrupt:
        log("GPU waiting cancelled.")
        return 130
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
