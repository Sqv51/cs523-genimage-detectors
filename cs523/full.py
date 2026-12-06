"""Run the frozen main fit, held-out evaluation, and report in that order."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def invoke(module, *arguments):
    command = [sys.executable, "-B", "-u", "-m", module, *map(str, arguments)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/main/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/main"))
    parser.add_argument("--data-root", type=Path, default=Path("data/genimage"))
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--estimate-runtime", action="store_true",
                        help="Benchmark runtime on pilot validation images before the main fit.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.estimate_runtime:
        try:
            invoke(
                "cs523.eta", "--benchmark", "--manifest", args.manifest,
                "--config", args.config, "--device", args.device,
                "--workers", args.workers, "--cpu-threads", args.cpu_threads,
            )
        except subprocess.CalledProcessError as error:
            print(f"Runtime benchmark exited {error.returncode}. Continuing to the main fit.", flush=True)
    common = [
        "--manifest", args.manifest, "--output-dir", args.output_dir,
        "--data-root", args.data_root, "--device", args.device,
        "--cpu-threads", args.cpu_threads, "--workers", args.workers,
    ]
    invoke(
        "cs523.run", "--stage", "fit", *common,
        "--epochs", config["epochs"], "--batch-size", config["batch_size"],
        "--learning-rate", config["learning_rate"],
        "--methods", *config["methods"], "--seeds", *config["seeds"],
        "--conditions", *config["conditions"],
    )
    invoke("cs523.run", "--stage", "test", *common)
    predictions = sorted((args.output_dir / "predictions" / "test").glob("*.csv"))
    invoke(
        "cs523.report", "--predictions", *predictions,
        "--output-dir", args.output_dir / "report", "--bootstrap", args.bootstrap,
    )


if __name__ == "__main__":
    main()
