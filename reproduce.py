"""Generate or execute the paper's sigma/seed training matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from model import ARCHITECTURE_ID


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the SMR-Net experiment matrix",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.10, 0.20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--devices", nargs="+", default=["auto"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiment_manifest.json"),
    )
    args = parser.parse_args(argv)
    if any(value <= 0 for value in args.sigmas):
        parser.error("all sigma values must be positive")
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch size must be positive")
    return args


def build_commands(args: argparse.Namespace) -> list[dict]:
    records: list[dict] = []
    devices = args.devices or ["auto"]
    train_script = Path(__file__).with_name("train.py")
    for index, (sigma, seed) in enumerate(
        (sigma, seed) for sigma in args.sigmas for seed in args.seeds
    ):
        device = devices[index % len(devices)]
        output_dir = (
            args.output_root
            / f"sigma_{sigma:.2f}"
            / f"seed_{seed}"
        )
        command = [
            sys.executable,
            str(train_script),
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(output_dir),
            "--sigma",
            str(sigma),
            "--seed",
            str(seed),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            device,
        ]
        records.append(
            {
                "architecture_id": ARCHITECTURE_ID,
                "sigma": sigma,
                "seed": seed,
                "device": device,
                "output_dir": str(output_dir),
                "command": command,
            }
        )
    return records


def main(argv: Sequence[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    records = build_commands(args)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for index, record in enumerate(records, start=1):
        printable = subprocess.list2cmdline(record["command"])
        print(f"[{index:02d}/{len(records):02d}] {printable}")
        if args.execute:
            subprocess.run(record["command"], check=True)
    if not args.execute:
        print("Dry run only. Add --execute to run sequentially.")
    print(f"Manifest: {args.manifest}")
    return records


if __name__ == "__main__":
    main()
