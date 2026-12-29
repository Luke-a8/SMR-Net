"""Summarize completed SMR-Net runs across noise levels and seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from model import ARCHITECTURE_ID
from paper_protocol import validate_grid, validate_run


METRICS = (
    "output_psnr_db",
    "output_ssim",
    "output_snr_db",
    "output_mae",
)


def read_completed_runs(root: Path, *, paper: bool = False) -> list[dict]:
    rows: list[dict] = []
    experiment = None
    for metrics_path in sorted(root.rglob("test_metrics.json")):
        run_dir = metrics_path.parent
        config_path = run_dir / "run_config.json"
        validation_path = run_dir / "best_validation_metrics.json"
        if not config_path.is_file() or not validation_path.is_file():
            continue

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if config.get("architecture_id") != ARCHITECTURE_ID:
            continue
        if paper:
            validate_run(config)
            if metrics["num_samples"] != 1000 or validation["num_samples"] != 1000:
                raise ValueError(f"Expected 1000 samples per held-out split in {run_dir}")
        if (metrics.get("architecture_id") != ARCHITECTURE_ID
                or metrics.get("sigma") != config["data"]["sigma"]
                or metrics.get("trainable_parameters") != config["trainable_parameters"]
                or not 1 <= metrics["best_epoch"] <= config["training"]["epochs"]):
            raise ValueError(f"Inconsistent test record in {run_dir}")
        signature = (
            config["model"],
            config["dataset_metadata"],
            {k: v for k, v in config["data"].items() if k != "sigma"},
            {k: v for k, v in config["training"].items() if k != "seed"},
            metrics["num_samples"],
            validation["num_samples"],
        )
        if experiment is not None and signature != experiment:
            raise ValueError("Use a separate --runs-root for each dataset and configuration")
        experiment = signature
        with (run_dir / "training_history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        if (len(history) != config["training"]["epochs"]
                or [float(entry["epoch"]) for entry in history] != list(range(1, len(history) + 1))):
            raise ValueError(f"Incomplete training history in {run_dir}")
        best = max(history, key=lambda entry: float(entry["val_psnr"]))
        if paper and (not all(math.isfinite(float(h["val_psnr"])) for h in history)
                      or not math.isclose(validation["output_psnr_db"], metrics["best_val_psnr_db"],
                                          rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError(f"Validation scores disagree with the saved best run in {run_dir}")
        if (float(best["epoch"]) != metrics["best_epoch"]
                or not math.isclose(float(best["val_psnr"]), metrics["best_val_psnr_db"])):
            raise ValueError(f"Best epoch disagrees with the training history in {run_dir}")
        row = {
            "architecture_id": ARCHITECTURE_ID,
            "sigma": float(config["data"]["sigma"]),
            "seed": int(config["training"]["seed"]),
            "trainable_parameters": int(config["trainable_parameters"]),
            "best_epoch": int(float(metrics["best_epoch"])),
            "run_dir": str(run_dir),
        }
        for metric in METRICS:
            row[f"test_{metric}"] = float(metrics[metric])
            row[f"val_{metric}"] = float(validation[metric])
            if not all(math.isfinite(row[f"{split}_{metric}"]) for split in ("test", "val")):
                raise ValueError(f"Nonfinite {metric} in {run_dir}")
        rows.append(row)
    if paper:
        validate_grid(rows)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["sigma"]].append(row)

    metric_names = tuple(
        f"{split}_{metric}"
        for split in ("test", "val")
        for metric in METRICS
    )
    output: list[dict] = []
    for sigma, values in sorted(grouped.items()):
        if len({row["seed"] for row in values}) != len(values):
            raise ValueError(f"Duplicate seeds at sigma={sigma}")
        record = {
            "architecture_id": ARCHITECTURE_ID,
            "sigma": sigma,
            "num_seeds": len(values),
            "seeds": ",".join(
                str(value["seed"])
                for value in sorted(values, key=lambda item: item["seed"])
            ),
            "trainable_parameters": values[0]["trainable_parameters"],
        }
        for name in metric_names:
            samples = [value[name] for value in values]
            record[f"{name}_mean"] = statistics.fmean(samples)
            record[f"{name}_std"] = (
                statistics.stdev(samples)
                if len(samples) > 1
                else None
            )
        record["best_epoch_mean"] = statistics.fmean(
            value["best_epoch"] for value in values
        )
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="Summarize completed SMR-Net experiments"
    )
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper", action="store_true",
                        help="Require the six main runs and the paper settings for one survey")
    args = parser.parse_args(argv)

    rows = read_completed_runs(args.runs_root, paper=args.paper)
    if not rows:
        raise FileNotFoundError(
            f"No completed SMR-Net runs found below {args.runs_root}"
        )
    summary = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "runs.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    payload = {
        "architecture_id": ARCHITECTURE_ID,
        "runs": rows,
        "summary": summary,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


if __name__ == "__main__":
    main()
