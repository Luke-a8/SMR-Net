"""Evaluate a released SMR-Net checkpoint on the fixed test split."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from dataset import MODEL_AXES, DatasetConfig, build_test_loader, checkpoint_axes, read_dataset_metadata
from metrics import MetricAccumulator
from model import (
    ARCHITECTURE_ID,
    REFERENCE_TRAINABLE_PARAMETERS,
    ModelConfig,
    SMRNet,
    count_trainable_parameters,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the final SMR-Net model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enforce-default-counts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--overwrite-existing-files", action="store_true")
    args = parser.parse_args(argv)

    if args.sigma <= 0 or args.batch_size <= 0 or args.prefetch_factor <= 0:
        parser.error("sigma, batch size, and prefetch factor must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    return args


def resolve_device(specification: str) -> torch.device:
    if specification.lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(specification)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable: {specification}")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device is out of range: {specification}")
    return device


def autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    except AttributeError:
        return torch.cuda.amp.autocast(dtype=torch.float16)


def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Older project checkpoints record torch.__version__ as the trusted
    # PyTorch-owned TorchVersion string subclass.
    try:
        from torch.torch_version import TorchVersion

        torch.serialization.add_safe_globals([TorchVersion])
    except (AttributeError, ImportError):
        pass
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Safe loading requires torch.load(..., weights_only=True) support"
        ) from exc
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a checkpoint dictionary, got {type(checkpoint)}")
    return checkpoint


def model_config_from_checkpoint(checkpoint: Mapping[str, Any]) -> ModelConfig:
    raw = checkpoint.get("model_config")
    if raw is None:
        raw = checkpoint.get("config", {}).get("model", {})
    allowed = set(ModelConfig.__dataclass_fields__)
    values = {key: value for key, value in dict(raw).items() if key in allowed}
    return ModelConfig(**values)


def model_state_from_checkpoint(
    checkpoint: Mapping[str, Any],
) -> Mapping[str, torch.Tensor]:
    if "model_state" in checkpoint:
        return checkpoint["model_state"]
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint
    raise KeyError("Checkpoint does not contain a model_state")


def unpack_batch(batch):
    if len(batch) != 3:
        raise ValueError("The test loader must return noisy, clean, and path")
    return batch[0], batch[1], list(batch[2])


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    criterion = nn.L1Loss()
    accumulator = MetricAccumulator(collect_per_sample=True)
    for batch in loader:
        noisy, clean, paths = unpack_batch(batch)
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        with autocast_context(amp_enabled):
            output = model(noisy)
            loss = criterion(output, clean)
        accumulator.update(output, noisy, clean, float(loss.item()), paths)
    return accumulator.compute(), accumulator.rows


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def save_predictions(
    model: nn.Module,
    loader,
    device: torch.device,
    output_dir: Path,
    amp_enabled: bool,
) -> None:
    model.eval()
    for batch in loader:
        noisy, _, paths = unpack_batch(batch)
        noisy = noisy.to(device, non_blocking=True)
        with autocast_context(amp_enabled):
            denoised, predicted_noise = model(noisy, return_noise=True)
        for index, relative in enumerate(paths):
            for kind, tensor in (
                ("denoised", denoised[index, 0]),
                ("predicted_noise", predicted_noise[index, 0]),
            ):
                destination = output_dir / "predictions" / kind / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.save(
                    destination,
                    tensor.detach().cpu().numpy().astype(np.float32),
                )


def prepare_output_directory(path: Path, overwrite: bool) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output}. "
            "Use --overwrite-existing-files to replace generated files only."
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    args = parse_args(argv)
    device = resolve_device(args.device)
    output_dir = prepare_output_directory(
        args.output_dir,
        args.overwrite_existing_files,
    )
    checkpoint = safe_torch_load(args.checkpoint, device)
    architecture_id = checkpoint.get("architecture_id")
    if architecture_id not in (None, ARCHITECTURE_ID):
        raise ValueError(
            f"Expected architecture_id={ARCHITECTURE_ID!r}, "
            f"found {architecture_id!r}"
        )

    model_config = model_config_from_checkpoint(checkpoint)
    model = SMRNet(**model_config.to_dict()).to(device)
    model.load_state_dict(model_state_from_checkpoint(checkpoint), strict=True)
    parameters = count_trainable_parameters(model)
    if model_config == ModelConfig() and parameters != REFERENCE_TRAINABLE_PARAMETERS:
        raise RuntimeError(
            "Parameter count mismatch: "
            f"expected {REFERENCE_TRAINABLE_PARAMETERS:,}, found {parameters:,}"
        )

    dataset_config = DatasetConfig(
        root=args.data_root,
        sigma=args.sigma,
        train_noise_mode="fixed",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        enforce_default_counts=args.enforce_default_counts,
    )
    metadata = read_dataset_metadata(dataset_config.root, dataset_config.sigma)
    if checkpoint_axes(checkpoint, metadata) == "space_time":
        model.transpose_spatial_weights_()
    loader = build_test_loader(dataset_config, metadata, device)
    amp_enabled = args.amp and device.type == "cuda"
    metrics, rows = evaluate_model(model, loader, device, amp_enabled)
    metrics.update(
        {
            "architecture_id": ARCHITECTURE_ID,
            "prediction_axes": MODEL_AXES,
            "sigma": args.sigma,
            "trainable_parameters": float(parameters),
            "checkpoint_epoch": float(
                checkpoint.get("epoch", checkpoint.get("source_epoch", -1))
            ),
        }
    )
    write_json(output_dir / "test_metrics.json", metrics)
    write_rows_csv(rows, output_dir / "test_per_sample_metrics.csv")
    if args.save_predictions:
        save_predictions(model, loader, device, output_dir, amp_enabled)

    print(
        f"[TEST] PSNR={metrics['output_psnr_db']:.4f} dB | "
        f"SSIM={metrics['output_ssim']:.6f} | "
        f"SNR={metrics['output_snr_db']:.4f} dB | "
        f"MAE={metrics['output_mae']:.6f}"
    )
    print(f"[DONE] Results saved to {output_dir}")
    return metrics


if __name__ == "__main__":
    main()


