"""Train and test the final SMR-Net model."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from dataset import MODEL_AXES, DatasetConfig, build_loaders, read_dataset_metadata, storage_axes
from metrics import MetricAccumulator
from model import (
    ARCHITECTURE_ID,
    REFERENCE_TRAINABLE_PARAMETERS,
    ModelConfig,
    SMRNet,
    count_trainable_parameters,
)


HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_psnr",
    "val_ssim",
    "val_snr_db",
    "val_mae",
    "learning_rate",
    "epoch_seconds",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the final SMR-Net model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--train-noise-mode",
        choices=("dynamic", "fixed"),
        default="dynamic",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=10)
    parser.add_argument("--min-learning-rate", type=float, default=1e-7)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enforce-default-counts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)

    positive = {
        "sigma": args.sigma,
        "epochs": args.epochs,
        "batch-size": args.batch_size,
        "prefetch-factor": args.prefetch_factor,
        "learning-rate": args.learning_rate,
    }
    for name, value in positive.items():
        if value <= 0:
            parser.error(f"--{name} must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.weight_decay < 0 or args.grad_clip < 0:
        parser.error("weight decay and gradient clipping must be non-negative")
    if args.min_learning_rate < 0:
        parser.error("--min-learning-rate must be non-negative")
    if not 0 < args.scheduler_factor < 1:
        parser.error("--scheduler-factor must be in (0, 1)")
    if args.scheduler_patience < 0:
        parser.error("--scheduler-patience must be non-negative")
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


def set_seed(seed: int, deterministic: bool) -> None:
    if deterministic and torch.cuda.is_available():
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace is None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        elif workspace not in (":4096:8", ":16:8"):
            raise RuntimeError(
                "Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG "
                "to be ':4096:8' or ':16:8'"
            )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = torch.cuda.is_available() and not deterministic
    torch.use_deterministic_algorithms(deterministic)


def autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    except AttributeError:
        return torch.cuda.amp.autocast(dtype=torch.float16)


def create_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_history(history: dict[str, list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_FIELDS))
        writer.writeheader()
        for index in range(len(history["epoch"])):
            writer.writerow(
                {field: history[field][index] for field in HISTORY_FIELDS}
            )


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    """Load tensor-only project checkpoints without arbitrary pickle globals."""

    # ``torch.__version__`` is a ``TorchVersion`` (a ``str`` subclass) in
    # PyTorch 2.5. Older project checkpoints stored that value in their run
    # metadata, so allow this trusted PyTorch-owned type while retaining
    # ``weights_only=True`` for every other checkpoint object.
    try:
        from torch.torch_version import TorchVersion

        torch.serialization.add_safe_globals([TorchVersion])
    except (AttributeError, ImportError):
        pass
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Safe checkpoint loading requires a PyTorch version that supports "
            "torch.load(..., weights_only=True)"
        ) from exc
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a checkpoint dictionary, got {type(checkpoint)}")
    return checkpoint


def prepare_output_directory(output_dir: Path, resume: Path | None) -> Path:
    """Create an output directory without deleting any existing path."""

    output = output_dir.expanduser().resolve()
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
    if resume is not None:
        if resume.resolve() != output / "last_model.pth":
            raise ValueError("Resume from last_model.pth in the original output directory")
        if not (output / "best_model.pth").is_file():
            raise FileNotFoundError("Resume requires best_model.pth from the same run")
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(
            f"Output directory is not empty: {output}. "
            "Choose a new directory or resume an existing run."
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def _capture_rng_state() -> dict[str, Any]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": {
            "version": int(python_state[0]),
            "state": torch.tensor(python_state[1], dtype=torch.int64),
            "gaussian": python_state[2],
        },
        "numpy": {
            "name": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any] | None) -> None:
    if not state:
        return
    python_state = state["python"]
    random.setstate(
        (
            int(python_state["version"]),
            tuple(int(value) for value in python_state["state"].tolist()),
            python_state["gaussian"],
        )
    )
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["name"]),
            numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_state["position"]),
            int(numpy_state["has_gaussian"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def unpack_batch(batch):
    if len(batch) == 2:
        return batch[0], batch[1], None
    if len(batch) == 3:
        return batch[0], batch[1], list(batch[2])
    raise ValueError(f"Unexpected batch with {len(batch)} elements")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    amp_enabled: bool,
    *,
    collect_per_sample: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    criterion = nn.L1Loss()
    accumulator = MetricAccumulator(collect_per_sample)
    for batch in loader:
        noisy, clean, paths = unpack_batch(batch)
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        with autocast_context(amp_enabled):
            output = model(noisy)
            loss = criterion(output, clean)
        accumulator.update(output, noisy, clean, float(loss.item()), paths)
    return accumulator.compute(), accumulator.rows


class Trainer:
    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer,
        scheduler,
        scaler,
        device: torch.device,
        train_loader,
        val_loader,
        train_generator: torch.Generator,
        output_dir: Path,
        amp_enabled: bool,
        grad_clip: float,
        run_config: Mapping[str, Any],
        dataset_metadata: Mapping[str, Any],
    ) -> None:
        self.model = model
        self.criterion = nn.L1Loss()
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.train_generator = train_generator
        self.output_dir = output_dir
        self.amp_enabled = amp_enabled
        self.grad_clip = grad_clip
        self.run_config = dict(run_config)
        self.dataset_metadata = dict(dataset_metadata)
        self.best_val_psnr = -float("inf")
        self.history = {field: [] for field in HISTORY_FIELDS}

    def train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in self.train_loader:
            noisy, clean, _ = unpack_batch(batch)
            noisy = noisy.to(self.device, non_blocking=True)
            clean = clean.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.amp_enabled):
                loss = self.criterion(self.model(noisy), clean)
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.grad_clip,
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += float(loss.item()) * noisy.shape[0]
            total_samples += noisy.shape[0]
        if not total_samples:
            raise RuntimeError("Training loader is empty")
        return total_loss / total_samples

    def _checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        return {
            "format_version": 1,
            "architecture_id": ARCHITECTURE_ID,
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_val_psnr": self.best_val_psnr,
            "history": self.history,
            "config": self.run_config,
            "dataset_metadata": self.dataset_metadata,
            "rng_state": _capture_rng_state(),
            "train_generator_state": self.train_generator.get_state(),
        }

    def fit(self, start_epoch: int, epochs: int) -> None:
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            train_loss = self.train_one_epoch()
            metrics, _ = evaluate_loader(
                self.model,
                self.val_loader,
                self.device,
                self.amp_enabled,
            )
            self.scheduler.step(metrics["loss"])
            elapsed = time.perf_counter() - started

            values = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": metrics["loss"],
                "val_psnr": metrics["output_psnr_db"],
                "val_ssim": metrics["output_ssim"],
                "val_snr_db": metrics["output_snr_db"],
                "val_mae": metrics["output_mae"],
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "epoch_seconds": elapsed,
            }
            for field, value in values.items():
                self.history[field].append(value)

            is_best = metrics["output_psnr_db"] > self.best_val_psnr
            if is_best:
                self.best_val_psnr = metrics["output_psnr_db"]
            payload = self._checkpoint_payload(epoch)
            atomic_torch_save(payload, self.output_dir / "last_model.pth")
            if is_best:
                atomic_torch_save(payload, self.output_dir / "best_model.pth")
            write_history(self.history, self.output_dir / "training_history.csv")

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train={train_loss:.6f} | val={metrics['loss']:.6f} | "
                f"PSNR={metrics['output_psnr_db']:.4f} dB | "
                f"SSIM={metrics['output_ssim']:.6f} | {elapsed:.1f}s"
            )

    def resume(self, path: Path, expected_model_config: ModelConfig) -> int:
        # Generator states must remain on the CPU when resuming a CUDA run.
        checkpoint = safe_torch_load(path, torch.device("cpu"))
        if checkpoint.get("architecture_id") != ARCHITECTURE_ID:
            raise ValueError(
                f"Checkpoint architecture is not {ARCHITECTURE_ID!r}"
            )
        saved_model = checkpoint.get("config", {}).get("model", {})
        if saved_model != expected_model_config.to_dict():
            raise ValueError("Checkpoint model configuration does not match")
        saved = checkpoint["config"]
        for field in ("data", "dataset_metadata"):
            if saved[field] != self.run_config[field]:
                raise ValueError(f"Resume requires the same {field}")
        for name, value in self.run_config["training"].items():
            if name != "epochs" and saved["training"].get(name) != value:
                raise ValueError(f"Resume requires the same {name}")
        if self.run_config["training"]["epochs"] <= int(checkpoint["epoch"]):
            raise ValueError("Set --epochs above the last completed epoch")
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.scaler.load_state_dict(checkpoint.get("scaler_state", {}))
        self.best_val_psnr = float(checkpoint["best_val_psnr"])
        self.history = checkpoint["history"]
        if "train_generator_state" in checkpoint:
            self.train_generator.set_state(checkpoint["train_generator_state"])
        _restore_rng_state(checkpoint.get("rng_state"))
        return int(checkpoint["epoch"]) + 1


def build_run_config(
    args: argparse.Namespace,
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    device: torch.device,
    metadata: Mapping[str, Any],
    parameters: int,
) -> dict[str, Any]:
    return {
        "architecture_id": ARCHITECTURE_ID,
        "model": model_config.to_dict(),
        "data": {
            "root": str(dataset_config.root),
            "model_axes": MODEL_AXES,
            "sigma": dataset_config.sigma,
            "train_noise_mode": dataset_config.train_noise_mode,
            "batch_size": dataset_config.batch_size,
            "num_workers": dataset_config.num_workers,
            "prefetch_factor": dataset_config.prefetch_factor,
            "enforce_default_counts": dataset_config.enforce_default_counts,
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "scheduler_factor": args.scheduler_factor,
            "scheduler_patience": args.scheduler_patience,
            "min_learning_rate": args.min_learning_rate,
            "seed": args.seed,
            "amp": args.amp,
            "deterministic": args.deterministic,
        },
        "resolved_device": str(device),
        "trainable_parameters": parameters,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            # Store a plain string rather than PyTorch's TorchVersion subclass.
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "dataset_metadata": metadata,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    args = parse_args(argv)
    device = resolve_device(args.device)
    set_seed(args.seed, args.deterministic)
    output_dir = prepare_output_directory(args.output_dir, args.resume)

    model_config = ModelConfig()
    dataset_config = DatasetConfig(
        root=args.data_root,
        sigma=args.sigma,
        train_noise_mode=args.train_noise_mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        enforce_default_counts=args.enforce_default_counts,
    )
    metadata = read_dataset_metadata(dataset_config.root, dataset_config.sigma)
    train_loader, val_loader, test_loader, train_generator = build_loaders(
        dataset_config,
        metadata,
        device,
        args.seed,
    )

    model = SMRNet(**model_config.to_dict())
    if storage_axes(metadata) == "space_time":
        # Preserve the physical orientation of filters for a given random seed.
        model.transpose_spatial_weights_()
    model.to(device)
    parameters = count_trainable_parameters(model)
    if parameters != REFERENCE_TRAINABLE_PARAMETERS:
        raise RuntimeError(
            "Parameter count mismatch: "
            f"expected {REFERENCE_TRAINABLE_PARAMETERS:,}, found {parameters:,}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.99),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        min_lr=args.min_learning_rate,
    )
    amp_enabled = args.amp and device.type == "cuda"
    run_config = build_run_config(
        args,
        model_config,
        dataset_config,
        device,
        metadata,
        parameters,
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=create_grad_scaler(amp_enabled),
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        train_generator=train_generator,
        output_dir=output_dir,
        amp_enabled=amp_enabled,
        grad_clip=args.grad_clip,
        run_config=run_config,
        dataset_metadata=metadata,
    )
    start_epoch = (
        trainer.resume(args.resume, model_config) if args.resume is not None else 1
    )
    write_json(output_dir / "run_config.json", run_config)
    started = time.perf_counter()
    trainer.fit(start_epoch, args.epochs)

    best = safe_torch_load(output_dir / "best_model.pth", device)
    model.load_state_dict(best["model_state"], strict=True)
    validation_metrics, _ = evaluate_loader(
        model,
        val_loader,
        device,
        amp_enabled,
    )
    write_json(
        output_dir / "best_validation_metrics.json",
        validation_metrics,
    )
    test_metrics, rows = evaluate_loader(
        model,
        test_loader,
        device,
        amp_enabled,
        collect_per_sample=True,
    )
    test_metrics.update(
        {
            "architecture_id": ARCHITECTURE_ID,
            "best_epoch": float(best["epoch"]),
            "best_val_psnr_db": float(best["best_val_psnr"]),
            "sigma": args.sigma,
            "trainable_parameters": float(parameters),
            "total_training_seconds": time.perf_counter() - started,
        }
    )
    write_json(output_dir / "test_metrics.json", test_metrics)
    write_rows_csv(rows, output_dir / "test_per_sample_metrics.csv")

    print(
        f"[TEST] PSNR={test_metrics['output_psnr_db']:.4f} dB | "
        f"SSIM={test_metrics['output_ssim']:.6f} | "
        f"SNR={test_metrics['output_snr_db']:.4f} dB | "
        f"MAE={test_metrics['output_mae']:.6f}"
    )
    print(f"[DONE] Results saved to {output_dir}")
    return test_metrics


if __name__ == "__main__":
    main()


