"""Dataset loading for preprocessed clean/noisy seismic patch pairs."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_COUNTS = {"train": 8000, "val": 1000, "test": 1000}
MODEL_AXES = "time_space"


def storage_axes(metadata: Mapping[str, Any]) -> str:
    """Read the on-disk order, including survey files predating axis labels."""
    survey = str(metadata.get("dataset_name", "")).upper().split()
    default = "space_time" if survey[:1] == ["MAVO"] else MODEL_AXES
    order = metadata.get("storage", {}).get("axes", default)
    if order not in (MODEL_AXES, "space_time"):
        raise ValueError(f"Unknown patch storage axes: {order!r}")
    return order


def checkpoint_axes(checkpoint: Mapping[str, Any], metadata: Mapping[str, Any]) -> str:
    """Older training runs and v1 exports used the dataset's on-disk axes."""
    if "config" in checkpoint:
        config = checkpoint["config"]
        axes = config.get("data", {}).get("model_axes")
        if axes is None:
            axes = storage_axes(config.get("dataset_metadata", metadata))
    elif checkpoint.get("format_version") == 1:
        axes = storage_axes(metadata)
    else:
        axes = checkpoint.get("model_axes", MODEL_AXES)
    if axes not in (MODEL_AXES, "space_time"):
        raise ValueError(f"Unknown model axes: {axes!r}")
    return axes


def swap_if_needed(tensor: torch.Tensor, axes: str) -> torch.Tensor:
    """Convert between disk and network order. The transform is its own inverse."""
    if axes == MODEL_AXES:
        return tensor
    if axes == "space_time":
        return tensor.transpose(-2, -1).contiguous()
    raise ValueError(f"Unknown patch storage axes: {axes!r}")


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    sigma: float = 0.10
    train_noise_mode: str = "dynamic"
    batch_size: int = 8
    num_workers: int = 2
    prefetch_factor: int = 2
    enforce_default_counts: bool = True


def sigma_tag(sigma: float) -> str:
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return f"sigma_{sigma:.2f}"


def read_dataset_metadata(dataset_root: str | Path, sigma: float) -> dict[str, Any]:
    """Read and validate the preprocessing metadata required by the model."""

    path = Path(dataset_root) / "dataset_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read {path}: {exc}") from exc

    normalization = metadata.get("normalization", {})
    if normalization.get("name") != "per_patch_minmax_to_minus_one_one":
        raise ValueError("Expected per-patch min-max normalization to [-1, 1]")

    noise = metadata.get("noise", {})
    if noise.get("domain") != "normalized_minus_one_one":
        raise ValueError("Expected noise in the normalized [-1, 1] domain")
    available = [float(value) for value in noise.get("sigmas", [])]
    if not any(math.isclose(sigma, value, abs_tol=1e-9) for value in available):
        raise ValueError(
            f"Requested sigma={sigma}; available sigmas are {available}"
        )

    shape = metadata.get("patch_shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(int(value) <= 0 for value in shape)
    ):
        raise ValueError(f"Invalid patch_shape: {shape!r}")
    return metadata


class SeismicPairDataset(Dataset):
    """Check pairs in disk order and return [channel, time, trace or shot]."""

    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        sigma: float,
        *,
        expected_shape: Sequence[int] | None = None,
        return_path: bool = False,
        strict_pairs: bool = True,
        train_noise_mode: str = "fixed",
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if train_noise_mode not in ("fixed", "dynamic"):
            raise ValueError("train_noise_mode must be 'fixed' or 'dynamic'")
        if split != "train" and train_noise_mode != "fixed":
            raise ValueError("Dynamic noise is only supported for training")

        self.dynamic_noise = split == "train" and train_noise_mode == "dynamic"
        self.sigma = float(sigma)
        config_path = Path(dataset_root) / "dataset_config.json"
        metadata = (json.loads(config_path.read_text(encoding="utf-8"))
                    if config_path.is_file() else {})
        self.storage_axes = storage_axes(metadata)
        self.clean_root = Path(dataset_root) / "clean" / split
        self.noisy_root = (
            Path(dataset_root) / "noisy" / sigma_tag(sigma) / split
        )
        self.expected_shape = (
            None if expected_shape is None else tuple(expected_shape)
        )
        self.return_path = return_path

        if not self.clean_root.is_dir():
            raise FileNotFoundError(f"Missing clean directory: {self.clean_root}")
        if not self.dynamic_noise and not self.noisy_root.is_dir():
            raise FileNotFoundError(f"Missing noisy directory: {self.noisy_root}")

        clean = {
            path.relative_to(self.clean_root)
            for path in self.clean_root.rglob("*.npy")
        }
        if not clean:
            raise FileNotFoundError(
                f"No clean .npy files found in {self.clean_root}"
            )

        if not self.dynamic_noise:
            noisy = {
                path.relative_to(self.noisy_root)
                for path in self.noisy_root.rglob("*.npy")
            }
            missing = clean - noisy
            extra = noisy - clean
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} matching noisy file(s)"
                )
            if strict_pairs and extra:
                raise RuntimeError(
                    f"Found {len(extra)} noisy file(s) without clean matches"
                )

        self.relative_paths = sorted(clean)

    def __len__(self) -> int:
        return len(self.relative_paths)

    @staticmethod
    def _load(path: Path) -> np.ndarray:
        try:
            array = np.squeeze(np.load(path, allow_pickle=False))
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path}: {exc}") from exc
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D patch, got {array.shape}: {path}")
        array = array.astype(np.float32, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"NaN or Inf found in patch: {path}")
        return array

    def __getitem__(self, index: int):
        relative = self.relative_paths[index]
        clean = self._load(self.clean_root / relative)
        noisy = (
            None
            if self.dynamic_noise
            else self._load(self.noisy_root / relative)
        )

        if noisy is not None and clean.shape != noisy.shape:
            raise ValueError(
                f"Shape mismatch for {relative}: {clean.shape} != {noisy.shape}"
            )
        if self.expected_shape and clean.shape != self.expected_shape:
            raise ValueError(
                f"Expected {self.expected_shape}, got {clean.shape}: {relative}"
            )
        if clean.min() < -1.00001 or clean.max() > 1.00001:
            raise ValueError(f"Clean target outside [-1, 1]: {relative}")

        clean_tensor = torch.from_numpy(np.ascontiguousarray(clean)).unsqueeze(0)
        if self.dynamic_noise:
            noisy_tensor = clean_tensor + torch.randn_like(clean_tensor) * self.sigma
        else:
            noisy_tensor = torch.from_numpy(
                np.ascontiguousarray(noisy)
            ).unsqueeze(0)

        # Draw dynamic noise in disk order to preserve the seeded sample pairs.
        noisy_tensor = swap_if_needed(noisy_tensor, self.storage_axes)
        clean_tensor = swap_if_needed(clean_tensor, self.storage_axes)
        if self.return_path:
            return noisy_tensor, clean_tensor, relative.as_posix()
        return noisy_tensor, clean_tensor


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _loader_options(
    config: DatasetConfig,
    device: torch.device,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "num_workers": config.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    if config.num_workers:
        options.update(
            persistent_workers=True,
            prefetch_factor=config.prefetch_factor,
        )
    return options


def build_loaders(
    config: DatasetConfig,
    metadata: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Generator]:
    """Build deterministic train/validation/test loaders."""

    shape = tuple(int(value) for value in metadata["patch_shape"])
    datasets = {
        split: SeismicPairDataset(
            config.root,
            split,
            config.sigma,
            expected_shape=shape,
            return_path=split == "test",
            train_noise_mode=(
                config.train_noise_mode if split == "train" else "fixed"
            ),
        )
        for split in SPLITS
    }
    if config.enforce_default_counts:
        for split, expected in DEFAULT_SPLIT_COUNTS.items():
            actual = len(datasets[split])
            if actual != expected:
                raise ValueError(
                    f"Unexpected {split} count: expected {expected}, found {actual}"
                )

    options = _loader_options(config, device)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(
        datasets["train"],
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        **options,
    )
    val = DataLoader(
        datasets["val"],
        batch_size=config.batch_size,
        shuffle=False,
        **options,
    )
    test = DataLoader(
        datasets["test"],
        batch_size=config.batch_size,
        shuffle=False,
        **options,
    )
    return train, val, test, generator


def build_test_loader(
    config: DatasetConfig,
    metadata: Mapping[str, Any],
    device: torch.device,
) -> DataLoader:
    """Build the deterministic test loader used by ``evaluate.py``."""

    shape = tuple(int(value) for value in metadata["patch_shape"])
    dataset = SeismicPairDataset(
        config.root,
        "test",
        config.sigma,
        expected_shape=shape,
        return_path=True,
    )
    if config.enforce_default_counts:
        expected = DEFAULT_SPLIT_COUNTS["test"]
        if len(dataset) != expected:
            raise ValueError(
                f"Unexpected test count: expected {expected}, found {len(dataset)}"
            )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        **_loader_options(config, device),
    )


__all__ = (
    "MODEL_AXES",
    "storage_axes",
    "checkpoint_axes",
    "swap_if_needed",
    "DEFAULT_SPLIT_COUNTS",
    "DatasetConfig",
    "SeismicPairDataset",
    "build_loaders",
    "build_test_loader",
    "read_dataset_metadata",
    "sigma_tag",
)
