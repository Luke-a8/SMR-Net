"""Consistency checks for the full SMR-Net experiments in the manuscript."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from dataset import DEFAULT_SPLIT_COUNTS, MODEL_AXES, read_dataset_metadata, storage_axes
from evaluate import safe_torch_load
from model import ARCHITECTURE_ID, ModelConfig, REFERENCE_TRAINABLE_PARAMETERS, SMRNet

SEEDS = (42, 43, 44)
TRAIN_SIGMAS = (0.10, 0.20)
TEST_SIGMAS = (0.10, 0.15, 0.20, 0.25)


def validate_run(config: dict) -> str:
    """Validate the recorded configuration and return the survey name."""
    metadata = config["dataset_metadata"]
    survey = metadata["dataset_name"].split()[0]
    if survey not in ("MAVO", "VSP"):
        raise ValueError("Expected a MAVO or VSP dataset")
    preparation = metadata["preparation"]
    if (metadata["patch_shape"] != [128, 128]
            or storage_axes(metadata) != ("space_time" if survey == "MAVO" else MODEL_AXES)
            or metadata["split_counts"] != DEFAULT_SPLIT_COUNTS
            or preparation["split_seed"] != 2026
            or (survey == "VSP" and preparation["crop_seed"] != 2026)
            or metadata["normalization"]["name"] != "per_patch_minmax_to_minus_one_one"
            or metadata["noise"]["global_seed"] != 42
            or metadata["noise"]["clip_noisy_to_minus_one_one"]
            or metadata["noise"]["type"] != "additive_white_gaussian_noise"):
        raise ValueError("Unexpected survey preparation for the paper protocol")
    if (config["architecture_id"] != ARCHITECTURE_ID
            or config["model"] != ModelConfig().to_dict()
            or config["trainable_parameters"] != REFERENCE_TRAINABLE_PARAMETERS):
        raise ValueError("Expected the default full SMR-Net")
    data, training = config["data"], config["training"]
    if (data["sigma"] not in TRAIN_SIGMAS
            or data["sigma"] not in metadata["noise"]["sigmas"]
            or training["seed"] not in SEEDS):
        raise ValueError("Unexpected training noise level or seed")
    for settings, expected in (
        (data, dict(model_axes=MODEL_AXES, batch_size=8, train_noise_mode="dynamic",
                    enforce_default_counts=True)),
        (training, dict(epochs=200, learning_rate=1e-4, weight_decay=1e-4,
                        grad_clip=1.0, scheduler_factor=0.5, scheduler_patience=10,
                        min_learning_rate=1e-7, amp=True, deterministic=True)),
    ):
        for key, value in expected.items():
            if settings.get(key) != value:
                raise ValueError(f"Expected {key}={value!r} for the paper protocol")
    return survey


def validate_grid(rows: list[dict]) -> None:
    expected = {(s, seed) for s in TRAIN_SIGMAS for seed in SEEDS}
    actual = {(row["sigma"], row["seed"]) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Expected one run per sigma (0.10, 0.20) and seed (42, 43, 44)")


def load_best(path: Path, root: Path, device: torch.device, *, fixed: bool):
    """Read a full training checkpoint and check the recorded validation maximum."""
    state = safe_torch_load(path, torch.device("cpu"))
    if state.get("architecture_id") != ARCHITECTURE_ID or "config" not in state:
        raise ValueError("Use best_model.pth from train.py with its full run configuration")
    config = state["config"]
    survey = validate_run(config)
    sigma, seed = config["data"]["sigma"], config["training"]["seed"]
    if fixed and (sigma != 0.10 or seed != 42):
        raise ValueError("This evaluation requires the sigma 0.10, seed 42 checkpoint")
    if read_dataset_metadata(root, sigma) != config["dataset_metadata"]:
        raise ValueError("The dataset metadata differs from the training run")
    history = state["history"]
    scores = history["val_psnr"]
    if (not scores or len(scores) != state["epoch"]
            or history["epoch"] != list(range(1, len(scores) + 1))
            or not all(math.isfinite(score) for score in scores)):
        raise ValueError("Invalid validation history")
    if scores.index(max(scores)) + 1 != state["epoch"] or max(scores) != state["best_val_psnr"]:
        raise ValueError("Use the checkpoint selected by highest validation PSNR")
    model = SMRNet()
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval().to(device), survey, sigma, seed
