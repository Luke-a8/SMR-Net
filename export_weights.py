"""Export a compact SMR-Net inference checkpoint from a local training run."""

import argparse
import hashlib
from pathlib import Path

import torch

from dataset import MODEL_AXES, checkpoint_axes
from model import ARCHITECTURE_ID, ModelConfig, SMRNet


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Choose a new checkpoint path. Found {args.output}")

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("architecture_id") != ARCHITECTURE_ID:
        raise ValueError("Expected an SMR-Net training checkpoint")
    config = ModelConfig(**checkpoint["config"]["model"])
    model = SMRNet(**config.to_dict())
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if checkpoint_axes(checkpoint, {}) == "space_time":
        model.transpose_spatial_weights_()
    payload = {
        "format_version": 2,
        "model_axes": MODEL_AXES,
        "architecture_id": ARCHITECTURE_ID,
        "model_config": config.to_dict(),
        "model_state": model.state_dict(),
        "source_epoch": int(checkpoint["epoch"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save(payload, handle)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Exported {args.output} (SHA-256 {digest})")


if __name__ == "__main__":
    main()
