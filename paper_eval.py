"""Evaluate a fixed SMR-Net and inspect full-model maps on held-out patches."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import SeismicPairDataset, swap_if_needed
from evaluate import (evaluate_model, prepare_output_directory, resolve_device,
                      write_json, write_rows_csv)
from paper_protocol import TEST_SIGMAS, load_best
from prepare_dataset import noisy_patch, stable_seed


def median_rms_index(pairs) -> int:
    """Choose the first sorted reference closest to the median patch RMS."""
    rms = np.array([pairs[i][1].double().square().mean().sqrt().item()
                    for i in range(len(pairs))])
    return int(np.argmin(np.abs(rms - np.median(rms))))


def trace_errors(reference, restored, windows):
    """Compute RMSE on one-based, inclusive time intervals at full precision."""
    residual = np.asarray(restored, dtype=np.float64) - reference
    rows = []
    for first, last in windows:
        if not 1 <= first <= last <= len(residual):
            raise ValueError(f"Invalid time window [{first}, {last}]")
        rmse = np.sqrt(np.mean(residual[first - 1:last] ** 2))
        rows.append(dict(first=first, last=last, rmse=float(rmse)))
    return rows


class FixedNoise(Dataset):
    """Keep test references and regenerate AWGN without creating new splits."""

    def __init__(self, pairs, sigma: float):
        self.pairs = pairs
        self.sigma = sigma

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        original, clean, name = self.pairs[index]
        seed = stable_seed(42, "test", name, self.sigma)
        # The fixed RNG fills the patch in the original SEG-Y crop order.
        axes = self.pairs.storage_axes
        raw = swap_if_needed(clean, axes)
        generated = torch.from_numpy(noisy_patch(raw.numpy(), self.sigma, seed))
        noisy = swap_if_needed(generated, axes)
        if self.pairs.sigma == self.sigma and not torch.equal(noisy, original):
            raise ValueError(f"Stored test noise disagrees with the generation protocol for {name}")
        return noisy, clean, name


@torch.inference_mode()
def inspect_patch(model, noisy, clean, trace: int) -> dict:
    """Observe the first router and last retention gate without changing inference."""
    captured = {}

    def route(_module, _inputs, logits):
        captured["weights"] = logits.softmax(dim=1)

    def gate(_module, _inputs, keep):
        captured["keep"] = keep.mean(dim=1)

    router_hook = model.context3.router.register_forward_hook(route)
    gate_hook = model.up1.keep_gate.register_forward_hook(gate)
    try:
        restored, residual = model(noisy[None], return_noise=True)
    finally:
        router_hook.remove()
        gate_hook.remove()

    weights = captured["weights"]
    tensors = {
        "reference": clean[0], "noisy": noisy[0], "restored": restored[0, 0],
        "predicted_noise": residual[0, 0], "retention": captured["keep"][0],
        "routing_native": weights[0],
        "routing": F.interpolate(weights, size=noisy.shape[-2:], mode="nearest")[0],
    }
    arrays = {k: t.cpu().numpy() for k, t in tensors.items()}
    if not 1 <= trace <= arrays["reference"].shape[1]:
        raise ValueError("Trace number outside the displayed patch")
    arrays["mean_retention_by_time"] = arrays["retention"].mean(axis=1)
    for key in ("reference", "noisy", "restored"):
        patch = arrays[key]
        arrays[key + "_trace"] = patch[:, trace - 1]
        arrays[key + "_fk"] = np.abs(np.fft.fftshift(np.fft.fft2(patch)))
    return arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cross = sub.add_parser("cross-noise", help="Use one seed-42 model for four test levels")
    maps = sub.add_parser("maps", help="Extract full-model diagnostics for one test patch")
    for command in (cross, maps):
        command.add_argument("--data-root", required=True, type=Path)
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--output-dir", required=True, type=Path)
        command.add_argument("--device", default="auto")
    maps.add_argument("--index", type=int, help="Sorted test index (default: nearest median RMS)")
    maps.add_argument("--trace", type=int, help="One-based column (MAVO 51, VSP 64)")
    maps.add_argument("--window", type=int, nargs=2, action="append", metavar=("FIRST", "LAST"),
                      help="Inclusive one-based time interval for trace RMSE. Repeat as needed.")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    model, survey, sigma, seed = load_best(
        args.checkpoint, args.data_root, device, fixed=args.action == "cross-noise"
    )
    pairs = SeismicPairDataset(args.data_root, "test", sigma, expected_shape=(128, 128),
                               return_path=True)
    if len(pairs) != 1000:
        raise ValueError("Expected exactly 1000 held-out patches")
    metadata = dict(survey=survey, training_sigma=sigma, seed=seed, device=str(device))
    if args.action == "maps":
        index = median_rms_index(pairs) if args.index is None else args.index
        trace = args.trace if args.trace is not None else (51 if survey == "MAVO" else 64)
        if not 0 <= index < len(pairs):
            parser.error("Test index outside the split")
        noisy, clean, name = pairs[index]
        arrays = inspect_patch(model, noisy.to(device), clean, trace)
        if args.window:
            rows = trace_errors(arrays["reference_trace"], arrays["restored_trace"], args.window)
            metadata.update(windows=rows, mean_rmse=float(np.mean([r["rmse"] for r in rows])))
        output = prepare_output_directory(args.output_dir, False)
        np.savez_compressed(output / "maps.npz", **arrays)
        metadata.update(patch=name, index=index, trace=trace,
                        selection="median_rms" if args.index is None else "index",
                        axes=["time", "trace" if survey == "MAVO" else "shot"],
                        branches=["local", "horizontal", "vertical", "dilated"])
    else:
        output = prepare_output_directory(args.output_dir, False)
        summary = []
        for level in TEST_SIGMAS:
            loader = DataLoader(FixedNoise(pairs, level), batch_size=8, shuffle=False)
            metrics, rows = evaluate_model(model, loader, device, device.type == "cuda")
            write_rows_csv(rows, output / f"test_{level:.2f}.csv")
            summary.append({"test_sigma": level, **metrics})
        write_rows_csv(summary, output / "cross_noise.csv")
    write_json(output / "protocol.json", metadata)
    print(f"Wrote {args.action} diagnostics to {output}")


if __name__ == "__main__":
    main()
