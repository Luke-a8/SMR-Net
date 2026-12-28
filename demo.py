"""Train and evaluate SMR-Net on eight deterministic synthetic seismic patches."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import evaluate
import export_weights
import train


def make_dataset(root: Path) -> None:
    rng = np.random.default_rng(42)
    t, x = np.mgrid[:32, :32]
    sigma = 0.1
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        clean_dir = root / "clean" / split
        noisy_dir = root / "noisy" / "sigma_0.10" / split
        clean_dir.mkdir(parents=True)
        noisy_dir.mkdir(parents=True)
        for i in range(count):
            # Two dipping reflectors and one curved arrival, each with a Ricker wavelet.
            signal = np.zeros_like(x, dtype=float)
            for centre, amplitude in ((7, 1.0), (16, -0.75), (25, 0.45)):
                time = centre + rng.uniform(-0.25, 0.25) * (x - 16)
                if centre == 16:
                    time += 0.012 * (x - 16) ** 2
                phase = (np.pi * 0.16 * (t - time)) ** 2
                signal += amplitude * (1 - 2 * phase) * np.exp(-phase)
            patch = (2 * (signal - signal.min()) / np.ptp(signal) - 1).astype(np.float32)
            noisy = patch + rng.normal(0, sigma, patch.shape).astype(np.float32)
            np.save(clean_dir / f"{i}.npy", patch)
            np.save(noisy_dir / f"{i}.npy", noisy)
    metadata = {
        "dataset_name": "Synthetic Ricker events",
        "patch_shape": [32, 32],
        "normalization": {"name": "per_patch_minmax_to_minus_one_one"},
        "noise": {"domain": "normalized_minus_one_one", "sigmas": [sigma]},
    }
    (root / "dataset_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo"))
    out = parser.parse_args(argv).output_dir
    if out.exists() and any(out.iterdir()):
        parser.error(f"Choose a new or empty --output-dir. Found files in {out}")
    torch.set_num_threads(1)
    data, run, evaluation = out / "data", out / "train", out / "evaluation"
    make_dataset(data)
    common = [
        "--data-root", str(data), "--device", "cpu", "--no-amp", "--sigma", "0.10",
        "--num-workers", "0", "--batch-size", "2", "--no-enforce-default-counts",
    ]
    expected = train.main(common + [
        "--output-dir", str(run), "--epochs", "1", "--seed", "42",
    ])
    weights = out / "demo.pth"
    export_weights.main(["--input", str(run / "best_model.pth"), "--output", str(weights)])
    actual = evaluate.main(common + [
        "--checkpoint", str(weights), "--output-dir", str(evaluation), "--save-predictions",
    ])
    if actual["num_samples"] != 2:
        raise RuntimeError("Expected two test patches")
    for metric in ("output_psnr_db", "output_ssim", "output_snr_db", "output_mae"):
        if not math.isfinite(actual[metric]) or not math.isclose(
            actual[metric], expected[metric], abs_tol=1e-7
        ):
            raise RuntimeError(f"Checkpoint round trip failed for {metric}")
    for path in (data / "noisy/sigma_0.10/test").glob("*.npy"):
        preds = evaluation / "predictions"
        denoised = np.load(preds / "denoised" / path.name)
        noise = np.load(preds / "predicted_noise" / path.name)
        if denoised.shape != (32, 32) or noise.shape != denoised.shape:
            raise RuntimeError(f"Unexpected prediction shape for {path.name}")
        np.testing.assert_allclose(denoised + noise, np.load(path), atol=1e-6, equal_nan=False)
    print(f"PASS - 2 synthetic test patches and 4 metrics verified in {out}")


if __name__ == "__main__":
    main()
