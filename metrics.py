"""Evaluation metrics for seismic denoising."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def to_metric_01(x: torch.Tensor) -> torch.Tensor:
    """Clip ``[-1, 1]`` model values and map them to ``[0, 1]``."""

    return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)


def sample_psnr_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[list[float], list[float]]:
    """Compute PSNR and SSIM independently for every sample."""

    pred = to_metric_01(prediction).detach().cpu().numpy()
    truth = to_metric_01(target).detach().cpu().numpy()
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    for index in range(pred.shape[0]):
        prediction_2d = pred[index, 0]
        target_2d = truth[index, 0]
        if np.array_equal(target_2d, prediction_2d):
            psnr_values.append(float("inf"))
        else:
            psnr_values.append(
                float(
                    peak_signal_noise_ratio(
                        target_2d,
                        prediction_2d,
                        data_range=1.0,
                    )
                )
            )
        ssim_values.append(
            float(
                structural_similarity(
                    target_2d,
                    prediction_2d,
                    data_range=1.0,
                )
            )
        )
    return psnr_values, ssim_values


def sample_snr_mae(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[list[float], list[float]]:
    """Compute SNR and MAE in the signed normalized domain."""

    prediction64 = prediction.detach().to(dtype=torch.float64)
    target64 = target.detach().to(dtype=torch.float64)
    reduce_dims = tuple(range(1, prediction64.ndim))
    signal_energy = target64.square().sum(dim=reduce_dims)
    error = target64 - prediction64
    error_energy = error.square().sum(dim=reduce_dims)
    mae_values = error.abs().mean(dim=reduce_dims)

    snr_values: list[float] = []
    for signal, residual in zip(signal_energy, error_energy):
        signal_value = float(signal.item())
        error_value = float(residual.item())
        if error_value == 0.0:
            snr_values.append(float("inf"))
        elif signal_value == 0.0:
            snr_values.append(-float("inf"))
        else:
            snr_values.append(
                float(10.0 * np.log10(signal_value / error_value))
            )
    return snr_values, [float(value.item()) for value in mae_values]


class MetricAccumulator:
    """Aggregate loss and denoising metrics by sample."""

    def __init__(self, collect_per_sample: bool = False) -> None:
        self.collect_per_sample = collect_per_sample
        self.total_loss = 0.0
        self.total_samples = 0
        self.output_psnr: list[float] = []
        self.output_ssim: list[float] = []
        self.input_psnr: list[float] = []
        self.input_ssim: list[float] = []
        self.output_snr: list[float] = []
        self.output_mae: list[float] = []
        self.input_snr: list[float] = []
        self.input_mae: list[float] = []
        self.rows: list[dict[str, Any]] = []

    def update(
        self,
        output: torch.Tensor,
        noisy: torch.Tensor,
        clean: torch.Tensor,
        loss: float,
        paths: Sequence[str] | None = None,
    ) -> None:
        output_psnr, output_ssim = sample_psnr_ssim(output, clean)
        input_psnr, input_ssim = sample_psnr_ssim(noisy, clean)
        output_snr, output_mae = sample_snr_mae(output, clean)
        input_snr, input_mae = sample_snr_mae(noisy, clean)
        size = output.shape[0]
        offset = self.total_samples

        self.total_loss += float(loss) * size
        self.total_samples += size
        self.output_psnr.extend(output_psnr)
        self.output_ssim.extend(output_ssim)
        self.input_psnr.extend(input_psnr)
        self.input_ssim.extend(input_ssim)
        self.output_snr.extend(output_snr)
        self.output_mae.extend(output_mae)
        self.input_snr.extend(input_snr)
        self.input_mae.extend(input_mae)

        if self.collect_per_sample:
            names = (
                list(paths)
                if paths
                else [f"sample_{offset + index:06d}" for index in range(size)]
            )
            if len(names) != size:
                raise ValueError(
                    f"Expected {size} paths for the batch, found {len(names)}"
                )
            for index, name in enumerate(names):
                self.rows.append(
                    {
                        "relative_path": name,
                        "input_psnr_db": input_psnr[index],
                        "input_ssim": input_ssim[index],
                        "output_psnr_db": output_psnr[index],
                        "output_ssim": output_ssim[index],
                        "psnr_gain_db": output_psnr[index] - input_psnr[index],
                        "ssim_gain": output_ssim[index] - input_ssim[index],
                        "input_snr_db": input_snr[index],
                        "input_mae": input_mae[index],
                        "output_snr_db": output_snr[index],
                        "output_mae": output_mae[index],
                        "snr_gain_db": output_snr[index] - input_snr[index],
                        "mae_reduction": input_mae[index] - output_mae[index],
                    }
                )

    @staticmethod
    def _mean(values: list[float]) -> float:
        return float(np.asarray(values, dtype=np.float64).mean())

    def compute(self) -> dict[str, float]:
        if not self.total_samples:
            raise RuntimeError("Evaluation loader is empty")

        output_psnr = self._mean(self.output_psnr)
        input_psnr = self._mean(self.input_psnr)
        output_ssim = self._mean(self.output_ssim)
        input_ssim = self._mean(self.input_ssim)
        output_snr = self._mean(self.output_snr)
        input_snr = self._mean(self.input_snr)
        output_mae = self._mean(self.output_mae)
        input_mae = self._mean(self.input_mae)
        return {
            "loss": self.total_loss / self.total_samples,
            "input_psnr_db": input_psnr,
            "input_ssim": input_ssim,
            "output_psnr_db": output_psnr,
            "output_ssim": output_ssim,
            "psnr_gain_db": output_psnr - input_psnr,
            "ssim_gain": output_ssim - input_ssim,
            "input_snr_db": input_snr,
            "input_mae": input_mae,
            "output_snr_db": output_snr,
            "output_mae": output_mae,
            "snr_gain_db": output_snr - input_snr,
            "mae_reduction": input_mae - output_mae,
            "num_samples": float(self.total_samples),
        }


__all__ = (
    "MetricAccumulator",
    "sample_psnr_ssim",
    "sample_snr_mae",
    "to_metric_01",
)
