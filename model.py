"""Self-contained SMR-Net architecture for seismic denoising."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_NAME = "SMR-Net"
ARCHITECTURE_ID = "smr-net-final"
REFERENCE_TRAINABLE_PARAMETERS = 7_890_324


@dataclass(frozen=True)
class ModelConfig:
    """Model dimensions used by the released architecture."""

    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 31
    activation: str = "silu"
    residual_scale: float = 1.0
    blocks_per_stage: int = 2
    expansion: float = 1.33

    def to_dict(self) -> dict:
        return asdict(self)


def _make_activation(name: str) -> nn.Module:
    factories = {
        "silu": lambda: nn.SiLU(inplace=True),
        "relu": lambda: nn.ReLU(inplace=True),
        "leaky_relu": lambda: nn.LeakyReLU(0.1, inplace=True),
    }
    try:
        return factories[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unsupported activation: {name}") from exc


class LayerNorm2d(nn.Module):
    """Layer normalization over channels for an ``NCHW`` tensor."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1),
            (x.shape[1],),
            self.weight,
            self.bias,
        ).permute(0, 3, 1, 2)


class ConvolutionDownsample(nn.Module):
    """Learned 2x downsampling with support for odd spatial dimensions."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            bias=False,
        )

    @staticmethod
    def _pad_even(x: torch.Tensor) -> torch.Tensor:
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if not (pad_h or pad_w):
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self._pad_even(x))


class GatedConvolutionalFFN(nn.Module):
    """Depthwise gated feed-forward network."""

    def __init__(self, channels: int, expansion: float, activation: str) -> None:
        super().__init__()
        hidden = max(int(channels * expansion), channels)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden * 2, 1),
            nn.Conv2d(
                hidden * 2,
                hidden * 2,
                3,
                padding=1,
                groups=hidden * 2,
            ),
            nn.GLU(dim=1),
            _make_activation(activation),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class GCB(nn.Module):
    """Gated convolutional block with two pre-normalized residual paths."""

    def __init__(self, channels: int, activation: str, expansion: float) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.spatial = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                5,
                padding=2,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, 1),
            _make_activation(activation),
        )
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedConvolutionalFFN(channels, expansion, activation)
        self.layer_scale1 = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.layer_scale2 = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1 * self.spatial(self.norm1(x))
        return x + self.layer_scale2 * self.ffn(self.norm2(x))


def _context_parameter_target(channels: int) -> int:
    return 5 * channels * channels + 31 * channels + 16


class MRGA(nn.Module):
    """Horizontal filters span traces or shots, vertical filters span time.

    All four depthwise branches use b = 0 in the branch response equation.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        target = _context_parameter_target(channels)
        fixed = channels * channels + 9 * channels + 4
        hidden = max(1, round((target - fixed) / (2 * channels + 89)))

        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.local = nn.Conv2d(
            hidden,
            hidden,
            7,
            padding=3,
            groups=hidden,
            bias=False,
        )
        self.horizontal = nn.Conv2d(
            hidden,
            hidden,
            (1, 15),
            padding=(0, 7),
            groups=hidden,
            bias=False,
        )
        self.vertical = nn.Conv2d(
            hidden,
            hidden,
            (15, 1),
            padding=(7, 0),
            groups=hidden,
            bias=False,
        )
        self.dilated = nn.Conv2d(
            hidden,
            hidden,
            3,
            padding=3,
            dilation=3,
            groups=hidden,
            bias=False,
        )
        self.router = nn.Conv2d(channels, 4, 1)
        self.output = nn.Conv2d(hidden, channels, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.layer_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        expanded = F.silu(self.expand(normalized))
        branches = torch.stack(
            (
                self.local(expanded),
                self.horizontal(expanded),
                self.vertical(expanded),
                self.dilated(expanded),
            ),
            dim=1,
        )
        weights = torch.softmax(self.router(normalized), dim=1).unsqueeze(2)
        context = self.output((branches * weights).sum(dim=1))
        return x + self.layer_scale * self.gate(normalized) * context


class DHFS(nn.Module):
    """Dynamic high-frequency screening of the projected skip connection."""

    def __init__(
        self,
        deep_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            deep_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            bias=False,
        )
        self.skip_projection = nn.Conv2d(
            skip_channels,
            out_channels,
            1,
            bias=False,
        )
        self.noise_estimator = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                groups=out_channels,
                bias=False,
            ),
            nn.Conv2d(out_channels, out_channels, 1),
        )
        self.structure_estimator = nn.Conv2d(out_channels, out_channels, 1)
        self.keep_gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Conv2d(
            out_channels * 2,
            out_channels,
            1,
            bias=False,
        )

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        deep = self.upsample(deep)
        deep = deep[..., : skip.shape[-2], : skip.shape[-1]]
        skip = self.skip_projection(skip)

        low = F.avg_pool2d(
            F.pad(skip, (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        )
        high = skip - low
        noise_evidence = self.noise_estimator(high.abs())
        structure_evidence = self.structure_estimator(deep)
        keep = self.keep_gate(
            torch.cat((structure_evidence, noise_evidence), dim=1)
        )
        clean_skip = low + keep * high
        return self.fusion(torch.cat((deep, clean_skip), dim=1))


class SMRNet(nn.Module):
    """Denoise [batch, channel, time sample, trace or shot] tensors."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 31,
        activation: str = "silu",
        residual_scale: float = 1.0,
        blocks_per_stage: int = 2,
        expansion: float = 1.33,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive")
        if base_channels <= 0 or residual_scale <= 0 or blocks_per_stage <= 0:
            raise ValueError(
                "base_channels, residual_scale, and blocks_per_stage must be positive"
            )
        if expansion <= 0:
            raise ValueError("expansion must be positive")
        if in_channels != out_channels:
            raise ValueError(
                "Residual noise prediction requires in_channels == out_channels"
            )

        self.residual_scale = float(residual_scale)
        c1, c2, c3, c4, c5 = [
            base_channels * 2**index for index in range(5)
        ]
        self.stem = nn.Conv2d(in_channels, c1, 3, padding=1)

        def stage(channels: int) -> nn.Sequential:
            return nn.Sequential(
                *[
                    GCB(channels, activation, expansion)
                    for _ in range(blocks_per_stage)
                ]
            )

        self.enc1 = stage(c1)
        self.enc2 = stage(c2)
        self.enc3 = stage(c3)
        self.enc4 = stage(c4)
        self.down1 = ConvolutionDownsample(c1, c2)
        self.down2 = ConvolutionDownsample(c2, c3)
        self.down3 = ConvolutionDownsample(c3, c4)
        self.down4 = ConvolutionDownsample(c4, c5)
        self.context3 = MRGA(c3)
        self.context4 = MRGA(c4)
        self.bottleneck = nn.Sequential(stage(c5), MRGA(c5))
        self.up4 = DHFS(c5, c4, c4)
        self.up3 = DHFS(c4, c3, c3)
        self.up2 = DHFS(c3, c2, c2)
        self.up1 = DHFS(c2, c1, c1)
        self.dec4 = stage(c4)
        self.dec3 = stage(c3)
        self.dec2 = stage(c2)
        self.dec1 = stage(c1)
        self.noise_head = nn.Conv2d(c1, out_channels, 1)

    @torch.no_grad()
    def transpose_spatial_weights_(self) -> None:
        """Express a space-by-time model on the transposed grid, before training.

        For input X this implements f_new(X.T) = f_old(X).T up to rounding.
        Swapping the strip filters requires swapping their routing logits too.
        Apply once to initialization or loaded weights, before creating an optimizer.
        """
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                h, w = layer.kernel_size
                if h == w and h > 1:
                    layer.weight.copy_(layer.weight.transpose(-2, -1).clone())
            elif isinstance(layer, MRGA):
                horizontal, vertical = layer.horizontal.weight, layer.vertical.weight
                saved = horizontal.clone()
                horizontal.copy_(vertical.transpose(-2, -1))
                vertical.copy_(saved.transpose(-2, -1))
                for parameter in (layer.router.weight, layer.router.bias):
                    parameter.copy_(parameter[[0, 2, 1, 3]])

    def forward(
        self,
        noisy: torch.Tensor,
        *,
        return_noise: bool = False,
    ):
        if noisy.ndim != 4:
            raise ValueError(f"Expected [N,C,H,W], got {tuple(noisy.shape)}")

        e1 = self.enc1(self.stem(noisy))
        e2 = self.enc2(self.down1(e1))
        e3 = self.context3(self.enc3(self.down2(e2)))
        e4 = self.context4(self.enc4(self.down3(e3)))
        x = self.bottleneck(self.down4(e4))
        x = self.dec4(self.up4(x, e4))
        x = self.dec3(self.up3(x, e3))
        x = self.dec2(self.up2(x, e2))
        x = self.dec1(self.up1(x, e1))
        # The manuscript uses residual_scale=1 throughout.
        predicted_noise = self.noise_head(x)
        denoised = noisy - self.residual_scale * predicted_noise
        if return_noise:
            return denoised, predicted_noise
        return denoised

    def architecture_metadata(self) -> dict:
        return {
            "model_name": MODEL_NAME,
            "architecture_id": ARCHITECTURE_ID,
            "residual_noise_prediction": True,
            "feature_block": "GCB",
            "downsample": "ConvolutionDownsample",
            "upfusion": "DHFS",
            "context": "MRGA",
        }


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


__all__ = (
    "ARCHITECTURE_ID",
    "MODEL_NAME",
    "REFERENCE_TRAINABLE_PARAMETERS",
    "ModelConfig",
    "GCB",
    "MRGA",
    "DHFS",
    "SMRNet",
    "count_trainable_parameters",
)
