"""Count full-model operations and optionally time batch-one CUDA inference."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch import nn

from dataset import SeismicPairDataset
from model import DHFS, GCB, MRGA, SMRNet, LayerNorm2d, count_trainable_parameters
from paper_protocol import load_best


@torch.inference_mode()
def operation_counts(model: SMRNet) -> dict:
    """Count a 1 x 1 x 128 x 128 pass. Functional operations use parent hooks."""
    counts = Counter()

    def count(layer, inputs, output):
        n = output.numel()
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
            sites = inputs[0].numel() if isinstance(layer, nn.ConvTranspose2d) else n
            counts["conv_mac2"] += 2 * sites * layer.weight[0].numel()
            if layer.bias is not None:
                counts["conv_bias"] += n
        elif isinstance(layer, LayerNorm2d):
            counts["layer_norm"] += 8 * n + 2 * (n // output.shape[1])
        elif isinstance(layer, nn.SiLU):
            counts["silu"] += 5 * n
        elif isinstance(layer, nn.GLU):
            counts["glu"] += 5 * n
        elif isinstance(layer, nn.Sigmoid):
            counts["sigmoid"] += 4 * n
        elif isinstance(layer, GCB):
            counts["mul"] += 2 * n
            counts["add"] += 2 * n
        elif isinstance(layer, MRGA):
            sites = n // output.shape[1]
            hidden = sites * layer.expand.out_channels
            branches = layer.router.out_channels
            counts["silu"] += 5 * hidden
            counts["softmax"] += (5 * branches - 2) * sites
            counts["sum"] += (branches - 1) * hidden
            counts["mul"] += branches * hidden + 2 * n
            counts["add"] += n
        elif isinstance(layer, DHFS):
            counts["avg_pool2d"] += 9 * n
            for op in ("abs", "sub", "mul", "add"):
                counts[op] += n
        elif isinstance(layer, SMRNet):
            counts["mul"] += n
            counts["sub"] += n

    handles = [m.register_forward_hook(count) for m in model.modules()]
    try:
        model(next(model.parameters()).new_zeros((1, 1, 128, 128)))
    finally:
        for handle in handles:
            handle.remove()
    total = sum(counts.values())
    return dict(trainable_parameters=count_trainable_parameters(model),
                operations=dict(counts), flops=total, gflops=total / 1e9)


@torch.inference_mode()
def latency(checkpoint, root, device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The latency protocol requires a CUDA GPU")
    torch.cuda.set_device(device.index if device.index is not None else 0)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, survey, sigma, _ = load_best(checkpoint, root, device, fixed=True)
    if survey != "MAVO":
        raise ValueError("Use the MAVO test set and checkpoint for the latency runs")
    pairs = SeismicPairDataset(root, "test", sigma, expected_shape=(128, 128))
    if len(pairs) != 1000:
        raise ValueError("Expected 1000 MAVO test pairs")
    patches = [pairs[i][0].squeeze(0).numpy() for i in range(200)]

    def request(patch):
        x = torch.from_numpy(patch)[None, None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y = model(x)
        return y[0, 0].float().cpu().numpy()

    times = []
    for _ in range(3):
        for patch in patches[:20]:
            request(patch)
        for patch in patches:
            torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            request(patch)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter_ns() - start) / 1e6)
    return dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                cuda=torch.version.cuda, requests=len(times), median_ms=statistics.median(times))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", action="store_true", help="Include end-to-end CUDA timing")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = operation_counts(SMRNet().eval())
    if args.latency:
        if not args.checkpoint or not args.data_root:
            parser.error("--latency requires --data-root and --checkpoint")
        result["latency"] = latency(args.checkpoint, args.data_root, torch.device(args.device))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
