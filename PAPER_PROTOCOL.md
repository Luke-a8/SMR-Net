# Reproducing SMR-Net

Start with the [CPU example](README.md#run-the-cpu-example). For the survey
experiments, verify the [two SEG-Y inputs](DATA_SOURCES.md), then follow
[Data preparation](DATA_PREPARATION.md) and [Training and evaluation](USER_GUIDE.md).
Run all commands from the repository root. Outputs stay on the local machine.

| Manuscript item | Implementation | What to check |
| --- | --- | --- |
| Fig. 2 and Sections 3.1–3.4 | [model.py](model.py) | Forward pass, MRGA routing and DHFS retention |
| Table 1 | [prepare_dataset.py](prepare_dataset.py) | Acquisition groups, patch coordinates and checksums in local manifests |
| SMR-Net rows in Tables 2–3 | [train.py](train.py), [metrics.py](metrics.py), [summarize.py](summarize.py) | Six completed runs per survey |
| Single-patch diagnostics and full-model maps in Figs. 12–13 | [paper_eval.py](paper_eval.py) | Individual patch, model seed, array axes and gate values |
| Fig. 14 | [paper_eval.py](paper_eval.py) | Four test noise levels with one fixed model per survey |
| SMR-Net cost in Table 12 | [benchmark.py](benchmark.py) | Parameter count, arithmetic conventions and batch-one latency |

Train SMR-Net locally before running the diagnostics. Use the checkpoint
with the highest validation PSNR. Only load checkpoints from a trusted source.

## Environment

[requirements.txt](requirements.txt) targets Python 3.12 and includes segyio
for extraction. The training records used Linux, Python 3.9.7, PyTorch 2.5.1,
CUDA 11.8, NumPy 1.23.5 and scikit-image 0.19.3. To work with the recorded
direct dependencies, prepare the data first and use a separate Python 3.9
environment for training and evaluation. Install a compatible PyTorch build
and run `python -m pip install -r requirements-paper.txt`. This file lists
historical direct dependencies only. Hardware, CUDA and library changes can
affect scores and timing. Record the environment and Git revision alongside
each new run.

## Architecture and axes

SMR-Net takes NCHW tensors. Its five widths are 31, 62, 124, 248 and 496.
Each encoder, bottleneck and decoder stage has two gated convolutional
blocks (GCBs). The depthwise spatial path uses 5 × 5 then 3 × 3 kernels.
The feed-forward path uses expansion 1.33, GLU and SiLU. Channel-wise
residual scales start at 0.1. The network subtracts its predicted noise
from the input with a unit global scale.

Multi-receptive-field gated aggregation (MRGA) uses hidden widths 191, 430
and 920 at levels 3, 4 and 5. Its depthwise branches have zero bias.
Routing applies a four-way softmax at each position. A separate sigmoid
controls the residual update. Dynamic high-frequency screening (DHFS)
uses a stride-one 3 × 3 average with replicated boundaries. The skip path
retains the local mean and gates the signed detail using decoder features
and the magnitude of that detail.

| Survey | File rows | File columns | Loader operation |
| --- | --- | --- | --- |
| MAVO | Trace, including four reflected traces on each side | Time sample | Transpose both paired arrays |
| VSP | Time sample | Shot at a fixed receiver | Keep the original orientation |

In every network layer H follows time and W follows space. The 1 × 15
branch spans traces or shots and the 15 × 1 branch spans time. All exported
maps already use this orientation. For MAVO, the seeded initialization is
expressed on the transposed grid. This transposes the square kernels and
exchanges the two strip kernels and their router outputs together. The
parameter count is unchanged. Floating-point summation order can affect
optimization, so train from scratch for new scores.

In MAVO a displayed trace number refers to the padded patch.
For example, trace 51 is stored row 50 (zero-based) and corresponds to
original trace 47 (one-based). For VSP, column 51 is the 51st shot in the crop.

## Main runs

Use `reproduce.py` as shown in the [user guide](USER_GUIDE.md#repeat-the-main-training-runs).
Each survey uses 8,000 training patches, 1,000 validation patches and 1,000
test patches. Data partitioning uses seed 2026. Fixed noise uses seed 42
together with the split, filename and noise level. Training draws fresh AWGN.
MAVO targets are field records before synthetic noise injection and may
contain native noise.

Each run trains for 200 epochs with batch size 8. AdamW uses a learning rate
and weight decay of 0.0001 and betas (0.9, 0.99). The objective is pixel-wise
L1 loss. Gradients are clipped to norm 1. CUDA training uses automatic mixed
precision. ReduceLROnPlateau monitors validation L1 with patience 10, factor
0.5 and minimum learning rate 1e-7. Select the first maximum of validation
PSNR. Use the selected checkpoint once for the final held-out evaluation.

```bash
python summarize.py --paper --runs-root runs/MAVO --output-dir summary/MAVO
python summarize.py --paper --runs-root runs/VSP --output-dir summary/VSP
```

The strict check requires one completed run for every combination of
training sigma (0.10, 0.20) and seed (42, 43, 44). It checks recorded model,
optimizer, noise and split settings, history, selected epoch, validation
score and held-out counts. It cannot certify source-file contents or GPU
execution from metadata alone. Each score averages the 1,000 patch metrics.
Across seeds, report the arithmetic mean and sample standard deviation
(denominator 2). For clipping and metric definitions see the [user guide](USER_GUIDE.md).

## Four test levels, one checkpoint

```bash
python paper_eval.py cross-noise --data-root data/MAVO --checkpoint runs/MAVO/sigma_0.10/seed_42/best_model.pth --output-dir evaluation/MAVO/cross --device cuda:0
python paper_eval.py cross-noise --data-root data/VSP --checkpoint runs/VSP/sigma_0.10/seed_42/best_model.pth --output-dir evaluation/VSP/cross --device cuda:0
```

These commands use the original 1,000 test references in sorted order.
They regenerate deterministic noise for 0.10, 0.15, 0.20 and 0.25 in memory
using the same function as data preparation. The 0.10 inputs must match
the saved pairs exactly. No new split or training run is needed.
`cross_noise.csv` contains four rows. The four `test_*.csv` files contain
patch metrics. `protocol.json` records the training condition.

## Inspect one held-out patch

```bash
python paper_eval.py maps --data-root data/MAVO --checkpoint runs/MAVO/sigma_0.10/seed_42/best_model.pth --output-dir evaluation/MAVO/maps --trace 51 --window 40 55 --window 111 126 --device cpu
```

By default, select the reference whose RMS amplitude is closest to the
test-set median, breaking ties by sorted filename. Use `--index` (zero-based)
to select a specific patch. The one-based `--trace` defaults to 51 for MAVO
and 64 for VSP. Each optional `--window FIRST LAST` uses one-based inclusive
time indices. The example computes two window errors on the selected patch.
`protocol.json` records the patch, survey, seed, branch order, individual
window RMSEs and their arithmetic mean. The model runs in FP32.
`maps.npz` contains the following arrays in time-by-space orientation.

- `reference`, `noisy`, `restored` and `predicted_noise` preserve normalized
  amplitudes without clipping. The first three have `_trace` and `_fk`
  counterparts. The latter are centered magnitudes of the full 2D FFT
  in discrete frequency bins, with temporal frequency on axis 0.
- `routing_native` holds four 32 × 32 first-MRGA weight maps in local,
  horizontal, vertical and dilated order. `routing` uses nearest-neighbor
  interpolation to 128 × 128. The four values sum to one at each pixel.
- `retention` averages the final DHFS sigmoid over 31 channels.
  `mean_retention_by_time` averages that map over space at each time.

## Cost and latency

```bash
python benchmark.py
python benchmark.py --latency --device cuda:0 --data-root data/MAVO --checkpoint runs/MAVO/sigma_0.10/seed_42/best_model.pth
```

The first command needs only a CPU. It prints trainable parameters and
an operation breakdown for one 1 × 1 × 128 × 128 forward pass. A multiply-add
counts as two operations. Bias, normalization, activations, softmax, pooling,
reductions and elementwise arithmetic are included. Views, data movement
and padding are excluded. See `operation_counts` for the per-operator costs.

The second command requires an idle CUDA GPU.
It preloads the first 200 lexicographically sorted MAVO test inputs at
sigma 0.10. Each of three rounds warms up for 20 requests and times 200
single-patch requests with FP32 weights and FP16 autocast. Synchronization
brackets the timed section, including transfers from CPU to GPU and back.
The reported median pools all 600 requests. Disk access and model loading
are excluded. The paper used an NVIDIA A40.
