# SMR-Net user guide

Run all commands from the cloned directory after [installation](README.md#install).
Start with `python demo.py` to test the complete workflow on a CPU. For the
survey experiments, first run the [SEG-Y preparation commands](DATA_PREPARATION.md).
Each command supports `--help`.

## Train one model

```bash
python train.py --data-root data/MAVO --output-dir runs/single --sigma 0.10 --seed 42 --device cuda:0
```

The loader reads `dataset_config.json` and paired 2D float32 NumPy arrays.
See the [example configuration](dataset_config.example.json). Model inputs have
shape `[batch, 1, time, space]`. Each survey patch contains 128 time samples
and 128 spatial positions. For VSP, substitute `data/VSP` and a fresh output
directory in the commands. The model estimates noise and subtracts it from the input.

| Option | Default | Effect |
| --- | --- | --- |
| `--data-root` | Required | Use `data/MAVO` or `data/VSP` |
| `--output-dir` | Required | Use a fresh directory for each run |
| `--device` | `auto` | Select CUDA when available or use `cpu` |
| `--sigma` | 0.10 | Noise standard deviation in the normalized amplitude domain |
| `--seed` | 42 | Seed model initialization and training |
| `--epochs` | 200 | Total number of epochs |
| `--batch-size` | 8 | Reduce if memory is limited |
| `--num-workers` | 2 | Use 0 for single-process loading |
| `--train-noise-mode` | `dynamic` | Draw noise on each access, or use `fixed` for stored pairs |
| `--no-amp` | Off | Disable mixed precision on CUDA |
| `--no-enforce-default-counts` | Off | Allow a custom dataset with different split sizes |

Training minimizes mean absolute error with AdamW, learning rate and weight
decay of `1e-4`, betas of 0.9 and 0.99, and gradient clipping at 1.0. The
learning-rate scheduler monitors validation loss with patience 10, reduction
factor 0.5 and minimum learning rate `1e-7`. The epoch with the highest
validation PSNR supplies the weights for final testing.

The run directory contains `run_config.json`, `training_history.csv`,
`last_model.pth`, `best_model.pth`, `best_validation_metrics.json`,
`test_metrics.json` and `test_per_sample_metrics.csv`. They are local outputs.

To resume an interrupted run, repeat the training command with the same paths
and settings and append `--resume runs/single/last_model.pth`. Keep both
checkpoints in the original directory. Set `--epochs` to the total desired
epoch count. Worker-local random streams can differ after restarting with
multiple workers. Use an uninterrupted run for reproducibility.

## Evaluate a checkpoint

```bash
python evaluate.py --checkpoint runs/single/best_model.pth --data-root data/MAVO --sigma 0.10 --output-dir evaluation/single --save-predictions
```

Use a checkpoint from your own training run. Evaluation uses the fixed test
pairs and writes aggregate JSON and per-patch CSV metrics. The optional
`--save-predictions` flag writes float32 arrays under `predictions/denoised`
and `predictions/predicted_noise`, preserving the original relative filenames.
The outputs retain normalized amplitudes without clipping. Predictions use
time by trace (MAVO) or time by shot (VSP). To check the reconstruction
against an original MAVO file, compare the sum of the two outputs with
`np.load(noisy_path).T`. VSP files need no transpose.

Training records and inference exports identify the model axes. For a
legacy training checkpoint, evaluation and export read the original survey
metadata and convert space-by-time filters once. A version 1 inference export
must be used with its original survey. A bare state dictionary is assumed
to use time by space. Start a new run if a checkpoint lacks training axis
metadata, since the optimizer state also depends on the axis convention.

- PSNR and SSIM use patches clipped to `[-1, 1]` and mapped to `[0, 1]`
  with `data_range=1`. SSIM uses the scikit-image default window of 7 by 7.
- SNR is 10 times the base-10 logarithm of reference energy divided by
  reconstruction error energy. SNR and MAE use unclipped normalized values.
- Each test score is the arithmetic mean over the test patches. Higher PSNR,
  SSIM and SNR and lower MAE indicate a closer match to the reference.

For an inference-only file, run the following command. Pass the new path to
`evaluate.py --checkpoint`. It cannot resume training.

```bash
python export_weights.py --input runs/single/best_model.pth --output checkpoints/single.pth
```

## Repeat the main training runs

The two commands below write manifests and print six commands per survey.
Inspect them first. Append `--execute` to each command to start sequential
training. The defaults cover `--sigmas 0.10 0.20` and `--seeds 42 43 44`.

```bash
python reproduce.py --data-root data/MAVO --output-root runs/MAVO --manifest runs/MAVO/commands.json --devices cuda:0
python reproduce.py --data-root data/VSP --output-root runs/VSP --manifest runs/VSP/commands.json --devices cuda:0
```

When all runs finish, summarize the two surveys separately.

```bash
python summarize.py --paper --runs-root runs/MAVO --output-dir summary/MAVO
python summarize.py --paper --runs-root runs/VSP --output-dir summary/VSP
```

Check that each `summary.csv` contains two rows and three seeds per row.
`runs.csv` lists individual runs. `summary.json` contains both tables.
Standard deviations use the sample denominator `n - 1`. A single run has
an undefined standard deviation. The script rejects repeated seeds and
incompatible configurations. The `--paper` option also checks the main
training configuration, dataset metadata, sample counts and seed grid.
Omit it for exploratory runs. See [paper_protocol.py](paper_protocol.py)
for the exact checks.

The original training environment used Linux, Python 3.9.7, PyTorch 2.5.1,
CUDA 11.8, NumPy 1.23.5 and scikit-image 0.19.3. For this release, use
Python 3.12 and [requirements.txt](requirements.txt) as described in the
[installation guide](README.md#install). Library versions, device type,
batch size and worker count can affect
numerical results. To repeat a run, keep the split seeds, model
defaults and training settings unchanged and record the local environment.
