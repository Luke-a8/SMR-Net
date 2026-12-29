# SMR-Net

**SMR-Net: Adaptive spatial aggregation and context-conditioned detail transfer for structure-preserving seismic denoising**

Mengqian Li, Yuanxu Wang, Xingwang Cheng, Yurong Qian and Hua Sun

Unpublished manuscript

Tracing weak reflections across seismic records requires preserving both the geometry of an event and its local waveform. Where dip or curvature changes, the neighboring traces that provide useful context also change. We present SMR-Net, a residual network that uses spatial context to guide seismic random-noise attenuation at two stages.

## Run the model

After installation, the following forward pass uses randomly initialized
weights. Input and output axes are batch, channel, time sample and spatial
position (trace for MAVO, shot for VSP). The data loader handles the
on-disk orientation of both surveys.

```python
import torch
from model import SMRNet

torch.manual_seed(42)
model = SMRNet().eval()
x = torch.randn(1, 1, 128, 128)
with torch.inference_mode():
    restored, noise = model(x, return_noise=True)
torch.testing.assert_close(restored + noise, x)
```

## Install

Use 64-bit Python 3.12 and a fresh virtual environment.

```bash
git clone https://github.com/Luke-a8/SMR-Net.git
cd SMR-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
[requirements.txt](requirements.txt) pins PyTorch, NumPy, scikit-image and segyio.
For GPU training, use a matching CUDA build of PyTorch. Check GPU availability
with `python -c "import torch; print(torch.cuda.is_available())"`.

## Run the CPU example

```bash
python demo.py
```

This command generates eight small synthetic seismic patches, trains the full
network for one epoch, exports the best checkpoint and re-evaluates it on two
held-out patches. It checks four metrics and verifies that the restored signal
and predicted noise sum to the input. Look for `PASS` in the terminal.
Use `--output-dir runs/demo2` for a second run.

The example needs a CPU, the installed dependencies and about 250 MB of free
disk for outputs. No external data or pretrained weights are needed. Allow
about 4 GB of RAM for the example. Full training is designed for a CUDA GPU.
Plan for at least 12 GB of free disk for both datasets and the twelve training
runs, in addition to the software environment.

## Work with the survey data

1. Obtain the original [MAVO](https://wiki.seg.org/wiki/Mobil_AVO_viking_graben_line_12)
   and [VSP](https://wiki.seg.org/wiki/3D_9C_synthetic_VSP_data) SEG-Y files.
   Check the filenames, sizes and SHA-256 digests in [Data sources](DATA_SOURCES.md).
2. Follow the [preparation tutorial](DATA_PREPARATION.md) to extract,
   split and normalize the data and generate local noise realizations.
3. Follow the [single-model tutorial](USER_GUIDE.md#train-one-model) to train,
   evaluate and export SMR-Net. Use [paper_eval.py](paper_eval.py) to inspect
   a patch or [benchmark.py](benchmark.py) to measure the model cost.

The repository contains source code, tests and documentation. The surveys are
distributed by their original providers. Prepared patches, split lists,
checkpoints and experimental outputs are generated locally. Reproducing the
model's scores requires training from scratch. The example checks the workflow
on synthetic inputs and cannot establish performance on survey data.

## Test the installation

```bash
python -m unittest -v
```

## Citation

See [CITATION.cff](CITATION.cff) for the author list and the manuscript reference.

```bibtex
@unpublished{li_smrnet,
  author = {Li, Mengqian and Wang, Yuanxu and Cheng, Xingwang and
            Qian, Yurong and Sun, Hua},
  title  = {{SMR-Net}: Adaptive spatial aggregation and context-conditioned
            detail transfer for structure-preserving seismic denoising},
  note   = {Unpublished manuscript}
}
```

## License

The source code is available under the [MIT License](LICENSE). Each survey
retains the terms specified by its provider.
