# SMR-Net

**SMR-Net: Adaptive spatial aggregation and context-conditioned detail transfer for structure-preserving seismic denoising**

Mengqian Li, Yuanxu Wang, Xingwang Cheng, Yurong Qian and Hua Sun

Unpublished manuscript

SMR-Net estimates additive noise in a single-channel seismic section and subtracts
it from the input. The [PyTorch model](model.py) combines local feature extraction
(`GCB`), multi-branch context aggregation (`MRGA`) and decoder fusion (`DHFS`).
The default model has 7,890,324 trainable parameters.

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
3. Follow the [user guide](USER_GUIDE.md) to train, evaluate, export weights
   or repeat the two noise levels and three training seeds for each dataset.
4. Use the [paper protocol](PAPER_PROTOCOL.md) to check the six runs per
   survey, evaluate one fixed model across four noise levels, extract
   routing and retention maps, and measure model cost.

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
