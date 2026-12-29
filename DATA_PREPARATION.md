# From SEG-Y to training pairs

Download the [original inputs](DATA_SOURCES.md) and install the
[dependencies](README.md#install). Run the commands for either survey from
the repository root. Use fresh output directories. The script refuses to
replace existing data or nest inputs and outputs inside each other.

## MAVO

```bash
python prepare_dataset.py extract-mavo --segy data/raw/seismic.segy --output-dir data/mavo_shots
python prepare_dataset.py mavo --input-dir data/mavo_shots --output-root data/MAVO
```

1. Preserve trace order and take 1,001 consecutive groups of 120 traces.
   Each shot has shape `(120, 1500)` in trace by time order.
2. Sort the filenames and spawn four NumPy random streams from
   `SeedSequence(2026)`. Use one for the shot permutation and the others
   for the three splits. Assign 800, 100 and 101 whole shots to training,
   validation and testing, respectively.
3. Reflect-pad the trace axis by four traces at each end. Form 11 disjoint
   blocks of 128 samples over time indices `[40, 1448)`.
4. Divide each patch quota evenly among the shots. Distribute the remainder
   at random, sample blocks without replacement within each shot, then shuffle
   the selected blocks to assign filenames.

## VSP

```bash
python prepare_dataset.py extract-vsp --segy data/raw/iso_vsp01_zx.sgy --output-dir data/vsp_profiles
python prepare_dataset.py vsp --input-dir data/vsp_profiles --output-root data/VSP
```

1. Read one line at a time in the original line, shot, receiver order.
   Reshape each line to `(205, 31, 218)` and transpose to receiver, time,
   shot order. This yields 6,355 profiles of shape `(218, 205)`.
2. Permute line identifiers 1 through 205 with `default_rng(2026)`.
   Assign 164, 20 and 21 lines to the three splits. All 31 receivers of a
   given line stay together.
3. Score 128 by 128 windows by the fraction of total squared amplitude
   they contain. Use stride 8 on each axis and include the centre and end
   positions. Prefer the window starting at row 45 and column 38 if it
   contains at least half of the profile energy. Otherwise choose the
   highest-energy qualifying window. Skip profiles with no qualifying window.
4. Take the strongest qualifying secondary window with an intersection over
   union below 0.6 relative to the primary window. Break ties by row, then
   column. Shuffle candidates within lines and distribute secondary crops
   across shuffled lines in round-robin order until the quota is met.
5. Shuffle the selected primary and secondary windows within each split.
   The crop generator uses three child streams from `SeedSequence(2026)`.
   All indices are zero-based and crop ends are exclusive.

## Normalization and noise

Clean patches use float32 min-max normalization to `[-1, 1]`. To preserve the
original arithmetic, MAVO first applies `2 * (x - min) / range - 1` with
a constant-patch threshold of `1e-12`. The common pairing step applies
`((x - min) / range) * 2 - 1` with threshold `1e-8` to both datasets.
Constant patches map to zero.

Each clean patch receives two independent Gaussian noise realizations with
standard deviations 0.10 and 0.20 in the normalized domain. The noisy
values remain unclipped. The fixed noise generator derives its seed from
the global seed (42), split name, patch filename and sigma. Preserve filenames
for repeatability. Training uses fresh Gaussian noise by default. Validation
and testing always use the fixed noisy patches.

## Network input order

The files preserve the original crop order. The `storage.axes` field of
`dataset_config.json` records `space_time` for MAVO and `time_space` for VSP.
For older files the loader infers the order from the survey name.
The loader pairs the reference with its noisy observation in file order,
then transposes both MAVO arrays once. Both surveys reach SMR-Net as
`[batch, channel, time sample, trace or shot]`. Pass the generated files
directly to the loader without transposing them yourself.

## Expected output

Each dataset has 8,000 training, 1,000 validation and 1,000 test patches.
The script writes 10,000 clean arrays and 20,000 noisy arrays under the
corresponding dataset root. Clean and noisy pairs share the same filename.

```text
data/MAVO/ or data/VSP/
  clean/{train,val,test}/*.npy
  noisy/sigma_0.10/{train,val,test}/*.npy
  noisy/sigma_0.20/{train,val,test}/*.npy
  dataset_config.json
  dataset_summary.json
  manifests/{source_split,source_checksums,patch_selection,pairs}.csv
```

Check `dataset_summary.json` for the split counts. The local manifests record
source groups, crop coordinates, noise seeds and checksums. No precomputed
split file is needed. Changing `--split-seed`, `--crop-seed` (VSP only),
`--noise-seed`, `--sigmas` or `--counts` changes the experiment. Keep the
defaults to repeat the original protocol.

Continue to [Training and evaluation](USER_GUIDE.md).
