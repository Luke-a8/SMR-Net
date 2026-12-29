"""Prepare the MAVO/VSP clean-noisy pairs used by SMR-Net.

MAVO uses a shot-level split and balanced block sampling. VSP uses a line-level
split and chooses primary and secondary windows using signal energy.
See DATA_PREPARATION.md for input requirements and reproducibility boundaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np


SPLITS = ("train", "val", "test")
COUNTS = (8000, 1000, 1000)
SIZE = 128
PLAN_FIELDS = (
    "split", "patch_file", "source_file", "group_id", "row_start", "row_end",
    "col_start", "col_end", "selection",
)
DATA_URLS = {
    "mavo": "https://wiki.seg.org/wiki/Mobil_AVO_viking_graben_line_12",
    "vsp": "https://wiki.seg.org/wiki/3D_9C_synthetic_VSP_data",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare_output(input_path: Path, output: Path) -> None:
    source, target = input_path.resolve(), output.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Input and output paths must not contain one another")
    if output.is_symlink():
        raise ValueError("The output directory must not be a symbolic link")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)


def load_array(path: Path) -> np.ndarray:
    value = np.asarray(np.load(path, allow_pickle=False))
    if value.ndim != 2 or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"Expected a numeric 2D array: {path}")
    if np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError(f"Expected finite real amplitudes: {path}")
    value = value.astype(np.float32, copy=False)
    if not np.isfinite(value).all():
        raise ValueError(f"Amplitudes overflow float32: {path}")
    return value


def load_source(path: Path, dataset: str) -> np.ndarray:
    value = load_array(path)
    if dataset == "mavo":
        if value.shape[0] != 120 and value.shape[1] == 120:
            value = value.T
        if value.shape[0] != 120 or value.shape[1] < 1448:
            raise ValueError(f"MAVO needs 120 traces and >=1448 samples: {path}")
        value = np.pad(value, ((4, 4), (0, 0)), mode="reflect")
    return value


def normalize(patch: np.ndarray, dataset: str) -> tuple[np.ndarray, float, float]:
    """Keep the original float32 arithmetic and constant-patch thresholds."""
    value = np.asarray(patch, dtype=np.float32)
    raw_min, raw_max = float(value.min()), float(value.max())
    if dataset == "mavo":
        span = raw_max - raw_min
        value = (np.zeros_like(value) if span <= 1e-12 else
                 np.clip(2.0 * (value - raw_min) / span - 1.0, -1.0, 1.0))
    minimum, maximum = float(value.min()), float(value.max())
    span = maximum - minimum
    clean = (np.zeros_like(value) if span <= 1e-8 else
             np.clip(((value - minimum) / span) * 2.0 - 1.0, -1.0, 1.0))
    return clean.astype(np.float32, copy=False), raw_min, raw_max


def stable_seed(seed: int, split: str, filename: str, sigma: float) -> int:
    payload = f"{int(seed)}|{split}|{filename}|{float(sigma):.12g}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def noisy_patch(clean: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0.0, sigma, clean.shape)
    return clean + noise.astype(np.float32)


def mavo_plan(files: Sequence[Path], counts=COUNTS, seed: int = 2026):
    """Match 02get_patch.py, including RNG streams, order and output filenames."""
    files = sorted(files)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    shuffled = [files[i] for i in streams[0].permutation(len(files))]
    train_end, val_count = int(len(files) * 0.8), int(len(files) * 0.1)
    groups = (shuffled[:train_end], shuffled[train_end:train_end + val_count],
              shuffled[train_end + val_count:])
    plan, assignments = [], []
    for split, members, target, rng in zip(SPLITS, groups, counts, streams[1:]):
        if not members or target <= 0 or target > len(members) * 11:
            raise ValueError(f"Insufficient MAVO sources for {split}: {len(members)} files, {target} patches")
        base, remainder = divmod(target, len(members))
        quotas = np.full(len(members), base, dtype=np.int64)
        if remainder:
            quotas[rng.choice(len(members), size=remainder, replace=False)] += 1
        selected = []
        for file, quota in zip(members, quotas):
            assignments.append({"split": split, "source_file": file.name,
                                "group_id": file.stem})
            if quota:
                selected.extend((file, int(block)) for block in
                                rng.choice(11, size=int(quota), replace=False))
        rng.shuffle(selected)
        for index, (file, block) in enumerate(selected):
            start = 40 + block * SIZE
            name = (f"{split}_{index:05d}__{file.stem}__block_{block:02d}"
                    f"__t_{start:04d}_{start + SIZE:04d}.npy")
            plan.append(dict(zip(PLAN_FIELDS, (
                split, name, file.name, file.stem, 0, SIZE, start,
                start + SIZE, f"block_{block:02d}",
            ))))
    return plan, assignments


def vsp_windows(profile: np.ndarray):
    """Choose one high-energy crop and at most one low-overlap alternative."""
    if profile.shape != (218, 205):
        raise ValueError("Expected VSP profiles in time by shot order (218, 205)")
    energy = np.square(profile, dtype=np.float64)
    integral = np.pad(energy.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    total = float(energy.sum()) + 1e-30
    centre = (45, 38)
    rows, cols = [
        sorted(set(range(0, n - SIZE + 1, 8)) | {n - SIZE, mid})
        for n, mid in zip(profile.shape, centre)
    ]
    scores = {}
    for r in rows:
        for c in cols:
            window = (integral[r + SIZE, c + SIZE] - integral[r, c + SIZE]
                      - integral[r + SIZE, c] + integral[r, c])
            if window / total >= 0.5:
                scores[r, c] = window / total
    if not scores:
        return []
    ranked = sorted(scores, key=lambda pos: (-scores[pos], *pos))
    first = centre if centre in scores else ranked[0]
    for r, c in ranked:
        overlap = (SIZE - abs(r - first[0])) * (SIZE - abs(c - first[1]))
        if overlap / (2 * SIZE ** 2 - overlap) < 0.6:
            return [first, (r, c)]
    return [first]


def vsp_plan(input_dir: Path, counts=COUNTS, split_seed=2026, crop_seed=2026):
    """Keep all receivers on a line together and balance extra crops by line."""
    shuffled = np.random.default_rng(split_seed).permutation(np.arange(1, 206))
    groups = np.split(shuffled, [164, 184])
    streams = np.random.SeedSequence(crop_seed).spawn(len(SPLITS))
    plan, assignments = [], []
    for split, lines, target, stream in zip(SPLITS, groups, counts, streams):
        primary, extra = [], {}
        for line in sorted(lines):
            group = f"line_{line:03d}"
            for rec in range(31):
                name = f"{group}_rec_{rec:02d}.npy"
                assignments.append(dict(split=split, source_file=name, group_id=group))
                windows = vsp_windows(load_array(input_dir / name))
                if windows:
                    primary.append((name, group, "primary", *windows[0]))
                if len(windows) == 2:
                    extra.setdefault(group, []).append((name, group, "secondary", *windows[1]))
        needed = target - len(primary)
        if needed < 0 or needed > sum(map(len, extra.values())):
            raise ValueError(f"Cannot select {target} patches from {split} with these inputs")
        rng = np.random.default_rng(stream)
        selected = list(primary)
        if needed:
            for crops in extra.values():
                rng.shuffle(crops)
            keys = sorted(extra)
            rng.shuffle(keys)
            balanced = (extra[k][i] for i in range(31) for k in keys if i < len(extra[k]))
            selected.extend(next(balanced) for _ in range(needed))
        rng.shuffle(selected)
        for index, (name, group, role, r, c) in enumerate(selected):
            patch = (f"{split}_{index:05d}__{Path(name).stem}__{role}"
                     f"__r_{r:04d}_{r + SIZE:04d}__c_{c:04d}_{c + SIZE:04d}.npy")
            plan.append(dict(zip(PLAN_FIELDS, (
                split, patch, name, group, r, r + SIZE, c, c + SIZE, role,
            ))))
    return plan, assignments


def validate_plan(plan: list[dict], input_dir: Path, dataset: str, counts) -> None:
    group_splits, names = {}, set()
    actual = dict.fromkeys(SPLITS, 0)
    for row in plan:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        actual[split] += 1
        for key in ("source_file", "patch_file"):
            name = row[key]
            if not name or "/" in name or "\\" in name or not name.endswith(".npy"):
                raise ValueError(f"Expected a simple .npy filename: {name}")
        if (split, row["patch_file"]) in names:
            raise ValueError(f"Duplicate output patch: {row['patch_file']}")
        names.add((split, row["patch_file"]))
        if not (input_dir / row["source_file"]).is_file():
            raise FileNotFoundError(input_dir / row["source_file"])
        group = row["group_id"]
        expected = (Path(row["source_file"]).stem if dataset == "mavo" else
                    Path(row["source_file"]).stem.split("_rec_")[0])
        if group != expected:
            raise ValueError(f"Incorrect group for {row['source_file']}")
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"Source group leaks across splits: {group}")
        if (row["row_start"] < 0 or row["col_start"] < 0 or
                row["row_end"] - row["row_start"] != SIZE or
                row["col_end"] - row["col_start"] != SIZE):
            raise ValueError(f"Invalid crop bounds: {row}")
    if list(actual.values()) != list(counts):
        raise ValueError(f"Unexpected split counts: {actual}; expected {tuple(counts)}")


def build_pairs(*, dataset: str, input_dir: Path, output_root: Path,
                plan: list[dict], counts=COUNTS, sigmas=(0.1, 0.2),
                noise_seed: int = 42, provenance=None, assignments=None) -> dict:
    if dataset not in DATA_URLS or noise_seed < 0:
        raise ValueError("Invalid dataset or noise seed")
    if not sigmas or any(not np.isfinite(s) or s <= 0 for s in sigmas):
        raise ValueError("Noise sigmas must be finite and positive")
    tags = [f"sigma_{s:.2f}" for s in sigmas]
    if len(set(tags)) != len(tags):
        raise ValueError("Noise sigmas must have distinct two-decimal directory names")
    validate_plan(plan, input_dir, dataset, counts)
    prepare_output(input_dir, output_root)
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir()
    write_csv(manifest_dir / "patch_selection.csv", plan, PLAN_FIELDS)
    if assignments is None:
        assignments = [dict(zip(("split", "source_file", "group_id"), item))
                       for item in sorted({(r["split"], r["source_file"], r["group_id"])
                                           for r in plan})]
    write_csv(manifest_dir / "source_split.csv", assignments)
    rows, sources = [], []
    current, value = None, None
    for row in sorted(plan, key=lambda r: (r["source_file"], r["patch_file"])):
        if current != row["source_file"]:
            current = row["source_file"]
            source_path = input_dir / current
            value = load_source(source_path, dataset)
            sources.append({"source_file": current, "sha256": sha256(source_path)})
        raw = value[row["row_start"]:row["row_end"], row["col_start"]:row["col_end"]]
        if raw.shape != (SIZE, SIZE):
            raise ValueError(f"Crop outside source array: {row}")
        clean, raw_min, raw_max = normalize(raw, dataset)
        split, name = row["split"], row["patch_file"]
        clean_rel = Path("clean") / split / name
        clean_path = output_root / clean_rel
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(clean_path, clean, allow_pickle=False)
        clean_hash = sha256(clean_path)
        for sigma, tag in zip(sigmas, tags):
            seed = stable_seed(noise_seed, split, name, sigma)
            noisy = noisy_patch(clean, sigma, seed)
            noisy_rel = Path("noisy") / tag / split / name
            noisy_path = output_root / noisy_rel
            noisy_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(noisy_path, noisy, allow_pickle=False)
            rows.append({
                "sample_id": f"{split}:{name}", "split": split,
                "source_file": current, "group_id": row["group_id"],
                "clean_relative_path": clean_rel.as_posix(),
                "noisy_relative_path": noisy_rel.as_posix(),
                "sigma": sigma, "noise_seed": seed,
                "source_patch_min": raw_min, "source_patch_max": raw_max,
                "clean_sha256": clean_hash, "noisy_sha256": sha256(noisy_path),
            })
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["sample_id"], r["sigma"]))
    write_csv(manifest_dir / "pairs.csv", rows)
    write_csv(manifest_dir / "source_checksums.csv", sources)
    config = {
        "dataset_name": f"{dataset.upper()} normalized seismic patch pairs",
        "version": 1, "source_url": DATA_URLS[dataset],
        "source_split_policy": ("shots split before patch extraction" if dataset == "mavo"
                                else "line_id grouped split before patch extraction"),
        "patch_shape": [SIZE, SIZE],
        "normalization": {
            "name": "per_patch_minmax_to_minus_one_one",
            "formula": "2 * (x - raw_min) / (raw_max - raw_min) - 1",
            "application_count": 2 if dataset == "mavo" else 1,
            "constant_patch_value": 0.0,
        },
        "noise": {"type": "additive_white_gaussian_noise",
                  "domain": "normalized_minus_one_one", "sigmas": list(sigmas),
                  "global_seed": noise_seed,
                  "seed_policy": "blake2b(global_seed, split, relative_path, sigma)",
                  "clip_noisy_to_minus_one_one": False},
        "storage": {"dtype": "float32", "manifest": "manifests/pairs.csv",
                    "axes": "space_time" if dataset == "mavo" else "time_space"},
        "split_counts": dict(zip(SPLITS, counts)), "pair_count": len(rows),
        "preparation": provenance or {},
    }
    write_json(output_root / "dataset_config.json", config)
    summary = {"split_counts": dict(zip(SPLITS, counts)), "clean_patch_count": len(plan),
               "pair_count": len(rows), "source_count": len(sources), "sigmas": list(sigmas)}
    write_json(output_root / "dataset_summary.json", summary)
    return summary


def extract_mavo(segy_path: Path, output_dir: Path, num_shots: int = 1001) -> None:
    """Read consecutive groups of 120 traces, preserving their stored order."""
    if not segy_path.is_file() or num_shots <= 0:
        raise ValueError("Provide an existing SEG-Y file and a positive shot count")
    try:
        import segyio
    except ImportError as exc:
        raise RuntimeError("SEG-Y extraction requires: python -m pip install segyio") from exc
    with segyio.open(str(segy_path), "r", ignore_geometry=True) as handle:
        if handle.tracecount < num_shots * 120 or len(handle.samples) < 1448:
            raise ValueError("Insufficient traces or time samples in the SEG-Y file")
        prepare_output(segy_path, output_dir)
        for index in range(num_shots):
            gather = handle.trace.raw[index * 120:(index + 1) * 120].astype(np.float32)
            np.save(output_dir / f"shot_{index:04d}.npy", gather, allow_pickle=False)
    write_json(output_dir / "extraction.json", {
        "source_file": segy_path.name, "source_sha256": sha256(segy_path),
        "num_shots": num_shots, "traces_per_shot": 120,
        "grouping": "consecutive traces in original file order; not header-based grouping",
    })


def vsp_profiles(traces: np.ndarray) -> np.ndarray:
    """Return one line in receiver, time, shot order."""
    if traces.shape != (205 * 31, 218):
        raise ValueError("Expected 205 shots, 31 receivers and 218 samples per VSP line")
    return traces.reshape(205, 31, 218).transpose(1, 2, 0)


def extract_vsp(segy_path: Path, output_dir: Path) -> None:
    """Stream iso_vsp01_zx.sgy in its recorded line, shot, receiver order."""
    if not segy_path.is_file():
        raise FileNotFoundError(segy_path)
    try:
        import segyio
    except ImportError as exc:
        raise RuntimeError("SEG-Y extraction requires segyio") from exc
    stride = 205 * 31
    with segyio.open(str(segy_path), "r", ignore_geometry=True) as handle:
        if handle.tracecount != 205 * stride or len(handle.samples) != 218:
            raise ValueError("Expected 1,302,775 traces of 218 samples in iso_vsp01_zx.sgy")
        prepare_output(segy_path, output_dir)
        for i in range(205):
            traces = handle.trace.raw[i * stride:(i + 1) * stride]
            for receiver, profile in enumerate(vsp_profiles(traces)):
                path = output_dir / f"line_{i + 1:03d}_rec_{receiver:02d}.npy"
                np.save(path, profile.astype(np.float32), allow_pickle=False)
    write_json(output_dir / "extraction.json", {
        "source_file": segy_path.name, "source_sha256": sha256(segy_path),
        "lines": 205, "shots_per_line": 205, "receivers": 31,
        "samples": 218, "profile_axes": ["time", "shot"],
        "trace_order": ["line", "shot", "receiver"],
    })


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract-mavo", help="Convert the MAVO SEG-Y file to shot arrays")
    extract.add_argument("--segy", required=True, type=Path)
    extract.add_argument("--output-dir", required=True, type=Path)
    extract.add_argument("--num-shots", type=int, default=1001)
    vsp = sub.add_parser("extract-vsp", help="Convert iso_vsp01_zx.sgy to 2D profiles")
    vsp.add_argument("--segy", required=True, type=Path)
    vsp.add_argument("--output-dir", required=True, type=Path)
    for dataset in DATA_URLS:
        command = sub.add_parser(dataset, help=f"Build {dataset.upper()} clean/noisy pairs")
        command.add_argument("--input-dir", required=True, type=Path)
        command.add_argument("--output-root", required=True, type=Path)
        command.add_argument("--counts", nargs=3, type=int, default=COUNTS,
                             metavar=("TRAIN", "VAL", "TEST"))
        command.add_argument("--sigmas", nargs="+", type=float, default=(0.1, 0.2))
        command.add_argument("--noise-seed", type=int, default=42)
        command.add_argument("--split-seed", type=int, default=2026)
        if dataset == "vsp":
            command.add_argument("--crop-seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.command == "extract-vsp":
        extract_vsp(args.segy, args.output_dir)
        return
    if args.command == "extract-mavo":
        extract_mavo(args.segy, args.output_dir, args.num_shots)
        return
    assignments = None
    if args.command == "mavo":
        if not args.input_dir.is_dir():
            raise FileNotFoundError(args.input_dir)
        files = sorted(p for p in args.input_dir.glob("*.npy") if p.is_file())
        plan, assignments = mavo_plan(files, args.counts, args.split_seed)
        provenance = {"split_seed": args.split_seed, "source_count": len(files),
                      "split_ratios": [0.8, 0.1, 0.1], "time_start": 40,
                      "time_blocks": 11, "trace_reflect_padding": [4, 4]}
    else:
        plan, assignments = vsp_plan(args.input_dir, args.counts, args.split_seed, args.crop_seed)
        provenance = {"split_seed": args.split_seed, "crop_seed": args.crop_seed,
                      "group_counts": [164, 20, 21], "stride": 8, "center": [45, 38],
                      "energy_threshold": 0.5, "secondary_max_iou": 0.6}
    summary = build_pairs(dataset=args.command, input_dir=args.input_dir,
                          output_root=args.output_root, plan=plan, counts=args.counts,
                          sigmas=args.sigmas, noise_seed=args.noise_seed,
                          provenance=provenance, assignments=assignments)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
