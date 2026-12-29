"""Regression tests for the SMR-Net model and data pipeline."""

import copy
import csv
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset import SeismicPairDataset, read_dataset_metadata
from metrics import MetricAccumulator, sample_psnr_ssim, sample_snr_mae
from model import ARCHITECTURE_ID, REFERENCE_TRAINABLE_PARAMETERS, SMRNet, count_trainable_parameters
from prepare_dataset import (
    build_pairs, mavo_plan, normalize, prepare_output, validate_plan, vsp_profiles, vsp_windows,
)
from summarize import METRICS, summarize
from train import prepare_output_directory


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        metadata = {
            "patch_shape": [8, 8],
            "normalization": {
                "name": "per_patch_minmax_to_minus_one_one"
            },
            "noise": {
                "domain": "normalized_minus_one_one",
                "sigmas": [0.1],
            },
        }
        (self.root / "dataset_config.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        clean = self.root / "clean" / "test"
        noisy = self.root / "noisy" / "sigma_0.10" / "test"
        clean.mkdir(parents=True)
        noisy.mkdir(parents=True)
        target = np.linspace(-1, 1, 64, dtype=np.float32).reshape(8, 8)
        np.save(clean / "sample.npy", target)
        np.save(noisy / "sample.npy", target + np.float32(0.01))

    def tearDown(self):
        self.temporary.cleanup()

    def test_metadata_and_pair_loading(self):
        metadata = read_dataset_metadata(self.root, 0.1)
        dataset = SeismicPairDataset(
            self.root,
            "test",
            0.1,
            expected_shape=metadata["patch_shape"],
            return_path=True,
        )
        noisy, clean, path = dataset[0]
        self.assertEqual(tuple(noisy.shape), (1, 8, 8))
        self.assertEqual(tuple(clean.shape), (1, 8, 8))
        self.assertEqual(path, "sample.npy")

    def test_missing_pair_is_rejected(self):
        (self.root / "noisy" / "sigma_0.10" / "test" / "sample.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            SeismicPairDataset(self.root, "test", 0.1)


class MetricTests(unittest.TestCase):
    def test_identity_metrics(self):
        target = torch.linspace(-1, 1, 64).reshape(1, 1, 8, 8)
        psnr, ssim = sample_psnr_ssim(target, target)
        snr, mae = sample_snr_mae(target, target)
        self.assertTrue(math.isinf(psnr[0]))
        self.assertAlmostEqual(ssim[0], 1.0)
        self.assertTrue(math.isinf(snr[0]))
        self.assertEqual(mae[0], 0.0)

    def test_accumulator_collects_paths(self):
        clean = torch.zeros(1, 1, 8, 8)
        noisy = torch.full_like(clean, 0.2)
        output = torch.full_like(clean, 0.1)
        accumulator = MetricAccumulator(collect_per_sample=True)
        accumulator.update(output, noisy, clean, 0.1, ["example.npy"])
        metrics = accumulator.compute()
        self.assertEqual(metrics["num_samples"], 1.0)
        self.assertEqual(accumulator.rows[0]["relative_path"], "example.npy")


class ModelTests(unittest.TestCase):
    def test_model_defaults(self):
        options = inspect.signature(SMRNet).parameters
        self.assertEqual(options["base_channels"].default, 31)
        self.assertEqual(options["blocks_per_stage"].default, 2)
        self.assertEqual(options["residual_scale"].default, 1.0)

    def test_reference_parameter_count(self):
        model = SMRNet()
        self.assertEqual(
            count_trainable_parameters(model),
            REFERENCE_TRAINABLE_PARAMETERS,
        )
        self.assertEqual(
            model.architecture_metadata()["architecture_id"],
            ARCHITECTURE_ID,
        )

    def test_forward_residual_and_gradients(self):
        model = SMRNet(base_channels=4, blocks_per_stage=1)
        noisy = torch.randn(1, 1, 17, 19)
        denoised, predicted_noise = model(noisy, return_noise=True)
        self.assertEqual(tuple(denoised.shape), tuple(noisy.shape))
        self.assertEqual(tuple(predicted_noise.shape), tuple(noisy.shape))
        self.assertTrue(torch.allclose(denoised, noisy - predicted_noise))
        denoised.square().mean().backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in model.parameters())
        )


class PreparationTests(unittest.TestCase):
    def test_vsp_primary_fallback_and_secondary(self):
        profile = np.zeros((218, 205), dtype=np.float32)
        self.assertEqual(vsp_windows(profile), [])
        profile[0, 0] = 1.0
        self.assertEqual(vsp_windows(profile), [(0, 0)])
        profile[0, 0], profile[110, 100] = 0.0, 1.0
        self.assertEqual(vsp_windows(profile), [(45, 38), (0, 0)])

    def test_vsp_profile_orientation(self):
        traces = np.arange(205 * 31 * 218, dtype=np.float32).reshape(-1, 218)
        profiles = vsp_profiles(traces)
        self.assertEqual(profiles.shape, (31, 218, 205))
        np.testing.assert_array_equal(profiles[4, :, 152], traces[152 * 31 + 4])
        with self.assertRaises(ValueError):
            vsp_profiles(traces[:-1])

    def test_mavo_end_to_end_is_repeatable_and_loadable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "shots"
            sources.mkdir()
            for index in range(10):
                rng = np.random.default_rng(index)
                np.save(sources / f"shot_{index:04d}.npy",
                        rng.normal(size=(120, 1500)).astype(np.float32))
            plan, groups = mavo_plan(list(sources.glob("*.npy")), (8, 1, 1))
            split_by_source = {}
            for row in plan:
                self.assertEqual(split_by_source.setdefault(row["source_file"], row["split"]),
                                 row["split"])
            for name in ("first", "second"):
                build_pairs(dataset="mavo", input_dir=sources, output_root=root / name,
                            plan=plan, counts=(8, 1, 1), assignments=groups)
            for path in (root / "first").rglob("*.npy"):
                other = root / "second" / path.relative_to(root / "first")
                self.assertEqual(path.read_bytes(), other.read_bytes())
            metadata = read_dataset_metadata(root / "first", 0.1)
            loader = SeismicPairDataset(root / "first", "test", 0.1,
                                       expected_shape=metadata["patch_shape"])
            noisy, clean = loader[0]
            for tensor, folder in ((clean, loader.clean_root), (noisy, loader.noisy_root)):
                stored = np.load(folder / loader.relative_paths[0])
                np.testing.assert_array_equal(tensor[0].numpy(), stored.T)
            dynamic = SeismicPairDataset(root / "first", "train", 0.1, train_noise_mode="dynamic")
            torch.manual_seed(42)
            sample, target = dynamic[0]
            torch.manual_seed(42)
            expected = target + 0.1 * torch.randn(1, 128, 128).transpose(1, 2)
            self.assertTrue(torch.equal(sample, expected))
            self.assertEqual(tuple(clean.shape), (1, 128, 128))
            self.assertFalse(np.array_equal(noisy.numpy(), clean.numpy()))
            with (root / "first/manifests/pairs.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 20)

    def test_vsp_line_group_leak_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for split, receiver in zip(("train", "val", "test"), (0, 1, 2)):
                name = f"line_001_rec_{receiver:02d}.npy"
                np.save(root / name, np.zeros((128, 128), dtype=np.float32))
                rows.append({"split": split, "patch_file": split + ".npy",
                             "source_file": name, "group_id": "line_001",
                             "row_start": 0, "row_end": 128,
                             "col_start": 0, "col_end": 128, "selection": "primary"})
            with self.assertRaisesRegex(ValueError, "leaks across splits"):
                validate_plan(rows, root, "vsp", (1, 1, 1))

    def test_vsp_crop_and_single_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "profiles"
            source.mkdir()
            rows = []
            for index, split in enumerate(("train", "val", "test")):
                name = f"line_{index:03d}_rec_00.npy"
                raw = np.arange(150 * 160, dtype=np.float32).reshape(150, 160)
                np.save(source / name, raw)
                rows.append({"split": split, "patch_file": split + ".npy",
                             "source_file": name, "group_id": f"line_{index:03d}",
                             "row_start": 3, "row_end": 131,
                             "col_start": 4, "col_end": 132, "selection": "secondary"})
            build_pairs(dataset="vsp", input_dir=source, output_root=root / "out",
                        plan=rows, counts=(1, 1, 1))
            expected = normalize(raw[3:131, 4:132], "vsp")[0]
            actual = np.load(root / "out/clean/test/test.npy")
            np.testing.assert_array_equal(actual, expected)
            pair = SeismicPairDataset(root / "out", "test", 0.1)[0]
            np.testing.assert_array_equal(pair[1][0].numpy(), expected)
            bad = copy.deepcopy(rows)
            bad[0]["patch_file"] = "../escape.npy"
            with self.assertRaises(ValueError):
                validate_plan(bad, source, "vsp", (1, 1, 1))

    def test_existing_output_and_overlapping_paths_are_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            output = root / "output"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                prepare_output(source, output)
            self.assertEqual(sentinel.read_text(), "keep")
            with self.assertRaises(ValueError):
                prepare_output(source, source / "nested")
            with self.assertRaises(ValueError):
                prepare_output(source, root)


class OutputSafetyTests(unittest.TestCase):
    def test_nonempty_output_is_never_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_output_directory(output, resume=None)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")


class SummaryTests(unittest.TestCase):
    def test_duplicate_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate seeds"):
            summarize([{"seed": 42, "sigma": 0.1}] * 2)

    def test_single_seed_has_no_standard_deviation(self):
        row = {"seed": 42, "sigma": 0.1, "trainable_parameters": 1, "best_epoch": 1}
        for split in ("test", "val"):
            for metric in METRICS:
                row[f"{split}_{metric}"] = 1.0
        result, = summarize([row])
        self.assertIsNone(result["test_output_psnr_db_std"])


if __name__ == "__main__":
    unittest.main()
