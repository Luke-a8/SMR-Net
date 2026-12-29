"""Synthetic checks for manuscript equations, axis conventions and run selection."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmark import operation_counts
from dataset import DEFAULT_SPLIT_COUNTS, DatasetConfig
from model import (DHFS, GCB, MRGA, ModelConfig, SMRNet,
                   count_trainable_parameters)
from paper_eval import FixedNoise, inspect_patch, time_trace
from paper_protocol import SEEDS, TRAIN_SIGMAS, load_best, validate_grid, validate_run
from prepare_dataset import noisy_patch, stable_seed
from train import build_run_config, parse_args


class NetworkChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = SMRNet().eval()

    def test_stages_and_count(self):
        model = self.model
        self.assertEqual(sum(isinstance(m, GCB) for m in model.modules()), 18)
        self.assertEqual(sum(isinstance(m, DHFS) for m in model.modules()), 4)
        blocks = [m for m in model.modules() if isinstance(m, MRGA)]
        self.assertEqual([m.expand.out_channels for m in blocks], [191, 430, 920])
        counts = operation_counts(model)
        self.assertEqual(counts["trainable_parameters"], count_trainable_parameters(model))
        self.assertEqual(counts["operations"]["conv_mac2"], 5_288_535_552)
        self.assertEqual(counts["flops"], 5_499_043_584)

    @torch.no_grad()
    def test_mrga(self):
        module = self.model.context3
        x = torch.randn(1, 124, 8, 8)
        normalized = module.norm(x)
        features = F.silu(module.expand(normalized))
        weights = module.router(normalized).softmax(dim=1)
        branches = [module.local, module.horizontal, module.vertical, module.dilated]
        self.assertEqual([b.kernel_size for b in branches], [(7, 7), (1, 15), (15, 1), (3, 3)])
        self.assertEqual(branches[-1].dilation, (3, 3))
        self.assertTrue(all(b.bias is None and b.groups == b.in_channels for b in branches))
        fused = sum(b(features) * weights[:, i:i+1] for i, b in enumerate(branches))
        expected = x + module.layer_scale * module.gate(normalized) * module.output(fused)
        torch.testing.assert_close(module(x), expected)

    @torch.no_grad()
    def test_dhfs(self):
        module = self.model.up1
        deep, skip = torch.randn(1, 62, 4, 4), torch.randn(1, 31, 8, 8)
        up = module.upsample(deep)
        projected = module.skip_projection(skip)
        low = F.avg_pool2d(F.pad(projected, (1,) * 4, mode="replicate"), 3, stride=1)
        detail = projected - low
        gate = module.keep_gate(torch.cat((module.structure_estimator(up),
                                           module.noise_estimator(detail.abs())), 1))
        expected = module.fusion(torch.cat((up, low + gate * detail), 1))
        torch.testing.assert_close(module(deep, skip), expected)

    def test_axes_and_hooks(self):
        array = np.arange(24).reshape(4, 6)
        np.testing.assert_array_equal(time_trace(array, "MAVO")[:, 2], array[2, :])
        np.testing.assert_array_equal(time_trace(array, "VSP")[:, 2], array[:, 2])
        noisy = torch.randn(1, 128, 128)
        maps = inspect_patch(self.model, noisy, noisy, "MAVO", 51)
        np.testing.assert_array_equal(maps["noisy_trace"], noisy[0, 50].numpy())
        self.assertEqual(maps["routing_native"].shape, (4, 32, 32))
        np.testing.assert_allclose(maps["routing"].sum(0), 1, atol=2e-7)
        self.assertTrue(np.all((maps["retention"] >= 0) & (maps["retention"] <= 1)))
        np.testing.assert_allclose(maps["restored"] + maps["predicted_noise"],
                                   maps["noisy"], atol=5e-7)

    def test_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(dataset_name="MAVO normalized seismic patch pairs",
                        patch_shape=[128, 128], preparation={"split_seed": 2026},
                        split_counts=DEFAULT_SPLIT_COUNTS,
                        normalization={"name": "per_patch_minmax_to_minus_one_one"},
                        noise=dict(domain="normalized_minus_one_one", sigmas=[0.1, 0.2],
                                   type="additive_white_gaussian_noise", global_seed=42,
                                   clip_noisy_to_minus_one_one=False))
            (root / "dataset_config.json").write_text(json.dumps(meta), encoding="utf-8")
            args = parse_args(["--data-root", tmp, "--output-dir", str(root / "train")])
            cpu = torch.device("cpu")
            config = build_run_config(args, ModelConfig(), DatasetConfig(root),
                                      cpu, meta, count_trainable_parameters(self.model))
            self.assertEqual(validate_run(config), "MAVO")
            wrong = copy.deepcopy(config)
            wrong["training"]["epochs"] = 1
            with self.assertRaises(ValueError):
                validate_run(wrong)
            state = dict(config=config, architecture_id=config["architecture_id"],
                         epoch=2, best_val_psnr=2., history=dict(epoch=[1, 2], val_psnr=[1., 2.]),
                         model_state=self.model.state_dict())
            path = root / "test.pth"
            torch.save(state, path)
            self.assertEqual(load_best(path, root, cpu, fixed=True)[1:], ("MAVO", 0.1, 42))
            state["history"]["val_psnr"] = [3., 2.]
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "highest validation"):
                load_best(path, root, cpu, fixed=True)
            config["training"]["seed"] = 43
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "seed 42"):
                load_best(path, root, cpu, fixed=True)

    def test_grid(self):
        rows = [dict(seed=seed, sigma=s) for s in TRAIN_SIGMAS for seed in SEEDS]
        validate_grid(rows)
        for invalid in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                validate_grid(invalid)

    def test_fixed_noise(self):
        name = "sample.npy"
        clean = np.zeros((128, 128), dtype=np.float32)
        expected = noisy_patch(clean, 0.1, stable_seed(42, "test", name, 0.1))

        class Pairs(list):
            sigma = 0.1

        pairs = Pairs([(torch.from_numpy(expected[None]), torch.from_numpy(clean[None]), name)])
        dataset = FixedNoise(pairs, 0.1)
        np.testing.assert_array_equal(dataset[0][0][0].numpy(), expected)
        self.assertFalse(torch.equal(dataset[0][0], FixedNoise(pairs, 0.15)[0][0]))
        pairs[0][0].zero_()
        with self.assertRaises(ValueError):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
