"""Tests of the shared models (GPU and the data cache are required).

    .venv\\Scripts\\python.exe tests\\test_shared.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import shared.common as common
import shared.training as training
from shared.models import SharedClassifier
from study.common import exit_process, labels_of, read_json
from study.datasets import SPECS
from study.models import MODEL_NAMES, build_model, input_hz
from study.training import configure_torch


class Sampling(unittest.TestCase):
    def test_every_window_once_per_pass(self):
        n, count = 1000, 640                          # epochs do not align with passes
        rows = np.concatenate([training.epoch_rows(42, "mitdb", n, e, count) for e in range(1, 26)])
        self.assertEqual(len(rows), 16 * n)
        for k in range(16):
            self.assertTrue(np.array_equal(np.sort(rows[k * n:(k + 1) * n]), np.arange(n)))
        self.assertFalse(np.array_equal(rows[:n], rows[n:2 * n]))

    def test_epoch_longer_than_dataset(self):
        rows = training.epoch_rows(42, "cinc2017", 300, 1, 1000)
        self.assertEqual(np.bincount(rows, minlength=300).min(), 3)
        self.assertEqual(np.bincount(rows, minlength=300).max(), 4)


class Models(unittest.TestCase):
    def setUp(self):
        configure_torch()

    def windows(self, name, n=3):
        generator = torch.Generator().manual_seed(1)
        return {d: torch.randn(n, SPECS[d].channels, input_hz(name) * 10, generator=generator).cuda()
                for d in common.DATASETS}

    def test_mixed_batch_equals_single_dataset_batches(self):
        """In evaluation mode the other datasets in a batch must not change a prediction."""
        for name in MODEL_NAMES:
            model, windows = SharedClassifier(name).cuda().eval(), self.windows(name)
            with torch.inference_mode():
                mixed = model(windows)
                for d, x in windows.items():
                    self.assertEqual(mixed[d].shape, (3, len(labels_of(d))))
                    self.assertLess((model({d: x})[d] - mixed[d]).abs().max().item(), 1e-3, f"{name} {d}")

    def test_same_backbone_as_the_separate_models(self):
        """With equal weights, a shared model gives the same output as the separate model."""
        for name in MODEL_NAMES:
            windows = self.windows(name)
            for d in ("mitdb", "icentia11k", "cinc2017"):
                leads, task = SPECS[d].channels, SPECS[d].task
                torch.manual_seed(0)
                shared = SharedClassifier(name).cuda().eval()
                single = build_model(name, leads, task, len(labels_of(d)), pretrained=False).cuda().eval()
                state = {}
                for key in single.state_dict():
                    if key.startswith("head."):
                        state[key] = shared.heads[task].state_dict()[key[5:]]
                    else:
                        source = shared.base.state_dict()
                        if key in source:
                            state[key] = source[key]
                        else:                         # the first convolution, stored per lead count
                            matches = [k for k in source if f".by_leads.{leads}." in k
                                       and k.replace(f".by_leads.{leads}", "") == key]
                            self.assertEqual(len(matches), 1, key)
                            state[key] = source[matches[0]]
                single.load_state_dict(state, strict=True)
                with torch.inference_mode():
                    difference = (single(windows[d]) - shared({d: windows[d]})[d]).abs().max().item()
                self.assertLess(difference, 1e-4, f"{name} {d}")

    def test_wrong_lead_count_is_refused(self):
        model = SharedClassifier("cnn_bigru").cuda()
        with self.assertRaises(ValueError):
            model({"mitdb": torch.randn(2, 1, 2500).cuda()})

    def test_every_used_parameter_trains(self):
        """The original backbones hold a few layers they never use (e.g. in the first block). The shared
        models must leave exactly the same layers untrained as the separate models, and no others."""
        for name in MODEL_NAMES:
            model, windows = SharedClassifier(name).cuda(), self.windows(name)
            sum(z.square().mean() for z in model(windows).values()).backward()
            single = build_model(name, 2, "beat", 3, pretrained=False).cuda()
            single(windows["mitdb"]).square().mean().backward()
            unused = {k.removeprefix("base.") for k, p in model.named_parameters() if p.grad is None}
            self.assertEqual(unused, {k for k, p in single.named_parameters() if p.grad is None}, name)
            self.assertEqual(len(model.new_parameters()) + len(model.pretrained_parameters()),
                             len(list(model.parameters())))


class Interrupted(Exception):
    pass


class Resume(unittest.TestCase):
    def test_interrupted_fit_gives_the_same_model(self):
        """Real data, pilot size: stop in epoch 3, resume, compare with an uninterrupted fit."""
        job = common.SharedJob(42, "cnn_bigru")

        def stop_in_epoch_3(phase, **fields):
            if phase == "train" and fields["epoch"] == 3:
                raise Interrupted

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with mock.patch.object(common, "RUNS_DIR", Path(a)):
                training.fit(job, common.PILOT, lambda *_, **__: None)
                whole = read_json(job.folder(common.PILOT) / "history.json")
                whole_p = {d: np.load(job.folder(common.PILOT) / d / "val_probabilities.npy") for d in common.DATASETS}
            with mock.patch.object(common, "RUNS_DIR", Path(b)):
                with self.assertRaises(Interrupted):
                    training.fit(job, common.PILOT, stop_in_epoch_3)
                self.assertEqual(len(read_json(job.folder(common.PILOT) / "history.json")), 2)
                training.fit(job, common.PILOT, lambda *_, **__: None)
                resumed = read_json(job.folder(common.PILOT) / "history.json")
                resumed_p = {d: np.load(job.folder(common.PILOT) / d / "val_probabilities.npy")
                             for d in common.DATASETS}
        for h, r in zip(whole, resumed, strict=True):
            for key in ("train_loss_per_dataset", "val_macro_f1_per_dataset", "max_grad_norm", "learning_rates"):
                self.assertEqual(h[key], r[key], key)
        for d in common.DATASETS:
            self.assertTrue(np.array_equal(whole_p[d], resumed_p[d]), d)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    exit_process(0 if result.wasSuccessful() else 1)
