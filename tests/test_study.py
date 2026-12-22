"""Unit and integration tests of the study code.

Run from the kicks folder (1_run_tests.cmd does this):

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

What is tested
--------------
* Window labels: rhythm episodes (both annotation conventions), AF / unannotated
  fractions, CinC crop positions, the LTAFDB training cap.
* Splits: no subject in two partitions; MITDB record 201 (same patient as test
  record 202) is not used for training.
* Signals: band-pass response, 250 / 500 Hz windows aligned in time, z-scoring,
  flat or missing leads.
* Metrics: every number against scikit-learn; the bootstrap against explicit
  resampling of subjects; CinC recording-level aggregation.
* Models: input/output shapes of all five models for 1 and 2 leads; the
  pre-trained one-lead kernel adapted to two identical leads gives the released
  one-lead features; saved weights reload exactly.
* Training (GPU): two runs give bit-identical results; a run interrupted after
  epoch 2 and resumed gives the same result as an uninterrupted run; the single
  test evaluation records the test-set fingerprint.
* Runner: a job can be claimed once; a live claim cannot be removed.
* Data cache (real data): array sizes, splits, labels, z-scored windows, MITDB 201/202.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from study import common, datasets, metrics, signals
from study.common import CACHE_DIR, PROTOCOL, labels_of, max_epochs_for

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    HAS_CUDA = False


# =========================================================================== windows and labels
class RhythmAnnotations(unittest.TestCase):
    def test_mit_style_tokens_change_the_rhythm(self):
        episodes = datasets.rhythm_intervals([0, 1000, 5000], ["(N", "(AFIB", "(N"], 8000)
        self.assertEqual(episodes, [("N", 0, 1000), ("AFIB", 1000, 5000), ("N", 5000, 8000)])

    def test_icentia_style_brackets_leave_gaps_and_zero_length_tokens(self):
        samples = [100, 900, 1200, 1500, 2000, 2500, 3000]
        notes = ["(N", ")", "(AFIB", ")", "(N)", "(N", ")"]
        episodes = datasets.rhythm_intervals(samples, notes, 4000)
        self.assertEqual(episodes, [("N", 100, 900), ("AFIB", 1200, 1500), ("N", 2500, 3000)])

    def test_non_rhythm_notes_are_ignored(self):
        episodes = datasets.rhythm_intervals([0, 50, 400, 600], ["(AFIB", "PSE", "", "MISSB"], 1000)
        self.assertEqual(episodes, [("AFIB", 0, 1000)])

    def test_window_fractions(self):
        starts, af, annotated = datasets.rhythm_window_labels([("AFIB", 0, 1500), ("N", 1500, 2500)], 3000, 1000)
        np.testing.assert_array_equal(starts, [0, 1000, 2000])
        np.testing.assert_allclose(af, [1.0, 0.5, 0.0])
        np.testing.assert_allclose(annotated, [1.0, 1.0, 0.5])

    def test_af_rule_thresholds(self):
        rule = PROTOCOL["af_window_rule"]
        self.assertEqual((rule["min_af_fraction"], rule["min_annotated_fraction"]), (0.5, 0.5))


class CincCrops(unittest.TestCase):
    def test_crops_cover_the_recording(self):
        for n in (3000, 3001, 8999, 9000, 10_000, 18_286, 18_300):
            starts = datasets.cinc_crop_starts(n, 3000, 6)
            self.assertEqual(len(starts), max(1, len(set(starts))))
            self.assertTrue(all(s % 6 == 0 and 0 <= s and s + 3000 <= n for s in starts), (n, starts))
            self.assertLessEqual(len(starts), math.ceil(n / 3000))
            covered = np.zeros(n, bool)
            for s in starts:
                covered[s:s + 3000] = True
            self.assertGreaterEqual(covered.sum(), n - 5, n)          # at most step - 1 samples at the end

    def test_examples(self):
        self.assertEqual(datasets.cinc_crop_starts(9000, 3000, 6), [0, 3000, 6000])
        self.assertEqual(datasets.cinc_crop_starts(2700, 3000, 6), [0])


class TrainingCap(unittest.TestCase):
    def test_class_stratified_and_deterministic(self):
        rows = [dict(label=0, i=i) for i in range(3000)] + [dict(label=1, i=3000 + i) for i in range(500)]
        a = datasets.cap_training_windows(rows, 2000, "ltafdb", "x")
        b = datasets.cap_training_windows(rows, 2000, "ltafdb", "x")
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2000)
        self.assertEqual(sum(r["label"] == 1 for r in a), 500)            # the rare class is kept whole
        self.assertEqual([r["i"] for r in a], sorted(r["i"] for r in a))  # original order kept
        self.assertNotEqual(a, datasets.cap_training_windows(rows, 2000, "ltafdb", "y"))
        self.assertEqual(datasets.cap_training_windows(rows[:10], 2000, "ltafdb", "x"), rows[:10])


class Splits(unittest.TestCase):
    def test_subjects_are_disjoint_and_201_is_not_trained_on(self):
        splits = datasets.load_splits()
        for dataset, parts in splits.items():
            owners = {}
            for part, units in parts.items():
                for unit in units:
                    subject = datasets.subject_of(dataset, unit)
                    self.assertEqual(owners.setdefault(subject, part), part, (dataset, subject))
        self.assertNotIn("201", splits["mitdb"]["train"])
        self.assertIn("202", splits["mitdb"]["test"])
        self.assertEqual(datasets.subject_of("mitdb", "202"), "201+202")

    def test_epoch_caps(self):
        self.assertEqual(max_epochs_for(37_216), 42)        # MITDB
        self.assertEqual(max_epochs_for(20_059), 77)        # CinC 2017
        for n in (62_242, 112_678, 116_000, 127_446):       # AFDB, Icentia11k, LTAFDB, SVDB
            self.assertEqual(max_epochs_for(n), 30)


# =========================================================================== signals
class Signals(unittest.TestCase):
    def test_bandpass_response(self):
        fs = 360.0
        t = np.arange(int(60 * fs)) / fs
        middle = slice(int(10 * fs), int(50 * fs))
        for frequency, low, high in ((10, 0.97, 1.03), (0.1, 0.0, 0.05), (60, 0.0, 0.05)):
            x = np.sin(2 * np.pi * frequency * t)[:, None]
            gain = signals.bandpass(x, fs)[middle].std() / x[middle].std()
            self.assertTrue(low <= gain <= high, (frequency, gain))

    def test_both_rates_show_the_same_ten_seconds(self):
        fs, n = 360.0, 360 * 40
        x = np.zeros((n, 2))
        peaks = np.arange(500, n, 290)                                   # narrow pulses, irregular phase
        for p in peaks:
            x[p - 3:p + 4, 0] += np.hanning(7)
        x[:, 1] = 0.5 * x[:, 0]
        filtered = signals.bandpass(x, fs)
        start = 360 * 12 + 77
        out, zeroed, reasons = signals.process_windows(filtered, np.zeros_like(x, bool), fs, [start], [3600], [250, 500])
        self.assertEqual(reasons, [""])
        expected = [(p - start) / fs for p in peaks if start + 50 <= p < start + 3550]
        for rate in (250, 500):
            trace = out[rate][0, 0]
            found = [i / rate for i in range(1, len(trace) - 1)
                     if trace[i] > 3 and trace[i] >= trace[i - 1] and trace[i] > trace[i + 1]]
            self.assertEqual(len(found), len(expected), rate)
            self.assertLess(np.max(np.abs(np.array(found) - expected)), 1.5 / rate, rate)

    def test_zscore_flat_and_missing_leads(self):
        rng = np.random.default_rng(0)
        fs, n = 250.0, 250 * 30
        x = rng.normal(size=(n, 2))
        x[:, 1] = 0.0                                                    # flat lead
        filtered = signals.bandpass(x, fs)
        out, zeroed, reasons = signals.process_windows(filtered, np.zeros_like(x, bool), fs, [1000], [2500], [250, 500])
        for rate in (250, 500):
            lead = out[rate][0, 0]
            self.assertAlmostEqual(float(lead.mean()), 0.0, places=5)
            self.assertAlmostEqual(float(lead.std()), 1.0, places=5)
            self.assertTrue((out[rate][0, 1] == 0).all())
        self.assertEqual(zeroed.tolist(), [[False, True]])
        missing = np.zeros_like(x, bool)
        missing[1100, 0] = True                                          # a missing sample in lead 0
        out, zeroed, reasons = signals.process_windows(filtered, missing, fs, [1000], [2500], [250])
        self.assertEqual(reasons, ["no_usable_channel"])


# =========================================================================== metrics
def random_predictions(n: int, k: int, seed: int, ties: bool = False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    p = rng.dirichlet(np.ones(k), n)
    p[np.arange(n), y] += rng.uniform(0, 0.8, n)                       # informative but imperfect
    p /= p.sum(1, keepdims=True)
    if ties:
        p = np.round(p, 2)
        p /= p.sum(1, keepdims=True)
    return y, p


class Metrics(unittest.TestCase):
    def test_summarize_matches_sklearn(self):
        for k, labels in ((3, ["N", "S", "V"]), (2, ["non-AF", "AF"]), (4, ["N", "A", "O", "~"])):
            y, p = random_predictions(3000, k, seed=k)
            s = metrics.summarize(y, p, labels)
            pred = p.argmax(1)
            self.assertAlmostEqual(s["accuracy"], accuracy_score(y, pred), places=12)
            self.assertAlmostEqual(s["macro_f1"], f1_score(y, pred, average="macro"), places=12)
            self.assertAlmostEqual(s["balanced_accuracy"], balanced_accuracy_score(y, pred), places=12)
            aurocs = [roc_auc_score(y == c, p[:, c]) for c in range(k)]
            self.assertAlmostEqual(s["macro_auroc"], float(np.mean(aurocs)), places=12)
            self.assertAlmostEqual(s["macro_auprc"], float(np.mean([average_precision_score(y == c, p[:, c])
                                                                     for c in range(k)])), places=12)
            for c in range(k):
                self.assertAlmostEqual(s["per_class"][c]["precision"], precision_score(y == c, pred == c), places=12)
                self.assertAlmostEqual(s["per_class"][c]["recall"], recall_score(y == c, pred == c), places=12)
                self.assertAlmostEqual(s["per_class"][c]["specificity"], recall_score(y != c, pred != c), places=12)
            if k == 4:
                self.assertAlmostEqual(s["cinc_f1_nao"], float(np.mean(f1_score(y, pred, average=None)[:3])),
                                       places=12)

    def test_cinc_recordings_average_their_crops(self):
        meta = pd.DataFrame(dict(subject=["A1", "A1", "A1", "A2", "A2"], record=["r1"] * 3 + ["r2"] * 2,
                                 label=[2, 2, 2, 0, 0]))
        p = np.array([[.1, .2, .7, 0], [.3, .3, .4, 0], [.2, .2, .6, 0], [.9, .1, 0, 0], [.5, .5, 0, 0]])
        units, up = metrics.scored_units(meta, p, "cinc2017")
        self.assertEqual(units.subject.tolist(), ["A1", "A2"])
        self.assertEqual(units.n_crops.tolist(), [3, 2])
        np.testing.assert_allclose(up, [[0.2, 0.7 / 3, 1.7 / 3, 0], [0.7, 0.3, 0, 0]])
        meta.loc[4, "label"] = 1
        with self.assertRaises(ValueError):
            metrics.scored_units(meta, p, "cinc2017")

    def _subjects(self, n: int, n_subjects: int, seed: int):
        return np.sort(np.random.default_rng(seed).integers(0, n_subjects, n))

    def test_bootstrap_equals_explicit_resampling(self):
        k, n, n_subjects = 3, 2000, 40
        y, p = random_predictions(n, k, seed=7, ties=True)
        subject = self._subjects(n, n_subjects, 8)
        counts = metrics.bootstrap_counts(n_subjects, replicates=25, seed=3)
        confusions = metrics.subject_confusions(subject, y, p.argmax(1), k, n_subjects)
        boot = metrics.bootstrap_confusion_metrics(confusions, counts)
        auroc = metrics.bootstrap_macro_auroc(subject, y, p, counts, chunk=7)
        for r in range(len(counts)):
            take = np.repeat(np.arange(n), counts[r][subject])           # every unit of a drawn subject, w times
            yy, pp = y[take], p[take]
            self.assertAlmostEqual(boot["accuracy"][r], accuracy_score(yy, pp.argmax(1)), places=12)
            self.assertAlmostEqual(boot["macro_f1"][r], f1_score(yy, pp.argmax(1), average="macro"), places=12)
            self.assertAlmostEqual(boot["balanced_accuracy"][r], balanced_accuracy_score(yy, pp.argmax(1)), places=12)
            expected = np.mean([roc_auc_score(yy == c, pp[:, c]) for c in range(k)])
            self.assertAlmostEqual(auroc[r], expected, places=12)

    def test_bootstrap_without_resampling_gives_the_point_estimate(self):
        y, p = random_predictions(500, 2, seed=11)
        subject = self._subjects(500, 9, 12)
        ones = np.ones((1, 9), dtype=np.int64)
        boot = metrics.bootstrap_confusion_metrics(metrics.subject_confusions(subject, y, p.argmax(1), 2, 9), ones)
        point = metrics.summarize(y, p, ["non-AF", "AF"])
        self.assertAlmostEqual(boot["macro_f1"][0], point["macro_f1"], places=12)
        self.assertAlmostEqual(metrics.bootstrap_macro_auroc(subject, y, p, ones)[0], point["macro_auroc"], places=12)

    def test_bootstrap_counts_are_reproducible(self):
        a = metrics.bootstrap_counts(13)
        np.testing.assert_array_equal(a, metrics.bootstrap_counts(13))
        self.assertEqual(a.shape, (PROTOCOL["evaluation"]["bootstrap_replicates"], 13))
        self.assertTrue((a.sum(1) == 13).all())

    def test_interval_and_p_value_edge_cases(self):
        self.assertTrue(all(math.isnan(v) for v in metrics.percentile_interval(np.array([np.nan, np.nan]))))
        self.assertTrue(math.isnan(metrics.paired_p_value(np.array([np.nan]))))
        self.assertEqual(metrics.paired_p_value(np.full(100, 0.1)), 0.0)
        self.assertEqual(metrics.paired_p_value(np.linspace(-1, 1, 101)), 1.0)
        low, high = metrics.percentile_interval(np.arange(1001, dtype=float))
        self.assertAlmostEqual(low, 25.0)
        self.assertAlmostEqual(high, 975.0)


# =========================================================================== models
@unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from study.training import configure_torch
        configure_torch(True)                      # float32 without TF32, as in the study

    def test_shapes_for_native_leads_and_every_task(self):
        from study.models import build_model, input_hz
        for name in PROTOCOL["models"]:
            for channels, task, classes in ((2, "beat", 3), (1, "af", 2), (1, "cinc", 4)):
                torch.manual_seed(0)
                model = build_model(name, channels, task, classes).cuda().eval()
                x = torch.randn(3, channels, input_hz(name) * 10, device="cuda")
                with torch.no_grad():
                    self.assertEqual(tuple(model(x).shape), (3, classes))
                    local, last = model.sequences(x)
                self.assertIn(local.shape[-1], (312, 313), name)            # 31.25 frames per second
                with self.assertRaises(ValueError):
                    model(torch.randn(1, channels + 1, input_hz(name) * 10, device="cuda"))

    def test_two_identical_leads_reproduce_the_released_one_lead_features(self):
        from study.models import build_model
        for name in ("ecgfounder", "clef"):
            one = build_model(name, 1, "af", 2).cuda().eval()
            two = build_model(name, 2, "af", 2).cuda().eval()
            x = torch.randn(4, 1, 5000, device="cuda")
            with torch.no_grad():
                a, b = one.features(x), two.features(torch.cat([x, x], dim=1))
            self.assertLess(float((a - b).abs().max() / a.abs().max()), 1e-4, name)

    def test_saved_weights_reload_exactly(self):
        from study.models import build_model, load_trained_model
        folder = Path(tempfile.mkdtemp())
        try:
            model = build_model("resnet_transformer", 2, "beat", 3).cuda().eval()
            torch.save(dict(state_dict=model.state_dict(), model="resnet_transformer", channels=2, task="beat",
                            labels=["N", "S", "V"]), folder / "best.pt")
            again = load_trained_model(folder / "best.pt", "cuda")
            x = torch.randn(2, 2, 2500, device="cuda")
            with torch.no_grad():
                self.assertTrue(torch.equal(model(x), again(x)))
        finally:
            shutil.rmtree(folder)


# =========================================================================== training (synthetic data)
@unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
class Training(unittest.TestCase):
    """A small two-lead AF-like dataset under the name 'afdb' in a temporary cache."""

    @classmethod
    def setUpClass(cls):
        from study import training
        cls.training = training
        cls.root = Path(tempfile.mkdtemp())
        cache = cls.root / "cache" / "afdb"
        cache.mkdir(parents=True)
        rng = np.random.default_rng(0)
        parts = [("train", 2048, 8), ("val", 512, 4), ("test", 512, 4)]       # 8 steps per epoch
        rows, signals_250, signals_500 = [], [], []
        for part, n, n_subjects in parts:
            for i in range(n):
                label = int(rng.random() < 0.4)
                frequency = 7.0 if label else 2.0
                for rate, store in ((250, signals_250), (500, signals_500)):
                    t = np.arange(10 * rate) / rate
                    x = np.stack([np.sin(2 * np.pi * frequency * t + rng.uniform(0, 6)) + rng.normal(0, 0.5, t.size)
                                  for _ in range(2)])
                    store.append(((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)).astype(np.float16))
                rows.append(dict(row=len(rows), dataset="afdb", split=part, subject=f"{part}{i % n_subjects}",
                                 record=f"synthetic/{part}{i % n_subjects}", start=i * 2500, label=label))
        pd.DataFrame(rows).to_csv(cache / "windows.csv", index=False)
        np.save(cache / "x250.npy", np.stack(signals_250))
        np.save(cache / "x500.npy", np.stack(signals_500))
        (cache / "manifest.json").write_text("{}", encoding="utf-8")
        cls.saved = (training.CACHE_DIR, dict(training.T))
        training.CACHE_DIR = cls.root / "cache"
        training.T.update(max_epochs=4, max_epochs_min_steps=0, min_epochs=4, early_stopping_patience=10)

    @classmethod
    def tearDownClass(cls):
        cls.training.CACHE_DIR = cls.saved[0]
        cls.training.T.clear()
        cls.training.T.update(cls.saved[1])
        shutil.rmtree(cls.root, ignore_errors=True)

    def run_fit(self, stage: str, report=None):
        job = self.training.Job(42, "afdb", "cnn_bigru")
        return job, self.training.fit(job, self.root / stage, False, report or (lambda phase, **fields: None))

    def comparable(self, stage: str):
        folder = self.root / stage / "seed42" / "afdb" / "cnn_bigru"
        keys = ("epoch", "train_loss", "val_macro_f1", "best_epoch", "max_grad_norm", "learning_rates", "steps")
        history = [{k: h[k] for k in keys} for h in json.loads((folder / "history.json").read_text())]
        state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)["state_dict"]
        return history, state, np.load(folder / "val_probabilities.npy")

    def assert_same_fit(self, a: str, b: str):
        ha, sa, pa = self.comparable(a)
        hb, sb, pb = self.comparable(b)
        self.assertEqual(ha, hb)
        self.assertEqual(sa.keys(), sb.keys())
        for key in sa:
            self.assertTrue(torch.equal(sa[key], sb[key]), key)
        np.testing.assert_array_equal(pa, pb)

    def test_1_runs_are_bit_identical(self):
        self.run_fit("a")
        self.run_fit("b")
        self.assert_same_fit("a", "b")
        self.assertEqual(len(self.comparable("a")[0]), 4)

    def test_2_resumed_run_equals_uninterrupted_run(self):
        class Interrupt(Exception):
            pass

        def interrupt_after_epoch_2(phase, **fields):
            if phase == "epoch_done" and fields["epoch"] == 2:
                raise Interrupt

        if not (self.root / "a" / "seed42" / "afdb" / "cnn_bigru" / "selected.json").exists():
            self.run_fit("a")
        with self.assertRaises(Interrupt):
            self.run_fit("c", interrupt_after_epoch_2)
        folder = self.root / "c" / "seed42" / "afdb" / "cnn_bigru"
        self.assertTrue((folder / "last.pt").exists())
        self.assertFalse((folder / "selected.json").exists())
        events = []
        self.run_fit("c", lambda phase, **fields: events.append(phase))
        self.assertIn("resumed", events)
        self.assertFalse((folder / "last.pt").exists())
        self.assert_same_fit("a", "c")

    def test_3_single_test_evaluation(self):
        from study.evaluate import evaluate_fit, test_set_fingerprint
        job, selected = self.run_fit("a")
        result = evaluate_fit(job, self.root / "a", False, lambda phase, **fields: None)
        frame = self.training.load_windows("afdb")
        self.assertEqual(result["test_set_sha256"], test_set_fingerprint(frame[frame.split == "test"].reset_index(drop=True)))
        self.assertEqual(result["test_windows"], 512)
        self.assertGreater(result["macro_auroc"], 0.8)                    # the synthetic task is learnable
        again = evaluate_fit(job, self.root / "a", False, lambda phase, **fields: None)
        self.assertEqual(again, json.loads((self.root / "a" / "seed42" / "afdb" / "cnn_bigru" /
                                            "test_metrics.json").read_text()))


# =========================================================================== runner
class Runner(unittest.TestCase):
    def test_jobs_and_claims(self):
        from study import run
        jobs = run.all_jobs("full")
        self.assertEqual(len(jobs), 90)
        self.assertEqual(len({j.key for j in jobs}), 90)
        order0, order1 = run.preferred_order(jobs, 0), run.preferred_order(jobs, 1)
        self.assertTrue(order0[0].model in ("ecgfounder", "clef") and order1[0].model == "resnet")
        self.assertEqual(sorted(j.key for j in order0), sorted(j.key for j in order1))
        saved = run.RUNS_DIR
        run.RUNS_DIR = Path(tempfile.mkdtemp())
        try:
            handle = run.claim(jobs[0], "full", 0)
            self.assertIsNotNone(handle)
            self.assertIsNone(run.claim(jobs[0], "full", 1))
            if os.name == "nt":                                           # an open claim cannot be deleted
                with self.assertRaises(SystemExit):
                    run.release_stale_claims("full")
            os.close(handle)
            run.release_stale_claims("full")
            self.assertFalse((run.RUNS_DIR / "full" / "claims" / f"{jobs[0].key}.claim").exists())
        finally:
            shutil.rmtree(run.RUNS_DIR, ignore_errors=True)
            run.RUNS_DIR = saved

    def test_holm_adjustment(self):
        from study.report import holm
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(holm([0.5]), [0.5])


# =========================================================================== the real data cache
@unittest.skipUnless((CACHE_DIR / "summary.json").exists(), "the data cache has not been built")
class Cache(unittest.TestCase):
    def test_every_dataset(self):
        splits = datasets.load_splits()
        for dataset in PROTOCOL["datasets"]:
            with self.subTest(dataset=dataset):
                folder = CACHE_DIR / dataset
                manifest = common.read_json(folder / "manifest.json")
                frame = pd.read_csv(folder / "windows.csv", dtype={"subject": str, "record": str},
                                    keep_default_na=False)
                x250 = np.load(folder / "x250.npy", mmap_mode="r")
                x500 = np.load(folder / "x500.npy", mmap_mode="r")
                channels = datasets.SPECS[dataset].channels
                self.assertEqual(x250.shape, (len(frame), channels, 2500))
                self.assertEqual(x500.shape, (len(frame), channels, 5000))
                np.testing.assert_array_equal(frame.row.to_numpy(), np.arange(len(frame)))
                self.assertTrue(frame.label.between(0, len(labels_of(dataset)) - 1).all())
                owners = frame.groupby("subject").split.nunique()
                self.assertTrue((owners == 1).all(), "a subject appears in two splits")
                for part in datasets.PARTS:
                    allowed = {datasets.subject_of(dataset, u) for u in splits[dataset][part]}
                    self.assertTrue(set(frame[frame.split == part].subject) <= allowed, part)
                    self.assertEqual(sorted(set(frame[frame.split == part].subject)),
                                     sorted(manifest["subjects"][part]))
                totals = {c["split"]: c["windows"] for c in manifest["counts"] if c["label"] == "ALL"}
                self.assertEqual(frame.split.value_counts().to_dict(), totals)
                rows = np.sort(np.random.default_rng(1).choice(len(frame), min(1500, len(frame)), replace=False))
                for array in (x250, x500):
                    sample = np.asarray(array[rows], dtype=np.float32)
                    self.assertTrue(np.isfinite(sample).all())
                    zeroed = (sample == 0).all(axis=2)
                    used = ~zeroed
                    if dataset == "cinc2017":                             # short recordings are zero padded
                        used &= (frame.length.to_numpy()[rows] >= 3000)[:, None]
                    self.assertLess(np.abs(sample.mean(axis=2)[used]).max(), 0.02)
                    self.assertLess(np.abs(sample.std(axis=2)[used] - 1).max(), 0.02)

    def test_mitdb_patient_201_202(self):
        frame = pd.read_csv(CACHE_DIR / "mitdb" / "windows.csv", dtype={"subject": str, "record": str},
                            keep_default_na=False)
        self.assertFalse(frame.record.str.endswith("/201").any())
        test_202 = frame[frame.record.str.endswith("/202")]
        self.assertFalse(test_202.empty)
        self.assertEqual(set(test_202.split), {"test"})
        self.assertEqual(set(test_202.subject), {"201+202"})
        paced = ("/102", "/104", "/107", "/217")
        self.assertFalse(frame.record.str.endswith(paced).any())


if __name__ == "__main__":
    unittest.main()
