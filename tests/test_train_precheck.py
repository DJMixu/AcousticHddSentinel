#!/usr/bin/env python3
"""Fail-fast bramki kalibracji biasu 'normal' przed epoką 1 (bez treningu, bez GPU)."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

import train_cnn  # noqa: E402
from train_cnn import check_bias_calibration_feasible  # noqa: E402

CLASSES = ["beeping", "clicking", "normal", "scratching"]


def fake_val(n_normal_recs: int, windows: int = 3):
    paths, labels = [], []
    for r in range(n_normal_recs):
        for w in range(windows):
            paths.append(f"/x/validate/normal/rec{r}_chunk{w:03d}.npy")
            labels.append(2)
    for r in range(20):  # nagrania awarii nie wliczają się do licznika 'normal'
        paths.append(f"/x/validate/clicking/click{r}_chunk000.npy")
        labels.append(1)
    return SimpleNamespace(file_paths=paths, labels=labels)


class TestBiasPrecheck(unittest.TestCase):
    def test_counts_recordings_not_windows(self):
        self.assertEqual(check_bias_calibration_feasible(fake_val(7), CLASSES, 0.09, 7), 7)

    def test_too_few_normal_recordings_raises_with_hint(self):
        with self.assertRaises(ValueError) as cm:
            check_bias_calibration_feasible(fake_val(7), CLASSES, 0.09, 15)
        msg = str(cm.exception)
        self.assertIn("7 < --min-bias-recordings 15", msg)
        self.assertIn("--target-val-fpr 0", msg)

    def test_disabled_when_target_fpr_zero_or_min_zero(self):
        self.assertIsNone(check_bias_calibration_feasible(fake_val(1), CLASSES, 0.0, 15))
        self.assertIsNone(check_bias_calibration_feasible(fake_val(1), CLASSES, 0.09, 0))

    def test_cli_defaults_unchanged(self):
        src = (PROJECT_ROOT / "ml" / "train_cnn.py").read_text(encoding="utf-8")
        self.assertRegex(src, r'"--target-val-fpr", type=float, default=0\.09')
        self.assertRegex(src, r'"--min-bias-recordings", type=int, default=15')

    def test_run_training_fails_before_epoch_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "ds", Path(tmp) / "out"
            rng = np.random.default_rng(0)
            for split in ("train", "validate", "test"):
                for cls in CLASSES:
                    d = root / split / cls
                    d.mkdir(parents=True)
                    for r in range(2):
                        np.save(d / f"{split}_{cls}_rec{r}_chunk000.npy",
                                rng.standard_normal((128, 259, 3)).astype(np.float32))
            with mock.patch.object(train_cnn, "train_one_epoch",
                                   side_effect=AssertionError("trening nie powinien wystartować")) as m:
                with self.assertRaises(ValueError):
                    train_cnn.run_training(dataset_dir=root, output_dir=out, epochs=1, batch_size=4,
                                           device_name="cpu", use_smpc=True, balance_by_recording=False,
                                           target_val_fpr=0.09, min_bias_recordings=3)
                m.assert_not_called()


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
