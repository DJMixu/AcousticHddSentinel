#!/usr/bin/env python3
"""Audyt M2/H1: proweniencja checkpointu, odmowa nadpisania, bramka kalibracji biasu, logity bez biasu."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from train_cnn import run_training  # noqa: E402

CLASSES = ["beeping", "clicking", "normal", "scratching"]


def make_dataset(root: Path, recs_per_class: int = 2, windows: int = 2) -> None:
    rng = np.random.default_rng(0)
    for split in ("train", "validate", "test"):
        for cls in CLASSES:
            d = root / split / cls
            d.mkdir(parents=True)
            for r in range(recs_per_class):
                for w in range(windows):
                    x = rng.standard_normal((128, 259, 3)).astype(np.float32)
                    np.save(d / f"{split}_{cls}_rec{r}_chunk{w:03d}.npy", x)


def train(root, out, **kw):
    args = dict(dataset_dir=root, output_dir=out, epochs=1, batch_size=4, min_epochs=0, patience=1,
                device_name="cpu", use_smpc=True, balance_by_recording=False, seed=1,
                hparams={"lr": 1e-3, "recipe": "test"})
    args.update(kw)
    run_training(**args)


class TestProvenance(unittest.TestCase):
    def test_hparams_overwrite_bias_gate_and_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "ds", Path(tmp) / "out"
            make_dataset(root)
            train(root, out, target_val_fpr=0.09, save_test_logits=True)
            ckpt = torch.load(out / "best_hdd_cnn_model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["hparams"], {"lr": 1e-3, "recipe": "test"})
            self.assertIn("val_macro_f1_insample", ckpt)
            self.assertNotIn("val_macro_f1_post_ood", ckpt)
            self.assertFalse((out / "best_hdd_cnn_model.tmp.pt").exists())

            with open(out / "test_window_logits.csv", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 4 * 2 * 2)
            self.assertEqual(set(rows[0]), {"file", "label"} | {f"logit_{c}" for c in CLASSES})

            before = (out / "best_hdd_cnn_model.pt").read_bytes()
            with self.assertRaises(FileExistsError):
                train(root, out)
            self.assertEqual(before, (out / "best_hdd_cnn_model.pt").read_bytes())

    def test_bias_calibration_requires_enough_normal_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "ds", Path(tmp) / "out"
            make_dataset(root)
            with self.assertRaises(ValueError):
                train(root, out, target_val_fpr=0.09, min_bias_recordings=3)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
