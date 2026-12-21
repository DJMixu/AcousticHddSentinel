#!/usr/bin/env python3
"""TODO 2026-12-21 (Proweniencja): test_window_logits.csv musi zawierać logity przy normal_logit_bias = 0.

Mutant "zapis logitów z biasem zamiast z biasem 0" przeżywał. Test buduje mały model SMPC z Open-Set
i niezerowym biasem, wywołuje save_window_logits_without_bias na kilku tensorach (128, 259, 3) i porównuje
CSV z logitami policzonymi przy biasie 0. Sprawdza też, że bias i flaga augmentacji zostają przywrócone.
"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_var] = ""

import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from dataset_pytorch import HddNpyDataset  # noqa: E402
from model_cnn import AcousticHddSentinelCNN  # noqa: E402
from train_cnn import save_window_logits_without_bias  # noqa: E402

CLASSES = ["beeping", "clicking", "normal", "scratching"]
NORMAL_IDX = CLASSES.index("normal")
BIAS = 1.75


def build_model() -> AcousticHddSentinelCNN:
    torch.manual_seed(0)
    model = AcousticHddSentinelCNN(num_classes=len(CLASSES), use_smpc_head=True, smpc_subcenters=2)
    model.eval()
    m, dim = model.smpc_prototypes.shape[1:]
    g = torch.Generator().manual_seed(1)
    protos = torch.randn(3, m, dim, generator=g)
    model.set_fault_prototypes(protos, torch.full((3,), 0.3), gamma=12.0,
                               fault_class_indices=[0, 1, 3], normal_class_index=NORMAL_IDX,
                               normal_logit_bias=BIAS)
    return model


class TestLogitsCsvBiasZero(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.paths, self.labels = [], []
        for i in range(5):
            p = root / f"rec{i}_chunk000.npy"
            np.save(p, rng.standard_normal((128, 259, 3)).astype(np.float32))
            self.paths.append(p)
            self.labels.append(i % len(CLASSES))
        self.dataset = HddNpyDataset(self.paths, self.labels, is_training=True, augment=True)
        self.x = torch.from_numpy(np.stack([np.load(p) for p in self.paths]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_csv_contains_logits_at_bias_zero(self):
        model = build_model()
        self.assertTrue(bool(model.use_open_set.item()))
        self.assertAlmostEqual(float(model.normal_logit_bias.item()), BIAS, places=6)

        with torch.no_grad():
            biased = model(self.x, return_logits=True).numpy()
            model.normal_logit_bias.fill_(0.0)
            expected = model(self.x, return_logits=True).numpy()
            model.normal_logit_bias.fill_(BIAS)
        # Bias musi realnie zmieniać logit 'normal', inaczej test byłby pusty.
        self.assertFalse(np.allclose(biased[:, NORMAL_IDX], expected[:, NORMAL_IDX], atol=1e-3),
                         "normal_logit_bias nie zmienia logitów: test nie rozróżnia mutanta")

        out_csv = Path(self.tmp.name) / "test_window_logits.csv"
        n = save_window_logits_without_bias(model, self.dataset, CLASSES, out_csv, batch_size=2,
                                            device=torch.device("cpu"))
        self.assertEqual(n, len(self.paths))

        with open(out_csv, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0], ["file", "label"] + [f"logit_{c}" for c in CLASSES])
        body = rows[1:]
        self.assertEqual([r[0] for r in body], [p.name for p in self.paths])
        self.assertEqual([r[1] for r in body], [CLASSES[l] for l in self.labels])
        got = np.array([[float(v) for v in r[2:]] for r in body])
        np.testing.assert_allclose(got, expected, atol=1e-4)
        self.assertFalse(np.allclose(got[:, NORMAL_IDX], biased[:, NORMAL_IDX], atol=1e-3))

        # Stan modelu i datasetu przywrócony.
        self.assertAlmostEqual(float(model.normal_logit_bias.item()), BIAS, places=6)
        self.assertTrue(self.dataset.augment)


if __name__ == "__main__":
    unittest.main()
