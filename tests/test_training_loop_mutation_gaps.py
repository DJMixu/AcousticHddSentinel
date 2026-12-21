#!/usr/bin/env python3
"""
Mutation gaps (TODO.md l.73, open part): SMPC training loop and open-set calibration.

- train_one_epoch must add ortho_lambda * ortho + inter_lambda * inter to the margin loss
  (mutants: penalties dropped, lambdas swapped) and feed cosines, not scaled logits, to ArcFace.
- calibrate_open_set_prototypes must not call SpecAugment on the training set
  (the result field "train_augment": False is a constant and proves nothing).

CPU only: GPUs are hidden before torch is imported.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "ml"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ml.train_cnn as train_cnn  # noqa: E402
from ml.dataset_pytorch import HddNpyDataset, calibrate_open_set_prototypes  # noqa: E402
from ml.model_cnn import AcousticHddSentinelCNN  # noqa: E402
from ml.train_cnn import SubCenterArcMarginLoss  # noqa: E402

torch.set_num_threads(2)
CLASSES = ["beeping", "clicking", "normal", "scratching"]


class _RecordingArcFace(SubCenterArcMarginLoss):
    """Stub margin loss: constant 1.0 (keeps the graph), records its input."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, cos_sims, targets):  # noqa: D401
        self.inputs.append(cos_sims.detach().clone())
        return cos_sims.sum() * 0.0 + 1.0


class TestSmpcTrainingLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = AcousticHddSentinelCNN(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
        x = torch.randn(2, 3, 128, 259)
        y = torch.tensor([0, 2])
        self.loader = [(x, y)]
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.0)

    def _run(self, ortho_lambda, inter_lambda):
        crit = _RecordingArcFace()

        def ortho(protos, threshold):
            return protos.sum() * 0.0 + 3.0

        def inter(protos, threshold):
            return protos.sum() * 0.0 + 5.0

        with mock.patch.object(train_cnn, "compute_orthogonality_loss", side_effect=ortho), \
                mock.patch.object(train_cnn, "compute_inter_class_separation_loss", side_effect=inter):
            loss, _ = train_cnn.train_one_epoch(
                self.model, self.loader, crit, self.optimizer, torch.device("cpu"),
                ortho_lambda=ortho_lambda, inter_lambda=inter_lambda,
            )
        return loss, crit

    def test_loss_includes_weighted_penalties(self):
        loss, _ = self._run(ortho_lambda=0.1, inter_lambda=2.0)
        self.assertAlmostEqual(loss, 1.0 + 0.1 * 3.0 + 2.0 * 5.0, places=5)

    def test_lambdas_not_swapped(self):
        loss, _ = self._run(ortho_lambda=1.0, inter_lambda=0.0)
        self.assertAlmostEqual(loss, 1.0 + 3.0, places=5)

    def test_arcface_receives_cosines_not_logits(self):
        _, crit = self._run(ortho_lambda=0.1, inter_lambda=2.0)
        self.assertEqual(len(crit.inputs), 1)
        cos = crit.inputs[0]
        self.assertEqual(tuple(cos.shape), (2, 4))
        # Scaled logits (cos * smpc_scale = 12) would leave [-1, 1].
        self.assertLessEqual(float(cos.abs().max()), 1.0 + 1e-5)
        self.assertGreater(float(cos.abs().max()), 0.0)


class TestCalibrationWithoutSpecAugment(unittest.TestCase):
    def test_spec_augment_never_called_and_flag_restored(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            files, labels = [], []
            for ci, _ in enumerate(CLASSES):
                for k in range(3):
                    p = Path(tmp) / f"c{ci}_rec{k}.npy"
                    np.save(p, rng.standard_normal((128, 259, 3)).astype(np.float32))
                    files.append(p)
                    labels.append(ci)
            train_ds = HddNpyDataset(files, labels, is_training=True, augment=True, preload=True)
            val_ds = HddNpyDataset(files, labels, is_training=False, augment=False, preload=True)
            self.assertTrue(train_ds.augment)

            torch.manual_seed(0)
            model = AcousticHddSentinelCNN(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
            calls = []
            original = train_ds.spec_augment.__call__

            def spy(tensor):
                calls.append(1)
                return original(tensor)

            with mock.patch.object(type(train_ds.spec_augment), "__call__", side_effect=lambda t: spy(t)):
                calibrate_open_set_prototypes(
                    model=model, classes=CLASSES, batch_size=4, num_workers=0, device="cpu",
                    use_smpc=True, smpc_subcenters=3, spherical_kmeans_fn=train_cnn.spherical_kmeans,
                    train_ds=train_ds, val_ds=val_ds, target_val_fpr=None,
                )
                self.assertEqual(calls, [], "SpecAugment called during open-set calibration")
                # Sanity: the spy is live (dataset with augment would call it).
                _ = train_ds[0]
                self.assertEqual(len(calls), 1)
            self.assertTrue(train_ds.augment, "augment flag not restored after calibration")


if __name__ == "__main__":
    unittest.main()
