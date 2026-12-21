#!/usr/bin/env python3
"""
Mutation-gap tests (TODO.md line 73) for ml/model_cnn.py, ml/train_cnn.py (spherical_kmeans)
and ml/dataset_pytorch.py (calibrate_normal_logit_bias).

Each test targets a concrete mutant that the existing suites did not kill:
- channel-last input handled by reshape instead of permute,
- SMPC Option A ReduceMax replaced by mean / view transposed,
- OOD gate shift and smpc_scale application,
- spherical_kmeans returning its init or assigning by argmin,
- normal-bias calibration computing FPR on all windows or not returning the smallest bias.

CPU only: GPUs are hidden before torch is imported.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import math
import sys
import unittest
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "ml"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ml.model_cnn import AcousticHddSentinelCNN  # noqa: E402
from ml.dataset_pytorch import calibrate_normal_logit_bias  # noqa: E402
from ml.train_cnn import spherical_kmeans  # noqa: E402

LOG_EPS = math.log(1e-4)


def _explicit_max_cos(z: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
    """Reference: out[b, k] = max_m cos(z_b, protos[k, m]) via explicit loops."""
    B = z.shape[0]
    K, M, _ = protos.shape
    out = torch.empty(B, K, dtype=torch.float64)
    for b in range(B):
        for k in range(K):
            best = -float("inf")
            for m in range(M):
                c = F.cosine_similarity(z[b].double(), protos[k, m].double(), dim=0).item()
                best = max(best, c)
            out[b, k] = best
    return out


class TestChannelLastInput(unittest.TestCase):
    def test_channel_last_equals_channel_first(self):
        torch.manual_seed(0)
        for use_smpc in (False, True):
            with self.subTest(use_smpc=use_smpc):
                model = AcousticHddSentinelCNN(use_smpc_head=use_smpc).eval()
                dummy_cf = torch.randn(2, 3, 128, 259)
                dummy_cl = dummy_cf.permute(0, 2, 3, 1).contiguous()
                with torch.no_grad():
                    out_cf = model(dummy_cf, return_logits=True)
                    out_cl = model(dummy_cl, return_logits=True)
                    # Sanity: a reshape (not permute) of the same buffer must give different logits.
                    out_bad = model(dummy_cf.reshape(2, 128, 259, 3).permute(0, 3, 1, 2), return_logits=True)
                self.assertTrue(torch.allclose(out_cf, out_cl, atol=1e-5), (out_cf - out_cl).abs().max())
                self.assertFalse(torch.allclose(out_cf, out_bad, atol=1e-5))


class TestSmpcOptionA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = AcousticHddSentinelCNN(use_smpc_head=True, smpc_subcenters=3).eval()

    def test_class_similarities_match_explicit_loop(self):
        protos = torch.randn(4, 3, 128) * torch.rand(4, 3, 1) * 3.0  # non-unit norms
        with torch.no_grad():
            self.model.smpc_prototypes.copy_(protos)
        z = torch.randn(6, 128)
        got = self.model.compute_smpc_class_similarities(z).double()
        expected = _explicit_max_cos(z, protos)
        self.assertEqual(tuple(got.shape), (6, 4))
        self.assertTrue(torch.allclose(got, expected, atol=1e-5), (got - expected).abs().max())

    def test_class_similarities_max_not_mean(self):
        # z equals one sub-center exactly: max must be 1, the mean of orthogonal sub-centers would be 1/3.
        eye = torch.eye(128)
        protos = eye[:12].reshape(4, 3, 128).clone()
        with torch.no_grad():
            self.model.smpc_prototypes.copy_(protos)
        z = eye[4].unsqueeze(0)  # class 1, sub-center 1
        got = self.model.compute_smpc_class_similarities(z)
        self.assertTrue(torch.allclose(got, torch.tensor([[0.0, 1.0, 0.0, 0.0]]), atol=1e-6), got)

    def test_fault_cosine_similarities_3d_match_explicit_loop(self):
        fault = torch.randn(3, 2, 128) * 2.5
        self.model.set_fault_prototypes(fault, torch.full((3,), 0.4))
        z = torch.randn(5, 128)
        got = self.model.compute_smpc_cosine_similarities(z).double()
        expected = _explicit_max_cos(z, fault)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5), (got - expected).abs().max())

    def test_fault_cosine_similarities_2d_match_explicit_loop(self):
        fault = torch.randn(3, 128) * 4.0
        self.model.set_fault_prototypes(fault, torch.full((3,), 0.4))
        z = torch.randn(5, 128)
        got = self.model.compute_smpc_cosine_similarities(z).double()
        expected = _explicit_max_cos(z, fault.unsqueeze(1))
        self.assertTrue(torch.allclose(got, expected, atol=1e-5), (got - expected).abs().max())


class TestOodGateAndScale(unittest.TestCase):
    """forward() with a fixed feature vector z (backbone patched on the instance only)."""

    def _model_with_fixed_z(self, z: torch.Tensor, scale: float = 16.0) -> AcousticHddSentinelCNN:
        torch.manual_seed(2)
        model = AcousticHddSentinelCNN(use_smpc_head=True, smpc_subcenters=3, smpc_scale=scale).eval()
        model._encode_backbone = lambda x, apply_dropout=True: z  # instance attribute, production code untouched
        return model

    def test_closed_set_logits_equal_cos_times_scale(self):
        z = torch.randn(4, 128)
        scale = 7.5
        model = self._model_with_fixed_z(z, scale=scale)
        x = torch.zeros(4, 3, 128, 259)
        with torch.no_grad():
            logits = model(x, return_logits=True)
            cos = model(x, return_cosines=True)
        self.assertTrue(torch.allclose(cos, model.compute_smpc_class_similarities(z), atol=1e-6))
        self.assertTrue(torch.allclose(logits, cos * scale, atol=1e-5))

    def test_open_set_shift_unimodal(self):
        eye = torch.eye(128)
        # z_0 aligned with the beeping prototype, z_1 aligned with scratching.
        z = torch.stack([eye[0], eye[2]])
        model = self._model_with_fixed_z(z)
        x = torch.zeros(2, 3, 128, 259)
        with torch.no_grad():
            closed = model(x, return_logits=True)
        bias = 0.5
        model.set_fault_prototypes(eye[:3].clone(), torch.full((3,), 0.4), gamma=100.0, normal_logit_bias=bias)
        with torch.no_grad():
            opened = model(x, return_logits=True)
        shift = opened - closed
        # columns: beeping(0), clicking(1), normal(2), scratching(3); fault prototypes rows map to [0, 1, 3]
        expected = torch.tensor([
            [0.0, LOG_EPS, bias, LOG_EPS],
            [LOG_EPS, LOG_EPS, bias, 0.0],
        ])
        self.assertTrue(torch.allclose(shift, expected, atol=1e-3), shift)

    def test_open_set_shift_reuses_smpc_cosines(self):
        eye = torch.eye(128)
        z = torch.stack([eye[0] + 0.0 * eye[1], eye[7]])
        model = self._model_with_fixed_z(z)
        protos = eye[:12].reshape(4, 3, 128).clone()  # class k, sub m -> e_{3k+m}
        with torch.no_grad():
            model.smpc_prototypes.copy_(protos)
        x = torch.zeros(2, 3, 128, 259)
        with torch.no_grad():
            closed = model(x, return_logits=True)
        model.set_fault_prototypes(protos[[0, 1, 3]].clone(), torch.full((3,), 0.4), gamma=100.0)
        with torch.no_grad():
            opened = model(x, return_logits=True)
        shift = opened - closed
        # z_0 = e0 (beeping sub 0); z_1 = e7 (normal class 2, sub 1) -> all fault gates closed.
        expected = torch.tensor([
            [0.0, LOG_EPS, 0.0, LOG_EPS],
            [LOG_EPS, LOG_EPS, 0.0, LOG_EPS],
        ])
        self.assertTrue(torch.allclose(shift, expected, atol=1e-3), shift)
        self.assertTrue(torch.allclose(closed, model.compute_smpc_class_similarities(z) * model.smpc_scale, atol=1e-5))


class TestSphericalKmeans(unittest.TestCase):
    def test_recovers_two_separated_clusters(self):
        d = 64
        eye = torch.eye(d)
        c1, c2 = eye[0], eye[1]
        for seed in range(5):
            with self.subTest(seed=seed):
                torch.manual_seed(100 + seed)
                noise_sigma = 1.0 / math.sqrt(d)  # per-point noise norm ~1 -> single point cos ~0.7
                a = c1 + noise_sigma * torch.randn(150, d)
                b = c2 + noise_sigma * torch.randn(150, d)
                feats = torch.cat([a, b])[torch.randperm(300)]
                # Sanity: no single data point is already a good center, so returning init cannot pass.
                fn = F.normalize(feats, dim=-1)
                self.assertLess(float(torch.max(fn @ torch.stack([c1, c2]).t())), 0.9)
                cents = spherical_kmeans(feats, k=2)
                self.assertEqual(tuple(cents.shape), (2, d))
                sims = F.normalize(cents, dim=-1) @ torch.stack([c1, c2]).t()  # (2 centroids, 2 centers)
                best_per_center = sims.max(dim=0).values
                self.assertTrue(bool((best_per_center > 0.9).all()), sims)
                # The two centroids must cover different centers.
                self.assertNotEqual(int(sims[0].argmax()), int(sims[1].argmax()))

    def test_recovers_three_clusters(self):
        # With k=2 an argmin mutant only swaps labels (equivalent output); with k=3 it fails on
        # seeds 200 and 206 (checked 2026-12-21), so this deterministic seed sweep kills it.
        d = 64
        centers = torch.eye(d)[:3]
        for seed in range(200, 210):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                feats = torch.cat([c + torch.randn(150, d) / math.sqrt(d) for c in centers])
                feats = feats[torch.randperm(450)]
                cents = spherical_kmeans(feats, k=3)
                sims = F.normalize(cents, dim=-1) @ centers.t()
                self.assertTrue(bool((sims.max(dim=0).values > 0.9).all()), sims)


class _LogitsPassthrough(nn.Module):
    """Stub model: the 'input' batch already holds the logits."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.register_buffer("use_open_set", torch.tensor(True))
        self.register_buffer("normal_logit_bias", torch.tensor(0.0))

    def forward(self, x, return_logits=False):
        return x


class TestCalibrateNormalLogitBias(unittest.TestCase):
    THR = 0.70

    def _data(self):
        # normal window i: fault logits all t_i, normal logit 0. Flagged iff b <= t_i + ln(9/7).
        normal_t = [0.5 * i for i in range(10)]
        rows, ys = [], []
        for t in normal_t:
            rows.append([t, t, 0.0, t])
            ys.append(2)
        # fault windows: always flagged; if FPR were computed on all windows the target could not be met early.
        for _ in range(10):
            rows.append([20.0, 20.0, 0.0, 20.0])
            ys.append(1)
        x = torch.tensor(rows, dtype=torch.float32)
        y = torch.tensor(ys, dtype=torch.long)
        loader = [(x[:7], y[:7]), (x[7:], y[7:])]
        return normal_t, loader

    @staticmethod
    def _fpr(normal_t, b, thr):
        flagged = 0
        for t in normal_t:
            p_norm = 1.0 / (1.0 + 3.0 * math.exp(t - b))
            flagged += (1.0 - p_norm) >= thr
        return flagged / len(normal_t)

    def test_smallest_bias_meeting_target_on_normal_windows(self):
        normal_t, loader = self._data()
        grid = [round(-4.0 + 0.1 * i, 4) for i in range(121)]
        for target in (0.0, 0.2, 0.5):
            with self.subTest(target=target):
                model = _LogitsPassthrough()
                expected = next(b for b in grid if self._fpr(normal_t, b, self.THR) <= target + 1e-9)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = calibrate_normal_logit_bias(
                        model, loader, normal_idx=2, fault_prob_threshold=self.THR,
                        target_val_fpr=target, max_bias=8.0, step=0.1, min_bias=-4.0, device="cpu",
                    )
                self.assertTrue(res["target_met"])
                self.assertAlmostEqual(res["normal_logit_bias"], expected, places=6)
                self.assertAlmostEqual(res["val_fpr"], self._fpr(normal_t, expected, self.THR), places=9)
                self.assertAlmostEqual(float(model.normal_logit_bias), expected, places=5)
                # one grid step lower must violate the target (smallest bias)
                self.assertGreater(self._fpr(normal_t, round(expected - 0.1, 4), self.THR), target)
                self.assertEqual(res["val_recall"], 1.0)

    def test_hand_computed_value(self):
        # target 0.2 -> at most 2 of 10 flagged -> b > 3.5 + ln(9/7) = 3.7513 -> 3.8
        _, loader = self._data()
        model = _LogitsPassthrough()
        res = calibrate_normal_logit_bias(
            model, loader, normal_idx=2, fault_prob_threshold=self.THR,
            target_val_fpr=0.2, max_bias=8.0, step=0.1, min_bias=-4.0, device="cpu",
        )
        self.assertAlmostEqual(res["normal_logit_bias"], 3.8, places=6)
        self.assertAlmostEqual(res["val_fpr"], 0.2, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
