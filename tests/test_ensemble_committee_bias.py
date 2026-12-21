#!/usr/bin/env python3
"""
FusedEnsemblePyTorch: raw member logits (bias 0) and a single committee normal bias (TODO.md l.22).

The committee forward with committee_normal_bias=b must equal scripts/cv_analyze.probs_with_bias
applied to the members' raw logits, so a bias chosen cross-fit in CV transfers 1:1 to the model.
CPU only.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "ml", PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ml.model_cnn import AcousticHddSentinelCNN, FusedEnsemblePyTorch  # noqa: E402
from cv_analyze import NORMAL, probs_with_bias  # noqa: E402

torch.set_num_threads(2)


def _member(seed: int, bias: float) -> AcousticHddSentinelCNN:
    torch.manual_seed(seed)
    m = AcousticHddSentinelCNN(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
    protos = torch.nn.functional.normalize(torch.randn(3, 3, 128), dim=-1)
    m.set_fault_prototypes(protos, torch.full((3,), 0.05), gamma=12.0,
                           normal_class_index=NORMAL, normal_logit_bias=bias)
    return m.eval()


class TestCommitteeBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.members = [_member(1, 1.5), _member(2, -0.7), _member(3, 3.0)]
        torch.manual_seed(9)
        cls.x = torch.randn(3, 3, 128, 259)

    def test_raw_logits_drop_member_bias(self):
        ens = FusedEnsemblePyTorch(self.members)
        with torch.no_grad():
            raw = ens.member_raw_logits(self.x)
            for i, m in enumerate(self.members):
                saved = float(m.normal_logit_bias.item())
                m.normal_logit_bias.fill_(0.0)
                expected = m(self.x, return_logits=True)
                m.normal_logit_bias.fill_(saved)
                self.assertTrue(torch.allclose(raw[i], expected, atol=1e-5))
                # Non-vacuous: the member's own bias does change its logits.
                self.assertFalse(torch.allclose(raw[i], m(self.x, return_logits=True), atol=1e-3))
        self.assertEqual(tuple(raw.shape), (3, 3, 4))

    def test_committee_bias_matches_cv_analyze(self):
        b = 0.85
        ens = FusedEnsemblePyTorch(self.members, committee_normal_bias=b, normal_class_index=NORMAL)
        with torch.no_grad():
            got = ens(self.x).numpy()
            raw = [lg.numpy().astype(np.float64) for lg in ens.member_raw_logits(self.x)]
        np.testing.assert_allclose(got, probs_with_bias(raw, b), atol=1e-5)

    def test_default_keeps_member_biases(self):
        ens = FusedEnsemblePyTorch(self.members)
        with torch.no_grad():
            got = ens(self.x)
            expected = torch.stack([m(self.x) for m in self.members]).mean(dim=0)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

    def test_committee_bias_requires_normal_index(self):
        with self.assertRaisesRegex(ValueError, "normal_class_index"):
            FusedEnsemblePyTorch(self.members, committee_normal_bias=1.0)


if __name__ == "__main__":
    unittest.main()
