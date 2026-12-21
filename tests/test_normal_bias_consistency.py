"""
Spójność normal_logit_bias z use_open_set (TODO 2026-12-21, ml/model_cnn.py).
forward() stosuje bias tylko w gałęzi Open-Set; niezerowy bias przy wyłączonym Open-Set musi dawać ValueError
(forward w eval) lub błąd load_state_dict, a nie być po cichu ignorowany.
Uruchomienie: python tests/test_normal_bias_consistency.py
"""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_cnn import AcousticHddSentinelCNN, build_hdd_cnn_model  # noqa: E402


def _x(n: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, 128, 259, generator=g)


def _enable_open_set(model: AcousticHddSentinelCNN, bias: float) -> None:
    model.set_fault_prototypes(
        F.normalize(torch.randn(3, 128), dim=-1),
        torch.tensor([0.3, 0.3, 0.3]),
        gamma=12.0,
        fault_class_indices=[0, 1, 3],
        normal_class_index=2,
        normal_logit_bias=bias,
    )


class TestNormalBiasConsistency(unittest.TestCase):
    def test_default_model_runs(self):
        model = build_hdd_cnn_model(num_classes=4).eval()
        with torch.no_grad():
            out = model(_x())
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_bias_without_open_set_raises_in_eval(self):
        model = build_hdd_cnn_model(num_classes=4).eval()
        model.normal_logit_bias.fill_(1.5)
        with self.assertRaises(ValueError):
            with torch.no_grad():
                model(_x())
        with self.assertRaises(ValueError):
            model.check_normal_bias_consistency()

    def test_bias_without_open_set_ok_in_training(self):
        # W trybie train bias nie działa nigdy (również z Open-Set): brak błędu, trening nie jest blokowany.
        model = build_hdd_cnn_model(num_classes=4).train()
        model.normal_logit_bias.fill_(1.5)
        out = model(_x(), return_logits=True)
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_bias_applied_with_open_set(self):
        torch.manual_seed(1)
        model = build_hdd_cnn_model(num_classes=4).eval()
        _enable_open_set(model, 0.0)
        x = _x()
        with torch.no_grad():
            base = model(x, return_logits=True)
            model.normal_logit_bias.fill_(2.0)
            biased = model(x, return_logits=True)
        diff = biased - base
        self.assertTrue(torch.allclose(diff[:, 2], torch.full((2,), 2.0), atol=1e-5))
        self.assertTrue(torch.allclose(diff[:, [0, 1, 3]], torch.zeros(2, 3), atol=1e-5))

    def test_load_state_dict_rejects_inconsistent_checkpoint(self):
        src = build_hdd_cnn_model(num_classes=4)
        state = dict(src.state_dict())
        state["use_open_set"] = torch.tensor(False)
        state["normal_logit_bias"] = torch.tensor(2.0)
        dst = AcousticHddSentinelCNN(num_classes=4)
        with self.assertRaises(RuntimeError) as ctx:
            dst.load_state_dict(state, strict=True)
        self.assertIn("normal_logit_bias", str(ctx.exception))

    def test_load_state_dict_accepts_consistent_checkpoints(self):
        src = build_hdd_cnn_model(num_classes=4)
        _enable_open_set(src, 2.0)
        dst = AcousticHddSentinelCNN(num_classes=4)
        dst.load_state_dict(src.state_dict(), strict=True)
        self.assertAlmostEqual(float(dst.normal_logit_bias.item()), 2.0, places=6)
        # Open-Set wyłączony z zerowym biasem jest spójny.
        dst2 = AcousticHddSentinelCNN(num_classes=4)
        dst2.load_state_dict(build_hdd_cnn_model(num_classes=4).state_dict(), strict=True)

    def test_production_checkpoint_loads_and_is_consistent(self):
        ckpt_path = PROJECT_ROOT / "training_output" / "best_hdd_cnn_model.pt"
        if not ckpt_path.exists():
            self.skipTest("brak training_output/best_hdd_cnn_model.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        protos = state.get("smpc_prototypes")
        use_smpc = bool(ckpt.get("use_smpc", False))
        subcenters = int(protos.shape[1]) if protos is not None and protos.ndim == 3 else 3
        model = AcousticHddSentinelCNN(
            num_classes=int(ckpt.get("num_classes", 4)), use_smpc_head=use_smpc, smpc_subcenters=subcenters
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        model.check_normal_bias_consistency()
        with torch.no_grad():
            out = model(_x())
        self.assertTrue(torch.allclose(out.sum(dim=-1), torch.ones(2), atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
