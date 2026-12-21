"""
Testy TODO 14 (ujemny normal_logit_bias, jawna flaga przy niespełnionym celu FPR)
i TODO 26 (brakująca podgrupa w normal_composition nie jest po cichu zerowana).
"""
import sys
import unittest
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from ml.dataset_pytorch import calibrate_normal_logit_bias, compute_recording_shares  # noqa: E402


class FixedLogits(torch.nn.Module):
    """Model zwracający logity podane w wejściu (x ma kształt (B, 4)); bias dodawany do logitu 'normal'."""

    def __init__(self):
        super().__init__()
        self.register_buffer("normal_logit_bias", torch.zeros(1))
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, return_logits=True):
        out = x.clone()
        out[:, 2] = out[:, 2] + self.normal_logit_bias
        return out


def _loader(logits, labels):
    return DataLoader(TensorDataset(torch.tensor(logits, dtype=torch.float32), torch.tensor(labels)), batch_size=4)


class TestNormalLogitBias(unittest.TestCase):
    def test_negative_bias_chosen_when_model_already_meets_target(self):
        # Okna 'normal' mają silny logit normal: cel FPR spełniony nawet przy ujemnym biasie.
        logits = [[0, 0, 6, 0]] * 4 + [[3, 0, 0, 0]] * 4
        labels = [2] * 4 + [0] * 4
        model = FixedLogits()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = calibrate_normal_logit_bias(model, _loader(logits, labels), normal_idx=2,
                                                target_val_fpr=0.0, device="cpu")
        self.assertLess(stats["normal_logit_bias"], 0.0)
        self.assertAlmostEqual(stats["normal_logit_bias"], -4.0, places=6)
        self.assertTrue(stats["target_met"])
        self.assertEqual(stats["val_fpr"], 0.0)
        self.assertAlmostEqual(float(model.normal_logit_bias.item()), stats["normal_logit_bias"], places=5)
        self.assertFalse(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_smallest_satisfying_bias_inside_grid(self):
        # Normal: logit fault 0 vs normal 0 -> P(fault)=0.75 przy biasie 0; potrzeba dodatniego biasu.
        logits = [[0, 0, 0, 0]] * 4 + [[5, 0, 0, 0]] * 4
        labels = [2] * 4 + [0] * 4
        stats = calibrate_normal_logit_bias(FixedLogits(), _loader(logits, labels), normal_idx=2,
                                            target_val_fpr=0.0, device="cpu")
        self.assertTrue(stats["target_met"])
        self.assertGreater(stats["normal_logit_bias"], 0.0)
        self.assertFalse(stats["at_grid_edge"])

    def test_unmet_target_is_flagged_and_warned(self):
        # Normal z ogromnym logitem fault: żaden bias w [-1, 1] nie zbija FPR.
        logits = [[50, 0, 0, 0]] * 4 + [[50, 0, 0, 0]] * 4
        labels = [2] * 4 + [0] * 4
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = calibrate_normal_logit_bias(FixedLogits(), _loader(logits, labels), normal_idx=2,
                                                target_val_fpr=0.0, min_bias=-1.0, max_bias=1.0,
                                                step=0.5, device="cpu")
        self.assertFalse(stats["target_met"])
        self.assertEqual(stats["val_fpr"], 1.0)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) and "target_met=False" in str(w.message)
                            for w in caught))

    def test_bad_grid_rejected(self):
        loader = _loader([[0, 0, 0, 0]], [2])
        with self.assertRaises(ValueError):
            calibrate_normal_logit_bias(FixedLogits(), loader, min_bias=2.0, max_bias=1.0, device="cpu")
        with self.assertRaises(ValueError):
            calibrate_normal_logit_bias(FixedLogits(), loader, step=0.0, device="cpu")


class TestNormalComposition(unittest.TestCase):
    def test_missing_subgroup_raises_with_name(self):
        with self.assertRaises(ValueError) as ctx:
            compute_recording_shares({"real_a": 1.0, "synth_b": 1.0}, is_normal=True,
                                     normal_composition={"real": 0.65, "oe": 0.35})
        self.assertIn("synth", str(ctx.exception))

    def test_explicit_zero_share_warns_and_zeroes(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            shares = compute_recording_shares({"real_a": 1.0, "synth_b": 1.0}, is_normal=True,
                                              normal_composition={"real": 1.0, "synth": 0.0})
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) and "synth" in str(w.message) for w in caught))
        self.assertEqual(shares["synth_b"], 0.0)
        self.assertAlmostEqual(shares["real_a"], 1.0, places=9)

    def test_absent_recording_group_in_composition_is_fine(self):
        # Podgrupa z kompozycji bez nagrań (synth) nie jest błędem: renormalizacja jak dotąd.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            shares = compute_recording_shares({"real_a": 1.0, "oe_b": 1.0}, is_normal=True,
                                              normal_composition={"real": 0.65, "oe": 0.18, "synth": 0.17})
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        self.assertFalse(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_fault_class_ignores_composition(self):
        shares = compute_recording_shares({"synth_a": 1.0, "b": 1.0}, is_normal=False, normal_composition={"real": 1.0})
        self.assertAlmostEqual(shares["synth_a"], 0.5, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
