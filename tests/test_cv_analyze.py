#!/usr/bin/env python3
"""Testy scripts/cv_analyze.py na sfabrykowanych danych: parowanie B−A w obrębie powtórzenia, wspólna siatka
biasu z wartościami ujemnymi, jawny fallback select_bias, gdy cel FPR jest nieosiągalny."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cv_analyze as cva  # noqa: E402

ARGS = SimpleNamespace(seed=0, bootstrap=200, target_fpr=0.05, min_normal_drives=1)


def scores(normal, fault):
    """{(is_fault, drive): score} z list wartości."""
    s = {(False, f"n{i}"): v for i, v in enumerate(normal)}
    s.update({(True, f"f{i}"): v for i, v in enumerate(fault)})
    return s


class TestPairing(unittest.TestCase):
    def test_pairs_within_same_repeat(self):
        # A: rep0 czułość 0.2, rep1 0.6, rep2 0.4 (średnia 0.4). B tylko rep0 = 0.3.
        # Parowanie w powtórzeniu: +0.1; stara metoda (vs średnia A) dawała -0.1.
        a = {0: scores([0.0, 0.0], [0.2, 0.2]), 1: scores([0.0, 0.0], [0.6, 0.6]),
             2: scores([0.0, 0.0], [0.4, 0.4])}
        b = {0: scores([0.1, 0.1], [0.3, 0.3])}
        d = cva.paired_diff_by_repeat(a, b, ARGS)
        self.assertEqual(d["n_pairs"], 1)
        self.assertEqual(d["repeats"], [0])
        self.assertAlmostEqual(d["sensitivity"][0], 0.1)
        self.assertAlmostEqual(d["fpr"][0], 0.1)
        self.assertIn("0", d["per_repeat"])

    def test_mean_over_common_repeats(self):
        a = {0: scores([0.0], [0.2]), 1: scores([0.0], [0.4]), 2: scores([0.0], [0.9])}
        b = {0: scores([0.0], [0.3]), 1: scores([0.0], [0.7])}
        d = cva.paired_diff_by_repeat(a, b, ARGS)
        self.assertEqual(d["n_pairs"], 2)
        self.assertAlmostEqual(d["sensitivity"][0], (0.1 + 0.3) / 2)

    def test_no_common_repeats(self):
        d = cva.paired_diff_by_repeat({0: scores([0.0], [0.2])}, {1: scores([0.0], [0.3])}, ARGS)
        self.assertEqual(d["n_pairs"], 0)
        self.assertTrue(np.isnan(d["sensitivity"][0]))


class TestBiasSelection(unittest.TestCase):
    def test_grid_shared_and_allows_negative(self):
        self.assertLess(cva.BIAS_GRID.min(), 0.0)
        self.assertAlmostEqual(float(np.diff(cva.BIAS_GRID).max()), cva.BIAS_STEP)
        self.assertAlmostEqual(float(np.diff(cva.BIAS_GRID).min()), cva.BIAS_STEP)
        src = Path(cva.__file__).read_text(encoding="utf-8")
        self.assertNotIn("BIAS_GRID[::", src)

    def test_first_ok_meets_target(self):
        grid = np.array([-0.5, 0.0, 0.5, 1.0])
        fprs = [0.5, 0.2, 0.04, 0.0]
        curves = {"f0": [scores([x] * 4, [0.5]) for x in fprs]}
        bi, met = cva.select_bias(grid, curves, ["f0"], 0.05, 1)
        self.assertTrue(met)
        self.assertEqual(bi, 2)

    def test_negative_bias_can_be_selected(self):
        grid = np.array([-0.5, 0.0, 0.5])
        curves = {"f0": [scores([0.0] * 4, [0.5])] * 3}
        bi, met = cva.select_bias(grid, curves, ["f0"], 0.05, 1)
        self.assertTrue(met)
        self.assertEqual(grid[bi], -0.5)

    def test_unreachable_target_flags_and_returns_best(self):
        grid = np.array([0.0, 1.0, 2.0, 3.0])
        fprs = [0.5, 0.2, 0.1, 0.15]  # nigdy <= 0.05; najniższy FPR przy 2.0, nie na końcu siatki
        curves = {"f0": [scores([x] * 4, [0.5]) for x in fprs]}
        bi, met = cva.select_bias(grid, curves, ["f0"], 0.05, 1)
        self.assertFalse(met)
        self.assertEqual(bi, 2)

    def test_too_few_normal_drives_raises(self):
        curves = {"f0": [scores([0.0], [0.5])]}
        with self.assertRaises(SystemExit):
            cva.select_bias(np.array([0.0]), curves, ["f0"], 0.05, 5)


class TestDriveScoresSessionRule(unittest.TestCase):
    """drive_scores używa ml.app_parity.session_verdict: >= 2 okna awaryjne wśród okien przed wczesnym
    zatrzymaniem, brak reguły 1 z 1 (w aplikacji dotyczy tylko ręcznie przerwanego skanu)."""

    @staticmethod
    def meta(cls, drive, n, gated=()):
        return [("f.wav", cls, drive, 0, w, n, int(w in gated)) for w in range(n)]

    def test_single_window_session_is_never_fault(self):
        sc = cva.drive_scores(self.meta("clicking", "d1", 1), [0.99])
        self.assertEqual(sc[(True, "d1")], 0.0)

    def test_two_fault_windows_is_fault_and_gated_window_counts_as_non_fault(self):
        sc = cva.drive_scores(self.meta("clicking", "d1", 3), [0.9, 0.9, 0.1])
        self.assertEqual(sc[(True, "d1")], 1.0)
        sc = cva.drive_scores(self.meta("clicking", "d1", 3, gated=(1,)), [0.9, 0.9, 0.1])
        self.assertEqual(sc[(True, "d1")], 0.0)

    def test_window_order_and_healthy_consensus_early_stop(self):
        # Okna 0-2 zdrowe (P(normal) >= 0.70) -> aplikacja kończy skan po oknie 2, okna 3-4 nie są oceniane.
        m = self.meta("normal", "n1", 5)
        sc = cva.drive_scores(list(reversed(m)), [0.9, 0.9, 0.1, 0.1, 0.1])  # CSV w odwrotnej kolejności
        self.assertEqual(sc[(False, "n1")], 0.0)



class TestGuardAblationCompare(unittest.TestCase):
    """scripts/compare_guard_ablation.py: różnica parowana z drive_scores; reguły strażnika do wyłączenia."""

    def test_paired_delta_from_drive_scores(self):
        import json
        import tempfile
        import compare_guard_ablation as cga

        def rep(scores, rules=()):
            return {"disabled_rules": list(rules), "drive_scores": {"A": {"cnn+dsp": {
                "0": [[f, d, s] for (f, d), s in scores.items()]}}}}

        base = {(False, f"n{i}"): 0.0 for i in range(20)}
        base.update({(True, f"f{i}"): 0.0 for i in range(20)})
        other = dict(base)
        other.update({(True, f"f{i}"): 1.0 for i in range(5)})
        with tempfile.TemporaryDirectory() as d:
            Path(d, "b.json").write_text(json.dumps(rep(base)))
            Path(d, "o.json").write_text(json.dumps(rep(other, ["fan"])))
            Path(d, "old.json").write_text(json.dumps({"combined": {}}))
            r = cga.compare(str(Path(d, "b.json")), str(Path(d, "o.json")), "A", "cnn+dsp", bootstrap=200)
            self.assertAlmostEqual(r["sensitivity"][0], 0.25)
            self.assertEqual(r["fpr"][0], 0.0)
            self.assertEqual(r["disabled_rules"], ["fan"])
            with self.assertRaises(ValueError):
                cga.compare(str(Path(d, "b.json")), str(Path(d, "old.json")), "A", "cnn+dsp")

    def test_unknown_guard_rule_rejected(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
        from dsp_adversarial_guard import DSPAdversarialGuard
        with self.assertRaises(ValueError):
            DSPAdversarialGuard(disabled_rules=["clipping"])
        g = DSPAdversarialGuard(disabled_rules=["no_impulse"])
        self.assertFalse(g.veto_clicking_without_impulse)


if __name__ == "__main__":
    unittest.main(verbosity=2)
