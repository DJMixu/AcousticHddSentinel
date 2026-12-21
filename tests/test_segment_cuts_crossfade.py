"""Testy crossfade'u w apply_segment_cuts (ml/prepare_audio_dataset.py): sklejenie bez skoku próbki."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT))

from prepare_audio_dataset import apply_segment_cuts  # noqa: E402

SR = 22050


def _max_jump(x: np.ndarray) -> float:
    return float(np.max(np.abs(np.diff(x.astype(np.float64)))))


class SegmentCutsCrossfadeTest(unittest.TestCase):
    def _dc_signal(self):
        # 1 s DC +0.5, 1 s cisza (do wycięcia), 1 s DC -0.5
        y = np.concatenate([np.full(SR, 0.5), np.zeros(SR), np.full(SR, -0.5)]).astype(np.float32)
        return y, [(1.0, 2.0)]

    def test_dc_splice_smaller_jump_than_hard_cut(self):
        y, cuts = self._dc_signal()
        hard = apply_segment_cuts(y, cuts, sr=SR, crossfade_ms=0.0)
        soft = apply_segment_cuts(y, cuts, sr=SR, crossfade_ms=15.0)
        self.assertAlmostEqual(_max_jump(hard), 1.0, places=5)
        self.assertLess(_max_jump(soft), 0.01)
        self.assertLess(_max_jump(soft), _max_jump(hard))

    def test_sine_splice_phase_jump_removed(self):
        t = np.arange(3 * SR) / SR
        y = np.sin(2 * np.pi * 100.0 * t).astype(np.float32)
        # wycięcie zaczynające się w szczycie, kończące w zerze -> skok ~1.0 przy twardym cięciu
        start = 0.0025  # 1/4 okresu 100 Hz: sin = 1
        cuts = [(1.0 + start, 2.0)]
        hard = apply_segment_cuts(y, cuts, sr=SR, crossfade_ms=0.0)
        soft = apply_segment_cuts(y, cuts, sr=SR)
        natural = _max_jump(y)
        self.assertGreater(_max_jump(hard), 5 * natural)
        self.assertLess(_max_jump(soft), _max_jump(hard))
        self.assertLess(_max_jump(soft), 2.5 * natural)

    def test_length_and_dtype(self):
        y, cuts = self._dc_signal()
        fade = int(round(0.015 * SR))
        for dtype in (np.float32, np.float64):
            out = apply_segment_cuts(y.astype(dtype), cuts, sr=SR)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(len(out), 2 * SR - fade)
        # dwa sklejenia
        y3 = np.random.default_rng(0).standard_normal(5 * SR).astype(np.float32)
        out3 = apply_segment_cuts(y3, [(1.0, 2.0), (3.0, 4.0)], sr=SR, crossfade_ms=20.0)
        self.assertEqual(len(out3), 3 * SR - 2 * int(round(0.020 * SR)))

    def test_no_cuts_returns_identical(self):
        y = np.random.default_rng(1).standard_normal(SR).astype(np.float32)
        out = apply_segment_cuts(y, [], sr=SR)
        np.testing.assert_array_equal(out, y)
        self.assertEqual(out.dtype, y.dtype)
        out2 = apply_segment_cuts(y, [(5.0, 6.0)], sr=SR)  # poza sygnałem
        np.testing.assert_array_equal(out2, y)

    def test_cut_at_start_and_end_no_fade(self):
        y = np.random.default_rng(2).standard_normal(3 * SR).astype(np.float32)
        out = apply_segment_cuts(y, [(0.0, 1.0)], sr=SR)
        np.testing.assert_array_equal(out, y[SR:])
        out = apply_segment_cuts(y, [(2.0, 3.5)], sr=SR)
        np.testing.assert_array_equal(out, y[: 2 * SR])
        out = apply_segment_cuts(y, [(0.0, 1.0), (2.0, 3.0)], sr=SR)
        np.testing.assert_array_equal(out, y[SR : 2 * SR])
        out = apply_segment_cuts(y, [(0.0, 3.0)], sr=SR)
        self.assertEqual(len(out), 0)
        self.assertEqual(out.dtype, y.dtype)

    def test_short_segment_shrinks_fade(self):
        # zachowany środkowy kawałek 50 próbek (< 15 ms = 331 próbek)
        y = np.ones(3 * SR, dtype=np.float32)
        a = SR + 50
        cuts = [(1.0 - 0.5, 1.0), (a / SR, 2.5)]
        out = apply_segment_cuts(y, cuts, sr=SR)
        kept = int(0.5 * SR) + 50 + int(0.5 * SR)
        fade = int(round(0.015 * SR))
        self.assertEqual(len(out), kept - 50 - fade)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(np.max(np.abs(out))), np.sqrt(2) + 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
