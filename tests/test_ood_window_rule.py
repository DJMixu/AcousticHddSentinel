"""Ambient/OOD window rule: guard flags count only when the veto moved mass to normal.

Mirror of android/.../ui/MainViewModelOodWindowTest.java (MainViewModel.isAmbientOodWindow).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ml.app_parity import ambient_ood_window  # noqa: E402

STALL_BEEP = [0.90, 0.03, 0.05, 0.02]


class TestOodWindowRule(unittest.TestCase):
    def test_coil_whine_flag_without_veto_is_not_ood(self):
        self.assertFalse(ambient_ood_window(True, False, STALL_BEEP, list(STALL_BEEP)))

    def test_flag_with_full_veto_is_ood(self):
        self.assertTrue(ambient_ood_window(True, False, STALL_BEEP, [0.0, 0.0, 1.0, 0.0]))

    def test_partial_veto_is_ood(self):
        self.assertTrue(ambient_ood_window(True, False, STALL_BEEP, [0.45, 0.03, 0.50, 0.02]))

    def test_mass_shift_without_flag_is_not_ood(self):
        self.assertFalse(ambient_ood_window(False, False, STALL_BEEP, [0.0, 0.0, 1.0, 0.0]))

    def test_tiny_drift_below_eps_is_not_ood(self):
        san = list(STALL_BEEP)
        san[2] += 5e-7
        self.assertFalse(ambient_ood_window(True, False, STALL_BEEP, san))

    def test_mass_moved_away_from_normal_is_not_ood(self):
        self.assertFalse(ambient_ood_window(True, False, [0.1, 0.1, 0.7, 0.1], [0.2, 0.1, 0.6, 0.1]))

    def test_silence_gate_always_ood(self):
        normal = [0.0, 0.0, 1.0, 0.0]
        self.assertTrue(ambient_ood_window(False, True, normal, list(normal)))
        self.assertTrue(ambient_ood_window(False, True, STALL_BEEP, normal))

    def test_none_or_short_is_not_ood(self):
        self.assertFalse(ambient_ood_window(True, False, None, STALL_BEEP))
        self.assertFalse(ambient_ood_window(True, False, STALL_BEEP, [1.0]))


if __name__ == "__main__":
    unittest.main()
