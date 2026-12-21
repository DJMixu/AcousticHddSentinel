#!/usr/bin/env python3
"""Table-driven tests of the shared session rules in ml/app_parity.py (session_verdict, early_stop_index,
early_stop_reason = port of MainViewModel.evaluateEarlyStop)."""
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.app_parity import (  # noqa: E402
    EARLY_STOP_FAULT_CONFIRMED, EARLY_STOP_HEALTHY_CONSENSUS, EARLY_STOP_HEALTHY_WITH_ROTATION, EARLY_STOP_NONE,
    early_stop_index, early_stop_reason, session_verdict,
)

F, H = 0.9, 0.1  # fault window / healthy window (P(normal) = 0.9)


class TestEarlyStopReason(unittest.TestCase):
    # (fault_count, is_fault, rotation, confidence, window_count, prev1, prev2, expected)
    CASES = [
        (2, True, False, 0.9, 2, True, False, EARLY_STOP_FAULT_CONFIRMED),
        (2, False, True, 0.95, 4, False, True, EARLY_STOP_FAULT_CONFIRMED),
        (1, True, True, 0.9, 1, False, False, EARLY_STOP_NONE),
        (1, False, True, 0.95, 2, True, False, EARLY_STOP_NONE),     # corrected rule: 1 fault blocks healthy stops
        (1, False, False, 0.95, 4, False, False, EARLY_STOP_NONE),   # fault 3 windows back still blocks consensus
        (0, False, True, 0.80, 1, False, False, EARLY_STOP_HEALTHY_WITH_ROTATION),
        (0, False, True, 0.7999, 1, False, False, EARLY_STOP_NONE),
        (0, False, False, 0.95, 1, False, False, EARLY_STOP_NONE),
        (0, False, False, 0.70, 3, False, False, EARLY_STOP_HEALTHY_CONSENSUS),
        (0, False, False, 0.6999, 3, False, False, EARLY_STOP_NONE),
        (0, False, False, 0.95, 2, False, False, EARLY_STOP_NONE),
    ]

    def test_table(self):
        for *args, expected in self.CASES:
            with self.subTest(args=args):
                self.assertEqual(early_stop_reason(*args), expected)


class TestEarlyStopIndex(unittest.TestCase):
    # (pfaults, has_rotation, expected index)
    CASES = [
        ([F, F, H, H, H], None, 1),
        ([H, H, H, F, F], None, 2),                         # consensus after 3 healthy windows
        ([H, F, H, H, H], None, None),                      # 1 fault -> healthy rules disabled
        ([F, H, H, H, F], None, 4),                         # fault confirmed in last window
        ([H, H, F, F, H], None, 3),
        ([H, F, F], [True, True, True], 0),                 # rotation + P(normal) >= 0.80 stops at window 0
        ([0.25, F, F], [True, False, False], 2),            # P(normal) 0.75 < 0.80: no rotation stop
        ([0.3, 0.3, 0.3, 0.3, 0.3], None, 2),               # P(normal) 0.70 boundary -> consensus
        ([0.31, 0.31, 0.31, 0.31, 0.31], None, None),
        ([], None, None),
        ([H, H, H, H, H, F, F], None, 2),                   # max 5 windows
    ]

    def test_table(self):
        for pf, rot, expected in self.CASES:
            with self.subTest(pf=pf, rot=rot):
                self.assertEqual(early_stop_index(pf, has_rotation=rot), expected)

    def test_explicit_normal_conf_overrides_default(self):
        self.assertIsNone(early_stop_index([H, H, H], normal_conf=[0.5, 0.5, 0.5]))
        self.assertEqual(early_stop_index([0.5, 0.5, 0.5], normal_conf=[0.9, 0.9, 0.9]), 2)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            early_stop_index([H, H], has_rotation=[True])


class TestSessionVerdict(unittest.TestCase):
    # (pfaults, kwargs, expected verdict)
    CASES = [
        ([F, F, H, H, H], {}, True),
        ([H, 0.70, H, H, 0.71], {}, True),                  # threshold inclusive
        ([0.6999, 0.6999, H, H, H], {}, False),
        ([F, H, H, H, H], {}, False),                       # 1 of 5
        ([F], {}, False),                                   # short tail: never 1-of-1
        ([F, F], {}, True),                                 # 2-window tail
        ([H, F], {}, False),
        ([H, H, H, F, F], {}, False),                       # app stopped healthy at window 2
        ([H, H, H, F, F], {"early_stop": False}, True),
        ([H, F, F], {"has_rotation": [True, False, False]}, False),  # rotation stop at window 0
        ([H, F, H, H, F], {}, True),                        # single fault blocks healthy stops (corrected rule)
        ([F, F, F, H, H], {"min_fault_windows": 3}, True),
        ([0.6, 0.6, H, H, H], {"threshold": 0.5}, True),
        ([0.0] * 5, {}, False),                             # gated / silent windows
    ]

    def test_table(self):
        for pf, kw, expected in self.CASES:
            with self.subTest(pf=pf, kw=kw):
                self.assertEqual(session_verdict(pf, **kw), expected)

    def test_accepts_numpy(self):
        import numpy as np
        self.assertTrue(session_verdict(np.array([F, F, H], dtype=np.float32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
