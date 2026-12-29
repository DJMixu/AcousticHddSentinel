#!/usr/bin/env python3
"""scripts/evaluate_phone_holdout.py: ścieżka aplikacji na nagraniach z telefonu, wynik po dyskach, złe pliki w raporcie."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluate_phone_holdout as eph  # noqa: E402

SR = 22050


def clicks(rms, seconds=9, seed=0):
    """Kliki co 0.5 s w szumie, przeskalowane do zadanego RMS surowego nagrania."""
    rng = np.random.default_rng(seed)
    y = 0.02 * rng.standard_normal(seconds * SR)
    for a in range(2000, len(y) - 200, SR // 2):
        y[a:a + 60] += np.hanning(60)
    y -= y.mean()
    return (y / np.sqrt(np.mean(y ** 2)) * rms).astype(np.float32)


class TestPhoneHoldout(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)

    def add(self, cls, name, y, sr=SR, **meta):
        d = self.dir / cls
        d.mkdir(exist_ok=True)
        sf.write(str(d / f"{name}.wav"), y, sr, subtype="PCM_16")
        m = {"user_label": cls, "drive_id": name.split("_")[0], "source_pre_gain_not_applied": 4,
             "audio_source": "VOICE_RECOGNITION", "model_verdict": "normal"}
        m.update(meta)
        (d / f"{name}.json").write_text(json.dumps(m), encoding="utf-8")

    def run_eval(self, probs):
        return eph.evaluate(self.dir, lambda x: np.array(probs, np.float32), n_boot=50)

    def test_verdict_counts_drives_not_sessions(self):
        for i in range(3):
            self.add("clicking", f"a_{i}", clicks(0.01, seed=i))
        self.add("clicking", "b_0", clicks(0.0005))  # pod bramką ciszy: nie może być awarią mimo P(clicking) = 0.97
        r = self.run_eval([.01, .97, .01, .01])
        self.assertEqual(r["errors"], [])
        f = r["summary"]["fault"]
        self.assertEqual((f["drives"], f["sessions"]), (2, 4))
        self.assertAlmostEqual(f["fault"][0], 0.5)  # 1 z 2 dysków, a nie 3 z 4 sesji
        self.assertAlmostEqual(f["ambient"][0], 0.5)
        self.assertIsNone(r["summary"]["healthy"]["fault"])

    def test_healthy_verdict_and_level_statistics(self):
        self.add("normal", "c_0", clicks(0.01))
        r = self.run_eval([.01, .01, .97, .01])
        self.assertEqual(r["sessions"][0]["verdict"], "normal")
        g = r["summary"]["raw_rms_by_source"]["VOICE_RECOGNITION ×4"]
        self.assertAlmostEqual(g["median"], 0.01, delta=0.001)  # poziom przed wzmocnieniem
        self.assertEqual(g["gated"], 0.0)

    def test_bad_files_are_reported_not_skipped(self):
        self.add("normal", "ok_0", clicks(0.01))
        self.add("normal", "gain_0", clicks(0.01), source_pre_gain_not_applied=None)
        self.add("normal", "label_0", clicks(0.01), user_label="clicking")
        self.add("normal", "rate_0", clicks(0.01), sr=44100)
        self.add("normal", "short_0", clicks(0.01, seconds=2))
        r = self.run_eval([.01, .01, .97, .01])
        self.assertEqual(len(r["sessions"]), 1)
        self.assertEqual([e.split(":")[0] for e in r["errors"]],
                         [f"normal/{n}_0.wav" for n in ("gain", "label", "rate", "short")])

    def test_empty_holdout_exit_code(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(eph.main(["--holdout", str(self.dir)]), 2)

    def test_long_recording_split_into_sessions(self):
        self.assertEqual([len(s) for s in eph.sessions_of(np.zeros(20 * SR))], [9 * SR, 9 * SR])
        self.assertEqual(len(eph.sessions_of(np.zeros(3 * SR))), 1)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
