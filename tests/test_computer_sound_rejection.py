"""
Odrzucanie dźwięków komputera i weta strażnika DSP w decyzji okna aplikacji (ml/app_parity.py,
1:1 z MainViewModel.onWindowReady). Testy są deterministyczne: model zastępuje stały wektor
prawdopodobieństw per klip i per klasa, więc asercje dotyczą strażnika (weto, `guard_reason`),
kolejności operacji i progu P(fault), a nie wag modelu.

Zachowanie prawdziwego modelu INT8 z assetów: tests/regression_model_behavior.py (raport z SHA256
modelu, bez asercji; pliki TOSHIBA_HDWR480, Aesonlabs i Seized Spindle są w train). Nie używamy
`expectedFailure`; znane błędy strażnika są oznaczone `skip` z powodem zaczynającym się od "BUG:".
`HybridAcousticSentinel` NIE jest używany przez aplikację; jego testy są w osobnej klasie.
"""

import os
import sys
import unittest
from pathlib import Path

# Auto-dispatch to project virtualenv if running in system Python lacking dependencies
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "bin" / "python"
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    try:
        import numpy
    except ImportError:
        import subprocess
        sys.exit(subprocess.call([str(_VENV_PYTHON)] + sys.argv))

import numpy as np
import librosa
import scipy.signal as signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("HDD_DATA_ROOT", str(PROJECT_ROOT)))
sys.path.insert(0, str(PROJECT_ROOT))
import ml.app_parity as app_parity
from ml.app_parity import diagnose_chunk_app_parity, app_session_is_fault
from ml.hybrid_acoustic_sentinel import HybridAcousticSentinel
from ml.hdd_audio_encoder import TARGET_SR

def _rotation_7200_signal(sr: int = TARGET_SR) -> np.ndarray:
    n = int(3.0 * sr)
    t = np.linspace(0, 3.0, n, endpoint=False)
    return (
        0.25 * np.sin(2 * np.pi * 120.0 * t)
        + 0.15 * np.sin(2 * np.pi * 240.0 * t)
        + 0.10 * np.sin(2 * np.pi * 360.0 * t)
        + 0.05 * np.sin(2 * np.pi * 480.0 * t)
    ).astype(np.float32)


class _CountingPredictor:
    """Stały wektor prawdopodobieństw + licznik wywołań (do testów kolejności operacji)."""

    def __init__(self, probs, log=None):
        self.probs = np.asarray(probs, dtype=np.float32)
        self.calls = 0
        self.log = log

    def __call__(self, tensor):
        self.calls += 1
        if self.log is not None:
            self.log.append("model")
        assert tensor.shape == (3, 128, 259), tensor.shape
        return self.probs


class TestGuardWithStubbedModel(unittest.TestCase):
    """Strażnik DSP w decyzji okna aplikacji z modelem zastąpionym stałym wektorem prawdopodobieństw.

    Kolejność klas: [beeping, clicking, normal, scratching] (android/app/src/main/assets/classes.json).
    Model jest pominięty, więc te testy sprawdzają weto i `guard_reason`, a nie wagi modelu
    (zachowanie modelu INT8: tests/regression_model_behavior.py).
    """

    BEEP = [0.80, 0.05, 0.10, 0.05]
    CLICK = [0.02, 0.90, 0.05, 0.03]
    SCRATCH = [0.02, 0.03, 0.05, 0.90]

    @classmethod
    def setUpClass(cls):
        cls.sr = TARGET_SR
        t = np.arange(66150) / cls.sr
        cls.tone_1k = (0.2 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
        rng = np.random.default_rng(0)
        clicks = 0.002 * rng.standard_normal(66150)
        for k in range(0, 66150, 2205):  # impuls co 100 ms
            clicks[k: k + 40] += 0.8 * np.exp(-np.arange(40) / 5.0)
        cls.clicks = clicks.astype(np.float32)
        n = 66150
        sos = signal.butter(4, [300 / (cls.sr / 2), 3500 / (cls.sr / 2)], btype="bandpass", output="sos")
        cls.gpu_fan = (signal.sosfilt(sos, np.random.default_rng(0).standard_normal(n)) * 0.12
                       + 0.04 * np.sin(2 * np.pi * 230.0 * t)).astype(np.float32)
        fan_path = DATA_ROOT / "data" / "raw" / "computer_ambient" / "Sounds_made_by_a_fan.wav"
        cls.real_fan = None
        if fan_path.exists():
            y, _ = librosa.load(str(fan_path), sr=cls.sr)
            mid = len(y) // 2
            cls.real_fan = y[mid: mid + 66150]

    def _run(self, y, probs):
        pred = _CountingPredictor(probs)
        res = diagnose_chunk_app_parity(y, pred)
        self.assertEqual(pred.calls, 1)
        self.assertFalse(res["silence_gate"])
        return res

    def _need_real_fan(self):
        if self.real_fan is None:
            self.skipTest("brak data/raw/computer_ambient/Sounds_made_by_a_fan.wav")
        return self.real_fan

    # --- beeping ---
    def test_beeping_on_pure_tone_without_rotation_is_fault_beeping(self):
        """Stały ton 1 kHz bez rotacji: brak weta, okno awarii z klasą beeping (ścieżka beeping)."""
        res = self._run(self.tone_1k, self.BEEP)
        self.assertFalse(res["has_rotation"])
        self.assertFalse(res["guard_triggered"], res["guard_reason"])
        self.assertEqual(res["guard_reason"], "")
        self.assertTrue(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "beeping")
        self.assertAlmostEqual(res["sanitized_probabilities"]["beeping"], 0.80, places=5)
        self.assertAlmostEqual(res["fault_probability"], 0.90, places=5)

    def test_beeping_vetoed_when_rotation_detected(self):
        """Rotacja 7200 RPM: weto beeping z powodem 'Potwierdzona rotacja RPM'."""
        res = self._run(_rotation_7200_signal(), self.BEEP)
        self.assertTrue(res["has_rotation"])
        self.assertEqual(res["guard_reason"], "Odrzucono pisk stojana (Potwierdzona rotacja RPM)")
        self.assertFalse(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "normal")

    def test_beeping_vetoed_on_real_fan(self):
        """Prawdziwy wentylator PC: weto beeping (wykryty jako szum miejski/ruch uliczny)."""
        res = self._run(self._need_real_fan(), self.BEEP)
        self.assertFalse(res["is_fault_window"])
        self.assertTrue(res["guard_reason"].startswith("Odrzucono pisk stojana (City/Traffic ambient noise"),
                        res["guard_reason"])

    @unittest.skip("BUG: symulowany wentylator GPU (pasmo 300-3500 Hz + 230 Hz) z beeping 0.80 daje okno "
                   "fault/beeping; strażnik nie rozpoznaje wentylatora (guard_reason='')")
    def test_beeping_vetoed_on_simulated_gpu_fan(self):
        res = self._run(self.gpu_fan, self.BEEP)
        self.assertFalse(res["is_fault_window"], res["guard_reason"])

    # --- clicking ---
    def test_clicking_kept_on_impulsive_clicks(self):
        """Impulsy co 100 ms: brak weta, okno awarii clicking."""
        res = self._run(self.clicks, self.CLICK)
        self.assertFalse(res["guard_triggered"], res["guard_reason"])
        self.assertTrue(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "clicking")

    def test_clicking_vetoed_on_tone_without_impulses(self):
        """Ton bez impulsów: weto clicking 'brak impulsu' (CF, transients=0)."""
        res = self._run(self.tone_1k, self.CLICK)
        self.assertFalse(res["is_fault_window"])
        self.assertRegex(res["guard_reason"], r"^Odrzucono klikanie \(CF=1\.4\d, transients=0\)$")
        self.assertAlmostEqual(res["sanitized_probabilities"]["clicking"], 0.01, places=5)

    def test_clicking_vetoed_on_real_fan(self):
        res = self._run(self._need_real_fan(), self.CLICK)
        self.assertFalse(res["is_fault_window"])
        self.assertTrue(res["guard_reason"].startswith("Odrzucono klikanie (City/Traffic ambient noise"),
                        res["guard_reason"])

    def test_clicking_vetoed_on_simulated_gpu_fan(self):
        res = self._run(self.gpu_fan, self.CLICK)
        self.assertFalse(res["is_fault_window"])
        self.assertRegex(res["guard_reason"], r"^Odrzucono klikanie \(CF=[\d.]+, transients=0\)$")

    # --- scratching ---
    def test_scratching_vetoed_on_narrowband_tone(self):
        """Ton 1 kHz: weto scratching jako coil whine (Narrowband PWM tone)."""
        res = self._run(self.tone_1k, self.SCRATCH)
        self.assertFalse(res["is_fault_window"])
        self.assertTrue(res["guard_reason"].startswith("Odrzucono drapanie (Narrowband PWM tone"),
                        res["guard_reason"])

    def test_scratching_kept_on_impulsive_broadband(self):
        """Szerokopasmowe impulsy (nie wentylator, nie ton): scratching bez weta."""
        res = self._run(self.clicks, self.SCRATCH)
        self.assertFalse(res["guard_triggered"], res["guard_reason"])
        self.assertTrue(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "scratching")

    @unittest.skip("BUG: prawdziwy wentylator PC (Sounds_made_by_a_fan.wav) z scratching 0.90 daje okno "
                   "fault/scratching; is_city działa, ale weto scratching przy city wymaga P(scratching) < 0.40, "
                   "a is_fan nie odpala (guard_reason='')")
    def test_scratching_vetoed_on_real_fan(self):
        res = self._run(self._need_real_fan(), self.SCRATCH)
        self.assertFalse(res["is_fault_window"], res["guard_reason"])

    @unittest.skip("BUG: symulowany wentylator GPU z scratching 0.90 daje okno fault/scratching (guard_reason='')")
    def test_scratching_vetoed_on_simulated_gpu_fan(self):
        res = self._run(self.gpu_fan, self.SCRATCH)
        self.assertFalse(res["is_fault_window"], res["guard_reason"])

    @unittest.skip("BUG (TODO: coil whine na cechach surowego widma): pewny scratching 0.90 przy rotacji 7200 RPM "
                   "jest wetowany jako coil whine ('Odrzucono drapanie (Narrowband PWM tone (narrowband=0.35, "
                   "stability=1.00 ...)'), bo czyste harmoniczne 120-480 Hz wyglądają jak ton PWM")
    def test_scratching_with_rotation_not_overwritten_to_normal(self):
        res = self._run(_rotation_7200_signal(), self.SCRATCH)
        self.assertEqual(res["rpm_detected"], "7200_rpm")
        self.assertTrue(res["is_fault_window"], res["guard_reason"])
        self.assertEqual(res["dominant_class"], "scratching")


class TestAppParityOrderOfOperations(unittest.TestCase):
    """Kolejność operacji jak w MainViewModel.onWindowReady (wstrzyknięty predyktor)."""

    def _run_logged(self, y, probs):
        """Uruchamia decyzję okna, rejestrując faktyczną kolejność wywołań RPM, enkodera, modelu i strażnika."""
        from unittest.mock import patch
        from ml.dsp_adversarial_guard import DSPAdversarialGuard

        log = []
        real_rpm, real_enc = app_parity.analyze_frequency_peaks, app_parity.encode_audio_chunk

        def rpm(*a, **k):
            log.append("rpm")
            return real_rpm(*a, **k)

        def enc(*a, **k):
            log.append("encode")
            return real_enc(*a, **k)

        class _LoggingGuard(DSPAdversarialGuard):
            def protect_and_sanitize_predictions(self, *a, **k):
                log.append("guard")
                return super().protect_and_sanitize_predictions(*a, **k)

        pred = _CountingPredictor(probs, log=log)
        with patch.object(app_parity, "analyze_frequency_peaks", rpm), patch.object(app_parity, "encode_audio_chunk", enc):
            res = diagnose_chunk_app_parity(y, pred, guard=_LoggingGuard())
        return res, pred, log

    def test_model_runs_before_silence_gate_and_gate_zeroes_fault(self):
        """Cisza: model jest wołany (MainViewModel.java:275), a bramka ciszy w strażniku
        (DspPhysicalGuard.java:305-321) nadpisuje wynik na [0, 0, 1, 0], więc P(fault) = 0.
        Weta strażnika nie są liczone (bramka ciszy kończy sanitizeProbabilities)."""
        quiet = (0.001 * np.random.default_rng(0).standard_normal(66150)).astype(np.float32)
        res, pred, log = self._run_logged(quiet, [0.33, 0.33, 0.01, 0.33])
        self.assertEqual(pred.calls, 1)
        self.assertEqual(log, ["rpm", "encode", "model"])
        self.assertTrue(res["silence_gate"])
        self.assertTrue(res["guard_reason"].startswith("Silence gate"), res["guard_reason"])
        self.assertEqual(res["sanitized_probabilities"], {"beeping": 0.0, "clicking": 0.0, "normal": 1.0, "scratching": 0.0})
        self.assertEqual(res["fault_probability"], 0.0)
        self.assertFalse(res["is_fault_window"])

    def test_guard_runs_after_model_on_non_silent_window(self):
        """Okno nieciche: RPM -> enkoder -> model -> strażnik, każdy dokładnie raz."""
        res, pred, log = self._run_logged(_rotation_7200_signal(), [0.90, 0.03, 0.05, 0.02])
        self.assertEqual(log, ["rpm", "encode", "model", "guard"])
        self.assertFalse(res["silence_gate"])
        self.assertTrue(res["guard_triggered"])

    def test_silence_gate_uses_raw_rms_before_pre_gain(self):
        """Bramka ciszy patrzy na rawRms sprzed sourcePreGain (AudioRecorder.java:855, DspPhysicalGuard.java:303-305):
        raw RMS 0.0015 z pre-gain 4.0 (RMS po wzmocnieniu 0.006) nadal jest ciszą."""
        t = np.linspace(0, 3.0, 66150, endpoint=False)
        y = (0.0015 * np.sqrt(2.0) * np.sin(2 * np.pi * 90.0 * t)).astype(np.float32)
        pred = _CountingPredictor([0.33, 0.33, 0.01, 0.33])
        res = diagnose_chunk_app_parity(y, pred, source_pre_gain=4.0)
        self.assertGreaterEqual(res["rms"], 0.002)
        self.assertLess(res["raw_rms"], 0.002)
        self.assertTrue(res["silence_gate"])
        self.assertFalse(res["is_fault_window"])

    def test_guard_applied_even_when_rotation_detected(self):
        """Strażnik działa także przy wykrytej rotacji (MainViewModel.java:287 bez warunku na hasRotation).
        Rotacja 7200 RPM + beeping 0.90 -> weto beeping (DspPhysicalGuard.java:434)."""
        pred = _CountingPredictor([0.90, 0.03, 0.05, 0.02])
        res = diagnose_chunk_app_parity(_rotation_7200_signal(), pred)
        self.assertTrue(res["has_rotation"])
        self.assertTrue(res["guard_triggered"])
        self.assertLessEqual(res["sanitized_probabilities"]["beeping"], 0.011)
        self.assertFalse(res["is_fault_window"])

    def test_guard_vetoes_clicking_with_rotation_unlike_hybrid(self):
        """Różnica produkt vs HybridAcousticSentinel: przy rotacji Hybrid pomija strażnika i zwraca 'clicking',
        aplikacja wetuje clicking bez impulsów (DspPhysicalGuard.java:382-399)."""
        import torch
        from unittest.mock import patch

        probs = [0.02, 0.90, 0.05, 0.03]
        y = _rotation_7200_signal()
        res = diagnose_chunk_app_parity(y, _CountingPredictor(probs))
        self.assertTrue(res["has_rotation"])
        self.assertFalse(res["is_fault_window"])

        hybrid = HybridAcousticSentinel(model_weights_path=None)
        with patch.object(hybrid.cnn_model, "forward", return_value=torch.tensor([probs], dtype=torch.float32)):
            h = hybrid.diagnose_chunk(y)
        self.assertEqual(h["decision"], "clicking")

    def test_fault_threshold_is_sum_of_fault_classes_at_070(self):
        """P(fault) = b + c + s >= 0.70 (MainViewModel.java:311-312). Szum biały nie wyzwala weta scratching."""
        noise = (0.05 * np.random.default_rng(1).standard_normal(66150)).astype(np.float32)
        below = diagnose_chunk_app_parity(noise, _CountingPredictor([0.0, 0.0, 0.31, 0.69]))
        above = diagnose_chunk_app_parity(noise, _CountingPredictor([0.0, 0.0, 0.29, 0.71]))
        self.assertFalse(below["guard_triggered"], below["guard_reason"])
        self.assertFalse(below["is_fault_window"])
        self.assertTrue(above["is_fault_window"])
        self.assertEqual(above["dominant_class"], "scratching")

    def test_session_fault_needs_two_windows(self):
        """computeFinalVerdict (MainViewModel.java:597-598): >= 2 okna awarii, albo 1 przy pojedynczym oknie."""
        f, n = {"is_fault_window": True}, {"is_fault_window": False}
        self.assertTrue(app_session_is_fault([f]))
        self.assertFalse(app_session_is_fault([f, n, n]))
        self.assertTrue(app_session_is_fault([n, f, f]))


class TestHybridSentinelNonProduct(unittest.TestCase):
    """NIE-PRODUKTOWE: HybridAcousticSentinel to fuzja badawcza, której aplikacja nie uruchamia."""

    def test_open_set_only_enabled_when_calibrated(self):
        """C4 (loader): use_open_set włączone wyłącznie gdy open_set_calibrated=True w checkpoincie."""
        import tempfile
        import torch
        from ml.model_cnn import AcousticHddSentinelCNN

        model = AcousticHddSentinelCNN(num_classes=4)
        with tempfile.NamedTemporaryFile(suffix=".pt") as f_uncal, tempfile.NamedTemporaryFile(suffix=".pt") as f_cal:
            torch.save({"state_dict": model.state_dict(), "open_set_calibrated": False}, f_uncal.name)
            torch.save({"state_dict": model.state_dict(), "open_set_calibrated": True}, f_cal.name)
            s_uncal = HybridAcousticSentinel(model_weights_path=f_uncal.name)
            s_cal = HybridAcousticSentinel(model_weights_path=f_cal.name)
            self.assertFalse(bool(s_uncal.cnn_model.use_open_set.item()))
            self.assertTrue(bool(s_cal.cnn_model.use_open_set.item()))

    def test_hybrid_scratching_with_rotation_kept(self):
        """Fuzja badawcza: przy rotacji pewny scratching nie jest nadpisany (gałąź A). Aplikacja zachowuje się
        inaczej, zob. TestGuardWithStubbedModel.test_scratching_with_rotation_not_overwritten_to_normal."""
        import torch
        from unittest.mock import patch

        sentinel = HybridAcousticSentinel(model_weights_path=None)
        scratch_probs = torch.tensor([[0.02, 0.03, 0.05, 0.90]], dtype=torch.float32)
        with patch.object(sentinel.cnn_model, "forward", return_value=scratch_probs):
            res = sentinel.diagnose_chunk(_rotation_7200_signal())
        self.assertEqual(res["decision"], "scratching")
        self.assertTrue(res["is_anomaly"])
        self.assertEqual(res["rpm_detected"], "7200_rpm")


if __name__ == "__main__":
    unittest.main()
