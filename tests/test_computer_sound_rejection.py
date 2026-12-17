"""
Odrzucanie dźwięków komputera (wentylatory, szum PC), rozpoznawanie zdrowych dysków (RPM) i wykrywanie awarii.

H3 (audyt 2026-12-16): asercje produktowe sprawdzają `diagnose_chunk_app_parity` (ml/app_parity.py), czyli
decyzję per okno tak, jak liczy ją aplikacja (MainViewModel.java:257-349) z modelem INT8 z assetów Androida.
`HybridAcousticSentinel` NIE jest używany przez aplikację; jego testy są w osobnej klasie oznaczonej
jako nie-produktowe.

Przypadki, w których aplikacja zachowuje się inaczej niż dawna fuzja hybrydowa, są oznaczone
`unittest.expectedFailure` z powodem (to realne różnice, nie złagodzone progi).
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
from ml.app_parity import diagnose_chunk_app_parity, onnx_predictor, app_session_is_fault
from ml.hybrid_acoustic_sentinel import HybridAcousticSentinel
from ml.hdd_audio_encoder import TARGET_SR

# Model faktycznie ładowany przez aplikację (LegacyCnnDetector.java:92 — najpierw INT8).
APP_MODEL_INT8 = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets" / "best_hdd_cnn_model_int8.onnx"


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

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float32)
        self.calls = 0

    def __call__(self, tensor):
        self.calls += 1
        assert tensor.shape == (3, 128, 259), tensor.shape
        return self.probs


class TestAppParityProductBehaviour(unittest.TestCase):
    """Zachowanie produktu: decyzja okna jak w aplikacji, model INT8 z assetów."""

    @classmethod
    def setUpClass(cls):
        if not APP_MODEL_INT8.exists():
            raise FileNotFoundError(f"Brak modelu aplikacji: {APP_MODEL_INT8}")
        cls.predict = staticmethod(onnx_predictor(str(APP_MODEL_INT8)))
        cls.sr = TARGET_SR

    def setUp(self):
        np.random.seed(42)

    def _run(self, y):
        return diagnose_chunk_app_parity(y, self.predict)

    def test_real_healthy_7200_rpm_drive(self):
        """Toshiba N300 7200 RPM (stabilne obroty): brak alarmu, rotacja 7200 RPM."""
        p = DATA_ROOT / "data" / "raw" / "verified_real" / "TOSHIBA_HDWR480_7200rpm_healthy_spinup.wav"
        self.assertTrue(p.exists(), f"Plik {p} nie istnieje!")
        y, _ = librosa.load(str(p), sr=self.sr)
        res = self._run(y[int(14 * self.sr): int(17 * self.sr)])
        print(f"\n[APP 1] Toshiba 7200 RPM: fault={res['is_fault_window']} P(fault)={res['fault_probability']:.3f} RPM={res['rpm_detected']}")
        self.assertFalse(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "normal")
        self.assertEqual(res["rpm_detected"], "7200_rpm")

    def test_real_pc_chassis_fan(self):
        """Prawdziwy wentylator PC nie może dać okna awarii."""
        p = DATA_ROOT / "data" / "raw" / "computer_ambient" / "Sounds_made_by_a_fan.wav"
        self.assertTrue(p.exists(), f"Plik {p} nie istnieje!")
        y, _ = librosa.load(str(p), sr=self.sr)
        mid = len(y) // 2
        res = self._run(y[mid: mid + self.sr * 3])
        print(f"[APP 2] Wentylator PC: fault={res['is_fault_window']} P(fault)={res['fault_probability']:.3f} guard={res['guard_reason']}")
        self.assertFalse(res["is_fault_window"], f"Wentylator oznaczony jako awaria: {res}")

    def test_simulated_gpu_and_cpu_cooling_fans(self):
        """Symulowany szum wentylatora GPU/CPU nie może dać okna awarii."""
        n = int(3.0 * self.sr)
        t = np.linspace(0, 3.0, n, endpoint=False)
        white = np.random.randn(n)
        sos_gpu = signal.butter(4, [300 / (self.sr / 2), 3500 / (self.sr / 2)], btype="bandpass", output="sos")
        gpu_sound = (signal.sosfilt(sos_gpu, white) * 0.12 + 0.04 * np.sin(2 * np.pi * 230.0 * t)).astype(np.float32)
        res = self._run(gpu_sound)
        print(f"[APP 3] Chłodzenie GPU: fault={res['is_fault_window']} P(fault)={res['fault_probability']:.3f}")
        self.assertFalse(res["is_fault_window"])

    def test_realistic_45db_sound_level_normal_hdd(self):
        """Cichy dysk 5400 RPM (~45 dB SPL, RMS ~0.013): brak alarmu, rotacja 5400 RPM."""
        n = int(3.0 * self.sr)
        t = np.linspace(0, 3.0, n, endpoint=False)
        f0 = 90.0
        y = 0.015 * np.sin(2 * np.pi * f0 * t)
        y += 0.009 * np.sin(2 * np.pi * 2 * f0 * t)
        y += 0.005 * np.sin(2 * np.pi * 3 * f0 * t)
        y += 0.001 * np.random.randn(n)
        res = self._run(y.astype(np.float32))
        print(f"[APP 4] 5400 RPM @45 dB: fault={res['is_fault_window']} RPM={res['rpm_detected']} rms={res['rms']:.5f}")
        self.assertFalse(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "normal")
        self.assertEqual(res["rpm_detected"], "5400_rpm")

    def test_real_faulty_hdd_clicking_detected(self):
        """Prawdziwa awaria głowic (Aesonlabs Clicking): okno awarii, klasa dominująca clicking."""
        p = DATA_ROOT / "data" / "raw" / "aesonlabs" / "Aesonlabs Data Recovery_Clicking Hard Drive.wav"
        self.assertTrue(p.exists(), f"Plik {p} nie istnieje!")
        y, _ = librosa.load(str(p), sr=self.sr)
        res = self._run(y[: self.sr * 3])
        print(f"[APP 5] Clicking HDD: fault={res['is_fault_window']} P(fault)={res['fault_probability']:.3f} class={res['dominant_class']}")
        self.assertTrue(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "clicking")

    @unittest.expectedFailure
    def test_seized_spindle_motor_stall_beep_detected(self):
        """Zatarty silnik (Seized Spindle) powinien dać okno awarii beeping.

        EXPECTED FAILURE (H3): aplikacja daje P(fault) ~0.26 (INT8: normal 0.74), więc okno jest 'normal'.
        Dawny test przechodził tylko dzięki gałęzi C HybridAcousticSentinel (detektor stall beep DSP
        wymusza 'beeping' z pewnością 0.95), której w aplikacji nie ma.
        """
        p = DATA_ROOT / "data" / "raw" / "additional" / "Seized Spindle.mp3"
        self.assertTrue(p.exists(), f"Plik {p} nie istnieje!")
        y, _ = librosa.load(str(p), sr=self.sr)
        res = self._run(y[self.sr: self.sr + self.sr * 3])
        print(f"[APP 6] Seized Spindle: fault={res['is_fault_window']} P(fault)={res['fault_probability']:.3f} raw={res['raw_probabilities']}")
        self.assertTrue(res["is_fault_window"])
        self.assertEqual(res["dominant_class"], "beeping")

    @unittest.expectedFailure
    def test_scratching_with_rotation_not_overwritten_to_normal(self):
        """C4: pewny scratching (0.90) przy rotacji 7200 RPM nie powinien stać się 'normal'.

        EXPECTED FAILURE (H3): w aplikacji strażnik wetuje scratching na tym sygnale (czyste harmoniczne
        120-480 Hz są rozpoznane jako coil whine: narrowband 0.35, stabilność 1.00), więc okno jest 'normal'.
        HybridAcousticSentinel przy rotacji w ogóle nie wołał strażnika i zwracał 'scratching'.
        """
        pred = _CountingPredictor([0.02, 0.03, 0.05, 0.90])
        res = diagnose_chunk_app_parity(_rotation_7200_signal(), pred)
        self.assertEqual(res["rpm_detected"], "7200_rpm")
        self.assertTrue(res["is_fault_window"], res["guard_reason"])
        self.assertEqual(res["dominant_class"], "scratching")


class TestAppParityOrderOfOperations(unittest.TestCase):
    """Kolejność operacji jak w MainViewModel.onWindowReady (wstrzyknięty predyktor)."""

    def test_model_runs_before_silence_gate_and_gate_zeroes_fault(self):
        """Cisza: model jest wołany (MainViewModel.java:275), a bramka ciszy w strażniku
        (DspPhysicalGuard.java:305-321) nadpisuje wynik na [0, 0, 1, 0], więc P(fault) = 0."""
        pred = _CountingPredictor([0.33, 0.33, 0.01, 0.33])
        quiet = (0.001 * np.random.default_rng(0).standard_normal(66150)).astype(np.float32)
        res = diagnose_chunk_app_parity(quiet, pred)
        self.assertEqual(pred.calls, 1)
        self.assertEqual(res["trace"], ["prepare_chunk", "rpm", "encode", "model", "guard"])
        self.assertTrue(res["silence_gate"])
        self.assertEqual(res["fault_probability"], 0.0)
        self.assertFalse(res["is_fault_window"])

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
        inaczej, zob. TestAppParityProductBehaviour.test_scratching_with_rotation_not_overwritten_to_normal."""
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
