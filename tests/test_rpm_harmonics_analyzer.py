"""
Testy logiczne i numeryczne analizatora pików częstotliwościowych oraz harmonicznych RPM dla dysków HDD.
Weryfikacja implementacji z ml/rpm_harmonics_analyzer.py.

Sprawdza:
1. Prawidłowe rozpoznawanie prędkości 5400 RPM (pik 90 Hz + harmoniczne 180, 270, 360 Hz)
2. Prawidłowe rozpoznawanie prędkości 7200 RPM (pik 120 Hz + harmoniczne 240, 360, 480 Hz)
3. Odrzucanie normalnych dźwięków komputera (szum wentylatora PC 1200 RPM, szum GPU) jako rotacji HDD
4. Odrzucanie mowy ludzkiej / świstów jako rotacji HDD
5. Wykrywanie zatarcia silnika (Stall Beep w paśmie 1 - 3 kHz bez rotacji 90/120 Hz)
6. Działanie przy cichym sygnale ~45 dB SPL (telefon przy obudowie komputera / dysku)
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
import scipy.signal as signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from ml.rpm_harmonics_analyzer import analyze_frequency_peaks, TARGET_SR

class TestRpmHarmonicsAnalyzer(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.sr = TARGET_SR
        self.duration = 3.0
        self.num_samples = int(self.duration * self.sr)
        self.t = np.linspace(0, self.duration, self.num_samples, endpoint=False)

    def test_5400_rpm_detection(self):
        """Test detekcji dysku 5400 RPM (90 Hz fundamentalna + harmoniczne obrotowe)."""
        f0 = 90.0
        # Sygnał wirującego dysku 5400 RPM
        y = 0.30 * np.sin(2 * np.pi * f0 * self.t)
        y += 0.20 * np.sin(2 * np.pi * 2 * f0 * self.t)
        y += 0.12 * np.sin(2 * np.pi * 3 * f0 * self.t)
        y += 0.08 * np.sin(2 * np.pi * 4 * f0 * self.t)
        y += 0.05 * np.sin(2 * np.pi * 6 * f0 * self.t)
        # Szum tła łożysk hydrodynamicznych FDB
        y += 0.02 * np.random.randn(self.num_samples)

        res = analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertEqual(res["detected_rpm"], "5400_rpm")
        self.assertEqual(res["rpm_nominal"], 5400)
        self.assertTrue(res["has_rotation"])
        self.assertGreater(res["rpm_confidence"], 0.5)

    def test_7200_rpm_detection(self):
        """Test detekcji dysku 7200 RPM (120 Hz fundamentalna + harmoniczne obrotowe)."""
        f0 = 120.0
        # Sygnał wirującego dysku 7200 RPM
        y = 0.35 * np.sin(2 * np.pi * f0 * self.t)
        y += 0.22 * np.sin(2 * np.pi * 2 * f0 * self.t)
        y += 0.15 * np.sin(2 * np.pi * 3 * f0 * self.t)
        y += 0.10 * np.sin(2 * np.pi * 4 * f0 * self.t)
        y += 0.06 * np.sin(2 * np.pi * 6 * f0 * self.t)
        y += 0.02 * np.random.randn(self.num_samples)

        res = analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertEqual(res["detected_rpm"], "7200_rpm")
        self.assertEqual(res["rpm_nominal"], 7200)
        self.assertTrue(res["has_rotation"])
        self.assertGreater(res["rpm_confidence"], 0.5)

    def test_pc_fan_noise_rejection(self):
        """Test odrzucania szumu wentylatora PC (1200 RPM, łopatki 140 Hz, szum wirowy) jako rotacji HDD."""
        # Wentylator PC nie ma harmonicznych dysku 90 Hz / 120 Hz
        white = np.random.randn(self.num_samples)
        sos_fan = signal.butter(3, [80 / (self.sr/2), 2000 / (self.sr/2)], btype="bandpass", output="sos")
        fan_noise = signal.sosfilt(sos_fan, white) * 0.15
        blade_pass = 0.08 * np.sin(2 * np.pi * 140.0 * self.t)  # BPF wentylatora 140 Hz (nie 90 ani 120!)
        pc_fan = (fan_noise + blade_pass).astype(np.float32)

        res = analyze_frequency_peaks(pc_fan, sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertFalse(res["has_rotation"], "Wentylator PC nie może być rozpoznany jako wirujący dysk HDD!")
        self.assertIsNone(res["detected_rpm"])

    def test_human_voice_rejection(self):
        """Test odrzucania głosu ludzkiego / mowy jako rotacji HDD."""
        # Głos ludzki ze zmienną wysokością tonu (wibrato 130 Hz z modulacją 5 Hz)
        pitch_mod = 130.0 + 15.0 * np.sin(2 * np.pi * 5.0 * self.t)
        phase = 2 * np.pi * np.cumsum(pitch_mod) / self.sr
        vocal = 0.3 * np.sin(phase) + 0.2 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)

        res = analyze_frequency_peaks(vocal.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertFalse(res["has_rotation"], "Głos ludzki z modulacją nie może być rozpoznany jako silnik HDD!")
        self.assertIsNone(res["detected_rpm"])

    def test_human_voice_vibrato_120hz_rejection(self):
        """Test odrzucania głosu ludzkiego z wibrato 120 Hz (+/- 15 Hz z modulacją 5 Hz) jako rotacji 7200 RPM."""
        pitch_mod = 120.0 + 15.0 * np.sin(2 * np.pi * 5.0 * self.t)
        phase = 2 * np.pi * np.cumsum(pitch_mod) / self.sr
        vocal = 0.35 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.18 * np.sin(3 * phase)

        res = analyze_frequency_peaks(vocal.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertFalse(res["has_rotation"], "Wibrato 120 Hz nie może być rozpoznane jako rotacja 7200 RPM!")
        self.assertIsNone(res["detected_rpm"])

    def test_human_voice_vibrato_90hz_rejection(self):
        """Test odrzucania głosu ludzkiego z wibrato 90 Hz (+/- 10 Hz z modulacją 5 Hz) jako rotacji 5400 RPM."""
        pitch_mod = 90.0 + 10.0 * np.sin(2 * np.pi * 5.0 * self.t)
        phase = 2 * np.pi * np.cumsum(pitch_mod) / self.sr
        vocal = 0.35 * np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)

        res = analyze_frequency_peaks(vocal.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertFalse(res["has_rotation"], "Wibrato 90 Hz nie może być rozpoznane jako rotacja 5400 RPM!")
        self.assertIsNone(res["detected_rpm"])

    def test_seized_spindle_stall_beep_detection(self):
        """Test wykrywania zatartego silnika wrzeciona (brak rotacji 90/120 Hz, ale ostry pisk 1.5 kHz)."""
        # Pisk stojana 1500 Hz (PWM beeper stojana)
        stall_beep = 0.25 * np.sin(2 * np.pi * 1500.0 * self.t)
        stall_beep += 0.08 * np.sin(2 * np.pi * 3000.0 * self.t)
        stall_beep += 0.01 * np.random.randn(self.num_samples)

        res = analyze_frequency_peaks(stall_beep.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertFalse(res["has_rotation"], "Zatarty silnik nie ma rotacji!")
        self.assertTrue(res["has_stall_beep"], "Zatarty silnik musi wykazać ostry pisk stojana (Stall Beep)!")
        self.assertAlmostEqual(res["stall_beep_freq_hz"], 1500.0, delta=10.0)

    def test_quiet_45db_signal_preservation(self):
        """Test poprawności analizy przy cichym sygnale o poziomie ~45 dB SPL (RMS ~0.005)."""
        f0 = 7200 / 60.0 # 120 Hz
        # Skalowanie amplitudy do cichego poziomu 0.015 (odpowiada telefonowi w odległości 10 cm od dysku)
        y = 0.015 * np.sin(2 * np.pi * f0 * self.t)
        y += 0.008 * np.sin(2 * np.pi * 2 * f0 * self.t)
        y += 0.005 * np.sin(2 * np.pi * 3 * f0 * self.t)
        y += 0.001 * np.random.randn(self.num_samples)

        res = analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)
        self.assertEqual(res["status"], "ANALYZED")
        self.assertEqual(res["detected_rpm"], "7200_rpm")
        self.assertTrue(res["has_rotation"])

    def test_two_tone_pure_motor_detection(self):
        """Test autentycznego rotora o dominującej składowej f0 i 2f0 (np. łożyska hydrodynamiczne FDB)."""
        for f0, exp_rpm in [(90.0, "5400_rpm"), (120.0, "7200_rpm")]:
            for snr_noise in [0.0, 0.01, 0.03, 0.1]:
                y = 0.30 * np.sin(2 * np.pi * f0 * self.t)
                y += 0.18 * np.sin(2 * np.pi * 2.0 * f0 * self.t)
                if snr_noise > 0:
                    y += snr_noise * np.random.randn(self.num_samples)
                res = analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)
                self.assertEqual(res["status"], "ANALYZED")
                self.assertTrue(res["has_rotation"], f"Failed rotation for {exp_rpm} noise={snr_noise}")
                self.assertEqual(res["detected_rpm"], exp_rpm)


class TestRpmAuditEdgeCases(unittest.TestCase):
    """Audyt 2026-12-16: L1 (okna f0), L3 (granica 1050 Hz stall beep), M7 (słaby ton w szumie)."""

    BIN_WIDTH_8192 = TARGET_SR / 8192.0

    def setUp(self):
        self.sr = TARGET_SR
        self.n = int(3.0 * self.sr)
        self.t = np.arange(self.n) / float(self.sr)

    def _motor(self, f0, seed=0):
        rng = np.random.default_rng(seed)
        y = sum(a * np.sin(2 * np.pi * m * f0 * self.t) for a, m in [(0.35, 1), (0.22, 2), (0.15, 3), (0.10, 4), (0.05, 6)])
        return (y + 0.01 * rng.standard_normal(self.n)).astype(np.float32)

    def test_f0_window_edges_detected(self):
        """L1: f0 = 85.6 Hz i 94.4 Hz leżą wewnątrz (85.5, 94.5) i muszą dać 5400 RPM z dokładnym f0."""
        for f0 in (85.6, 94.4):
            res = analyze_frequency_peaks(self._motor(f0), sr=self.sr)
            self.assertEqual(res["detected_rpm"], "5400_rpm", f"f0={f0}")
            self.assertAlmostEqual(res["rpm_details"]["f0_found"], f0, delta=0.6, msg=f"f0={f0}")

    def test_f0_outside_window_not_reported(self):
        """L1: dla f0 poza (85.5, 94.5) raportowane f0 musi pochodzić z binów okna (± pół binu interpolacji)."""
        lo = 85.5 - 0.5 * self.BIN_WIDTH_8192
        hi = 94.5 + 0.5 * self.BIN_WIDTH_8192
        checked_in_window = 0
        for f0 in (83.5, 96.9):
            res = analyze_frequency_peaks(self._motor(f0), sr=self.sr)
            if res["detected_rpm"] == "5400_rpm":
                f_found = res["rpm_details"]["f0_found"]
                self.assertTrue(lo <= f_found <= hi, f"f0={f0}: f0_found={f_found:.2f} poza oknem [{lo:.2f}, {hi:.2f}]")
                # Raportowane f0 nie może być prawdziwym f0 spoza okna (np. 83.5 Hz przepisane wprost).
                self.assertGreater(abs(f_found - f0), 0.5 * self.BIN_WIDTH_8192, f"f0={f0}: f0_found={f_found:.2f}")
                checked_in_window += 1
            else:
                self.assertIsNone(res["detected_rpm"], f"f0={f0}: nieoczekiwana klasa {res['detected_rpm']}")
                self.assertFalse(res["rpm_details"], f"f0={f0}: rpm_details przy braku detekcji")
        # Bez tego warunek powyżej mógłby nigdy się nie wykonać (test pusty). 83.5 Hz przecieka
        # widmowo do binu 86.13 Hz w oknie 5400 RPM, więc gałąź z detekcją musi zostać sprawdzona.
        self.assertGreaterEqual(checked_in_window, 1, "żaden przypadek nie sprawdził f0_found w oknie")

    def test_stall_beep_band_edge_1049_vs_1051(self):
        """L3: ton 1049 Hz nie jest pikiem stall beep (pasmo >= 1050 Hz), ton 1051 Hz jest."""
        rng = np.random.default_rng(3)
        noise = 0.01 * rng.standard_normal(self.n)
        r1049 = analyze_frequency_peaks((0.25 * np.sin(2 * np.pi * 1049.0 * self.t) + noise).astype(np.float32), sr=self.sr)
        r1051 = analyze_frequency_peaks((0.25 * np.sin(2 * np.pi * 1051.0 * self.t) + noise).astype(np.float32), sr=self.sr)
        self.assertFalse(r1049["has_stall_beep"], f"1049 Hz wykryty jako stall beep @ {r1049['stall_beep_freq_hz']}")
        self.assertTrue(r1051["has_stall_beep"], "1051 Hz musi zostać wykryty jako stall beep")
        self.assertGreaterEqual(r1051["stall_beep_freq_hz"], 1050.0)
        self.assertAlmostEqual(r1051["stall_beep_freq_hz"], 1051.0, delta=1.0)

    def test_weak_stall_tone_minus27db_rejected(self):
        """M7: sinus 1500 Hz o mocy -27 dB względem białego szumu (RMS 0.05) nie może dać has_stall_beep."""
        hits = 0
        for seed in range(20):
            rng = np.random.default_rng(100 + seed)
            y = 0.05 * rng.standard_normal(self.n) + 0.003 * np.sin(2 * np.pi * 1500.0 * self.t)
            hits += int(analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)["has_stall_beep"])
        self.assertEqual(hits, 0, f"Ton -27 dB wykryty w {hits}/20 próbach")

    def test_strong_stall_tone_still_detected(self):
        """M7: sinus 1500 Hz o mocy -11 dB względem szumu oraz prawdziwe nagranie beep nadal są wykrywane."""
        hits = 0
        for seed in range(10):
            rng = np.random.default_rng(200 + seed)
            y = 0.05 * rng.standard_normal(self.n) + 0.02 * np.sin(2 * np.pi * 1500.0 * self.t)
            res = analyze_frequency_peaks(y.astype(np.float32), sr=self.sr)
            hits += int(res["has_stall_beep"] and abs(res["stall_beep_freq_hz"] - 1500.0) < 3.0)
        self.assertEqual(hits, 10, f"Ton -11 dB wykryty tylko w {hits}/10 próbach")

        wav = PROJECT_ROOT / "dataset_categorized" / "beeping" / "Beeping Seagate HDD.wav"
        if not wav.is_file():
            self.skipTest(f"Brak nagrania referencyjnego: {wav}")
        import librosa
        y, _ = librosa.load(str(wav), sr=self.sr, mono=True)
        res = analyze_frequency_peaks(y[: self.n].astype(np.float32), sr=self.sr)
        self.assertTrue(res["has_stall_beep"], "Prawdziwy pisk Seagate (2344 Hz) musi zostać wykryty")
        self.assertAlmostEqual(res["stall_beep_freq_hz"], 2344.4, delta=3.0)


if __name__ == "__main__":
    unittest.main()
