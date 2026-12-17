"""
Testy jednostkowe (unittest) dla strażnika DSP, przygotowania datasetu,
enkodera audio oraz eksportu / kompatybilności checkpointów modelu.
"""

import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "bin" / "python"
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    try:
        import numpy
        import torch
    except ImportError:
        sys.exit(subprocess.call([str(_VENV_PYTHON)] + sys.argv))

import numpy as np
import soundfile as sf
import torch

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "ml"))

from ml.dsp_adversarial_guard import CLASSES, DSPAdversarialGuard
from ml.export_model import export_pipeline
from ml.hdd_audio_encoder import (
    CROSSFADE_MS,
    MIN_AUDIO_DURATION,
    TARGET_SR,
    encode_audio_chunk,
    loop_pad_with_crossfade,
    normalize_waveform_peak,
    slice_waveform,
    split_files,
)
from ml.model_cnn import FusedEnsemblePyTorch, build_hdd_cnn_model
from ml.prepare_audio_dataset import (
    categorize_real_files,
    check_and_boost_audio,
    compute_envelope_signature,
    generate_healthy_hdd_sound,
    is_envelope_near_duplicate,
)


class TestDspGuardAndPipeline(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        self.guard = DSPAdversarialGuard()

    def test_fan_fallthrough_returns_tuple(self):
        """is_aerodynamic_fan zawsze zwraca krotkę (bool, str), nigdy None."""
        t = np.linspace(0.0, 3.0, 3 * TARGET_SR, endpoint=False)
        tone = (0.15 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
        tensor = encode_audio_chunk(tone, sr=TARGET_SR, tensor_format="tf")
        res = self.guard.is_aerodynamic_fan(tensor, waveform=tone, sr=TARGET_SR)
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        self.assertFalse(res[0])
        self.assertEqual(res[1], "")

    def test_clipping_detection_and_silence_gate(self):
        """Detekcja clippingu przesterowanego sygnału oraz bramka ciszy RMS < 0.002."""
        silent = np.zeros(3 * TARGET_SR, dtype=np.float32)
        silent_tensor = np.zeros((128, 259, 3), dtype=np.float32)
        probs = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32)
        san_p, triggered, _ = self.guard.protect_and_sanitize_predictions(
            probs, silent_tensor, waveform=silent, sr=TARGET_SR
        )
        self.assertTrue(triggered)
        self.assertAlmostEqual(float(san_p[CLASSES.index("normal")]), 1.0, places=5)

        t = np.linspace(0.0, 3.0, 3 * TARGET_SR, endpoint=False)
        clipped = np.clip(3.5 * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0).astype(np.float32)
        clip_tensor = encode_audio_chunk(clipped, sr=TARGET_SR, tensor_format="tf")
        is_clip, reason_clip = self.guard.is_microphone_clipped_or_distorted(
            clip_tensor, waveform=clipped, sr=TARGET_SR
        )
        self.assertTrue(is_clip)
        self.assertIn("clipping", reason_clip.lower())

    def test_boost_peak_limiting_and_near_duplicate_envelope(self):
        """check_and_boost_audio nie dopuszcza do clippingu, a obwiednia wykrywa near-duplikaty."""
        self.assertEqual(check_and_boost_audio(np.array([], dtype=np.float32)).size, 0)

        # Cichy impuls o niskim RMS i relatywnie dużym piku
        spiky = np.zeros(TARGET_SR * 3, dtype=np.float32)
        spiky[1000] = 0.05
        spiky[2000] = -0.05
        boosted = check_and_boost_audio(spiky, target_rms=0.05)
        self.assertLessEqual(float(np.max(np.abs(boosted))), 0.9501)

        t = np.linspace(0.0, 3.0, 3 * TARGET_SR, endpoint=False)
        base = np.zeros_like(t, dtype=np.float32)
        for pos in (0.4, 1.1, 1.8, 2.5):
            idx = int(pos * TARGET_SR)
            base[idx : idx + 300] = 0.4 * np.hanning(300)
        shifted = np.roll(base, int(0.10 * TARGET_SR))
        sig_a = compute_envelope_signature(base, sr=TARGET_SR)
        sig_b = compute_envelope_signature(shifted, sr=TARGET_SR)
        dup_match = is_envelope_near_duplicate(sig_b, [("base.wav", sig_a)])
        self.assertIsNotNone(dup_match)
        self.assertIn("base.wav", dup_match)

        noise = (0.05 * np.random.randn(len(t))).astype(np.float32)
        sig_n = compute_envelope_signature(noise, sr=TARGET_SR)
        self.assertIsNone(is_envelope_near_duplicate(sig_n, [("base.wav", sig_a)]))

    def test_encoder_nan_silence_and_split_synthetic_isolation(self):
        """Sanityzacja NaN/pustych buforów, brak fallbacku ciszy oraz synth_/oe_ tylko w train."""
        self.assertEqual(normalize_waveform_peak(np.array([], dtype=np.float32)).size, 0)
        dirty = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32)
        cleaned = normalize_waveform_peak(dirty)
        self.assertTrue(np.all(np.isfinite(cleaned)))
        self.assertTrue(np.allclose(cleaned, 0.0))

        silent = np.zeros(3 * TARGET_SR, dtype=np.float32)
        self.assertEqual(slice_waveform(silent, sr=TARGET_SR, is_train=False), [])

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dummy_wav = (0.05 * np.sin(2.0 * np.pi * 120.0 * np.linspace(0, 3.0, 3 * TARGET_SR))).astype(np.float32)
            for cls in CLASSES:
                cls_dir = root / cls
                cls_dir.mkdir(parents=True, exist_ok=True)
                sf.write(str(cls_dir / f"synth_{cls}_01.wav"), dummy_wav, TARGET_SR)
                sf.write(str(cls_dir / f"oe_{cls}_01.wav"), dummy_wav, TARGET_SR)
                for i in range(6):
                    sf.write(str(cls_dir / f"real_{cls}_{i}.wav"), dummy_wav, TARGET_SR)

            splits = split_files(root, seed=42, drive_map={})
            for split_name in ("validate", "test"):
                for fpath, _ in splits[split_name]:
                    self.assertFalse(
                        fpath.name.startswith(("synth_", "oe_")),
                        f"{fpath.name} wyciekł do {split_name}!",
                    )

    def test_checkpoint_strict_load_fused_guard_and_sync_opt_in(self):
        """Sprawdza strict=True dla SMPC+OOD, strażnika pustej listy FusedEnsemblePyTorch oraz sync_android=False."""
        model = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3
        )
        model.set_fault_prototypes(
            torch.randn(3, 3, 128),
            torch.tensor([0.35, 0.35, 0.35], dtype=torch.float32),
            gamma=12.0,
        )
        sd = model.state_dict()
        reloaded = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3
        )
        reloaded.load_state_dict(sd, strict=True)
        self.assertIsInstance(reloaded.smpc_prototypes, torch.nn.Parameter)
        self.assertTrue(bool(reloaded.use_open_set.item()))

        with self.assertRaises(ValueError):
            FusedEnsemblePyTorch([])

        sig = inspect.signature(export_pipeline)
        self.assertFalse(sig.parameters["sync_android"].default)

    def test_outliers_oe_prefix_and_collision_handling(self):
        """Wymuszenie prefiksu oe_ oraz obsługa kolizji nazw w outliers_oe bez nadpisywania plików."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir) / "raw"
            oe_dir = raw_dir / "outliers_oe"
            cat_dir = Path(tmp_dir) / "categorized"
            oe_dir.mkdir(parents=True, exist_ok=True)

            t = np.linspace(0.0, 2.0, 2 * TARGET_SR, endpoint=False)
            sig_a = (0.15 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
            sig_b = (0.15 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
            sf.write(str(oe_dir / "test_noise.wav"), sig_a, TARGET_SR)
            sf.write(str(oe_dir / "oe_test_noise.wav"), sig_b, TARGET_SR)

            categorize_real_files(raw_dir=raw_dir, output_dir=cat_dir)

            normal_dir = cat_dir / "normal"
            self.assertTrue(normal_dir.exists())
            names = sorted(p.name for p in normal_dir.glob("*.wav"))
            self.assertEqual(names, ["oe_test_noise.wav", "oe_test_noise_2.wav"])

    def test_check_and_boost_audio_lower_rms_threshold(self):
        """Cisza i szum <= 1e-4 nie są podbijane, a sygnał 1e-4 < RMS < 0.002 jest wzmacniany."""
        silent = np.zeros(3 * TARGET_SR, dtype=np.float32)
        self.assertTrue(np.allclose(check_and_boost_audio(silent), silent, atol=1e-8))

        rng = np.random.default_rng(7)
        ultra_quiet = rng.normal(0.0, 1.0, 3 * TARGET_SR).astype(np.float32)
        ultra_quiet *= 5e-5 / float(np.sqrt(np.mean(ultra_quiet ** 2)))
        out_ultra = check_and_boost_audio(ultra_quiet)
        self.assertTrue(np.allclose(out_ultra, ultra_quiet, atol=1e-8))

        quiet = rng.normal(0.0, 1.0, 3 * TARGET_SR).astype(np.float32)
        quiet *= 5e-4 / float(np.sqrt(np.mean(quiet ** 2)))
        out_quiet = check_and_boost_audio(quiet, target_rms=0.025)
        out_rms = float(np.sqrt(np.mean(out_quiet ** 2)))
        self.assertGreater(out_rms, 0.01)

    def test_generate_healthy_hdd_sound_broadband_seeks(self):
        """generate_healthy_hdd_sound z add_seeks=True generuje szerokopasmowe impulsy 200-3000 Hz."""
        np.random.seed(123)
        with_seeks = generate_healthy_hdd_sound(duration_sec=8.0, rpm=7200, sr=TARGET_SR, add_seeks=True)
        np.random.seed(123)
        no_seeks = generate_healthy_hdd_sound(duration_sec=8.0, rpm=7200, sr=TARGET_SR, add_seeks=False)

        diff = with_seeks - no_seeks
        self.assertGreater(float(np.max(np.abs(diff))), 0.02)

        spec = np.abs(np.fft.rfft(diff)) ** 2
        freqs = np.fft.rfftfreq(len(diff), 1.0 / TARGET_SR)
        total_energy = float(np.sum(spec)) + 1e-12
        band_200_3000 = float(np.sum(spec[(freqs >= 200.0) & (freqs <= 3000.0)])) / total_energy
        band_low = float(np.sum(spec[(freqs >= 200.0) & (freqs < 1000.0)])) / total_energy
        band_high = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 3000.0)])) / total_energy

        self.assertGreater(band_200_3000, 0.65)
        self.assertGreater(band_low, 0.10)
        self.assertGreater(band_high, 0.10)
        self.assertLessEqual(float(np.max(np.abs(with_seeks))), 0.45 + 1e-6)

    def test_slice_waveform_min_duration_and_crossfade_loop(self):
        """slice_waveform odrzuca < 1.5 s i zapętla 1.5-3.0 s z crossfade bez zerowego paddingu."""
        self.assertAlmostEqual(MIN_AUDIO_DURATION, 1.5, places=6)
        self.assertAlmostEqual(CROSSFADE_MS, 20.0, places=6)

        for dur in (1.0, 1.4):
            t_short = np.linspace(0.0, dur, int(dur * TARGET_SR), endpoint=False)
            short_sig = (0.2 * np.sin(2.0 * np.pi * 120.0 * t_short)).astype(np.float32)
            self.assertEqual(slice_waveform(short_sig, sr=TARGET_SR, is_train=True), [])
            self.assertEqual(slice_waveform(short_sig, sr=TARGET_SR, is_train=False), [])

        t_mid = np.linspace(0.0, 2.0, 2 * TARGET_SR, endpoint=False)
        mid_sig = (0.2 * np.sin(2.0 * np.pi * 120.0 * t_mid)).astype(np.float32)
        for is_train in (True, False):
            chunks = slice_waveform(mid_sig, sr=TARGET_SR, is_train=is_train)
            self.assertEqual(len(chunks), 1)
            chunk = chunks[0]
            self.assertEqual(len(chunk), 3 * TARGET_SR)

            tail_rms = float(np.sqrt(np.mean(chunk[2 * TARGET_SR :] ** 2)))
            self.assertGreater(tail_rms, 0.05)

            splice_win = chunk[2 * TARGET_SR - 200 : 2 * TARGET_SR + 200]
            max_step = float(np.max(np.abs(np.diff(splice_win))))
            self.assertLess(max_step, 0.05)

        looped = loop_pad_with_crossfade(mid_sig, 3 * TARGET_SR, sr=TARGET_SR, crossfade_ms=CROSSFADE_MS)
        self.assertEqual(len(looped), 3 * TARGET_SR)


class TestDspAuditGuardFixes(unittest.TestCase):
    """Audyt 2026-12-16: M8 (crest względem szumu Gaussa) i M10 (stacjonarność f0 w wecie windage)."""

    N = 3 * TARGET_SR
    P_CLICK = np.array([0.05, 0.80, 0.10, 0.05], dtype=np.float32)  # beeping, clicking, normal, scratching

    def setUp(self):
        self.guard = DSPAdversarialGuard()
        self.t = np.arange(self.N) / float(TARGET_SR)

    def _gauss(self, fc, seed, rms=0.05):
        """Stacjonarny szum Gaussa: biały (fc=None) lub kształtu wentylatora (1-biegunowy dolnoprzepustowy, 1/f^2 nad fc)."""
        import scipy.signal as ss
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(self.N + 4096)
        if fc is None:
            y = w[4096:]
        else:
            a = float(np.exp(-2.0 * np.pi * fc / TARGET_SR))
            y = ss.lfilter([1.0], [1.0, -a], w)[4096:]
        return (rms * y / np.std(y)).astype(np.float32)

    def test_gaussian_crest_reference(self):
        """M8: próg impulsowy crest skaluje się z oczekiwanym maksimum szumu Gaussa sqrt(2 ln N) (~5.5 dla 66 150 próbek)."""
        from ml.dsp_adversarial_guard import gaussian_crest_reference, impulsive_crest_threshold
        self.assertAlmostEqual(gaussian_crest_reference(66150), 4.713, delta=0.01)
        self.assertAlmostEqual(impulsive_crest_threshold(66150), 5.5, delta=0.02)
        crests = [float(np.max(np.abs(y)) / np.sqrt(np.mean(y.astype(np.float64) ** 2)))
                  for y in (self._gauss(None, s) for s in range(200))]
        self.assertLess(float(np.mean(np.array(crests) >= impulsive_crest_threshold(self.N))), 0.02)

    def test_gaussian_noise_with_high_click_prob_vetoed(self):
        """M8: stacjonarny szum Gaussa (biały i kolorowy) przy p_click = 0.8 musi zostać zawetowany."""
        failures = []
        for fc in (None, 100.0, 150.0, 200.0, 300.0):
            for seed in range(10):
                y = self._gauss(fc, 1000 + seed)
                tensor = encode_audio_chunk(y, sr=TARGET_SR)
                new_p, _, reason = self.guard.protect_and_sanitize_predictions(self.P_CLICK, tensor, waveform=y)
                if new_p[CLASSES.index("clicking")] > 0.02:
                    failures.append((fc, seed, round(float(new_p[1]), 3)))
        self.assertEqual(failures, [], f"Szum Gaussa przepuszczony jako clicking: {failures}")

    def test_real_click_train_on_noise_not_vetoed(self):
        """M8: prawdziwe kliki (tłumione impulsy 3 kHz na szumie, crest ~7) nie mogą być wetowane, także pojedynczy klik."""
        k = np.arange(int(0.012 * TARGET_SR))
        click = np.exp(-k / (0.003 * TARGET_SR)) * np.sin(2.0 * np.pi * 3000.0 * k / TARGET_SR)
        for fc, single in ((None, False), (300.0, False), (150.0, False), (300.0, True)):
            y = self._gauss(fc, 7).astype(np.float64)
            rng = np.random.default_rng(8)
            pos = 30000 if single else 2000
            while pos + len(click) < self.N:
                y[pos:pos + len(click)] += 0.30 * click
                if single:
                    break
                pos += int(0.21 * TARGET_SR) + int(rng.integers(-400, 400))
            y = y.astype(np.float32)
            crest = float(np.max(np.abs(y)) / np.sqrt(np.mean(y.astype(np.float64) ** 2)))
            self.assertTrue(5.6 <= crest <= 10.0, f"fc={fc}: crest {crest:.2f} poza zakresem testu")
            tensor = encode_audio_chunk(y, sr=TARGET_SR)
            new_p, _, reason = self.guard.protect_and_sanitize_predictions(self.P_CLICK, tensor, waveform=y)
            self.assertGreaterEqual(float(new_p[CLASSES.index("clicking")]), 0.70,
                                    f"fc={fc} single={single} crest={crest:.2f}: {reason}")

    def test_fan_shaped_gaussian_noise_without_transients_is_fan(self):
        """M8: szum wentylatora (Gauss, 1/f^2) bez transjentów nie może być odrzucany z wentylatora tylko przez crest >= 4.2."""
        eligible = 0
        missed = []
        for seed in range(40):
            y = self._gauss(150.0, 2000 + seed)
            chunk, _ = DSPAdversarialGuard._sanitize_zero_mean(y)
            if DSPAdversarialGuard._count_transient_peaks(chunk) != 0:
                continue
            if DSPAdversarialGuard._compute_spectral_bands(chunk)["spectral_slope"] > -1.80:
                continue
            eligible += 1
            if not self.guard.is_aerodynamic_fan(None, waveform=y)[0]:
                crest = float(np.max(np.abs(chunk)) / np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                missed.append((seed, round(crest, 2)))
        self.assertGreaterEqual(eligible, 5, "Za mało okien spełniających warunki wstępne testu")
        self.assertEqual(missed, [], f"Okna wentylatora odrzucone (seed, crest): {missed}")

    def _windage(self, vib_dev_hz, vib_rate_hz):
        inst = 166.7 + vib_dev_hz * np.sin(2.0 * np.pi * vib_rate_hz * self.t)
        ph = 2.0 * np.pi * np.cumsum(inst) / TARGET_SR
        rng = np.random.default_rng(0)
        y = sum(a * np.sin(m * ph) for a, m in [(0.20, 1), (0.12, 2), (0.09, 3), (0.06, 4), (0.04, 5)])
        return (y + 0.01 * rng.standard_normal(self.N)).astype(np.float32)

    def test_enterprise_windage_requires_pitch_stationarity(self):
        """M10: weto windage 10k RPM wymaga stacjonarnego f0; vibrato +/-8 Hz z harmonicznymi nie jest windage."""
        steady = self._windage(0.0, 0.0)
        vibrato = self._windage(8.0, 0.5)
        self.assertTrue(self.guard.is_enterprise_spindle_windage(encode_audio_chunk(steady, sr=TARGET_SR), waveform=steady)[0])
        self.assertFalse(self.guard.is_enterprise_spindle_windage(encode_audio_chunk(vibrato, sr=TARGET_SR), waveform=vibrato)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
