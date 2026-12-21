"""Killing tests for guard detectors (TODO: one positive + one negative case per detector).

Covers ml/dsp_adversarial_guard.py and ml/rpm_harmonics_analyzer.py: coil whine, city traffic,
clipping + smart bypass, pre-gain (pre_boost_waveform) clipping path, beeping veto under rotation,
mains hum 50/60 Hz, 10k/15k RPM combs (+ enterprise windage veto), sharpness path,
renormalization. Guard-level tests neutralize the other detectors and include an in-test
mutation check: disabling the tested detector must change the outcome.
Synthetic signals at 22050 Hz, seeded RNG.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ml.rpm_harmonics_analyzer as rha  # noqa: E402
from ml.dsp_adversarial_guard import CLASSES, DSPAdversarialGuard  # noqa: E402
from ml.hdd_audio_encoder import encode_audio_chunk  # noqa: E402

SR = 22050
N = 66150
T = np.arange(N) / SR
B, C, NO, S = (CLASSES.index(k) for k in ("beeping", "clicking", "normal", "scratching"))
OFF = (False, "")
ALL_DETECTORS = (
    "is_coil_whine",
    "is_aerodynamic_fan",
    "is_microphone_clipped_or_distorted",
    "is_city_traffic_noise",
    "is_enterprise_spindle_windage",
)


def rng(seed=0):
    return np.random.default_rng(seed)


def comb(f0, mults, amp=0.1, noise=0.01, seed=0):
    y = sum(amp / (i + 1) ** 0.3 * np.sin(2 * np.pi * f0 * m * T) for i, m in enumerate(mults))
    return (y + noise * rng(seed).standard_normal(N)).astype(np.float32)


def white(amp=0.05, seed=0):
    return (amp * rng(seed).standard_normal(N)).astype(np.float32)


def lowpassed_noise(cut=250.0, amp=0.1, seed=0):
    sos = signal.butter(6, cut, btype="low", fs=SR, output="sos")
    y = signal.sosfilt(sos, rng(seed).standard_normal(N))
    return (amp * y / np.std(y)).astype(np.float32)


def clipped_sine(f=440.0, gain=3.0, seed=0):
    y = gain * np.sin(2 * np.pi * f * T) + 0.01 * rng(seed).standard_normal(N)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def probs(b=0.05, c=0.05, n=0.1, s=0.8):
    p = np.zeros(4, dtype=np.float32)
    p[B], p[C], p[NO], p[S] = b, c, n, s
    return p / p.sum()


class _Base(unittest.TestCase):
    def setUp(self):
        self.g = DSPAdversarialGuard()

    def only(self, keep, extra_off=()):
        """Patch every detector except `keep` to return (False, '')."""
        ctx = []
        for name in ALL_DETECTORS:
            if name != keep or name in extra_off:
                ctx.append(mock.patch.object(DSPAdversarialGuard, name, return_value=OFF))
        return ctx

    def run_guard(self, patches, p, y, **kw):
        for c in patches:
            c.start()
        try:
            return self.g.protect_and_sanitize_predictions(p, encode_audio_chunk(y), waveform=y, **kw)
        finally:
            for c in patches:
                c.stop()


ROT_NONE = {"has_rotation": False, "has_stall_beep": False, "stall_beep_freq_hz": 0.0}


class TestCoilWhine(_Base):
    def test_positive_tone_detected_and_vetoes_scratching(self):
        y = (0.3 * np.sin(2 * np.pi * 4000 * T) + 0.001 * rng(1).standard_normal(N)).astype(np.float32)
        ok, reason = self.g.is_coil_whine(encode_audio_chunk(y))
        self.assertTrue(ok, self.g.compute_features(encode_audio_chunk(y)))
        self.assertIn("PWM", reason)
        out, trig, why = self.run_guard(self.only("is_coil_whine"), probs(), y, rpm_result=ROT_NONE)
        self.assertTrue(trig)
        self.assertAlmostEqual(float(out[S]), 0.01, places=5)
        self.assertIn("PWM", why)
        # mutation: coil whine disabled -> scratching survives
        out2, trig2, _ = self.run_guard(self.only(None), probs(), y, rpm_result=ROT_NONE)
        self.assertFalse(trig2)
        self.assertGreater(float(out2[S]), 0.5)

    def test_negative_white_noise(self):
        self.assertFalse(self.g.is_coil_whine(encode_audio_chunk(white(0.1, 2)))[0])


class TestCityTraffic(_Base):
    def test_positive_lowpassed_noise(self):
        y = lowpassed_noise(250.0, 0.1, 3)
        ok, reason = self.g.is_city_traffic_noise(None, waveform=y)
        self.assertTrue(ok)
        self.assertIn("City", reason)
        p = probs(s=0.3, n=0.6, c=0.05, b=0.05)  # scratching < 0.40 -> city veto
        out, trig, why = self.run_guard(self.only("is_city_traffic_noise"), p, y, rpm_result=ROT_NONE)
        self.assertTrue(trig)
        self.assertAlmostEqual(float(out[S] / out.sum()), float(out[S]), places=6)
        self.assertLess(float(out[S]), 0.02)
        self.assertIn("City", why)
        # mutation: city disabled -> scratching kept (clicking/beeping may still be vetoed by no-transient rule)
        out2, _, _ = self.run_guard(self.only(None), p, y, rpm_result=ROT_NONE)
        self.assertGreater(float(out2[S]), 0.2)

    def test_negative_white_noise(self):
        self.assertFalse(self.g.is_city_traffic_noise(None, waveform=white(0.1, 4))[0])

    def test_negative_silence_gate(self):
        y = lowpassed_noise(250.0, 0.001, 5)
        self.assertFalse(self.g.is_city_traffic_noise(None, waveform=y)[0])


class TestClippingAndSmartBypass(_Base):
    def test_positive_hard_clipped_sine(self):
        ok, reason = self.g.is_microphone_clipped_or_distorted(None, waveform=clipped_sine())
        self.assertTrue(ok)
        self.assertIn("clipping", reason)

    def test_negative_white_noise(self):
        self.assertFalse(self.g.is_microphone_clipped_or_distorted(None, waveform=white(0.2, 6))[0])

    def test_clip_veto_scratching_and_mutation(self):
        y = clipped_sine()
        out, trig, why = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), y, rpm_result=ROT_NONE)
        self.assertTrue(trig)
        self.assertLess(float(out[S]), 0.02)
        self.assertIn("clipping", why)
        out2, _, _ = self.run_guard(self.only(None), probs(), y, rpm_result=ROT_NONE)
        self.assertGreater(float(out2[S]), 0.5)

    def _impulsive_hf(self, seed=7):
        r = rng(seed)
        y = 0.02 * r.standard_normal(N)
        sos = signal.butter(4, 4000.0, btype="high", fs=SR, output="sos")
        y = signal.sosfilt(sos, y)
        for k in range(0, N - 200, 7000):
            y[k:k + 40] += 0.6 * r.standard_normal(40)
        return y.astype(np.float32)

    def test_smart_bypass_positive(self):
        """pre-boost clipped, boosted window impulsive + HF (crest>=4.5, HF>0.18) -> clip veto bypassed."""
        y = self._impulsive_hf()
        chunk = y - y.mean()
        crest = np.max(np.abs(chunk)) / np.sqrt(np.mean(chunk ** 2))
        hf = self.g._compute_spectral_bands(chunk)["high_freq_fraction"]
        self.assertGreaterEqual(crest, 4.5)
        self.assertGreater(hf, 0.18)
        out, _, _ = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), y,
                                   rpm_result=ROT_NONE, pre_boost_waveform=clipped_sine())
        self.assertGreater(float(out[S]), 0.5, "smart bypass must keep scratching")

    def test_smart_bypass_negative(self):
        """Same clipped pre-boost but low-crest boosted window -> clip veto applies."""
        y = white(0.05, 8)
        out, trig, why = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), y,
                                        rpm_result=ROT_NONE, pre_boost_waveform=clipped_sine())
        self.assertTrue(trig)
        self.assertLess(float(out[S]), 0.02)
        self.assertIn("clipping", why)


class TestPreGainPath(_Base):
    """pre_boost_waveform (raw samples before sourcePreGain/Auto-Gain) decides clipping."""

    def test_positive_clipped_raw_before_boost(self):
        y = white(0.05, 9)  # boosted window itself not clipped
        out, trig, why = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), y,
                                        rpm_result=ROT_NONE, pre_boost_waveform=clipped_sine())
        self.assertTrue(trig)
        self.assertIn("clipping", why)

    def test_negative_quiet_raw_while_boosted_is_clipped(self):
        boosted = clipped_sine()
        raw_quiet = (np.sin(2 * np.pi * 440 * T) * 0.001).astype(np.float32)  # rms < 0.002
        out, _, _ = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), boosted,
                                   rpm_result=ROT_NONE, pre_boost_waveform=raw_quiet)
        self.assertGreater(float(out[S]), 0.5)
        # without pre-boost, the boosted clipped window is vetoed (proves pre-boost path is what saved it)
        out2, trig2, _ = self.run_guard(self.only("is_microphone_clipped_or_distorted"), probs(), boosted,
                                        rpm_result=ROT_NONE)
        self.assertTrue(trig2)
        self.assertLess(float(out2[S]), 0.02)


class TestBeepingVetoUnderRotation(_Base):
    def test_positive_rotation_vetoes_beeping(self):
        y = white(0.05, 10)
        p = probs(b=0.8, c=0.05, n=0.1, s=0.05)
        rot = {"has_rotation": True, "has_stall_beep": False, "stall_beep_freq_hz": 0.0}
        out, trig, why = self.run_guard(self.only(None), p, y, rpm_result=rot)
        self.assertTrue(trig)
        self.assertAlmostEqual(float(out[B]), 0.01 / 1.0, places=4)
        self.assertIn("rotacja", why)
        self.assertGreater(float(out[NO]), 0.8)

    def test_negative_stall_tone_without_rotation_keeps_beeping(self):
        y = white(0.05, 11)
        p = probs(b=0.8, c=0.05, n=0.1, s=0.05)
        stall = {"has_rotation": False, "has_stall_beep": True, "stall_beep_freq_hz": 2000.0}
        out, _, _ = self.run_guard(self.only(None), p, y, rpm_result=stall)
        self.assertGreater(float(out[B]), 0.7)

    def test_end_to_end_comb_rotation_from_analyzer(self):
        y = comb(120.0, [1, 2, 3, 4, 5, 6], seed=12)
        res = rha.analyze_frequency_peaks(y)
        self.assertTrue(res["has_rotation"])
        self.assertEqual(res["detected_rpm"], "7200_rpm")
        p = probs(b=0.8, c=0.05, n=0.1, s=0.05)
        out, _, _ = self.run_guard(self.only(None), p, y)  # rpm_result computed internally
        self.assertLess(float(out[B]), 0.02)


class TestMainsHum(unittest.TestCase):
    def test_60hz_rejects_7200_comb(self):
        y = comb(120.0, [1, 2, 3, 4, 5, 6], seed=13) + (0.3 * np.sin(2 * np.pi * 60 * T)).astype(np.float32)
        self.assertNotEqual(rha.analyze_frequency_peaks(y)["detected_rpm"], "7200_rpm")
        with mock.patch.object(rha, "_is_mains_hum_confounder", return_value=False):
            self.assertEqual(rha.analyze_frequency_peaks(y)["detected_rpm"], "7200_rpm", "mutation check")

    def test_60hz_negative_comb_without_hum(self):
        self.assertEqual(rha.analyze_frequency_peaks(comb(120.0, [1, 2, 3, 4, 5, 6], seed=14))["detected_rpm"], "7200_rpm")

    def test_50hz_rejects_15k_comb(self):
        y = comb(250.0, [1, 2, 3, 4, 5, 6], seed=15)
        y = y + (0.3 * np.sin(2 * np.pi * 50 * T) + 0.2 * np.sin(2 * np.pi * 100 * T)).astype(np.float32)
        self.assertNotEqual(rha.analyze_frequency_peaks(y)["detected_rpm"], "15000_rpm")
        with mock.patch.object(rha, "_is_mains_hum_confounder", return_value=False):
            self.assertEqual(rha.analyze_frequency_peaks(y)["detected_rpm"], "15000_rpm", "mutation check")


class TestEnterpriseCombs(_Base):
    def test_10k_comb_detected(self):
        res = rha.analyze_frequency_peaks(comb(166.67, [1, 2, 3, 4, 5, 6], seed=16))
        self.assertEqual(res["detected_rpm"], "10000_rpm")
        self.assertEqual(res["rpm_nominal"], 10000)

    def test_15k_comb_detected(self):
        res = rha.analyze_frequency_peaks(comb(250.0, [1, 2, 3, 4, 5, 6], seed=17))
        self.assertEqual(res["detected_rpm"], "15000_rpm")

    def test_negative_noise_no_rotation(self):
        res = rha.analyze_frequency_peaks(white(0.05, 18))
        self.assertFalse(res["has_rotation"])
        self.assertIsNone(res["detected_rpm"])

    def test_windage_veto_positive_and_mutation(self):
        y = comb(166.67, [1, 2, 3, 4, 5, 6], seed=19)
        ok, reason = self.g.is_enterprise_spindle_windage(encode_audio_chunk(y), waveform=y)
        self.assertTrue(ok, self.g.compute_features(encode_audio_chunk(y)))
        self.assertRegex(reason, r"Enterprise 1\d{4} RPM")
        p = probs(s=0.8, b=0.05, c=0.05, n=0.1)
        out, trig, why = self.run_guard(self.only("is_enterprise_spindle_windage"), p, y)
        self.assertLess(float(out[S]), 0.02)
        self.assertIn("Windage", why)
        out2, _, _ = self.run_guard(self.only(None), p, y)
        self.assertGreater(float(out2[S]), 0.5)

    def test_windage_negative_noise(self):
        y = white(0.05, 20)
        self.assertFalse(self.g.is_enterprise_spindle_windage(encode_audio_chunk(y), waveform=y)[0])


class TestSharpnessPath(unittest.TestCase):
    """single_2nd_harmonic_comb: f0 + only the 2nd harmonic, gated by f0_sharpness >= 6."""

    def _spec(self, skirt_ratio):
        freqs = np.arange(0, 4097) * (SR / 8192.0)
        spec = np.full(freqs.shape, 1e-3)
        k0 = int(np.argmin(np.abs(freqs - 120.0)))
        spec[k0] = 1.0
        spec[k0 - 1] = spec[k0 + 1] = max(skirt_ratio, 0.3)
        spec[k0 - 2] = spec[k0 + 2] = skirt_ratio
        k2 = int(np.argmin(np.abs(freqs - 2 * freqs[k0])))
        spec[k2] = 0.5
        return freqs, spec

    def _eval(self, skirt_ratio):
        prof = rha.RPM_PROFILES["7200_rpm"]
        f, s = self._spec(skirt_ratio)
        return rha.evaluate_harmonic_comb(f, s, prof["f0"], prof["f_range"], prof["multipliers"],
                                          nominal_rpm=7200)

    def test_positive_sharp_f0_with_2nd_harmonic(self):
        r = self._eval(0.01)
        self.assertEqual(r["harmonics_matched"], 1)
        self.assertGreaterEqual(r["f0_sharpness"], 6.0)
        self.assertTrue(r["detected"])

    def test_negative_blunt_f0(self):
        r = self._eval(0.5)  # sharpness = 2 < 6
        self.assertEqual(r["harmonics_matched"], 1)
        self.assertLess(r["f0_sharpness"], 6.0)
        self.assertFalse(r["detected"])

    def test_end_to_end_two_sines(self):
        res = rha.analyze_frequency_peaks(comb(120.0, [1, 2], seed=21))
        self.assertEqual(res["detected_rpm"], "7200_rpm")
        self.assertEqual(res["rpm_details"]["harmonics_matched"], 1)


class TestRenormalization(_Base):
    def test_veto_moves_mass_to_normal_and_sums_to_one(self):
        y = white(0.05, 22)
        p = probs(b=0.5, c=0.05, n=0.25, s=0.2)  # clicking not > 0.05 -> only beeping veto
        rot = {"has_rotation": True, "has_stall_beep": False, "stall_beep_freq_hz": 0.0}
        out, trig, _ = self.run_guard(self.only(None), p, y, rpm_result=rot)
        self.assertTrue(trig)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=5)
        self.assertTrue(np.all(out >= 0))
        self.assertAlmostEqual(float(out[B]), 0.01, places=5)
        self.assertAlmostEqual(float(out[S]), float(p[S]), places=5)  # untouched class unchanged
        self.assertAlmostEqual(float(out[NO]), float(p[NO] + p[B] - 0.01), places=5)

    def test_unnormalized_input_renormalized(self):
        y = white(0.05, 23)
        p = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        p[B], p[NO], p[S], p[C] = 2.0, 1.0, 0.5, 0.04  # sum 3.54
        rot = {"has_rotation": True, "has_stall_beep": False, "stall_beep_freq_hz": 0.0}
        out, trig, _ = self.run_guard(self.only(None), p, y, rpm_result=rot)
        self.assertTrue(trig)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(out[NO]), (1.0 + 2.0 - 0.01) / 3.54, places=5)

    def test_negative_no_veto_returns_input(self):
        y = white(0.05, 24)
        p = probs(b=0.8, c=0.05, n=0.1, s=0.05)
        stall = {"has_rotation": False, "has_stall_beep": True, "stall_beep_freq_hz": 2000.0}
        # clicking 0.05 is not > 0.05, scratching 0.05 not > 0.05 -> no veto at all
        out, trig, why = self.run_guard(self.only(None), p, y, rpm_result=stall)
        self.assertFalse(trig)
        self.assertEqual(why, "")
        np.testing.assert_array_equal(out, p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
