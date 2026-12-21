"""
Testy poprawek o niskim priorytecie (TODO: prepare_audio_dataset L17, Ensemble, dsp_adversarial_guard,
raporty aplikacji przepięte na ml/app_parity). Bez treningu i bez GPU.

    .venv_rocm/bin/python -m unittest tests.test_low_priority_scripts
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "ml", PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ml.app_parity import diagnose_chunk_app_parity  # noqa: E402
from ml.dsp_adversarial_guard import CHUNK_SAMPLES, CLASSES, DSPAdversarialGuard  # noqa: E402
from ml.hdd_audio_encoder import TARGET_SR, encode_audio_chunk  # noqa: E402
from ml.model_cnn import FusedEnsemblePyTorch, build_hdd_cnn_model  # noqa: E402
from ml.prepare_audio_dataset import (  # noqa: E402
    categorize_real_files,
    load_independent_metadata,
    load_speech_rejected_ids,
)
import train_cnn  # noqa: E402
import train_ensemble  # noqa: E402

FAULT_PROBS = np.array([0.05, 0.85, 0.05, 0.05], dtype=np.float32)


def _noise(seconds: float, seed: int, amp: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(int(seconds * TARGET_SR))).astype(np.float32)


class TestPrepareAudioDataset(unittest.TestCase):

    def test_malformed_vad_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            vad = Path(tmp) / "speech_vad_results.json"
            vad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_speech_rejected_ids(vad)

            raw = Path(tmp) / "raw"
            (raw / "freesound_hdd").mkdir(parents=True)
            (raw / "freesound_hdd" / "speech_vad_results.json").write_text("[1, 2", encoding="utf-8")
            existing = Path(tmp) / "cat" / "clicking" / "keep.wav"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"x")
            with self.assertRaises(RuntimeError):
                categorize_real_files(raw_dir=raw, output_dir=Path(tmp) / "cat")
            self.assertTrue(existing.exists(), "output_dir skasowany przed walidacją metadanych (M3)")

    def test_vad_ids_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            vad = Path(tmp) / "v.json"
            vad.write_text(json.dumps({
                "111": {"file": "freesound_111_talk.wav", "speech_pct": 40.0},
                "222": {"file": "freesound_222_hdd.wav", "speech_pct": 0.0},
                "333": {"speech_pct": 9.0},
            }), encoding="utf-8")
            self.assertEqual(load_speech_rejected_ids(vad), {"freesound:111", "freesound:333"})
            self.assertEqual(load_speech_rejected_ids(Path(tmp) / "missing.json"), set())

    def test_category_hint_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "metadata.json"
            meta.write_text(json.dumps({
                "a": {"file": "a.wav", "category_hint": "clicking"},
                "b": {"file": "b.wav", "category_hint": None},
            }), encoding="utf-8")
            self.assertEqual(load_independent_metadata(meta), {"a.wav": "clicking"})

            meta.write_text(json.dumps({"c": {"file": "c.wav", "category_hint": "clickin"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_independent_metadata(meta)

            meta.write_text("{", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_independent_metadata(meta)

    def test_rejected_ids_blocked_in_every_directory(self):
        """ID z VAD (mowa) i z known_ood_non_acoustic są blokowane także w kopiach w innych katalogach."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            fs_dir, harv = raw / "freesound_hdd", raw / "harvested_archive"
            fs_dir.mkdir(parents=True)
            harv.mkdir(parents=True)
            (fs_dir / "speech_vad_results.json").write_text(json.dumps(
                {"999001": {"file": "freesound_999001_orig.wav", "speech_pct": 50.0}}), encoding="utf-8")
            sf.write(str(harv / "freesound_999001_renamed_click.wav"), _noise(2.0, 1), TARGET_SR)
            # 15328 jest w known_ood_non_acoustic pod inną nazwą pliku
            sf.write(str(harv / "freesound_15328_copy_click.wav"), _noise(3.0, 2), TARGET_SR)
            sf.write(str(harv / "kept_click.wav"), _noise(5.0, 3), TARGET_SR)

            cat = Path(tmp) / "cat"
            summary = categorize_real_files(raw_dir=raw, output_dir=cat)
            self.assertEqual(summary["errors"], [])
            self.assertEqual(sorted(p.name for p in cat.rglob("*.wav")), ["kept_click.wav"])
            self.assertEqual(summary["counts"]["clicking"], 1)

    def test_load_errors_counted_and_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            harv = raw / "harvested_archive"
            harv.mkdir(parents=True)
            (harv / "broken_click.wav").write_bytes(b"RIFF....not a wav at all")
            sf.write(str(harv / "good_click.wav"), _noise(2.0, 4), TARGET_SR)

            summary = categorize_real_files(raw_dir=raw, output_dir=Path(tmp) / "cat")
            self.assertEqual(len(summary["errors"]), 1)
            self.assertIn("broken_click.wav", summary["errors"][0])

            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "ml" / "prepare_audio_dataset.py"),
                 "--raw-dir", str(raw), "--output-dir", str(Path(tmp) / "cat2")],
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout[-2000:] + proc.stderr[-2000:])
            self.assertFalse(any((Path(tmp) / "cat2" / "normal").glob("synth_*.wav")))


class TestDspGuardInputs(unittest.TestCase):

    def setUp(self):
        self.guard = DSPAdversarialGuard()
        wave = 0.05 * np.random.default_rng(0).standard_normal(CHUNK_SAMPLES)
        wave[(np.arange(CHUNK_SAMPLES) % 5000) < 20] += 0.6  # krótkie impulsy (kliki)
        self.wave = wave.astype(np.float32)
        self.tensor = encode_audio_chunk(self.wave, sr=TARGET_SR, tensor_format="pytorch")

    def test_readonly_noncontiguous_tensor(self):
        hwc = np.ascontiguousarray(np.moveaxis(self.tensor, 0, -1))
        view = np.moveaxis(hwc, -1, 0)  # (3, 128, 259), niekontiguowy widok
        view.flags.writeable = False
        self.assertFalse(view.flags.c_contiguous)
        f_view = self.guard.compute_features(view)
        f_ref = self.guard.compute_features(self.tensor)
        self.assertEqual(f_view.keys(), f_ref.keys())
        for k in f_ref:
            self.assertAlmostEqual(f_view[k], f_ref[k], places=5)

    def test_permuted_classes_match_default(self):
        order = ["normal", "scratching", "beeping", "clicking"]
        p_default = FAULT_PROBS
        p_perm = np.array([p_default[CLASSES.index(c)] for c in order], dtype=np.float32)
        out_d, trig_d, _ = self.guard.protect_and_sanitize_predictions(p_default, self.tensor, waveform=self.wave)
        out_p, trig_p, _ = self.guard.protect_and_sanitize_predictions(
            p_perm, self.tensor, waveform=self.wave, classes=order)
        self.assertEqual(trig_d, trig_p)
        for c in CLASSES:
            self.assertAlmostEqual(float(out_d[CLASSES.index(c)]), float(out_p[order.index(c)]), places=6)

        silent = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        out_s, _, _ = self.guard.protect_and_sanitize_predictions(p_perm, self.tensor, waveform=silent, classes=order)
        self.assertEqual(int(np.argmax(out_s)), order.index("normal"))

        with self.assertRaises(ValueError):
            self.guard.protect_and_sanitize_predictions(p_perm, self.tensor, classes=["a", "b", "c", "d"])
        with self.assertRaises(ValueError):
            self.guard.protect_and_sanitize_predictions(np.ones(3, np.float32), self.tensor)

    def test_nonfinite_probs_zeroed(self):
        bad = np.array([np.nan, np.inf, 0.5, -np.inf], dtype=np.float32)
        out, _, _ = self.guard.protect_and_sanitize_predictions(bad, self.tensor, waveform=self.wave)
        self.assertTrue(np.all(np.isfinite(out)))
        out_t, _, _ = self.guard.protect_and_sanitize_predictions(torch.from_numpy(bad), self.tensor)
        self.assertTrue(np.all(np.isfinite(out_t)))
        np.testing.assert_array_equal(out_t, np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32))


def _fake_run_training_factory(calls):
    """Zastępuje train_cnn.run_training: zapisuje mały, poprawny checkpoint zamiast trenować."""
    def _fake(dataset_dir, output_dir, seed, overwrite, use_smpc=False, **kwargs):
        calls.append({"seed": seed, "use_smpc": use_smpc, "output_dir": Path(output_dir), **kwargs})
        torch.manual_seed(seed)
        model = build_hdd_cnn_model(num_classes=4, use_smpc_head=use_smpc)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "classes": list(CLASSES), "use_smpc": use_smpc,
                    "seed": seed}, Path(output_dir) / "best_hdd_cnn_model.pt")
    return _fake


class TestEnsemble(unittest.TestCase):

    def test_empty_or_duplicate_seeds_raise(self):
        with self.assertRaises(ValueError):
            train_ensemble.validate_seeds([])
        with self.assertRaises(ValueError):
            train_ensemble.validate_seeds([1, 1])
        self.assertEqual(train_ensemble.validate_seeds(None), train_ensemble.DEFAULT_SEEDS)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(train_cnn, "run_training") as rt:
            with self.assertRaises(ValueError):
                train_ensemble.run_ensemble_pipeline(Path(tmp), Path(tmp) / "out", seeds=[], train_kwargs={})
            rt.assert_not_called()

    def test_train_cnn_cli_defaults_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = train_cnn.run_training
            kw = train_ensemble.train_cnn_kwargs_from_argv(
                ["--dataset-dir", tmp, "--use-smpc", "--epochs", "3", "--smpc-margin", "0.2"])
            self.assertIs(train_cnn.run_training, original)
            self.assertTrue(kw["use_smpc"])
            self.assertEqual(kw["epochs"], 3)
            self.assertAlmostEqual(kw["smpc_margin"], 0.2)
            self.assertEqual(kw["min_bias_recordings"], 15)  # domyślna wartość CLI, nie funkcji (0)

    def test_use_smpc_passthrough_and_fused_metadata(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(train_cnn, "run_training", side_effect=_fake_run_training_factory(calls)), \
                mock.patch.object(train_ensemble, "evaluate_committee", return_value={"ok": True}):
            out = Path(tmp) / "ens"
            train_ensemble.run_ensemble_pipeline(
                Path(tmp), out, seeds=[5, 6], use_smpc=True, train_kwargs={"epochs": 1, "use_smpc": False})
            self.assertEqual([c["seed"] for c in calls], [5, 6])
            self.assertTrue(all(c["use_smpc"] for c in calls))
            self.assertEqual(calls[0]["epochs"], 1)
            self.assertEqual(calls[1]["hparams"]["seed"], 6)
            fused = torch.load(out / "fused_ensemble_model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(fused["seeds"], [5, 6])
            self.assertTrue(fused["use_smpc"])
            self.assertEqual([p.name for p in train_ensemble.sorted_member_paths(out)],
                             ["ensemble_model_1_seed_5.pt", "ensemble_model_2_seed_6.pt"])
            with self.assertRaises(FileExistsError):
                train_ensemble.run_ensemble_pipeline(Path(tmp), out, seeds=[5, 6], train_kwargs={})

    def test_fused_mismatch_detected(self):
        torch.manual_seed(0)
        members = [build_hdd_cnn_model(num_classes=4) for _ in range(2)]
        states = [{k: v.clone() for k, v in m.state_dict().items()} for m in members]
        fused_ckpt = {"state_dict": FusedEnsemblePyTorch(members).state_dict(), "seeds": [1, 2]}
        train_ensemble.verify_fused_matches_members(fused_ckpt, states, [1, 2])

        with self.assertRaises(ValueError):
            train_ensemble.verify_fused_matches_members(fused_ckpt, states, [2, 1])
        with self.assertRaises(ValueError):
            train_ensemble.verify_fused_matches_members(fused_ckpt, states[:1], [1])
        with self.assertRaises(ValueError):
            train_ensemble.verify_fused_matches_members(fused_ckpt, states[::-1], None)
        tampered = {k: v.clone() for k, v in fused_ckpt["state_dict"].items()}
        tampered["models.1.conv1_1.weight"] += 1e-3
        with self.assertRaises(ValueError):
            train_ensemble.verify_fused_matches_members({"state_dict": tampered}, states, None)

    def test_member_paths_sorted_numerically(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, s in ((10, 7), (2, 9), (1, 3)):
                (Path(tmp) / f"ensemble_model_{i}_seed_{s}.pt").touch()
            names = [p.name for p in train_ensemble.sorted_member_paths(Path(tmp))]
            self.assertEqual(names, ["ensemble_model_1_seed_3.pt", "ensemble_model_2_seed_9.pt",
                                     "ensemble_model_10_seed_7.pt"])


class TestAppPipelineReports(unittest.TestCase):
    """Raporty używają prawdziwej decyzji aplikacji (diagnose_chunk_app_parity).

    Oczekiwania liczone niezależnie (nie przez diagnose_chunk_app_parity): strażnik DSP zastąpiony
    przepustką, więc wynik okna zależy tylko od bramki ciszy (rawRms < 0.002 przed sourcePreGain) i progu
    P(fault) >= 0.70 dla FAULT_PROBS (0.95, clicking).
    """

    RAW_RMS_GATE = 0.002  # DspPhysicalGuard.java:305-321, surowy RMS przed sourcePreGain/Auto-Gain

    @staticmethod
    def _predict(_tensor):
        return FAULT_PROBS

    @staticmethod
    def _exact_rms_noise(target_rms: float, seed: int) -> np.ndarray:
        """Szum o zerowej średniej i dokładnie zadanym RMS (DC-removal w aplikacji go nie zmienia)."""
        x = np.random.default_rng(seed).standard_normal(CHUNK_SAMPLES)
        x -= x.mean()
        x *= target_rms / np.sqrt(np.mean(x ** 2))
        return x.astype(np.float32)

    @staticmethod
    def _passthrough_guard():
        guard = mock.Mock()
        guard.protect_and_sanitize_predictions.side_effect = (
            lambda probs, *a, **k: (np.asarray(probs, dtype=np.float32).copy(), False, "")
        )
        return guard

    def _make(self, mod, cls_name, pre_gain=1.0):
        with mock.patch.object(mod, "onnx_predictor", return_value=self._predict):
            return getattr(mod, cls_name)(Path("fake.onnx"), source_pre_gain=pre_gain)

    def _check(self, module_name, cls_name, method):
        mod = __import__(module_name)
        obj = self._make(mod, cls_name)

        # Ciche nagranie (rawRms 0.001): aplikacja je podbija (Auto-Gain), ale bramka ciszy działa na
        # surowym RMS przed wzmocnieniem, więc okno nie może być awarią.
        quiet = _noise(3.0, 11, amp=0.001)
        res = getattr(obj, method)(quiet)
        self.assertFalse(res["dsp_is_fault"])
        self.assertEqual(res["dsp_pred_class"], "normal")
        self.assertTrue(res["raw_is_fault"])

        # Granica bramki rawRms tuż poniżej / tuż powyżej 0.002, z sourcePreGain 1.0 (Auto-Gain podbija
        # oba do ~0.025) i 4.0 (RAW_MIC: po wzmocnieniu RMS ~0.008, więc bramka działa tylko na surowym RMS).
        for pre_gain in (1.0, 4.0):
            obj = self._make(mod, cls_name, pre_gain=pre_gain)
            obj.guard = self._passthrough_guard()
            for target in (0.0019, 0.0021):
                with self.subTest(pre_gain=pre_gain, raw_rms=target):
                    x = self._exact_rms_noise(target, seed=int(target * 1e5))
                    expected_gate = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) < self.RAW_RMS_GATE
                    self.assertEqual(expected_gate, target < self.RAW_RMS_GATE)
                    res = getattr(obj, method)(x)
                    self.assertAlmostEqual(res["rms"], target, places=6)
                    self.assertTrue(res["raw_is_fault"])
                    if "silence_gate" in res:  # simulate_full_pipeline nie eksportuje tego pola
                        self.assertEqual(res["silence_gate"], expected_gate)
                    if expected_gate:
                        np.testing.assert_array_equal(res["dsp_probs"], [0.0, 0.0, 1.0, 0.0])
                        self.assertFalse(res["dsp_is_fault"])
                        self.assertEqual(res["dsp_pred_class"], "normal")
                        self.assertIn("Silence gate", res["guard_reason"])
                    else:
                        np.testing.assert_allclose(res["dsp_probs"], FAULT_PROBS, atol=1e-6)
                        self.assertTrue(res["dsp_is_fault"])
                        self.assertEqual(res["dsp_pred_class"], "clicking")
            # Strażnik wołany tylko dla okien ponad bramką, na próbkach po wzmocnieniu z surowymi obok.
            calls = obj.guard.protect_and_sanitize_predictions.call_args_list
            self.assertEqual(len(calls), 1)
            kw = calls[0].kwargs
            raw = kw["pre_boost_waveform"]
            self.assertAlmostEqual(float(np.sqrt(np.mean(np.asarray(raw, np.float64) ** 2))), 0.0021, places=6)
            self.assertGreater(float(np.sqrt(np.mean(np.asarray(kw["waveform"], np.float64) ** 2))), 0.005)
        return self._make(mod, cls_name)

    def test_evaluate_app_pipeline_uses_app_parity(self):
        self._check("evaluate_app_pipeline_on_dataset", "AppPipelineTester", "evaluate_chunk")

    def test_simulate_full_pipeline_uses_app_parity(self):
        sim = self._check("simulate_full_pipeline_dataset", "FullPipelineSimulator", "process_and_classify_chunk")
        session = sim.simulate_session_recording(_noise(9.0, 13, amp=0.001), max_windows=5)
        self.assertFalse(session["is_final_dsp_fault"])


class TestSpeechVadBoundary(unittest.TestCase):
    """Odrzucenie źródła freesound z mową: speech_pct > 5.0 (ostro), 5.0 dokładnie zostaje."""

    def test_vad_5_percent_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            vad = Path(tmp) / "speech_vad_results.json"
            vad.write_text(json.dumps({
                "401": {"file": "freesound_401_a.wav", "speech_pct": 4.9},
                "402": {"file": "freesound_402_b.wav", "speech_pct": 5.0},
                "403": {"file": "freesound_403_c.wav", "speech_pct": 5.1},
                "404": {"file": "freesound_404_d.wav", "speech_pct": "5.01"},
                "405": {"file": "freesound_405_e.wav"},
            }), encoding="utf-8")
            self.assertEqual(load_speech_rejected_ids(vad), {"freesound:403", "freesound:404"})
            self.assertEqual(load_speech_rejected_ids(vad, max_speech_pct=4.95),
                             {"freesound:402", "freesound:403", "freesound:404"})


class TestAmbientHoldoutHygiene(unittest.TestCase):
    """Holdout „PC ambient”: wszystkie rozszerzenia audio i wykluczenie duplikatów MD5 z train."""

    def test_glob_all_extensions_and_md5_exclusion(self):
        import evaluate_app_pipeline_on_dataset as ev
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            hold, train = tmp / "holdout", tmp / "train"
            hold.mkdir()
            train.mkdir()
            sr = TARGET_SR
            sf.write(hold / "oe_pc_fan_a.wav", _noise(1.0, 1), sr)
            sf.write(hold / "oe_pc_fan_b.ogg", _noise(1.0, 2), sr)
            sf.write(hold / "oe_pc_fan_c.flac", _noise(1.0, 3), sr)
            (hold / "oe_pc_fan_notes.txt").write_text("x")
            sf.write(hold / "other.wav", _noise(1.0, 4), sr)
            # Kopia bajtowa pliku holdoutu pod inną nazwą w train.
            (train / "renamed.wav").write_bytes((hold / "oe_pc_fan_a.wav").read_bytes())
            sf.write(train / "unrelated.wav", _noise(1.0, 5), sr)

            found = ev.glob_audio(hold, "oe_pc_fan*")
            self.assertEqual([p.name for p in found],
                             ["oe_pc_fan_a.wav", "oe_pc_fan_b.ogg", "oe_pc_fan_c.flac"])
            self.assertEqual(ev.glob_audio(tmp / "missing"), [])

            kept, excluded = ev.exclude_training_duplicates(
                found, [train / "renamed.wav", train / "unrelated.wav", train / "gone.wav"])
            self.assertEqual([p.name for p in excluded], ["oe_pc_fan_a.wav"])
            self.assertEqual([p.name for p in kept], ["oe_pc_fan_b.ogg", "oe_pc_fan_c.flac"])

    def test_real_oe_pc_fan_sources_are_training_duplicates(self):
        import evaluate_app_pipeline_on_dataset as ev
        hold = ev.glob_audio(PROJECT_ROOT / "data" / "raw" / "outliers_oe", "oe_pc_fan*")
        train = ev.glob_audio(PROJECT_ROOT / "dataset_categorized" / "normal", "oe_pc_fan*")
        if not hold or not train:
            self.skipTest("brak data/raw/outliers_oe lub dataset_categorized/normal")
        kept, excluded = ev.exclude_training_duplicates(hold, train)
        self.assertEqual(len(excluded), len(hold))
        self.assertEqual(kept, [])

    def test_ambient_ogg_files_are_globbed(self):
        import evaluate_app_pipeline_on_dataset as ev
        amb = PROJECT_ROOT / "data" / "raw" / "computer_ambient"
        if not any(amb.glob("*.ogg")):
            self.skipTest("brak plików .ogg w computer_ambient")
        self.assertTrue(any(p.suffix == ".ogg" for p in ev.glob_audio(amb)))


if __name__ == "__main__":
    unittest.main()
