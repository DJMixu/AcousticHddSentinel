#!/usr/bin/env python3
"""Regresje audytu 2026-12-29: proweniencja CV, pamięć tensorów, dobór biasu, import z telefonu, cisza w sesji.

    python tests/test_audit_2026_12_29.py
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
import zipfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "ml", ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cross_validate as cv  # noqa: E402
import cv_analyze as cva  # noqa: E402
import evaluate_acceptance as ea  # noqa: E402
import import_phone_sessions as ips  # noqa: E402
import verify_binary_verdict_and_real_drives as gate  # noqa: E402
from ml.app_parity import early_stop_index, session_verdict  # noqa: E402
from ml.export_model import redact_home_paths  # noqa: E402

HDR = "file,class,drive,session,window,n_windows,gated,logit_beeping,logit_clicking,logit_normal,logit_scratching"


class TmpCase(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)


class TestCrossFit(TmpCase):
    def _variant(self, margins):
        """margins[k] = przewaga logitu clicking nad normal w foldzie k (2 zdrowe i 2 uszkodzone dyski na fold)."""
        v = self.tmp / "variant_X"
        for k, m in enumerate(margins):
            d = v / f"fold_{k}" / "seed_1"
            d.mkdir(parents=True)
            rows = [HDR]
            for i in range(2):
                for w in range(5):
                    rows.append(f"normal/n{k}{i}.wav,normal,n{k}{i},0,{w},5,0,-9,{m},0,-9")
                    rows.append(f"clicking/f{k}{i}.wav,clicking,f{k}{i},0,{w},5,0,-9,20,0,-9")
            (d / "session_logits.csv").write_text("\n".join(rows) + "\n")
        return v

    def test_bias_excludes_evaluated_fold(self):
        args = SimpleNamespace(target_fpr=.05, min_normal_drives=1, workers=1)
        out, _ = cva.test_scores_for_variant(self._variant([5.0, 0.0, 0.0]), args, None)
        scores, bias, _, _ = out["cnn"]
        self.assertGreater(bias["fold_1"], bias["fold_0"])  # głośny fold_0 nie wpływa na własny bias
        self.assertEqual(scores[(False, "n00")], 1.0)       # i dlatego daje fałszywy alarm
        self.assertEqual(scores[(True, "f10")], 1.0)

    def test_load_run_drops_single_window_tails(self):
        f = self.tmp / "l.csv"
        f.write_text("\n".join([HDR, "normal/a.wav,normal,d,0,0,1,0,1,1,1,1", "normal/a.wav,normal,d,1,0,1,0,2,2,2,2"]))
        meta, logits = cva.load_run(f)
        self.assertEqual([m[3] for m in meta], [0])
        self.assertEqual(logits.shape, (1, 4))

    def test_expected_seeds_match_variants(self):
        self.assertEqual({v: set(s) for v, s in cva.EXPECTED_SEEDS.items()},
                         {v: set(c["seeds"]) for v, c in cv.VARIANTS.items()})

    def test_ci_is_95_percent(self):
        x = [0.0] * 50 + [1.0] * 50
        for fn in (lambda r: cva.bootstrap(x, 4000, r), lambda r: ea.drive_bootstrap(x, 4000, r)):
            _, lo, hi = fn(np.random.default_rng(0))
            self.assertAlmostEqual(hi - lo, 2 * 1.96 * 0.05, delta=0.02)


class TestCvInputs(TmpCase):
    def _files(self, *names):
        for c in cv.CLASSES:
            (self.tmp / c).mkdir()
        for n in names:
            (self.tmp / n).touch()

    def test_list_files_uses_map_and_train_only(self):
        self._files("normal/aaa.wav", "normal/bbb.wav", "normal/synth_x.wav", "normal/oe_y.wav")
        m = {("normal", "aaa"): "drive:D", ("normal", "bbb"): "drive:D"}
        with mock.patch.object(cv, "CATEGORIZED", self.tmp), mock.patch.object(cv, "load_drive_map", lambda: m):
            f = {x["path"].name: x for x in cv.list_files()}
        self.assertEqual({f["aaa.wav"]["drive"], f["bbb.wav"]["drive"]}, {"drive:D"})
        self.assertEqual([f[n]["train_only"] for n in ("aaa.wav", "synth_x.wav", "oe_y.wav")], [False, True, True])

    def test_unmapped_recording_is_an_error(self):
        self._files("normal/aaa.wav")
        with mock.patch.object(cv, "CATEGORIZED", self.tmp), mock.patch.object(cv, "load_drive_map", lambda: {}), \
                self.assertRaises(SystemExit):
            cv.list_files()

    def test_session_logits_marks_silent_windows(self):
        import torch
        import model_cnn

        class M:
            def __init__(self, **k): self.normal_logit_bias = torch.zeros(1)
            def to(self, d): return self
            def load_state_dict(self, *a, **k): pass
            def eval(self): pass
            def __call__(self, x, return_logits): return torch.zeros(len(x), 4)

        noise = np.random.default_rng(0).normal(0, .1, cv.WIN).astype(np.float32)
        y = np.concatenate([np.zeros(cv.WIN, np.float32), noise])
        (self.tmp / "split_manifest.json").write_text(json.dumps(
            {"files": [{"file": "normal/a.wav", "class": "normal", "group_key": "d", "split": "test"}]}))
        with mock.patch("librosa.load", lambda *a, **k: (y, cv.TARGET_SR)), \
                mock.patch("torch.load", lambda *a, **k: {"state_dict": {}}), \
                mock.patch.object(model_cnn, "AcousticHddSentinelCNN", M), \
                mock.patch.object(cv, "encode_audio_chunk", lambda w, tensor_format: np.zeros((3, 2, 2), np.float32)):
            cv.session_logits(Path("w.pt"), self.tmp, self.tmp / "o.csv", "cpu")
        meta, _ = cva.load_run(self.tmp / "o.csv")
        self.assertEqual([m[6] for m in meta], [1, 0, 0])

    def test_cache_is_keyed_by_content_and_interrupted_encode_is_not_done(self):
        wav = self.tmp / "a.wav"

        def enc(path, cls, out, is_train):
            out.mkdir(parents=True)
            np.save(out / "a_chunk000.npy", np.zeros(1))
            if path.read_bytes() == b"boom":
                raise RuntimeError("przerwane")
            return 1

        with mock.patch.object(cv, "CACHE", self.tmp / "cache"), mock.patch.object(cv, "encode_file_to_dir", enc):
            wav.write_bytes(b"one")
            cv._encode_job((wav, "normal", "train"))
            first = cv.cached_tensors(wav, "normal", "train")
            wav.write_bytes(b"two")
            self.assertEqual(cv.cached_tensors(wav, "normal", "train"), [])
            cv._encode_job((wav, "normal", "train"))
            self.assertNotEqual(first, cv.cached_tensors(wav, "normal", "train"))
            wav.write_bytes(b"boom")
            with self.assertRaises(RuntimeError):
                cv._encode_job((wav, "normal", "train"))
            self.assertEqual(cv.cached_tensors(wav, "normal", "train"), [])

    def test_single_window_tail_is_dropped(self):
        sr = cv.TARGET_SR
        for fn in (cv.session_windows, ea.sessions_of):
            self.assertEqual([len(s) for s in fn(np.ones(12 * sr, np.float32))], [5])
            self.assertEqual([len(s) for s in fn(np.ones(4 * sr, np.float32))], [1])


class TestStaleRuns(TmpCase):
    def _train(self, *, meta_sha, files):
        fold = self.tmp / "folds" / "fold_0"
        fold.mkdir(parents=True)
        (fold / "split_manifest.json").write_text('{"files": []}')
        sha = hashlib.sha256((fold / "split_manifest.json").read_bytes()).hexdigest()
        run = self.tmp / "variant_A" / "fold_0" / f"seed_{cv.VARIANTS['A']['seeds'][0]}"
        run.mkdir(parents=True)
        for f in files:
            (run / f).write_text("x")
        (run / "run_meta.json").write_text(json.dumps({"split_manifest_sha256": meta_sha or sha}))
        ran = mock.Mock(side_effect=AssertionError("nie powinno liczyć od nowa"))
        args = Namespace(variant="A", repeat=0, device="cpu")
        with mock.patch.object(cv, "rep_paths", lambda r: (self.tmp / "folds", self.tmp, 0)), \
                mock.patch.object(cv, "N_FOLDS", 1), mock.patch.object(cv, "session_logits", ran), mock.patch.object(cv.subprocess, "run", ran), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            cv.cmd_train(args)
        return out.getvalue()

    def test_logits_from_other_manifest_rejected(self):
        with self.assertRaisesRegex(SystemExit, "z innego podziału"):
            self._train(meta_sha="0" * 64, files=["session_logits.csv"])

    def test_weights_without_logits_from_other_manifest_rejected(self):
        with self.assertRaisesRegex(SystemExit, "z innego podziału"):
            self._train(meta_sha="0" * 64, files=["best_hdd_cnn_model.pt"])

    def test_matching_run_skipped(self):
        self.assertIn("gotowe, pomijam", self._train(meta_sha=None, files=["session_logits.csv"]))


class TestSilenceInSession(unittest.TestCase):
    def test_silence_is_not_evidence_of_health(self):
        self.assertEqual(early_stop_index([0, 0, 0]), 2)
        self.assertIsNone(early_stop_index([0, 0, 0], silence=[True, False, False]))
        self.assertIsNone(early_stop_index([0], has_rotation=[True], silence=[True]))
        self.assertTrue(session_verdict([0, 0, 0, 1, 1], silence=[True, False, False, False, False]))

    def test_cv_analyze_passes_gate_flag(self):
        # 3 ciche okna, potem 2 okna awarii: sesja musi dojść do końca
        meta = [("clicking/a.wav", "clicking", "d", 0, w, 5, int(w < 3)) for w in range(5)]
        self.assertEqual(cva.drive_scores(meta, [0, 0, 0, 1, 1]), {(True, "d"): 1.0})


def _wav(seed):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(bytes([seed]) * 200)
    return f.getvalue()


def _meta(label, drive, ts, **k):
    return {"user_label": label, "drive_id": drive, "timestamp_ms": ts, "mic_type": "phone_builtin", **k}


class TestPhoneImport(TmpCase):
    def setUp(self):
        super().setUp()
        (self.tmp / "data").mkdir()
        self.map = self.tmp / "data" / "recording_drive_map.csv"
        self.map.write_text(",".join(ips.MAP_FIELDS) + "\nnormal/x.wav,normal,web,,d0,pewny,", encoding="utf-8")

    def _import(self, sessions, *extra):
        zp = self.tmp / "s.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for stem, (m, wav) in sessions.items():
                z.writestr(f"sessions/{stem}.session_raw.wav", wav)
                z.writestr(f"sessions/{stem}.session_raw.json", m if isinstance(m, str) else json.dumps(m))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ips.main([str(zp), "--root", str(self.tmp), *extra]), 0)
        return out.getvalue()

    def _files(self):
        return sorted(p.relative_to(self.tmp / "data").as_posix() for p in (self.tmp / "data").rglob("*.wav"))

    def test_spelling_variants_are_one_drive(self):
        self.assertEqual(ips.normalize_drive_id("seagate _500gb"), ips.normalize_drive_id("seagate_500gb"))
        self.assertEqual(ips.normalize_drive_id("żółty dysk"), ips.normalize_drive_id("zolty dysk"))
        out = self._import({"a": (_meta("normal", "dysk 1", 1), _wav(1)), "b": (_meta("normal", "dysk1", 2), _wav(2))})
        self.assertIn("tylko separatorami", out)
        self.assertEqual(len(self._files()), 1)

    def test_bad_entries_do_not_block_good_one_and_csv_rows_stay_separate(self):
        self._import({"a": ("{", _wav(1)), "b": ("[]", _wav(2)), "c": (_meta("normal", "d", float("nan")), _wav(3)),
                      "d": (_meta("normal", "d", 4), b"RIFF"), "e": (_meta("normal", "d", 5), _wav(5))},
                     "--holdout-fraction", "0")
        self.assertEqual(self._files(), ["raw/phone_sessions/normal/phone_d_5.wav"])
        self.assertEqual(self.map.read_text(encoding="utf-8").splitlines()[-1].split(",")[0], "normal/phone_d_5.wav")

    def test_changed_label_or_drive_is_reported(self):
        self._import({"a": (_meta("normal", "d", 1), _wav(1))})
        for m in (_meta("clicking", "d", 1), _meta("normal", "e", 1)):
            self.assertIn("KOREKTA niezastosowana", self._import({"a": (m, _wav(1))}))
        self.assertNotIn("KOREKTA", self._import({"a": (_meta("normal", "d", 1), _wav(1))}))

    def test_known_study_drive_never_goes_to_training(self):
        aliases = ROOT / "data" / "phone_drive_aliases.csv"
        (self.tmp / "data" / aliases.name).write_bytes(aliases.read_bytes())
        names = ["Seagate", "toshiba-p300", "WD", "HGST Travelstar"]
        self._import({f"s{i}": (_meta("normal", n, i), _wav(i)) for i, n in enumerate(names)}, "--holdout-fraction", "0")
        self.assertEqual(len(self._files()), 4)
        self.assertTrue(all(f.startswith("holdout_phone/") for f in self._files()))

    def test_quality_warning(self):
        self.assertIn("utracone audio", self._import({"a": (_meta("normal", "d", 1, lost_audio_ms=250), _wav(1))}))


class TestGateAndCard(unittest.TestCase):
    def test_gate_fails_without_data(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(gate.check_rate("x", 0, 0, 10, 0.05))
            self.assertTrue(gate.check_rate("x", 2, 20, 10, 0.05))
            self.assertEqual(gate.check_rate("x", 0, 20, 10, 0.05), [])

    def test_apk_model_card_matches_assets_and_has_no_home_path(self):
        assets = ROOT / "android" / "app" / "src" / "main" / "assets"
        text = (assets / "model_card.json").read_text(encoding="utf-8")
        self.assertNotIn("/home/", text)
        sums = json.loads(text)["artifact_sha256"]
        for key, name in (("onnx_fp32", "best_hdd_cnn_model.onnx"), ("onnx_int8", "best_hdd_cnn_model_int8.onnx")):
            self.assertEqual(hashlib.sha256((assets / name).read_bytes()).hexdigest(), sums[key], name)
        self.assertEqual(redact_home_paths('"/home/user/a/b"'), '"~/a/b"')


class TestGuardEvidence(unittest.TestCase):
    """Ablacja CV liczy cechy strażnika raz; decyzja z gotowych cech musi być identyczna z publiczną metodą."""

    def test_cached_evidence_gives_same_decision_for_every_rule_and_bias(self):
        from ml.dsp_adversarial_guard import DSPAdversarialGuard
        from ml.hdd_audio_encoder import encode_audio_chunk
        t = np.arange(66150) / 22050
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(66150)
        signals = [0.02 * noise, 0.2 * np.sin(2 * np.pi * 100 * t) + 0.005 * noise, 0.2 * np.sin(2 * np.pi * 3000 * t),
                   sum(a * np.sin(2 * np.pi * 120 * m * t) for m, a in ((1, .3), (2, .2), (3, .1))) + 0.01 * noise,
                   1e-4 * noise]
        probs = [np.eye(4)[k] * 0.7 + 0.075 for k in range(4)] + [np.array([np.nan, 0.5, 0.2, 0.3])]
        n_triggered = 0
        for y in signals:
            y = y.astype(np.float32)
            x = encode_audio_chunk(y, tensor_format="pytorch")
            ev = DSPAdversarialGuard().compute_evidence(x, waveform=y)
            for rule in ((),) + tuple((r,) for r in DSPAdversarialGuard.ABLATABLE_RULES):
                g = DSPAdversarialGuard(disabled_rules=rule)
                for p in probs:
                    a, b = g.sanitize_with_evidence(p, ev), g.protect_and_sanitize_predictions(p, x, waveform=y)
                    np.testing.assert_array_equal(a[0], b[0])
                    self.assertEqual(a[1:], b[1:])
                    n_triggered += a[1]
        self.assertGreater(n_triggered, 20)

    def test_missing_windage_evidence_is_an_error(self):
        from ml.dsp_adversarial_guard import DSPAdversarialGuard
        g = DSPAdversarialGuard()
        ev = g.compute_evidence(np.zeros((3, 128, 259), np.float32), with_windage=False)
        with self.assertRaisesRegex(ValueError, "windage"):
            g.sanitize_with_evidence([0.1, 0.1, 0.1, 0.7], ev)


class TestSilentSubwindow(unittest.TestCase):
    def test_digital_gap_does_not_confirm_rotation(self):
        from ml.rpm_harmonics_analyzer import analyze_frequency_peaks
        t = np.arange(66150) / 22050
        y = sum(a * np.sin(2 * np.pi * 120 * m * t) for m, a in ((1, .35), (2, .2), (3, .12)))
        y = (y + 0.01 * np.random.default_rng(1).standard_normal(66150)).astype(np.float32)
        for scale in (1.0, 0.02):  # próg względny: ten sam wynik po zmianie wzmocnienia
            self.assertTrue(analyze_frequency_peaks(y * scale)["has_rotation"])
            for start in (0.0, 1.41):
                g = y * scale
                a = int(start * 22050)
                g[a:a + 4410] = 0.0
                self.assertFalse(analyze_frequency_peaks(g)["has_rotation"], (scale, start))


class TestBiasPerDrive(TmpCase):
    def _dataset(self):
        """Dysk 'duzy' ma 2 nagrania i 8 dobrych okien, dysk 'maly' 1 nagranie i 2 złe okna."""
        files, paths, labels = [], [], []
        for rec, drive, n in (("a1", "drive:duzy", 4), ("a2", "drive:duzy", 4), ("b_v1", "drive:maly", 2)):
            files.append({"file": f"normal/{rec}.wav", "class": "normal", "split": "validate", "group_key": drive})
            for i in range(n):
                paths.append(self.tmp / "validate" / "normal" / f"{rec}_chunk{i:03d}.npy")
                labels.append(2)
        (self.tmp / "split_manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        return paths, labels

    def test_fpr_and_minimum_count_use_drives(self):
        import torch
        from ml.dataset_pytorch import calibrate_normal_logit_bias, drive_keys_for_npy
        from ml.train_cnn import check_bias_calibration_feasible
        paths, labels = self._dataset()
        self.assertEqual(sorted(set(drive_keys_for_npy(paths))), ["drive:duzy", "drive:maly"])

        class DS(torch.utils.data.Dataset):
            file_paths = paths

            def __init__(self):
                self.labels = labels

            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                return torch.tensor([0., 0., 9., 0.] if i < 8 else [9., 0., 0., 0.]), labels[i]

        class Fixed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("normal_logit_bias", torch.zeros(1))
                self.w = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x, return_logits=False):
                return x

        kw = dict(target_val_fpr=0.25, min_bias=0.0, max_bias=0.0, device="cpu")
        loader = torch.utils.data.DataLoader(DS(), batch_size=3)
        with contextlib.redirect_stdout(io.StringIO()), self.assertWarns(RuntimeWarning):
            st = calibrate_normal_logit_bias(Fixed(), loader, **kw)
        # po oknach 2/10 = 20% (cel spełniony), po dyskach (0% + 100%) / 2 = 50% (niespełniony)
        self.assertAlmostEqual(st["val_fpr_windows"], 0.2)
        self.assertAlmostEqual(st["val_fpr"], 0.5)
        self.assertEqual((st["fpr_unit"], st["target_met"]), ("drive", False))
        with self.assertRaisesRegex(ValueError, "2 < 3"):  # 3 nagrania, ale tylko 2 dyski
            calibrate_normal_logit_bias(Fixed(), loader, min_normal_recordings=3, **kw)
        classes = ["beeping", "clicking", "normal", "scratching"]
        self.assertEqual(check_bias_calibration_feasible(DS(), classes, 0.09, 2), 2)
        with self.assertRaisesRegex(ValueError, "2 < --min-bias-recordings 3"):
            check_bias_calibration_feasible(DS(), classes, 0.09, 3)


class TestDriveMapDraft(TmpCase):
    def test_regenerated_draft_keeps_approved_drives(self):
        import csv
        import build_drive_map as bdm
        if not bdm.CATEGORIZED.is_dir():
            self.skipTest("brak dataset_categorized")
        out = self.tmp / "draft.csv"
        with mock.patch.object(bdm, "OUT", out), mock.patch.object(bdm, "PROJECT_ROOT", self.tmp), \
                contextlib.redirect_stdout(io.StringIO()):
            bdm.main()

        def ids(p):
            with open(p, newline="", encoding="utf-8") as fh:
                return {r["plik"]: r["drive_id"] for r in csv.DictReader(fh)}
        approved, draft = ids(ROOT / "data" / "recording_drive_map.csv"), ids(out)
        self.assertEqual({k: (approved[k], v) for k, v in draft.items() if k in approved and approved[k] != v}, {})


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
