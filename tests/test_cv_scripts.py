"""
Testy kodu walidacji krzyżowej: scripts/cross_validate.py i scripts/evaluate_acceptance.py
(TODO.md: "kod CV nie ma testów"). Małe sfabrykowane dane, bez GPU, bez treningu.

    python tests/test_cv_scripts.py

Dobór biasu cross-fit jest w scripts/cv_analyze.py (testy: tests/test_cv_analyze.py); cross_validate.py
tylko zeruje normal_logit_bias przed zapisem logitów, więc tutaj go nie testujemy.
"""

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "ml", PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cross_validate as cv  # noqa: E402
import evaluate_acceptance as ea  # noqa: E402

SR = cv.TARGET_SR


def _noise(n_samples: int, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(n_samples) * 0.1).astype(np.float32)


class _ImmediateExecutor:
    """Zastępuje ProcessPoolExecutor w cmd_prepare (bez kodowania audio)."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, jobs, chunksize=1):
        return [None for _ in jobs]


def _fabricated_files():
    """48 dysków, każdy z 2-3 nagraniami o RÓŻNYCH nazwach; dwa dyski nagrane w dwóch klasach; 2 pliki train-only."""
    files = []
    classes = ["beeping", "clicking", "normal", "scratching"]
    for i in range(48):
        cls = classes[i % 4]
        drive = f"drive_{i:02d}"
        for j in range(2 + i % 2):
            files.append({"path": Path(f"/fake/{cls}/rec_{i}_{j}_{'xyz'[j]}.wav"), "cls": cls,
                          "drive": drive, "train_only": False})
    # ten sam dysk w dwóch klasach (inna nazwa pliku) -> musi trafić do jednego foldu
    files.append({"path": Path("/fake/clicking/other_name_a.wav"), "cls": "clicking", "drive": "drive_02",
                  "train_only": False})
    files.append({"path": Path("/fake/scratching/other_name_b.wav"), "cls": "scratching", "drive": "drive_06",
                  "train_only": False})
    files.append({"path": Path("/fake/normal/synth_x.wav"), "cls": "normal", "drive": "synth_x",
                  "train_only": True})
    files.append({"path": Path("/fake/normal/oe_y.wav"), "cls": "normal", "drive": "oe_y", "train_only": True})
    return files


class TestFoldAssignment(unittest.TestCase):
    def test_stratified_group_split_partitions_drives(self):
        files = _fabricated_files()
        real = [f for f in files if not f["train_only"]]
        strata = cv.group_strata(real)
        drives = {f["drive"] for f in real}
        folds = cv.stratified_group_split(drives, strata, cv.N_FOLDS, cv.CV_SEED)
        self.assertEqual(len(folds), cv.N_FOLDS)
        seen = Counter(d for fold in folds for d in fold)
        self.assertEqual(set(seen), drives, "każdy dysk musi być w jakimś foldzie")
        self.assertTrue(all(c == 1 for c in seen.values()), f"dysk w kilku foldach: {seen}")

    def test_group_strata_prefers_majority_class(self):
        files = [{"drive": "d", "cls": "clicking"}, {"drive": "d", "cls": "clicking"},
                 {"drive": "d", "cls": "normal"}]
        self.assertEqual(cv.group_strata(files), {"d": "clicking"})

    def _run_prepare(self, tmp: Path):
        captured = {}

        def fake_write(fold_dir, manifest, ratios, seed):
            captured[Path(fold_dir).name] = list(manifest)

        with mock.patch.object(cv, "list_files", _fabricated_files), \
                mock.patch.object(cv, "rep_paths", lambda r: (tmp / "folds", tmp, cv.CV_SEED)), \
                mock.patch.object(cv, "cached_tensors", lambda *a: []), \
                mock.patch.object(cv, "ProcessPoolExecutor", _ImmediateExecutor), \
                mock.patch.object(cv, "write_split_manifest", fake_write), \
                mock.patch("builtins.print"):
            cv.cmd_prepare(Namespace(repeat=0, workers=1))
        return captured

    def test_cmd_prepare_no_drive_in_two_folds_or_splits(self):
        with tempfile.TemporaryDirectory() as td:
            captured = self._run_prepare(Path(td))
        self.assertEqual(len(captured), cv.N_FOLDS)
        test_fold_of = defaultdict(set)
        for fold, manifest in captured.items():
            split_of = defaultdict(set)
            for m in manifest:
                split_of[m["group_key"]].add(m["split"])
                if m["split"] == "test":
                    test_fold_of[m["group_key"]].add(fold)
            for drive, splits in split_of.items():
                self.assertEqual(len(splits), 1, f"{fold}: dysk {drive} w kilku splitach {splits}")
            # train-only (synth_/oe_) nigdy poza train
            for m in manifest:
                if Path(m["file"]).name.startswith(cv.TRAIN_ONLY_PREFIXES):
                    self.assertEqual(m["split"], "train")
            self.assertTrue(any(m["split"] == "validate" for m in manifest), f"{fold}: brak inner-val")
        real_drives = {f["drive"] for f in _fabricated_files() if not f["train_only"]}
        self.assertEqual(set(test_fold_of), real_drives, "każdy dysk real raz w test")
        for drive, folds in test_fold_of.items():
            self.assertEqual(len(folds), 1, f"dysk {drive} w test w kilku foldach: {folds}")

    def test_multi_class_drive_kept_together(self):
        with tempfile.TemporaryDirectory() as td:
            captured = self._run_prepare(Path(td))
        for fold, manifest in captured.items():
            splits = {m["split"] for m in manifest if m["group_key"] == "drive_02"}
            self.assertEqual(len(splits), 1, f"{fold}: drive_02 (2 klasy, różne nazwy) rozdzielony: {splits}")


class TestSessionWindows(unittest.TestCase):
    def _check(self, fn):
        self.assertEqual(cv.SESSION, int(9.0 * SR))
        self.assertEqual(cv.WIN, int(3.0 * SR))
        self.assertEqual(cv.STEP, int(1.5 * SR))
        y = np.arange(cv.SESSION, dtype=np.float32)
        sessions = fn(y)
        self.assertEqual(len(sessions), 1)
        wins = sessions[0]
        self.assertEqual(len(wins), 5)
        starts = [int(w[0]) for w in wins]
        self.assertEqual(starts, [k * cv.STEP for k in range(5)], "okna co 1.5 s")
        self.assertTrue(all(len(w) == cv.WIN for w in wins))
        # 18 s -> 2 sesje po 5 okien, druga zaczyna się od 9 s
        two = fn(np.arange(2 * cv.SESSION, dtype=np.float32))
        self.assertEqual([len(s) for s in two], [5, 5])
        self.assertEqual(int(two[1][0][0]), cv.SESSION)
        # nagranie krótsze niż 3 s -> 1 sesja z 1 oknem (loop-pad)
        short = fn(_noise(SR))
        self.assertEqual(len(short), 1)
        self.assertEqual(len(short[0]), 1)
        self.assertEqual(len(short[0][0]), cv.WIN)

    def test_cross_validate_session_windows(self):
        self._check(cv.session_windows)

    def test_evaluate_acceptance_sessions_of(self):
        self._check(ea.sessions_of)

    def test_both_scripts_share_constants(self):
        for name in ("WIN", "STEP", "MAX_WINDOWS", "SESSION"):
            self.assertEqual(getattr(cv, name), getattr(ea, name), name)


class _FakeModel:
    """Zwraca kolejne wektory P(fault) per okno; normal = indeks 2."""

    def __init__(self, p_fault_per_call):
        self.queue = list(p_fault_per_call)

    def __call__(self, x):
        p = np.asarray(self.queue.pop(0), dtype=np.float32)
        assert len(p) == x.shape[0]
        probs = np.zeros((len(p), 4), dtype=np.float32)
        probs[:, 2] = 1.0 - p
        probs[:, 1] = p
        return torch.from_numpy(probs)


class TestSessionRule(unittest.TestCase):
    """Reguła sesji w evaluate_acceptance.main: awaria, gdy >= 2 z 5 okien ma P(fault) >= 0.70."""

    def _run_main(self, p_fault_per_session, cls="clicking", n_samples=None):
        n = len(p_fault_per_session)
        y = _noise(n_samples if n_samples is not None else n * cv.SESSION)
        model = _FakeModel(p_fault_per_session)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            argv = ["evaluate_acceptance.py", "--weights", "x.pt", "--out", str(out), "--bootstrap", "10",
                    "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(ea, "load_model", lambda *a: (model, {})), \
                    mock.patch.object(ea, "manifest_items", lambda *a: [(Path(f"{cls}_a.wav"), cls, "d1")]), \
                    mock.patch.object(ea.librosa, "load", lambda *a, **k: (y, SR)), \
                    mock.patch.object(ea, "encode_audio_chunk",
                                      lambda w, tensor_format=None: np.zeros((3, 4, 4), np.float32)), \
                    mock.patch("builtins.print"):
                ea.main()
            report = json.loads(out.read_text())
        self.assertEqual(model.queue, [], "model wywołany raz na sesję")
        return report["recordings"][0]

    def test_one_of_five_is_not_fault(self):
        rec = self._run_main([[0.95, 0.1, 0.1, 0.1, 0.1]])
        self.assertEqual((rec["sessions"], rec["flagged"]), (1, 0))

    def test_two_of_five_is_fault(self):
        rec = self._run_main([[0.1, 0.70, 0.1, 0.1, 0.71]])
        self.assertEqual((rec["sessions"], rec["flagged"]), (1, 1))

    def test_threshold_boundary(self):
        rec = self._run_main([[0.6999, 0.6999, 0.6999, 0.1, 0.1], [0.70, 0.70, 0.0, 0.0, 0.0]])
        self.assertEqual((rec["sessions"], rec["flagged"]), (2, 1))

    def test_short_recording_single_window_no_one_of_one_rule(self):
        # wspólna reguła app_parity.session_verdict: brakujące okna = cisza, 1 okno nigdy nie daje awarii
        rec = self._run_main([[0.9]], n_samples=SR)
        self.assertEqual((rec["sessions"], rec["flagged"]), (1, 0))

    def test_healthy_consensus_early_stop(self):
        # 3 sprawne okna (P(normal) >= 0.70) -> aplikacja kończy skan przed 2 oknami awarii
        rec = self._run_main([[0.1, 0.1, 0.1, 0.9, 0.9]])
        self.assertEqual((rec["sessions"], rec["flagged"]), (1, 0))

    def test_silent_windows_are_gated(self):
        # cisza (RMS < 0.002) -> P(fault) = 0 mimo wysokiego wyniku modelu
        n = cv.SESSION
        y = np.zeros(n, dtype=np.float32)
        model = _FakeModel([[0.99] * 5])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            argv = ["evaluate_acceptance.py", "--weights", "x.pt", "--out", str(out), "--bootstrap", "10",
                    "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(ea, "load_model", lambda *a: (model, {})), \
                    mock.patch.object(ea, "manifest_items", lambda *a: [(Path("a.wav"), "clicking", "d1")]), \
                    mock.patch.object(ea.librosa, "load", lambda *a, **k: (y, SR)), \
                    mock.patch.object(ea, "encode_audio_chunk",
                                      lambda w, tensor_format=None: np.zeros((3, 4, 4), np.float32)), \
                    mock.patch("builtins.print"):
                ea.main()
            rec = json.loads(out.read_text())["recordings"][0]
        self.assertEqual(rec["flagged"], 0)


class _RecordingRng:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.calls = []

    def integers(self, low, high, size):
        self.calls.append((low, high, size))
        return self.rng.integers(low, high, size=size)


class TestDriveBootstrap(unittest.TestCase):
    def test_resample_length_equals_number_of_drives(self):
        scores = [0.0, 1.0, 0.5, 0.25, 1.0, 0.0, 0.0]
        rng = _RecordingRng()
        mean, lo, hi = ea.drive_bootstrap(scores, 200, rng)
        self.assertEqual(rng.calls, [(0, len(scores), (200, len(scores)))])
        self.assertAlmostEqual(mean, float(np.mean(scores)))
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_constant_scores_give_degenerate_ci(self):
        self.assertEqual(ea.drive_bootstrap([0.2] * 5, 100, np.random.default_rng(1)), (0.2, 0.2, 0.2))

    def test_empty_gives_nan(self):
        self.assertTrue(all(np.isnan(v) for v in ea.drive_bootstrap([], 10, np.random.default_rng(0))))

    def test_main_weights_drives_equally(self):
        # dysk d1: 3 sesje (wszystkie awaria), dysk d2: 1 sesja (brak) -> czułość 0.5 (nie 0.75)
        y1 = _noise(3 * cv.SESSION)
        y2 = _noise(cv.SESSION, seed=1)
        model = _FakeModel([[0.9] * 5] * 3 + [[0.0] * 5])
        items = [(Path("a.wav"), "clicking", "d1"), (Path("b.wav"), "scratching", "d2")]
        audio = {"a.wav": y1, "b.wav": y2}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            argv = ["evaluate_acceptance.py", "--weights", "x.pt", "--out", str(out), "--bootstrap", "50",
                    "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(ea, "load_model", lambda *a: (model, {})), \
                    mock.patch.object(ea, "manifest_items", lambda *a: items), \
                    mock.patch.object(ea.librosa, "load", lambda p, **k: (audio[Path(p).name], SR)), \
                    mock.patch.object(ea, "encode_audio_chunk",
                                      lambda w, tensor_format=None: np.zeros((3, 4, 4), np.float32)), \
                    mock.patch("builtins.print"):
                ea.main()
            report = json.loads(out.read_text())
        self.assertEqual(report["fault"]["drives"], 2)
        self.assertEqual(report["fault"]["sessions"], 4)
        self.assertAlmostEqual(report["fault"]["sensitivity"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
