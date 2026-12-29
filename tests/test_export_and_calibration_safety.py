#!/usr/bin/env python3
"""
Testy bezpieczeństwa kalibracji i eksportu (audyt 2026-12-16: M1, M5, M9, L19, L20).
Tylko CPU, małe tensory w katalogach tymczasowych.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.model_cnn import AcousticHddSentinelCNN  # noqa: E402
from ml.hdd_audio_encoder import SPLIT_MANIFEST_NAME, manifest_split_files, split_manifest_sha256  # noqa: E402
from ml import export_model  # noqa: E402

CLASSES = ["beeping", "clicking", "normal", "scratching"]
STALE_KEYS = ("val_loss_post_ood", "val_acc_post_ood", "val_macro_f1_post_ood")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dir_snapshot(d: Path):
    return {p.name: _sha(p) for p in sorted(Path(d).iterdir()) if p.is_file()}


def _make_encoded_dataset(root: Path, per_class: int = 2, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    files = []
    for split in ("train", "validate", "test"):
        for cls in CLASSES:
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                np.save(d / f"{cls}_{split}_{i}_chunk000.npy",
                        rng.standard_normal((128, 259, 3)).astype(np.float32))
                files.append({"file": f"{cls}/{cls}_{split}_{i}.wav", "class": cls, "split": split,
                              "group_key": f"drive_{cls}_{split}_{i}", "n_tensors": 1})
    manifest = {"version": 1, "seed": 42, "ratios": [0.68, 0.14, 0.18], "drive_map_sha256": None, "files": files}
    (root / SPLIT_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_checkpoint(path: Path, thresholds: float, manifest_sha=None, classes=CLASSES, with_stale=True):
    torch.manual_seed(0)
    model = AcousticHddSentinelCNN(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
    model.eval()
    model.fault_thresholds.fill_(thresholds)
    ckpt = {"state_dict": model.state_dict(), "classes": list(classes), "use_smpc": True}
    if manifest_sha is not None:
        ckpt["split_manifest_sha256"] = manifest_sha
    if with_stale:
        ckpt.update({k: 0.5 for k in STALE_KEYS})
    torch.save(ckpt, path)
    return path


class TestCalibrateAndEvaluate(unittest.TestCase):
    """Audyt M1."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.ds = _make_encoded_dataset(self.tmp / "dataset_encoded")
        self.out = self.tmp / "training_output"
        self.out.mkdir()
        (self.out / "test_evaluation_summary.json").write_text(
            json.dumps({"test_metrics": {"accuracy": 0.123}, "macro_f1": 0.456}), encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, weights: Path, *extra):
        import calibrate_and_evaluate as ce
        return ce.main(["--dataset-dir", str(self.ds), "--output-dir", str(self.out), "--weights", str(weights),
                        "--device", "cpu", "--no-export", "--min-bias-recordings", "0", *extra])

    def test_default_keeps_original_checkpoint_and_thresholds(self):
        # Progi = 0.65 = threshold_max: przy threshold_min = min(progi) wynik musi być identyczny.
        weights = _make_checkpoint(self.out / "best_hdd_cnn_model.pt", 0.65, split_manifest_sha256(self.ds))
        before = _sha(weights)
        info = self._run(weights)

        self.assertEqual(_sha(weights), before, "Wejściowy checkpoint został zmodyfikowany")
        rec = self.out / "best_hdd_cnn_model.recalibrated.pt"
        self.assertTrue(rec.is_file())
        self.assertAlmostEqual(info["threshold_min"], 0.65, places=6)
        new_ckpt = torch.load(rec, map_location="cpu", weights_only=True)
        np.testing.assert_allclose(new_ckpt["state_dict"]["fault_thresholds"].numpy(), [0.65] * 3, atol=1e-6)
        for k in STALE_KEYS:
            self.assertNotIn(k, new_ckpt)

        summary = json.loads((self.out / "test_evaluation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["test_metrics"], {"accuracy": 0.123})  # metryki treningowe zachowane
        self.assertEqual(summary["macro_f1"], 0.456)
        self.assertIn("recalibration", summary)
        self.assertEqual(summary["recalibration"]["output_weights"], str(rec))

    def test_default_threshold_min_is_checkpoint_min(self):
        weights = _make_checkpoint(self.out / "best_hdd_cnn_model.pt", 0.20, split_manifest_sha256(self.ds))
        info = self._run(weights)
        self.assertAlmostEqual(info["threshold_min"], 0.20, places=6)
        self.assertTrue(all(t >= 0.20 - 1e-6 for t in info["fault_thresholds_after"]))

    def test_manifest_hash_mismatch_raises(self):
        weights = _make_checkpoint(self.out / "best_hdd_cnn_model.pt", 0.65, "0" * 64)
        before = _sha(weights)
        with self.assertRaises(ValueError):
            self._run(weights)
        self.assertEqual(_sha(weights), before)
        self.assertFalse((self.out / "best_hdd_cnn_model.recalibrated.pt").exists())

    def test_legacy_checkpoint_requires_flag(self):
        weights = _make_checkpoint(self.out / "best_hdd_cnn_model.pt", 0.65, None)
        with self.assertRaises(RuntimeError):
            self._run(weights)
        self._run(weights, "--allow-legacy-split")
        self.assertTrue((self.out / "best_hdd_cnn_model.recalibrated.pt").is_file())


class TestManifestReaders(unittest.TestCase):
    """Audyt M5: skrypty ewaluacyjne czytają manifest i odmawiają przy złym hashu."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.ds = _make_encoded_dataset(self.tmp / "enc")
        self.cat = self.tmp / "categorized"
        self.sha = split_manifest_sha256(self.ds)

    def tearDown(self):
        self._tmp.cleanup()

    def test_manifest_split_files_hash_mismatch(self):
        self.assertEqual(len(manifest_split_files("test", self.cat, self.ds, expected_sha256=self.sha)), 8)
        with self.assertRaises(ValueError):
            manifest_split_files("test", self.cat, self.ds, expected_sha256="f" * 64)

    def test_evaluate_acceptance_manifest_items(self):
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        import evaluate_acceptance as ea
        items = ea.manifest_items({"split_manifest_sha256": self.sha}, "validate", self.cat, self.ds)
        self.assertEqual(len(items), 8)
        path, cls, drive = sorted(items)[0]
        self.assertEqual(path, self.cat / "beeping" / "beeping_validate_0.wav")
        self.assertEqual(drive, "drive_beeping_validate_0")  # dysk z group_key manifestu
        with self.assertRaises(ValueError):
            ea.manifest_items({"split_manifest_sha256": "a" * 64}, "test", self.cat, self.ds)
        with self.assertRaises(RuntimeError):
            ea.manifest_items({}, "test", self.cat, self.ds)
        self.assertEqual(len(ea.manifest_items({}, "test", self.cat, self.ds, allow_legacy_split=True)), 8)

    def test_onnx_script_reads_hash_from_model_card(self):
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        import full_dataset_fault_detection_rate as fd
        model_dir = self.tmp / "exported"
        model_dir.mkdir()
        model_path = model_dir / "best_hdd_cnn_model.onnx"
        card = model_dir / "model_card.json"
        card.write_text(json.dumps({"split_manifest_sha256": None}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            fd.load_manifest_splits(model_path, self.cat, self.ds)
        card.write_text(json.dumps({"split_manifest_sha256": "b" * 64}), encoding="utf-8")
        with self.assertRaises(ValueError):
            fd.load_manifest_splits(model_path, self.cat, self.ds)
        card.write_text(json.dumps({"split_manifest_sha256": self.sha}), encoding="utf-8")
        splits = fd.load_manifest_splits(model_path, self.cat, self.ds)
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 8, "validate": 8, "test": 8})


class TestExportSafety(unittest.TestCase):
    """Audyt M9, L19, L20."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.ds = _make_encoded_dataset(cls.tmp / "enc", per_class=1)
        cls.manifest_sha = split_manifest_sha256(cls.ds)
        cls.weights = _make_checkpoint(cls.tmp / "model.pt", 0.3, cls.manifest_sha, with_stale=False)
        cls.classes_json = cls.tmp / "classes.json"
        cls.classes_json.write_text(json.dumps({str(i): c for i, c in enumerate(CLASSES)}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _out_dir_with_sentinel(self, name):
        out = self.tmp / name
        out.mkdir()
        (out / "best_hdd_cnn_model.onnx").write_bytes(b"previous verified model")
        return out

    def _assert_unchanged(self, out, snapshot):
        self.assertEqual(_dir_snapshot(out), snapshot)
        leftovers = [p.name for p in out.parent.iterdir() if ".staging_" in p.name]
        self.assertEqual(leftovers, [], "Pozostał katalog tymczasowy eksportu")

    def _export(self, out, **kw):
        args = dict(weights_path=str(self.weights), output_dir=str(out), classes_path=str(self.classes_json),
                    calibration_dir=str(self.ds / "train"), eval_dir=str(self.ds / "validate"),
                    max_calib_samples=4)
        args.update(kw)
        return export_model.export_pipeline(**args)

    def test_empty_eval_dir_raises(self):
        out = self._out_dir_with_sentinel("out_empty_eval")
        snap = _dir_snapshot(out)
        empty = self.tmp / "empty_eval"
        (empty / "normal").mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            self._export(out, eval_dir=str(empty))
        with self.assertRaises(ValueError):
            self._export(out, eval_dir=None)
        self._assert_unchanged(out, snap)

    def test_classes_mismatch_raises(self):
        out = self._out_dir_with_sentinel("out_classes")
        snap = _dir_snapshot(out)
        bad = self.tmp / "classes_bad.json"
        bad.write_text(json.dumps({"0": "beeping", "1": "normal", "2": "clicking", "3": "scratching"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            self._export(out, classes_path=str(bad))
        self._assert_unchanged(out, snap)

    def test_failed_verification_leaves_output_untouched(self):
        out = self._out_dir_with_sentinel("out_fail")
        snap = _dir_snapshot(out)
        with self.assertRaises(RuntimeError):
            self._export(out, min_argmax_agreement=1.01)  # niemożliwa bramka = wstrzyknięty błąd weryfikacji
        self._assert_unchanged(out, snap)

    def test_successful_export_constraints(self):
        import onnx
        out = self._out_dir_with_sentinel("out_ok")
        # Bramki domyślne (argmax 0.95, zmiana werdyktu <= 1%, max |dP(fault)| <= 0.1): realny parytet INT8.
        meta = self._export(out)
        for name in ("best_hdd_cnn_model.onnx", "best_hdd_cnn_model_int8.onnx"):
            g = onnx.load(str(out / name))
            self.assertLessEqual(g.ir_version, export_model.MAX_ONNX_IR_VERSION, name)
            self.assertNotIn("ai.onnx.ml", {o.domain for o in g.opset_import}, name)
        self.assertEqual(meta["classes"], CLASSES)
        self.assertEqual(meta["split_manifest_sha256"], self.manifest_sha)
        q = meta["quantization"]
        self.assertGreaterEqual(q["argmax_agreement_vs_fp32"], 0.95)
        self.assertEqual(q["verdict_flips_vs_fp32"], 0)
        self.assertLessEqual(q["max_abs_pfault_diff_vs_fp32"], 0.1)
        self.assertEqual(q["calibration_dir"], str((self.ds / "train").resolve()))
        self.assertEqual(q["eval_dir"], str((self.ds / "validate").resolve()))
        prov = meta["data_provenance"]
        self.assertEqual(prov["eval_dir"]["manifest"], str((self.ds / "split_manifest.json").resolve()))
        self.assertEqual(prov["calibration_dir"]["sha256"], self.manifest_sha)
        self.assertLess(max(meta["verification"]["max_abs_prob_diff_vs_pytorch"].values()), 1e-4)
        self.assertEqual(meta["quantization"]["eval_samples"], 4)
        card = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
        self.assertEqual(card["artifact_sha256"]["onnx_fp32"], _sha(out / "best_hdd_cnn_model.onnx"))
        self.assertEqual([p.name for p in out.parent.iterdir() if ".staging_" in p.name], [])

    def test_manifest_mismatch_raises_before_export(self):
        out = self._out_dir_with_sentinel("out_manifest")
        snap = _dir_snapshot(out)
        other = _make_encoded_dataset(self.tmp / "enc_other", per_class=1, seed=1)
        manifest = json.loads((other / SPLIT_MANIFEST_NAME).read_text(encoding="utf-8"))
        manifest["seed"] = 7  # inny podział -> inny hash
        (other / SPLIT_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "split_manifest_sha256"):
            self._export(out, eval_dir=str(other / "validate"))
        with self.assertRaisesRegex(ValueError, "split_manifest_sha256"):
            self._export(out, calibration_dir=str(other / "train"))
        self._assert_unchanged(out, snap)

    def test_sync_android_missing_file_raises(self):
        src = self.tmp / "sync_src"
        dst = self.tmp / "sync_dst"
        src.mkdir()
        dst.mkdir()
        for f in export_model.ANDROID_SYNC_FILES[:-1]:
            (src / f).write_text("x")
        with self.assertRaises(FileNotFoundError):
            export_model.sync_android_assets(src, dst)
        self.assertEqual(list(dst.iterdir()), [], "Częściowa synchronizacja przed błędem")


class TestInt8VerdictGates(unittest.TestCase):
    """TODO L23: bramka zmiany werdyktu P(fault) = 1 - P(normal) >= 0.70 i max |dP(fault)| INT8 vs FP32."""

    NORMAL = CLASSES.index("normal")

    @staticmethod
    def _probs(p_normal):
        p_normal = np.asarray(p_normal, dtype=np.float32)
        rest = (1.0 - p_normal) / 3.0
        out = np.stack([rest, rest, p_normal, rest], axis=1)
        return out

    def test_identical_outputs_pass(self):
        p = self._probs([0.1, 0.5, 0.9])
        par = export_model.int8_verdict_parity(p, p, self.NORMAL)
        self.assertEqual(par["verdict_flips"], 0)
        self.assertEqual(par["max_abs_pfault_diff"], 0.0)
        export_model.check_int8_verdict_gates(par, 0.01, 0.1)

    def test_verdict_flip_detected_even_when_argmax_same(self):
        # P(normal) 0.31 -> 0.29: P(fault) 0.69 -> 0.71, werdykt się zmienia, argmax (normal) bez zmian.
        fp32 = self._probs([0.31] + [0.9] * 99)
        int8 = self._probs([0.29] + [0.9] * 99)
        self.assertTrue(np.array_equal(fp32.argmax(1), int8.argmax(1)))
        par = export_model.int8_verdict_parity(fp32, int8, self.NORMAL)
        self.assertEqual(par["verdict_flips"], 1)
        self.assertAlmostEqual(par["verdict_flip_rate"], 0.01)
        self.assertAlmostEqual(par["max_abs_pfault_diff"], 0.02, places=5)
        export_model.check_int8_verdict_gates(par, 0.01, 0.1)  # 1% == bramka: przechodzi
        with self.assertRaisesRegex(RuntimeError, "zmienia werdykt"):
            export_model.check_int8_verdict_gates(par, 0.005, 0.1)

    def test_threshold_boundary_is_inclusive(self):
        # P(fault) = 0.70 dokładnie to awaria (>=), jak w aplikacji.
        fp32 = np.array([[0.1, 0.1, 0.3, 0.5]], dtype=np.float64)
        int8 = np.array([[0.1, 0.1, 0.3, 0.5]], dtype=np.float64)
        self.assertEqual(export_model.int8_verdict_parity(fp32, int8, self.NORMAL)["verdict_flips"], 0)
        int8b = np.array([[0.1, 0.1, 0.30001, 0.49999]], dtype=np.float64)
        self.assertEqual(export_model.int8_verdict_parity(fp32, int8b, self.NORMAL)["verdict_flips"], 1)

    def test_large_pfault_diff_without_flip_fails(self):
        fp32 = self._probs([0.05, 0.9])
        int8 = self._probs([0.25, 0.9])  # P(fault) 0.95 -> 0.75: bez zmiany werdyktu, ale |dP| = 0.2
        par = export_model.int8_verdict_parity(fp32, int8, self.NORMAL)
        self.assertEqual(par["verdict_flips"], 0)
        with self.assertRaisesRegex(RuntimeError, "P_INT8\\(fault\\)"):
            export_model.check_int8_verdict_gates(par, 0.01, 0.1)
        export_model.check_int8_verdict_gates(par, 0.01, 0.25)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            export_model.int8_verdict_parity(self._probs([0.1]), self._probs([0.1, 0.2]), self.NORMAL)


class TestManifestProvenance(unittest.TestCase):
    """TODO L24: split_manifest_sha256 katalogów kalibracji/ewaluacji vs checkpoint."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ds = _make_encoded_dataset(Path(self._tmp.name) / "enc", per_class=1)
        self.sha = split_manifest_sha256(self.ds)
        self.dirs = {"calibration_dir": self.ds / "train", "eval_dir": self.ds / "validate"}

    def tearDown(self):
        self._tmp.cleanup()

    def test_match_returns_resolved_paths(self):
        info = export_model.check_split_manifest_provenance(self.sha, self.dirs)
        self.assertEqual(info["eval_dir"]["dir"], str((self.ds / "validate").resolve()))
        self.assertEqual(info["calibration_dir"]["sha256"], self.sha)

    def test_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "Niezgodny split_manifest_sha256"):
            export_model.check_split_manifest_provenance("0" * 64, self.dirs)

    def test_missing_manifest_with_expected_sha_raises(self):
        lone = Path(self._tmp.name) / "lone" / "validate"
        lone.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Brak split_manifest.json"):
            export_model.check_split_manifest_provenance(self.sha, {"eval_dir": lone})

    def test_legacy_checkpoint_warns(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            info = export_model.check_split_manifest_provenance(None, self.dirs)
        self.assertIn("Ostrzeżenie", buf.getvalue())
        self.assertEqual(info["eval_dir"]["sha256"], self.sha)


class TestExportOpenSet(unittest.TestCase):
    """TODO (testy mutacyjne, eksport): fixture z aktywną bramką Open-Set i niezerowym biasem normal.

    Bias normal działa wyłącznie w gałęzi Open-Set, więc różnica wyjścia ONNX względem tego samego
    modelu bez Open-Set dowodzi, że bramka i bias są w wyeksportowanym grafie.
    """

    BIAS = 1.5
    THRESHOLD = 0.35

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.ds = _make_encoded_dataset(cls.tmp / "enc", per_class=1)
        sha = split_manifest_sha256(cls.ds)
        torch.manual_seed(0)
        model = AcousticHddSentinelCNN(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
        model.eval()
        fault_idx = [0, 1, 3]
        protos = model.smpc_prototypes.detach()[fault_idx]
        model.set_fault_prototypes(protos, torch.full((3,), cls.THRESHOLD), gamma=12.0,
                                   fault_class_indices=fault_idx, normal_class_index=2,
                                   normal_logit_bias=cls.BIAS)
        cls.model = model
        cls.weights = cls.tmp / "model_openset.pt"
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "use_smpc": True,
                    "open_set_calibrated": True, "split_manifest_sha256": sha}, cls.weights)
        classes_json = cls.tmp / "classes.json"
        classes_json.write_text(json.dumps({str(i): c for i, c in enumerate(CLASSES)}), encoding="utf-8")
        cls.out = cls.tmp / "out_openset"
        cls.meta = export_model.export_pipeline(
            weights_path=str(cls.weights), output_dir=str(cls.out), classes_path=str(classes_json),
            calibration_dir=str(cls.ds / "train"), eval_dir=str(cls.ds / "validate"), max_calib_samples=4)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_model_card_records_open_set(self):
        card = json.loads((self.out / "model_card.json").read_text(encoding="utf-8"))
        ood = card["open_set_ood"]
        self.assertTrue(ood["enabled"])
        self.assertAlmostEqual(ood["normal_logit_bias"], self.BIAS, places=4)
        self.assertEqual(ood["thresholds"], [self.THRESHOLD] * 3)
        self.assertIn("Open-Set", card["architecture"])

    def test_onnx_graph_contains_gate_and_bias(self):
        import onnxruntime as ort
        x = np.stack([np.load(p) for p in sorted((self.ds / "validate").rglob("*.npy"))])
        x_nchw = np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))
        sess = ort.InferenceSession(str(self.out / "best_hdd_cnn_model.onnx"), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {sess.get_inputs()[0].name: x_nchw})[0]
        with torch.no_grad():
            with_gate = self.model(torch.from_numpy(x_nchw)).numpy()
            self.model.use_open_set.fill_(False)
            self.model.normal_logit_bias.fill_(0.0)
            try:
                without_gate = self.model(torch.from_numpy(x_nchw)).numpy()
            finally:
                self.model.use_open_set.fill_(True)
                self.model.normal_logit_bias.fill_(self.BIAS)
        self.assertLess(np.abs(onnx_out - with_gate).max(), 1e-4)
        self.assertGreater(np.abs(onnx_out - without_gate).max(), 1e-2, "Bramka Open-Set/bias nie trafiły do ONNX")

    def test_int8_keeps_ood_matmuls_in_fp32(self):
        excluded = export_model._collect_ood_matmul_exclusions(str(self.out / "best_hdd_cnn_model.onnx"))
        self.assertGreater(len(excluded), 0)
        import onnx
        graph = onnx.load(str(self.out / "best_hdd_cnn_model_int8.onnx")).graph
        producers = {o: n.op_type for n in graph.node for o in n.output}
        for name in excluded:
            node = next(n for n in graph.node if n.name == name)
            self.assertNotIn("DequantizeLinear", [producers.get(i) for i in node.input], name)
        self.assertEqual(self.meta["quantization"]["verdict_flips_vs_fp32"], 0)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
