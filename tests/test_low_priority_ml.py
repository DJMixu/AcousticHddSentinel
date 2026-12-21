"""
Testy poprawek audytu ML 2026-12-16 o niskim priorytecie (L5, L6, L10, L11, L13, L15, L16, L18)
w ml/model_cnn.py, ml/dataset_pytorch.py i ml/hdd_audio_encoder.py.
Uruchomienie: .venv_rocm/bin/python tests/test_low_priority_ml.py
"""

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_cnn import build_hdd_cnn_model  # noqa: E402
from dataset_pytorch import (  # noqa: E402
    HddNpyDataset,
    _make_worker_init_fn,
    calibrate_normal_logit_bias,
    calibrate_open_set_prototypes,
    compute_balanced_class_weights,
    create_pytorch_dataloaders,
)
from hdd_audio_encoder import (  # noqa: E402
    TARGET_SR,
    encode_audio_chunk,
    extract_recording_group_key,
    find_output_name_collisions,
    normalize_tensor_zscore,
    process_dataset,
)

OPTIONAL_KEYS = (
    "use_smpc_head", "smpc_scale", "smpc_prototypes", "use_open_set", "fault_prototypes",
    "fault_thresholds", "gamma", "fault_class_indices", "normal_class_index", "normal_logit_bias",
)
CLASSES = ["beeping", "clicking", "normal", "scratching"]


def _x(batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, 128, 259, generator=g)


class TestModelLoadAndShape(unittest.TestCase):
    def test_l5_legacy_linear_checkpoint_into_smpc_model(self):
        torch.manual_seed(1)
        src = build_hdd_cnn_model(num_classes=4, use_smpc_head=False).eval()
        legacy = {k: v for k, v in src.state_dict().items() if k not in OPTIONAL_KEYS}
        dst = build_hdd_cnn_model(num_classes=4, use_smpc_head=True)
        dst.load_state_dict(legacy, strict=True)
        dst.eval()
        self.assertFalse(bool(dst.use_smpc_head.item()))
        self.assertNotIsInstance(dst.smpc_prototypes, torch.nn.Parameter)
        self.assertTrue(all(p.requires_grad for p in dst.predictions.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.equal(src(_x(), return_logits=True), dst(_x(), return_logits=True)))

    def test_l5_explicit_linear_checkpoint_unfreezes_predictions(self):
        src = build_hdd_cnn_model(num_classes=4, use_smpc_head=False)
        dst = build_hdd_cnn_model(num_classes=4, use_smpc_head=True)
        self.assertFalse(any(p.requires_grad for p in dst.predictions.parameters()))
        dst.load_state_dict(src.state_dict(), strict=True)
        self.assertTrue(all(p.requires_grad for p in dst.predictions.parameters()))
        self.assertNotIn("smpc_prototypes", dict(dst.named_parameters()))

    def test_l5_smpc_checkpoint_into_linear_model(self):
        torch.manual_seed(2)
        src = build_hdd_cnn_model(num_classes=4, use_smpc_head=True, smpc_subcenters=2).eval()
        dst = build_hdd_cnn_model(num_classes=4, use_smpc_head=False, smpc_subcenters=3)
        dst.load_state_dict(src.state_dict(), strict=True)
        dst.eval()
        self.assertIsInstance(dst.smpc_prototypes, torch.nn.Parameter)
        self.assertEqual(dst.smpc_subcenters, 2)
        self.assertFalse(any(p.requires_grad for p in dst.predictions.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.equal(src(_x(), return_logits=True), dst(_x(), return_logits=True)))

    def test_l5_strict_still_reports_real_missing_keys(self):
        sd = build_hdd_cnn_model(num_classes=4).state_dict()
        del sd["conv1_1.weight"]
        with self.assertRaises(RuntimeError):
            build_hdd_cnn_model(num_classes=4).load_state_dict(sd, strict=True)

    @unittest.skipUnless(torch.cuda.is_available(), "wymaga GPU")
    def test_l5_reallocated_buffers_follow_model_device(self):
        src = build_hdd_cnn_model(num_classes=4, use_smpc_head=True, smpc_subcenters=3)
        src.set_fault_prototypes(torch.randn(3, 3, 128), torch.full((3,), 0.3))
        dst = build_hdd_cnn_model(num_classes=4, use_smpc_head=False).to("cuda")
        dst.load_state_dict(src.state_dict(), strict=True)  # checkpoint na CPU
        for name in ("fault_prototypes", "smpc_prototypes"):
            self.assertEqual(getattr(dst, name).device.type, "cuda", name)
        del dst
        torch.cuda.empty_cache()

    def test_l10_input_shape_validation(self):
        model = build_hdd_cnn_model(num_classes=4).eval()
        with torch.no_grad():
            for bad in ((2, 259, 128, 3), (1, 3, 64, 100), (3, 64, 100)):
                with self.assertRaises(ValueError, msg=str(bad)):
                    model(torch.zeros(bad))
            out_cf = model(torch.zeros(2, 3, 128, 259))
            out_cl = model(torch.zeros(2, 128, 259, 3))
            self.assertEqual(tuple(out_cf.shape), (2, 4))
            self.assertTrue(torch.equal(out_cf, out_cl))


class TestCalibration(unittest.TestCase):
    def test_l6_bias_not_calibrated_without_open_set(self):
        model = build_hdd_cnn_model(num_classes=4).eval()
        model.normal_logit_bias.fill_(1.5)
        loader = DataLoader(TensorDataset(_x(4), torch.tensor([2, 2, 0, 1])), batch_size=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = calibrate_normal_logit_bias(model, loader, normal_idx=2, target_val_fpr=0.0, device="cpu")
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))
        self.assertEqual(stats["normal_logit_bias"], 0.0)
        self.assertTrue(stats["skipped_open_set_disabled"])
        self.assertEqual(float(model.normal_logit_bias.item()), 0.0)

    def test_l13_augment_restored_after_exception(self):
        class Boom(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def extract_features(self, x):
                raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a_chunk000.npy"
            np.save(f, np.zeros((128, 259, 3), dtype=np.float32))
            train_ds = HddNpyDataset([f], [0], is_training=True, augment=True)
            val_ds = HddNpyDataset([f], [0], is_training=False, augment=False)
            self.assertTrue(train_ds.augment)
            with self.assertRaises(RuntimeError):
                calibrate_open_set_prototypes(Boom(), classes=CLASSES, train_ds=train_ds, val_ds=val_ds, device="cpu")
            self.assertTrue(train_ds.augment)


def _make_dataset(root: Path, counts, rng):
    """counts: {split: {class: n_windows}}; każde okno to osobne nagranie."""
    for split, per_cls in counts.items():
        for cls, n in per_cls.items():
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                np.save(d / f"{split}_{cls}_rec{i}_chunk000.npy", rng.standard_normal((128, 259, 3)).astype(np.float32))


class TestDataPipeline(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_l11_drop_last_only_for_singleton_batch(self):
        for n_train, expected in ((33, True), (34, False)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_dataset(root, {"train": {"beeping": n_train - 20, "clicking": 20},
                                     "validate": {"beeping": 1}, "test": {"clicking": 1}}, self.rng)
                tr, va, _, _, _ = create_pytorch_dataloaders(root, batch_size=32, balance_by_recording=False, seed=1)
                self.assertEqual(tr.drop_last, expected, n_train)
                self.assertFalse(va.drop_last)
                self.assertTrue(all(len(y) > 1 for _, y in tr))

    def test_l15_class_absent_from_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_dataset(root, {"train": {"beeping": 2}, "validate": {"beeping": 1, "clicking": 1},
                                 "test": {"beeping": 1}}, self.rng)
            with self.assertRaisesRegex(ValueError, "clicking"):
                create_pytorch_dataloaders(root, batch_size=4, balance_by_recording=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_dataset(root, {"train": {"beeping": 2}, "validate": {"beeping": 1}, "test": {"clicking": 1}}, self.rng)
            (root / "train" / "clicking").mkdir()  # pusty katalog klasy w train
            with self.assertRaisesRegex(ValueError, "clicking"):
                create_pytorch_dataloaders(root, batch_size=4, balance_by_recording=False)

    def test_dataset_rejects_bad_shape_and_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.npy"
            cf = Path(tmp) / "cf.npy"
            bad = Path(tmp) / "bad.npy"
            nan = Path(tmp) / "nan.npy"
            np.save(good, np.zeros((128, 259, 3), dtype=np.float32))
            np.save(cf, np.zeros((3, 128, 259), dtype=np.float32))
            np.save(bad, np.zeros((128, 200, 3), dtype=np.float32))
            arr = np.zeros((128, 259, 3), dtype=np.float32)
            arr[5, 5, 1] = np.nan
            np.save(nan, arr)
            ds = HddNpyDataset([good, cf], [0, 1], preload=True)
            self.assertEqual(tuple(ds[0][0].shape), (3, 128, 259))
            self.assertEqual(tuple(ds[1][0].shape), (3, 128, 259))
            for broken in (bad, nan):
                with self.assertRaises(ValueError):
                    HddNpyDataset([broken], [0], preload=True)
                lazy = HddNpyDataset([broken], [0], preload=False)
                with self.assertRaises(ValueError):
                    lazy[0]
            with self.assertRaises(ValueError):
                HddNpyDataset([good], [0, 1])

    def test_worker_init_fn_varies_with_torch_seed(self):
        fn = _make_worker_init_fn(123)
        draws = []
        for base in (10, 11, 10):
            torch.manual_seed(base)
            fn(0)
            draws.append(np.random.rand())
        self.assertNotEqual(draws[0], draws[1])
        self.assertEqual(draws[0], draws[2])
        self.assertIsNone(_make_worker_init_fn(None))

    def test_normal_weight_cap_only_affects_normal(self):
        labels = [0] * 5 + [1] * 30 + [2] * 200 + [3] * 8
        base = compute_balanced_class_weights(labels, 4, classes=CLASSES)
        capped = compute_balanced_class_weights(labels, 4, classes=CLASSES, normal_weight_cap=0.5)
        for i in (0, 1, 3):
            self.assertEqual(float(base[i]), float(capped[i]))
        self.assertLessEqual(float(capped[2]), 0.5)
        self.assertEqual(float(capped[2]), min(float(base[2]), 0.5))


class TestEncoder(unittest.TestCase):
    def test_sr_mismatch_raises(self):
        y = np.random.default_rng(0).standard_normal(48000).astype(np.float32) * 0.1
        with self.assertRaises(ValueError):
            encode_audio_chunk(y, sr=16000)
        self.assertEqual(encode_audio_chunk(np.resize(y, int(3 * TARGET_SR)), sr=TARGET_SR).shape, (128, 259, 3))

    def test_zscore_axes_consistent_and_4d(self):
        rng = np.random.default_rng(1)
        cf = (rng.standard_normal((3, 128, 259)) * 5 + 2).astype(np.float32)
        out_cf = normalize_tensor_zscore(cf, channel_axis=0)
        out_cl = normalize_tensor_zscore(np.moveaxis(cf, 0, -1).copy(), channel_axis=-1)
        self.assertTrue(np.array_equal(out_cf, np.moveaxis(out_cl, -1, 0)))
        self.assertTrue(out_cf.flags.c_contiguous)
        # Kanał 0: std ~4 (> min_std 1.0); kanał 1: std ~0.03 (< 0.15); kanał 2: std ~0.03 (< 0.08):
        # progi min_std kanałów 1 i 2 muszą zadziałać.
        batch = rng.standard_normal((2, 3, 8, 10)).astype(np.float32)
        batch[:, 0] *= 4.0
        batch[:, 1] = batch[:, 1] * 0.03 + 0.5
        batch[:, 2] = batch[:, 2] * 0.03 - 0.2
        out_b = normalize_tensor_zscore(batch, channel_axis=1)
        self.assertEqual(out_b.shape, batch.shape)
        # 4D (B, C, H, W) z osią kanału 1 == produkcyjna funkcja na każdej próbce sklejonej w jeden tensor CF.
        joined_cf = np.ascontiguousarray(np.moveaxis(batch, 1, 0))  # (C, B, H, W)
        np.testing.assert_array_equal(
            out_b, np.moveaxis(normalize_tensor_zscore(joined_cf, channel_axis=0), 0, 1))
        for c in (1, 2):
            ch = batch[:, c]
            self.assertLess(float(ch.std()), (0.15, 0.08)[c - 1])
            # Próg min_std działa: wynik ma std < 1 (nie jest rozciągnięty do jednostkowego odchylenia).
            self.assertLess(float(out_b[:, c].std()), 0.5)
            self.assertAlmostEqual(float(out_b[:, c].mean()), 0.0, delta=1e-5)
        # Kanał 0 (std > min_std): zwykły z-score, std ~1.
        self.assertAlmostEqual(float(out_b[:, 0].std()), 1.0, delta=1e-4)
        # Konkretne wartości progów: std(out) = std(ch) / min_std.
        for c, min_std in ((1, 0.15), (2, 0.08)):
            self.assertAlmostEqual(float(out_b[:, c].std()), float(batch[:, c].std()) / min_std, delta=1e-4)

    def test_zscore_non_finite_like_java(self):
        rng = np.random.default_rng(2)
        cf = (rng.standard_normal((3, 16, 20)) * 3).astype(np.float32)
        dirty = cf.copy()
        dirty[0, 1, 1] = np.nan
        dirty[1, 2, 3] = np.inf
        dirty[2, 4, 5] = -np.inf
        out = normalize_tensor_zscore(dirty, channel_axis=0)
        self.assertTrue(np.isfinite(out).all())
        # Java: niefinite -> 0 przed średnią/odchyleniem (liczone po wszystkich elementach).
        clean = np.nan_to_num(dirty, nan=0.0, posinf=0.0, neginf=0.0)
        np.testing.assert_array_equal(out, normalize_tensor_zscore(clean, channel_axis=0))

    def test_output_name_collisions(self):
        splits = {
            "train": [(Path("c/beeping/foo.wav"), "beeping"), (Path("c/beeping/foo_v1.wav"), "beeping"),
                      (Path("c/normal/bar.wav"), "normal"), (Path("c/normal/bar_v1.wav"), "normal")],
            "validate": [(Path("c/clicking/x.wav"), "clicking"), (Path("c/clicking/sub/x.mp3"), "clicking"),
                         (Path("c/beeping/y.wav"), "beeping"), (Path("c/beeping/y_v1.wav"), "beeping")],
            "test": [(Path("c/clicking/x.wav"), "clicking")],
        }
        coll = find_output_name_collisions(splits)
        self.assertEqual(sorted(coll), ["train/beeping/foo_v1", "validate/clicking/x"])

    def test_process_dataset_refuses_collisions_before_rmtree(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "categorized"
            out = Path(tmp) / "encoded"
            (inp / "clicking").mkdir(parents=True)
            # Prefiks train-only: kontrola mapy dysków ich nie dotyczy, test sprawdza tylko kolizje nazw.
            for name in ("synth_dup.wav", "synth_dup.flac"):
                (inp / "clicking" / name).write_bytes(b"")
            out.mkdir()
            sentinel = out / "keep.txt"
            sentinel.write_text("x")
            with self.assertRaisesRegex(ValueError, "Kolizje"):
                process_dataset(input_dir=inp, output_dir=out)
            self.assertTrue(sentinel.exists())

    def test_l16_group_keys_consistent(self):
        for name, key in (("foo_part1_mp3.wav", "foo"), ("foo_part2.wav", "foo"), ("foo_part1.wav", "foo"),
                          ("bar_load3_m4a.wav", "bar"), ("freesound_114173_x.wav", "freesound_session_114172")):
            self.assertEqual(extract_recording_group_key(Path(name)), key, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
