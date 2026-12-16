"""
tests/test_smpc_architecture.py
Kompleksowy zestaw testów jednostkowych architektury Sub-Center Multi-Prototype Cosine (SMPC)
oraz integracji OOD Hardening w projekcie Acoustic HDD Sentinel (Milestone 2 - Feature 8).

Weryfikuje:
1. Obsługę tensorów Channel-First (B, 3, 128, 259) i Channel-Last (B, 128, 259, 3).
2. Transparentne wsparcie wielomodalnych prototypów SMPC o kształcie (3, M, 128) w buforach modelu.
3. Niezmiennik liczby trenowalnych parametrów bazowych (dokładnie 1,206,756 parametrów).
4. Poprawność numeryczną Option A (MatMul + view + ReduceMax bez einsum) zgodną z ONNX.
5. Funkcję straty SubCenterArcMarginLoss i przepływ gradientów.
6. Regularyzację kątową compute_orthogonality_loss zapobiegającą kolapsowi sub-centrów.
7. Hybrydową walidację cech w Gałęzi D HybridAcousticSentinel (scratching recall vs odrzucanie wentylatorów).
"""

import os
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path


def _find_git_common_root(base_dir: Path) -> Path:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        common_dir = Path(res.stdout.strip())
        if not common_dir.is_absolute():
            common_dir = (base_dir / common_dir).resolve()
        return common_dir.parent
    except Exception:
        return base_dir


# Auto-dispatch to project virtualenv if running in system Python lacking dependencies
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_COMMON_ROOT = _find_git_common_root(_PROJECT_ROOT)
_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "bin" / "python"
if not _VENV_PYTHON.exists():
    _VENV_PYTHON = _COMMON_ROOT / ".venv" / "bin" / "python"
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    try:
        import numpy
        import torch
    except ImportError:
        sys.exit(subprocess.call([str(_VENV_PYTHON)] + sys.argv))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.model_cnn import build_hdd_cnn_model, AcousticHddSentinelCNN
from ml.dataset_pytorch import (
    calibrate_open_set_prototypes,
    calibrate_normal_logit_bias,
    extract_recording_key_from_npy,
    create_pytorch_dataloaders,
    SpecAugmentPyTorch,
)
from ml.train_cnn import (
    SubCenterArcMarginLoss,
    compute_orthogonality_loss,
    compute_inter_class_separation_loss,
    max_inter_class_prototype_cosine,
    spherical_kmeans,
    train_one_epoch,
    evaluate_epoch,
)
from ml.hybrid_acoustic_sentinel import HybridAcousticSentinel
from ml.hdd_audio_encoder import TARGET_SR, split_files, extract_recording_group_key


class TestSmpcArchitecture(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.model = build_hdd_cnn_model(num_classes=4, dropout_rate=0.2).to(self.device)

    def test_smpc_trainable_param_invariant(self):
        """Weryfikuje, że dodanie buforów SMPC (3, M, 128) nie zmienia liczby trenowalnych parametrów (1,206,756)."""
        trainable_before = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertEqual(trainable_before, 1_206_756, f"Przed SMPC: {trainable_before} != 1,206,756!")

        # Rejestracja wielomodalnych prototypów SMPC (M=3 podcentra na klasę dla 3 wad)
        M = 3
        prototypes = torch.randn(3, M, 128)
        thresholds = torch.tensor([0.45, 0.40, 0.38], dtype=torch.float32)
        self.model.set_fault_prototypes(prototypes, thresholds, gamma=12.0)

        trainable_after = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertEqual(trainable_after, 1_206_756, f"Po SMPC: {trainable_after} != 1,206,756!")
        self.assertTrue(bool(self.model.use_open_set.item()))
        self.assertEqual(self.model.fault_prototypes.shape, (3, M, 128))

    def test_smpc_forward_channel_first_and_channel_last(self):
        """Weryfikuje forward pass z aktywnym SMPC dla układu Channel-First i Channel-Last."""
        M = 3
        prototypes = F.normalize(torch.randn(3, M, 128), p=2, dim=-1)
        thresholds = torch.tensor([0.45, 0.40, 0.38], dtype=torch.float32)
        self.model.set_fault_prototypes(prototypes, thresholds, gamma=12.0)
        self.model.eval()

        dummy_cf = torch.randn(2, 3, 128, 259)
        dummy_cl = torch.randn(2, 128, 259, 3)

        with torch.no_grad():
            out_cf = self.model(dummy_cf)
            out_cl = self.model(dummy_cl)

        self.assertEqual(out_cf.shape, (2, 4))
        self.assertEqual(out_cl.shape, (2, 4))
        self.assertFalse(torch.isnan(out_cf).any())
        self.assertFalse(torch.isnan(out_cl).any())
        self.assertTrue(torch.allclose(out_cf.sum(dim=-1), torch.ones(2), atol=1e-5))
        self.assertTrue(torch.allclose(out_cl.sum(dim=-1), torch.ones(2), atol=1e-5))

    def test_smpc_option_a_mathematical_equivalence(self):
        """Weryfikuje, że Option A (MatMul + view + ReduceMax) jest bitowo zgodna z definicją max_m (z · W_m)."""
        B, K, M, D = 4, 3, 3, 128
        z = F.normalize(torch.randn(B, D), p=2, dim=-1)
        w = F.normalize(torch.randn(K, M, D), p=2, dim=-1)

        # 1. Definicja referencyjna (pętla)
        ref_sims = torch.zeros(B, K)
        for b in range(B):
            for k in range(K):
                dots = [torch.dot(z[b], w[k, m]).item() for m in range(M)]
                ref_sims[b, k] = max(dots)

        # 2. Option A (ONNX-friendly: MatMul + view + ReduceMax bez einsum)
        w_flat = w.view(K * M, D)
        sims_flat = torch.matmul(z, w_flat.t())
        sims = sims_flat.view(B, K, M)
        option_a_sims, _ = torch.max(sims, dim=2)

        max_diff = torch.max(torch.abs(ref_sims - option_a_sims)).item()
        self.assertLess(max_diff, 1e-6, f"Różnica Option A względem definicji referencyjnej: {max_diff}")

    def test_subcenter_arc_margin_loss_and_gradients(self):
        """Weryfikuje funkcję straty SubCenterArcMarginLoss i propagację gradientów."""
        loss_fn = SubCenterArcMarginLoss(scale=16.0, margin=0.25, label_smoothing=0.03)

        # Przykładowe wektory podobieństw cosinusowych w zakresie [-1, 1]
        cos_sims = torch.tensor([
            [0.85, 0.10, 0.05, 0.15],
            [0.10, 0.90, 0.05, 0.20]
        ], requires_grad=True)
        targets = torch.tensor([0, 1], dtype=torch.long)

        loss = loss_fn(cos_sims, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        self.assertIsNotNone(cos_sims.grad)
        self.assertFalse(torch.isnan(cos_sims.grad).any())

    def test_compute_orthogonality_loss(self):
        """Weryfikuje regularyzację ortogonalności sub-centrów (domyślne reduction='sum' jak w smpc_v5, M=2,3,4 i 'mean')."""
        K, D = 3, 128

        # Przypadek 1: Idealnie ortogonalne wektory (dot_product = 0.0 <= 0.30)
        w_ortho = torch.zeros(K, 2, D)
        w_ortho[:, 0, 0] = 1.0
        w_ortho[:, 1, 1] = 1.0
        loss_zero = compute_orthogonality_loss(w_ortho, threshold=0.30)
        self.assertEqual(loss_zero.item(), 0.0)

        # Przypadek 2: Skolapsowane wektory (dot_product = 1.0 > 0.30) -> mean niezmiennicze względem M=2, 3, 4
        expected_mean = 1.0 - 0.30
        for m in (2, 3, 4):
            w_collinear = torch.zeros(K, m, D)
            w_collinear[:, :, 0] = 1.0
            loss_default = compute_orthogonality_loss(w_collinear, threshold=0.30)
            loss_mean = compute_orthogonality_loss(w_collinear, threshold=0.30, reduction="mean")
            self.assertAlmostEqual(loss_mean.item(), expected_mean, places=5)

            loss_sum = compute_orthogonality_loss(w_collinear, threshold=0.30, reduction="sum")
            num_pairs = K * m * (m - 1) / 2.0
            self.assertAlmostEqual(loss_sum.item(), num_pairs * expected_mean, places=5)
            # Domyślna redukcja musi pozostać 'sum' (skala, pod którą dobrano smpc_ortho_lambda)
            self.assertAlmostEqual(loss_default.item(), loss_sum.item(), places=5)

        with self.assertRaises(ValueError):
            compute_orthogonality_loss(w_ortho, threshold=0.30, reduction="invalid")

    def test_spherical_kmeans_clustering(self):
        """Weryfikuje sferyczny algorytm K-Means generujący M znormalizowanych podcentrów."""
        # Generowanie dwóch wyraźnych skupisk na sferze
        c1 = torch.zeros(128)
        c1[0] = 1.0
        c2 = torch.zeros(128)
        c2[1] = 1.0

        cluster1 = F.normalize(c1 + 0.1 * torch.randn(30, 128), p=2, dim=-1)
        cluster2 = F.normalize(c2 + 0.1 * torch.randn(30, 128), p=2, dim=-1)
        data = torch.cat([cluster1, cluster2], dim=0)

        centroids = spherical_kmeans(data, k=2, max_iters=20)
        self.assertEqual(centroids.shape, (2, 128))
        # Sprawdzenie normalizacji unit L2
        norms = torch.norm(centroids, p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(2), atol=1e-5))

    def test_hybrid_sentinel_scratching_smpc_validation(self):
        """Weryfikuje, że Gałąź D w HybridAcousticSentinel prawidłowo waliduje cechy scratching."""
        weights_path = PROJECT_ROOT / "training_output" / "best_hdd_cnn_model.pt"
        if not weights_path.exists():
            weights_path = _COMMON_ROOT / "training_output" / "best_hdd_cnn_model.pt"
        sentinel = HybridAcousticSentinel(model_weights_path=str(weights_path) if weights_path.exists() else None)

        # 1. Czysty szum o szerokim spektrum (np. wentylator) nie może być oznaczony jako scratching
        np.random.seed(42)
        white_noise = (np.random.randn(int(3.0 * TARGET_SR)) * 0.01).astype(np.float32)
        res_noise = sentinel.diagnose_chunk(white_noise)
        self.assertFalse(res_noise["is_anomaly"])
        self.assertIn(res_noise["decision"], ["ambient_pc", "normal"])

        # 2. Weryfikacja Gałęzi D dla dodatniego oraz ujemnego dopasowania kosinusowego SMPC
        from unittest.mock import patch
        t_axis = np.linspace(0, 3.0, int(3.0 * TARGET_SR), endpoint=False)
        impulsive_scrape = (0.05 * np.sin(2 * np.pi * 1200.0 * t_axis) * np.exp(-((t_axis % 0.25) * 40.0))).astype(np.float32)
        fake_no_rot = {
            "status": "ANALYZED",
            "has_rotation": False,
            "detected_rpm": None,
            "rpm_nominal": None,
            "rpm_confidence": 0.0,
            "rpm_details": {},
            "has_stall_beep": False,
            "stall_beep_freq_hz": None,
        }
        high_scratch_probs = torch.tensor([[0.01, 0.02, 0.02, 0.95]], dtype=torch.float32)
        fake_feat = torch.ones((1, 128), dtype=torch.float32)

        with patch("ml.hybrid_acoustic_sentinel.analyze_frequency_peaks", return_value=fake_no_rot), \
             patch.object(sentinel.dsp_guard, "protect_and_sanitize_predictions", return_value=(high_scratch_probs[0].numpy(), False, "")), \
             patch.object(sentinel.cnn_model, "forward", return_value=high_scratch_probs), \
             patch.object(sentinel.cnn_model, "extract_features", return_value=fake_feat), \
             patch.object(sentinel.cnn_model, "compute_smpc_cosine_similarities", return_value=torch.tensor([[0.10, 0.10, 0.85]])), \
             patch.object(sentinel.cnn_model, "fault_thresholds", torch.tensor([0.45, 0.45, 0.40])):
            res_pos = sentinel.diagnose_chunk(impulsive_scrape)
        self.assertTrue(res_pos["is_anomaly"])
        self.assertEqual(res_pos["decision"], "scratching")

        with patch("ml.hybrid_acoustic_sentinel.analyze_frequency_peaks", return_value=fake_no_rot), \
             patch.object(sentinel.dsp_guard, "protect_and_sanitize_predictions", return_value=(high_scratch_probs[0].numpy(), False, "")), \
             patch.object(sentinel.cnn_model, "forward", return_value=high_scratch_probs), \
             patch.object(sentinel.cnn_model, "extract_features", return_value=fake_feat), \
             patch.object(sentinel.cnn_model, "compute_smpc_cosine_similarities", return_value=torch.tensor([[0.10, 0.10, 0.15]])), \
             patch.object(sentinel.cnn_model, "fault_thresholds", torch.tensor([0.45, 0.45, 0.40])):
            res_ood = sentinel.diagnose_chunk(impulsive_scrape)
        self.assertFalse(res_ood["is_anomaly"])
        self.assertEqual(res_ood["decision"], "ambient_pc")

    def test_smpc_embedded_head_forward_and_training_loop(self):
        """Weryfikuje wbudowaną głowicę SMPC (4, M, 128) w forward(), przepływ gradientów oraz train/eval."""
        torch.manual_seed(123)
        smpc_model = build_hdd_cnn_model(
            num_classes=4,
            dropout_rate=0.2,
            use_smpc_head=True,
            smpc_subcenters=3,
            smpc_scale=16.0,
        ).to(self.device)
        self.assertTrue(bool(smpc_model.use_smpc_head.item()))
        self.assertEqual(smpc_model.smpc_prototypes.shape, (4, 3, 128))

        x = torch.randn(4, 3, 128, 259)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        criterion = SubCenterArcMarginLoss(scale=16.0, margin=0.25, label_smoothing=0.03)
        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in smpc_model.named_parameters() if p.requires_grad and n != "smpc_prototypes"], "lr": 1e-3},
            {"params": [smpc_model.smpc_prototypes], "lr": 1e-2, "weight_decay": 0.0},
        ])

        before_protos = smpc_model.smpc_prototypes.detach().clone()
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        loss, acc = train_one_epoch(smpc_model, loader, criterion, optimizer, self.device)
        self.assertTrue(np.isfinite(loss))
        self.assertGreaterEqual(acc, 0.0)
        self.assertFalse(torch.allclose(before_protos, smpc_model.smpc_prototypes.detach()))
        self.assertIsNone(smpc_model.predictions.weight.grad)

        val_loss, val_acc, y_true, y_pred = evaluate_epoch(smpc_model, loader, criterion, self.device)
        self.assertTrue(np.isfinite(val_loss))
        self.assertEqual(y_true.shape, (4,))
        self.assertEqual(y_pred.shape, (4,))

    def test_smpc_checkpoint_backward_compatibility(self):
        """Weryfikuje ładowanie starych checkpointów bez SMPC oraz checkpointów SMPC przez model bazowy."""
        legacy_state = {
            k: v for k, v in self.model.state_dict().items()
            if k not in ("use_smpc_head", "smpc_scale", "smpc_prototypes")
        }
        reloaded_legacy = build_hdd_cnn_model(num_classes=4)
        reloaded_legacy.load_state_dict(legacy_state, strict=True)
        self.assertFalse(bool(reloaded_legacy.use_smpc_head.item()))

        smpc_model = build_hdd_cnn_model(num_classes=4, use_smpc_head=True, smpc_subcenters=4, smpc_scale=16.0)
        smpc_model.eval()
        # Symulacja eksportu w export_model.py: bazowy AcousticHddSentinelCNN + load_state_dict(strict=False)
        export_target = AcousticHddSentinelCNN(num_classes=4)
        export_target.load_state_dict(smpc_model.state_dict(), strict=False)
        export_target.eval()
        self.assertTrue(bool(export_target.use_smpc_head.item()))
        self.assertEqual(export_target.smpc_prototypes.shape, (4, 4, 128))

        dummy = torch.randn(2, 3, 128, 259)
        with torch.no_grad():
            self.assertTrue(torch.allclose(smpc_model(dummy), export_target(dummy), atol=1e-6))

    def test_ood_calibration_without_specaugment_and_group_split(self):
        """Weryfikuje kalibrację OOD bez SpecAugment oraz grupowy podział split_files (0 przecieku)."""
        classes = ["beeping", "clicking", "normal", "scratching"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ds_dir = tmp_path / "dataset_encoded"
            rng = np.random.default_rng(7)
            for split in ("train", "validate"):
                for cls in classes:
                    cls_dir = ds_dir / split / cls
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    for i in range(3):
                        arr = rng.normal(0.0, 1.0, size=(128, 259, 3)).astype(np.float32)
                        np.save(cls_dir / f"sample_{i}.npy", arr)

            smpc_model = build_hdd_cnn_model(num_classes=4, use_smpc_head=True, smpc_subcenters=2)
            calib_res = calibrate_open_set_prototypes(
                model=smpc_model,
                dataset_dir=ds_dir,
                classes=classes,
                batch_size=4,
                device="cpu",
                use_smpc=True,
                smpc_subcenters=2,
                spherical_kmeans_fn=spherical_kmeans,
            )
            self.assertFalse(calib_res["train_augment"])
            self.assertFalse(calib_res["val_augment"])
            self.assertTrue(bool(smpc_model.use_open_set.item()))
            self.assertAlmostEqual(float(smpc_model.gamma.item()), 12.0, places=5)
            self.assertGreaterEqual(float(smpc_model.fault_thresholds.min().item()), 0.35 - 1e-6)
            self.assertLessEqual(float(smpc_model.fault_thresholds.max().item()), 0.65 + 1e-6)

            # Test grupowania split_files po kluczu fizycznego nagrania (unikalne ID per klasa)
            cat_dir = tmp_path / "dataset_categorized"
            for cls_idx, cls in enumerate(classes):
                (cat_dir / cls).mkdir(parents=True, exist_ok=True)
                (cat_dir / cls / f"freesound_{99990 + cls_idx}_copyA.wav").write_bytes(b"RIFF")
                (cat_dir / cls / f"freesound_{99990 + cls_idx}_copyB.wav").write_bytes(b"RIFF")
                (cat_dir / cls / f"{cls}_study_HGST_idle_part1.wav").write_bytes(b"RIFF")
                (cat_dir / cls / f"{cls}_study_HGST_idle_part2.wav").write_bytes(b"RIFF")
                (cat_dir / cls / f"{cls}_independent_drive_a.wav").write_bytes(b"RIFF")
                (cat_dir / cls / f"{cls}_independent_drive_b.wav").write_bytes(b"RIFF")

            splits = split_files(cat_dir, drive_map={})
            groups_by_split = {
                s: {f"{lbl}:{extract_recording_group_key(p)}" for p, lbl in flist}
                for s, flist in splits.items()
            }
            self.assertEqual(len(groups_by_split["train"] & groups_by_split["validate"]), 0)
            self.assertEqual(len(groups_by_split["train"] & groups_by_split["test"]), 0)
            self.assertEqual(len(groups_by_split["validate"] & groups_by_split["test"]), 0)

    def test_recording_balanced_sampler_and_specaugment(self):
        """Weryfikuje extract_recording_key_from_npy, WeightedRandomSampler oraz wzmocniony SpecAugment."""
        self.assertEqual(
            extract_recording_key_from_npy(Path("freesound_840484_Hard_Disk_Drive_chunk012.npy")),
            "freesound_840484_Hard_Disk_Drive",
        )
        self.assertEqual(
            extract_recording_key_from_npy(Path("sample_v1_chunk003.npy")),
            "sample",
        )

        spec = SpecAugmentPyTorch()
        t_in = torch.ones((3, 128, 259), dtype=torch.float32)
        t_out = spec(t_in)
        self.assertEqual(t_out.shape, (3, 128, 259))
        self.assertFalse(torch.allclose(t_in, t_out))

        classes = ["beeping", "clicking", "normal", "scratching"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_dir = Path(tmp_dir) / "dataset_encoded"
            rng = np.random.default_rng(11)
            for split in ("train", "validate", "test"):
                for cls in classes:
                    cdir = ds_dir / split / cls
                    cdir.mkdir(parents=True, exist_ok=True)
                    # Jedno długie nagranie (6 okien) vs jedno krótkie nagranie (1 okno)
                    n_long = 6 if split == "train" else 2
                    for i in range(n_long):
                        np.save(cdir / f"long_rec_chunk{i:03d}.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                    np.save(cdir / "short_rec_chunk000.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))

            tr_loader, _, _, cls_out, weights = create_pytorch_dataloaders(
                ds_dir, batch_size=4, balance_by_recording=True, recording_power=0.85
            )
            self.assertEqual(cls_out, classes)
            self.assertIsNotNone(tr_loader.sampler)
            self.assertTrue(torch.allclose(weights, torch.ones(len(classes), dtype=torch.float32)))

            sampler_weights = tr_loader.sampler.weights
            train_labels = tr_loader.dataset.labels
            for c_idx, c_name in enumerate(cls_out):
                cls_sum = float(sum(float(sampler_weights[i].item()) for i, lbl in enumerate(train_labels) if lbl == c_idx))
                expected = 0.52 if c_name == "normal" else (1.0 - 0.52) / (len(cls_out) - 1)
                self.assertAlmostEqual(cls_sum, expected, places=5)

    def test_smpc_signed_embeddings_margin_warmup_and_unit_prototypes(self):
        """Weryfikuje znakowane embeddingi SMPC (brak ReLU), legacy >= 0, set_margin oraz normalizację prototypów."""
        torch.manual_seed(99)
        x = torch.randn(4, 3, 128, 259)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        legacy_model = build_hdd_cnn_model(num_classes=4, use_smpc_head=False).to(self.device)
        legacy_model.eval()
        with torch.no_grad():
            legacy_feats = legacy_model.extract_features(x)
        self.assertGreaterEqual(float(legacy_feats.min().item()), 0.0)

        smpc_model = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3, smpc_scale=16.0
        ).to(self.device)
        smpc_model.eval()
        with torch.no_grad():
            smpc_feats = smpc_model.extract_features(x)
        self.assertLess(float(smpc_feats.min().item()), 0.0)
        self.assertGreater(float(smpc_feats.max().item()), 0.0)

        criterion = SubCenterArcMarginLoss(scale=16.0, margin=0.20, label_smoothing=0.03)
        for m_val in (0.0, 0.20):
            criterion.set_margin(m_val)
            self.assertAlmostEqual(criterion.margin, m_val, places=6)
            cos_sims = torch.tensor(
                [[0.7, 0.1, -0.2, 0.0], [0.0, 0.8, 0.1, -0.1]],
                dtype=torch.float32,
                requires_grad=True,
            )
            loss = criterion(cos_sims, torch.tensor([0, 1], dtype=torch.long))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(cos_sims.grad)
            self.assertTrue(torch.isfinite(cos_sims.grad).all())

        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in smpc_model.named_parameters() if p.requires_grad and n != "smpc_prototypes"], "lr": 1e-3},
            {"params": [smpc_model.smpc_prototypes], "lr": 3e-3, "weight_decay": 0.0},
        ])
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        criterion.set_margin(0.0)
        tr_loss, _ = train_one_epoch(smpc_model, loader, criterion, optimizer, self.device)
        self.assertTrue(np.isfinite(tr_loss))
        proto_norms = torch.norm(smpc_model.smpc_prototypes.detach(), p=2, dim=-1)
        self.assertTrue(torch.allclose(proto_norms, torch.ones_like(proto_norms), atol=1e-5))

    def test_inter_class_separation_loss_and_global_qr_init(self):
        """Weryfikuje globalną inicjalizację QR prototypów oraz karę separacji międzyklasowej (mean/sum)."""
        smpc_model = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3, smpc_scale=16.0
        ).to(self.device)
        max_inter = max_inter_class_prototype_cosine(smpc_model.smpc_prototypes)
        self.assertLess(abs(max_inter), 1e-4)
        init_loss = compute_inter_class_separation_loss(smpc_model.smpc_prototypes, threshold=0.10)
        self.assertAlmostEqual(float(init_loss.item()), 0.0, places=6)

        expected_mean = (1.0 - 0.10) ** 2
        for m in (2, 3, 4):
            w_same = torch.zeros((2, m, 128), dtype=torch.float32)
            w_same[:, :, 0] = 1.0
            sep_default = compute_inter_class_separation_loss(w_same, threshold=0.10)
            sep_mean = compute_inter_class_separation_loss(w_same, threshold=0.10, reduction="mean")
            self.assertAlmostEqual(float(sep_mean.item()), expected_mean, places=5)

            sep_sum = compute_inter_class_separation_loss(w_same, threshold=0.10, reduction="sum")
            self.assertAlmostEqual(float(sep_sum.item()), (m * m) * expected_mean, places=4)
            # Domyślna redukcja musi pozostać 'sum' (skala, pod którą dobrano smpc_inter_lambda)
            self.assertAlmostEqual(float(sep_default.item()), float(sep_sum.item()), places=4)

        with self.assertRaises(ValueError):
            compute_inter_class_separation_loss(smpc_model.smpc_prototypes, threshold=0.10, reduction="invalid")

    def test_normal_logit_bias_buffer_and_calibration(self):
        """Weryfikuje bufor normal_logit_bias, kompatybilność wsteczną oraz walidacyjną kalibrację biasu."""
        base_model = build_hdd_cnn_model(num_classes=4, use_smpc_head=False)
        trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
        self.assertEqual(trainable_params, 1206756)
        self.assertAlmostEqual(float(base_model.normal_logit_bias.item()), 0.0, places=6)

        legacy_state = {k: v for k, v in base_model.state_dict().items() if k != "normal_logit_bias"}
        reloaded = build_hdd_cnn_model(num_classes=4, use_smpc_head=False)
        reloaded.load_state_dict(legacy_state, strict=True)
        self.assertAlmostEqual(float(reloaded.normal_logit_bias.item()), 0.0, places=6)

        smpc_model = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3, smpc_scale=12.0
        ).to(self.device)
        smpc_model.set_fault_prototypes(
            F.normalize(smpc_model.smpc_prototypes[[0, 1, 3]].detach(), p=2, dim=-1),
            torch.tensor([0.30, 0.30, 0.30], dtype=torch.float32),
            gamma=12.0,
            fault_class_indices=[0, 1, 3],
            normal_class_index=2,
        )
        smpc_model.eval()

        torch.manual_seed(7)
        x = torch.randn(6, 3, 128, 259, device=self.device)
        with torch.no_grad():
            p_zero = smpc_model(x, return_logits=False)[:, 2]
            smpc_model.normal_logit_bias.fill_(2.0)
            p_biased = smpc_model(x, return_logits=False)[:, 2]
        self.assertTrue(torch.all(p_biased > p_zero))

        y = torch.tensor([2, 2, 2, 0, 1, 3], dtype=torch.long)
        synth_loader = DataLoader(TensorDataset(x.cpu(), y), batch_size=3, shuffle=False)
        stats = calibrate_normal_logit_bias(
            smpc_model,
            synth_loader,
            normal_idx=2,
            fault_prob_threshold=0.70,
            target_val_fpr=0.10,
            max_bias=6.0,
            step=0.2,
            device=self.device,
        )
        self.assertGreaterEqual(stats["normal_logit_bias"], 0.0)
        self.assertAlmostEqual(
            float(smpc_model.normal_logit_bias.item()), stats["normal_logit_bias"], places=5
        )
        self.assertLessEqual(stats["val_fpr"], 0.10 + 1e-6)

    def test_return_cosines_flag(self):
        """Weryfikuje return_cosines=True (ValueError dla non-SMPC oraz surowe cosinusy przed scale/OOD dla SMPC)."""
        x = torch.randn(3, 3, 128, 259, device=self.device)

        non_smpc_model = build_hdd_cnn_model(num_classes=4, use_smpc_head=False).to(self.device)
        non_smpc_model.eval()
        with self.assertRaises(ValueError):
            non_smpc_model(x, return_cosines=True)

        smpc_model = build_hdd_cnn_model(
            num_classes=4, use_smpc_head=True, smpc_subcenters=3, smpc_scale=16.0
        ).to(self.device)
        smpc_model.set_fault_prototypes(
            F.normalize(smpc_model.smpc_prototypes[[0, 1, 3]].detach(), p=2, dim=-1),
            torch.tensor([0.55, 0.55, 0.55], dtype=torch.float32),
            gamma=12.0,
            fault_class_indices=[0, 1, 3],
            normal_class_index=2,
        )
        smpc_model.normal_logit_bias.fill_(2.5)

        smpc_model.eval()
        with torch.no_grad():
            cos_eval = smpc_model(x, return_cosines=True)
            ref_cos = smpc_model.compute_smpc_class_similarities(
                smpc_model._encode_backbone(x, apply_dropout=False)
            )
            logits_eval = smpc_model(x, return_logits=True)
        self.assertEqual(cos_eval.shape, (3, 4))
        self.assertTrue(torch.all(cos_eval >= -1.0 - 1e-6) and torch.all(cos_eval <= 1.0 + 1e-6))
        self.assertTrue(torch.allclose(cos_eval, ref_cos, atol=1e-6))
        self.assertFalse(torch.allclose(cos_eval, logits_eval))

        smpc_model.train()
        cos_train = smpc_model(x, return_cosines=True)
        self.assertEqual(cos_train.shape, (3, 4))
        self.assertTrue(torch.all(cos_train >= -1.0 - 1e-6) and torch.all(cos_train <= 1.0 + 1e-6))

    def test_spherical_kmeans_unnormalized_input(self):
        """Weryfikuje spherical_kmeans na nieznormalizowanym wejściu o różnych skalach."""
        torch.manual_seed(7)
        base = torch.randn(20, 128, device=self.device)
        scales = torch.cat([torch.full((10, 1), 15.0), torch.full((10, 1), 0.02)], dim=0)
        unnorm_data = base * scales

        centroids = spherical_kmeans(unnorm_data, k=3, max_iters=25)
        self.assertEqual(centroids.shape, (3, 128))
        self.assertEqual(centroids.device, unnorm_data.device)
        norms = torch.norm(centroids, p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(3, device=self.device), atol=1e-5))

    def test_recording_grouping_v1_v2_and_balance_modes(self):
        """Weryfikuje grupowanie _v1/_v2 oraz wagi klas dla balance_by_recording=True i False."""
        self.assertEqual(extract_recording_key_from_npy(Path("driveA_v1_chunk000.npy")), "driveA")
        self.assertEqual(extract_recording_key_from_npy(Path("driveA_v2_chunk001.npy")), "driveA")
        self.assertEqual(extract_recording_key_from_npy(Path("driveA_V1_chunk002.npy")), "driveA")
        self.assertEqual(extract_recording_key_from_npy(Path("driveA_aug2_chunk003.npy")), "driveA")
        self.assertEqual(extract_recording_key_from_npy(Path("driveA_pitch1_chunk004.npy")), "driveA")

        classes = ["clicking", "normal"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_dir = Path(tmp_dir) / "dataset_encoded"
            rng = np.random.default_rng(12)
            for split in ("train", "validate", "test"):
                click_dir = ds_dir / split / "clicking"
                norm_dir = ds_dir / split / "normal"
                click_dir.mkdir(parents=True, exist_ok=True)
                norm_dir.mkdir(parents=True, exist_ok=True)
                if split == "train":
                    for i in range(3):
                        np.save(click_dir / f"base_drive_v1_chunk{i:03d}.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                        np.save(click_dir / f"base_drive_v2_chunk{i:03d}.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                    np.save(click_dir / "other_drive_chunk000.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                    np.save(norm_dir / "healthy_drive_chunk000.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                else:
                    np.save(click_dir / "val_click_chunk000.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))
                    np.save(norm_dir / "val_norm_chunk000.npy", rng.normal(0.0, 1.0, (128, 259, 3)).astype(np.float32))

            p = 0.85
            tr_bal, _, _, cls_bal, w_bal = create_pytorch_dataloaders(
                ds_dir, batch_size=4, balance_by_recording=True, recording_power=p, normal_target_share=0.52
            )
            self.assertEqual(cls_bal, classes)
            self.assertIsInstance(tr_bal.sampler, torch.utils.data.WeightedRandomSampler)
            self.assertTrue(torch.allclose(w_bal, torch.ones(len(classes), dtype=torch.float32)))

            sw = tr_bal.sampler.weights
            fpaths = tr_bal.dataset.file_paths
            base_mass = sum(float(sw[i].item()) for i, fp in enumerate(fpaths) if fp.name.startswith("base_drive_"))
            other_mass = sum(float(sw[i].item()) for i, fp in enumerate(fpaths) if fp.name.startswith("other_drive_"))
            self.assertAlmostEqual(base_mass / other_mass, 6.0 ** (1.0 - p), places=5)

            tr_unbal, _, _, cls_unbal, w_unbal = create_pytorch_dataloaders(
                ds_dir, batch_size=4, balance_by_recording=False
            )
            self.assertEqual(cls_unbal, classes)
            self.assertNotIsInstance(tr_unbal.sampler, torch.utils.data.WeightedRandomSampler)
            self.assertFalse(torch.allclose(w_unbal, torch.ones(len(classes), dtype=torch.float32)))


if __name__ == "__main__":
    unittest.main()
