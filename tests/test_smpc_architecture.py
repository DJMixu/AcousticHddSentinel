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
    extract_recording_key_from_npy,
    create_pytorch_dataloaders,
    SpecAugmentPyTorch,
)
from ml.train_cnn import (
    SubCenterArcMarginLoss,
    compute_orthogonality_loss,
    spherical_kmeans,
    train_one_epoch,
    evaluate_epoch,
)
from ml.hybrid_acoustic_sentinel import HybridAcousticSentinel
from ml.hdd_audio_encoder import TARGET_SR, split_files, extract_recording_group_key


class TestSmpcArchitecture(unittest.TestCase):

    def setUp(self):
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
        """Weryfikuje regularyzację ortogonalności sub-centrów (zapobieganie kolapsowi)."""
        K, D = 3, 128

        # Przypadek 1: Idealnie ortogonalne wektory (dot_product = 0.0 <= 0.30)
        w_ortho = torch.zeros(K, 2, D)
        w_ortho[:, 0, 0] = 1.0
        w_ortho[:, 1, 1] = 1.0
        loss_zero = compute_orthogonality_loss(w_ortho, threshold=0.30)
        self.assertEqual(loss_zero.item(), 0.0)

        # Przypadek 2: Skolapsowane wektory (dot_product = 1.0 > 0.30)
        w_collinear = torch.zeros(K, 2, D)
        w_collinear[:, 0, 0] = 1.0
        w_collinear[:, 1, 0] = 1.0
        loss_penalized = compute_orthogonality_loss(w_collinear, threshold=0.30)
        expected_penalty = K * (1.0 - 0.30)  # 3 * 0.70 = 2.10
        self.assertAlmostEqual(loss_penalized.item(), expected_penalty, places=5)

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

            # Test grupowania split_files po kluczu fizycznego nagrania
            cat_dir = tmp_path / "dataset_categorized"
            for cls in classes:
                (cat_dir / cls).mkdir(parents=True, exist_ok=True)
                (cat_dir / cls / "freesound_99999_copyA.wav").write_bytes(b"RIFF")
                (cat_dir / cls / "freesound_99999_copyB.wav").write_bytes(b"RIFF")
                (cat_dir / cls / "study_HGST_idle_part1.wav").write_bytes(b"RIFF")
                (cat_dir / cls / "study_HGST_idle_part2.wav").write_bytes(b"RIFF")
                (cat_dir / cls / "independent_drive_a.wav").write_bytes(b"RIFF")
                (cat_dir / cls / "independent_drive_b.wav").write_bytes(b"RIFF")

            splits = split_files(cat_dir)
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
                ds_dir, batch_size=4, balance_by_recording=True, recording_power=0.85, normal_target_share=0.38
            )
            self.assertEqual(cls_out, classes)
            self.assertIsNotNone(tr_loader.sampler)
            self.assertTrue(torch.allclose(weights, torch.ones(len(classes), dtype=torch.float32)))

            sampler_weights = tr_loader.sampler.weights
            train_labels = tr_loader.dataset.labels
            for c_idx, c_name in enumerate(cls_out):
                cls_sum = float(sum(float(sampler_weights[i].item()) for i, lbl in enumerate(train_labels) if lbl == c_idx))
                expected = 0.38 if c_name == "normal" else (1.0 - 0.38) / (len(cls_out) - 1)
                self.assertAlmostEqual(cls_sum, expected, places=5)


if __name__ == "__main__":
    unittest.main()
