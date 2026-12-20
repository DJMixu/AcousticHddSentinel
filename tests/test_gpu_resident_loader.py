#!/usr/bin/env python3
"""GpuResidentLoader i spec_augment_batch: zgodność z DataLoaderem (kolejność próbek) i z SpecAugmentPyTorch (rozkład)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from dataset_pytorch import (  # noqa: E402
    GpuResidentLoader, HddNpyDataset, SpecAugmentPyTorch, make_gpu_resident, spec_augment_batch,
)

H, W = 128, 259


def make_files(root: Path, n: int):
    files, labels = [], []
    for i in range(n):
        x = np.full((H, W, 3), float(i + 1), dtype=np.float32)  # wartość = numer próbki, łatwo rozpoznać
        p = root / f"rec{i}_chunk000.npy"
        np.save(p, x)
        files.append(p)
        labels.append(i % 4)
    return files, labels


def mask_stats(x: torch.Tensor):
    """Dla batcha z maskami (bez szumu i gainu): liczba wyzerowanych wierszy (częstotliwości) i kolumn (czas)."""
    zero = x[:, 0] == 0  # (B, H, W)
    rows = zero.all(dim=2).sum(dim=1).float()
    cols = zero.all(dim=1).sum(dim=1).float()
    return rows, cols


def runs(mask_1d: torch.Tensor):
    """Długości ciągłych pasm True."""
    out, cur = [], 0
    for v in mask_1d.tolist():
        if v:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


class TestGpuResidentLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.files, cls.labels = make_files(Path(cls.tmp.name), 37)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _loader(self, augment=False, drop_last=False, weighted=True, seed=5):
        ds = HddNpyDataset(self.files, self.labels, is_training=True, augment=augment, preload=True)
        gen = torch.Generator().manual_seed(seed)
        if weighted:
            w = torch.DoubleTensor([1.0 + (i % 3) for i in range(len(self.files))])
            sampler = WeightedRandomSampler(w, num_samples=len(self.files), replacement=True, generator=gen)
            return DataLoader(ds, batch_size=8, sampler=sampler, drop_last=drop_last)
        return DataLoader(ds, batch_size=8, shuffle=True, generator=gen, drop_last=drop_last)

    def test_same_sample_order_as_dataloader(self):
        for weighted in (True, False):
            ref = [(x[:, 0, 0, 0].tolist(), y.tolist()) for x, y in self._loader(weighted=weighted)]
            res = [(x[:, 0, 0, 0].tolist(), y.tolist())
                   for x, y in GpuResidentLoader(self._loader(weighted=weighted), "cpu", seed=1)]
            self.assertEqual(ref, res, f"weighted={weighted}")

    def test_len_and_drop_last(self):
        for drop_last in (False, True):
            dl = self._loader(drop_last=drop_last)
            gl = GpuResidentLoader(self._loader(drop_last=drop_last), "cpu", seed=1)
            self.assertEqual(len(gl), len(dl))
            self.assertEqual(len(list(gl)), len(list(dl)))
            self.assertEqual([x.shape[0] for x, _ in gl], [x.shape[0] for x, _ in dl])

    def test_no_augment_returns_exact_tensors(self):
        gl = GpuResidentLoader(self._loader(augment=False), "cpu", seed=1)
        for x, y in gl:
            vals = x[:, 0, 0, 0]
            self.assertTrue(torch.equal(x, vals[:, None, None, None].expand_as(x)))

    def test_augment_flag_read_at_iteration(self):
        """Kalibracja OOD przełącza dataset.augment; loader ma to uszanować bez przebudowy."""
        loader = self._loader(augment=True)
        gl = GpuResidentLoader(loader, "cpu", seed=1)
        loader.dataset.augment = False
        x, _ = next(iter(gl))
        vals = x[:, 0, 0, 0]
        self.assertTrue(torch.equal(x, vals[:, None, None, None].expand_as(x)))

    def test_attributes_like_dataloader(self):
        loader = self._loader()
        gl = GpuResidentLoader(loader, "cpu", seed=1)
        self.assertIs(gl.dataset, loader.dataset)
        self.assertIs(gl.sampler, loader.sampler)
        self.assertIsInstance(gl.sampler, WeightedRandomSampler)

    def test_make_gpu_resident_cpu_passthrough(self):
        loader = self._loader()
        self.assertIs(make_gpu_resident(loader, "cpu"), loader)


class TestSpecAugmentBatch(unittest.TestCase):
    P = dict(max_freq_mask=12, max_time_mask=24, num_freq_masks=2, num_time_masks=2)

    def test_mask_geometry(self):
        g = torch.Generator().manual_seed(0)
        x = torch.ones((400, 3, H, W))
        out = spec_augment_batch(x, **self.P, noise_std=0.0, gain_range=None, generator=g)
        zero = out[:, 0] == 0
        for i in range(out.shape[0]):
            rows = zero[i].all(dim=1)
            cols = zero[i].all(dim=0)
            # Maska zeruje wszystkie kanały jednakowo.
            self.assertTrue(torch.equal(out[i, 0] == 0, out[i, 2] == 0))
            r, c = runs(rows), runs(cols)
            self.assertLessEqual(len(r), 2)
            self.assertLessEqual(len(c), 2)
            # Dwa pasma mogą się zlać: suma <= 2 * max.
            self.assertLessEqual(sum(r), 2 * 12)
            self.assertLessEqual(sum(c), 2 * 24)
            # Poza pasmami nic nie jest zmienione.
            keep = ~(rows[:, None] | cols[None, :])
            self.assertTrue(torch.all(out[i, :, keep] == 1.0))

    def test_distribution_matches_per_sample_version(self):
        n = 3000
        torch.manual_seed(0)
        sa = SpecAugmentPyTorch(**self.P, noise_std=0.0, gain_range=(1.0, 1.0))
        ref = torch.stack([sa(torch.ones((3, H, W))) for _ in range(n)])
        g = torch.Generator().manual_seed(1)
        new = spec_augment_batch(torch.ones((n, 3, H, W)), **self.P, noise_std=0.0, gain_range=None, generator=g)
        r_ref, c_ref = mask_stats(ref)
        r_new, c_new = mask_stats(new)
        # Średnia liczba zamaskowanych wierszy ~ 11.7, kolumn ~ 23.5; SE ~ 0.12 / 0.25 przy n = 3000.
        self.assertAlmostEqual(r_ref.mean().item(), r_new.mean().item(), delta=0.6)
        self.assertAlmostEqual(c_ref.mean().item(), c_new.mean().item(), delta=1.2)
        self.assertAlmostEqual(r_ref.std().item(), r_new.std().item(), delta=0.6)
        self.assertAlmostEqual(c_ref.std().item(), c_new.std().item(), delta=1.2)
        # Brak maski (długość 0 w obu losowaniach) w podobnym odsetku próbek.
        self.assertAlmostEqual((r_ref == 0).float().mean().item(), (r_new == 0).float().mean().item(), delta=0.02)

    def test_noise_and_gain(self):
        g = torch.Generator().manual_seed(0)
        x = torch.zeros((2000, 3, 8, 8))
        out = spec_augment_batch(x, 0, 0, 0, 0, noise_std=0.015, gain_range=None, generator=g)
        self.assertAlmostEqual(out.std().item(), 0.015, delta=0.0005)
        y = torch.ones((2000, 3, 8, 8))
        out = spec_augment_batch(y, 0, 0, 0, 0, noise_std=0.0, gain_range=(0.9, 1.1), generator=g)
        per = out[:, 0, 0, 0]
        self.assertTrue(torch.all(out == per[:, None, None, None]))
        self.assertGreaterEqual(per.min().item(), 0.9)
        self.assertLessEqual(per.max().item(), 1.1)
        self.assertAlmostEqual(per.mean().item(), 1.0, delta=0.005)

    def test_deterministic_with_seed(self):
        x = torch.ones((16, 3, H, W))
        a = spec_augment_batch(x, **self.P, noise_std=0.015, gain_range=(0.9, 1.1),
                               generator=torch.Generator().manual_seed(3))
        b = spec_augment_batch(x, **self.P, noise_std=0.015, gain_range=(0.9, 1.1),
                               generator=torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(torch.cuda.is_available(), "brak GPU")
class TestOnGpu(unittest.TestCase):
    def test_gpu_loader_matches_cpu_order(self):
        with tempfile.TemporaryDirectory() as t:
            files, labels = make_files(Path(t), 21)

            def loader():
                ds = HddNpyDataset(files, labels, is_training=True, augment=False, preload=True)
                s = WeightedRandomSampler(torch.DoubleTensor([1.0] * 21), 21, True,
                                          generator=torch.Generator().manual_seed(9))
                return DataLoader(ds, batch_size=4, sampler=s)

            ref = [x[:, 0, 0, 0].tolist() for x, _ in loader()]
            gl = make_gpu_resident(loader(), "cuda:0", seed=1)
            self.assertIsInstance(gl, GpuResidentLoader)
            res = [x[:, 0, 0, 0].cpu().tolist() for x, _ in gl]
            self.assertEqual(ref, res)
            xb, _ = next(iter(gl))
            self.assertEqual(xb.device.type, "cuda")


if __name__ == "__main__":
    unittest.main(verbosity=1)
