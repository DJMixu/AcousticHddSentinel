#!/usr/bin/env python3
"""
Testy składu klasy 'normal' w samplerze oraz podziału po fizycznym dysku (decyzje z 2026-12-16).
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

# Bez GPU: sampler i loadery mają działać na CPU, szybko.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.dataset_pytorch import (  # noqa: E402
    _cap_shares, compute_recording_shares, create_pytorch_dataloaders, normal_subgroup,
)
from ml.hdd_audio_encoder import largest_remainder_quotas, load_drive_map, split_files  # noqa: E402


class TestNormalComposition(unittest.TestCase):
    def test_subgroups(self):
        self.assertEqual(normal_subgroup("oe_keyboard_typing_01"), "oe")
        self.assertEqual(normal_subgroup("synth_hdd_7200_03"), "synth")
        self.assertEqual(normal_subgroup("github_hdds_idle"), "real")
        self.assertEqual(normal_subgroup("freesound_829472_1TB_Seagate"), "real")

    def test_composition_holds_despite_many_oe_recordings(self):
        masses = {f"oe_x_{i}": 1.0 for i in range(60)}
        masses.update({f"synth_{i}": 1.0 for i in range(45)})
        masses.update({f"real_{i}": 1.0 for i in range(30)})
        shares = compute_recording_shares(masses, is_normal=True, drive_of=lambda r: r,
                                          normal_composition={"real": 0.65, "oe": 0.18, "synth": 0.17})
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        by = {g: sum(s for r, s in shares.items() if normal_subgroup(r) == g) for g in ("real", "oe", "synth")}
        self.assertAlmostEqual(by["real"], 0.65, places=9)
        self.assertAlmostEqual(by["oe"], 0.18, places=9)
        self.assertAlmostEqual(by["synth"], 0.17, places=9)

    def test_missing_subgroup_is_renormalized(self):
        shares = compute_recording_shares({"real_a": 1.0, "oe_b": 1.0}, is_normal=True,
                                          normal_composition={"real": 0.65, "oe": 0.18, "synth": 0.17})
        self.assertAlmostEqual(shares["real_a"], 0.65 / 0.83, places=9)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)

    def test_drive_cap_limits_one_physical_drive(self):
        # 4 nagrania jednego dysku i 16 pojedynczych: bez limitu dysk miałby 20% podgrupy 'real'.
        masses = {f"github_hdds_{i}": 1.0 for i in range(4)}
        masses.update({f"real_{i}": 1.0 for i in range(16)})
        drive = lambda r: "github_hdds" if r.startswith("github_hdds") else r
        shares = compute_recording_shares(masses, is_normal=True, drive_of=drive,
                                          normal_composition={"real": 1.0}, normal_drive_cap=0.10)
        self.assertAlmostEqual(sum(v for k, v in shares.items() if k.startswith("github_hdds")), 0.10, places=9)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)

    def test_fault_class_is_proportional(self):
        shares = compute_recording_shares({"oe_a": 1.0, "b": 3.0}, is_normal=False)
        self.assertAlmostEqual(shares["b"], 0.75, places=9)

    def test_cap_infeasible_falls_back_to_uniform(self):
        out = _cap_shares({"a": 5.0, "b": 1.0}, cap=0.1)
        self.assertAlmostEqual(out["a"], 0.5, places=9)
        self.assertAlmostEqual(out["b"], 0.5, places=9)


class TestDriveSplit(unittest.TestCase):
    def test_same_drive_across_classes_lands_in_one_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cat"
            y = np.zeros(22050, dtype=np.float32)
            names = {"beeping": [f"b{i}.wav" for i in range(8)] + ["Seagate 1.5TB Beeping.wav"],
                     "clicking": [f"c{i}.wav" for i in range(8)] + ["Seagate 1.5TB Clicking.wav"]}
            rows = ["plik,klasa,zrodlo,autor,drive_id,pewnosc,uzasadnienie"]
            for cls, files in names.items():
                (root / cls).mkdir(parents=True)
                for n in files:
                    sf.write(str(root / cls / n), y, 22050)
                    drive = "seagate_1.5tb" if "1.5TB" in n else f"{cls}_{n}"
                    rows.append(f"{cls}/{n},{cls},x,,{drive},pewny,")
            map_path = Path(tmp) / "map.csv"
            map_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            dmap = load_drive_map(map_path)
            for seed in range(20):
                splits = split_files(root, seed=seed, drive_map=dmap)
                where = {sp for sp, items in splits.items() for p, _ in items if "1.5TB" in p.name}
                self.assertEqual(len(where), 1, f"seed={seed}: dysk w splitach {where}")

    def test_missing_map_file_raises(self):
        # Audyt M4: brak mapy nie może cicho zmienić grupowania.
        with self.assertRaises(FileNotFoundError):
            load_drive_map(Path("/nonexistent/map.csv"))

    def test_map_without_drive_id_column_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "map.csv"
            map_path.write_text("plik,klasa\nbeeping/a.wav,beeping\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_drive_map(map_path)

    @staticmethod
    def _write_tree(root: Path, names: dict, drive_of=lambda cls, stem: f"{cls}_{stem}") -> dict:
        """Zapisuje pliki WAV i zwraca mapę dysków per plik (klucz jak w load_drive_map)."""
        y = np.zeros(22050, dtype=np.float32)
        dmap = {}
        for cls, files in names.items():
            (root / cls).mkdir(parents=True, exist_ok=True)
            for n in files:
                sf.write(str(root / cls / n), y, 22050)
                stem = Path(n).stem.lower()
                dmap[(cls, stem)] = f"drive:{drive_of(cls, stem)}"
        return dmap

    def test_adding_group_in_one_class_keeps_other_class_split(self):
        # Audyt M4: RNG per klasa. Mapa dysków per plik, żeby było 10 różnych grup na klasę
        # (bez niej wszystkie 'clicking_<i>' zwijają się do jednej grupy 'clicking' i test jest pusty).
        import ml.hdd_audio_encoder as enc
        from ml.hdd_audio_encoder import resolve_group_key
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cat"
            names = {cls: [f"{cls}_{i}.wav" for i in range(10)] for cls in ("beeping", "clicking")}
            dmap = self._write_tree(root, names)
            groups = [resolve_group_key(root / "clicking" / n, "clicking", dmap) for n in names["clicking"]]
            self.assertEqual(len(set(groups)), 10)

            def clicking_split(drive_map):
                sp = split_files(root, seed=42, drive_map=drive_map)
                return {name: sorted(p.name for p, c in items if c == "clicking") for name, items in sp.items()}

            before = clicking_split(dmap)
            self.assertTrue(all(before[k] for k in ("train", "validate", "test")), before)
            # Trzy nowe dyski w 'beeping': przy 1-2 nowych grupach wspólny RNG przypadkiem daje ten sam split.
            extra = [f"beeping_extra{i}.wav" for i in range(3)]
            dmap.update(self._write_tree(root, {"beeping": extra}))
            self.assertEqual(before, clicking_split(dmap))

            # Kontrola czułości: przy wspólnym RNG dla klas ten sam scenariusz musi zmienić split 'clicking'.
            orig_random = enc.random.Random
            shared = {}

            class SharedRandom:
                def __new__(cls, seed=None):
                    if "rng" not in shared:
                        shared["rng"] = orig_random(seed)
                    return shared["rng"]

            dmap_small = {k: v for k, v in dmap.items() if not k[1].startswith("beeping_extra")}
            for n in extra:
                (root / "beeping" / n).unlink()
            try:
                enc.random.Random = SharedRandom
                shared.clear()
                mut_before = clicking_split(dmap_small)
                dmap.update(self._write_tree(root, {"beeping": extra}))
                shared.clear()
                mut_after = clicking_split(dmap)
            finally:
                enc.random.Random = orig_random
            self.assertNotEqual(mut_before, mut_after, "scenariusz nie wykrywa wspólnego RNG dla klas")

    def test_several_files_of_one_drive_in_one_class_stay_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cat"
            names = {"clicking": [f"c{i}.wav" for i in range(10)] + [f"wd_blue_take{i}.wav" for i in range(4)]}
            dmap = self._write_tree(
                root, names, drive_of=lambda cls, stem: "wd_blue" if stem.startswith("wd_blue") else f"{cls}_{stem}")
            for seed in range(20):
                splits = split_files(root, seed=seed, drive_map=dmap)
                where = {sp for sp, items in splits.items() for p, _ in items if p.name.startswith("wd_blue")}
                self.assertEqual(len(where), 1, f"seed={seed}: dysk w splitach {where}")
                n = sum(1 for items in splits.values() for p, _ in items if p.name.startswith("wd_blue"))
                self.assertEqual(n, 4)

    def test_github_hdds_always_in_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cat"
            names = {cls: [f"r{i}.wav" for i in range(10)] + [f"github_hdds_{cls}_{i}.wav" for i in range(5)]
                     for cls in ("normal", "clicking")}
            # Każde nagranie github_hdds_* na osobnym dysku, żeby trafiło do puli grup, gdyby nie reguła train.
            dmap = self._write_tree(root, names)
            for seed in range(20):
                splits = split_files(root, seed=seed, drive_map=dmap)
                for sp in ("validate", "test"):
                    bad = [p.name for p, _ in splits[sp] if p.name.startswith("github_hdds_")]
                    self.assertEqual(bad, [], f"seed={seed}: {sp} zawiera {bad}")
                    self.assertTrue(splits[sp], f"seed={seed}: pusty {sp}")
                n_train = sum(1 for p, _ in splits["train"] if p.name.startswith("github_hdds_"))
                self.assertEqual(n_train, 10)


class TestQuotaModeL14(unittest.TestCase):
    """L14: kwoty metodą największej reszty i klasa < 3 grup do train (tylko quota_mode='largest_remainder')."""

    RATIOS = (0.68, 0.14, 0.18)

    def test_largest_remainder_sums_and_min_one(self):
        for n in range(0, 60):
            q = largest_remainder_quotas(n, self.RATIOS)
            self.assertEqual(sum(q), n, n)
            if n >= 3:
                self.assertTrue(all(x >= 1 for x in q), (n, q))
        self.assertEqual(largest_remainder_quotas(10, self.RATIOS), (7, 1, 2))
        self.assertEqual(largest_remainder_quotas(3, self.RATIOS), (1, 1, 1))

    def _tree(self, tmp, counts):
        root = Path(tmp) / "cat"
        y = np.zeros(2205, dtype=np.float32)
        for cls, n in counts.items():
            (root / cls).mkdir(parents=True)
            for i in range(n):
                sf.write(str(root / cls / f"{cls} {'abcdefghijklmnop'[i] * 3} drive.wav"), y, 22050)
        return root

    def test_small_class_goes_to_train_and_floor_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp, {"beeping": 2, "normal": 10})
            lr = split_files(root, seed=1, drive_map={}, quota_mode="largest_remainder")
            beep = {sp for sp, items in lr.items() for _, c in items if c == "beeping"}
            self.assertEqual(beep, {"train"})
            n_norm = {sp: sum(1 for _, c in items if c == "normal") for sp, items in lr.items()}
            self.assertEqual(n_norm, {"train": 7, "validate": 1, "test": 2})
            a = split_files(root, seed=1, drive_map={})
            b = split_files(root, seed=1, drive_map={}, quota_mode="floor")
            self.assertEqual(a, b)
            with self.assertRaises(ValueError):
                split_files(root, seed=1, drive_map={}, quota_mode="round")


class TestRecordingBalancedSampler(unittest.TestCase):
    """Sampler create_pytorch_dataloaders(balance_by_recording=True) na małym zbiorze .npy (CPU)."""

    # klasa -> {nagranie: liczba okien}
    LAYOUT = {
        "beeping": {"bp_a": 3},
        "clicking": {"clk_a": 1, "clk_b": 4},
        "normal": {"nrm_a": 2, "nrm_b": 5, "nrm_c": 1},
    }

    def _weights(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.zeros((128, 259, 3), dtype=np.float32)
            for cls, recs in self.LAYOUT.items():
                d = Path(tmp) / "train" / cls
                d.mkdir(parents=True)
                for rec, n in recs.items():
                    for i in range(n):
                        np.save(d / f"{rec}_chunk{i}.npy", x)
            train_loader, _, _, classes, _ = create_pytorch_dataloaders(
                tmp, batch_size=4, num_workers=0, augment_train=False, preload=False,
                balance_by_recording=True, seed=0, normal_composition={"real": 1.0},
                normal_drive_cap=None, **kw)
            ds = train_loader.dataset
            files = list(getattr(ds, "file_paths", None) or getattr(ds, "files", None) or [])
            labels = list(getattr(ds, "labels", None) or [])
            weights = train_loader.sampler.weights.double().numpy()
        self.assertEqual(len(files), len(weights))
        recs = [Path(f).stem.rsplit("_chunk", 1)[0] for f in files]
        cls_of = [classes[l] for l in labels]
        return weights / weights.sum(), recs, cls_of

    def test_normal_mass_share_matches_target(self):
        for target in (0.52, 0.30, 0.80):
            w, _, cls_of = self._weights(normal_target_share=target, recording_power=1.0)
            normal = sum(wi for wi, c in zip(w, cls_of) if c == "normal")
            self.assertAlmostEqual(normal, target, places=9)
            for c in ("beeping", "clicking"):
                self.assertAlmostEqual(sum(wi for wi, cc in zip(w, cls_of) if cc == c), (1 - target) / 2, places=9)

    def test_equal_mass_per_recording_within_class(self):
        # recording_power=1.0: masa nagrania n_win^0 = 1, więc waga okna = udział nagrania / n_win.
        w, recs, cls_of = self._weights(normal_target_share=0.52, recording_power=1.0)
        for cls, layout in self.LAYOUT.items():
            per_rec = {r: sum(wi for wi, rr in zip(w, recs) if rr == r) for r in layout}
            vals = list(per_rec.values())
            for v in vals:
                self.assertAlmostEqual(v, vals[0], places=9, msg=f"{cls}: {per_rec}")
            for r, n in layout.items():
                win = [wi for wi, rr in zip(w, recs) if rr == r]
                self.assertEqual(len(win), n)
                self.assertTrue(np.allclose(win, win[0]), f"{r}: nierówne wagi okien {win}")


class TestSafeOutputDir(unittest.TestCase):
    def test_output_equal_to_input_is_rejected_and_input_survives(self):
        from ml.hdd_audio_encoder import process_dataset
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "x" / "data"
            (d / "normal").mkdir(parents=True)
            marker = d / "normal" / "a.wav"
            sf.write(str(marker), np.zeros(22050, dtype=np.float32), 22050)
            with self.assertRaises(ValueError):
                process_dataset(input_dir=d, output_dir=d)
            self.assertTrue(marker.exists())

    def test_protected_dirs_rejected(self):
        from ml.hdd_audio_encoder import PROJECT_ROOT, assert_safe_output_dir
        for bad in (Path("/"), Path.home(), PROJECT_ROOT, PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "raw"):
            with self.assertRaises(ValueError):
                assert_safe_output_dir(bad)

    def test_missing_input_rejected(self):
        from ml.hdd_audio_encoder import assert_safe_output_dir
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                assert_safe_output_dir(Path(tmp) / "a" / "out", Path(tmp) / "a" / "missing")


class TestNearDuplicate(unittest.TestCase):
    def test_excerpt_of_longer_recording_is_flagged(self):
        # Audyt M6: 10-sekundowy wycinek 40-sekundowego pliku, rekompresja symulowana szumem.
        from ml.prepare_audio_dataset import DUP_SR, max_shifted_correlation
        rng = np.random.default_rng(0)
        long_sig = rng.standard_normal(40 * DUP_SR).astype(np.float32)
        excerpt = long_sig[13 * DUP_SR:23 * DUP_SR] + 0.3 * rng.standard_normal(10 * DUP_SR).astype(np.float32)
        corr, lag = max_shifted_correlation(excerpt, long_sig)
        self.assertGreater(corr, 0.9)
        self.assertAlmostEqual(lag, 13.0, places=2)
        other = rng.standard_normal(10 * DUP_SR).astype(np.float32)
        self.assertLess(max_shifted_correlation(other, long_sig)[0], 0.1)


class TestFilenameLabels(unittest.TestCase):
    def test_bearings_does_not_hit_ring_rule(self):
        # Audyt H2
        from ml.prepare_audio_dataset import classify_by_filename
        self.assertIsNone(classify_by_filename("toshiba_degrading_bearings-1.mp3"))
        self.assertEqual(classify_by_filename("Seagate-grenada-ring-A105202.mp3"), "scratching")
        self.assertEqual(classify_by_filename("acs_badhead1_mp3.wav"), "clicking")


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
