#!/usr/bin/env python3
"""
Testy składu klasy 'normal' w samplerze oraz podziału po fizycznym dysku (decyzje z 2026-12-16).
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.dataset_pytorch import _cap_shares, compute_recording_shares, normal_subgroup  # noqa: E402
from ml.hdd_audio_encoder import load_drive_map, split_files  # noqa: E402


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

    def test_missing_map_file_gives_empty_map(self):
        self.assertEqual(load_drive_map(Path("/nonexistent/map.csv")), {})


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
