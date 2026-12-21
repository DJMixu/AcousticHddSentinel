"""Plik spoza train-only bez wpisu w mapie nagranie -> dysk musi zatrzymać split_files (TODO: brak cichego klucza z nazwy)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.hdd_audio_encoder import find_unmapped_files, load_drive_map, split_files  # noqa: E402


class TestUnmappedDriveKey(unittest.TestCase):
    def _make(self, tmp, mapped, unmapped, train_only=()):
        root = Path(tmp) / "cat"
        (root / "clicking").mkdir(parents=True)
        y = np.zeros(22050, dtype=np.float32)
        rows = ["plik,klasa,zrodlo,autor,drive_id,pewnosc,uzasadnienie"]
        for n in list(mapped) + list(unmapped) + list(train_only):
            sf.write(str(root / "clicking" / n), y, 22050)
        for n in mapped:
            rows.append(f"clicking/{n},clicking,x,,d_{Path(n).stem},pewny,")
        map_path = Path(tmp) / "map.csv"
        map_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return root, (load_drive_map(map_path) if mapped else {})

    def test_unmapped_files_raise_listing_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, dmap = self._make(tmp, [f"m{i}.wav" for i in range(6)], ["u1.wav", "u2.wav"])
            with self.assertRaises(ValueError) as cm:
                split_files(root, seed=42, drive_map=dmap)
            msg = str(cm.exception)
            self.assertIn("clicking/u1.wav", msg)
            self.assertIn("clicking/u2.wav", msg)
            self.assertIn("2 plik", msg)

    def test_train_only_files_do_not_need_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            to = ["synth_a.wav", "oe_b.wav", "github_hdds_c.wav", "SYNTH_d.wav"]
            root, dmap = self._make(tmp, [f"m{i}.wav" for i in range(6)], [], to)
            self.assertEqual(find_unmapped_files(root, dmap), [])
            splits = split_files(root, seed=42, drive_map=dmap)
            train_names = {p.name for p, _ in splits["train"]}
            self.assertTrue(set(to) <= train_names)

    def test_allow_unmapped_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, dmap = self._make(tmp, [f"m{i}.wav" for i in range(6)], ["u1.wav"])
            splits = split_files(root, seed=42, drive_map=dmap, allow_unmapped=True)
            self.assertEqual(sum(len(v) for v in splits.values()), 7)

    def test_empty_map_keeps_name_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = self._make(tmp, [], [f"u{i}.wav" for i in range(6)])
            splits = split_files(root, seed=42, drive_map={})
            self.assertEqual(sum(len(v) for v in splits.values()), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
