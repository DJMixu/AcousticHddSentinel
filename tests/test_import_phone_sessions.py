#!/usr/bin/env python3
"""scripts/import_phone_sessions.py: podział po dysku, trwały przydział, etykieta użytkownika, bezpieczny ZIP."""
import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import import_phone_sessions as ips  # noqa: E402


def meta(label, drive, ts, verdict="clicking", mic="phone_builtin"):
    return {"timestamp_ms": ts, "model_verdict": verdict, "model_fault": True, "user_label": label,
            "drive_id": drive, "mic_type": mic, "device": "Pixel 7"}


def W(b):
    import wave
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes(b)
    return f.getvalue()


def make_zip(path, sessions, extra=()):
    with zipfile.ZipFile(path, "w") as z:
        for stem, (m, wav) in sessions.items():
            z.writestr(f"sessions/{stem}.session_raw.wav", wav)
            if m is not None:
                z.writestr(f"sessions/{stem}.session_raw.json", json.dumps(m))
        for name, data in extra:
            z.writestr(name, data)


class TestImportPhoneSessions(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "data").mkdir()
        self.map = self.root / "data" / "recording_drive_map.csv"
        self.map.write_text(",".join(ips.MAP_FIELDS) + "\nnormal/x.wav,normal,web,,d0,pewny,\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def run_import(self, zp, *extra):
        out = io.StringIO()
        old = sys.stdout
        sys.stdout = out
        try:
            rc = ips.main([str(zp), "--root", str(self.root), *extra])
        finally:
            sys.stdout = old
        return rc, out.getvalue()

    def test_split_by_drive_labels_and_skips(self):
        # Dwa dyski o znanych przydziałach (hash) + pominięcia.
        drives = {}
        for i in range(40):
            d = f"disk{i}"
            drives.setdefault(ips.hash_split(ips.normalize_drive_id(d), 0.5), d)
            if len(drives) == 2:
                break
        hd, dd = drives["holdout"], drives["dataset"]
        zp = self.root / "s.zip"
        make_zip(zp, {
            "rec_1": (meta("normal", hd, 1), W(b"A" * 50)),
            "rec_2": (meta("clicking", hd, 2, verdict="normal"), W(b"B" * 50)),
            "rec_3": (meta("scratching", dd, 3), W(b"C" * 50)),
            "rec_4": (meta(None, dd, 4), W(b"D" * 50)),
            "rec_5": (meta("unknown", dd, 5), W(b"E" * 50)),
            "rec_6": (meta("normal", "  ", 6), W(b"F" * 50)),
            "rec_7": (None, W(b"G" * 50)),
        }, extra=[("../evil.wav", b"x"), ("sessions/../../x.session_raw.wav", b"y")])
        rc, out = self.run_import(zp)
        self.assertEqual(rc, 0)
        hn, dn = ips.normalize_drive_id(hd), ips.normalize_drive_id(dd)
        self.assertTrue((self.root / f"data/holdout_phone/normal/{hn}_1.wav").exists())
        # etykieta = user_label, nie model_verdict
        self.assertTrue((self.root / f"data/holdout_phone/clicking/{hn}_2.wav").exists())
        self.assertTrue((self.root / f"data/raw/phone_sessions/scratching/{dn}_3.wav").exists())
        self.assertEqual(len(list(self.root.rglob("*.wav"))), 3)
        self.assertFalse((self.root.parent / "evil.wav").exists())
        self.assertIn("pominięto wpis ZIP", out)
        # mapa dysków: tylko nagrania z bazy, nigdy z holdoutu
        rows = list(csv.DictReader(self.map.open(encoding="utf-8")))
        phone = [r for r in rows if r["zrodlo"] == "phone"]
        self.assertEqual([(r["plik"], r["drive_id"]) for r in phone], [(f"scratching/{dn}_3.wav", dn)])
        assign = ips.load_assignment(self.root / "data/phone_drive_assignment.csv")
        self.assertEqual({k: v["split"] for k, v in assign.items()}, {hn: "holdout", dn: "dataset"})

    def test_assignment_is_persistent_and_duplicates_skipped(self):
        zp = self.root / "a.zip"
        make_zip(zp, {"rec_1": (meta("normal", "Drive X", 10), W(b"Z" * 40))})
        self.run_import(zp, "--holdout-fraction", "1.0")
        dn = ips.normalize_drive_id("Drive X")
        self.assertTrue((self.root / f"data/holdout_phone/normal/{dn}_10.wav").exists())
        # Ten sam dysk przy fraction 0: przydział z pliku wygrywa; ten sam plik = duplikat
        zp2 = self.root / "b.zip"
        make_zip(zp2, {"rec_1": (meta("normal", "drive x", 10), W(b"Z" * 40)),
                       "rec_2": (meta("beeping", "drive-x", 11), W(b"Y" * 40))})
        rc, out = self.run_import(zp2, "--holdout-fraction", "0.0")
        self.assertIn("już zaimportowany", out)
        self.assertTrue((self.root / f"data/holdout_phone/beeping/{dn}_11.wav").exists())
        self.assertFalse((self.root / "data/raw/phone_sessions").exists())
        lines = (self.root / "data/phone_drive_assignment.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)

    def test_dry_run_writes_nothing(self):
        zp = self.root / "c.zip"
        make_zip(zp, {"rec_1": (meta("normal", "d", 1), W(b"Q" * 10))})
        before = self.map.read_text(encoding="utf-8")
        rc, out = self.run_import(zp, "--dry-run")
        self.assertEqual(rc, 0)
        self.assertEqual(self.map.read_text(encoding="utf-8"), before)
        self.assertFalse((self.root / "data/phone_drive_assignment.csv").exists())
        self.assertEqual(list(self.root.rglob("*.wav")), [])

    def test_bad_assignment_split_rejected(self):
        p = self.root / "data/phone_drive_assignment.csv"
        p.write_text("drive_id,split,assigned_on,note\nphone_a,train,2026-12-22,\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ips.load_assignment(p)



class TestCategorizePhoneSessions(unittest.TestCase):
    def test_class_from_directory_and_holdout_excluded(self):
        import numpy as np
        import soundfile as sf
        sys.path.insert(0, str(PROJECT_ROOT / "ml"))
        from prepare_audio_dataset import categorize_real_files
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            rng = np.random.default_rng(0)
            for cls in ("clicking", "normal"):
                d = raw / "phone_sessions" / cls
                d.mkdir(parents=True)
                sf.write(str(d / f"phone_disk_{cls}_1.wav"), (0.1 * rng.standard_normal(22050 * 4)).astype(np.float32), 22050)
            hold = Path(tmp) / "holdout_phone" / "clicking"
            hold.mkdir(parents=True)
            sf.write(str(hold / "phone_h_1.wav"), (0.1 * rng.standard_normal(22050 * 4)).astype(np.float32), 22050)
            out = Path(tmp) / "cat"
            res = categorize_real_files(output_dir=out, raw_dir=raw)
            self.assertEqual(res["errors"], [])
            self.assertTrue((out / "clicking" / "phone_disk_clicking_1.wav").exists())
            self.assertTrue((out / "normal" / "phone_disk_normal_1.wav").exists())
            self.assertFalse(any("phone_h" in p.name for p in out.rglob("*.wav")))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
