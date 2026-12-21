#!/usr/bin/env python3
"""Import nagrań sesji z telefonu (ZIP z „Eksport nagrań sesji” w aplikacji) do bazy nagrań albo holdoutu.

Podział PO DYSKU (drive_id z etykiety użytkownika), nigdy po nagraniu:
  - holdout: data/holdout_phone/<klasa>/   (nieużywany przy żadnej decyzji: trening, bias, progi, wybór modelu)
  - baza:    data/raw/phone_sessions/<klasa>/ + wiersz w data/recording_drive_map.csv (drive_id = phone_<id>)
Przydział dysku jest trwały (data/phone_drive_assignment.csv): pierwszy import losuje deterministycznie
(sha256 drive_id < --holdout-fraction), kolejne nagrania tego dysku trafiają tam samo. Przydział można zmienić
ręcznie w CSV tylko dla dysku, którego nagrania jeszcze nie zostały użyte.

Pomijane (z powodem w raporcie): etykieta null/„unknown”, brak drive_id, para WAV/JSON niepełna,
plik o identycznej zawartości już zaimportowany. Etykietą jest user_label, nigdy model_verdict.

Po imporcie do bazy wymagana jest regeneracja (ml/prepare_audio_dataset.py, ml/hdd_audio_encoder.py) i nowa CV.

  python scripts/import_phone_sessions.py hdd_sessions_20261222.zip [--holdout-fraction 0.5] [--dry-run]
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("normal", "clicking", "scratching", "beeping")
MIC_TYPES = ("phone_builtin", "contact", "external")
WAV_SUFFIX = ".session_raw.wav"
JSON_SUFFIX = ".session_raw.json"
ENTRY_RE = re.compile(r"^sessions/([A-Za-z0-9_.\-]+)\.session_raw\.(wav|json)$")
ASSIGN_FIELDS = ["drive_id", "split", "assigned_on", "note"]
MAP_FIELDS = ["plik", "klasa", "zrodlo", "autor", "drive_id", "pewnosc", "uzasadnienie"]
SALT = "phone-holdout-v1:"


def normalize_drive_id(raw) -> str:
    """phone_<id>: małe litery, [a-z0-9_]; pusty wynik = brak drive_id."""
    if raw is None:
        return ""
    s = re.sub(r"[^a-z0-9_]+", "_", str(raw).strip().lower()).strip("_")
    return f"phone_{s}" if s else ""


def hash_split(drive_id: str, holdout_fraction: float) -> str:
    h = int(hashlib.sha256((SALT + drive_id).encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32
    return "holdout" if h < holdout_fraction else "dataset"


def load_assignment(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        if r.get("split") not in ("holdout", "dataset"):
            raise ValueError(f"{path}: niepoprawny split {r.get('split')!r} dla {r.get('drive_id')!r}")
        out[r["drive_id"]] = r
    return out


def read_sessions(zip_path: Path):
    """{stem: {"wav": bytes, "json": dict}} tylko dla bezpiecznych nazw w sessions/ (bez rozpakowywania na dysk)."""
    sessions, rejected = {}, []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            m = ENTRY_RE.match(info.filename)
            if not m:
                rejected.append(info.filename)
                continue
            stem, kind = m.group(1), m.group(2)
            data = zf.read(info)
            entry = sessions.setdefault(stem, {})
            entry[kind] = json.loads(data.decode("utf-8")) if kind == "json" else data
    return sessions, rejected


def existing_hashes(*dirs: Path) -> set:
    out = set()
    for d in dirs:
        if d.exists():
            for f in d.rglob(f"*.wav"):
                out.add(hashlib.md5(f.read_bytes()).hexdigest())
    return out


def plan_import(sessions: dict, assignment: dict, holdout_fraction: float, known_hashes: set):
    """Czysta logika (testowalna): lista importów, pominięć i nowych przydziałów."""
    imports, skipped, new_assign = [], [], {}
    seen = set(known_hashes)
    for stem in sorted(sessions):
        s = sessions[stem]
        if "wav" not in s or "json" not in s:
            skipped.append((stem, "niepełna para WAV/JSON"))
            continue
        meta = s["json"]
        label = meta.get("user_label")
        if label not in CLASSES:
            skipped.append((stem, f"brak etykiety użytkownika ({label!r})"))
            continue
        drive = normalize_drive_id(meta.get("drive_id"))
        if not drive:
            skipped.append((stem, "brak drive_id"))
            continue
        md5 = hashlib.md5(s["wav"]).hexdigest()
        if md5 in seen:
            skipped.append((stem, "już zaimportowany (identyczny plik)"))
            continue
        seen.add(md5)
        if drive in assignment:
            split = assignment[drive]["split"]
        elif drive in new_assign:
            split = new_assign[drive]
        else:
            split = hash_split(drive, holdout_fraction)
            new_assign[drive] = split
        ts = meta.get("timestamp_ms")
        suffix = str(int(ts)) if isinstance(ts, (int, float)) else stem
        name = f"{drive}_{suffix}.wav"
        mic = meta.get("mic_type") if meta.get("mic_type") in MIC_TYPES else "unknown"
        imports.append({"stem": stem, "label": label, "drive": drive, "split": split, "name": name,
                        "mic_type": mic, "device": meta.get("device") or "", "md5": md5})
    return imports, skipped, new_assign


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--holdout-fraction", type=float, default=0.5,
                    help="Udział NOWYCH dysków kierowanych do holdoutu (domyślnie 0.5)")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT, help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="Tylko raport, bez zapisu")
    args = ap.parse_args(argv)
    if not 0.0 <= args.holdout_fraction <= 1.0:
        ap.error("--holdout-fraction musi być w [0, 1]")

    root = args.root
    dataset_dir = root / "data" / "raw" / "phone_sessions"
    holdout_dir = root / "data" / "holdout_phone"
    assign_path = root / "data" / "phone_drive_assignment.csv"
    map_path = root / "data" / "recording_drive_map.csv"

    sessions, rejected = read_sessions(args.zip)
    assignment = load_assignment(assign_path)
    imports, skipped, new_assign = plan_import(
        sessions, assignment, args.holdout_fraction, existing_hashes(dataset_dir, holdout_dir))

    for name in rejected:
        print(f"[pominięto wpis ZIP] {name}")
    for stem, why in skipped:
        print(f"[pominięto] {stem}: {why}")
    for d, sp in sorted(new_assign.items()):
        print(f"[nowy dysk] {d} -> {sp}")
    for it in imports:
        print(f"[{it['split']}] {it['label']:10s} {it['name']} (mic={it['mic_type']})")
    print(f"Podsumowanie: {len(imports)} do importu "
          f"(baza {sum(i['split'] == 'dataset' for i in imports)}, holdout {sum(i['split'] == 'holdout' for i in imports)}), "
          f"pominięto {len(skipped)}, nowe dyski {len(new_assign)}")
    if args.dry_run or not imports:
        return 0

    # Zapis: najpierw pliki, potem przydział, na końcu mapa dysków (wiersze tylko dla bazy).
    for it in imports:
        base = (dataset_dir if it["split"] == "dataset" else holdout_dir) / it["label"]
        base.mkdir(parents=True, exist_ok=True)
        dest = base / it["name"]
        if dest.exists():
            raise FileExistsError(f"{dest} już istnieje (inna zawartość); przerwano przed zmianą przydziału i mapy")
        s = sessions[it["stem"]]
        dest.write_bytes(s["wav"])
        dest.with_suffix(".json").write_text(json.dumps(s["json"], ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")

    if new_assign:
        new_file = not assign_path.exists()
        with assign_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=ASSIGN_FIELDS)
            if new_file:
                w.writeheader()
            for d, sp in sorted(new_assign.items()):
                w.writerow({"drive_id": d, "split": sp, "assigned_on": date.today().isoformat(),
                            "note": f"hash, holdout_fraction={args.holdout_fraction}"})

    rows = [it for it in imports if it["split"] == "dataset"]
    if rows:
        with map_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=MAP_FIELDS)
            for it in rows:
                w.writerow({"plik": f"{it['label']}/{it['name']}", "klasa": it["label"], "zrodlo": "phone",
                            "autor": "", "drive_id": it["drive"], "pewnosc": "pewny",
                            "uzasadnienie": f"import z telefonu: etykieta użytkownika, mic_type={it['mic_type']}, "
                                            f"device={it['device']}"})
        print(f"Dopisano {len(rows)} wierszy do {map_path.name}. Wymagana regeneracja datasetu i nowa CV.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
