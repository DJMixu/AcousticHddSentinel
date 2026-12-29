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
import math
import os
import re
import sys
import unicodedata
import wave
import zipfile
from datetime import date
from io import BytesIO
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
MAX_ENTRY_BYTES = 200 * 1024 * 1024


def normalize_drive_id(raw) -> str:
    """phone_<id>: małe litery, [a-z0-9_]; pusty wynik = brak drive_id."""
    if raw is None:
        return ""
    s = unicodedata.normalize("NFKD", str(raw).lower().replace("ł", "l"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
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
            if info.file_size > MAX_ENTRY_BYTES:
                rejected.append(f"{info.filename} (> {MAX_ENTRY_BYTES} B)")
                continue
            data = zf.read(info)
            if kind == "json":
                try:
                    data = json.loads(data.decode("utf-8"))
                except ValueError:
                    data = None
                if not isinstance(data, dict):
                    rejected.append(f"{info.filename} (uszkodzony JSON)")
                    continue
            sessions.setdefault(stem, {})[kind] = data
    return sessions, rejected


def squash(drive_id: str) -> str:
    return drive_id.replace("_", "")


def valid_wav(data: bytes) -> bool:
    try:
        with wave.open(BytesIO(data)) as w:
            return w.getnframes() > 0 and len(data) >= w.getnframes() * w.getnchannels() * w.getsampwidth()
    except (wave.Error, EOFError):
        return False


def write_atomic(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def append_rows(path: Path, fields, rows) -> None:
    """Dopisuje wiersze; plik bez końcowego \\n dostaje go najpierw (inaczej wiersz skleja się z ostatnim)."""
    new_file = not path.exists() or path.stat().st_size == 0
    glue = not new_file and not path.read_bytes().endswith(b"\n")
    with path.open("a", newline="", encoding="utf-8") as fh:
        if glue:
            fh.write("\n")
        w = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def existing_hashes(*dirs: Path) -> dict:
    """{md5 WAV: ścieżka zaimportowanego pliku}."""
    out = {}
    for d in dirs:
        if d.exists():
            for f in d.rglob(f"*.wav"):
                out[hashlib.md5(f.read_bytes()).hexdigest()] = f
    return out


def load_aliases(path: Path) -> dict:
    """{skrócone ID: split} dysków już użytych w projekcie (np. 4-min study). Dysk z tej tabeli nie losuje splitu."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r for r in rows if r["split"] not in ("holdout", "dataset")]
    if bad:
        raise ValueError(f"{path}: niepoprawny split w {bad}")
    return {squash(normalize_drive_id(r["alias"])): r["split"] for r in rows}


def quality_notes(meta: dict) -> str:
    """Ostrzeżenia z metadanych aplikacji: luka w nagraniu, przesterowanie wejścia."""
    notes = []
    for key, limit, label in (("lost_audio_ms", 0, "utracone audio [ms]"),
                              ("input_clipped_fraction", 0.001, "udział próbek przesterowanych")):
        v = meta.get(key)
        if isinstance(v, (int, float)) and v > limit:
            notes.append(f"{label}={v}")
    return ", ".join(notes)


def plan_import(sessions: dict, assignment: dict, holdout_fraction: float, known_hashes: dict, aliases=None):
    """Czysta logika (testowalna): lista importów, pominięć i nowych przydziałów."""
    aliases = aliases or {}
    imports, skipped, new_assign = [], [], {}
    seen = dict(known_hashes)
    by_squash = {squash(d): d for d in assignment}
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
            old = seen[md5]
            why = "już zaimportowany (identyczny plik)"
            ts0 = meta.get("timestamp_ms")
            want = f"{drive}_{int(ts0) if isinstance(ts0, (int, float)) and math.isfinite(ts0) else stem}.wav"
            if old is not None and (old.parent.name, old.name) != (label, want):
                why = f"KOREKTA niezastosowana: {old} ma inną klasę/dysk niż teraz {label}/{drive}; popraw ręcznie plik, JSON i mapę"
            skipped.append((stem, why))
            continue
        ts = meta.get("timestamp_ms")
        if isinstance(ts, float) and not math.isfinite(ts):
            skipped.append((stem, f"niepoprawny timestamp_ms ({ts})"))
            continue
        if not valid_wav(s["wav"]):
            skipped.append((stem, "uszkodzony WAV"))
            continue
        twin = by_squash.setdefault(squash(drive), drive)
        if twin != drive:
            skipped.append((stem, f"drive_id {drive} różni się od znanego {twin} tylko separatorami: ujednolić w aplikacji"))
            continue
        forced = aliases.get(squash(drive))
        if forced and drive in assignment and assignment[drive]["split"] != forced:
            skipped.append((stem, f"{drive} jest przydzielony do {assignment[drive]['split']}, a tabela znanych dysków "
                                  f"wymaga {forced}: popraw phone_drive_assignment.csv i przenieś pliki"))
            continue
        seen[md5] = None
        if drive in assignment:
            split = assignment[drive]["split"]
        elif drive in new_assign:
            split = new_assign[drive]
        else:
            split = forced or hash_split(drive, holdout_fraction)
            new_assign[drive] = split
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
        sessions, assignment, args.holdout_fraction, existing_hashes(dataset_dir, holdout_dir),
        load_aliases(root / "data" / "phone_drive_aliases.csv"))

    for name in rejected:
        print(f"[pominięto wpis ZIP] {name}")
    for stem, why in skipped:
        print(f"[pominięto] {stem}: {why}")
    for d, sp in sorted(new_assign.items()):
        print(f"[nowy dysk] {d} -> {sp}")
    for it in imports:
        print(f"[{it['split']}] {it['label']:10s} {it['name']} (mic={it['mic_type']})")
        note = quality_notes(sessions[it["stem"]]["json"])
        if note:
            print(f"    [OSTRZEŻENIE jakości] {note}")
    print(f"Podsumowanie: {len(imports)} do importu "
          f"(baza {sum(i['split'] == 'dataset' for i in imports)}, holdout {sum(i['split'] == 'holdout' for i in imports)}), "
          f"pominięto {len(skipped)}, nowe dyski {len(new_assign)}")
    if args.dry_run or not imports:
        return 0

    # Zapis: przydział, mapa, na końcu pliki (atomowo, WAV po JSON). Przerwany import dokańcza ponowne uruchomienie.
    dests = {}
    for it in imports:
        base = (dataset_dir if it["split"] == "dataset" else holdout_dir) / it["label"]
        dest = base / it["name"]
        if dest.exists() or dest in dests:
            raise FileExistsError(f"{dest} już istnieje (inna zawartość); nic nie zapisano")
        dests[dest] = it
    if new_assign:
        append_rows(assign_path, ASSIGN_FIELDS,
                    [{"drive_id": d, "split": sp, "assigned_on": date.today().isoformat(),
                      "note": f"hash, holdout_fraction={args.holdout_fraction}"} for d, sp in sorted(new_assign.items())])
    with map_path.open(newline="", encoding="utf-8") as fh:
        mapped = {r["plik"] for r in csv.DictReader(fh)}
    rows = [it for it in imports if it["split"] == "dataset" and f"{it['label']}/{it['name']}" not in mapped]
    append_rows(map_path, MAP_FIELDS,
                [{"plik": f"{it['label']}/{it['name']}", "klasa": it["label"], "zrodlo": "phone", "autor": "",
                  "drive_id": it["drive"], "pewnosc": "pewny",
                  "uzasadnienie": f"import z telefonu: etykieta użytkownika, mic_type={it['mic_type']}, "
                                  f"device={it['device']}"} for it in rows])
    for dest, it in dests.items():
        s = sessions[it["stem"]]
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(dest.with_suffix(".json"), (json.dumps(s["json"], ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        write_atomic(dest, s["wav"])
    if rows:
        print(f"Dopisano {len(rows)} wierszy do {map_path.name}. Wymagana regeneracja datasetu i nowa CV.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
