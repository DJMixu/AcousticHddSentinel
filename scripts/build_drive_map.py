#!/usr/bin/env python3
"""
build_drive_map.py — Szkic mapy „nagranie → fizyczny dysk / źródło” do zatwierdzenia przez człowieka.

Po co: podział train/validate/test grupuje dziś po nazwie pliku (extract_recording_group_key).
Ten sam fizyczny dysk bywa nagrany kilka razy pod różnymi nazwami (np. Aesonlabs 1.5TB Seagate
„Beeping” i „Clicking”), więc trafia do różnych splitów. Mapa przypisuje każdemu plikowi
z dataset_categorized/ identyfikator dysku (drive_id); po zatwierdzeniu podział grupuje po drive_id.

Wynik: data/recording_drive_map.draft.csv (UTF-8, separator ',').
Kolumny: plik, klasa, zrodlo, autor, drive_id, pewnosc, uzasadnienie
  pewnosc = pewny     — ten sam dysk wynika z nazwy/metadanych (np. github_hdds_*, maxtor_melody/2)
          = niepewny  — możliwe, że ten sam dysk (ten sam autor/kanał i model); DO DECYZJI
          = domyslny  — brak przesłanek; plik traktowany jako osobny dysk

Zatwierdzenie: popraw kolumnę drive_id/pewnosc i zapisz jako data/recording_drive_map.csv.
Skrypt niczego nie zmienia w zbiorze; tylko generuje szkic.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "ml"))
from hdd_audio_encoder import extract_recording_group_key  # noqa: E402

CATEGORIZED = PROJECT_ROOT / "dataset_categorized"
RAW = PROJECT_ROOT / "data" / "raw"
OUT = PROJECT_ROOT / "data" / "recording_drive_map.draft.csv"
AUDIO_EXT = {".wav", ".mp3", ".ogg", ".m4a", ".flac"}

# Ręczne reguły: (regex na nazwie pliku, drive_id, pewnosc, uzasadnienie). Pierwsza pasująca wygrywa.
MANUAL_RULES = [
    (r"^github_hdds_", "github_hdds", "pewny", "4 nagrania jednego dysku z repozytorium github_hdds (access/idle/spinup)"),
    (r"^github_clicker_loop_", "github_clicker", "pewny", "pętle tego samego nagrania clickera"),
    (r"^github_deervo_quantum_bigfoot_", "deervo_quantum_bigfoot", "pewny", "ten sam Quantum Bigfoot (load/loop)"),
    (r"^github_deervo_fujitsu_mpg3204at_", "deervo_fujitsu_mpg3204at", "pewny", "ten sam Fujitsu MPG3204AT (load1/load2)"),
    (r"^github_deervo_ibm_deskstar_75gxp_", "deervo_ibm_deskstar_75gxp", "pewny", "ten sam IBM Deskstar 75GXP (load1/load2)"),
    (r"^github_winchester_boot-1999-", "winchester_1999", "niepewny", "boot-1999-head i boot-1999-spindle: prawdopodobnie ten sam komputer z 1999"),
    (r"^github_winchester_defrag-.*-1993", "winchester_1993", "niepewny", "defrag-dos-1993 i defrag-frontier-1993: prawdopodobnie ten sam dysk z 1993"),
    (r"^maxtor_melody2?\.wav$", "maxtor_melody", "pewny", "maxtor_melody i maxtor_melody2: to samo zjawisko, ta sama seria"),
    (r"^fujitsu_60gb_", "fujitsu_60gb", "niepewny", "fujitsu_60gb_clicking i _sweeping: ten sam model i pojemność, to samo źródło"),
    (r"^Seagate-heads[678]\.wav$", "seagate_heads_series", "niepewny", "Seagate-heads6/7/8: kolejne nagrania jednej serii"),
    (r"^seagate_(spindle_lock2|stuck_spindle)\.wav$", "northwind_seagate_spindle", "niepewny", "spindle_lock2 i stuck_spindle: ten sam objaw, to samo źródło"),
    (r"^Beeping Seagate (Hard Drive|HDD)\.wav$", "beeping_seagate_yt", "niepewny", "dwa nagrania 'Beeping Seagate' o niemal identycznym tytule"),
    (r"^Aesonlabs Data Recovery_1\.5TB Seagate ", "aesonlabs_seagate_1.5tb", "niepewny", "Aesonlabs 1.5TB Seagate: 'Beeping' i 'Clicking' prawdopodobnie ten sam dysk"),
    (r"^acs_badhead\d?_mp3\.wav$", "acs_badhead", "niepewny", "acs_badhead/1/2: kolejne nagrania jednego przypadku ACS"),
    (r"^wd_laptop_(clicking|stuck_siren)\.wav$", "northwind_wd_laptop", "niepewny", "wd_laptop_clicking i wd_laptop_stuck_siren: możliwy ten sam laptopowy WD"),
    (r"^freesound_(114172|114173|114174)_", "freesound_session_114172", "pewny", "jedna sesja nagraniowa (kolejne ID, ten sam tytuł)"),
    # Scalenia zatwierdzone po audycie M6 (2026-12-16); bez nich regeneracja szkicu przywraca przecieki między splitami.
    (r"^acs_seagate_seized_spindle_motor_m4a\.wav$", "seagate_barracuda_seized_stiction", "niepewny", "prawdopodobnie wycinek seagate_barracuda_seized_stiction (korelacja przebiegu 0.67; okna z tonem 0.80-0.89 przy stałym przesunięciu; audyt M6 2026-12-16)"),
    (r"^wd_loud_clicking\.wav$", "wd_bad_heads_click_of_death", "pewny", "wycinek WD_bad_heads_click_of_death (korelacja 0.93-0.99 przy przesunięciu 2.035 s; audyt M6 2026-12-16)"),
    (r"^freesound_(199676|251549)_", "freesound_waveadventurer_r05", "niepewny", "R05_0372-1 i R05_0037: pliki z jednego rejestratora, dysk nieopisany (zatwierdzone 2026-12-16)"),
    (r"^github_winchester_(boot-xp-2003|spindle-2003-fluid)\.", "github_winchester_boot-xp-2003", "niepewny", "boot-xp-2003 i spindle-2003-fluid: ten sam rok i źródło, prawdopodobnie ten sam dysk (propozycja 2026-12-29)"),
    (r"^acs_seagate_500gb_7200_10_m4a\.", "acs_seagate_500gb_7200_10", "domyslny", "brak przesłanek; osobny dysk"),  # klucz z nazwy obcina _10
    (r"^freesound_(829472|829473)_", "freesound_seagate_1tb_829472", "pewny", "ten sam '1TB Seagate HDD' (Idle i Writing), kolejne ID, ten sam autor"),
]


def norm_stem(name: str) -> str:
    s = Path(name).stem.lower()
    return re.sub(r"_(mp3|m4a|ogg|wav|flac)$", "", s)


def build_raw_index() -> dict:
    idx = {}
    for p in RAW.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXT:
            idx.setdefault(norm_stem(p.name), p)
            idx.setdefault(norm_stem(f"{p.parent.name}_{p.name}"), p)
    return idx


def load_freesound_authors() -> dict:
    authors = {}
    # freesound_authors_extra.json: autorzy pobrani z przekierowania freesound.org/s/<id>/ (2026-12-16)
    for meta in [RAW / "freesound_hdd" / "metadata.json", RAW / "harvested_freesound" / "metadata.json",
                 RAW / "freesound_authors_extra.json"]:
        if not meta.exists():
            continue
        data = json.loads(meta.read_text())
        items = data.values() if isinstance(data, dict) else data
        for it in items:
            if not isinstance(it, dict):
                continue
            url = it.get("url") or it.get("source_url") or ""
            m = re.search(r"freesound\.org/people/([^/]+)/sounds/(\d+)", url)
            if m:
                authors[m.group(2)] = it.get("user") or m.group(1)
    return authors


def main() -> None:
    raw_idx = build_raw_index()
    fs_authors = load_freesound_authors()
    rows = []
    for cls_dir in sorted(p for p in CATEGORIZED.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in AUDIO_EXT:
                continue
            name = f.name
            raw = raw_idx.get(norm_stem(name))
            source = raw.relative_to(RAW).parts[0] if raw else ("synthetic" if name.startswith("synth_") else "?")
            author = ""
            m = re.match(r"freesound_(\d+)_", name)
            if m:
                author = fs_authors.get(m.group(1), "")
            row = {"plik": f"{cls_dir.name}/{name}", "klasa": cls_dir.name, "zrodlo": source, "autor": author}
            for pattern, drive, conf, why in MANUAL_RULES:
                if re.search(pattern, name):
                    row.update(drive_id=drive, pewnosc=conf, uzasadnienie=why)
                    break
            else:
                if name.startswith("synth_"):
                    row.update(drive_id="synth", pewnosc="pewny", uzasadnienie="syntetyk; tylko train")
                elif name.startswith("oe_"):
                    kind = re.sub(r"_\d+$", "", Path(name).stem)
                    row.update(drive_id=kind, pewnosc="pewny", uzasadnienie="tło nie-HDD; tylko train")
                else:
                    row.update(drive_id=extract_recording_group_key(f), pewnosc="domyslny",
                               uzasadnienie="brak przesłanek; osobny dysk")
            rows.append(row)

    # Ten sam autor Freesound w więcej niż jednej grupie -> oznacz jako niepewne (możliwy ten sam dysk).
    by_author = defaultdict(set)
    for r in rows:
        if r["autor"]:
            by_author[r["autor"]].add(r["drive_id"])
    for r in rows:
        if r["autor"] and len(by_author[r["autor"]]) > 1 and r["pewnosc"] == "domyslny":
            others = sorted(by_author[r["autor"]] - {r["drive_id"]})
            r["pewnosc"] = "niepewny"
            r["uzasadnienie"] = f"ten sam autor Freesound ({r['autor']}) co: {', '.join(others)}"

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["plik", "klasa", "zrodlo", "autor", "drive_id", "pewnosc", "uzasadnienie"])
        w.writeheader()
        w.writerows(rows)

    n = defaultdict(int)
    for r in rows:
        n[r["pewnosc"]] += 1
    unresolved = sum(1 for r in rows if r["zrodlo"] == "?")
    print(f"Zapisano {OUT.relative_to(PROJECT_ROOT)}: {len(rows)} plików, {dict(n)}, bez znalezionego źródła: {unresolved}")


if __name__ == "__main__":
    main()
