#!/usr/bin/env python3
"""
check_near_duplicates.py — audyt M6: wykrywa wycinki tego samego nagrania zapisane jako osobne pliki.

Porównuje każdą parę nagrań (dataset_categorized/ bez synth_*, holdout PC ambient, holdout 4-min study)
korelacją przebiegu przesuwaną wzdłuż dłuższego pliku (ml/prepare_audio_dataset.max_shifted_correlation).
Para powyżej progu jest błędem, gdy pliki należą do różnych grup podziału (inny drive_id w
data/recording_drive_map.csv albo holdout vs dataset). Kod wyjścia 1 przy błędzie.

Użycie: .venv_rocm/bin/python scripts/check_near_duplicates.py [--threshold 0.5] [--workers 12]
Czas: ~45 s na 12 rdzeniach dla ~270 plików.
"""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from prepare_audio_dataset import load_for_duplicate_scan, max_shifted_correlation  # noqa: E402
from hdd_audio_encoder import load_drive_map, resolve_group_key  # noqa: E402

AUDIO = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
_WAVES = {}


def _load(item):
    warnings.simplefilter("ignore")
    path, group = item
    try:
        return path, group, load_for_duplicate_scan(path)
    except Exception as e:  # np. Ogg Skeleton, którego libsndfile nie czyta
        print(f"[pominięto] {path.relative_to(PROJECT_ROOT)}: {e}")
        return None


def _pair(ij):
    i, j = ij
    (_, _, a), (_, _, b) = _WAVES[i], _WAVES[j]
    return (i, j) + max_shifted_correlation(a, b)


def collect(categorized: Path):
    drive_map = load_drive_map()
    items = []
    for p in sorted(categorized.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO and not p.name.lower().startswith("synth_"):
            items.append((p, resolve_group_key(p, p.parent.name, drive_map)))
    for holdout in (PROJECT_ROOT / "data" / "raw" / "computer_ambient", PROJECT_ROOT / "tests" / "recordings_4min_study"):
        for p in sorted(holdout.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO:
                items.append((p, f"holdout:{holdout.name}:{p.relative_to(holdout).parts[0]}"))
    # Holdout z telefonu: <klasa>/phone_<id>_<ts>.wav; grupą jest dysk, nie katalog klasy.
    for p in sorted((PROJECT_ROOT / "data" / "holdout_phone").rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO:
            items.append((p, f"holdout:holdout_phone:{p.stem.rsplit('_', 1)[0]}"))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categorized-dir", default=str(PROJECT_ROOT / "dataset_categorized"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    items = collect(Path(args.categorized_dir))
    with ProcessPoolExecutor(args.workers) as ex:
        loaded = [x for x in ex.map(_load, items) if x is not None]
    _WAVES.update(enumerate(loaded))
    pairs = [(i, j) for i in range(len(loaded)) for j in range(i + 1, len(loaded))]
    # fork dziedziczy _WAVES, więc workerzy nie kopiują przebiegów przez pickle
    with ProcessPoolExecutor(args.workers) as ex:
        results = [r for r in ex.map(_pair, pairs, chunksize=200) if r[2] >= args.threshold]

    errors = 0
    for i, j, corr, lag in sorted(results, key=lambda r: -r[2]):
        (pa, ga, _), (pb, gb, _) = loaded[i], loaded[j]
        same = ga == gb
        errors += 0 if same else 1
        tag = "OK (ta sama grupa)" if same else "BŁĄD (różne grupy)"
        print(f"{corr:.3f} lag={lag:6.2f}s {tag}: {pa.relative_to(PROJECT_ROOT)} [{ga}] <-> "
              f"{pb.relative_to(PROJECT_ROOT)} [{gb}]")
    print(f"Plików: {len(loaded)}, par: {len(pairs)}, powyżej progu {args.threshold}: {len(results)}, błędów: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
