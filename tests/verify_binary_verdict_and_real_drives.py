#!/usr/bin/env python3
"""
Bramka regresji werdyktu okna modelu z aplikacji (INT8). Single Source of Truth: ADR-001, ADR-002, AGENTS.md

Każde okno ocenia ml/app_parity.diagnose_chunk_app_parity (ta sama decyzja co MainViewModel.java, z falą audio i RPM):
1. nagrania 4 sprawnych dysków (4-min study): FPR okien <= 1%;
2. tło PC bez kopii nagrań treningowych (MD5): FPR okien <= 5%;
3. split test z manifestu modelu: czułość okien >= 35%, FPR okien <= 10%.

Za mało okien w którejkolwiek części = błąd, a nie zaliczenie. Holdouty 1 i 2 są małe: to bramka regresji, nie szacunek
FPR produktu (ten daje CV po dyskach).

    python tests/verify_binary_verdict_and_real_drives.py --encoded-dir <katalog z split_manifest.json modelu>
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "ml", PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_app_pipeline_on_dataset import (  # noqa: E402
    CHUNK_SAMPLES, AppPipelineTester, exclude_training_duplicates, glob_audio, load_manifest_splits,
)
from ml.hdd_audio_encoder import INPUT_DIR, OUTPUT_DIR, TARGET_SR, slice_waveform  # noqa: E402

MIN_STUDY_WINDOWS = 300
MIN_AMBIENT_WINDOWS = 10
MIN_TEST_WINDOWS_PER_SIDE = 30


def windows_of(path: Path):
    """Kolejne pełne okna 3 s; krótszy plik dopełniony ciszą do jednego okna."""
    y, _ = librosa.load(str(path), sr=TARGET_SR, mono=True)
    if len(y) < CHUNK_SAMPLES:
        y = np.pad(y, (0, CHUNK_SAMPLES - len(y)))
    return [y[i:i + CHUNK_SAMPLES] for i in range(0, len(y) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES)]


def check_rate(name: str, faults: int, total: int, min_windows: int, max_rate: float) -> list:
    """Lista problemów części (pusta = zaliczona)."""
    if total < min_windows:
        return [f"{name}: za mało okien ({total} < {min_windows})"]
    rate = faults / total
    print(f"   {name}: {faults}/{total} okien z alarmem ({rate:.2%}, limit {max_rate:.0%})")
    return [f"{name}: {rate:.2%} > {max_rate:.0%}"] if rate > max_rate else []


def count_faults(tester, files) -> tuple:
    per_group = defaultdict(lambda: [0, 0])
    for f in files:
        for w in windows_of(f):
            per_group[f.parent.name][0] += int(tester.evaluate_chunk(w)["dsp_is_fault"])
            per_group[f.parent.name][1] += 1
    for g, (k, n) in sorted(per_group.items()):
        print(f"     {g}: {k}/{n}")
    return sum(k for k, _ in per_group.values()), sum(n for _, n in per_group.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoded-dir", type=Path, default=OUTPUT_DIR, help="Katalog z split_manifest.json modelu")
    args = ap.parse_args(argv)
    model = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model_int8.onnx"
    splits = load_manifest_splits(model, INPUT_DIR, args.encoded_dir)
    train = [p for p, _ in splits["train"]]
    tester = AppPipelineTester(model)
    problems = []

    print("[1/3] 4-min study")
    study, dup = exclude_training_duplicates(
        sorted((PROJECT_ROOT / "tests" / "recordings_4min_study").glob("*/*.wav")), train)
    if dup:
        print(f"   wykluczono kopie z treningu: {[p.name for p in dup]}")
    problems += check_rate("FPR 4-min study", *count_faults(tester, study), MIN_STUDY_WINDOWS, 0.01)

    print("[2/3] Tło PC")
    raw = PROJECT_ROOT / "data" / "raw"
    ambient, dup = exclude_training_duplicates(
        glob_audio(raw / "outliers_oe", "oe_pc_fan*") + glob_audio(raw / "computer_ambient"), train)
    print(f"   wykluczono {len(dup)} kopii z treningu, zostaje {len(ambient)} plików")
    problems += check_rate("FPR tło PC", *count_faults(tester, ambient), MIN_AMBIENT_WINDOWS, 0.05)

    print("[3/3] Split test z manifestu")
    hits, totals = defaultdict(int), defaultdict(int)
    for path, cls in splits["test"]:
        y, _ = librosa.load(str(path), sr=TARGET_SR, mono=True)
        for w in slice_waveform(y, sr=TARGET_SR, is_train=False):
            side = "normal" if cls == "normal" else "fault"
            hits[side] += int(tester.evaluate_chunk(w)["dsp_is_fault"])
            totals[side] += 1
    problems += check_rate("FPR test", hits["normal"], totals["normal"], MIN_TEST_WINDOWS_PER_SIDE, 0.10)
    if totals["fault"] < MIN_TEST_WINDOWS_PER_SIDE:
        problems.append(f"czułość test: za mało okien ({totals['fault']})")
    else:
        recall = hits["fault"] / totals["fault"]
        print(f"   czułość test: {hits['fault']}/{totals['fault']} ({recall:.2%}, wymagane >= 35%)")
        if recall < 0.35:
            problems.append(f"czułość test: {recall:.2%} < 35%")

    print("\nBRAMKA: " + ("NIEZALICZONA\n - " + "\n - ".join(problems) if problems else "zaliczona"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
