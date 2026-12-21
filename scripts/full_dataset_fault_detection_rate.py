#!/usr/bin/env python3
"""
HDD Acoustic Sentinel - Weryfikacja Wykrywalności Awarii na 100% Całego Datasetu
Single Source of Truth: ADR-001, ADR-002, AGENTS.md

Cel skryptu:
1. Weryfikuje pełny potok aplikacji na rzeczywistych nagraniach audio z dataset_categorized/:
   - Surowy model ONNX (Raw CNN)
   - Pełny strażnik DSP z rzeczywistą falą audio (waveform=chunk) oraz analizatorem RPM (rpm_result)
   - Dla różnych progów decyzyjnych:
     * Próg operacyjny ADR-002: P(fault) >= 0.70
     * Standardowy próg binarny: P(fault) >= 0.50
     * Klasyfikacja dominująca: argmax(probs) != 'normal'
2. Generuje pełny raport numeryczny do training_output/full_dataset_fault_detection_summary.json.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import librosa
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.dsp_adversarial_guard import DSPAdversarialGuard, CLASSES
from ml.hdd_audio_encoder import manifest_split_files, slice_waveform, encode_audio_chunk, TARGET_SR
from ml.rpm_harmonics_analyzer import analyze_frequency_peaks

DATA_ROOT = Path(os.environ.get("HDD_DATA_ROOT", str(PROJECT_ROOT)))
CATEGORIZED_DIR = DATA_ROOT / "dataset_categorized"
ENCODED_DIR = DATA_ROOT / "dataset_encoded"

MODEL_PATH = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model.onnx"
if not MODEL_PATH.exists():
    MODEL_PATH = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model_int8.onnx"


def load_manifest_splits(model_path: Path, categorized_dir: Path, encoded_dir: Path,
                         allow_legacy_split: bool = False) -> Dict[str, List[Tuple[Path, str]]]:
    """
    Audyt M5: split z dataset_encoded/split_manifest.json (a nie liczony od nowa przez split_files).
    Oczekiwany hash manifestu pochodzi z model_card.json obok modelu ONNX (export_model.py kopiuje go
    z checkpointu). Brak hasha = model sprzed manifestu: błąd, chyba że allow_legacy_split.
    """
    card_path = Path(model_path).parent / "model_card.json"
    expected = None
    if card_path.is_file():
        expected = json.loads(card_path.read_text(encoding="utf-8")).get("split_manifest_sha256")
    if not expected:
        msg = (f"{card_path} nie zawiera split_manifest_sha256 (model sprzed manifestu splitu): "
               "nie wiadomo, na których nagraniach był trenowany.")
        if not allow_legacy_split:
            raise RuntimeError(msg + " Użyj --allow-legacy-split, aby mimo to kontynuować.")
        print("!" * 80)
        print(f"[OSTRZEŻENIE] {msg}")
        print("[OSTRZEŻENIE] Splity validate/test mogą zawierać nagrania TRENINGOWE tego modelu; wyniki są zawyżone.")
        print("!" * 80)
    return {s: manifest_split_files(s, categorized_dir, encoded_dir, expected_sha256=expected)
            for s in ("train", "validate", "test")}


def run_full_dataset_test(encoded_dir: Path = ENCODED_DIR, allow_legacy_split: bool = False):
    print("=" * 80)
    print("WERYFIKACJA WYKRYWALNOŚCI AWARII NA CAŁYM DATASECIE AUDIO (Z PEŁNYM DSP GUARD)")
    print("=" * 80)
    print(f"Dataset audio: {CATEGORIZED_DIR}")
    print(f"Model ONNX:    {MODEL_PATH}")

    if not CATEGORIZED_DIR.exists():
        raise FileNotFoundError(f"Brak katalogu dataset_categorized: {CATEGORIZED_DIR}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Brak modelu ONNX: {MODEL_PATH}")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    guard = DSPAdversarialGuard()

    file_splits = load_manifest_splits(MODEL_PATH, CATEGORIZED_DIR, Path(encoded_dir), allow_legacy_split)
    splits = ["test", "validate", "train"]
    overall_stats: Dict[str, Any] = {}

    total_dataset_samples = 0
    total_dataset_faults = 0
    total_raw_detected_70 = 0
    total_raw_detected_50 = 0
    total_raw_detected_argmax = 0
    total_dsp_detected_70 = 0
    total_dsp_detected_50 = 0
    total_dsp_detected_argmax = 0

    class_stats = {
        c: {"total": 0, "raw_det_70": 0, "dsp_det_70": 0, "raw_det_50": 0, "dsp_det_50": 0}
        for c in CLASSES
    }

    start_time = time.time()
    total_failed_files: List[Dict[str, str]] = []

    for split in splits:
        is_train = (split == "train")
        file_tuples = file_splits.get(split, [])
        print(f"\n--- BADANIE ZBIORU: {split.upper()} ({len(file_tuples)} plików źródłowych) ---")

        split_faults = 0
        split_normal = 0
        split_raw_det_70 = 0
        split_raw_det_50 = 0
        split_dsp_det_70 = 0
        split_dsp_det_50 = 0
        split_raw_fp_70 = 0
        split_dsp_fp_70 = 0
        split_failed: List[Dict[str, str]] = []

        for fpath, cls in file_tuples:
            if cls not in class_stats:
                continue
            is_fault = (cls != "normal")
            try:
                y, _ = librosa.load(str(fpath), sr=TARGET_SR, mono=True)
            except Exception as e:
                print(f"  [WARN] Błąd odczytu {fpath.name}: {e}")
                split_failed.append({"file": fpath.name, "error": f"{type(e).__name__}: {e}"})
                continue

            chunks = slice_waveform(y, sr=TARGET_SR, is_train=is_train)
            for chunk in chunks:
                tensor_cf = encode_audio_chunk(chunk, sr=TARGET_SR, tensor_format="pytorch")
                tensor_in = np.expand_dims(tensor_cf, axis=0).astype(np.float32)

                # 1. Inferencja surowego modelu ONNX
                raw_probs = session.run(None, {input_name: tensor_in})[0][0].astype(np.float32)
                raw_fault_prob = float(raw_probs[0] + raw_probs[1] + raw_probs[3])
                raw_argmax_idx = int(np.argmax(raw_probs))
                raw_argmax_class = CLASSES[raw_argmax_idx]

                # 2. Analiza fizyczna RPM oraz strażnik DSP na rzeczywistej fali waveform
                rpm_result = analyze_frequency_peaks(chunk, sr=TARGET_SR)
                san_probs, guarded, _ = guard.protect_and_sanitize_predictions(
                    raw_probs, tensor_cf, waveform=chunk, rpm_result=rpm_result
                )
                san_total = float(np.sum(san_probs))
                dsp_probs = (san_probs / san_total) if san_total > 0 else san_probs
                dsp_fault_prob = float(dsp_probs[0] + dsp_probs[1] + dsp_probs[3])
                dsp_argmax_idx = int(np.argmax(dsp_probs))
                dsp_argmax_class = CLASSES[dsp_argmax_idx]

                # Zliczanie statystyk
                total_dataset_samples += 1
                class_stats[cls]["total"] += 1

                if is_fault:
                    split_faults += 1
                    total_dataset_faults += 1

                    if raw_fault_prob >= 0.70:
                        split_raw_det_70 += 1
                        total_raw_detected_70 += 1
                        class_stats[cls]["raw_det_70"] += 1

                    if raw_fault_prob >= 0.50:
                        split_raw_det_50 += 1
                        total_raw_detected_50 += 1
                        class_stats[cls]["raw_det_50"] += 1

                    if raw_argmax_class != "normal":
                        total_raw_detected_argmax += 1

                    if dsp_fault_prob >= 0.70:
                        split_dsp_det_70 += 1
                        total_dsp_detected_70 += 1
                        class_stats[cls]["dsp_det_70"] += 1

                    if dsp_fault_prob >= 0.50:
                        split_dsp_det_50 += 1
                        total_dsp_detected_50 += 1
                        class_stats[cls]["dsp_det_50"] += 1

                    if dsp_argmax_class != "normal":
                        total_dsp_detected_argmax += 1

                else:
                    split_normal += 1
                    if raw_fault_prob >= 0.70:
                        split_raw_fp_70 += 1
                    if dsp_fault_prob >= 0.70:
                        split_dsp_fp_70 += 1

        if split_failed:
            print(f"  [WARN] {split}: pominięto {len(split_failed)} plików z powodu błędów odczytu: "
                  f"{[f['file'] for f in split_failed]}")
            total_failed_files.extend({"split": split, **f} for f in split_failed)

        raw_rec_70 = (split_raw_det_70 / split_faults * 100.0) if split_faults > 0 else 0.0
        dsp_rec_70 = (split_dsp_det_70 / split_faults * 100.0) if split_faults > 0 else 0.0
        raw_rec_50 = (split_raw_det_50 / split_faults * 100.0) if split_faults > 0 else 0.0
        dsp_rec_50 = (split_dsp_det_50 / split_faults * 100.0) if split_faults > 0 else 0.0

        raw_fpr_70 = (split_raw_fp_70 / split_normal * 100.0) if split_normal > 0 else 0.0
        dsp_fpr_70 = (split_dsp_fp_70 / split_normal * 100.0) if split_normal > 0 else 0.0

        print(f"  Liczba wycinków w zbiorze: {split_faults + split_normal} (Awarie: {split_faults}, Sprawne: {split_normal})")
        print(f"  Wykrywalność awarii BEZ DSP (P(fault) >= 0.70): {split_raw_det_70}/{split_faults} ({raw_rec_70:.2f}%)")
        print(f"  Wykrywalność awarii PO DSP  (P(fault) >= 0.70): {split_dsp_det_70}/{split_faults} ({dsp_rec_70:.2f}%)")
        print(f"  Wykrywalność awarii PO DSP  (P(fault) >= 0.50): {split_dsp_det_50}/{split_faults} ({dsp_rec_50:.2f}%)")
        print(f"  Fałszywe alarmy na sprawnych (FPR) BEZ/PO DSP: {split_raw_fp_70}/{split_normal} ({raw_fpr_70:.2f}%) -> {split_dsp_fp_70}/{split_normal} ({dsp_fpr_70:.2f}%)")

        overall_stats[split] = {
            "total_samples": split_faults + split_normal,
            "faults": split_faults,
            "normal": split_normal,
            "raw_rec_70": raw_rec_70,
            "dsp_rec_70": dsp_rec_70,
            "raw_rec_50": raw_rec_50,
            "dsp_rec_50": dsp_rec_50,
            "raw_fpr_70": raw_fpr_70,
            "dsp_fpr_70": dsp_fpr_70,
            "file_errors": len(split_failed),
            "failed_files": split_failed,
        }

    elapsed = time.time() - start_time

    # =========================================================================
    # PODSUMOWANIE DLA CAŁEGO DATASETU AUDIO
    # =========================================================================
    overall_raw_rec_70 = (total_raw_detected_70 / total_dataset_faults * 100.0) if total_dataset_faults > 0 else 0.0
    overall_dsp_rec_70 = (total_dsp_detected_70 / total_dataset_faults * 100.0) if total_dataset_faults > 0 else 0.0
    overall_dsp_rec_50 = (total_dsp_detected_50 / total_dataset_faults * 100.0) if total_dataset_faults > 0 else 0.0
    overall_dsp_rec_argmax = (total_dsp_detected_argmax / total_dataset_faults * 100.0) if total_dataset_faults > 0 else 0.0

    print("\n" + "=" * 80)
    print("GLOBALNA ODPOWIEDŹ: WYKRYWALNOŚĆ AWARII DLA CAŁEGO DATASETU (Z PEŁNYM DSP)")
    print("=" * 80)
    print(f"Łącznie zbadano wycinków audio: {total_dataset_samples}")
    print(f"  - Próbki rzeczywistych AWARII: {total_dataset_faults}")
    print(f"  - Próbki dysków SPRAWNYCH:    {total_dataset_samples - total_dataset_faults}")
    if total_dataset_samples > 0:
        print(f"Czas ewaluacji: {elapsed:.2f} s ({elapsed / total_dataset_samples * 1000:.3f} ms / chunk)")

    print("\n--- WYKRYWALNOŚĆ AWARII (RECALL) — ZBIÓR TESTOWY (NIEWIDZIANY) vs CAŁOŚĆ ---")
    test_kpi = overall_stats.get("test", {})
    if test_kpi:
        print(
            f"  [KPI UNSEEN TEST] BEZ DSP >=0.70: {test_kpi['raw_rec_70']:.2f}% | "
            f"PO DSP >=0.70: {test_kpi['dsp_rec_70']:.2f}% | PO DSP >=0.50: {test_kpi['dsp_rec_50']:.2f}% | "
            f"FPR PO DSP: {test_kpi['dsp_fpr_70']:.2f}%"
        )
    print(f"1. [ALL SPLITS] BEZ DSP (Surowy model, P(fault) >= 0.70): {total_raw_detected_70}/{total_dataset_faults} ({overall_raw_rec_70:.2f}%)")
    print(f"2. [ALL SPLITS] PO UŻYCIU DSP (Próg operacyjny >= 0.70): {total_dsp_detected_70}/{total_dataset_faults} ({overall_dsp_rec_70:.2f}%)")
    print(f"3. [ALL SPLITS] PO UŻYCIU DSP (Standardowy próg >= 0.50): {total_dsp_detected_50}/{total_dataset_faults} ({overall_dsp_rec_50:.2f}%)")
    print(f"4. [ALL SPLITS] PO UŻYCIU DSP (Klasa dominująca argmax):  {total_dsp_detected_argmax}/{total_dataset_faults} ({overall_dsp_rec_argmax:.2f}%)")

    print("\n--- WYKRYWALNOŚĆ PER KLASA USZKODZENIA (PO UŻYCIU DSP, P >= 0.70) ---")
    print(f"{'Typ Uszkodzenia':<25} | {'Łącznie próbek':<15} | {'Wykryte PO DSP':<15} | {'Wykrywalność %':<15}")
    print("-" * 75)
    for c in ["beeping", "clicking", "scratching"]:
        tot = class_stats[c]["total"]
        det = class_stats[c]["dsp_det_70"]
        pct = (det / tot * 100.0) if tot > 0 else 0.0
        print(f"{c:<25} | {tot:<15} | {det:<15} | {pct:>13.2f}%")

    if total_failed_files:
        print(f"\n[WARN] Pominięto łącznie {len(total_failed_files)} plików z powodu błędów odczytu "
              f"(liczby wyżej ich nie obejmują).")

    # Zapis do JSON
    report_file = PROJECT_ROOT / "training_output" / "full_dataset_fault_detection_summary.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "total_dataset_samples": total_dataset_samples,
        "total_faults": total_dataset_faults,
        "overall_raw_recall_70": overall_raw_rec_70,
        "overall_dsp_recall_70": overall_dsp_rec_70,
        "overall_dsp_recall_50": overall_dsp_rec_50,
        "overall_dsp_recall_argmax": overall_dsp_rec_argmax,
        "file_errors": len(total_failed_files),
        "failed_files": total_failed_files,
        "splits": overall_stats,
        "class_breakdown": {
            c: {
                "total": class_stats[c]["total"],
                "raw_det_70": class_stats[c]["raw_det_70"],
                "dsp_det_70": class_stats[c]["dsp_det_70"],
                "dsp_recall_pct": (class_stats[c]["dsp_det_70"] / class_stats[c]["total"] * 100.0) if class_stats[c]["total"] > 0 else 0.0
            }
            for c in CLASSES
        }
    }
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nRaport zapisano do: {report_file}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ap.add_argument("--encoded-dir", default=str(ENCODED_DIR), help="Katalog z split_manifest.json")
    _ap.add_argument("--allow-legacy-split", action="store_true",
                     help="Zezwól na model bez split_manifest_sha256 (validate/test mogą zawierać nagrania treningowe)")
    _args = _ap.parse_args()
    run_full_dataset_test(encoded_dir=Path(_args.encoded_dir), allow_legacy_split=_args.allow_legacy_split)
