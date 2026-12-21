#!/usr/bin/env python3
"""
HDD Acoustic Sentinel - Pełna Ewaluacja Potoku Aplikacji i Modelu (Z DSP vs Bez DSP)
Single Source of Truth: ADR-001, ADR-002, AGENTS.md

Cel ewaluacji:
1. Przetestowanie modelu i potoku aplikacji na autentycznych próbkach audio ze zbioru testowego (test split)
   oraz zbioru treningowego (train split).
2. Przetestowanie odporności na szumy komputerowe (wentylatory PC, tło akustyczne ~45 dB SPL)
   oraz weryfikacja na 4 rzeczywistych sprawnych dyskach HDD (Toshiba, WD, Seagate, HGST).
3. Bezpośrednie porównanie zachowania:
   - BEZ DSP (Surowy model neuronowy ONNX / PyTorch - czysty Softmax)
   - PO UŻYCIU DSP (Aplikacja z potokiem DSP: AudioPreprocessor + RpmHarmonicsAnalyzer + DspPhysicalGuard)
4. Obliczenie pełnych metryk:
   - Macierz pomyłek (Confusion Matrix) dla 4 klas
   - Wskaźniki Precision, Recall, F1 per klasa
   - Accuracy ogólna
   - False Positive Rate (FPR) na dyskach sprawnych i szumach tła
   - Wskaźnik wykrywania rotacji wrzeciona (5400 / 7200 RPM)
   - Liczba błędów surowego modelu naprawionych przez filtry DSP.

Decyzja „PO DSP” to prawdziwa decyzja aplikacji dla okna (ml/app_parity.diagnose_chunk_app_parity):
sourcePreGain + Auto-Gain boost, bramka ciszy na surowym RMS (przed wzmocnieniem), strażnik DSP
zawsze (także przy wykrytej rotacji), clipping liczony na sygnale sprzed boosta, P(fault) >= 0.70.
„BEZ DSP” to argmax/P(fault) surowego modelu na tym samym tensorze (po wzmocnieniu aplikacji).
Okna z RMS < 0.002 są pomijane przez slice_waveform (jak przy budowie dataset_encoded).
"""

import os
import sys
import json
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import soundfile as sf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.hdd_audio_encoder import (
    manifest_split_files,
    slice_waveform,
    encode_audio_chunk,
    TARGET_SR,
    CHUNK_DURATION,
    INPUT_DIR,
    OUTPUT_DIR as ENCODED_DIR,
)
from ml.dsp_adversarial_guard import DSPAdversarialGuard
from ml.app_parity import diagnose_chunk_app_parity, onnx_predictor

CLASSES = ["beeping", "clicking", "normal", "scratching"]
CHUNK_SAMPLES = int(CHUNK_DURATION * TARGET_SR)  # 66150 próbek

# Rozszerzenia czytane przez soundfile (libsndfile >= 1.1 czyta też mp3).
AUDIO_EXTENSIONS = (".wav", ".ogg", ".flac", ".mp3")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def glob_audio(directory: Path, stem_pattern: str = "*") -> List[Path]:
    """Pliki audio o wszystkich obsługiwanych rozszerzeniach (nie tylko *.wav), posortowane."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob(stem_pattern)
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)


def exclude_training_duplicates(holdout_files: List[Path],
                                training_files: List[Path]) -> Tuple[List[Path], List[Path]]:
    """
    Holdout nie może zawierać nagrań identycznych bajtowo (MD5) z plikami treningowymi
    (np. data/raw/outliers_oe/oe_pc_fan_turbulent_* == dataset_categorized/normal/oe_pc_fan_turbulent_*).
    Zwraca (pozostawione, wykluczone).
    """
    train_hashes = {file_md5(Path(p)) for p in training_files if Path(p).is_file()}
    kept: List[Path] = []
    excluded: List[Path] = []
    for p in holdout_files:
        (excluded if file_md5(p) in train_hashes else kept).append(p)
    return kept, excluded


class AppPipelineTester:
    def __init__(self, model_path: Path, source_pre_gain: float = 1.0):
        self.model_path = model_path
        self.predict = onnx_predictor(str(model_path))
        self.guard = DSPAdversarialGuard()
        self.source_pre_gain = float(source_pre_gain)
        print(f"[Init] Załadowano model ONNX: {model_path.name} (sourcePreGain={self.source_pre_gain})")

    def evaluate_chunk(self, chunk: np.ndarray) -> Dict[str, Any]:
        """
        Ocenia pojedynczy 3-sekundowy chunk audio (surowy, przed jakimkolwiek wzmocnieniem):
        1. Surowy model ONNX (bez strażnika DSP), na tensorze z przetworzonego sygnału aplikacji
        2. Decyzja aplikacji dla okna (diagnose_chunk_app_parity)
        """
        res = diagnose_chunk_app_parity(
            np.asarray(chunk, dtype=np.float32), self.predict,
            source_pre_gain=self.source_pre_gain, guard=self.guard, sr=TARGET_SR,
        )
        raw_probs = np.array([res["raw_probabilities"][c] for c in CLASSES], dtype=np.float32)
        dsp_probs = np.array([res["sanitized_probabilities"][c] for c in CLASSES], dtype=np.float32)
        raw_fault_prob = float(np.float32(raw_probs[0] + raw_probs[1] + raw_probs[3]))
        return {
            "rms": res["raw_rms"],
            "raw_pred_class": CLASSES[int(np.argmax(raw_probs))],
            "raw_probs": raw_probs,
            "raw_is_fault": raw_fault_prob >= 0.70,
            "dsp_pred_class": res["dominant_class"],
            "dsp_probs": dsp_probs,
            "dsp_is_fault": res["is_fault_window"],
            "rpm_detected": res["rpm_detected"],
            "has_rotation": res["has_rotation"],
            "silence_gate": res["silence_gate"],
            "guard_reason": res["guard_reason"],
        }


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


def run_full_evaluation(encoded_dir: Path = ENCODED_DIR, allow_legacy_split: bool = False,
                        onnx_path: Path = None, output_dir: Path = None, source_pre_gain: float = 1.0):
    print("=" * 80)
    print("PEŁNY TEST EWALUACYJNY POTOKU APLIKACJI I MODELU (Z DSP vs BEZ DSP)")
    print("=" * 80)

    # 1. Sprawdzenie modelu
    if onnx_path is not None:
        model_path = Path(onnx_path)
    else:
        model_path = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model.onnx"
        if not model_path.exists():
            model_path = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model_int8.onnx"
    tester = AppPipelineTester(model_path, source_pre_gain=source_pre_gain)

    # 2. Podział plików źródłowych (Zero Data Leakage)
    print("\n[Krok 1] Przygotowanie podziału plików źródłowych ADR-001...")
    splits = load_manifest_splits(model_path, INPUT_DIR, Path(encoded_dir), allow_legacy_split)
    print(f"  -> Zbiór treningowy: {len(splits['train'])} plików")
    print(f"  -> Zbiór walidacyjny: {len(splits['validate'])} plików")
    print(f"  -> Zbiór testowy:     {len(splits['test'])} plików")

    results_summary: Dict[str, Any] = {}

    for split_name in ["test", "train"]:
        print("\n" + "=" * 80)
        print(f"EWALUACJA ZBIORU: {split_name.upper()} (Zero Data Leakage)")
        print("=" * 80)

        file_list = splits[split_name]
        is_train = (split_name == "train")

        # Aby test nie trwał zbyt długo, dla zbioru train próbkujemy reprezentatywny podzbiór
        # (do 80 plików: po max 20 na klasę), a zbiór testowy badamy w 100%!
        if is_train:
            selected_files = []
            class_counts = {c: 0 for c in CLASSES}
            for path, cls in file_list:
                if class_counts[cls] < 20:
                    selected_files.append((path, cls))
                    class_counts[cls] += 1
        else:
            selected_files = file_list

        y_true_all: List[str] = []
        y_raw_pred_all: List[str] = []
        y_dsp_pred_all: List[str] = []

        raw_binary_tp, raw_binary_fp, raw_binary_tn, raw_binary_fn = 0, 0, 0, 0
        dsp_binary_tp, dsp_binary_fp, dsp_binary_tn, dsp_binary_fn = 0, 0, 0, 0

        rotation_detected_normal = 0
        total_normal_chunks = 0
        dsp_corrections_count = 0  # Błędy surowego modelu poprawione przez DSP

        total_chunks = 0
        failed_files: List[Dict[str, str]] = []

        for path, true_cls in selected_files:
            try:
                y, sr = sf.read(str(path))
                if y.ndim > 1:
                    y = np.mean(y, axis=1)
                if sr != TARGET_SR:
                    import librosa
                    y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

                # Cięcie na wycinki: dla test step=3.0s (czyste), dla train step=3.0s dla równego porównania
                chunks = slice_waveform(y, sr=TARGET_SR, chunk_dur=CHUNK_DURATION, overlap_dur=0.0, is_train=False)

                for chunk in chunks:
                    if len(chunk) < CHUNK_SAMPLES:
                        chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
                    elif len(chunk) > CHUNK_SAMPLES:
                        chunk = chunk[:CHUNK_SAMPLES]

                    eval_res = tester.evaluate_chunk(chunk)
                    total_chunks += 1

                    raw_pred = eval_res["raw_pred_class"]
                    dsp_pred = eval_res["dsp_pred_class"]

                    y_true_all.append(true_cls)
                    y_raw_pred_all.append(raw_pred)
                    y_dsp_pred_all.append(dsp_pred)

                    is_true_fault = (true_cls != "normal")
                    raw_fault = eval_res["raw_is_fault"]
                    dsp_fault = eval_res["dsp_is_fault"]

                    # Metryki binarne RAW
                    if is_true_fault and raw_fault: raw_binary_tp += 1
                    elif is_true_fault and not raw_fault: raw_binary_fn += 1
                    elif not is_true_fault and raw_fault: raw_binary_fp += 1
                    else: raw_binary_tn += 1

                    # Metryki binarne DSP
                    if is_true_fault and dsp_fault: dsp_binary_tp += 1
                    elif is_true_fault and not dsp_fault: dsp_binary_fn += 1
                    elif not is_true_fault and dsp_fault: dsp_binary_fp += 1
                    else: dsp_binary_tn += 1

                    # Weryfikacja rotacji dla normalnych dysków
                    if true_cls == "normal":
                        total_normal_chunks += 1
                        if eval_res["has_rotation"]:
                            rotation_detected_normal += 1

                    # Weryfikacja korekt DSP
                    if raw_pred != true_cls and dsp_pred == true_cls:
                        dsp_corrections_count += 1

            except Exception as e:
                print(f"  [Błąd pliku] {path.name}: {e}")
                failed_files.append({"file": path.name, "error": f"{type(e).__name__}: {e}"})

        if failed_files:
            print(f"  [WARN] {split_name}: pominięto {len(failed_files)} plików z powodu błędów "
                  f"(okna sprzed błędu mogły zostać policzone): {[f['file'] for f in failed_files]}")

        # Obliczenie metryk wieloklasowych
        raw_acc = float(np.mean(np.array(y_raw_pred_all) == np.array(y_true_all)))
        dsp_acc = float(np.mean(np.array(y_dsp_pred_all) == np.array(y_true_all)))

        raw_prec, raw_rec, raw_f1, _ = precision_recall_fscore_support(
            y_true_all, y_raw_pred_all, labels=CLASSES, average="macro", zero_division=0
        )
        dsp_prec, dsp_rec, dsp_f1, _ = precision_recall_fscore_support(
            y_true_all, y_dsp_pred_all, labels=CLASSES, average="macro", zero_division=0
        )

        # Raport per-klasa
        raw_per_class = precision_recall_fscore_support(
            y_true_all, y_raw_pred_all, labels=CLASSES, average=None, zero_division=0
        )
        dsp_per_class = precision_recall_fscore_support(
            y_true_all, y_dsp_pred_all, labels=CLASSES, average=None, zero_division=0
        )

        # Metryki binarne
        raw_bin_recall = raw_binary_tp / (raw_binary_tp + raw_binary_fn) if (raw_binary_tp + raw_binary_fn) > 0 else 0.0
        raw_bin_prec = raw_binary_tp / (raw_binary_tp + raw_binary_fp) if (raw_binary_tp + raw_binary_fp) > 0 else 0.0
        raw_bin_fpr = raw_binary_fp / (raw_binary_fp + raw_binary_tn) if (raw_binary_fp + raw_binary_tn) > 0 else 0.0

        dsp_bin_recall = dsp_binary_tp / (dsp_binary_tp + dsp_binary_fn) if (dsp_binary_tp + dsp_binary_fn) > 0 else 0.0
        dsp_bin_prec = dsp_binary_tp / (dsp_binary_tp + dsp_binary_fp) if (dsp_binary_tp + dsp_binary_fp) > 0 else 0.0
        dsp_bin_fpr = dsp_binary_fp / (dsp_binary_fp + dsp_binary_tn) if (dsp_binary_fp + dsp_binary_tn) > 0 else 0.0

        rpm_detection_rate = (rotation_detected_normal / total_normal_chunks * 100.0) if total_normal_chunks > 0 else 0.0

        # Wyświetlenie wyników
        print(f"Przebadano łącznie wycinków 3.0s: {total_chunks}")
        print("\n--- PORÓWNANIE WYNIKÓW: BEZ DSP vs PO UŻYCIU DSP ---")
        print(f"{'Metryka':<35} | {'BEZ DSP (Raw Model)':<22} | {'PO UŻYCIU DSP (App)':<22} | {'Różnica':<10}")
        print("-" * 98)
        print(f"{'Ogólna dokładność (Accuracy)':<35} | {raw_acc * 100:>20.2f}% | {dsp_acc * 100:>20.2f}% | {(dsp_acc - raw_acc) * 100:>+8.2f}%")
        print(f"{'Średnia F1 (Macro F1)':<35} | {raw_f1 * 100:>20.2f}% | {dsp_f1 * 100:>20.2f}% | {(dsp_f1 - raw_f1) * 100:>+8.2f}%")
        print(f"{'Precyzja makro (Macro Precision)':<35} | {raw_prec * 100:>20.2f}% | {dsp_prec * 100:>20.2f}% | {(dsp_prec - raw_prec) * 100:>+8.2f}%")
        print(f"{'Czułość makro (Macro Recall)':<35} | {raw_rec * 100:>20.2f}% | {dsp_rec * 100:>20.2f}% | {(dsp_rec - raw_rec) * 100:>+8.2f}%")
        print("-" * 98)
        print(f"{'Binarny Recall (Wykrycie awarii)':<35} | {raw_bin_recall * 100:>20.2f}% | {dsp_bin_recall * 100:>20.2f}% | {(dsp_bin_recall - raw_bin_recall) * 100:>+8.2f}%")
        print(f"{'Binarna Precyzja':<35} | {raw_bin_prec * 100:>20.2f}% | {dsp_bin_prec * 100:>20.2f}% | {(dsp_bin_prec - raw_bin_prec) * 100:>+8.2f}%")
        print(f"{'False Positive Rate (Fałszywy alarm)':<35} | {raw_bin_fpr * 100:>20.2f}% | {dsp_bin_fpr * 100:>20.2f}% | {(dsp_bin_fpr - raw_bin_fpr) * 100:>+8.2f}%")
        print(f"{'Wykrywalność rotacji RPM (normal)':<35} | {'N/A (Brak DSP)':>22} | {rpm_detection_rate:>20.1f}% | {'--':>10}")
        print(f"{'Błędy surowe naprawione przez DSP':<35} | {'0 (Baza)':>22} | {dsp_corrections_count:>20} | {f'+{dsp_corrections_count}':>10}")

        print("\n--- METRYKI PER KLASA (F1-SCORE) ---")
        print(f"{'Klasa':<15} | {'BEZ DSP F1':<15} | {'PO DSP F1':<15} | {'BEZ DSP Rec':<15} | {'PO DSP Rec':<15}")
        print("-" * 80)
        for i, c in enumerate(CLASSES):
            print(f"{c:<15} | {raw_per_class[2][i]*100:>13.1f}% | {dsp_per_class[2][i]*100:>13.1f}% | {raw_per_class[1][i]*100:>13.1f}% | {dsp_per_class[1][i]*100:>13.1f}%")

        # Macierz pomyłek PO DSP
        cm_dsp = confusion_matrix(y_true_all, y_dsp_pred_all, labels=CLASSES)
        print(f"\n--- MACIERZ POMYŁEK PO UŻYCIU DSP ({split_name.upper()}) ---")
        header_title = "True \\ Pred"
        print(f"{header_title:<15} | " + " | ".join([f"{c:>12}" for c in CLASSES]))
        print("-" * 75)
        for i, c in enumerate(CLASSES):
            row_str = " | ".join([f"{cm_dsp[i, j]:>12}" for j in range(len(CLASSES))])
            print(f"{c:<15} | {row_str}")

        results_summary[split_name] = {
            "total_chunks": total_chunks,
            "raw_acc": raw_acc,
            "dsp_acc": dsp_acc,
            "raw_f1": raw_f1,
            "dsp_f1": dsp_f1,
            "raw_bin_fpr": raw_bin_fpr,
            "dsp_bin_fpr": dsp_bin_fpr,
            "dsp_bin_recall": dsp_bin_recall,
            "dsp_corrections": dsp_corrections_count,
            "rpm_detection_rate": rpm_detection_rate,
            "per_class_f1_dsp": {c: float(dsp_per_class[2][i]) for i, c in enumerate(CLASSES)},
            "file_errors": len(failed_files),
            "failed_files": failed_files,
        }

    # =========================================================================
    # TEST SPECJALNY: 320 OKIEN 4 AUTENTYCZNYCH DYSKÓW STUDY RECORDINGS
    # =========================================================================
    print("\n" + "=" * 80)
    print("EWALUACJA SPECJALNA: 320 OKIEN AUTENTYCZNYCH DYSKÓW FIZYCZNYCH (4-MIN STUDY)")
    print("=" * 80)
    study_dir = PROJECT_ROOT / "tests" / "recordings_4min_study"
    study_files = sorted(list(study_dir.glob("*/*.wav")))

    study_raw_false_alarms = 0
    study_dsp_false_alarms = 0
    study_total_windows = 0
    study_rpm_detected = 0

    for wf in study_files:
        y, sr = sf.read(str(wf))
        if y.ndim > 1: y = np.mean(y, axis=1)
        if sr != TARGET_SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

        num_windows = len(y) // CHUNK_SAMPLES
        for w in range(num_windows):
            chunk = y[w * CHUNK_SAMPLES : (w + 1) * CHUNK_SAMPLES]
            eval_res = tester.evaluate_chunk(chunk)
            study_total_windows += 1

            if eval_res["raw_is_fault"]:
                study_raw_false_alarms += 1
            if eval_res["dsp_is_fault"]:
                study_dsp_false_alarms += 1
            if eval_res["has_rotation"]:
                study_rpm_detected += 1

    study_raw_fpr = (study_raw_false_alarms / study_total_windows * 100.0) if study_total_windows > 0 else 0.0
    study_dsp_fpr = (study_dsp_false_alarms / study_total_windows * 100.0) if study_total_windows > 0 else 0.0
    study_rpm_pct = (study_rpm_detected / study_total_windows * 100.0) if study_total_windows > 0 else 0.0

    print(f"Zbadano okien rzeczywistych dysków (Toshiba, WD, Seagate, HGST): {study_total_windows}")
    print(f"Fałszywe alarmy awarii BEZ DSP: {study_raw_false_alarms} (FPR: {study_raw_fpr:.2f}%)")
    print(f"Fałszywe alarmy awarii PO UŻYCIU DSP: {study_dsp_false_alarms} (FPR: {study_dsp_fpr:.2f}%)")
    print(f"Wykrycie prawidłowej rotacji silnika wrzeciona (5400/7200 RPM): {study_rpm_detected}/{study_total_windows} ({study_rpm_pct:.1f}%)")

    # =========================================================================
    # TEST SPECJALNY: ODPORNOŚĆ NA SZUMY WENTYLATORÓW I TŁA PC
    # =========================================================================
    print("\n" + "=" * 80)
    print("EWALUACJA SPECJALNA: ODPORNOŚĆ NA SZUMY WENTYLATORÓW I TŁA PC (~45 dB SPL)")
    print("=" * 80)
    ambient_candidates = []
    ambient_candidates.extend(glob_audio(PROJECT_ROOT / "data" / "raw" / "outliers_oe", "oe_pc_fan*"))
    ambient_candidates.extend(glob_audio(PROJECT_ROOT / "data" / "raw" / "computer_ambient"))
    # Pliki identyczne (MD5) z nagraniami treningowymi to nie holdout (oe_pc_fan_turbulent_* są w train).
    ambient_files, ambient_excluded = exclude_training_duplicates(
        ambient_candidates, [p for p, _ in splits["train"]])
    if ambient_excluded:
        print(f"  [INFO] Wykluczono {len(ambient_excluded)} plików tła identycznych (MD5) z nagraniami "
              f"treningowymi: {[p.name for p in ambient_excluded]}")
    print(f"  Pliki tła w holdoucie: {len(ambient_files)}")
    amb_failed_files: List[Dict[str, str]] = []

    amb_raw_false_alarms = 0
    amb_dsp_false_alarms = 0
    amb_total = 0

    for af in ambient_files:
        try:
            y, sr = sf.read(str(af))
            if y.ndim > 1: y = np.mean(y, axis=1)
            if sr != TARGET_SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

            num_w = max(1, len(y) // CHUNK_SAMPLES)
            for w in range(num_w):
                chunk = y[w * CHUNK_SAMPLES : (w + 1) * CHUNK_SAMPLES]
                if len(chunk) < CHUNK_SAMPLES:
                    chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
                eval_res = tester.evaluate_chunk(chunk)
                amb_total += 1
                if eval_res["raw_is_fault"]:
                    amb_raw_false_alarms += 1
                if eval_res["dsp_is_fault"]:
                    amb_dsp_false_alarms += 1
        except Exception as e:
            print(f"  [WARN] Błąd odczytu pliku tła {af.name}: {e}")
            amb_failed_files.append({"file": af.name, "error": f"{type(e).__name__}: {e}"})
    if amb_failed_files:
        print(f"  [WARN] Tło PC: pominięto {len(amb_failed_files)} plików z powodu błędów "
              f"(okna sprzed błędu mogły zostać policzone): {[f['file'] for f in amb_failed_files]}")

    amb_raw_fpr = (amb_raw_false_alarms / amb_total * 100.0) if amb_total > 0 else 0.0
    amb_dsp_fpr = (amb_dsp_false_alarms / amb_total * 100.0) if amb_total > 0 else 0.0

    print(f"Zbadano okien szumów wentylatorów PC / chłodzenia: {amb_total}")
    print(f"Fałszywe alarmy awarii BEZ DSP (surowy model): {amb_raw_false_alarms} (FPR: {amb_raw_fpr:.2f}%)")
    print(f"Fałszywe alarmy awarii PO UŻYCIU DSP:          {amb_dsp_false_alarms} (FPR: {amb_dsp_fpr:.2f}%)")

    # Zapis raportu do JSON
    out_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "training_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "evaluation_with_vs_without_dsp.json"
    results_summary["pipeline"] = {
        "decision": "ml.app_parity.diagnose_chunk_app_parity",
        "onnx": str(model_path),
        "source_pre_gain": float(source_pre_gain),
    }
    results_summary["real_drives_study"] = {
        "total_windows": study_total_windows,
        "raw_fpr": study_raw_fpr,
        "dsp_fpr": study_dsp_fpr,
        "rpm_detection_rate": study_rpm_pct
    }
    results_summary["ambient_noise_study"] = {
        "total_windows": amb_total,
        "raw_fpr": amb_raw_fpr,
        "dsp_fpr": amb_dsp_fpr,
        "files_used": [p.name for p in ambient_files],
        "excluded_training_duplicates": len(ambient_excluded),
        "excluded_files": [p.name for p in ambient_excluded],
        "file_errors": len(amb_failed_files),
        "failed_files": amb_failed_files,
    }
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n[Raport] Pełny raport zapisano do: {report_file}")
    print("=" * 80)
    print("EWALUACJA ZAKOŃCZONA SUKCESEM!")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ap.add_argument("--encoded-dir", default=str(ENCODED_DIR), help="Katalog z split_manifest.json")
    _ap.add_argument("--allow-legacy-split", action="store_true",
                     help="Zezwól na model bez split_manifest_sha256 (validate/test mogą zawierać nagrania treningowe)")
    _ap.add_argument("--onnx", default=None,
                     help="Model ONNX (domyślnie exported_models/best_hdd_cnn_model.onnx, aplikacja ładuje INT8)")
    _ap.add_argument("--output-dir", default=None, help="Katalog raportu JSON (domyślnie training_output/)")
    _ap.add_argument("--source-pre-gain", type=float, default=1.0,
                     help="sourcePreGain aplikacji (1.0; RAW_MIC 4.0; UNPROCESSED 8.0)")
    _args = _ap.parse_args()
    run_full_evaluation(encoded_dir=Path(_args.encoded_dir), allow_legacy_split=_args.allow_legacy_split,
                        onnx_path=_args.onnx, output_dir=_args.output_dir,
                        source_pre_gain=_args.source_pre_gain)
