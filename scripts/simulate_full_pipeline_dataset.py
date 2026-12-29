#!/usr/bin/env python3
"""
HDD Acoustic Sentinel - Symulacja Pełnego Potoku Aplikacji dla Całego Datasetu
Single Source of Truth: ADR-001, ADR-002, AGENTS.md

Cel skryptu:
1. Symulacja nagrywania mikrofonowego dla każdego z 388 plików audio w całym zbiorze (dataset_categorized).
2. Przepuszczenie sygnału przez kompletny potok DSP:
   - Resampling do 22050 Hz (1 kanał)
   - Bramka ciszy cyfrowej ADR-001 (RMS < 0.002)
   - Wycinki 3.0s (66 150 próbek)
   - Normalizacja szczytowa fali (Peak Normalization)
   - Enkoder Log-Mel STFT [128][259] + Delta + Delta-Delta
   - Z-Score standardisation z eps = 1e-6
   - Analizator harmonicznych RPM (5400/7200/10000/15000) i pisków Stall Beep
   - Fizyczny strażnik DSP (DSPAdversarialGuard / DspPhysicalGuard)
3. Decyzja modelu ONNX (AcousticHddSentinelCNN):
   - Wariant BEZ DSP (surowy Softmax modelu neuronowego)
   - Wariant PO UŻYCIU DSP: prawdziwa decyzja aplikacji dla okna (ml/app_parity.diagnose_chunk_app_parity:
     sourcePreGain + Auto-Gain, bramka ciszy na surowym RMS, strażnik zawsze, clipping sprzed boosta)
4. Dwa poziomy ewaluacji:
   - Poziom A: Okienkowy (Window-level, 3.0s okna, krok 3.0s, N=2539 wycinków)
   - Poziom B: Sesyjny (Session-level, streaming adaptive listening z oknami co 1.5s,
               z Early Stopping i konsensusem; reguły early stop = app_parity.early_stop_reason
               (MainViewModel.evaluateEarlyStop); część „awaria” werdyktu = app_parity.session_verdict)
5. Generowanie pełnych macierzy pomyłek (Confusion Matrix 4x4), raportów klasyfikacji,
   wskaźników wykrywalności usterek (Fault Detection Rate) oraz wykresów graficznych.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from ml.app_parity import (
    EARLY_STOP_NONE, diagnose_chunk_app_parity, early_stop_reason, onnx_predictor, session_verdict,
)

CLASSES = ["beeping", "clicking", "normal", "scratching"]
CHUNK_SAMPLES = int(CHUNK_DURATION * TARGET_SR)  # 66150 próbek


class FullPipelineSimulator:
    """
    Symulator zachowania aplikacji mobilnej Android Acoustic HDD Sentinel.
    """
    def __init__(self, model_path: Path, source_pre_gain: float = 1.0):
        self.model_path = model_path
        self.predict = onnx_predictor(str(model_path))
        self.guard = DSPAdversarialGuard()
        self.source_pre_gain = float(source_pre_gain)
        print(f"[Init] Załadowano model ONNX: {model_path.name} (sourcePreGain={self.source_pre_gain})")

    def process_and_classify_chunk(self, chunk: np.ndarray) -> Dict[str, Any]:
        """
        Decyzja aplikacji dla jednego 3-sekundowego okna surowego audio (66 150 próbek, przed wzmocnieniem):
        ml/app_parity.diagnose_chunk_app_parity (AudioRecorder + AudioPreprocessor + model + DspPhysicalGuard).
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
            "raw_probs": raw_probs,
            "raw_pred_class": CLASSES[int(np.argmax(raw_probs))],
            "raw_is_fault": raw_fault_prob >= 0.70,
            "raw_fault_prob": raw_fault_prob,
            "dsp_probs": dsp_probs,
            "dsp_pred_class": res["dominant_class"],
            "dsp_is_fault": res["is_fault_window"],
            "is_fault_window": res["is_fault_window"],
            "dsp_fault_prob": res["fault_probability"],
            "stop_confidence": res["stop_confidence"],
            "silence_gate": res["silence_gate"],
            "rpm_res": {"has_rotation": res["has_rotation"], "detected_rpm": res["rpm_detected"]},
            "guard_reason": res["guard_reason"],
        }

    def simulate_session_recording(self, waveform: np.ndarray, max_windows: int = 5) -> Dict[str, Any]:
        """
        Symuluje pełną sesję nasłuchu mikrofonowego w aplikacji Android (MainViewModel.java).
        - Próbkowanie z oknem 3.0s i krokiem 1.5s (streaming sliding window)
        - Obsługa do max_windows okien (standardowo do 9.0s nasłuchu)
        - Logika Early Stopping (awaria w >= 2 oknach, lub rotacja RPM >= 80%, lub konsensus 3 okien)
        - Agregacja końcowa i werdykt sesyjny
        """
        step_samples = int(1.5 * TARGET_SR)  # 33075 próbek
        total_samples = len(waveform)

        window_results = []
        fault_windows_count = 0
        detected_rpm = None
        best_anomaly_res = None
        stopped_early = False
        early_stop_reason_str = ""

        # Wyliczamy dostępne okna streamingowe
        n_windows = 0
        offset = 0
        while offset + CHUNK_SAMPLES <= total_samples and n_windows < max_windows:
            window_chunk = waveform[offset:offset + CHUNK_SAMPLES]
            eval_res = self.process_and_classify_chunk(window_chunk)
            window_results.append(eval_res)

            # Detekcja RPM
            if eval_res["rpm_res"].get("has_rotation", False) and eval_res["rpm_res"].get("detected_rpm"):
                detected_rpm = eval_res["rpm_res"]["detected_rpm"]

            # Obsługa awarii
            if eval_res["dsp_is_fault"]:
                fault_windows_count += 1
                if best_anomaly_res is None or eval_res["dsp_probs"][CLASSES.index(eval_res["dsp_pred_class"])] > best_anomaly_res["dsp_probs"][CLASSES.index(best_anomaly_res["dsp_pred_class"])]:
                    best_anomaly_res = eval_res

            # Wczesne zatrzymanie: wspólna reguła ml/app_parity.early_stop_reason (= MainViewModel.evaluateEarlyStop;
            # reguły „sprawny” tylko przy 0 oknach awarii).
            confidence = eval_res["stop_confidence"]
            # Okno awarii albo ciszy przerywa konsensus "sprawny" (jak prev1Blocks/prev2Blocks w MainViewModel).
            blocks = [bool(w["dsp_is_fault"] or w["silence_gate"]) for w in window_results]
            prev1 = n_windows >= 1 and blocks[n_windows - 1]
            prev2 = n_windows >= 2 and blocks[n_windows - 2]
            reason = early_stop_reason(
                fault_windows_count, bool(eval_res["dsp_is_fault"]),
                bool(eval_res["rpm_res"].get("has_rotation", False)), confidence, n_windows + 1, prev1, prev2,
                silence_gate=bool(eval_res["silence_gate"]),
            )
            if reason != EARLY_STOP_NONE:
                stopped_early = True
                early_stop_reason_str = f"Early Stopping: {reason} (okno {n_windows})"
                break

            offset += step_samples
            n_windows += 1

        # Jeśli plik był krótszy niż 3.0s, oceniamy pojedyncze okno z dopełnieniem zerami
        if not window_results:
            padded = np.pad(waveform, (0, max(0, CHUNK_SAMPLES - total_samples)))[:CHUNK_SAMPLES]
            eval_res = self.process_and_classify_chunk(padded)
            window_results.append(eval_res)
            if eval_res["dsp_is_fault"]:
                fault_windows_count += 1
                best_anomaly_res = eval_res

        # =========================================================================
        # Finalna agregacja diagnostyczna (dokładnie jak finalizeDiagnostic w Android)
        # =========================================================================
        num_evaluated = len(window_results)
        avg_dsp_probs = np.mean([w["dsp_probs"] for w in window_results], axis=0)
        avg_raw_probs = np.mean([w["raw_probs"] for w in window_results], axis=0)

        # Wspólna reguła sesji (ml/app_parity.session_verdict): >= 2 okna awarii, bez reguły 1-z-1 dla krótkich
        # nagrań (brakujące okna = cisza). Wczesne zatrzymanie już odtworzone w pętli powyżej.
        is_final_dsp_fault = session_verdict(
            [1.0 if w["dsp_is_fault"] else 0.0 for w in window_results], threshold=0.5, early_stop=False,
        ) and best_anomaly_res is not None

        if is_final_dsp_fault:
            final_dsp_class = best_anomaly_res["dsp_pred_class"]
            final_dsp_conf = float(best_anomaly_res["dsp_probs"][CLASSES.index(final_dsp_class)])
        else:
            final_dsp_class = "normal"
            final_dsp_conf = float(avg_dsp_probs[2])

        # Surowy model bez logiki DSP i bez reguły 2 okien (czysta średnia Softmax):
        raw_final_idx = int(np.argmax(avg_raw_probs))
        final_raw_class = CLASSES[raw_final_idx]
        final_raw_conf = float(avg_raw_probs[raw_final_idx])

        return {
            "num_windows": num_evaluated,
            "stopped_early": stopped_early,
            "early_stop_reason": early_stop_reason_str,
            "detected_rpm": detected_rpm,
            "fault_windows_count": fault_windows_count,
            "final_dsp_class": final_dsp_class,
            "final_dsp_conf": final_dsp_conf,
            "is_final_dsp_fault": is_final_dsp_fault,
            "final_raw_class": final_raw_class,
            "final_raw_conf": final_raw_conf,
            "avg_dsp_probs": avg_dsp_probs,
            "avg_raw_probs": avg_raw_probs
        }


def plot_side_by_side_confusion_matrices(
    cm_raw: np.ndarray,
    cm_dsp: np.ndarray,
    classes: List[str],
    title_suffix: str,
    output_path: Path
):
    """
    Rysuje elegancką podwójną macierz pomyłek: BEZ DSP (Raw Model) vs PO UŻYCIU DSP.
    Pokazuje surowe liczby próbek oraz procenty znormalizowane w wierszach (Recall).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, cm, title, cmap in zip(
        axes,
        [cm_raw, cm_dsp],
        [f"BEZ DSP (Surowy Model CNN)\n{title_suffix}", f"PO UŻYCIU DSP (Potok Aplikacji)\n{title_suffix}"],
        ["Blues", "Greens"]
    ):
        # Normalizacja procentowa per klasa rzeczywista
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.zeros_like(cm, dtype=np.float32)
        for i in range(len(row_sums)):
            if row_sums[i] > 0:
                cm_norm[i] = cm[i] / row_sums[i]

        im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

        # Etykiety osi
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(classes, fontsize=11, fontweight="medium")
        ax.set_yticklabels(classes, fontsize=11, fontweight="medium")
        ax.set_xlabel("Klasa Przewidziana (Predicted Class)", fontsize=11, labelpad=8)
        ax.set_ylabel("Klasa Rzeczywista (True Class)", fontsize=11, labelpad=8)

        # Adnotacje tekstowe w komórkach (Liczba + Procent)
        thresh = 0.5
        for i in range(len(classes)):
            for j in range(len(classes)):
                count = cm[i, j]
                pct = cm_norm[i, j] * 100.0
                text = f"{count}\n({pct:.1f}%)"
                color = "white" if cm_norm[i, j] > thresh else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Wykres] Zapisano macierz pomyłek do: {output_path}")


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


def run_full_pipeline_simulation(encoded_dir: Path = ENCODED_DIR, allow_legacy_split: bool = False,
                                 onnx_path: Path = None, output_dir: Path = None, source_pre_gain: float = 1.0):
    print("=" * 85)
    print("SYMULACJA PEŁNEGO POTOKU APLIKACJI DLA CAŁEGO DATASETU (388 PLIKÓW WAV)")
    print("Potok: Mikrofon -> Resampling -> DSP Enkoder -> ONNX CNN -> RPM Guard -> Werdykt")
    print("=" * 85)

    if onnx_path is not None:
        model_path = Path(onnx_path)
    else:
        model_path = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model.onnx"
        if not model_path.exists():
            model_path = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model_int8.onnx"
    simulator = FullPipelineSimulator(model_path, source_pre_gain=source_pre_gain)

    # Przygotowanie podziału plików źródłowych ADR-001 (Zero Data Leakage)
    print("\n[Krok 1] Podział bazy 388 nagrań źródłowych na splity...")
    splits = load_manifest_splits(model_path, INPUT_DIR, Path(encoded_dir), allow_legacy_split)
    all_files = []
    file_to_split = {}
    for s_name in ["test", "validate", "train"]:
        for f_path, c_name in splits[s_name]:
            all_files.append((f_path, c_name))
            file_to_split[str(f_path)] = s_name

    print(f"  -> Całkowita liczba nagrań WAV: {len(all_files)}")
    print(f"     * Train:    {len(splits['train'])} plików")
    print(f"     * Validate: {len(splits['validate'])} plików")
    print(f"     * Test:     {len(splits['test'])} plików")

    # =========================================================================
    # STRUKTURY DANYCH DLA WYNIKÓW
    # =========================================================================
    # Poziom A: Okienkowy (Wszystkie 3.0s wycinki, krok 3.0s)
    window_y_true = []
    window_y_raw = []
    window_y_dsp = []
    window_splits = []

    # Poziom B: Sesyjny (Każde nagranie jako pełna sesja mikrofonowa z adaptive listening)
    file_y_true = []
    file_y_raw = []
    file_y_dsp = []
    file_splits = []
    file_early_stops = []
    file_detected_rpms = []

    start_time = time.time()
    processed_count = 0
    failed_files: List[Dict[str, str]] = []

    print("\n[Krok 2] Uruchamianie symulacji mikrofonu dla każdego nagrania audio...")

    for f_path, true_cls in all_files:
        split_name = file_to_split[str(f_path)]
        try:
            waveform, sr = sf.read(str(f_path))
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=1)
            if sr != TARGET_SR:
                waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SR)
            waveform = waveform.astype(np.float32)

            # -----------------------------------------------------------------
            # A. Symulacja poziomu sesyjnego aplikacji (Streaming Adaptive Listening)
            # -----------------------------------------------------------------
            session_res = simulator.simulate_session_recording(waveform, max_windows=5)
            file_y_true.append(true_cls)
            file_y_raw.append(session_res["final_raw_class"])
            file_y_dsp.append(session_res["final_dsp_class"])
            file_splits.append(split_name)
            file_early_stops.append(session_res["stopped_early"])
            file_detected_rpms.append(session_res["detected_rpm"])

            # -----------------------------------------------------------------
            # B. Symulacja poziomu pojedynczych okien (Wszystkie 3-sekundowe wycinki)
            # -----------------------------------------------------------------
            chunks = slice_waveform(waveform, sr=TARGET_SR, chunk_dur=CHUNK_DURATION, overlap_dur=0.0, is_train=False)
            for chunk in chunks:
                if len(chunk) < CHUNK_SAMPLES:
                    chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
                elif len(chunk) > CHUNK_SAMPLES:
                    chunk = chunk[:CHUNK_SAMPLES]

                chunk_res = simulator.process_and_classify_chunk(chunk)
                window_y_true.append(true_cls)
                window_y_raw.append(chunk_res["raw_pred_class"])
                window_y_dsp.append(chunk_res["dsp_pred_class"])
                window_splits.append(split_name)

            processed_count += 1
            if processed_count % 50 == 0 or processed_count == len(all_files):
                print(f"  -> Przetworzono {processed_count}/{len(all_files)} plików audio...")

        except Exception as e:
            print(f"  [Błąd pliku] {f_path.name}: {e}")
            failed_files.append({"file": str(f_path.name), "split": split_name, "error": f"{type(e).__name__}: {e}"})

    total_time = time.time() - start_time
    print(f"\n[Gotowe] Przetworzono {processed_count}/{len(all_files)} plików (błędy: {len(failed_files)}) i {len(window_y_true)} wycinków w {total_time:.2f} s ({total_time/len(all_files)*1000:.1f} ms/plik)")

    # =========================================================================
    # OBLICZENIE MACIERZY POMYŁEK I METRYK
    # =========================================================================
    # 1. Macierze pomyłek na poziomie OKIENKOWYM (Window-level)
    cm_window_raw = confusion_matrix(window_y_true, window_y_raw, labels=CLASSES)
    cm_window_dsp = confusion_matrix(window_y_true, window_y_dsp, labels=CLASSES)

    # 2. Macierze pomyłek na poziomie SESYJNYM (File-level / Session-level)
    cm_file_raw = confusion_matrix(file_y_true, file_y_raw, labels=CLASSES)
    cm_file_dsp = confusion_matrix(file_y_true, file_y_dsp, labels=CLASSES)

    # Raporty klasyfikacji per-klasa i makro
    win_raw_p, win_raw_r, win_raw_f1, _ = precision_recall_fscore_support(window_y_true, window_y_raw, labels=CLASSES, average="macro", zero_division=0)
    win_dsp_p, win_dsp_r, win_dsp_f1, _ = precision_recall_fscore_support(window_y_true, window_y_dsp, labels=CLASSES, average="macro", zero_division=0)
    win_raw_acc = float(np.mean(np.array(window_y_raw) == np.array(window_y_true)))
    win_dsp_acc = float(np.mean(np.array(window_y_dsp) == np.array(window_y_true)))

    file_raw_p, file_raw_r, file_raw_f1, _ = precision_recall_fscore_support(file_y_true, file_y_raw, labels=CLASSES, average="macro", zero_division=0)
    file_dsp_p, file_dsp_r, file_dsp_f1, _ = precision_recall_fscore_support(file_y_true, file_y_dsp, labels=CLASSES, average="macro", zero_division=0)
    file_raw_acc = float(np.mean(np.array(file_y_raw) == np.array(file_y_true)))
    file_dsp_acc = float(np.mean(np.array(file_y_dsp) == np.array(file_y_true)))

    # Metryki per klasa
    win_raw_pc = precision_recall_fscore_support(window_y_true, window_y_raw, labels=CLASSES, average=None, zero_division=0)
    win_dsp_pc = precision_recall_fscore_support(window_y_true, window_y_dsp, labels=CLASSES, average=None, zero_division=0)
    file_raw_pc = precision_recall_fscore_support(file_y_true, file_y_raw, labels=CLASSES, average=None, zero_division=0)
    file_dsp_pc = precision_recall_fscore_support(file_y_true, file_y_dsp, labels=CLASSES, average=None, zero_division=0)

    # =========================================================================
    # PREZENTACJA WYNIKÓW W TERMINALU
    # =========================================================================
    print("\n" + "=" * 85)
    print("WYNIKI 1: POZIOM SESYJNY APLIKACJI (SYMULACJA MIKROFONU NA 388 NAGRANIACH)")
    print("=" * 85)
    print(f"Całkowita liczba nagrań: {len(file_y_true)}")
    print(f"Liczba wczesnych zatrzymań (Early Stopping): {sum(file_early_stops)}/{len(file_y_true)} ({sum(file_early_stops)/len(file_y_true)*100:.1f}%)")
    print(f"Dokładność ogólna (Accuracy):")
    print(f"  * BEZ DSP (Surowy Model CNN):  {file_raw_acc*100:.2f}%")
    print(f"  * PO UŻYCIU DSP (Aplikacja):    {file_dsp_acc*100:.2f}% (Poprawa: +{(file_dsp_acc-file_raw_acc)*100:+.2f} p.p.)")
    print(f"Macro F1-Score:")
    print(f"  * BEZ DSP: {file_raw_f1*100:.2f}%")
    print(f"  * PO UŻYCIU DSP: {file_dsp_f1*100:.2f}%\n")

    print("MACIERZ POMYŁEK NA POZIOMIE SESYJNYM (388 PLIKÓW) - PO UŻYCIU DSP:")
    print(f"{'Klasa Rzeczywista':<18} | {'beeping':>8} {'clicking':>9} {'normal':>8} {'scratching':>11} | {'Recall':>8}")
    print("-" * 75)
    for i, cls in enumerate(CLASSES):
        row = cm_file_dsp[i]
        rec = (row[i] / sum(row) * 100) if sum(row) > 0 else 0.0
        print(f"{cls:<18} | {row[0]:>8} {row[1]:>9} {row[2]:>8} {row[3]:>11} | {rec:>7.1f}%")

    print("\n" + "-" * 85)
    print("SZCZEGÓŁOWE METRYKI PER-KLASA NA POZIOMIE SESYJNYM (Z DSP):")
    print(f"{'Klasa':<14} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'Liczba (Support)':>15}")
    print("-" * 75)
    for i, cls in enumerate(CLASSES):
        print(f"{cls:<14} | {file_dsp_pc[0][i]*100:>9.2f}% | {file_dsp_pc[1][i]*100:>9.2f}% | {file_dsp_pc[2][i]*100:>9.2f}% | {file_dsp_pc[3][i]:>15}")

    print("\n" + "=" * 85)
    print(f"WYNIKI 2: POZIOM OKIENKOWY (WSZYSTKIE {len(window_y_true)} WYCINKÓW 3.0s)")
    print("=" * 85)
    print(f"Dokładność ogólna (Accuracy):")
    print(f"  * BEZ DSP: {win_raw_acc*100:.2f}%")
    print(f"  * PO UŻYCIU DSP: {win_dsp_acc*100:.2f}% (Poprawa: +{(win_dsp_acc-win_raw_acc)*100:+.2f} p.p.)")
    print(f"Macro F1-Score:")
    print(f"  * BEZ DSP: {win_raw_f1*100:.2f}%")
    print(f"  * PO UŻYCIU DSP: {win_dsp_f1*100:.2f}%\n")

    print("MACIERZ POMYŁEK NA POZIOMIE OKIENKOWYM (2539 OKIEN) - PO UŻYCIU DSP:")
    print(f"{'Klasa Rzeczywista':<18} | {'beeping':>8} {'clicking':>9} {'normal':>8} {'scratching':>11} | {'Recall':>8}")
    print("-" * 75)
    for i, cls in enumerate(CLASSES):
        row = cm_window_dsp[i]
        rec = (row[i] / sum(row) * 100) if sum(row) > 0 else 0.0
        print(f"{cls:<18} | {row[0]:>8} {row[1]:>9} {row[2]:>8} {row[3]:>11} | {rec:>7.1f}%")

    print("\n" + "-" * 85)
    print("SZCZEGÓŁOWE METRYKI PER-KLASA NA POZIOMIE OKIENKOWYM (Z DSP):")
    print(f"{'Klasa':<14} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'Liczba (Support)':>15}")
    print("-" * 75)
    for i, cls in enumerate(CLASSES):
        print(f"{cls:<14} | {win_dsp_pc[0][i]*100:>9.2f}% | {win_dsp_pc[1][i]*100:>9.2f}% | {win_dsp_pc[2][i]*100:>9.2f}% | {win_dsp_pc[3][i]:>15}")

    # =========================================================================
    # ROZBICIE NA SPLITY (TEST, VALIDATE, TRAIN)
    # =========================================================================
    print("\n" + "=" * 85)
    print("PORÓWNANIE WSKAŹNIKÓW W ROZBICIU NA SPLITY ADR-001 (Zero Data Leakage):")
    print("=" * 85)
    split_metrics = {}
    for s_name in ["test", "validate", "train"]:
        # Filtrujemy dane
        idx_f = [i for i, s in enumerate(file_splits) if s == s_name]
        s_true = [file_y_true[i] for i in idx_f]
        s_raw = [file_y_raw[i] for i in idx_f]
        s_dsp = [file_y_dsp[i] for i in idx_f]

        s_raw_acc = float(np.mean(np.array(s_raw) == np.array(s_true)))
        s_dsp_acc = float(np.mean(np.array(s_dsp) == np.array(s_true)))
        _, _, s_dsp_f1, _ = precision_recall_fscore_support(s_true, s_dsp, labels=CLASSES, average="macro", zero_division=0)
        s_cm_dsp = confusion_matrix(s_true, s_dsp, labels=CLASSES)

        split_metrics[s_name] = {
            "num_files": len(s_true),
            "raw_acc": s_raw_acc,
            "dsp_acc": s_dsp_acc,
            "dsp_f1": s_dsp_f1,
            "cm_dsp": s_cm_dsp.tolist()
        }

        print(f"Split {s_name.upper():<8} ({len(s_true):>3} plików):")
        print(f"  * Accuracy: Raw={s_raw_acc*100:.1f}% -> DSP={s_dsp_acc*100:.1f}% | Macro F1={s_dsp_f1*100:.1f}%")

    # =========================================================================
    # RYSOWANIE I ZAPIS WYKRESÓW MACIERZY POMYŁEK
    # =========================================================================
    out_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "training_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_win_path = out_dir / "confusion_matrix_full_dataset_windows.png"
    plot_file_path = out_dir / "confusion_matrix_full_dataset_files.png"

    plot_side_by_side_confusion_matrices(
        cm_window_raw, cm_window_dsp, CLASSES,
        f"(Cały Dataset: {len(window_y_true)} wycinków 3.0s)",
        plot_win_path
    )

    plot_side_by_side_confusion_matrices(
        cm_file_raw, cm_file_dsp, CLASSES,
        f"(Sesje Mikrofonowe: {len(file_y_true)} nagrań WAV)",
        plot_file_path
    )

    # Zapis danych do JSON
    json_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_files": len(file_y_true),
        "file_errors": len(failed_files),
        "failed_files": failed_files,
        "total_windows": len(window_y_true),
        "classes": CLASSES,
        "session_level": {
            "accuracy_raw": file_raw_acc,
            "accuracy_dsp": file_dsp_acc,
            "macro_f1_raw": file_raw_f1,
            "macro_f1_dsp": file_dsp_f1,
            "confusion_matrix_raw": cm_file_raw.tolist(),
            "confusion_matrix_dsp": cm_file_dsp.tolist(),
            "early_stopping_count": sum(file_early_stops),
            "per_class_dsp": {
                cls: {
                    "precision": float(file_dsp_pc[0][i]),
                    "recall": float(file_dsp_pc[1][i]),
                    "f1": float(file_dsp_pc[2][i]),
                    "support": int(file_dsp_pc[3][i])
                } for i, cls in enumerate(CLASSES)
            }
        },
        "window_level": {
            "accuracy_raw": win_raw_acc,
            "accuracy_dsp": win_dsp_acc,
            "macro_f1_raw": win_raw_f1,
            "macro_f1_dsp": win_dsp_f1,
            "confusion_matrix_raw": cm_window_raw.tolist(),
            "confusion_matrix_dsp": cm_window_dsp.tolist(),
            "per_class_dsp": {
                cls: {
                    "precision": float(win_dsp_pc[0][i]),
                    "recall": float(win_dsp_pc[1][i]),
                    "f1": float(win_dsp_pc[2][i]),
                    "support": int(win_dsp_pc[3][i])
                } for i, cls in enumerate(CLASSES)
            }
        },
        "splits": split_metrics,
        "pipeline": {
            "decision": "ml.app_parity.diagnose_chunk_app_parity",
            "onnx": str(model_path),
            "source_pre_gain": float(source_pre_gain),
        },
    }

    json_path = out_dir / "full_pipeline_simulation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=2, ensure_ascii=False)
    print(f"\n[Zapis] Zapisano podsumowanie JSON do: {json_path}")
    print("=" * 85)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ap.add_argument("--encoded-dir", default=str(ENCODED_DIR), help="Katalog z split_manifest.json")
    _ap.add_argument("--allow-legacy-split", action="store_true",
                     help="Zezwól na model bez split_manifest_sha256 (validate/test mogą zawierać nagrania treningowe)")
    _ap.add_argument("--onnx", default=None,
                     help="Model ONNX (domyślnie exported_models/best_hdd_cnn_model.onnx, aplikacja ładuje INT8)")
    _ap.add_argument("--output-dir", default=None, help="Katalog wykresów i JSON (domyślnie training_output/)")
    _ap.add_argument("--source-pre-gain", type=float, default=1.0,
                     help="sourcePreGain aplikacji (1.0; RAW_MIC 4.0; UNPROCESSED 8.0)")
    _args = _ap.parse_args()
    run_full_pipeline_simulation(encoded_dir=Path(_args.encoded_dir), allow_legacy_split=_args.allow_legacy_split,
                                 onnx_path=_args.onnx, output_dir=_args.output_dir,
                                 source_pre_gain=_args.source_pre_gain)
