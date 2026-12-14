#!/usr/bin/env python3
"""
Weryfikacja parzystości numerycznej DSP: Python (ml/hdd_audio_encoder.py) vs Android Java 17 (AudioPreprocessor.java).
Single Source of Truth: ADR-001 & AGENTS.md

Kompiluje (javac) i uruchamia (java) bezpośrednio klasy DSP w czystej Javie 17
(DspConstants, StftTransformer, MelFilterBank, AudioPreprocessor) oraz porównuje
element-wise wynikowe tensory (3, 128, 259) float32 z encode_audio_chunk().
Wymagany próg parzystości NFR-05: max_abs_diff < 1e-4.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from ml.hdd_audio_encoder import encode_audio_chunk

SAMPLE_RATE = 22050
CHUNK_SAMPLES = 66150
PARITY_THRESHOLD = 1e-4


def find_jdk_bin() -> Tuple[Path, Path]:
    """Znajduje pliki wykonywalne javac i java (JDK 17 z android/gradle.properties, JAVA_HOME lub PATH)."""
    candidates: List[Path] = []

    gradle_properties = PROJECT_ROOT / "android" / "gradle.properties"
    if gradle_properties.exists():
        with open(gradle_properties, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith("org.gradle.java.home="):
                    jdk_home = stripped.split("=", 1)[1].strip()
                    candidates.append(Path(jdk_home) / "bin")

    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidates.append(Path(java_home) / "bin")

    javac_in_path = shutil.which("javac")
    if javac_in_path:
        candidates.append(Path(javac_in_path).resolve().parent)

    for bin_dir in candidates:
        javac = bin_dir / "javac"
        java = bin_dir / "java"
        if javac.exists() and java.exists():
            return javac, java

    raise RuntimeError(
        "Nie znaleziono JDK (javac/java). Skonfiguruj org.gradle.java.home w android/gradle.properties lub JAVA_HOME."
    )


def find_dataset_dir() -> Optional[Path]:
    """Lokalizuje katalog dataset_categorized/ (w PROJECT_ROOT lub wspólnym katalogu repozytorium dla git worktree)."""
    local_dir = PROJECT_ROOT / "dataset_categorized"
    if local_dir.is_dir():
        return local_dir

    try:
        common_dir_raw = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(PROJECT_ROOT),
            text=True,
        ).strip()
        common_dir = Path(common_dir_raw)
        if not common_dir.is_absolute():
            common_dir = (PROJECT_ROOT / common_dir).resolve()
        repo_dataset = common_dir.parent / "dataset_categorized"
        if repo_dataset.is_dir():
            return repo_dataset
    except Exception:
        pass

    return None


def build_test_signals(dataset_dir: Optional[Path]) -> List[Tuple[str, np.ndarray]]:
    """Tworzy zestaw sygnałów syntetycznych oraz realnych plików WAV z dataset_categorized/."""
    cases: List[Tuple[str, np.ndarray]] = []
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 3.0, CHUNK_SAMPLES, endpoint=False, dtype=np.float32)

    # 1. Sygnał syntetyczny: harmoniczne 120/360 Hz + pisk 2400 Hz + szum + transjent
    mixed = (
        0.35 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 5500.0 * t)
        + 0.05 * rng.standard_normal(CHUNK_SAMPLES).astype(np.float32)
    ).astype(np.float32)
    mixed[15000:15100] += np.float32(0.80)
    cases.append(("synthetic:mixed_with_transient", mixed))

    # 2. Czysty stacjonarny ton (test podłóg MIN_STD_LOG_MEL / MIN_STD_DELTA / MIN_STD_DELTA_DELTA)
    pure_tone = (0.01 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    cases.append(("synthetic:stationary_tone_min_std", pure_tone))

    # 3. Ciąg ostrych impulsów (symulacja klikania głowic)
    impulses = (0.005 * rng.standard_normal(CHUNK_SAMPLES)).astype(np.float32)
    for idx in range(4000, CHUNK_SAMPLES - 200, 8000):
        impulses[idx : idx + 32] += np.float32(0.95)
    cases.append(("synthetic:impulse_train", impulses))

    # 4. Realne pliki WAV z dataset_categorized/ (wszystkie 4 klasy)
    if dataset_dir is not None:
        preferred_relpaths = [
            "beeping/Beeping Seagate HDD.wav",
            "beeping/Seized Spindle.wav",
            "clicking/Heads-bad-wd-101403.wav",
            "normal/archive_hdd3_drive_noises.wav",
            "scratching/acs_headcrash_mp3.wav",
        ]
        added_classes = set()
        for rel in preferred_relpaths:
            wav_path = dataset_dir / rel
            if wav_path.is_file():
                y, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
                chunk = y[:CHUNK_SAMPLES].astype(np.float32)
                cases.append((f"wav:{rel}", chunk))
                added_classes.add(rel.split("/")[0])

        # Uzupełnij brakujące klasy pierwszym dostępnym plikiem WAV
        for cls_name in ["beeping", "clicking", "normal", "scratching"]:
            if cls_name not in added_classes:
                cls_dir = dataset_dir / cls_name
                if cls_dir.is_dir():
                    wavs = sorted(cls_dir.glob("*.wav"))
                    if wavs:
                        y, _ = librosa.load(str(wavs[0]), sr=SAMPLE_RATE, mono=True)
                        chunk = y[:CHUNK_SAMPLES].astype(np.float32)
                        cases.append((f"wav:{cls_name}/{wavs[0].name}", chunk))

    return cases


def compile_java_parity_runner(javac: Path, build_dir: Path) -> None:
    """Kompiluje produkcyjne klasy DSP Javy 17 oraz ParityRunner.java bez użycia Gradle."""
    dsp_src_dir = (
        PROJECT_ROOT
        / "android"
        / "app"
        / "src"
        / "main"
        / "java"
        / "com"
        / "acoustichddsentinel"
        / "dsp"
    )
    required_sources = [
        dsp_src_dir / "DspConstants.java",
        dsp_src_dir / "StftTransformer.java",
        dsp_src_dir / "MelFilterBank.java",
        dsp_src_dir / "AudioPreprocessor.java",
    ]
    for src in required_sources:
        if not src.is_file():
            raise FileNotFoundError(f"Brak pliku źródłowego Java DSP: {src}")

    runner_src = build_dir / "ParityRunner.java"
    runner_src.write_text(
        """package com.acoustichddsentinel.dsp;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;

public final class ParityRunner {
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            throw new IllegalArgumentException("Usage: ParityRunner <inRawFloat32> <outRawFloat32>");
        }
        byte[] inBytes = Files.readAllBytes(new File(args[0]).toPath());
        FloatBuffer fb = ByteBuffer.wrap(inBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] samples = new float[fb.remaining()];
        fb.get(samples);

        AudioPreprocessor preprocessor = new AudioPreprocessor();
        float[] flatTensor = preprocessor.processAudioChunkToFlatTensor(samples);

        ByteBuffer outBb = ByteBuffer.allocate(flatTensor.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : flatTensor) {
            outBb.putFloat(v);
        }
        Files.write(new File(args[1]).toPath(), outBb.array());
    }
}
""",
        encoding="utf-8",
    )

    cmd = [str(javac), "-d", str(build_dir)] + [str(s) for s in required_sources] + [str(runner_src)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Kompilacja Java DSP (javac) nie powiodła się:\n{res.stderr}")


def verify_dsp_parity() -> bool:
    print("=" * 88)
    print("TEST PARZYSTOŚCI NUMERYCZNEJ DSP: PYTHON (librosa) vs ANDROID (Java 17 AudioPreprocessor)")
    print("=" * 88)

    javac, java = find_jdk_bin()
    dataset_dir = find_dataset_dir()
    print(f"JDK:     {javac.parent}")
    print(f"Dataset: {dataset_dir if dataset_dir else 'BRAK (tylko sygnały syntetyczne)'}")
    print(f"Próg:    max_abs_diff < {PARITY_THRESHOLD:.1e}\n")

    test_cases = build_test_signals(dataset_dir)
    if dataset_dir is not None:
        wav_count = sum(1 for name, _ in test_cases if name.startswith("wav:"))
        assert wav_count >= 4, f"Oczekiwano co najmniej 4 realnych plików WAV z dataset_categorized/, znaleziono {wav_count}"

    all_passed = True
    global_max_diff = 0.0
    summary_rows: List[Tuple[str, float, float, List[float], bool]] = []

    with tempfile.TemporaryDirectory(prefix="acoustic_dsp_parity_") as tmp:
        build_dir = Path(tmp)
        compile_java_parity_runner(javac, build_dir)

        for idx, (name, signal) in enumerate(test_cases):
            signal_f32 = np.ascontiguousarray(signal, dtype=np.float32)

            # 1. Referencyjny tensor Python (3, 128, 259)
            py_tensor = encode_audio_chunk(signal_f32, sr=SAMPLE_RATE, tensor_format="pytorch")

            # 2. Tensor produkcyjny Android Java 17
            in_raw = build_dir / f"in_{idx}.raw"
            out_raw = build_dir / f"out_{idx}.raw"
            signal_f32.tofile(str(in_raw))

            run_res = subprocess.run(
                [
                    str(java),
                    "-cp",
                    str(build_dir),
                    "com.acoustichddsentinel.dsp.ParityRunner",
                    str(in_raw),
                    str(out_raw),
                ],
                capture_output=True,
                text=True,
            )
            if run_res.returncode != 0:
                raise RuntimeError(f"Uruchomienie Java ParityRunner dla {name} nie powiodło się:\n{run_res.stderr}")

            java_flat = np.fromfile(str(out_raw), dtype=np.float32)
            assert java_flat.size == 3 * 128 * 259, f"Nieprawidłowy rozmiar tensora Java: {java_flat.size}"
            java_tensor = java_flat.reshape((3, 128, 259))

            # 3. Walidacja niezmienników IEEE 754 i kształtu
            assert py_tensor.shape == (3, 128, 259), f"Błędny kształt Python: {py_tensor.shape}"
            assert java_tensor.shape == py_tensor.shape, f"Błędny kształt Java: {java_tensor.shape}"
            assert np.all(np.isfinite(py_tensor)), f"NaN/Inf w tensorze Python ({name})"
            assert np.all(np.isfinite(java_tensor)), f"NaN/Inf w tensorze Java ({name})"

            diff = np.abs(py_tensor - java_tensor)
            max_abs_diff = float(np.max(diff))
            mean_abs_diff = float(np.mean(diff))
            ch_diffs = [float(np.max(diff[c])) for c in range(3)]
            passed = max_abs_diff < PARITY_THRESHOLD

            global_max_diff = max(global_max_diff, max_abs_diff)
            if not passed:
                all_passed = False

            summary_rows.append((name, max_abs_diff, mean_abs_diff, ch_diffs, passed))

    print(f"{'Przypadek testowy':<46} {'max_abs_diff':>13} {'mean_abs_diff':>14} {'[Mel, D1, D2]':>30} {'Status':>7}")
    print("-" * 114)
    for name, max_d, mean_d, ch_d, passed in summary_rows:
        ch_str = f"[{ch_d[0]:.2e}, {ch_d[1]:.2e}, {ch_d[2]:.2e}]"
        status = "PASS" if passed else "FAIL"
        print(f"{name:<46} {max_d:>13.6e} {mean_d:>14.6e} {ch_str:>30} {status:>7}")

    print("-" * 114)
    print(f"Maksymalna różnica globalna (wszystkie {len(summary_rows)} przypadków): {global_max_diff:.6e} (próg: < {PARITY_THRESHOLD:.1e})")

    if not all_passed:
        print("\n[FAIL] Wykryto rozbieżność DSP Python vs Java >= 1e-4!")
        return False

    print("\n[OK] Pełna parzystość numeryczna DSP Python <-> Java 17 potwierdzona (< 1e-4)!")
    print("=" * 88)
    return True


if __name__ == "__main__":
    ok = verify_dsp_parity()
    sys.exit(0 if ok else 1)
