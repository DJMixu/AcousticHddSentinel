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
from ml.rpm_harmonics_analyzer import analyze_frequency_peaks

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
        dsp_src_dir / "RpmHarmonicsAnalyzer.java",
        dsp_src_dir / "DspPhysicalGuard.java",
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
        if (args.length != 3 || (!"tensor".equals(args[0]) && !"rpm".equals(args[0]) && !"guard".equals(args[0]))) {
            throw new IllegalArgumentException("Usage: ParityRunner <tensor|rpm|guard> <inRawFloat32> <outFile>");
        }
        byte[] inBytes = Files.readAllBytes(new File(args[1]).toPath());
        FloatBuffer fb = ByteBuffer.wrap(inBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] samples = new float[fb.remaining()];
        fb.get(samples);

        if ("tensor".equals(args[0])) {
            AudioPreprocessor preprocessor = new AudioPreprocessor();
            float[] flatTensor = preprocessor.processAudioChunkToFlatTensor(samples);
            ByteBuffer outBb = ByteBuffer.allocate(flatTensor.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : flatTensor) {
                outBb.putFloat(v);
            }
            Files.write(new File(args[2]).toPath(), outBb.array());
        } else if ("guard".equals(args[0])) {
            AudioPreprocessor preprocessor = new AudioPreprocessor();
            float[] flatTensor = preprocessor.processAudioChunkToFlatTensor(samples);
            DspPhysicalGuard guard = new DspPhysicalGuard();
            DspPhysicalGuard.SpectralBands b = guard.computeSpectralBands(DspPhysicalGuard.removeDcOffset(samples));
            DspPhysicalGuard.SanitizationResult rc = guard.sanitizeProbabilities(
                    new float[]{0.05f, 0.80f, 0.10f, 0.05f}, samples, flatTensor, null, -1.0f, null);
            DspPhysicalGuard.SanitizationResult rs = guard.sanitizeProbabilities(
                    new float[]{0.10f, 0.10f, 0.20f, 0.60f}, samples, flatTensor, null, -1.0f, null);
            String line = String.format(
                    java.util.Locale.US,
                    "%.6f|%.6f|%.6f|%.6f|%.6f|%.6f|%.4f|%d|%d|%d|%d",
                    b.getLowFreqRatio(), b.getLowMidRatio(), b.getHighFreqFraction(), b.getMidHighRatio(),
                    b.flatnessHigh, b.spectralSlope, rc.crestFactor, rc.transientPeakCount,
                    rc.isAerodynamicFanOrPurifier ? 1 : 0, rc.vetoClicking ? 1 : 0, rs.isEnterpriseSpindleWindage ? 1 : 0
            );
            Files.writeString(new File(args[2]).toPath(), line);
        } else {
            RpmHarmonicsAnalyzer rpmAnalyzer = new RpmHarmonicsAnalyzer();
            RpmHarmonicsAnalyzer.RpmResult r = rpmAnalyzer.analyzeChunk(samples);
            String line = String.format(
                    java.util.Locale.US,
                    "%s|%s|%d|%.2f|%s|%.2f",
                    r.hasRotation ? "1" : "0",
                    r.detectedRpm != null ? r.detectedRpm : "NONE",
                    r.nominalRpm,
                    r.f0FoundHz,
                    r.hasStallBeep ? "1" : "0",
                    r.stallBeepFreqHz
            );
            Files.writeString(new File(args[2]).toPath(), line);
        }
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
                    "tensor",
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

    # 4. Parytet logiczny i częstotliwościowy RpmHarmonicsAnalyzer Python <-> Java 17
    print("\n" + "=" * 88)
    print("TEST PARZYSTOŚCI RPM HARMONICS ANALYZER: PYTHON vs ANDROID (Java 17)")
    print("=" * 88)
    rng_rpm = np.random.default_rng(77)
    t_rpm = np.linspace(0.0, 3.0, CHUNK_SAMPLES, endpoint=False, dtype=np.float32)

    rpm_cases: List[Tuple[str, np.ndarray]] = [
        ("rpm:5400", (0.30 * np.sin(2 * np.pi * 90 * t_rpm) + 0.18 * np.sin(2 * np.pi * 180 * t_rpm) + 0.10 * np.sin(2 * np.pi * 270 * t_rpm) + 0.015 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)),
        ("rpm:7200", (0.35 * np.sin(2 * np.pi * 120 * t_rpm) + 0.20 * np.sin(2 * np.pi * 240 * t_rpm) + 0.12 * np.sin(2 * np.pi * 360 * t_rpm) + 0.015 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)),
        ("rpm:10000", (0.30 * np.sin(2 * np.pi * 166.67 * t_rpm) + 0.18 * np.sin(2 * np.pi * 333.34 * t_rpm) + 0.10 * np.sin(2 * np.pi * 500.0 * t_rpm) + 0.015 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)),
        ("rpm:pc_fan_140hz", (0.08 * np.sin(2 * np.pi * 140 * t_rpm) + 0.05 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)),
        ("rpm:voice_vibrato_120hz", (0.35 * np.sin(2 * np.pi * np.cumsum(120.0 + 15.0 * np.sin(2 * np.pi * 5.0 * t_rpm)) / SAMPLE_RATE) + 0.25 * np.sin(4 * np.pi * np.cumsum(120.0 + 15.0 * np.sin(2 * np.pi * 5.0 * t_rpm)) / SAMPLE_RATE)).astype(np.float32)),
        ("rpm:stall_beep_1500hz", (0.25 * np.sin(2 * np.pi * 1500 * t_rpm) + 0.08 * np.sin(2 * np.pi * 3000 * t_rpm) + 0.01 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)),
        ("rpm:silence", np.zeros(CHUNK_SAMPLES, dtype=np.float32)),
    ]
    # Audyt 2026-12-16 (L1, L3, M7): przypadki brzegowe okien f0, granicy 1050 Hz i słabego tonu w szumie
    for f0_edge in (83.5, 85.6, 94.4, 96.9):
        motor = sum(a * np.sin(2 * np.pi * m * f0_edge * t_rpm) for a, m in [(0.35, 1), (0.22, 2), (0.15, 3), (0.10, 4), (0.05, 6)])
        rpm_cases.append((f"rpm:f0_edge_{f0_edge}", (motor + 0.01 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)))
    for f_tone in (1049.0, 1051.0):
        rpm_cases.append((f"rpm:stall_edge_{f_tone:.0f}hz", (0.25 * np.sin(2 * np.pi * f_tone * t_rpm) + 0.01 * rng_rpm.standard_normal(CHUNK_SAMPLES)).astype(np.float32)))
    for amp, tag in ((0.003, "m27db"), (0.0071, "m20db"), (0.02, "m11db")):
        rpm_cases.append((f"rpm:tone1500_{tag}_in_noise", (0.05 * rng_rpm.standard_normal(CHUNK_SAMPLES) + amp * np.sin(2 * np.pi * 1500 * t_rpm)).astype(np.float32)))

    rpm_all_passed = True
    with tempfile.TemporaryDirectory(prefix="acoustic_rpm_parity_") as tmp:
        build_dir = Path(tmp)
        compile_java_parity_runner(javac, build_dir)
        for idx, (r_name, sig) in enumerate(rpm_cases):
            sig_f32 = np.ascontiguousarray(sig, dtype=np.float32)
            py_res = analyze_frequency_peaks(sig_f32, sr=SAMPLE_RATE)

            in_raw = build_dir / f"rpm_in_{idx}.raw"
            out_txt = build_dir / f"rpm_out_{idx}.txt"
            sig_f32.tofile(str(in_raw))
            run_res = subprocess.run(
                [str(java), "-cp", str(build_dir), "com.acoustichddsentinel.dsp.ParityRunner", "rpm", str(in_raw), str(out_txt)],
                capture_output=True,
                text=True,
            )
            if run_res.returncode != 0:
                raise RuntimeError(f"Java RPM ParityRunner błąd ({r_name}): {run_res.stderr}")

            parts = out_txt.read_text(encoding="utf-8").strip().split("|")
            j_rot = (parts[0] == "1")
            j_rpm = None if parts[1] == "NONE" else parts[1]
            j_stall = (parts[4] == "1")
            j_stall_freq = float(parts[5])

            py_rot = bool(py_res["has_rotation"])
            py_rpm = py_res["detected_rpm"]
            py_stall = bool(py_res.get("has_stall_beep", False))
            py_stall_freq = float(py_res.get("stall_beep_freq_hz", 0.0))

            freq_ok = (not py_stall and not j_stall) or abs(py_stall_freq - j_stall_freq) <= 6.0
            j_f0 = float(parts[3])
            py_f0 = float(py_res["rpm_details"]["f0_found"]) if py_res.get("rpm_details") else 0.0
            f0_ok = (not py_rot and not j_rot) or abs(py_f0 - j_f0) <= 0.05
            ok = (py_rot == j_rot) and (py_rpm == j_rpm) and (py_stall == j_stall) and freq_ok and f0_ok
            if not ok:
                rpm_all_passed = False
            print(f"{r_name:<30} PY(rot={py_rot}, rpm={py_rpm}, f0={py_f0:.2f}, stall={py_stall}@{py_stall_freq:.1f}) vs JAVA(rot={j_rot}, rpm={j_rpm}, f0={j_f0:.2f}, stall={j_stall}@{j_stall_freq:.1f}) -> {'PASS' if ok else 'FAIL'}")

    if not rpm_all_passed:
        print("\n[FAIL] Wykryto rozbieżność RpmHarmonicsAnalyzer Python vs Java!")
        return False

    print("\n[OK] Pełna parzystość RpmHarmonicsAnalyzer Python <-> Java 17 potwierdzona!")
    print("=" * 88)

    return verify_guard_parity(javac, java, test_cases)


def _gauss_noise(fc: Optional[float], seed: int, rms: float = 0.05) -> np.ndarray:
    import scipy.signal as ss
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(CHUNK_SAMPLES + 4096)
    y = w[4096:] if fc is None else ss.lfilter([1.0], [1.0, -float(np.exp(-2.0 * np.pi * fc / SAMPLE_RATE))], w)[4096:]
    return (rms * y / np.std(y)).astype(np.float32)


def verify_guard_parity(javac: Path, java: Path, wav_cases: List[Tuple[str, np.ndarray]]) -> bool:
    """Parytet DSPAdversarialGuard <-> DspPhysicalGuard (audyt 2026-12-16: L2 pasma, M8 crest/wentylator, M10 windage)."""
    import scipy.stats
    from ml.dsp_adversarial_guard import DSPAdversarialGuard

    print("\n" + "=" * 88)
    print("TEST PARZYSTOŚCI STRAŻNIKA DSP: PYTHON (DSPAdversarialGuard) vs ANDROID (DspPhysicalGuard)")
    print("=" * 88)
    t = np.arange(CHUNK_SAMPLES) / float(SAMPLE_RATE)
    cases: List[Tuple[str, np.ndarray]] = [(f"guard:{n}", y) for n, y in wav_cases if n.startswith("wav:")]
    cases.append(("guard:white_noise", _gauss_noise(None, 1)))
    for seed in range(3):
        cases.append((f"guard:fan_gauss_fc150_s{seed}", _gauss_noise(150.0, 2000 + seed)))
        cases.append((f"guard:fan_gauss_fc100_s{seed}", _gauss_noise(100.0, 1000 + seed)))
    k = np.arange(int(0.012 * SAMPLE_RATE))
    click = np.exp(-k / (0.003 * SAMPLE_RATE)) * np.sin(2.0 * np.pi * 3000.0 * k / SAMPLE_RATE)
    clicks = _gauss_noise(300.0, 7).astype(np.float64)
    for pos in range(2000, CHUNK_SAMPLES - len(click), int(0.21 * SAMPLE_RATE)):
        clicks[pos:pos + len(click)] += 0.30 * click
    cases.append(("guard:click_train_on_noise", clicks.astype(np.float32)))
    for dev, tag in ((0.0, "steady"), (8.0, "vibrato8hz")):
        ph = 2.0 * np.pi * np.cumsum(166.7 + dev * np.sin(2.0 * np.pi * 0.5 * t)) / SAMPLE_RATE
        y = sum(a * np.sin(m * ph) for a, m in [(0.20, 1), (0.12, 2), (0.09, 3), (0.06, 4), (0.04, 5)])
        cases.append((f"guard:windage_{tag}", (y + 0.01 * np.random.default_rng(0).standard_normal(CHUNK_SAMPLES)).astype(np.float32)))
    bw = SAMPLE_RATE / 2048.0
    # Ton dokładnie w binie 28 (301.5 Hz): granica pasma 50-300 Hz. Szum 0.002 usuwa zdegenerowane porównania
    # listków bocznych okna Hanna na poziomie szumu numerycznego float32 (Java) vs float64 (numpy).
    cases.append(("guard:tone_bin28_301hz", (0.1 * np.sin(2 * np.pi * 28 * bw * t) + _gauss_noise(None, 9, 0.002)).astype(np.float32)))
    cases.append(("guard:hum90_plus_pink", (0.1 * np.sin(2 * np.pi * 90.0 * t) + _gauss_noise(150.0, 5, 0.03)).astype(np.float32)))

    guard = DSPAdversarialGuard()
    p_click = np.array([0.05, 0.80, 0.10, 0.05], dtype=np.float32)
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="acoustic_guard_parity_") as tmp:
        build_dir = Path(tmp)
        compile_java_parity_runner(javac, build_dir)
        for idx, (name, sig) in enumerate(cases):
            sig_f32 = np.ascontiguousarray(sig, dtype=np.float32)
            in_raw = build_dir / f"g_in_{idx}.raw"
            out_txt = build_dir / f"g_out_{idx}.txt"
            sig_f32.tofile(str(in_raw))
            run_res = subprocess.run(
                [str(java), "-cp", str(build_dir), "com.acoustichddsentinel.dsp.ParityRunner", "guard", str(in_raw), str(out_txt)],
                capture_output=True, text=True,
            )
            if run_res.returncode != 0:
                raise RuntimeError(f"Java guard ParityRunner błąd ({name}): {run_res.stderr}")
            parts = out_txt.read_text(encoding="utf-8").strip().split("|")
            j_vals = [float(x) for x in parts[:7]]
            j_tr, j_fan, j_veto, j_ent = int(parts[7]), parts[8] == "1", parts[9] == "1", parts[10] == "1"

            chunk, rms = DSPAdversarialGuard._sanitize_zero_mean(sig_f32)
            if rms < 0.002:
                continue
            tensor = encode_audio_chunk(sig_f32, sr=SAMPLE_RATE, tensor_format="pytorch")
            b = DSPAdversarialGuard._compute_spectral_bands(chunk)
            py_vals = [b["low_freq_ratio"], b["low_mid_ratio"], b["high_freq_fraction"], b["mid_high_ratio"],
                       b["flatness_high"], b["spectral_slope"], float(np.max(np.abs(chunk)) / rms)]
            py_tr = DSPAdversarialGuard._count_transient_peaks(chunk)
            py_fan = guard.is_aerodynamic_fan(tensor, waveform=chunk)[0]
            new_p, _, _ = guard.protect_and_sanitize_predictions(p_click, tensor, waveform=sig_f32)
            py_veto = bool(new_p[1] < 0.05)
            py_ent = guard.is_enterprise_spindle_windage(tensor, waveform=chunk)[0]

            num_diff = max(abs(a - c) for a, c in zip(py_vals, j_vals))
            ok = num_diff <= 2e-3 and py_tr == j_tr and py_fan == j_fan and py_veto == j_veto and py_ent == j_ent
            all_ok &= ok
            print(f"{name:<46} max|d|={num_diff:.1e} tr={py_tr}/{j_tr} fan={py_fan}/{j_fan} "
                  f"vetoClick={py_veto}/{j_veto} windage={py_ent}/{j_ent} -> {'PASS' if ok else 'FAIL'}")

    if not all_ok:
        print("\n[FAIL] Wykryto rozbieżność strażnika DSP Python vs Java!")
        return False
    print("\n[OK] Parytet strażnika DSP (pasma, crest, wentylator, weto clicking, windage) Python <-> Java 17 potwierdzony!")
    print("=" * 88)
    return True


if __name__ == "__main__":
    ok = verify_dsp_parity()
    sys.exit(0 if ok else 1)
