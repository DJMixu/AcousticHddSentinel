"""
Regresja zachowania modelu (raport, NIE test z asercjami): decyzja okna jak w aplikacji
(ml/app_parity.diagnose_chunk_app_parity) z prawdziwym modelem INT8 z assetów Androida.

Przeniesione z tests/test_computer_sound_rejection.py (TODO: nie używać expectedFailure do zachowania
modelu). Wynik zależy od wag modelu, więc skrypt drukuje SHA256 ładowanego assetu i PASS/FAIL per
przypadek, a kod wyjścia jest 0 niezależnie od wyników (porównuj raporty między wersjami modelu).
Kod wyjścia 1 tylko przy braku modelu lub błędzie wykonania.

To NIE jest dowód skuteczności ani odporności produktu: TOSHIBA_HDWR480_7200rpm_healthy_spinup,
"Aesonlabs Data Recovery_Clicking Hard Drive" i "Seized Spindle" są w zbiorze train
(dataset_encoded/split_manifest.json), a wentylator i sygnały syntetyczne to pojedyncze okna.

Uruchomienie: python tests/regression_model_behavior.py
"""

import hashlib
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "bin" / "python"
if _VENV_PYTHON.exists() and Path(sys.executable).resolve() != _VENV_PYTHON.resolve():
    try:
        import numpy  # noqa: F401
    except ImportError:
        import subprocess
        sys.exit(subprocess.call([str(_VENV_PYTHON)] + sys.argv))

import numpy as np
import librosa
import scipy.signal as signal

PROJECT_ROOT = _PROJECT_ROOT
DATA_ROOT = Path(os.environ.get("HDD_DATA_ROOT", str(PROJECT_ROOT)))
sys.path.insert(0, str(PROJECT_ROOT))
from ml.app_parity import diagnose_chunk_app_parity, onnx_predictor
from ml.hdd_audio_encoder import TARGET_SR

# Model faktycznie ładowany przez aplikację (LegacyCnnDetector.java:92 — najpierw INT8).
APP_MODEL_INT8 = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets" / "best_hdd_cnn_model_int8.onnx"
SR = TARGET_SR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(rel: str, start_s: float = None):
    p = DATA_ROOT / rel
    if not p.exists():
        return None
    y, _ = librosa.load(str(p), sr=SR)
    if start_s is None:  # środek nagrania
        mid = len(y) // 2
        return y[mid: mid + SR * 3]
    a = int(start_s * SR)
    return y[a: a + SR * 3]


def _gpu_fan():
    rng = np.random.RandomState(42)
    n = int(3.0 * SR)
    t = np.linspace(0, 3.0, n, endpoint=False)
    sos = signal.butter(4, [300 / (SR / 2), 3500 / (SR / 2)], btype="bandpass", output="sos")
    return (signal.sosfilt(sos, rng.randn(n)) * 0.12 + 0.04 * np.sin(2 * np.pi * 230.0 * t)).astype(np.float32)


def _hdd_5400_45db():
    rng = np.random.RandomState(42)
    n = int(3.0 * SR)
    t = np.linspace(0, 3.0, n, endpoint=False)
    f0 = 90.0
    y = 0.015 * np.sin(2 * np.pi * f0 * t) + 0.009 * np.sin(2 * np.pi * 2 * f0 * t)
    y += 0.005 * np.sin(2 * np.pi * 3 * f0 * t) + 0.001 * rng.randn(n)
    return y.astype(np.float32)


# (nazwa, źródło okna, oczekiwanie: fault, klasa dominująca lub None, rpm lub None, uwaga o splicie)
CASES = [
    ("Toshiba N300 7200 RPM zdrowy (14-17 s)",
     lambda: _load("data/raw/verified_real/TOSHIBA_HDWR480_7200rpm_healthy_spinup.wav", 14.0),
     False, "normal", "7200_rpm", "train"),
    ("Prawdziwy wentylator PC (środek)",
     lambda: _load("data/raw/computer_ambient/Sounds_made_by_a_fan.wav"),
     False, None, None, "ambient"),
    ("Symulowany wentylator GPU/CPU", _gpu_fan, False, None, None, "syntetyk"),
    ("Cichy dysk 5400 RPM ~45 dB", _hdd_5400_45db, False, "normal", "5400_rpm", "syntetyk"),
    ("Aesonlabs clicking (0-3 s)",
     lambda: _load("data/raw/aesonlabs/Aesonlabs Data Recovery_Clicking Hard Drive.wav", 0.0),
     True, "clicking", None, "train"),
    ("Seized Spindle stall beep (1-4 s)",
     lambda: _load("data/raw/additional/Seized Spindle.mp3", 1.0),
     True, "beeping", None, "train"),
]


def main() -> int:
    if not APP_MODEL_INT8.exists():
        print(f"BŁĄD: brak modelu aplikacji {APP_MODEL_INT8}")
        return 1
    print(f"Model: {APP_MODEL_INT8.relative_to(PROJECT_ROOT)}")
    print(f"SHA256: {_sha256(APP_MODEL_INT8)}")
    print("Raport regresji (nie dowód): pliki oznaczone 'train' były w zbiorze treningowym.\n")
    predict = onnx_predictor(str(APP_MODEL_INT8))
    n_pass = n_fail = n_skip = 0
    for name, make, exp_fault, exp_cls, exp_rpm, split in CASES:
        y = make()
        if y is None:
            print(f"SKIP  {name}: brak pliku")
            n_skip += 1
            continue
        r = diagnose_chunk_app_parity(y, predict)
        problems = []
        if r["is_fault_window"] != exp_fault:
            problems.append(f"fault={r['is_fault_window']} (oczekiwano {exp_fault})")
        if exp_cls is not None and r["dominant_class"] != exp_cls:
            problems.append(f"klasa={r['dominant_class']} (oczekiwano {exp_cls})")
        if exp_rpm is not None and r["rpm_detected"] != exp_rpm:
            problems.append(f"rpm={r['rpm_detected']} (oczekiwano {exp_rpm})")
        status = "PASS" if not problems else "FAIL"
        n_pass += not problems
        n_fail += bool(problems)
        raw = ", ".join(f"{k}={v:.3f}" for k, v in r["raw_probabilities"].items())
        print(f"{status}  {name} [{split}]: P(fault)={r['fault_probability']:.3f} klasa={r['dominant_class']} "
              f"rpm={r['rpm_detected']} raw=[{raw}] guard='{r['guard_reason']}'")
        if problems:
            print(f"      -> {'; '.join(problems)}")
    print(f"\nPodsumowanie: PASS {n_pass}, FAIL {n_fail}, SKIP {n_skip} (raport; kod wyjścia 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
