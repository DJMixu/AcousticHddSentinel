"""
Generator i organizator zbioru danych audio dla Acoustic HDD Sentinel.
Single Source of Truth: ADR-001, fizyka akustyczna HDD & AGENTS.md

Główne zadania:
1. Pobiera autentyczne nagrania uszkodzeń z bazy data/raw/ (Northwind, Aesonlabs, Additional, Verified Real).
2. Nie podbija cichych plików: bramka ciszy (RMS < 0.002) działa na surowym sygnale, przed wzmocnieniem,
   tak jak w aplikacji Android (decyzja 2026-12-16). Ciche nagrania (np. WD5000AAKS, wd_laptop_clicking) tracą okna.
3. Wzbogaca klasę 'normal' o:
   - Autentyczne nagrania zdrowych dysków (Toshiba N300 7200 RPM, Seagate 7200 RPM)
   - Autentyczne nagrania szumu wentylatorów PC i tła komputera (~40-45 dB SPL)
   - Fizycznie symulowane dyski 5400 RPM (fundamentalna 90 Hz + harmoniczne)
   - Fizycznie symulowane dyski 7200 RPM (fundamentalna 120 Hz + harmoniczne)
   - Fizycznie symulowane wentylatory obudowy PC i chłodzenia CPU/GPU
4. Zapisuje zbiór do katalogu dataset_categorized/{clicking, beeping, scratching, normal}.
"""

import os
import re
import sys
import json
import hashlib
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import scipy.signal as signal
import soundfile as sf
import librosa
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

TARGET_SR = 22050
VALID_CLASSES = ("clicking", "beeping", "scratching", "normal")
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
CATEGORIZED_DIR = PROJECT_ROOT / "dataset_categorized"


def compute_envelope_signature(y: np.ndarray, sr: int = TARGET_SR, frame_ms: float = 20.0) -> np.ndarray:
    """Oblicza wektor znormalizowanej obwiedni RMS (okna 20 ms) do detekcji near-duplikatów między formatami."""
    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    n_frames = len(y_arr) // frame_len
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    trimmed = y_arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    env = np.sqrt(np.mean(trimmed ** 2, axis=1)).astype(np.float64)
    env = env - np.mean(env)
    norm = float(np.linalg.norm(env))
    if norm > 1e-12:
        env = env / norm
    return env.astype(np.float32)


def is_envelope_near_duplicate(
    sig: np.ndarray,
    seen_signatures: List[Tuple[str, np.ndarray]],
    max_len_diff_frames: int = 50,
    max_lag_frames: int = 15,
    corr_threshold: float = 0.90,
) -> Optional[str]:
    """Sprawdza, czy obwiednia jest silnie skorelowana (corr >= 0.90 przy lag <= 0.3s) z już przyjętym nagraniem."""
    if sig.size < 25:
        return None
    for ref_name, ref_sig in seen_signatures:
        if abs(int(sig.size) - int(ref_sig.size)) > max_len_diff_frames:
            continue
        min_len = min(int(sig.size), int(ref_sig.size))
        if min_len < 25:
            continue
        best_corr = -1.0
        for lag in range(-max_lag_frames, max_lag_frames + 1):
            if lag >= 0:
                a = sig[lag:]
                b = ref_sig
            else:
                a = sig
                b = ref_sig[-lag:]
            ov = min(int(a.size), int(b.size))
            if ov < int(0.75 * min_len):
                continue
            a_ov = a[:ov].astype(np.float64)
            b_ov = b[:ov].astype(np.float64)
            denom = float(np.linalg.norm(a_ov) * np.linalg.norm(b_ov))
            if denom > 1e-12:
                corr = float(np.dot(a_ov, b_ov) / denom)
                if corr > best_corr:
                    best_corr = corr
        if best_corr >= corr_threshold:
            return f"{ref_name} (corr={best_corr:.3f})"
    return None


# Fragmenty z mową do wycięcia przed zapisem (s, oś czasu pliku źródłowego po wczytaniu w TARGET_SR).
# Klucz: nazwa pliku źródłowego bez rozszerzenia. Źródło: audyt 2026-12-18 (Silero VAD ± 0,5 s), każdy
# fragment odsłuchany przez użytkownika i potwierdzony jako mowa. Fałszywe alarmy Silero (dźwięk dysku)
# nie są tu wpisane: fujitsu_60gb_sweeping, wd_500gb_bad_bearings, seagate_momentus_nasty_drilling.
SPEECH_CUTS: Dict[str, List[Tuple[float, float]]] = {
    "WD_bad_heads_click_of_death": [(1.45, 2.87), (41.04, 42.58)],
    "Hard disk grinding scratching sound": [(0.0, 3.67)],
    "The Screeching Hard Drive of Death": [(0.0, 4.98)],
    "Unhealthiest laptop sound ever - hard disk crash caught on tape": [(26.41, 29.62)],
}


def apply_segment_cuts(
    y: np.ndarray,
    cuts: List[Tuple[float, float]],
    sr: int = TARGET_SR,
    crossfade_ms: float = 15.0,
) -> np.ndarray:
    """
    Usuwa przedziały [start, end) w sekundach i skleja resztę. Przedziały poza sygnałem są przycinane.

    Każde sklejenie (miejsce, gdzie przed i za wyciętym fragmentem zostaje sygnał) dostaje crossfade
    equal-power (cos/sin) o długości ``crossfade_ms`` (domyślnie 15 ms, 0 = twarde sklejenie): twarde
    cięcie daje skok próbki podobny do kliknięcia, a klikanie jest klasą awarii. Fade jest skracany do
    długości krótszego z łączonych kawałków. Długość wyniku = suma zachowanych próbek - suma długości
    fade'ów. Cięcie na początku lub końcu sygnału nie tworzy sklejenia. Typ danych jest zachowany.
    """
    keep = np.ones(len(y), dtype=bool)
    for start, end in cuts:
        a, b = max(0, int(round(start * sr))), min(len(y), int(round(end * sr)))
        if b > a:
            keep[a:b] = False
    if keep.all():
        return y.copy()
    # Ciągłe zachowane kawałki: granice przejść keep False<->True.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(np.int8), [0]))))
    segments = [y[s:e] for s, e in zip(edges[0::2], edges[1::2])]
    fade_n = max(0, int(round(crossfade_ms * sr / 1000.0)))
    if not segments:
        return y[:0].copy()
    out = segments[0].astype(np.float64)
    for seg in segments[1:]:
        seg64 = seg.astype(np.float64)
        n = min(fade_n, len(out), len(seg64))
        if n > 0:
            t = (np.arange(n, dtype=np.float64) + 0.5) / n
            mixed = out[-n:] * np.cos(0.5 * np.pi * t) + seg64[:n] * np.sin(0.5 * np.pi * t)
            out = np.concatenate((out[:-n], mixed, seg64[n:]))
        else:
            out = np.concatenate((out, seg64))
    return out.astype(y.dtype, copy=False)


DUP_SR = 8000
_DUP_SOS = signal.butter(4, [150.0, 3500.0], btype="bandpass", fs=DUP_SR, output="sos")


def load_for_duplicate_scan(path: Path) -> np.ndarray:
    """Przebieg 8 kHz po filtrze 150–3500 Hz (usuwa DC i buczenie sieci) do detekcji wycinków."""
    y, _ = librosa.load(str(path), sr=DUP_SR, mono=True)
    return signal.sosfiltfilt(_DUP_SOS, y).astype(np.float32)


def max_shifted_correlation(a: np.ndarray, b: np.ndarray, sr: int = DUP_SR) -> Tuple[float, float]:
    """
    Audyt M6: krótszy przebieg przesuwany wzdłuż dłuższego, bez bramki długości.
    Zwraca (max |znormalizowana korelacja|, przesunięcie w s). Wycinek tego samego nagrania daje
    0.6–1.0 także po rekompresji; niezależne nagrania leżą poniżej ~0.45 (99.9 percentyl par: 0.25).
    """
    if a.size > b.size:
        a, b = b, a
    m = int(a.size)
    if m < sr:  # poniżej 1 s korelacja jest niewiarygodna
        return 0.0, 0.0
    c = signal.fftconvolve(b, a[::-1], mode="valid")
    cs2 = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
    norm_b = np.sqrt(np.maximum(cs2[m:] - cs2[:-m], 1e-12))
    r = np.abs(c) / (norm_b * float(np.linalg.norm(a)) + 1e-12)
    k = int(np.argmax(r))
    return float(r[k]), k / sr


def is_waveform_copy(a: Path, b: Path, threshold: float = 0.5) -> bool:
    """Ten sam przebieg (próg jak w scripts/check_near_duplicates.py); poniżej 1 s korelacja nie rozstrzyga -> True."""
    ya, yb = load_for_duplicate_scan(a), load_for_duplicate_scan(b)
    if min(ya.size, yb.size) < DUP_SR:
        return True
    return max_shifted_correlation(ya, yb)[0] >= threshold


def generate_healthy_hdd_sound(duration_sec: float = 14.0, rpm: int = 7200, sr: int = TARGET_SR, add_seeks: bool = True) -> np.ndarray:
    """
    Syntetyzuje fizycznie realistyczny dźwięk prawidłowo działającego dysku twardego HDD:
    - Buczenie obrotowe silnika wrzeciona (fundamentalna f0 = RPM / 60 + harmoniczne)
    - Szum aerodynamiczny powietrza i łożysk hydrodynamicznych (filtrowany szum)
    - Subtelne operacje pozycjonowania głowic (delikatne seek thuds)
    """
    num_samples = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    f_base = (rpm * np.random.uniform(0.995, 1.005)) / 60.0
    flutter = 1.0 + 0.001 * np.sin(2 * np.pi * 0.25 * t)
    phase = 2 * np.pi * f_base * np.cumsum(flutter) / sr
    rand_phi = np.random.uniform(0, 2 * np.pi, size=6)

    # Harmoniczne obrotowe i biegunowe silnika
    motor_sound = 0.40 * np.sin(phase + rand_phi[0])
    motor_sound += 0.25 * np.sin(2 * phase + rand_phi[1])
    motor_sound += 0.15 * np.sin(3 * phase + rand_phi[2])
    motor_sound += 0.10 * np.sin(4 * phase + rand_phi[3])
    motor_sound += 0.06 * np.sin(6 * phase + rand_phi[4])
    motor_sound += 0.04 * np.sin(12 * phase + rand_phi[5])

    # Szum hydrodynamiczny łożysk FDB i oporu powietrza
    white_noise = np.random.randn(num_samples)
    upper_cutoff = 4500 if rpm <= 5400 else np.random.uniform(5500, 8000)
    sos_air = signal.butter(3, [100 / (sr / 2), upper_cutoff / (sr / 2)], btype="bandpass", output="sos")
    air_noise = signal.sosfilt(sos_air, white_noise) * (0.28 if rpm <= 5400 else 0.38)

    # Szum podłogowy mikrofonu (~45 dB SPL)
    ambient_noise = np.random.randn(num_samples) * 0.03
    sos_low = signal.butter(2, 600 / (sr / 2), btype="lowpass", output="sos")
    ambient_noise = signal.sosfilt(sos_low, ambient_noise)

    combined = motor_sound + air_noise + ambient_noise

    if add_seeks:
        num_seeks = np.random.randint(2, 6)
        seek_positions = np.random.uniform(1.0, duration_sec - 1.0, size=num_seeks)
        sos_seek = signal.butter(2, [200.0 / (sr / 2), 3000.0 / (sr / 2)], btype="bandpass", output="sos")
        for s_pos in seek_positions:
            idx = int(s_pos * sr)
            seek_dur = np.random.uniform(0.015, 0.025)
            seek_len = max(1, int(sr * seek_dur))
            if idx + seek_len < num_samples:
                rise_samples = min(seek_len, max(1, int(round(sr * 0.0015))))
                t_seek = np.arange(seek_len, dtype=np.float64) / sr
                seek_impulse = signal.sosfilt(sos_seek, np.random.randn(seek_len))
                seek_impulse[:rise_samples] *= np.linspace(0.0, 1.0, rise_samples)
                if rise_samples < seek_len:
                    seek_impulse[rise_samples:] *= np.exp(-(t_seek[rise_samples:] - t_seek[rise_samples]) / 0.005)
                seek_peak = float(np.max(np.abs(seek_impulse)))
                if seek_peak > 1e-9:
                    seek_impulse = (seek_impulse / seek_peak) * 0.25
                    combined[idx:idx + seek_len] += seek_impulse

    peak = np.max(np.abs(combined))
    if peak > 1e-6:
        combined = (combined / peak) * 0.45

    return combined.astype(np.float32)


def generate_computer_fan_and_ambient(duration_sec: float = 14.0, fan_rpm: int = 1200, sr: int = TARGET_SR) -> np.ndarray:
    """
    Syntetyzuje fizycznie dokładny szum chłodzenia komputera (wentylatory obudowy, chłodzenie CPU/GPU, szum powietrza).
    - Brak ostrych wąskich pików rotacyjnych HDD (90 Hz / 120 Hz)
    - Szum wirowy (vortex shedding) i częstotliwość łopatek (Blade Pass Frequency = RPM/60 * blades)
    - Typowy szum komputera o głośności ~40-45 dB SPL
    """
    num_samples = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    num_blades = np.random.choice([7, 9, 11])
    bpf = (fan_rpm / 60.0) * num_blades

    white = np.random.randn(num_samples)
    # Szum aerodynamiczny powietrza przepływającego przez żebra radiatora / grill obudowy
    sos_fan = signal.butter(3, [120 / (sr / 2), 3500 / (sr / 2)], btype="bandpass", output="sos")
    fan_noise = signal.sosfilt(sos_fan, white) * 0.40

    # Ton łopatek (BPF) z lekkim szumem turbulencji
    bpf_tone = 0.08 * np.sin(2 * np.pi * bpf * t)
    bpf_tone += 0.04 * np.sin(2 * np.pi * 2 * bpf * t)

    # Tło elektryczne zasilacza (przydźwięk sieciowy 50 Hz / 100 Hz o małej amplitudzie)
    hum_50hz = 0.02 * np.sin(2 * np.pi * 50.0 * t) + 0.01 * np.sin(2 * np.pi * 100.0 * t)

    combined = fan_noise + bpf_tone + hum_50hz
    peak = np.max(np.abs(combined))
    if peak > 1e-6:
        combined = (combined / peak) * 0.35

    return combined.astype(np.float32)


def extract_source_id(filepath: Path) -> Optional[str]:
    """Wyodrębnia kanoniczne ID źródła (np. freesound_114172) w celu deduplikacji kopii między katalogami."""
    match = re.search(r"freesound_(\d+)", filepath.name, re.IGNORECASE)
    if match:
        return f"freesound:{match.group(1)}"
    return None


def compute_pcm_md5(y: np.ndarray) -> str:
    """Oblicza skrót MD5 kanonicznej fali PCM 16-bit mono przy TARGET_SR."""
    y_arr = np.asarray(y, dtype=np.float32)
    pcm16 = np.clip(np.round(y_arr * 32767.0), -32768, 32767).astype(np.int16)
    return hashlib.md5(pcm16.tobytes()).hexdigest()


# Reguły etykiet po nazwie pliku (audyt H2). Słowa kluczowe dopasowują się jako podciąg nazwy
# (nazwy bywają sklejone: "acs_badhead", "slowspindlemotor"), z wyjątkiem WHOLE_TOKEN_KEYS,
# które muszą być osobnym tokenem: podciąg "ring" trafiał w "bea-ring-s".
# Nagrania z niejednoznaczną nazwą (bearings, headcrash) mają etykietę w specific_overrides.
_NAME_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("normal", ("healthy", "spin_normal")),
    ("scratching", ("surface", "scratch", "ring", "grinding", "drilling", "screech", "bad_media",
                    "bad_sectors", "skreechy", "rattle")),
    ("beeping", ("stiction", "spindle", "lock", "siren", "melody", "buzz", "beep", "nospin")),
    ("clicking", ("click", "head", "knock", "clunk", "sweep", "preamp", "dying", "death", "failing",
                  "broken", "failure", "defeito", "batendo")),
    ("normal", ("spinup", "spin_up", "idle", "read", "write", "defrag", "access", "hum", "spinning",
                "spindown")),
]
WHOLE_TOKEN_KEYS = frozenset({"ring"})


def classify_by_filename(fname: str) -> Optional[str]:
    """Klasa z nazwy pliku albo None (plik zostaje wtedy pominięty)."""
    nl = fname.lower()
    tokens = set(re.split(r"[^\w]+", Path(nl).stem))
    for cls, keys in _NAME_RULES:
        for k in keys:
            if (k in tokens) if k in WHOLE_TOKEN_KEYS else (k in nl):
                return cls
    return None


def load_independent_metadata(meta_path: Path) -> Dict[str, str]:
    """
    Mapa plik -> category_hint z independent_web_hdd/metadata.json.
    Błąd parsowania i category_hint spoza VALID_CLASSES (audyt L17) są fatalne. Brak pliku = pusta mapa,
    category_hint = null oznacza brak podpowiedzi.
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        return {}
    try:
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Nie można sparsować {meta_path}: {e}") from e
    if not isinstance(raw_meta, dict):
        raise RuntimeError(f"{meta_path}: oczekiwano obiektu JSON, otrzymano {type(raw_meta).__name__}")
    out: Dict[str, str] = {}
    for key, v in raw_meta.items():
        if not isinstance(v, dict):
            raise RuntimeError(f"{meta_path}: wpis {key!r} nie jest obiektem")
        target_file = v.get("file")
        hint = v.get("category_hint")
        if hint is None:
            continue
        if hint not in VALID_CLASSES:
            raise ValueError(f"{meta_path}: nieznany category_hint {hint!r} dla {target_file or key!r} "
                             f"(dozwolone: {', '.join(VALID_CLASSES)})")
        if target_file:
            out[target_file] = hint
    return out


def load_speech_rejected_ids(vad_path: Path, max_speech_pct: float = 5.0) -> Set[str]:
    """
    Kanoniczne ID źródeł ("freesound:<id>") z mową ludzką (speech_pct > max_speech_pct).
    Błąd parsowania speech_vad_results.json jest fatalny (audyt L17). Brak pliku = pusty zbiór.
    """
    vad_path = Path(vad_path)
    if not vad_path.exists():
        return set()
    try:
        vad_meta = json.loads(vad_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Nie można sparsować {vad_path}: {e}") from e
    if not isinstance(vad_meta, dict):
        raise RuntimeError(f"{vad_path}: oczekiwano obiektu JSON, otrzymano {type(vad_meta).__name__}")
    rejected: Set[str] = set()
    for key, item in vad_meta.items():
        if not isinstance(item, dict):
            raise RuntimeError(f"{vad_path}: wpis {key!r} nie jest obiektem")
        try:
            pct = float(item.get("speech_pct", 0.0))
        except (TypeError, ValueError) as e:
            raise RuntimeError(f"{vad_path}: niepoprawne speech_pct we wpisie {key!r}") from e
        if pct <= max_speech_pct:
            continue
        sid = extract_source_id(Path(str(item.get("file", ""))))
        if sid is None and str(key).isdigit():
            sid = f"freesound:{key}"
        if sid is None:
            raise RuntimeError(f"{vad_path}: nie można ustalić ID źródła wpisu {key!r}")
        rejected.add(sid)
    return rejected


def categorize_real_files(
    output_dir: Path = CATEGORIZED_DIR,
    raw_dir: Path = DATA_RAW_DIR,
    include_study_holdout: bool = False,
    include_ambient_holdout: bool = False,
) -> Dict[str, object]:
    """
    Kopiuje i kategoryzuje nagrania uszkodzeń oraz autentyczne pliki zdrowych dysków.
    Zapewnia pełną deduplikację po MD5 fali PCM oraz ID źródła (Freesound ID)
    oraz izoluje zbiory holdout (tests/recordings_4min_study oraz computer_ambient).

    ID źródeł odrzuconych (mowa wg VAD, known_ood_non_acoustic) są blokowane we wszystkich katalogach,
    także w kopiach o zmienionej nazwie (np. harvested_archive/freesound_<id>_*).

    Zwraca {"counts": {klasa: liczba}, "errors": [opis]}. Błędy wczytania pojedynczych plików są liczone,
    a nie przemilczane (audyt L17); wywołujący decyduje o kodzie wyjścia.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    raw_northwind_dir = raw_dir / "northwind"
    raw_additional_dir = raw_dir / "additional"
    raw_aeson_dir = raw_dir / "aesonlabs"
    raw_verified_dir = raw_dir / "verified_real"
    raw_freesound_dir = raw_dir / "freesound_hdd"
    raw_independent_dir = raw_dir / "independent_web_hdd"
    raw_archive_dir = raw_dir / "archive_hdd"
    raw_harvested_archive_dir = raw_dir / "harvested_archive"
    raw_ambient_dir = raw_dir / "computer_ambient"
    raw_outliers_dir = raw_dir / "outliers_oe"
    # Nagrania z telefonu z etykietą użytkownika (scripts/import_phone_sessions.py); klasa = katalog.
    # Holdout z telefonu leży poza raw_dir (data/holdout_phone) i nigdy tu nie trafia.
    raw_phone_dir = raw_dir / "phone_sessions"

    errors: List[str] = []

    # Metadane wczytywane PRZED kasowaniem output_dir (M3): błąd parsowania / zły category_hint
    # przerywa działanie bez niszczenia istniejącego dataset_categorized.
    # 1. Metadane independent_web_hdd
    indep_metadata = load_independent_metadata(raw_independent_dir / "metadata.json")
    # 2. Wyniki VAD mowy dla freesound_hdd (odrzucenie ID ze speech_pct > 5.0%)
    speech_rejected_ids = load_speech_rejected_ids(raw_freesound_dir / "speech_vad_results.json")

    from hdd_audio_encoder import assert_safe_output_dir
    assert_safe_output_dir(output_dir, raw_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for c in ["clicking", "beeping", "scratching", "normal"]:
        (output_dir / c).mkdir(parents=True, exist_ok=True)

    if speech_rejected_ids:
        print(f"Odrzucono {len(speech_rejected_ids)} ID źródeł z mową ludzką (speech_pct > 5.0%).")

    candidate_files = []
    # 1. Northwind
    if raw_northwind_dir.exists():
        candidate_files.extend(sorted(raw_northwind_dir.glob("*.mp3")))
    # 2. Aesonlabs
    if raw_aeson_dir.exists():
        candidate_files.extend(sorted(raw_aeson_dir.glob("Aesonlabs*.wav")))
    # 3. Dodatkowe nagrania laboratoryjne
    if raw_additional_dir.exists():
        candidate_files.extend(sorted(raw_additional_dir.glob("*.mp3")))
    # 4. Zweryfikowane nagrania rzeczywiste
    if raw_verified_dir.exists():
        for vf in sorted(raw_verified_dir.glob("*.*")):
            if vf.suffix.lower() in [".wav", ".ogg", ".mp3"]:
                candidate_files.append(vf)
    # 5. Zewnętrzne nagrania Freesound HDD (z odrzuceniem mowy ludzkiej)
    if raw_freesound_dir.exists():
        for ff in sorted(raw_freesound_dir.glob("*.*")):
            if ff.suffix.lower() in [".wav", ".ogg", ".mp3"]:
                candidate_files.append(ff)
    # 6. Zewnętrzne nagrania Independent Web HDD
    if raw_independent_dir.exists():
        for iwf in sorted(raw_independent_dir.glob("*.*")):
            if iwf.suffix.lower() in [".wav", ".ogg", ".mp3"]:
                candidate_files.append(iwf)
    # 7. Nagrania laboratoryjne ACS Data Recovery (Archive.org)
    if raw_archive_dir.exists():
        archive_files = sorted(raw_archive_dir.glob("*.wav"))
        m4a_stems = {f.stem.replace("_m4a", "") for f in archive_files if "_m4a" in f.name}
        for af in archive_files:
            # Pomijamy duplikaty _mp3 jeśli istnieje wersja _m4a o wyższej wierności
            if "_mp3" in af.name and af.stem.replace("_mp3", "") in m4a_stems:
                continue
            candidate_files.append(af)
    # 8. Nowe autentyczne nagrania archiwalne i laboratoryjne uszkodzeń
    if raw_harvested_archive_dir.exists():
        candidate_files.extend(sorted(raw_harvested_archive_dir.glob("*.wav")))
    # 9. Nagrania z telefonu (etykieta użytkownika w nazwie katalogu)
    phone_classes: Dict[Path, str] = {}
    if raw_phone_dir.exists():
        for cls_dir in sorted(d for d in raw_phone_dir.iterdir() if d.is_dir()):
            if cls_dir.name not in ("clicking", "beeping", "scratching", "normal"):
                errors.append(f"{cls_dir}: nieznana klasa katalogu nagrań z telefonu")
                continue
            for pf in sorted(cls_dir.glob("*.wav")):
                phone_classes[pf] = cls_dir.name
                candidate_files.append(pf)

    print(f"Znaleziono {len(candidate_files)} plików źródłowych do kategoryzacji.")
    counts = {"scratching": 0, "beeping": 0, "clicking": 0, "normal": 0}

    specific_overrides = {
        "wd_250gb_stuck_spindle_chuttering.mp3": "beeping",
        "wd_500gb_bad_bearings.mp3": "beeping",
        # Etykiety ustalone odsłuchem (audyt H2, 2026-12-16); nazwa nie przesądza klasy.
        "toshiba_degrading_bearings-1.mp3": "scratching",
        "Head Crash HDD.mp3": "clicking",
        "ibm_40gb_bad_heads_rattles_squeals.mp3": "scratching",
        "Aesonlabs Data Recovery_Seagate 8TB Clicking Due To Scratches ST8000DM004.wav": "clicking",
        "TOSHIBA_HDWR480_7200rpm_healthy_spinup.wav": "normal",
        "Seagate_ST3250823A_7200rpm_healthy_seek.ogg": "normal",
        "WD102AA_Scratched_area_read_retries.ogg": "scratching",
        "WD_bad_heads_click_of_death.ogg": "clicking",
        "wd6400aals.mp3": "clicking",
        "WD5000AAKS.mp3": "clicking",
        "WDRaptorX.mp3": "clicking",
        "WD800_Motor_Heads.mp3": "clicking",
        "ecc-seagate-500-A78103.mp3": "scratching",
        "Unhealthiest laptop sound ever - hard disk crash caught on tape.mp3": "scratching",
        # Laboratoryjne awarie ACS Data Recovery (Archive.org)
        "acs_headcrash_mp3.wav": "scratching",
        "acs_headstucktoplatter_phaser_noise_mp3.wav": "beeping",
        "acs_seagate_seized_spindle_motor_m4a.wav": "beeping",
        "acs_slowspindlemotor_mp3.wav": "beeping",
        "acs_badhead1_mp3.wav": "clicking",
        "acs_badhead2_mp3.wav": "clicking",
        "acs_badhead_mp3.wav": "clicking",
        "acs_hitachi_1tb_hds721010cla332_m4a.wav": "clicking",
        "acs_hitachi_320gb_hts543225l9a300_m4a.wav": "clicking",
        "acs_hitachi_500gb_hts545050b9sa02_m4a.wav": "clicking",
        "acs_samsung_1tb_hd103ui_m4a.wav": "clicking",
        "acs_seagate_500gb_7200_10_m4a.wav": "clicking",
        "acs_seagate_momentus_500gb_m4a.wav": "clicking",
        "acs_western_digital_1tb_wd10ears_m4a.wav": "clicking",
        "acs_western_digital_80gb_wd800_m4a.wav": "clicking",
        "acs_western_digital_caviar_blue_1tb_m4a.wav": "clicking",
        # Nowe autentyczne nagrania uszkodzeń (harvested_archive)
        "stellar_recovery_platter_scratch.wav": "scratching",
        "hdd_grinding_noise_mechanical_friction.wav": "scratching",
        "freesound_804471_disk_grinding_and_clicking.wav": "scratching",
        "freesound_90957_dying_hard_drive_platter_drag.wav": "scratching",
        "github_deervo_quantum_bigfoot_grinding_load.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_deervo_quantum_bigfoot_grinding_loop.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_deervo_seagate_st225_bad_condition.wav": "scratching",

        "wd_green_stiction_motor_beep.wav": "beeping",
        "freesound_840484_hgst_mechanical_beep.wav": "beeping",
        "freesound_562411_storejet_read_failure_beep.wav": "beeping",
        "freesound_443025_hard_drive_strain_beep.wav": "beeping",
        "freesound_378913_failing_drive_siren_beep.wav": "beeping",
        "freesound_90869_broken_hdd_meep_beep.wav": "beeping",

        "archive_soundbible_hard_drive_clicking.wav": "clicking",
        "freesound_860383_hard_drive_motor_skip_clicking.wav": "clicking",
        "freesound_149220_wd_protege_click_of_death.wav": "clicking",
        "freesound_569970_ipod_broken_hdd_spinup_click.wav": "clicking",
        "freesound_840282_hdd_abrupt_shutdown_crash.wav": "clicking",
        "freesound_205512_wd_unmountable_click.wav": "clicking",
        "freesound_272341_hard_drives_failing_multiclick.wav": "clicking",
        "freesound_114172_defrag_clanks_1.wav": "normal",
        "freesound_114173_defrag_clanks_2.wav": "normal",
        "freesound_114174_defrag_clanks_3.wav": "normal",
        "freesound_262872_1995_compaq_actuator_click.wav": "normal",
        "freesound_86744_dying_western_digital_fan_click.wav": "clicking",
        "freesound_71929_ns_hard_drive_seek_knocks.wav": "normal",
        "github_deervo_ibm_deskstar_75gxp_deathstar_load1.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_deervo_ibm_deskstar_75gxp_deathstar_load2.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_deervo_fujitsu_mpg3204at_failure_load1.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_deervo_fujitsu_mpg3204at_failure_load2.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_clicker_loop_1.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_clicker_loop_2.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        "github_clicker_loop_3.wav": "normal",  # zdrowy dysk (emulator SSD), decyzja 2026-12-21
        # Autentyczne nagrania zdrowych dysków (normal) z Freesound / Web
        "freesound_554672_Old_Hard_Drive_Spin_Up_and_Spin_Dow.wav": "normal",
        "freesound_166439_Hard_Disk_Drive__turns_on_and_spins.wav": "normal",
        "freesound_166641_Seagate_Barracuda_7200_14_-_Slow_Sp.wav": "normal",
        "freesound_182366_Maxtor_Atlas_10K_V_-_10000rpm_-_FDB.wav": "normal",
        "freesound_262956_harddrive_spin_up_wav.wav": "normal",
        "freesound_331710_Hard_Drive_Spin_Up.wav": "normal",
        "freesound_401271_Toshiba_HDD_wav.wav": "normal",
        "freesound_418430_Hard_Drive_start_ide_stop.wav": "normal",
        "freesound_51152_External_Harddisk_Starting_Up_wav.wav": "normal",
        "freesound_553328_External_Hard_Drive_1_wav.wav": "normal",
        "freesound_625266_1_5_GB_HDD_from_IBM_ThinkPad_365XD_.wav": "normal",
        "freesound_779113_Dual_hard_disk_startup_and_shutdown.wav": "normal",
        "freesound_865667_Computer_starting_up_down__amp__Har.wav": "normal",
        "freesound_718351_Hard_drive_in_office__SonicRhythm_0.wav": "normal",
        "freesound_734539_my_HDD.wav": "normal",
        "freesound_325703_HDD_Load_Unload_wav.wav": "normal",
        "freesound_168049_ExternalHDD_PowerCycling_hint_of_1s.wav": "normal",
        "freesound_199676_R05_0372-1_mp3.wav": "normal",
        "freesound_637063_Hard_drive_spin_up_and_head_alignme.wav": "normal",
        "freesound_825619_DataCenter_HDD_Click___Fan_buzzing_.wav": "normal",
        "wd_5000gb_slowclicking_spindown.mp3": "clicking",
        # Dotychczasowe nagrania uszkodzeń Freesound
        "freesound_86744_admirals_experience_with_western_digital.wav": "clicking",
        "freesound_90869_broken_harddrive_wav.wav": "beeping",
        "freesound_90957_Dying_Hard_Drive_wav.wav": "scratching",
        "freesound_71929_ns_hardrive_wav.wav": "normal",
        "freesound_860383_HARD_DRIVE_FAILURE-1.wav": "clicking",
        "freesound_378913_Failing_Hard_Drive.wav": "beeping",
        "freesound_840484_Hard_Disk_Drive_Mechanical_Failure.wav": "beeping",
        "freesound_272341_0__Hard_Drives_Found_Failing__wav.wav": "clicking",
        "freesound_569970_Broken_iPod_1_8_quot__Hard_Drive_tries_t.wav": "clicking",
        "freesound_804471_disk_drive_failing.wav": "scratching",
        "freesound_840282_Broken_Hard_Drive_turning_off.wav": "clicking",
        "freesound_205512_Broken_Hard_Drive.wav": "clicking",
        "freesound_529757_hd-com-defeito_wav.wav": "clicking",
        "freesound_149220_WD_Protege_BB_-_5400rpm_-_BB.wav": "clicking",
        "freesound_272346_fujitsu_20gb_bad_media_scratches_mp3.wav": "scratching",
        "freesound_562411_Hard_drive_read_failure_beep_StoreJet_Tr.wav": "beeping",
        "freesound_443025_Hard_Drive_Beep.wav": "beeping",
        "freesound_272343_hitachi_1_click_with_beep_mp3.wav": "beeping",
        "freesound_273736_computer_startup_wav.wav": "normal",
        "freesound_353240_Dell_Dimension_L600r.wav": "normal",
        "freesound_262872_Electronic__Computer__Hard_Drive_-_1990s.wav": "normal",
        "freesound_114172_MTrk_Internal_Hard_Drive_Defrag_Clicks_C.wav": "normal",
        "freesound_114173_MTrk_Internal_Hard_Drive_Defrag_Clicks_C.wav": "normal",
        "freesound_114174_MTrk_Internal_Hard_Drive_Defrag_Clicks_C.wav": "normal",
        "freesound_570733_computer_hard_drive_access_fan_click_wav.wav": "normal",
        "freesound_251549_R05_0037_mp3.wav": "normal",
    }

    known_ood_non_acoustic = {
        # Audyt 2026-12-18 (pliki przeniesione do data/rejected/2026-12-18/, uzasadnienie w README tam)
        "archive_slowly_degenerating_hdd.wav": "Utwór muzyczny (archive.org Merzlabel, minimal/breakbeat), nie nagranie dysku - Out-of-Distribution",
        "freesound_250214_hdd_external_folder-access_long_wav.wav": "Rejestracja cewką indukcyjną (pickup EM) - Out-of-Distribution",
        "freesound_250217_hdd_laptop_spindown_wav.wav": "Rejestracja cewką indukcyjną (pickup EM) - Out-of-Distribution",
        "freesound_137209_Write_To_Hard_drive_WAV.wav": "Prawdopodobne zakłócenia EM (Akai MPC), decyzja użytkownika 2026-12-21 - Out-of-Distribution",
        "freesound_426060_interference_radio_TV_data_computer.wav": "Zakłócenia elektromagnetyczne (EMI/RF) - Out-of-Distribution",
        "freesound_543831_Hard_Drive_Electromagnetic_Sounds_w.wav": "Rejestracja cewką indukcyjną (pickup magnetyczny) - Out-of-Distribution",
        "freesound_663453_R4_00373_ElectromagneticHardDrive_w.wav": "Rejestracja przetwornikiem elektromagnetycznym - Out-of-Distribution",
        "freesound_663490_R4_00374_ElectromagneticHardDrive_w.wav": "Rejestracja przetwornikiem elektromagnetycznym - Out-of-Distribution",
        "freesound_594042_HDD_spinup_spindown_on_inductor_mic.wav": "Mikrofon indukcyjny (pole EM) - Out-of-Distribution",
        "freesound_776197_SFX-Walking_Inside_Building-Footsteps__D.wav": "Kroki ludzkie w budynku - Out-of-Distribution",
        "freesound_855615_Dark_Humor_Fake_Deep_Voice_Narration_Exa.wav": "Mowa ludzka - Out-of-Distribution",
        "freesound_204984_Mute_Synth__Retro_Game_001_wav.wav": "Dźwięki syntetyczne gry retro - Out-of-Distribution",
        "freesound_437570_ZOOM0010-elastic_band_on_plastic_filling.wav": "Pstrykanie gumki recepturki - Out-of-Distribution",
        "freesound_15328_pigx_wav.wav": "Dźwięk poza domeną HDD - Out-of-Distribution",
        "freesound_453043_Camcorder_Beeps.wav": "Sygnał dźwiękowy kamery wideo (poza domeną HDD) - Out-of-Distribution",
        "freesound_856228_Broken_CD___DVD_Drive.wav": "Uszkodzony napęd optyczny CD/DVD (poza domeną HDD) - Out-of-Distribution",
        "freesound_178672_Tapping_rattling_and_scratching.wav": "Efekt foley (laska niewidomego / sejf, nie HDD) - Out-of-Distribution",
        "freesound_563344_Skreechy_hard_drive.wav": "Dźwięk w 100% syntetyzowany (opis autora) - Out-of-Distribution",
        "freesound_860106_CMPTDriv_Retro_Computer_Hard_Drive_Disk_.wav": "Sound design z Abletona (symulacja awarii) - Out-of-Distribution",
        "freesound_198465_hard_drive_traffic_mp3.wav": "Symulacja / efekt futurystyczny sound design - Out-of-Distribution",
        "freesound_144006_remix_3_of_143917__klerrp__fujitsu-mhv22.wav": "Remiks z wyciętym dołem pasma (prank SFX) - Out-of-Distribution",
        "freesound_563993_Xbox_360_Hard_Drive.wav": "Foley przycisków/obudowy zepsutej konsoli Xbox 360 - Out-of-Distribution",
        "freesound_272347_hitachi_laptop_60gb_nospin_buzzing_.wav": "Duplikat fali (xcorr=0.961) pliku northwind/hitachi_laptop_60gb_nospin_buzzing.mp3",
        "freesound_466711_HDD_01_Contact_wav.wav": "Mikrofon kontaktowy piezo - Out-of-Distribution",
        "freesound_116033_Caviar_32500-W_wav.wav": "Mikrofon kontaktowy DIY i niejednoznaczna etykieta (sprawne/uszkodzone) - Out-of-Distribution",
        "freesound_569612_hdd_mixdown_wav.wav": "Zmontowany mixdown audio - Out-of-Distribution",
        "freesound_569760_hdd2_mixdown2_wav.wav": "Zmontowany mixdown audio - Out-of-Distribution",
    }

    # ID źródeł zablokowanych we wszystkich katalogach: mowa (VAD) + nagrania spoza domeny.
    blocked_source_ids: Set[str] = set(speech_rejected_ids)
    for ood_name in known_ood_non_acoustic:
        ood_id = extract_source_id(Path(ood_name))
        if ood_id:
            blocked_source_ids.add(ood_id)

    skipped_count = 0
    dedup_skipped_count = 0
    seen_pcm_md5: Set[str] = set()
    seen_source_ids: Set[str] = set()
    seen_envelopes: List[Tuple[str, np.ndarray]] = []
    seen_paths: Dict[str, Path] = {}

    for p in tqdm(candidate_files, desc="Kategoryzacja audio"):
        fname = p.name
        nl = fname.lower()

        if fname in known_ood_non_acoustic:
            skipped_count += 1
            continue
        blocked_id = extract_source_id(p)
        if blocked_id in blocked_source_ids:
            reason = "mowa (VAD)" if blocked_id in speech_rejected_ids else "ID poza domeną"
            print(f"  [Zablokowane ID źródła: {reason}] {p.parent.name}/{fname}")
            skipped_count += 1
            continue

        cls = None
        if p in phone_classes:
            cls = phone_classes[p]
        elif fname in specific_overrides:
            cls = specific_overrides[fname]
        elif fname in indep_metadata and indep_metadata[fname]:
            cls = indep_metadata[fname]
        elif (cls := classify_by_filename(fname)) is not None:
            pass
        else:
            # Bezpieczne pominięcie niejednoznacznych nagrań (usunięto niebezpieczny fallback else: cls = 'clicking')
            print(f"  [Ostrzeżenie: pomijam niesklasyfikowany plik] {fname}")
            skipped_count += 1
            continue

        source_id = extract_source_id(p)
        if source_id and source_id in seen_source_ids:
            dedup_skipped_count += 1
            continue

        dest = output_dir / cls / fname

        # Wczytanie, deduplikacja po MD5 fali PCM oraz korelacji obwiedni i ewentualne podbicie RMS
        try:
            y, sr = librosa.load(str(p), sr=TARGET_SR, mono=True)
            raw_pcm_md5 = compute_pcm_md5(y)
            y_boosted = y  # bez podbijania RMS: bramka ciszy działa przed wzmocnieniem (ADR-001)
            boosted_pcm_md5 = compute_pcm_md5(y_boosted)
            if raw_pcm_md5 in seen_pcm_md5 or boosted_pcm_md5 in seen_pcm_md5:
                dedup_skipped_count += 1
                continue
            if p.stem in SPEECH_CUTS:
                # MD5 liczone przed cięciem, żeby deduplikacja widziała ten sam plik co dotąd
                y_boosted = apply_segment_cuts(y_boosted, SPEECH_CUTS[p.stem])
                print(f"  [Wycięto mowę] {fname}: {SPEECH_CUTS[p.stem]}")

            env_sig = compute_envelope_signature(y_boosted, sr=TARGET_SR)
            # Obwiednia to tylko preselekcja: jednostajny szum dwóch różnych dysków też daje corr >= 0.90.
            near_dup = next(
                (m for ref in seen_envelopes if (m := is_envelope_near_duplicate(env_sig, [ref])) is not None
                 and is_waveform_copy(p, seen_paths[ref[0]])), None)
            if near_dup is not None:
                print(f"  [Near-Duplikat Obwiedni] Pominięto {fname} -> duplikat {near_dup}")
                dedup_skipped_count += 1
                continue

            seen_pcm_md5.add(raw_pcm_md5)
            seen_pcm_md5.add(boosted_pcm_md5)
            if env_sig.size > 0:
                seen_envelopes.append((str(p), env_sig))
                seen_paths[str(p)] = p
            if source_id:
                seen_source_ids.add(source_id)

            out_dest = dest.with_suffix(".wav")
            if out_dest.exists():
                out_dest = out_dest.with_name(f"{p.parent.name}_{out_dest.stem}.wav")
                collision_idx = 2
                while out_dest.exists():
                    out_dest = out_dest.with_name(f"{p.parent.name}_{dest.stem}_{collision_idx}.wav")
                    collision_idx += 1
            sf.write(str(out_dest), y_boosted, TARGET_SR, subtype="PCM_16")
            counts[cls] += 1
        except Exception as e:
            print(f"  [Błąd wczytywania] {p}: {e}")
            errors.append(f"{p}: {e}")
            continue

    if skipped_count > 0:
        print(f"Pominięto łącznie {skipped_count} niejednoznacznych lub nie-HDD plików.")
    if dedup_skipped_count > 0:
        print(f"Usunięto {dedup_skipped_count} duplikatów (MD5 fali PCM / ID źródła).")

    # 5. Benchmark computer_ambient pozostaje czystym holdoutem testowym (wyłączony domyślnie z dataset_categorized)
    if include_ambient_holdout and raw_ambient_dir.exists():
        ambient_files = sorted(list(raw_ambient_dir.glob("*.wav")) + list(raw_ambient_dir.glob("*.ogg")))
        for af in ambient_files:
            try:
                y, sr = librosa.load(str(af), sr=TARGET_SR, mono=True)
                pcm_md5 = compute_pcm_md5(y)
                if pcm_md5 in seen_pcm_md5:
                    continue
                seen_pcm_md5.add(pcm_md5)
                out_name = f"ambient_{af.stem}.wav"
                sf.write(str(output_dir / "normal" / out_name), y, TARGET_SR, subtype="PCM_16")
                counts["normal"] += 1
            except Exception as e:
                print(f"  [Błąd wczytywania tła] {af}: {e}")
                errors.append(f"{af}: {e}")

    # 6. Dołączenie próbek Outlier Exposure (OE: usta, gwizd, mowa, klawiatura, szumy) do klasy 'normal'
    if raw_outliers_dir.exists():
        oe_files = sorted(
            p for p in raw_outliers_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
        )
        for oef in oe_files:
            try:
                y, sr = librosa.load(str(oef), sr=TARGET_SR, mono=True)
                raw_pcm_md5 = compute_pcm_md5(y)
                y_boosted = y  # bez podbijania RMS: bramka ciszy działa przed wzmocnieniem (ADR-001)
                boosted_pcm_md5 = compute_pcm_md5(y_boosted)
                if raw_pcm_md5 in seen_pcm_md5 or boosted_pcm_md5 in seen_pcm_md5:
                    continue
                seen_pcm_md5.add(raw_pcm_md5)
                seen_pcm_md5.add(boosted_pcm_md5)
                base_stem = oef.stem if oef.name.lower().startswith("oe_") else f"oe_{oef.stem}"
                out_dest = output_dir / "normal" / f"{base_stem}.wav"
                collision_idx = 2
                while out_dest.exists():
                    out_dest = output_dir / "normal" / f"{base_stem}_{collision_idx}.wav"
                    collision_idx += 1
                sf.write(str(out_dest), y_boosted, TARGET_SR, subtype="PCM_16")
                counts["normal"] += 1
            except Exception as e:
                print(f"  [Błąd wczytywania OE] {oef}: {e}")
                errors.append(f"{oef}: {e}")

    # 7. Nagrania studyjne tests/recordings_4min_study/* pozostają czystym holdoutem testowym (domyślnie wyłączone)
    study_dir = PROJECT_ROOT / "tests" / "recordings_4min_study"
    if include_study_holdout and study_dir.exists():
        print("\nDołączanie reprezentatywnych wycinków zdrowych dysków z tests/recordings_4min_study/...")
        for drive in ["HGST", "Seagate", "Toshiba", "WD"]:
            drive_dir = study_dir / drive
            if not drive_dir.exists():
                continue
            for phase in ["idle", "read", "write", "mixed"]:
                matches = sorted(drive_dir.glob(f"*{phase}*.wav"))
                for mf in matches:
                    try:
                        y, sr = librosa.load(str(mf), sr=TARGET_SR, mono=True)
                        raw_md5 = compute_pcm_md5(y)
                        y_boosted = y  # bez podbijania RMS: bramka ciszy działa przed wzmocnieniem (ADR-001)
                        boost_md5 = compute_pcm_md5(y_boosted)
                        if raw_md5 in seen_pcm_md5 or boost_md5 in seen_pcm_md5:
                            continue
                        seen_pcm_md5.add(raw_md5)
                        seen_pcm_md5.add(boost_md5)
                        sf.write(str(output_dir / "normal" / f"study_{drive}_{mf.stem}.wav"), y_boosted, TARGET_SR, subtype="PCM_16")
                        counts["normal"] += 1
                    except Exception as e:
                        print(f"  [Błąd wczytywania study recording] {mf}: {e}")
                        errors.append(f"{mf}: {e}")

    print("\nPodsumowanie kategoryzacji zbioru danych:")
    for c, cnt in counts.items():
        print(f"  - {c:12s}: {cnt} plików")
    if errors:
        print(f"[BŁĄD] {len(errors)} plików nie udało się przetworzyć.")
    return {"counts": counts, "errors": errors}


def generate_comprehensive_normal_class(output_dir: Path = CATEGORIZED_DIR, seed: int = 42):
    """
    Generuje zróżnicowany, reprezentatywny zestaw próbek dla klasy 'normal':
    - 15 próbek zdrowych dysków 5400 RPM (fundamentalna 90 Hz)
    - 15 próbek zdrowych dysków 7200 RPM (fundamentalna 120 Hz)
    - 15 próbek szumu wentylatorów komputera / tła PC (~40-45 dB SPL)
    """
    np.random.seed(seed)
    normal_dir = output_dir / "normal"
    normal_dir.mkdir(parents=True, exist_ok=True)
    print("\nGenerowanie zrównoważonego podzbioru klasy 'normal' (5400 RPM, 7200 RPM, wentylatory PC)...")

    # 1. Zdrowe dyski 5400 RPM
    for i in range(1, 16):
        dur = np.random.uniform(12.0, 18.0)
        y = generate_healthy_hdd_sound(duration_sec=dur, rpm=5400, sr=TARGET_SR, add_seeks=(i % 2 == 0))
        out_name = f"synth_healthy_hdd_5400rpm_{i:02d}.wav"
        sf.write(str(normal_dir / out_name), y, TARGET_SR, subtype="PCM_16")

    # 2. Zdrowe dyski 7200 RPM
    for i in range(1, 16):
        dur = np.random.uniform(12.0, 18.0)
        y = generate_healthy_hdd_sound(duration_sec=dur, rpm=7200, sr=TARGET_SR, add_seeks=(i % 2 == 0))
        out_name = f"synth_healthy_hdd_7200rpm_{i:02d}.wav"
        sf.write(str(normal_dir / out_name), y, TARGET_SR, subtype="PCM_16")

    # 3. Szum wentylatorów komputera i tła obudowy PC (~45 dB SPL)
    for i in range(1, 16):
        dur = np.random.uniform(12.0, 18.0)
        fan_rpm = int(np.random.choice([900, 1200, 1500, 1800]))
        y = generate_computer_fan_and_ambient(duration_sec=dur, fan_rpm=fan_rpm, sr=TARGET_SR)
        out_name = f"synth_computer_fan_{fan_rpm}rpm_{i:02d}.wav"
        sf.write(str(normal_dir / out_name), y, TARGET_SR, subtype="PCM_16")

    total_normal = len(list(normal_dir.glob("*.wav")))
    print(f"Łącznie w klasie 'normal' znajduje się teraz {total_normal} plików audio.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Przygotowanie i deduplikacja dataset_categorized z data/raw.")
    parser.add_argument("--raw-dir", type=str, default=str(DATA_RAW_DIR), help="Katalog surowych danych audio")
    parser.add_argument("--output-dir", type=str, default=str(CATEGORIZED_DIR), help="Katalog wyjściowy dataset_categorized")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno RNG dla deterministycznych próbek syntetycznych")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    summary = categorize_real_files(output_dir=out_dir, raw_dir=Path(args.raw_dir))
    if summary["errors"]:
        print(f"\n[BŁĄD] Kategoryzacja zakończona z {len(summary['errors'])} błędami (L17); "
              f"dataset w {out_dir} jest niekompletny:")
        for err in summary["errors"]:
            print(f"  - {err}")
        sys.exit(1)
    generate_comprehensive_normal_class(output_dir=out_dir, seed=args.seed)
    print(f"\n[OK] Zbiór audio w {out_dir} przygotowany pomyślnie!")
