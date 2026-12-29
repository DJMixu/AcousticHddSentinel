"""
HDD Acoustic Fault Detection - Audio to .npy Tensor Encoder
Single Source of Truth: ADR-001 & AGENTS.md

Enkoder surowych plików audio do 3-kanałowych reprezentacji czasowo-częstotliwościowych:
- Kanał 0: Log-Mel Spektrogram (struktura harmoniczna, piski, rezonanse)
- Kanał 1: Delta – 1. pochodna czasowa (transjenty, impulsowe klikanie głowic)
- Kanał 2: Delta-Delta – 2. pochodna czasowa (dynamika przyspieszeń i zmian kątowych)

Zgodność z ADR-001:
1. Podział na poziomie całych nagrań źródłowych (Zero Data Leakage).
2. Kształt tensora na dysku: (128, 259, 3) float32 (Channel-Last).
3. Parametry DSP: SR=22050, N_FFT=1024, HOP_LENGTH=256, N_MELS=128, FMIN=50.0, FMAX=10000.0.
4. Normalizacja dwustopniowa: Peak Normalization fali + Z-score per kanał tensora.
5. Filtracja martwych ramek i szumu tła (RMS >= 0.002).
6. Zbalansowana augmentacja w zbiorze train (pitch-shift +/-1.5 półtonu dla klas rzadkich).
7. Zbiory validate i test w 100% czyste, bez nakładania okien (step=3.0s).
"""

import re
import sys
import random
import shutil
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Callable, Optional
import numpy as np
import librosa
from tqdm import tqdm
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# =====================================================================
# 1. KONFIGURACJA PIPELINE'U
# =====================================================================
INPUT_DIR = PROJECT_ROOT / "dataset_categorized"
OUTPUT_DIR = PROJECT_ROOT / "dataset_encoded"

# Proporcje podziału plików źródłowych (Zero Data Leakage)
SPLIT_RATIOS = (0.68, 0.14, 0.18)     # (train, validate, test)
RANDOM_SEED = 42

TARGET_SR = 22050
CHUNK_DURATION = 3.0                  # Długość okna w sekundach
OVERLAP_DURATION = 1.5                # Nakładanie się okien w train (50% overlap)
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
FMIN = 50.0
FMAX = 10000.0
MIN_AUDIO_DURATION = 1.5
# Bramka ciszy (ADR-001): zero-mean RMS liczone na surowym sygnale, przed jakimkolwiek wzmocnieniem
# i normalizacją. Ta sama wartość co DspConstants.RMS_SILENCE_THRESHOLD w aplikacji Android.
RMS_SILENCE_THRESHOLD = 0.002
CROSSFADE_MS = 20.0

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


# =====================================================================
# 2. WYIZOLOWANE FUNKCJE NORMALIZACJI
# =====================================================================

def normalize_waveform_peak(y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalizacja szczytowa (Peak Normalization) fali audio do zakresu [-1.0, 1.0]."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y.size == 0:
        return y
    y = y - float(np.mean(y))  # Usunięcie DC offsetu
    peak = float(np.max(np.abs(y)))
    if peak > eps:
        return (y / peak).astype(np.float32)
    return y


def normalize_waveform_rms(y: np.ndarray, target_rms: float = 0.05, eps: float = 1e-6) -> np.ndarray:
    """Alternatywna normalizacja energii (RMS) surowego sygnału audio."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y.size == 0:
        return y
    y = y - float(np.mean(y))
    current_rms = float(np.sqrt(np.mean(y ** 2)))
    if current_rms > eps:
        y_norm = y * (target_rms / current_rms)
        return np.clip(y_norm, -1.0, 1.0).astype(np.float32)
    return y


MIN_STD: float = 1e-2  # Bezpieczny dolny próg odchylenia standardowego zapobiegający wzmacnianiu szumu


def normalize_tensor_zscore(tensor: np.ndarray, channel_axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    """
    Standaryzacja Z-score osobno dla każdego kanału (Log-Mel, Delta, Delta-Delta)
    z fizycznym progiem minimalnej wariancji dynamicznej (Noise Floor):
    - Kanał 0 (Log-Mel): min_std = 1.0 (w dB)
    - Kanał 1 (Delta): min_std = 0.15
    - Kanał 2 (Delta-Delta): min_std = 0.08
    - Bezpieczny próg globalny MIN_STD = 1e-2 zapobiega rozciąganiu mikroszumów kwantyzacji.

    Jak AudioPreprocessor.normalizeChannelZScore (Java): wartości NaN/Inf są zerowane przed liczeniem
    średniej i odchylenia, a niefinite wyniki zerowane na wyjściu (audyt L18). channel_axis może być
    dowolną osią (np. 1 dla (B, 3, H, W)); statystyki liczone są wtedy po wszystkich pozostałych osiach.
    """
    src = np.asarray(tensor)
    axis = channel_axis % src.ndim
    moved = np.moveaxis(src, axis, -1)
    if not np.isfinite(moved).all():
        moved = np.nan_to_num(moved, nan=0.0, posinf=0.0, neginf=0.0)
    norm_moved = np.empty(moved.shape, dtype=np.float32)
    num_channels = moved.shape[-1]
    channel_min_stds = [1.0, 0.15, 0.08]

    for c in range(num_channels):
        # Kopia ciągła (jak dawniej np.take): ta sama kolejność sumowania w np.mean/np.std, wynik bit w bit.
        channel_slice = np.ascontiguousarray(moved[..., c])
        mean = np.mean(channel_slice)
        std = np.std(channel_slice)
        min_std = channel_min_stds[c] if c < len(channel_min_stds) else eps
        eff_std = max(float(std), float(min_std), MIN_STD, eps)
        norm_moved[..., c] = (channel_slice - mean) / eff_std

    if not np.isfinite(norm_moved).all():
        norm_moved = np.nan_to_num(norm_moved, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(np.moveaxis(norm_moved, -1, axis))


def normalize_tensor_minmax(tensor: np.ndarray, channel_axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    """Alternatywna normalizacja Min-Max skalująca każdy kanał do [0.0, 1.0]."""
    norm_tensor = np.empty_like(tensor, dtype=np.float32)
    num_channels = tensor.shape[channel_axis]

    for c in range(num_channels):
        channel_slice = np.take(tensor, indices=c, axis=channel_axis)
        c_min = np.min(channel_slice)
        c_max = np.max(channel_slice)
        denom = c_max - c_min
        if denom < eps:
            denom = eps
        normalized_channel = (channel_slice - c_min) / denom
        np.moveaxis(norm_tensor, channel_axis, 0)[c] = normalized_channel

    return norm_tensor


# =====================================================================
# 3. EKSTRAKCJA CECH CZASOWO-CZĘSTOTLIWOŚCIOWYCH
# =====================================================================

def loop_pad_with_crossfade(
    y: np.ndarray,
    target_samples: int,
    sr: int = TARGET_SR,
    crossfade_ms: float = CROSSFADE_MS,
) -> np.ndarray:
    """
    Dopełnia sygnał krótszy niż `target_samples` przez cykliczne zapętlenie
    z krótkim raised-cosine crossfade na łączeniach, bez skoków amplitudy.
    """
    if target_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(y_arr) == 0:
        return np.zeros(target_samples, dtype=np.float32)

    if len(y_arr) >= target_samples:
        return y_arr[:target_samples].astype(np.float32)

    fade_samples = min(int(round(sr * crossfade_ms / 1000.0)), len(y_arr) // 2)
    out = y_arr.copy()
    if fade_samples > 0:
        t_fade = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t_fade))
        fade_out = 1.0 - fade_in

    while len(out) < target_samples:
        if fade_samples > 0:
            out[-fade_samples:] = out[-fade_samples:] * fade_out + y_arr[:fade_samples] * fade_in
            out = np.concatenate((out, y_arr[fade_samples:]))
        else:
            out = np.concatenate((out, y_arr))

    return out[:target_samples].astype(np.float32)


def encode_audio_chunk(
    y_chunk: np.ndarray,
    sr: int = TARGET_SR,
    waveform_norm_fn: Optional[Callable[[np.ndarray], np.ndarray]] = normalize_waveform_peak,
    tensor_norm_fn: Optional[Callable[..., np.ndarray]] = normalize_tensor_zscore,
    tensor_format: str = "tf"
) -> np.ndarray:
    """
    Konwertuje pojedynczy wycinek audio 3.0s do 3-kanałowego tensora [Log-Mel, Delta, Delta-Delta].
    Zwraca tensor float32 o stałym kształcie:
    - (128, 259, 3) dla tensor_format="tf" (Channel-Last, format na dysku .npy)
    - (3, 128, 259) dla tensor_format="pytorch" (Channel-First)
    """
    if int(sr) != TARGET_SR:
        # Audyt L18: filtry Mel i liczba ramek (259) są policzone dla 22 050 Hz.
        raise ValueError(f"encode_audio_chunk wymaga sr={TARGET_SR} Hz (ADR-001), otrzymano {sr}")
    target_samples = int(CHUNK_DURATION * sr)  # 66 150 próbek
    if len(y_chunk) < target_samples:
        y_chunk = loop_pad_with_crossfade(y_chunk, target_samples, sr=sr, crossfade_ms=CROSSFADE_MS)
    elif len(y_chunk) > target_samples:
        y_chunk = y_chunk[:target_samples]

    if waveform_norm_fn is not None:
        y_chunk = waveform_norm_fn(y_chunk)

    # 1. Spektrogram Mel
    mel_spec = librosa.feature.melspectrogram(
        y=y_chunk,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0
    )

    # 2. Skala logarytmiczna (dB)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max, top_db=80.0)

    # Wymuszenie stałej liczby ramek czasowych: 259
    target_frames = 259
    if log_mel.shape[1] < target_frames:
        pad_f = target_frames - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_f)), mode="edge")
    elif log_mel.shape[1] > target_frames:
        log_mel = log_mel[:, :target_frames]

    # 3. Kanały pochodnych (Delta i Delta-Delta)
    delta_1 = librosa.feature.delta(log_mel, order=1)
    delta_2 = librosa.feature.delta(log_mel, order=2)

    if tensor_format == "pytorch":
        raw_tensor = np.stack([log_mel, delta_1, delta_2], axis=0).astype(np.float32)
        norm_tensor = tensor_norm_fn(raw_tensor, channel_axis=0) if tensor_norm_fn is not None else raw_tensor
    else:
        raw_tensor = np.stack([log_mel, delta_1, delta_2], axis=-1).astype(np.float32)
        norm_tensor = tensor_norm_fn(raw_tensor, channel_axis=-1) if tensor_norm_fn is not None else raw_tensor

    return norm_tensor.astype(np.float32)


def slice_waveform(
    y: np.ndarray,
    sr: int = TARGET_SR,
    chunk_dur: float = CHUNK_DURATION,
    overlap_dur: float = OVERLAP_DURATION,
    is_train: bool = True
) -> List[np.ndarray]:
    """
    Dzieli sygnał na 3-sekundowe okna.
    - Dla zbioru train: 50% overlap (krok 1.5s).
    - Dla zbiorów validate/test: 0% overlap (krok 3.0s).
    - Filtruje martwe fragmenty o znikomej energii zero-mean RMS < 0.002.
    """
    y_arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y_arr.size == 0:
        return []

    step_dur = (chunk_dur - overlap_dur) if (is_train and overlap_dur > 0) else chunk_dur
    chunk_samples = int(chunk_dur * sr)
    step_samples = int(step_dur * sr)
    min_samples = int(MIN_AUDIO_DURATION * sr)

    if len(y_arr) < min_samples:
        return []

    if len(y_arr) < chunk_samples:
        c_zm = y_arr - float(np.mean(y_arr))
        rms = float(np.sqrt(np.mean(c_zm ** 2)))
        if rms >= RMS_SILENCE_THRESHOLD:
            return [loop_pad_with_crossfade(y_arr, chunk_samples, sr=sr, crossfade_ms=CROSSFADE_MS)]
        return []

    chunks = []
    for start in range(0, len(y_arr) - chunk_samples + 1, step_samples):
        chunk = y_arr[start:start + chunk_samples]
        c_zm = chunk - float(np.mean(chunk))
        rms = float(np.sqrt(np.mean(c_zm ** 2)))
        if rms >= RMS_SILENCE_THRESHOLD:  # Odrzucanie szumu mikrofonu i ciszy (ADR-001)
            chunks.append(chunk)

    return chunks


_SESSION_ID_CLUSTERS = {
    "114172": "freesound_session_114172",
    "114173": "freesound_session_114172",
    "114174": "freesound_session_114172",
}


def assert_safe_output_dir(output_dir: Path, input_dir: Optional[Path] = None) -> None:
    """
    Audyt M3: blokuje kasowanie katalogu, którego nie wolno ruszać, ZANIM wywołamy shutil.rmtree.
    Odrzuca: /, katalog domowy, korzeń projektu, data/ i data/raw, wyjście równe wejściu lub zagnieżdżone,
    oraz nieistniejące albo puste wejście.
    """
    out = Path(output_dir).resolve()
    forbidden = {Path("/"), Path.home().resolve(), PROJECT_ROOT.resolve(),
                 (PROJECT_ROOT / "data").resolve(), (PROJECT_ROOT / "data" / "raw").resolve()}
    if out in forbidden or len(out.parts) < 3:
        raise ValueError(f"Niebezpieczny output_dir (chroniony katalog): {out}")
    if (PROJECT_ROOT / "data" / "raw").resolve().is_relative_to(out):
        raise ValueError(f"Niebezpieczny output_dir (zawiera surowe nagrania): {out}")
    if input_dir is not None:
        inp = Path(input_dir).resolve()
        if out == inp or inp.is_relative_to(out) or out.is_relative_to(inp):
            raise ValueError(f"output_dir {out} pokrywa się z input_dir {inp}")
        if not inp.is_dir() or not any(inp.iterdir()):
            raise FileNotFoundError(f"Brak lub pusty katalog wejściowy: {inp}")


def extract_recording_group_key(path: Path) -> str:
    """
    Wyodrębnia kanoniczny klucz grupy fizycznego nagrania/źródła (np. Freesound ID lub bazę nazwy
    bez przyrostków segmentacji), aby wszystkie fragmenty tego samego nagrania trafiały
    wyłącznie do jednego splitu (Zero Data Leakage).
    """
    stem = path.stem.lower()
    fs_match = re.search(r"freesound_(\d+)", stem)
    if fs_match:
        fid = fs_match.group(1)
        return _SESSION_ID_CLUSTERS.get(fid, f"freesound_{fid}")

    # Audyt L16: przyrostek kodeka zdejmujemy PRZED przyrostkiem segmentacji, inaczej 'foo_part1_mp3'
    # dawało 'foo_part' (reguła [a-z]{4,}\d$), a 'foo_part2' dawało 'foo'.
    base = re.sub(r"(_mp3|_m4a)$", "", stem)
    base = re.sub(r"(_part\d+|_load\d+|_loop_?\d+|_loop|_v\d+|_chunk\d+|_\d+)$", "", base)
    base = re.sub(r"([a-z]{4,})\d$", r"\1", base)
    return base


DRIVE_MAP_PATH = Path(__file__).resolve().parent.parent / "data" / "recording_drive_map.csv"


def load_drive_map(path: Optional[Path] = None) -> Dict[Tuple[str, str], str]:
    """
    Wczytuje zatwierdzoną mapę „nagranie → fizyczny dysk” (data/recording_drive_map.csv).
    Klucz: (klasa, stem pliku małymi literami), wartość: drive_id.
    Audyt M4: brak pliku albo kolumn {plik, drive_id} to błąd, a nie cichy powrót do grupowania
    po nazwie nagrania (to zmieniało split 86/313 plików). Szkic mapy: scripts/build_drive_map.py.
    """
    import csv
    map_path = Path(path) if path is not None else DRIVE_MAP_PATH
    if not map_path.exists():
        raise FileNotFoundError(
            f"Brak mapy nagranie -> dysk: {map_path}. Podaj drive_map={{}} świadomie, jeśli to zamierzone."
        )
    out: Dict[Tuple[str, str], str] = {}
    with map_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"plik", "drive_id"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Mapa {map_path} nie ma kolumn {sorted(missing)}")
        for row in reader:
            cls, _, fname = row["plik"].partition("/")
            drive = (row.get("drive_id") or "").strip()
            if fname and drive:
                out[(cls, Path(fname).stem.lower())] = f"drive:{drive}"
    if not out:
        raise ValueError(f"Mapa {map_path} nie zawiera żadnego drive_id")
    return out


def drive_map_sha256(path: Optional[Path] = None) -> str:
    import hashlib
    map_path = Path(path) if path is not None else DRIVE_MAP_PATH
    return hashlib.sha256(map_path.read_bytes()).hexdigest()


def resolve_group_key(path: Path, cls: str, drive_map: Optional[Dict[Tuple[str, str], str]] = None) -> str:
    """Klucz grupy do podziału: drive_id z zatwierdzonej mapy, a gdy go brak — extract_recording_group_key."""
    if drive_map:
        hit = drive_map.get((cls, Path(path).stem.lower()))
        if hit:
            return hit
    return extract_recording_group_key(Path(path))


TRAIN_ONLY_PREFIXES = ("synth_", "oe_", "github_hdds_")


def find_unmapped_files(input_dir: Path, drive_map: Dict[Tuple[str, str], str]) -> List[str]:
    """Pliki audio spoza train-only (klasa/nazwa) bez wpisu (klasa, stem) w mapie nagranie -> dysk."""
    out: List[str] = []
    for cls_dir in sorted(d for d in Path(input_dir).iterdir() if d.is_dir()):
        for f in sorted(p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
            if f.name.lower().startswith(TRAIN_ONLY_PREFIXES):
                continue
            if (cls_dir.name, f.stem.lower()) not in drive_map:
                out.append(f"{cls_dir.name}/{f.relative_to(cls_dir)}")
    return out


def split_files(
    input_dir: Path,
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
    drive_map: Optional[Dict[Tuple[str, str], str]] = None,
    allow_unmapped: bool = False,
    quota_mode: str = "floor",
) -> Dict[str, List[Tuple[Path, str]]]:
    """
    Dzieli zbiór na poziomie grup fizycznych nagrań źródłowych (Group Split — Zero Data Leakage).
    Grupą jest fizyczny dysk z zatwierdzonej mapy (load_drive_map); drive_map={} wymusza grupowanie
    po kluczu nagrania (tylko testy na danych syntetycznych).
    Pliki synth_* i oe_* (syntetyczne) oraz github_hdds_* (oryginalne nagrania HDDSynth) kieruje wyłącznie do train, utrzymując validate i test
    w 100% na autentycznych nagraniach. Gwarantuje globalną rozłączność kluczy grup.
    Plik spoza train-only bez wpisu w niepustej mapie to błąd (ValueError z listą wszystkich takich plików):
    klucz z nazwy pliku mógłby rozdzielić jeden fizyczny dysk między splity. allow_unmapped=True świadomie
    przywraca grupowanie takich plików po extract_recording_group_key.

    quota_mode (L14): "floor" (domyślnie, dotychczasowy podział bit w bit) albo "largest_remainder":
    kwoty grup metodą największej reszty, a klasa z mniej niż 3 grupami idzie w całości do train z ostrzeżeniem.
    "largest_remainder" zmienia podział (włączać tylko przy pełnej regeneracji + nowej CV).
    """
    if quota_mode not in ("floor", "largest_remainder"):
        raise ValueError(f"quota_mode musi być 'floor' albo 'largest_remainder', otrzymano {quota_mode!r}")
    drive_map = load_drive_map() if drive_map is None else drive_map
    if drive_map and not allow_unmapped:
        unmapped = find_unmapped_files(input_dir, drive_map)
        if unmapped:
            listing = "\n  ".join(unmapped)
            raise ValueError(
                f"{len(unmapped)} plik(ów) spoza train-only nie ma drive_id w mapie nagranie -> dysk "
                f"(dopisz je do {DRIVE_MAP_PATH.name} albo podaj allow_unmapped=True świadomie):\n  {listing}"
            )
    if drive_map:
        print(f"[split_files] Grupowanie po fizycznym dysku: {len(drive_map)} wpisów mapy nagranie -> dysk")
    # Dysk nagrany w kilku klasach (np. 'Beeping' i 'Clicking') musi trafić do jednego splitu.
    assigned_split: Dict[str, str] = {}

    classes = [d.name for d in input_dir.iterdir() if d.is_dir()]
    classes.sort()

    splits: Dict[str, List[Tuple[Path, str]]] = {"train": [], "validate": [], "test": []}
    train_groups_global: set = set()
    val_groups_global: set = set()
    test_groups_global: set = set()

    for cls in classes:
        cls_dir = input_dir / cls
        files = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
        files.sort()

        real_groups: Dict[str, List[Path]] = {}
        train_only_files: List[Path] = []
        for f in files:
            if f.name.lower().startswith(TRAIN_ONLY_PREFIXES):
                train_only_files.append(f)
                continue
            gkey = resolve_group_key(f, cls, drive_map)
            real_groups.setdefault(gkey, []).append(f)

        for f in train_only_files:
            splits["train"].append((f, cls))
            gkey = resolve_group_key(f, cls, drive_map)
            train_groups_global.add(gkey)
            assigned_split.setdefault(gkey, "train")

        group_keys = sorted(real_groups.keys())
        # RNG per klasa (audyt M4): zmiana liczby grup w jednej klasie nie przetasowuje pozostałych.
        random.Random(f"{seed}:{cls}").shuffle(group_keys)
        pre = {"train": [], "validate": [], "test": []}
        free_keys = []
        for k in group_keys:
            if k in assigned_split:
                pre[assigned_split[k]].append(k)
            else:
                free_keys.append(k)

        n_groups = len(group_keys)
        if quota_mode == "largest_remainder":
            n_train, n_val, _ = largest_remainder_quotas(n_groups, ratios)
            if 0 < n_groups < 3:
                print(f"[split_files] UWAGA: klasa '{cls}' ma {n_groups} grup(y) (< 3): wszystkie do train (L14)")
                n_train, n_val = n_groups, 0
        else:
            n_train = int(n_groups * ratios[0])
            n_val = int(n_groups * ratios[1])

        if quota_mode == "floor" and n_groups >= 3:
            if (n_groups - (n_train + n_val)) == 0 and n_train > 1:
                n_train -= 1
            if n_val == 0 and n_train > 1:
                n_val = 1
                n_train -= 1

        # Grupy już przypisane w innej klasie liczą się do limitów swojego splitu.
        n_train_free = max(0, n_train - len(pre["train"]))
        n_val_free = max(0, n_val - len(pre["validate"]))
        train_keys = pre["train"] + free_keys[:n_train_free]
        val_keys = pre["validate"] + free_keys[n_train_free:n_train_free + n_val_free]
        test_keys = pre["test"] + free_keys[n_train_free + n_val_free:]
        for split_name, keys in (("train", train_keys), ("validate", val_keys), ("test", test_keys)):
            for k in keys:
                assigned_split[k] = split_name

        assert not (set(train_keys) & set(val_keys))
        assert not (set(train_keys) & set(test_keys))
        assert not (set(val_keys) & set(test_keys))

        for k in train_keys:
            train_groups_global.add(k)
            for f in real_groups[k]:
                splits["train"].append((f, cls))
        for k in val_keys:
            val_groups_global.add(k)
            for f in real_groups[k]:
                splits["validate"].append((f, cls))
        for k in test_keys:
            test_groups_global.add(k)
            for f in real_groups[k]:
                splits["test"].append((f, cls))

    # Globalna weryfikacja rozłączności grup ponad wszystkimi klasami
    if (train_groups_global & val_groups_global) or (train_groups_global & test_groups_global) or (val_groups_global & test_groups_global):
        overlap = (train_groups_global & val_groups_global) | (train_groups_global & test_groups_global) | (val_groups_global & test_groups_global)
        raise RuntimeError(f"Wykryto przeciek kluczy grup między splitami: {sorted(overlap)}")

    return splits


SPLIT_MANIFEST_NAME = "split_manifest.json"


def largest_remainder_quotas(n: int, ratios) -> Tuple[int, int, int]:
    """Kwoty (train, validate, test) sumujące się do n, metoda największej reszty (L14).
    Przy n >= 3 każdy split dostaje co najmniej 1 grupę (kosztem największego)."""
    raw = [n * float(r) / float(sum(ratios)) for r in ratios]
    q = [int(x) for x in raw]
    order = sorted(range(3), key=lambda i: (-(raw[i] - q[i]), i))
    for i in order[: n - sum(q)]:
        q[i] += 1
    if n >= 3:
        for i in range(3):
            if q[i] == 0:
                j = max(range(3), key=lambda k: q[k])
                q[j] -= 1
                q[i] += 1
    return q[0], q[1], q[2]


def write_split_manifest(output_dir: Path, files: List[Dict], ratios, seed: int, quota_mode: str = "floor") -> Path:
    """Audyt M5: zapisuje dataset_encoded/split_manifest.json, jedyne źródło prawdy o podziale."""
    import json
    manifest = {
        "version": 1,
        "seed": seed,
        "ratios": list(ratios),
        "drive_map_sha256": drive_map_sha256(),
        "files": sorted(files, key=lambda f: (f["split"], f["file"])),
    }
    if quota_mode != "floor":  # domyślny tryb nie zmienia manifestu (hash bit w bit jak dotąd)
        manifest["quota_mode"] = quota_mode
    path = Path(output_dir) / SPLIT_MANIFEST_NAME
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def split_manifest_sha256(encoded_dir: Path = OUTPUT_DIR) -> str:
    import hashlib
    return hashlib.sha256((Path(encoded_dir) / SPLIT_MANIFEST_NAME).read_bytes()).hexdigest()


def load_split_manifest(encoded_dir: Path = OUTPUT_DIR, expected_sha256: Optional[str] = None) -> Dict:
    """Wczytuje manifest. Gdy podano expected_sha256 (np. z checkpointu), rozbieżność to błąd."""
    import json
    path = Path(encoded_dir) / SPLIT_MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"Brak {path}: przeenkoduj zbiór (ml/hdd_audio_encoder.py).")
    if expected_sha256 is not None:
        actual = split_manifest_sha256(encoded_dir)
        if actual != expected_sha256:
            raise ValueError(
                f"Manifest splitu {path} ({actual[:12]}) różni się od użytego przy treningu "
                f"({expected_sha256[:12]}): split testowy modelu nie jest znany."
            )
    return json.loads(path.read_text(encoding="utf-8"))


def check_checkpoint_manifest(ckpt, encoded_dir: Path, name: str = "checkpoint") -> Optional[str]:
    """Hash manifestu z checkpointu == manifest zbioru (ValueError przy rozbieżności); brak hasha = ostrzeżenie."""
    expected = ckpt.get("split_manifest_sha256") if isinstance(ckpt, dict) else None
    if expected:
        load_split_manifest(encoded_dir, expected_sha256=expected)
        return expected
    print(f"[OSTRZEŻENIE] {name}: brak split_manifest_sha256, validate/test mogą zawierać nagrania treningowe.")
    return None


def manifest_split_files(split: str, categorized_dir: Path = INPUT_DIR, encoded_dir: Path = OUTPUT_DIR,
                         expected_sha256: Optional[str] = None) -> List[Tuple[Path, str]]:
    """Pliki źródłowe (ścieżka w dataset_categorized/, klasa) danego splitu według manifestu."""
    manifest = load_split_manifest(encoded_dir, expected_sha256)
    return [(Path(categorized_dir) / f["file"], f["class"]) for f in manifest["files"] if f["split"] == split]


AUGMENTED_TRAIN_LABELS = ("scratching", "beeping")
N_PITCH_VARIANTS = 2


def output_name_prefixes(fpath: Path, label: str, is_train: bool) -> List[str]:
    """Prefiksy nazw tensorów {prefiks}_chunkNNN.npy, które encode_file_to_dir zapisze dla danego nagrania."""
    stem = Path(fpath).stem
    prefixes = [stem]
    if is_train and label in AUGMENTED_TRAIN_LABELS:
        prefixes += [f"{stem}_v{i}" for i in range(1, N_PITCH_VARIANTS + 1)]
    return prefixes


def find_output_name_collisions(splits: Dict[str, List[Tuple[Path, str]]]) -> Dict[str, List[str]]:
    """
    Audyt L18: dwa różne nagrania, które w tym samym katalogu split/klasa dałyby te same nazwy
    {stem}{_vN}_chunkNNN.npy (ten sam stem z innym rozszerzeniem lub podkatalogiem, albo stem równy
    'inny_stem_v1' przy augmentacji), nadpisałyby sobie tensory. Zwraca {split/klasa/prefiks: [pliki]}.
    """
    owners: Dict[Tuple[str, str, str], List[str]] = {}
    for split_name, file_tuples in splits.items():
        is_train = split_name == "train"
        for fpath, label in file_tuples:
            for prefix in output_name_prefixes(fpath, label, is_train):
                owners.setdefault((split_name, label, prefix), []).append(str(fpath))
    return {"/".join(k): sorted(set(v)) for k, v in owners.items() if len(set(v)) > 1}


def encode_file_to_dir(fpath: Path, label: str, out_class_dir: Path, is_train: bool) -> int:
    """
    Koduje jedno nagranie do tensorów .npy w out_class_dir i zwraca ich liczbę.
    Tryb treningowy: okna z overlapem 1.5 s oraz pitch-shift ±1.5 półtonu dla 'scratching' i 'beeping'.
    Tryb ewaluacyjny: okna bez overlapu, bez augmentacji.
    """
    out_class_dir.mkdir(parents=True, exist_ok=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr = librosa.load(str(fpath), sr=TARGET_SR, mono=True)
    except Exception as e:
        raise RuntimeError(f"Błąd odczytu {fpath}: {type(e).__name__}: {e}") from e

    audio_variants = [y]

    # Augmentacja audio WYŁĄCZNIE w zbiorze treningowym dla klas mniejszościowych
    # (bez pitch_shift dla 'normal', aby zachować fizyczną dokładność częstotliwości RPM 90/120 Hz)
    if is_train and label in AUGMENTED_TRAIN_LABELS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5)
                y_down = librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.5)
            audio_variants.extend([y_up, y_down])
        except Exception as e:
            print(f"[Ostrzeżenie] Błąd pitch_shift dla {fpath.name}: {e}")

    count = 0
    for v_idx, y_var in enumerate(audio_variants):
        var_tag = f"_v{v_idx}" if v_idx > 0 else ""
        chunks = slice_waveform(y_var, sr, is_train=is_train)
        if v_idx == 0 and not chunks:
            print(f"[Ostrzeżenie] Pominięto plik ciszy (0 ramek >= 0.002 RMS): {fpath.name}")

        for c_idx, chunk in enumerate(chunks):
            tensor = encode_audio_chunk(chunk, sr=sr, tensor_format="tf")
            np.save(out_class_dir / f"{fpath.stem}{var_tag}_chunk{c_idx:03d}.npy", tensor)
            count += 1
    return count


def process_dataset(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    quota_mode: str = "floor",
):
    """Enkoduje zbiór danych do plików .npy."""
    assert_safe_output_dir(output_dir, input_dir)
    # Podział liczymy przed kasowaniem: błąd mapy dysków nie może zostawić pustego dataset_encoded/.
    splits = split_files(input_dir, ratios, quota_mode=quota_mode)
    collisions = find_output_name_collisions(splits)
    if collisions:
        raise ValueError(f"Kolizje nazw tensorów .npy (nadpisałyby się): {collisions}")
    final_dir, output_dir = output_dir, output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists():
        shutil.rmtree(output_dir)

    print("=== PODZIAŁ PLIKÓW ŹRÓDŁOWYCH (ZERO DATA LEAKAGE) ===")
    for split_name, flist in splits.items():
        by_cls = {}
        for _, lbl in flist:
            by_cls[lbl] = by_cls.get(lbl, 0) + 1
        print(f"  {split_name:8s} ({len(flist):2d} plików): {by_cls}")

    chunk_counts = {k: {} for k in splits.keys()}
    drive_map = load_drive_map()
    manifest_files = []

    for split_name, file_tuples in splits.items():
        is_train = (split_name == "train")
        for fpath, label in tqdm(file_tuples, desc=f"Generowanie [{split_name.upper()}]"):
            n = encode_file_to_dir(fpath, label, output_dir / split_name / label, is_train=is_train)
            chunk_counts[split_name][label] = chunk_counts[split_name].get(label, 0) + n
            manifest_files.append({
                "file": f"{label}/{fpath.name}", "class": label, "split": split_name,
                "group_key": resolve_group_key(fpath, label, drive_map), "n_tensors": n,
            })

    write_split_manifest(output_dir, manifest_files, ratios=ratios, seed=RANDOM_SEED, quota_mode=quota_mode)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    output_dir.rename(final_dir)

    print("\n=== PODSUMOWANIE WYGENEROWANYCH TENSORÓW .NPY ===")
    for split_name, counts in chunk_counts.items():
        total = sum(counts.values())
        print(f"  Split: {split_name:8s} -> {total:4d} tensorów: {counts}")


if __name__ == "__main__":
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "ml") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "ml"))

    parser = argparse.ArgumentParser(description="Enkoder audio do tensorów .npy (ADR-001).")
    parser.add_argument("--input-dir", type=str, default=str(INPUT_DIR), help="Katalog wejściowy dataset_categorized")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Katalog wyjściowy dataset_encoded")
    parser.add_argument("--quota-mode", choices=["floor", "largest_remainder"], default="floor",
                        help="L14: kwoty grup; largest_remainder zmienia podział (tylko przy pełnej regeneracji + CV)")
    args = parser.parse_args()

    process_dataset(input_dir=Path(args.input_dir), output_dir=Path(args.output_dir), quota_mode=args.quota_mode)
