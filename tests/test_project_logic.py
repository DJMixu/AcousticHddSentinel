"""
Kompaktowy tester integralności i logiki projektu AcousticHddSentinel.
Działa w czystym Pythonie (standardowa biblioteka), weryfikując:
1. Składnię i AST wszystkich modułów Python.
2. Niezmiennik ADR-001: brak Data Leakage (podział na poziomie plików źródłowych).
3. Niezmiennik ADR-001: stały kształt tensorów (128, 259, 3) oraz format float32 (<f4).
4. Integralność zbioru surowego (pliki WAV, nagłówki RIFF).
5. Spójność mapowania klas i artefaktów treningowych.
"""

import argparse
import ast
import hashlib
import json
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

def parse_npy_header(filepath: Path):
    """
    Parsuje nagłówek pliku .npy w czystym Pythonie bez użycia biblioteki numpy.
    Format nagłówka NPY:
    - 6 bajtów: magic string b'\\x93NUMPY'
    - 1 bajt: major version (zwykle 1, 2 lub 3)
    - 1 bajt: minor version (zwykle 0)
    - 2 bajty (dla v1) lub 4 bajty (dla v2): długość nagłówka (header_len)
    - header_len bajtów: słownik Pythona w formacie tekstowym
    """
    with open(filepath, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Niepoprawny nagłówek NPY w {filepath}")
        major, minor = struct.unpack("BB", f.read(2))
        if major == 1:
            h_len = struct.unpack("<H", f.read(2))[0]
        else:
            h_len = struct.unpack("<I", f.read(4))[0]
        header_str = f.read(h_len).decode("latin1").strip()
        
        # Ekstrakcja shape i descr za pomocą regex
        shape_match = re.search(r"'shape':\s*\(([^)]+)\)", header_str)
        descr_match = re.search(r"'descr':\s*'([^']+)'", header_str)
        fortran_match = re.search(r"'fortran_order':\s*(True|False)", header_str)
        
        shape = tuple(int(dim.strip()) for dim in shape_match.group(1).split(",") if dim.strip()) if shape_match else None
        descr = descr_match.group(1) if descr_match else None
        fortran_order = (fortran_match.group(1) == "True") if fortran_match else None
        
        return shape, descr, fortran_order


def _write_minimal_npy(filepath: Path, payload_bytes: bytes) -> None:
    """Zapisuje minimalny poprawny plik .npy (float32, kształt (1, 1, 1) lub surowy rekord) w czystym Pythonie."""
    header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (128, 259, 3), }"
    # Wyrównanie długości nagłówka (10 + len(header)) do wielokrotności 64 bajtów
    pad_len = (64 - ((10 + len(header_dict) + 1) % 64)) % 64
    header_bytes = (header_dict + (" " * pad_len) + "\n").encode("latin1")
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(b"\x93NUMPY")
        f.write(struct.pack("BB", 1, 0))
        f.write(struct.pack("<H", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload_bytes)


def verify_dataset_md5_disjointness(dataset_dir: Path) -> Dict[str, int]:
    """
    Bezwzględna kontrola rozłączności hashy MD5 tensorów .npy między splitami train, validate i test.
    Wymaga 0 wspólnych sum MD5 między dowolną parą splitów.
    """
    splits = ("train", "validate", "test")
    md5_to_paths: Dict[str, Dict[str, list]] = {s: {} for s in splits}
    total_counts: Dict[str, int] = {s: 0 for s in splits}

    for split in splits:
        split_dir = Path(dataset_dir) / split
        if not split_dir.exists():
            continue
        for npy_file in sorted(split_dir.rglob("*.npy")):
            total_counts[split] += 1
            digest = hashlib.md5(npy_file.read_bytes()).hexdigest()
            md5_to_paths[split].setdefault(digest, []).append(str(npy_file.relative_to(dataset_dir)))

    pairs = [("train", "validate"), ("train", "test"), ("validate", "test")]
    overlaps = []
    for s1, s2 in pairs:
        shared = set(md5_to_paths[s1].keys()) & set(md5_to_paths[s2].keys())
        if shared:
            examples = [
                f"{h[:10]}: {md5_to_paths[s1][h][0]} == {md5_to_paths[s2][h][0]}"
                for h in sorted(shared)[:3]
            ]
            overlaps.append(f"{s1}<->{s2}: {len(shared)} duplikatów MD5 ({'; '.join(examples)})")

    if overlaps:
        raise AssertionError("MD5 DATA LEAKAGE między splitami: " + " | ".join(overlaps))

    return {s: len(md5_to_paths[s]) for s in splits}


def test_md5_disjointness_on_temp_dir() -> None:
    """Test jednostkowy kontroli MD5 na małym tymczasowym katalogu (0 duplikatów vs wykrycie przecieku)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        ds_dir = Path(tmp_dir) / "dataset_encoded"
        for idx, split in enumerate(["train", "validate", "test"]):
            for j in range(2):
                payload = struct.pack("<ff", float(idx * 10 + j), float(j + 1))
                _write_minimal_npy(ds_dir / split / "clicking" / f"sample_{idx}_{j}.npy", payload)

        # 1. Rozłączne splity muszą przejść bez błędu
        unique_counts = verify_dataset_md5_disjointness(ds_dir)
        assert unique_counts == {"train": 2, "validate": 2, "test": 2}, f"Nieoczekiwane liczniki: {unique_counts}"

        # 2. Identyczny tensor MD5 między train a test musi zostać zablokowany przez AssertionError
        dup_payload = struct.pack("<ff", 999.0, 123.0)
        _write_minimal_npy(ds_dir / "train" / "normal" / "dup_a.npy", dup_payload)
        _write_minimal_npy(ds_dir / "test" / "clicking" / "dup_b.npy", dup_payload)

        raised = False
        try:
            verify_dataset_md5_disjointness(ds_dir)
        except AssertionError:
            raised = True
        assert raised, "verify_dataset_md5_disjointness nie wykryło duplikatu MD5 między train a test!"


def run_tests(dataset_dir: Path = PROJECT_ROOT / "dataset_encoded", unit_only: bool = False):
    print("=" * 70)
    print("KRÓTKI TEST INTEGRALNOŚCI PROJEKTU (ACOUSTIC HDD SENTINEL)")
    print("=" * 70)

    passed_tests = 0
    total_tests = 2 if unit_only else 6

    # -------------------------------------------------------------
    # TEST 1: Składnia i AST wszystkich skryptów Python
    # -------------------------------------------------------------
    print("\n[TEST 1/6] Walidacja składniowa AST modułów Python...")
    scripts = []
    for folder in ("ml", "tests", "scripts"):
        folder_path = PROJECT_ROOT / folder
        if folder_path.exists():
            scripts.extend(sorted(str(p.relative_to(PROJECT_ROOT)) for p in folder_path.glob("*.py")))
    required_core = [
        "ml/hdd_audio_encoder.py",
        "ml/model_cnn.py",
        "ml/train_cnn.py",
        "ml/prepare_audio_dataset.py",
        "ml/dataset_pytorch.py",
        "ml/export_model.py",
        "ml/hybrid_acoustic_sentinel.py",
    ]
    all_ast_ok = True
    for req in required_core:
        if req not in scripts:
            print(f"  [BŁĄD] Brak wymaganego modułu: {req}")
            all_ast_ok = False
    for s in scripts:
        p = PROJECT_ROOT / s
        if not p.exists():
            print(f"  [BŁĄD] Brak pliku: {s}")
            all_ast_ok = False
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=s)
            func_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            print(f"  - {s:45s} [OK] ({len(func_names)} funkcji)")
        except SyntaxError as e:
            print(f"  - {s:45s} [BŁĄD SKŁADNI]: {e}")
            all_ast_ok = False

    assert all_ast_ok, "Błąd składniowy lub brakujący moduł Python!"
    passed_tests += 1
    print("  -> Wynik Testu 1: ZDANY (Wszystkie skrypty poprawne syntaktycznie)")

    print("\n[UNIT TEST] Weryfikacja logiki rozłączności MD5 na tymczasowym katalogu...")
    test_md5_disjointness_on_temp_dir()
    print("  -> Wynik Testu Jednostkowego MD5: ZDANY (wykryto wstrzyknięty duplikat, przepuszczono czyste splity)")
    if unit_only:
        passed_tests += 1
        print("\n" + "=" * 70)
        print(f"PODSUMOWANIE (UNIT-ONLY): {passed_tests}/{total_tests} TESTÓW ZDANYCH")
        print("=" * 70)
        return

    # -------------------------------------------------------------
    # TEST 2: Niezmiennik ADR-001 — Brak Data Leakage (Nazwy + MD5)
    # -------------------------------------------------------------
    print(f"\n[TEST 2/6] Weryfikacja braku Data Leakage w podziale zbiorów ({dataset_dir})...")
    # Grupowanie identyczne z potokiem: klucz nagrania jak w dataloaderze (bez _chunk/_v/_aug/_pitch),
    # a następnie klucz grupy źródłowej jak w split_files() (np. freesound_<id>, sesje freesound).
    _root = Path(__file__).resolve().parent.parent
    for _p in (str(_root), str(_root / "ml")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from dataset_pytorch import extract_recording_key_from_npy
    from hdd_audio_encoder import load_drive_map, resolve_group_key
    drive_map = load_drive_map()  # zatwierdzona mapa nagranie -> dysk (brak pliku to błąd, audyt M4)
    splits = ["train", "validate", "test"]
    stems_per_split = {s: set() for s in splits}
    total_tensors = 0

    for split in splits:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            continue
        for npy_file in split_dir.rglob("*.npy"):
            total_tensors += 1
            # Format nazwy: <source_stem>[_v<k>]_chunk<idx>.npy -> klucz grupy nagrania źródłowego
            rec_key = extract_recording_key_from_npy(npy_file)
            # Sufiks ".wav" chroni klucze z kropką (np. "1.5TB") przed obcięciem przez Path.stem
            stems_per_split[split].add(resolve_group_key(Path(rec_key + ".wav"), npy_file.parent.name, drive_map))

    print(f"  - Unikalne nagrania źródłowe:")
    print(f"    * TRAIN:    {len(stems_per_split['train'])} nagrań")
    print(f"    * VALIDATE: {len(stems_per_split['validate'])} nagrań")
    print(f"    * TEST:     {len(stems_per_split['test'])} nagrań")

    # Przecięcia zbiorów źródłowych (powinny być puste)
    leak_train_val = stems_per_split["train"] & stems_per_split["validate"]
    leak_train_test = stems_per_split["train"] & stems_per_split["test"]
    leak_val_test = stems_per_split["validate"] & stems_per_split["test"]

    print(f"  - Przeciek nazw Train <-> Validate: {len(leak_train_val)} (oczekiwano 0)")
    print(f"  - Przeciek nazw Train <-> Test:     {len(leak_train_test)} (oczekiwano 0)")
    print(f"  - Przeciek nazw Val <-> Test:       {len(leak_val_test)} (oczekiwano 0)")

    assert len(leak_train_val) == 0, f"DATA LEAKAGE: {leak_train_val}"
    assert len(leak_train_test) == 0, f"DATA LEAKAGE: {leak_train_test}"
    assert len(leak_val_test) == 0, f"DATA LEAKAGE: {leak_val_test}"

    assert total_tensors > 0, f"Brak tensorów .npy w {dataset_dir}!"
    md5_counts = verify_dataset_md5_disjointness(dataset_dir)
    print(f"  - Unikalne hashe MD5 (.npy): {md5_counts} (0 wspólnych MD5 między splitami)")
    passed_tests += 1
    print("  -> Wynik Testu 2: ZDANY (Zero przecieku wycinków i hashy MD5 między zbiorami)")

    # -------------------------------------------------------------
    # TEST 3: Niezmiennik ADR-001 — Stały kształt tensora (128, 259, 3) i typ <f4
    # -------------------------------------------------------------
    print("\n[TEST 3/6] Weryfikacja kształtu i typu wszystkich wygenerowanych tensorów .npy...")
    target_shape = (128, 259, 3)
    target_dtype = "<f4"  # float32 little-endian
    
    checked_count = 0
    shape_errors = 0
    dtype_errors = 0

    for split in splits:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            continue
        for npy_file in split_dir.rglob("*.npy"):
            checked_count += 1
            shape, descr, fortran = parse_npy_header(npy_file)
            if shape != target_shape:
                shape_errors += 1
            if descr != target_dtype:
                dtype_errors += 1

    print(f"  - Zbadano plików .npy: {checked_count}")
    print(f"  - Błędne wymiary tensora: {shape_errors}")
    print(f"  - Błędne typy danych:    {dtype_errors}")
    assert checked_count > 0, "Brak plików .npy do weryfikacji!"
    assert shape_errors == 0, f"Wykryto {shape_errors} tensorów o złym kształcie!"
    assert dtype_errors == 0, f"Wykryto {dtype_errors} tensorów o złym typie!"
    passed_tests += 1
    print(f"  -> Wynik Testu 3: ZDANY (Wszystkie {checked_count} tensorów mają idealny kształt (128, 259, 3) float32)")

    # -------------------------------------------------------------
    # TEST 4: Integralność bazy źródłowej audio (data/raw)
    # -------------------------------------------------------------
    print("\n[TEST 4/6] Weryfikacja bazy surowych nagrań audio (data/raw)...")
    raw_dir = PROJECT_ROOT / "data" / "raw"
    audio_files = [p for p in raw_dir.rglob("*") if p.suffix.lower() in [".wav", ".mp3", ".flac", ".ogg"]]
    valid_audios = 0
    invalid_files = []
    for w in audio_files:
        if w.stat().st_size <= 44:
            invalid_files.append((str(w), "too_small"))
            continue
        with open(w, "rb") as f:
            buf = f.read(4096)
        header = buf[:12]
        ext = w.suffix.lower()
        is_wav = ext == ".wav" and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
        is_mp3 = ext == ".mp3" and (
            header[:3] == b"ID3"
            or any(
                buf[i] == 0xFF
                and (buf[i + 1] & 0xE0) == 0xE0
                and (buf[i + 1] & 0x18) != 0x08
                and (buf[i + 1] & 0x06) != 0x00
                for i in range(len(buf) - 1)
            )
        )
        is_flac = ext == ".flac" and header[:4] == b"fLaC"
        is_ogg = ext == ".ogg" and header[:4] == b"OggS"
        if is_wav or is_mp3 or is_flac or is_ogg:
            valid_audios += 1
        else:
            invalid_files.append((str(w), f"bad_header:{header[:4]!r}"))

    print(f"  - Znaleziono plików audio: {len(audio_files)}")
    print(f"  - Prawidłowe pliki audio: {valid_audios}")
    assert len(audio_files) > 0, "Brak surowych plików audio!"
    assert not invalid_files, f"Wykryto uszkodzone pliki audio: {invalid_files[:5]}"
    assert valid_audios == len(audio_files), "Wykryto uszkodzone pliki audio!"
    passed_tests += 1
    print("  -> Wynik Testu 4: ZDANY (Wszystkie surowe nagrania audio są sprawne)")

    # -------------------------------------------------------------
    # TEST 5: Spójność artefaktów modelu i mapowania klas
    # -------------------------------------------------------------
    print("\n[TEST 5/6] Weryfikacja artefaktów treningowych...")
    out_dir = PROJECT_ROOT / "training_output"
    classes_json_path = out_dir / "classes.json"
    model_path = out_dir / "best_hdd_cnn_model.pt"
    cm_path = out_dir / "confusion_matrix.png"
    curves_path = out_dir / "training_curves.png"

    assert classes_json_path.exists(), "Brak classes.json!"
    assert model_path.exists(), "Brak pliku wag modelu best_hdd_cnn_model.pt!"
    assert model_path.stat().st_size > 1_000_000, "Plik modelu jest zbyt mały!"
    assert cm_path.exists(), "Brak confusion_matrix.png!"
    assert curves_path.exists(), "Brak training_curves.png!"

    classes_data = json.loads(classes_json_path.read_text(encoding="utf-8"))
    print(f"  - Skonfigurowane klasy w modelu: {classes_data['classes']}")
    print(f"  - Kształt wejściowy zdefiniowany w JSON: {classes_data['input_shape']}")
    print(f"  - Rozmiar pliku wag modelu: {model_path.stat().st_size / (1024*1024):.2f} MB")
    
    assert classes_data["input_shape"] == [128, 259, 3]
    passed_tests += 1
    print("  -> Wynik Testu 5: ZDANY (Artefakty modelu i konfiguracja w 100% kompletne)")

    # -------------------------------------------------------------
    # TEST 6: Integralność struktury modułu mobilnego Android
    # -------------------------------------------------------------
    print("\n[TEST 6/6] Weryfikacja struktury modułu mobilnego Android...")
    android_dir = PROJECT_ROOT / "android"
    assert android_dir.exists(), "Brak katalogu android/!"

    required_android_files = [
        android_dir / "build.gradle.kts",
        android_dir / "settings.gradle.kts",
        android_dir / "gradlew",
        android_dir / "app" / "build.gradle.kts",
        android_dir / "app" / "src" / "main" / "AndroidManifest.xml",
        android_dir / "app" / "src" / "main" / "assets" / "best_hdd_cnn_model_int8.onnx",
        android_dir / "app" / "src" / "main" / "assets" / "classes.json",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "AcousticSentinelApp.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ml" / "AcousticClassifier.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ml" / "ClassificationResult.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "dsp" / "AudioPreprocessor.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "dsp" / "DspConstants.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "dsp" / "MelFilterBank.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "dsp" / "StftTransformer.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "dsp" / "SpectrogramImageSaver.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "audio" / "AudioRecorder.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "audio" / "AudioChunk.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ui" / "MainActivity.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ui" / "MainViewModel.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ui" / "DiagnosticAdapter.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "ui" / "DiagnosticUiState.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "data" / "DiagnosticDbHelper.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "data" / "DiagnosticRepository.java",
        android_dir / "app" / "src" / "main" / "java" / "com" / "acoustichddsentinel" / "data" / "DiagnosticModel.java",
        android_dir / "app" / "src" / "test" / "java" / "com" / "acoustichddsentinel" / "dsp" / "AudioPreprocessorTest.java",
        android_dir / "app" / "src" / "test" / "java" / "com" / "acoustichddsentinel" / "dsp" / "DspPhysicalGuardTest.java",
        android_dir / "app" / "src" / "test" / "java" / "com" / "acoustichddsentinel" / "audio" / "AudioRecorderDecimationTest.java",
    ]

    missing_files = [str(f) for f in required_android_files if not f.exists()]
    assert not missing_files, f"Brakujące pliki w module Android: {missing_files}"

    onnx_asset = android_dir / "app" / "src" / "main" / "assets" / "best_hdd_cnn_model_int8.onnx"
    assert onnx_asset.stat().st_size > 500_000, "Zasób ONNX INT8 w Android assets jest niekompletny!"

    # Weryfikacja bitowej synchronizacji MD5 między exported_models a android assets
    import hashlib
    exported_onnx = PROJECT_ROOT / "exported_models" / "best_hdd_cnn_model_int8.onnx"
    assert exported_onnx.exists(), "Brak modelu exported_models/best_hdd_cnn_model_int8.onnx!"

    hash_exported = hashlib.md5(exported_onnx.read_bytes()).hexdigest()
    hash_asset = hashlib.md5(onnx_asset.read_bytes()).hexdigest()
    assert hash_exported == hash_asset, (
        f"Niezgodność sumy kontrolnej MD5 między exported_models a android assets! "
        f"({hash_exported} != {hash_asset})"
    )

    print(f"  - Moduł Android: {android_dir} [KOMPLETNY]")
    print(f"  - Model ONNX INT8 w assets: {onnx_asset.stat().st_size / (1024*1024):.2f} MB")
    print(f"  - Sprawdzono kluczowych plików Android: {len(required_android_files)}/{len(required_android_files)}")
    passed_tests += 1
    print("  -> Wynik Testu 6: ZDANY (Moduł aplikacji mobilnej w 100% zintegrowany i gotowy do pracy)")

    print("\n" + "=" * 70)
    print(f"PODSUMOWANIE: {passed_tests}/{total_tests} TESTÓW ZDANYCH POMYŚLNIE (100% SUKCES)")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test integralności projektu AcousticHddSentinel.")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"), help="Ścieżka do dataset_encoded")
    parser.add_argument("--unit-only", action="store_true", help="Uruchom tylko walidację AST i test jednostkowy MD5 w katalogu tymczasowym")
    args = parser.parse_args()
    run_tests(dataset_dir=Path(args.dataset_dir), unit_only=args.unit_only)
