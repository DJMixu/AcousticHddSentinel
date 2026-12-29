#!/usr/bin/env python3
"""
export_model.py — Kompleksowy eksport modelu PyTorch (AcousticHddSentinelCNN)
do formatów produkcyjnych dla aplikacji mobilnych (Android / iOS / Embedded):
1. ONNX FP32 (.onnx) z dynamiczną osią batcha
2. ONNX INT8 (.onnx) skwantyzowany statycznie w formacie QDQ (kompatybilny z ORT Mobile 1.17.1)
3. TorchScript / PyTorch Mobile (.ptl / .pt)
4. Metadane DSP i etykiety klas (classes.json, model_card.json)
5. Obowiązkowa weryfikacja numeryczna: PyTorch vs ONNX FP32 oraz ONNX INT8 QDQ vs ONNX FP32
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from ml.model_cnn import AcousticHddSentinelCNN
from ml.hdd_audio_encoder import (
    TARGET_SR,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
    FMIN,
    FMAX,
    CHUNK_DURATION,
    SPLIT_MANIFEST_NAME,
    split_manifest_sha256,
)

# Próg werdyktu aplikacji: P(fault) = 1 - P(normal) >= 0.70 (MainViewModel.java, ml/app_parity.py).
APP_FAULT_THRESHOLD = 0.70


def _find_git_common_root() -> Optional[Path]:
    """Zwraca katalog główny repozytorium (również dla git worktree), jeśli dostępny."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        common_dir = Path(res.stdout.strip())
        if not common_dir.is_absolute():
            common_dir = (PROJECT_ROOT / common_dir).resolve()
        return common_dir.parent
    except Exception:
        return None


def _resolve_input_path(path_str: str) -> Path:
    """Rozwiązuje ścieżkę względem CWD, PROJECT_ROOT lub głównego repozytorium (worktree fallback)."""
    p = Path(path_str)
    if p.exists():
        return p.resolve()
    p_proj = PROJECT_ROOT / path_str
    if p_proj.exists():
        return p_proj.resolve()
    common_root = _find_git_common_root()
    if common_root is not None:
        p_common = common_root / path_str
        if p_common.exists():
            return p_common.resolve()
    return p_proj


def _load_npy_as_nchw(sample_path: Path) -> np.ndarray:
    """Wczytuje czysty tensor .npy bez SpecAugment i konwertuje do (1, 3, 128, 259) float32."""
    arr = np.load(sample_path).astype(np.float32)
    if arr.shape == (128, 259, 3):
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.shape == (3, 128, 259):
        pass
    elif arr.shape == (1, 3, 128, 259):
        return np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"Nieoczekiwany kształt tensora kalibracyjnego {sample_path}: {arr.shape}")
    return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)


class HddValidationCalibrationReader(CalibrationDataReader):
    """
    Deterministyczny czytnik czystych tensorów walidacyjnych z dataset_encoded/validate (bez SpecAugment).
    Równomiernie wybiera próbki ze wszystkich podkatalogów klasowych.
    """

    def __init__(
        self,
        calibration_dir: Path,
        input_name: str = "input_audio_tensor",
        max_samples: int = 128,
    ):
        self.calibration_dir = Path(calibration_dir)
        self.input_name = input_name
        if not self.calibration_dir.exists() or not self.calibration_dir.is_dir():
            raise FileNotFoundError(
                f"Nie znaleziono katalogu kalibracyjnego dla kwantyzacji QDQ: {self.calibration_dir}"
            )

        # Zbierz deterministycznie próbki per podkatalog klasy, aby kalibracja była zrównoważona
        class_dirs = sorted([d for d in self.calibration_dir.iterdir() if d.is_dir()])
        selected: List[Path] = []
        if class_dirs:
            per_class_files = {d.name: sorted(d.glob("*.npy")) for d in class_dirs}
            per_class_files = {k: v for k, v in per_class_files.items() if v}
            if per_class_files:
                quota = max(1, max_samples // len(per_class_files))
                leftovers: List[Path] = []
                for cls_name in sorted(per_class_files.keys()):
                    files = per_class_files[cls_name]
                    if len(files) <= quota:
                        selected.extend(files)
                    else:
                        indices = np.linspace(0, len(files) - 1, num=quota, dtype=int)
                        chosen_set = set(indices.tolist())
                        selected.extend(files[i] for i in indices)
                        leftovers.extend(files[i] for i in range(len(files)) if i not in chosen_set)
                if len(selected) < max_samples and leftovers:
                    need = max_samples - len(selected)
                    step = max(1, len(leftovers) // need)
                    selected.extend(leftovers[::step][:need])
        if not selected:
            all_files = sorted(self.calibration_dir.rglob("*.npy"))
            if len(all_files) > max_samples:
                indices = np.linspace(0, len(all_files) - 1, num=max_samples, dtype=int)
                selected = [all_files[i] for i in indices]
            else:
                selected = all_files

        if not selected:
            raise FileNotFoundError(
                f"Brak plików .npy w katalogu kalibracyjnym: {self.calibration_dir}"
            )

        self.samples: List[Path] = selected[:max_samples]
        self._iter_idx = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self._iter_idx >= len(self.samples):
            return None
        sample_path = self.samples[self._iter_idx]
        self._iter_idx += 1
        return {self.input_name: _load_npy_as_nchw(sample_path)}

    def rewind(self) -> None:
        self._iter_idx = 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_copy_with_verify(src: Path, dst: Path) -> str:
    """Kopiuje plik atomowo (tmp + os.replace) i weryfikuje sumę SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_hash = _sha256_file(src)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    dst_hash = _sha256_file(dst)
    if dst_hash != src_hash:
        raise RuntimeError(f"Niezgodność SHA-256 po skopiowaniu {src} -> {dst}: {src_hash} != {dst_hash}")
    return dst_hash


def _collect_ood_matmul_exclusions(onnx_model_path: str) -> List[str]:
    """
    Wykrywa węzły MatMul należące do głowicy SMPC i bramki OOD
    (wszystkie węzły MatMul poza główną warstwą gęstą dense_features),
    aby pozostawić operacje podobieństwa cosinusowego w precyzji FP32.
    """
    model = onnx.load(onnx_model_path)
    excluded: List[str] = []
    for node in model.graph.node:
        if node.op_type == "MatMul" and "dense_features" not in node.name:
            excluded.append(node.name)
    return excluded


MAX_ONNX_IR_VERSION = 9  # onnxruntime-android 1.17.1 (LegacyCnnDetector ładuje też FP32 jako fallback)
ANDROID_SYNC_FILES = ("best_hdd_cnn_model.onnx", "best_hdd_cnn_model_int8.onnx", "classes.json", "model_card.json")
DEFAULT_CLASS_NAMES = ["beeping", "clicking", "normal", "scratching"]


def _constrain_onnx_for_mobile(onnx_path: Path) -> "onnx.ModelProto":
    """
    Usuwa nieużywane domeny opset_import (np. ai.onnx.ml opset 5, którego nie zna ORT Android 1.17.1)
    i ogranicza IR do MAX_ONNX_IR_VERSION. Stosowane do FP32 i INT8 (audyt L20).
    """
    graph = onnx.load(str(onnx_path))
    used_domains = {n.domain for n in graph.graph.node}
    used_domains.add("")  # Domyślna domena ONNX jest zawsze wymagana
    kept_opsets = [op for op in graph.opset_import if op.domain in used_domains]
    del graph.opset_import[:]
    graph.opset_import.extend(kept_opsets)
    if graph.ir_version > MAX_ONNX_IR_VERSION:
        graph.ir_version = MAX_ONNX_IR_VERSION
    onnx.checker.check_model(graph)
    onnx.save(graph, str(onnx_path))
    return graph


def _read_classes_json(classes_path: Path) -> Optional[List[str]]:
    """Czyta classes.json ({"0": "beeping", ...}, {"classes": [...]} albo listę). None, gdy pliku brak."""
    if not classes_path.is_file():
        return None
    with open(classes_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)
    if isinstance(class_map, list):
        return [str(c) for c in class_map]
    if isinstance(class_map, dict):
        if "classes" in class_map and isinstance(class_map["classes"], list):
            return [str(c) for c in class_map["classes"]]
        try:
            sorted_classes = sorted(
                class_map.items(),
                key=lambda x: int(x[0]) if x[0].isdigit() else int(x[1]),
            )
            return [k if not k.isdigit() else v for k, v in sorted_classes]
        except Exception:
            return list(class_map.keys())
    raise ValueError(f"Nieobsługiwany format {classes_path}")


def resolve_class_names(checkpoint: Any, classes_path: Path) -> List[str]:
    """Audyt L19: klasy z checkpoint["classes"]; classes.json musi się z nimi zgadzać."""
    json_names = _read_classes_json(classes_path)
    ckpt_names = None
    if isinstance(checkpoint, dict) and checkpoint.get("classes") is not None:
        ckpt_names = [str(c) for c in checkpoint["classes"]]
    if ckpt_names is not None and json_names is not None and ckpt_names != json_names:
        raise ValueError(
            f"Klasy w checkpoincie {ckpt_names} różnią się od {classes_path}: {json_names}"
        )
    names = ckpt_names or json_names
    if names is None:
        print(f"  [Ostrzeżenie] Brak klas w checkpoincie i w {classes_path}; przyjęto {DEFAULT_CLASS_NAMES}.")
        names = list(DEFAULT_CLASS_NAMES)
    return names


def collect_eval_files(eval_dir: Optional[Path]) -> List[Path]:
    """Audyt M9: brak eval_dir albo brak .npy to błąd (wcześniej cichy fallback na próbki kalibracyjne z train)."""
    if eval_dir is None:
        raise ValueError("eval_dir jest wymagany do weryfikacji INT8/FP32/TorchScript (rozłączny zbiór validate).")
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Nie znaleziono katalogu weryfikacyjnego eval_dir: {eval_dir}")
    files = sorted(eval_dir.rglob("*.npy"))
    if not files:
        raise FileNotFoundError(f"Brak plików .npy w katalogu weryfikacyjnym eval_dir: {eval_dir}")
    return files


def find_split_manifest_dir(data_dir: Path) -> Optional[Path]:
    """Katalog z split_manifest.json: sam data_dir albo jego rodzic (dataset_encoded/train -> dataset_encoded)."""
    for d in (Path(data_dir), Path(data_dir).parent):
        if (d / SPLIT_MANIFEST_NAME).is_file():
            return d
    return None


def check_split_manifest_provenance(expected_sha: Optional[str], data_dirs: Dict[str, Path]) -> Dict[str, Any]:
    """
    TODO L23-24: split_manifest.json katalogów kalibracji/ewaluacji musi zgadzać się z proweniencją checkpointu.
    Rozbieżność albo brak manifestu przy znanym hashu to błąd. Checkpoint bez pola: ostrzeżenie.
    Zwraca {nazwa: {"dir", "manifest", "sha256"}} z pełnymi ścieżkami.
    """
    info: Dict[str, Any] = {}
    for name, d in data_dirs.items():
        mdir = find_split_manifest_dir(d)
        info[name] = {
            "dir": str(Path(d).resolve()),
            "manifest": str((mdir / SPLIT_MANIFEST_NAME).resolve()) if mdir else None,
            "sha256": split_manifest_sha256(mdir) if mdir else None,
        }
    if not expected_sha:
        print("  [Ostrzeżenie] Checkpoint nie zawiera split_manifest_sha256: nie można sprawdzić, "
              "czy katalogi kalibracji/ewaluacji pochodzą z podziału użytego w treningu.")
        return info
    for name, rec in info.items():
        if rec["sha256"] is None:
            raise ValueError(
                f"Brak {SPLIT_MANIFEST_NAME} dla {name}={rec['dir']} (szukano w katalogu i jego rodzicu), "
                f"a checkpoint wymaga split_manifest_sha256={expected_sha}."
            )
        if rec["sha256"] != expected_sha:
            raise ValueError(
                f"Niezgodny split_manifest_sha256 dla {name}={rec['dir']}: manifest {rec['manifest']} ma "
                f"{rec['sha256']}, checkpoint ma {expected_sha}. Katalog pochodzi z innego podziału danych."
            )
    return info


def int8_verdict_parity(
    fp32_probs: np.ndarray,
    int8_probs: np.ndarray,
    normal_idx: int,
    threshold: float = APP_FAULT_THRESHOLD,
) -> Dict[str, Any]:
    """
    Porównanie werdyktu aplikacji FP32 vs INT8: P(fault) = 1 - P(normal) >= threshold.
    Wejścia: (N, C) prawdopodobieństwa. Zwraca liczbę i odsetek zmienionych werdyktów oraz max |dP(fault)|.
    """
    fp32_probs = np.asarray(fp32_probs, dtype=np.float64).reshape(-1, np.shape(fp32_probs)[-1])
    int8_probs = np.asarray(int8_probs, dtype=np.float64).reshape(-1, np.shape(int8_probs)[-1])
    if fp32_probs.shape != int8_probs.shape or fp32_probs.shape[0] == 0:
        raise ValueError(f"Niezgodne/puste kształty FP32 {fp32_probs.shape} vs INT8 {int8_probs.shape}")
    pf_fp32 = 1.0 - fp32_probs[:, normal_idx]
    pf_int8 = 1.0 - int8_probs[:, normal_idx]
    flips = int(np.sum((pf_fp32 >= threshold) != (pf_int8 >= threshold)))
    n = int(fp32_probs.shape[0])
    return {
        "n": n,
        "verdict_flips": flips,
        "verdict_flip_rate": flips / n,
        "max_abs_pfault_diff": float(np.max(np.abs(pf_fp32 - pf_int8))),
        "threshold": float(threshold),
    }


def check_int8_verdict_gates(parity: Dict[str, Any], max_verdict_flip_rate: float, max_int8_prob_diff: float) -> None:
    """Rzuca RuntimeError, gdy zmiana werdyktu lub max |dP(fault)| INT8 vs FP32 przekracza bramki."""
    if parity["verdict_flip_rate"] > max_verdict_flip_rate:
        raise RuntimeError(
            f"INT8 zmienia werdykt aplikacji (P(fault) >= {parity['threshold']:.2f}) na "
            f"{parity['verdict_flips']}/{parity['n']} oknach ({parity['verdict_flip_rate'] * 100:.2f}%), "
            f"dozwolone <= {max_verdict_flip_rate * 100:.2f}%"
        )
    if parity["max_abs_pfault_diff"] > max_int8_prob_diff:
        raise RuntimeError(
            f"Max |P_INT8(fault) - P_FP32(fault)| = {parity['max_abs_pfault_diff']:.4f} > {max_int8_prob_diff:.4f}"
        )


def _evenly_spaced(items: List[Path], n: int) -> List[Path]:
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, num=n, dtype=int)
    return [items[i] for i in idx]


def export_pipeline(
    weights_path: str = "training_output/best_hdd_cnn_model.pt",
    output_dir: str = "exported_models",
    classes_path: str = "training_output/classes.json",
    calibration_dir: str = "dataset_encoded/train",
    eval_dir: Optional[str] = "dataset_encoded/validate",
    max_calib_samples: int = 128,
    min_argmax_agreement: float = 0.95,
    max_fp32_prob_diff: float = 1e-4,
    max_int8_prob_diff: float = 0.1,
    max_verdict_flip_rate: float = 0.01,
    max_parity_samples: int = 32,
    sync_android: bool = False,
) -> Dict[str, Any]:
    """
    Eksport do katalogu tymczasowego obok output_dir, weryfikacja, a dopiero potem os.replace
    do output_dir (audyt M9). Błąd weryfikacji zostawia output_dir bez zmian.
    """
    resolved_weights = _resolve_input_path(weights_path)
    if not resolved_weights.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wag PyTorch: {weights_path} (szukano: {resolved_weights})")

    resolved_classes = _resolve_input_path(classes_path)
    resolved_calib = _resolve_input_path(calibration_dir)
    resolved_eval = _resolve_input_path(eval_dir) if eval_dir else None
    eval_files = collect_eval_files(resolved_eval)
    if resolved_eval.is_relative_to(resolved_calib) or resolved_calib.is_relative_to(resolved_eval):
        raise ValueError(f"eval_dir {resolved_eval} pokrywa się z calibration_dir {resolved_calib}")

    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    print("=" * 70)
    print("📦 ROZPOCZĘCIE EKSPORTU MODELU ACOUSTIC HDD SENTINEL DLA APLIKACJI")
    print(f"Wagi źródłowe: {resolved_weights}")
    print(f"Katalog kalibracji (QDQ): {resolved_calib}")
    print(f"Katalog walidacji (FP32 vs INT8): {resolved_eval} ({len(eval_files)} plików .npy)")
    print(f"Katalog wyjściowy: {out_path}")
    print("=" * 70)

    # 1-2. Bezpieczne załadowanie checkpointu (CPU, weights_only=True) i klas (checkpoint == classes.json)
    device = torch.device("cpu")
    checkpoint = torch.load(str(resolved_weights), map_location=device, weights_only=True)
    class_names = resolve_class_names(checkpoint, resolved_classes)
    print(f"📋 Wykryte klasy ({len(class_names)}): {class_names}")
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    split_manifest_sha = checkpoint.get("split_manifest_sha256") if isinstance(checkpoint, dict) else None
    data_provenance = check_split_manifest_provenance(
        split_manifest_sha, {"calibration_dir": resolved_calib, "eval_dir": resolved_eval}
    )
    if "normal" not in class_names:
        raise ValueError(f"Brak klasy 'normal' w {class_names}: nie można policzyć P(fault) = 1 - P(normal).")

    use_smpc = bool(checkpoint.get("use_smpc", False)) if isinstance(checkpoint, dict) else False
    if isinstance(state_dict, dict) and "use_smpc_head" in state_dict:
        use_smpc = bool(state_dict["use_smpc_head"].item())

    smpc_subcenters = 3
    if isinstance(state_dict, dict) and "smpc_prototypes" in state_dict:
        proto_t = state_dict["smpc_prototypes"]
        if hasattr(proto_t, "ndim") and proto_t.ndim == 3:
            smpc_subcenters = int(proto_t.shape[1])

    model = AcousticHddSentinelCNN(
        num_classes=len(class_names),
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
    )
    model.load_state_dict(state_dict, strict=True)

    has_explicit_ood_key = isinstance(state_dict, dict) and ("use_open_set" in state_dict)
    if not has_explicit_ood_key:
        if (isinstance(checkpoint, dict) and checkpoint.get("open_set_calibrated", False)) or model.fault_prototypes.abs().sum() > 0:
            model.use_open_set.fill_(True)

    if bool(model.use_open_set.item()):
        print("🛡️ Aktywowano wbudowaną bramkę OOD Prototype Rejection (Open-Set Recognition).")

    model.eval()
    print(f"✅ Model PyTorch pomyślnie załadowany w trybie eval (CPU, smpc={bool(model.use_smpc_head.item())}, M={model.smpc_subcenters}).")

    out_path.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.staging_", dir=str(out_path.parent)))
    try:
        model_metadata = _export_and_verify(
            model=model,
            class_names=class_names,
            staging=staging,
            resolved_weights=resolved_weights,
            resolved_calib=resolved_calib,
            resolved_eval=resolved_eval,
            eval_files=eval_files,
            max_calib_samples=max_calib_samples,
            min_argmax_agreement=min_argmax_agreement,
            max_fp32_prob_diff=max_fp32_prob_diff,
            max_int8_prob_diff=max_int8_prob_diff,
            max_verdict_flip_rate=max_verdict_flip_rate,
            max_parity_samples=max_parity_samples,
            split_manifest_sha=split_manifest_sha,
            data_provenance=data_provenance,
            bias_provenance=bias_provenance_from_checkpoint(checkpoint),
        )
        # Publikacja dopiero po pełnej weryfikacji; model_card.json jako ostatni (znacznik kompletnego zestawu).
        staged = sorted(p.name for p in staging.iterdir() if p.is_file())
        for name in sorted(staged, key=lambda n: n == "model_card.json"):
            os.replace(staging / name, out_path / name)
        print(f"\n📁 Opublikowano {len(staged)} zweryfikowanych plików do {out_path}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # 10. Opcjonalna, atomowa synchronizacja z modułem aplikacji mobilnej Android (z weryfikacją SHA-256)
    android_assets_dir = PROJECT_ROOT / "android/app/src/main/assets"
    if sync_android:
        sync_android_assets(out_path, android_assets_dir)
    else:
        print("\n[Info] Pominięto synchronizację z Androidem (użyj --sync-android, aby zaktualizować assets).")

    print("\n" + "=" * 70)
    print("🎉 SUKCES: Wszystkie modele produkcyjne zostały wyeksportowane i zweryfikowane!")
    print("=" * 70)
    return model_metadata


def redact_home_paths(text: str) -> str:
    """/home/<użytkownik>/x -> ~/x."""
    return re.sub(r"/home/[^/\"]+", "~", text)


def sync_android_assets(src_dir: Path, android_assets_dir: Path) -> None:
    """Kopiuje 4 artefakty do assets Androida; brak któregokolwiek źródła to błąd przed pierwszą kopią."""
    if not android_assets_dir.exists() or not android_assets_dir.is_dir():
        raise FileNotFoundError(f"Brak katalogu assets Androida: {android_assets_dir}")
    missing = [f for f in ANDROID_SYNC_FILES if not (src_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Synchronizacja Androida przerwana, brak plików źródłowych w {src_dir}: {missing}")
    print("\n[Synchronizacja] Atomowa aktualizacja artefaktów w android/app/src/main/assets/...")
    for fname in ANDROID_SYNC_FILES:
        if fname == "model_card.json":
            # Karta trafia do APK: bez lokalnych ścieżek z nazwą użytkownika.
            tmp = android_assets_dir / (fname + ".tmp")
            tmp.write_text(redact_home_paths((src_dir / fname).read_text(encoding="utf-8")), encoding="utf-8")
            os.replace(tmp, android_assets_dir / fname)
            print(f"  -> Zapisano {fname} (ścieżki domowe skrócone do ~)")
            continue
        verified_hash = _atomic_copy_with_verify(src_dir / fname, android_assets_dir / fname)
        print(f"  -> Skopiowano i zweryfikowano SHA-256: {fname} ({verified_hash[:12]}...)")
    print("✅ Synchronizacja z aplikacją mobilną Android zakończona sukcesem.")


def bias_provenance_from_checkpoint(checkpoint: Any) -> Dict[str, Any]:
    """Skąd pochodzi normal_logit_bias i dolna granica progów OOD (TODO: model C, bias z demo_test).

    Brak pól w checkpoincie = "unknown" (nie zgadujemy: bias mógł być ustawiony ręcznie).
    """
    ckpt = checkpoint if isinstance(checkpoint, dict) else {}
    floor = ckpt.get("recalibration_threshold_min", ckpt.get("ood_threshold_min"))
    return {
        "bias_source": str(ckpt.get("bias_source", "unknown")),
        "bias_selected_on": str(ckpt.get("bias_selected_on", "unknown")),
        "ood_threshold_floor": (float(floor) if floor is not None else None),
    }


def open_set_provenance_fields(provenance: Dict[str, Any], thresholds: List[float]) -> Dict[str, Any]:
    """Pola proweniencji do sekcji open_set_ood karty modelu.

    thresholds_at_floor = True, gdy każdy próg OOD równa się podłodze clampa: wtedy progi nie są
    kalibracją, tylko wartością minimalną (None, gdy podłoga nieznana).
    """
    floor = provenance.get("ood_threshold_floor")
    at_floor = None if floor is None else all(abs(float(t) - float(floor)) < 1e-6 for t in thresholds)
    return {
        "bias_source": provenance.get("bias_source", "unknown"),
        "bias_selected_on": provenance.get("bias_selected_on", "unknown"),
        "ood_threshold_floor": floor,
        "thresholds_at_floor": at_floor,
    }


def _export_and_verify(
    model: AcousticHddSentinelCNN,
    class_names: List[str],
    staging: Path,
    resolved_weights: Path,
    resolved_calib: Path,
    resolved_eval: Path,
    eval_files: List[Path],
    max_calib_samples: int,
    min_argmax_agreement: float,
    max_fp32_prob_diff: float,
    max_int8_prob_diff: float,
    max_verdict_flip_rate: float,
    max_parity_samples: int,
    split_manifest_sha: Optional[str],
    data_provenance: Optional[Dict[str, Any]] = None,
    bias_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Zapisuje wszystkie artefakty do `staging` i weryfikuje je; każdy nieudany test rzuca wyjątek."""
    # 3. Przykładowy tensor wejściowy (1, 3, 128, 259) do eksportu/trace
    torch.manual_seed(42)
    dummy_input = torch.randn(1, 3, 128, 259, dtype=torch.float32)

    # 4. Eksport do ONNX (FP32) + wnioskowanie kształtów (jawny wymiar wyjścia [batch_size, num_classes])
    onnx_fp32_path = staging / "best_hdd_cnn_model.onnx"
    print("\n[1/4] Eksport do formatu ONNX (FP32, pojedynczy plik)...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_fp32_path),
        export_params=True,
        opset_version=16,
        do_constant_folding=True,
        input_names=["input_audio_tensor"],
        output_names=["probabilities"],
        dynamic_axes={
            "input_audio_tensor": {0: "batch_size"},
            "probabilities": {0: "batch_size"},
        },
        dynamo=False,
    )
    fp32_graph = onnx.load(str(onnx_fp32_path))
    fp32_graph = shape_inference.infer_shapes(fp32_graph)
    if fp32_graph.graph.output:
        dims = fp32_graph.graph.output[0].type.tensor_type.shape.dim
        if len(dims) >= 2:
            dims[1].ClearField("dim_param")
            dims[1].dim_value = len(class_names)
    onnx.save(fp32_graph, str(onnx_fp32_path))
    fp32_graph = _constrain_onnx_for_mobile(onnx_fp32_path)
    print(f"  -> IR version: {fp32_graph.ir_version}, opsets: {[(o.domain, o.version) for o in fp32_graph.opset_import]}")
    fp32_size_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    print(f"  -> Zapisano (staging): {onnx_fp32_path.name} ({fp32_size_mb:.2f} MB)")

    # 5. Statyczna kwantyzacja QDQ INT8 dla ONNX Runtime Mobile 1.17.1
    onnx_int8_path = staging / "best_hdd_cnn_model_int8.onnx"
    print("\n[2/4] Statyczna kwantyzacja QDQ INT8 dla ONNX Runtime Mobile (bez ConvInteger)...")

    calibration_reader = HddValidationCalibrationReader(
        calibration_dir=resolved_calib,
        input_name="input_audio_tensor",
        max_samples=max_calib_samples,
    )
    print(f"  -> Załadowano {len(calibration_reader.samples)} czystych próbek kalibracyjnych z {resolved_calib}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        preproc_path = Path(tmp_dir) / "model_preproc.onnx"
        quant_pre_process(
            input_model_path=str(onnx_fp32_path),
            output_model_path=str(preproc_path),
            skip_symbolic_shape=False,
        )
        ood_exclusions = _collect_ood_matmul_exclusions(str(preproc_path))
        print(f"  -> Wykluczone węzły bramki OOD z kwantyzacji: {ood_exclusions}")

        quantize_static(
            model_input=str(preproc_path),
            model_output=str(onnx_int8_path),
            calibration_data_reader=calibration_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
            nodes_to_exclude=ood_exclusions,
            calibrate_method=CalibrationMethod.MinMax,
            per_channel=False,
            calibration_providers=["CPUExecutionProvider"],
        )

    # Czyszczenie opsetów i IR <= 9 (wspólne z FP32), następnie weryfikacja struktury grafu INT8 (zakaz ConvInteger!)
    int8_graph = _constrain_onnx_for_mobile(onnx_int8_path)
    int8_size_mb = onnx_int8_path.stat().st_size / (1024 * 1024)
    print(
        f"  -> Zapisano (staging): {onnx_int8_path.name} ({int8_size_mb:.2f} MB - redukcja rozmiaru o "
        f"{(1 - int8_size_mb / fp32_size_mb) * 100:.1f}%)"
    )
    int8_ops = sorted({n.op_type for n in int8_graph.graph.node})
    print(f"  -> IR version: {int8_graph.ir_version}, opsets: {[(o.domain, o.version) for o in int8_graph.opset_import]}")
    print(f"  -> Operatory w grafie INT8 QDQ: {int8_ops}")
    if "ConvInteger" in int8_ops:
        raise RuntimeError(
            "KRYTYCZNY BŁĄD C2: Model INT8 zawiera nieobsługiwany operator ConvInteger!"
        )
    if "QuantizeLinear" not in int8_ops or "DequantizeLinear" not in int8_ops:
        raise RuntimeError(
            "KRYTYCZNY BŁĄD C2: Model INT8 nie zawiera węzłów QDQ (QuantizeLinear/DequantizeLinear)!"
        )

    # 6. Eksport do TorchScript i PyTorch Mobile (.ptl)
    print("\n[3/4] Eksport do TorchScript oraz PyTorch Mobile (.ptl)...")
    torchscript_path = staging / "best_hdd_cnn_model_torchscript.pt"
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(str(torchscript_path))
    print(f"  -> Zapisano TorchScript (staging): {torchscript_path.name} ({torchscript_path.stat().st_size / (1024*1024):.2f} MB)")

    mobile_ptl_path = staging / "best_hdd_cnn_model_mobile.ptl"
    try:
        from torch.utils.mobile_optimizer import optimize_for_mobile

        mobile_model = optimize_for_mobile(traced_model)
        mobile_model._save_for_lite_interpreter(str(mobile_ptl_path))
        print(f"  -> Zapisano PyTorch Mobile Lite (staging): {mobile_ptl_path.name} ({mobile_ptl_path.stat().st_size / (1024*1024):.2f} MB)")
    except Exception as e:
        mobile_ptl_path.unlink(missing_ok=True)
        print(f"  [Ostrzeżenie] Eksport Lite Mobile pominięty: {e}")

    # 7. Obowiązkowa weryfikacja numeryczna na realnych próbkach z eval_dir (audyt M9)
    print("\n[4/4] Obowiązkowa weryfikacja numeryczna (PyTorch vs FP32 vs TorchScript oraz INT8 QDQ vs FP32)...")
    ort_session_fp32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    ort_session_int8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])
    reloaded_ts = torch.jit.load(str(torchscript_path), map_location="cpu")
    reloaded_ts.eval()
    reloaded_ptl = None
    if mobile_ptl_path.exists():
        try:
            from torch.jit.mobile import _load_for_lite_interpreter

            reloaded_ptl = _load_for_lite_interpreter(str(mobile_ptl_path))
        except Exception as e:
            # Niezweryfikowany artefakt nie jest publikowany.
            mobile_ptl_path.unlink(missing_ok=True)
            print(f"  [Ostrzeżenie] Nie można wczytać .ptl do weryfikacji, artefakt pominięty: {e}")

    # 7a. Parytet PyTorch / ONNX FP32 / TorchScript (/ .ptl) na realnych próbkach + 1 syntetycznej
    parity_files = _evenly_spaced(eval_files, max_parity_samples)
    torch.manual_seed(123)
    parity_inputs = [_load_npy_as_nchw(p) for p in parity_files] + [torch.randn(1, 3, 128, 259).numpy()]
    parity_max = {"onnx_fp32": 0.0, "torchscript": 0.0}
    if reloaded_ptl is not None:
        parity_max["pytorch_mobile"] = 0.0
    with torch.no_grad():
        for x_np in parity_inputs:
            x_t = torch.from_numpy(x_np)
            ref = model(x_t).numpy()
            if not np.all(np.isfinite(ref)):
                raise RuntimeError("Model PyTorch wygenerował wartości NaN/Inf na próbce weryfikacyjnej!")
            outs = {
                "onnx_fp32": ort_session_fp32.run(None, {"input_audio_tensor": x_np})[0],
                "torchscript": reloaded_ts(x_t).numpy(),
            }
            if reloaded_ptl is not None:
                outs["pytorch_mobile"] = reloaded_ptl(x_t).numpy()
            for k, v in outs.items():
                parity_max[k] = max(parity_max[k], float(np.max(np.abs(ref - v))))
    for k, v in parity_max.items():
        print(f"  [PyTorch vs {k}] Próbki: {len(parity_inputs)} ({len(parity_files)} realnych) | Max Abs Prob Diff: {v:.3e}")
        if not v < max_fp32_prob_diff:
            raise RuntimeError(f"Parzystość PyTorch vs {k} przekroczyła {max_fp32_prob_diff:.0e}: {v:.6e}")

    # 7b. ONNX INT8 QDQ vs ONNX FP32 na wszystkich próbkach eval_dir (rozłącznych z kalibracją)
    argmax_matches = 0
    total_eval = 0
    max_prob_diffs: List[float] = []
    mean_prob_diffs: List[float] = []
    fp32_all: List[np.ndarray] = []
    int8_all: List[np.ndarray] = []
    for p in eval_files:
        sample = {"input_audio_tensor": _load_npy_as_nchw(p)}
        fp32_out = ort_session_fp32.run(None, sample)[0]
        int8_out = ort_session_int8.run(None, sample)[0]

        if not np.all(np.isfinite(int8_out)):
            raise RuntimeError("Model INT8 QDQ wygenerował wartości NaN/Inf!")

        diff = np.abs(fp32_out - int8_out)
        max_prob_diffs.append(float(np.max(diff)))
        mean_prob_diffs.append(float(np.mean(diff)))
        fp32_all.append(fp32_out)
        int8_all.append(int8_out)

        if int(np.argmax(fp32_out, axis=1)[0]) == int(np.argmax(int8_out, axis=1)[0]):
            argmax_matches += 1
        total_eval += 1

    argmax_agreement = argmax_matches / total_eval
    overall_max_diff = max(max_prob_diffs)
    overall_mean_diff = float(np.mean(mean_prob_diffs))
    p99_max_diff = float(np.percentile(max_prob_diffs, 99))
    print(
        f"  [INT8 QDQ vs FP32] Próbki ({resolved_eval.name}): {total_eval} | "
        f"Zgodność argmax: {argmax_matches}/{total_eval} ({argmax_agreement * 100:.2f}%) | "
        f"Mean Abs Diff: {overall_mean_diff:.6f} | P99 Max Diff: {p99_max_diff:.6f} | Max Abs Diff: {overall_max_diff:.6f}"
    )
    verdict_parity = int8_verdict_parity(
        np.concatenate(fp32_all, axis=0), np.concatenate(int8_all, axis=0), class_names.index("normal")
    )
    print(
        f"  [INT8 QDQ vs FP32] Werdykt P(fault) >= {verdict_parity['threshold']:.2f}: zmiany "
        f"{verdict_parity['verdict_flips']}/{verdict_parity['n']} ({verdict_parity['verdict_flip_rate'] * 100:.2f}%, "
        f"bramka <= {max_verdict_flip_rate * 100:.2f}%) | Max |dP(fault)|: {verdict_parity['max_abs_pfault_diff']:.4f} "
        f"(bramka <= {max_int8_prob_diff:.4f})"
    )

    if argmax_agreement < min_argmax_agreement:
        raise RuntimeError(
            f"Zgodność argmax INT8 QDQ vs FP32 zbyt niska: {argmax_agreement * 100:.2f}% "
            f"(wymagane >= {min_argmax_agreement * 100:.1f}%)"
        )
    check_int8_verdict_gates(verdict_parity, max_verdict_flip_rate, max_int8_prob_diff)
    print("  ✅ Weryfikacja ONNX FP32 / TorchScript / INT8 QDQ zakończona SUKCESEM!")

    # 8. Zapis metadanych i model card
    artifacts_dict: Dict[str, str] = {
        "onnx_fp32": "best_hdd_cnn_model.onnx",
        "onnx_int8": "best_hdd_cnn_model_int8.onnx",
        "torchscript": "best_hdd_cnn_model_torchscript.pt",
    }
    artifact_sha256: Dict[str, str] = {
        "onnx_fp32": _sha256_file(onnx_fp32_path),
        "onnx_int8": _sha256_file(onnx_int8_path),
        "torchscript": _sha256_file(torchscript_path),
    }
    if reloaded_ptl is not None and mobile_ptl_path.exists():
        artifacts_dict["pytorch_mobile"] = "best_hdd_cnn_model_mobile.ptl"
        artifact_sha256["pytorch_mobile"] = _sha256_file(mobile_ptl_path)

    active_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    is_smpc_active = bool(model.use_smpc_head.item())
    is_ood_active = bool(model.use_open_set.item())

    model_metadata = {
        "model_name": "AcousticHddSentinelCNN",
        "version": "4.0.0" if is_smpc_active else "1.0.0",
        "architecture": (
            f"4-block 2D CNN + SMPC Cosine Head (M={model.smpc_subcenters}, scale={float(model.smpc_scale.item()):.1f})"
            + (" + Open-Set Prototype OOD Gate" if is_ood_active else "")
            if is_smpc_active
            else "4-block 2D CNN with BatchNorm and SpatialDropout"
        ),
        "smpc": {
            "enabled": is_smpc_active,
            "subcenters": model.smpc_subcenters,
            "scale": float(model.smpc_scale.item()),
        },
        "open_set_ood": {
            "enabled": is_ood_active,
            "gamma": float(model.gamma.item()),
            "thresholds": [round(float(t), 4) for t in model.fault_thresholds.tolist()],
            "normal_logit_bias": round(float(model.normal_logit_bias.item()), 4),
            **open_set_provenance_fields(
                bias_provenance or {}, [float(t) for t in model.fault_thresholds.tolist()]
            ),
        },
        "quantization": {
            "method": "static_qdq",
            "format": "QDQ",
            "activation_type": "QUInt8",
            "weight_type": "QInt8",
            "calibration_dir": str(resolved_calib.resolve()),
            "calibration_samples": len(calibration_reader.samples),
            "eval_dir": str(resolved_eval.resolve()),
            "eval_samples": total_eval,
            "argmax_agreement_vs_fp32": round(argmax_agreement, 4),
            "mean_abs_prob_diff_vs_fp32": round(overall_mean_diff, 6),
            "max_abs_prob_diff_vs_fp32": round(overall_max_diff, 6),
            "p99_max_abs_prob_diff_vs_fp32": round(p99_max_diff, 6),
            "min_argmax_agreement_gate": min_argmax_agreement,
            "verdict_threshold_pfault": verdict_parity["threshold"],
            "verdict_flips_vs_fp32": verdict_parity["verdict_flips"],
            "verdict_flip_rate_vs_fp32": round(verdict_parity["verdict_flip_rate"], 6),
            "max_abs_pfault_diff_vs_fp32": round(verdict_parity["max_abs_pfault_diff"], 6),
            "max_verdict_flip_rate_gate": max_verdict_flip_rate,
            "max_abs_pfault_diff_gate": max_int8_prob_diff,
        },
        "verification": {
            "parity_samples_real": len(parity_files),
            "parity_samples_synthetic": 1,
            "max_abs_prob_diff_vs_pytorch": {k: float(f"{v:.3e}") for k, v in parity_max.items()},
            "max_abs_prob_diff_gate": max_fp32_prob_diff,
            "onnx_ir_version_max": MAX_ONNX_IR_VERSION,
        },
        "source_weights": str(resolved_weights.name),
        "source_weights_path": str(resolved_weights.resolve()),
        "data_provenance": data_provenance,
        "source_weights_sha256": _sha256_file(resolved_weights),
        "split_manifest_sha256": split_manifest_sha,
        "parameters_count": active_params,
        "total_parameters_count": total_params,
        "classes": class_names,
        "input_specification": {
            "shape_channel_first": [1, 3, N_MELS, 259],
            "data_type": "float32",
            "channels": [
                "Channel 0: Log-Mel Spectrogram",
                "Channel 1: Delta (1st temporal derivative)",
                "Channel 2: Delta-Delta (2nd temporal derivative)",
            ],
            "dsp_parameters": {
                "sample_rate_hz": TARGET_SR,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "n_mels": N_MELS,
                "f_min_hz": FMIN,
                "f_max_hz": FMAX,
                "chunk_duration_sec": CHUNK_DURATION,
                "samples_per_chunk": int(CHUNK_DURATION * TARGET_SR),
                "rms_silence_threshold": 0.002,
                "power_to_db_top_db": 80.0,
                "delta_width": 9,
            },
            "normalization": "DC-removal + Peak Normalization [-1, 1] + Channel-wise Z-score (MIN_STD=[1.0, 0.15, 0.08])",
        },
        "output_specification": {
            "shape": [1, len(class_names)],
            "activation": "Softmax",
            "interpretation": "Class probability distribution",
        },
        "artifacts": artifacts_dict,
        "artifact_sha256": artifact_sha256,
    }

    metadata_path = staging / "model_card.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Zapisano model card: {metadata_path}")

    classes_out_path = staging / "classes.json"
    with open(classes_out_path, "w", encoding="utf-8") as f:
        json.dump({str(i): name for i, name in enumerate(class_names)}, f, indent=2)
    print(f"📄 Zapisano mapowanie klas: {classes_out_path}")

    # 9. Generowanie szablonu integracji w czystej Javie 17 (Android ADR-002)
    classes_java_literal = ", ".join(f'"{c}"' for c in class_names)
    android_snippet_path = staging / "AcousticClassifierAndroid.java"
    with open(android_snippet_path, "w", encoding="utf-8") as f:
        f.write(f'''package com.acoustichddsentinel.ml;

import android.content.Context;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtException;
import java.io.InputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.Collections;

/**
 * Szablon inferencji Acoustic HDD Sentinel w 100% czystej Javie 17 (ADR-002).
 * Model ONNX INT8 QDQ: best_hdd_cnn_model_int8.onnx w app/src/main/assets/.
 */
public class AcousticClassifierAndroid implements AutoCloseable {{
    public static final String[] CLASSES = {{{classes_java_literal}}};
    public static final int CHANNELS = 3;
    public static final int N_MELS = {N_MELS};
    public static final int FRAMES = 259;
    public static final int TOTAL_ELEMENTS = CHANNELS * N_MELS * FRAMES;

    private final OrtEnvironment env;
    private OrtSession session;
    private volatile boolean isClosed;

    public AcousticClassifierAndroid(Context context) throws IOException, OrtException {{
        this.env = OrtEnvironment.getEnvironment();
        byte[] modelBytes = readAssetBytes(context, "best_hdd_cnn_model_int8.onnx");
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {{
            options.setIntraOpNumThreads(Math.max(1, Runtime.getRuntime().availableProcessors() / 2));
            this.session = env.createSession(modelBytes, options);
        }}
    }}

    public synchronized ClassificationResult classifyAudioChunk(float[] flatTensorData) throws OrtException {{
        if (isClosed || session == null) {{
            throw new IllegalStateException("Sesja została zamknięta.");
        }}
        if (flatTensorData == null || flatTensorData.length != TOTAL_ELEMENTS) {{
            throw new IllegalArgumentException("Tensor musi zawierać dokładnie " + TOTAL_ELEMENTS + " elementów.");
        }}
        for (float v : flatTensorData) {{
            if (!Float.isFinite(v)) {{
                throw new IllegalArgumentException("Tensor wejściowy zawiera wartość NaN/Infinity.");
            }}
        }}
        long[] shape = new long[]{{1, CHANNELS, N_MELS, FRAMES}};
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(flatTensorData), shape);
             OrtSession.Result results = session.run(Collections.singletonMap("input_audio_tensor", tensor))) {{
            float[][] probs = (float[][]) results.get("probabilities").orElse(results.get(0)).getValue();
            if (probs == null || probs.length == 0 || probs[0].length != CLASSES.length) {{
                throw new IllegalStateException("Nieoczekiwany kształt wyjścia modelu ONNX.");
            }}
            int maxIdx = 0;
            float maxProb = probs[0][0];
            for (int i = 1; i < probs[0].length; i++) {{
                if (Float.isFinite(probs[0][i]) && probs[0][i] > maxProb) {{
                    maxProb = probs[0][i];
                    maxIdx = i;
                }}
            }}
            return new ClassificationResult(CLASSES[maxIdx], maxProb);
        }}
    }}

    private static byte[] readAssetBytes(Context context, String assetName) throws IOException {{
        try (InputStream is = context.getAssets().open(assetName);
             ByteArrayOutputStream baos = new ByteArrayOutputStream()) {{
            byte[] buf = new byte[8192];
            int r;
            while ((r = is.read(buf)) != -1) {{
                baos.write(buf, 0, r);
            }}
            return baos.toByteArray();
        }}
    }}

    @Override
    public synchronized void close() {{
        if (isClosed) return;
        isClosed = true;
        try {{
            if (session != null) {{
                session.close();
                session = null;
            }}
        }} catch (OrtException ignored) {{}}
    }}

    public static class ClassificationResult {{
        public final String predictedClass;
        public final float confidence;
        public ClassificationResult(String predictedClass, float confidence) {{
            this.predictedClass = predictedClass;
            this.confidence = confidence;
        }}
    }}
}}
''')
    print(f"📱 Wygenerowano szablon integracyjny Android (Pure Java 17): {android_snippet_path}")
    return model_metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eksport modelu PyTorch do ONNX (FP32 + INT8 QDQ) i TorchScript.")
    parser.add_argument("--weights", default="training_output/best_hdd_cnn_model.pt", help="Ścieżka do wag modelu .pt")
    parser.add_argument("--output-dir", default="exported_models", help="Katalog wyjściowy")
    parser.add_argument("--classes", default="training_output/classes.json", help="Ścieżka do pliku classes.json")
    parser.add_argument("--calibration-dir", default="dataset_encoded/train", help="Katalog czystych tensorów kalibracyjnych .npy")
    parser.add_argument("--eval-dir", default="dataset_encoded/validate", help="Katalog rozłącznych tensorów walidacyjnych .npy")
    parser.add_argument("--max-calib-samples", type=int, default=128, help="Maksymalna liczba próbek kalibracyjnych QDQ")
    parser.add_argument("--min-argmax-agreement", type=float, default=0.95, help="Bramka zgodności argmax INT8 vs FP32")
    parser.add_argument("--max-int8-prob-diff", type=float, default=0.1, help="Bramka max |P_INT8(fault) - P_FP32(fault)|, P(fault) = 1 - P(normal)")
    parser.add_argument("--max-verdict-flip-rate", type=float, default=0.01, help="Bramka odsetka okien, w których INT8 zmienia werdykt P(fault) >= 0.70 względem FP32")
    parser.add_argument("--sync-android", action="store_true", default=False, help="Atomowo zsynchronizuj artefakty z android/app/src/main/assets/")
    args = parser.parse_args()

    export_pipeline(
        weights_path=args.weights,
        output_dir=args.output_dir,
        classes_path=args.classes,
        calibration_dir=args.calibration_dir,
        eval_dir=args.eval_dir,
        max_calib_samples=args.max_calib_samples,
        min_argmax_agreement=args.min_argmax_agreement,
        max_int8_prob_diff=args.max_int8_prob_diff,
        max_verdict_flip_rate=args.max_verdict_flip_rate,
        sync_android=args.sync_android,
    )
