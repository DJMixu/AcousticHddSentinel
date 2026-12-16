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
)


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


def export_pipeline(
    weights_path: str = "training_output/best_hdd_cnn_model.pt",
    output_dir: str = "exported_models",
    classes_path: str = "training_output/classes.json",
    calibration_dir: str = "dataset_encoded/train",
    eval_dir: Optional[str] = "dataset_encoded/validate",
    max_calib_samples: int = 128,
    min_argmax_agreement: float = 0.90,
    sync_android: bool = False,
) -> Dict[str, Any]:
    resolved_weights = _resolve_input_path(weights_path)
    if not resolved_weights.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wag PyTorch: {weights_path} (szukano: {resolved_weights})")

    resolved_classes = _resolve_input_path(classes_path)
    resolved_calib = _resolve_input_path(calibration_dir)
    resolved_eval = _resolve_input_path(eval_dir) if eval_dir else resolved_calib

    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("📦 ROZPOCZĘCIE EKSPORTU MODELU ACOUSTIC HDD SENTINEL DLA APLIKACJI")
    print(f"Wagi źródłowe: {resolved_weights}")
    print(f"Katalog kalibracji (QDQ): {resolved_calib}")
    print(f"Katalog walidacji (FP32 vs INT8): {resolved_eval}")
    print(f"Katalog wyjściowy: {out_path}")
    print("=" * 70)

    # 1. Wczytanie mapowania klas
    class_names = ["beeping", "clicking", "normal", "scratching"]
    if resolved_classes.is_file():
        with open(resolved_classes, "r", encoding="utf-8") as f:
            class_map = json.load(f)
            if isinstance(class_map, dict):
                if "classes" in class_map and isinstance(class_map["classes"], list):
                    class_names = class_map["classes"]
                else:
                    try:
                        sorted_classes = sorted(
                            class_map.items(),
                            key=lambda x: int(x[0]) if x[0].isdigit() else int(x[1]),
                        )
                        class_names = [k if not k.isdigit() else v for k, v in sorted_classes]
                    except Exception:
                        class_names = list(class_map.keys())
            elif isinstance(class_map, list):
                class_names = class_map
    print(f"📋 Wykryte klasy ({len(class_names)}): {class_names}")

    # 2. Inicjalizacja i bezpieczne załadowanie modelu PyTorch (CPU, weights_only=True, strict=True)
    device = torch.device("cpu")
    checkpoint = torch.load(str(resolved_weights), map_location=device, weights_only=True)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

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

    # 3. Przygotowanie przykładowego tensora wejściowego (1, 3, 128, 259)
    torch.manual_seed(42)
    dummy_input = torch.randn(1, 3, 128, 259, dtype=torch.float32)

    # 4. Eksport do ONNX (FP32) + wnioskowanie kształtów (jawny wymiar wyjścia [batch_size, num_classes])
    onnx_fp32_path = out_path / "best_hdd_cnn_model.onnx"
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
    fp32_size_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    print(f"  -> Zapisano: {onnx_fp32_path} ({fp32_size_mb:.2f} MB)")

    # 5. Statyczna kwantyzacja QDQ INT8 dla ONNX Runtime Mobile 1.17.1
    onnx_int8_path = out_path / "best_hdd_cnn_model_int8.onnx"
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

    # Czyszczenie nieużywanych domen opset_import (np. ai.onnx.ml opset 5 dodawany przez nowsze ORT/ONNX,
    # który powoduje ORT_FAIL w onnxruntime-android 1.17.1 obsługującym ai.onnx.ml tylko do opset 4).
    int8_graph = onnx.load(str(onnx_int8_path))
    used_domains = {n.domain for n in int8_graph.graph.node}
    used_domains.add("")  # Domyślna domena ONNX jest zawsze wymagana
    kept_opsets = [op for op in int8_graph.opset_import if op.domain in used_domains]
    del int8_graph.opset_import[:]
    int8_graph.opset_import.extend(kept_opsets)
    if int8_graph.ir_version > 9:
        int8_graph.ir_version = 9
    onnx.save(int8_graph, str(onnx_int8_path))

    int8_size_mb = onnx_int8_path.stat().st_size / (1024 * 1024)
    print(
        f"  -> Zapisano: {onnx_int8_path} ({int8_size_mb:.2f} MB - redukcja rozmiaru o "
        f"{(1 - int8_size_mb / fp32_size_mb) * 100:.1f}%)"
    )

    # Obowiązkowa weryfikacja struktury grafu INT8 (zakaz ConvInteger!)
    int8_graph = onnx.load(str(onnx_int8_path))
    onnx.checker.check_model(int8_graph)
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
    torchscript_path = out_path / "best_hdd_cnn_model_torchscript.pt"
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(str(torchscript_path))
    print(f"  -> Zapisano TorchScript: {torchscript_path} ({torchscript_path.stat().st_size / (1024*1024):.2f} MB)")

    mobile_ptl_path = out_path / "best_hdd_cnn_model_mobile.ptl"
    has_mobile_ptl = False
    try:
        from torch.utils.mobile_optimizer import optimize_for_mobile

        mobile_model = optimize_for_mobile(traced_model)
        mobile_model._save_for_lite_interpreter(str(mobile_ptl_path))
        has_mobile_ptl = mobile_ptl_path.exists()
        print(f"  -> Zapisano PyTorch Mobile Lite: {mobile_ptl_path} ({mobile_ptl_path.stat().st_size / (1024*1024):.2f} MB)")
    except Exception as e:
        print(f"  [Ostrzeżenie] Eksport Lite Mobile pominięty: {e}")

    # 7. Obowiązkowa weryfikacja numeryczna (PyTorch vs ONNX FP32 oraz ONNX INT8 QDQ vs ONNX FP32)
    print("\n[4/4] Obowiązkowa weryfikacja numeryczna (PyTorch vs FP32 oraz INT8 QDQ vs FP32)...")
    ort_session_fp32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    ort_session_int8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])

    # 7a. PyTorch vs ONNX FP32 na syntetycznym batchu
    torch.manual_seed(123)
    test_tensor = torch.randn(2, 3, 128, 259, dtype=torch.float32)
    with torch.no_grad():
        pt_output = model(test_tensor).numpy()
    ort_fp32_synth = ort_session_fp32.run(None, {"input_audio_tensor": test_tensor.numpy()})[0]
    pt_fp32_max_diff = float(np.max(np.abs(pt_output - ort_fp32_synth)))
    pt_fp32_mse = float(np.mean((pt_output - ort_fp32_synth) ** 2))
    print(f"  [PyTorch vs FP32] Max Abs Diff: {pt_fp32_max_diff:.8e}, MSE: {pt_fp32_mse:.8e}")
    if pt_fp32_max_diff >= 1e-4:
        raise RuntimeError(f"Parzystość PyTorch vs ONNX FP32 przekroczyła 1e-4: {pt_fp32_max_diff:.6e}")

    # 7b. ONNX INT8 QDQ vs ONNX FP32 na rozłącznym zbiorze walidacyjnym (wszystkie .npy w eval_dir)
    eval_files = sorted(resolved_eval.rglob("*.npy")) if resolved_eval.exists() else []
    if not eval_files:
        calibration_reader.rewind()
        eval_samples = []
        while True:
            s = calibration_reader.get_next()
            if s is None:
                break
            eval_samples.append(s)
    else:
        eval_samples = [{"input_audio_tensor": _load_npy_as_nchw(p)} for p in eval_files]

    argmax_matches = 0
    total_eval = 0
    max_prob_diffs: List[float] = []
    mean_prob_diffs: List[float] = []

    for sample in eval_samples:
        fp32_out = ort_session_fp32.run(None, sample)[0]
        int8_out = ort_session_int8.run(None, sample)[0]

        if not np.all(np.isfinite(int8_out)):
            raise RuntimeError("Model INT8 QDQ wygenerował wartości NaN/Inf!")

        diff = np.abs(fp32_out - int8_out)
        max_prob_diffs.append(float(np.max(diff)))
        mean_prob_diffs.append(float(np.mean(diff)))

        if int(np.argmax(fp32_out, axis=1)[0]) == int(np.argmax(int8_out, axis=1)[0]):
            argmax_matches += 1
        total_eval += 1

    if total_eval == 0:
        raise RuntimeError("Brak próbek do weryfikacji zgodności INT8 vs FP32!")

    argmax_agreement = argmax_matches / total_eval
    overall_max_diff = max(max_prob_diffs)
    overall_mean_diff = float(np.mean(mean_prob_diffs))
    print(
        f"  [INT8 QDQ vs FP32] Próbki ({resolved_eval.name}): {total_eval} | "
        f"Zgodność argmax: {argmax_matches}/{total_eval} ({argmax_agreement * 100:.2f}%) | "
        f"Mean Abs Diff: {overall_mean_diff:.6f} | Max Abs Diff: {overall_max_diff:.6f}"
    )

    if argmax_agreement < min_argmax_agreement:
        raise RuntimeError(
            f"Zgodność argmax INT8 QDQ vs FP32 zbyt niska: {argmax_agreement * 100:.2f}% "
            f"(wymagane >= {min_argmax_agreement * 100:.1f}%)"
        )
    print("  ✅ Weryfikacja ONNX INT8 QDQ zakończona SUKCESEM!")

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
    if has_mobile_ptl:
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
        },
        "quantization": {
            "method": "static_qdq",
            "format": "QDQ",
            "activation_type": "QUInt8",
            "weight_type": "QInt8",
            "calibration_dir": str(resolved_calib.name),
            "calibration_samples": len(calibration_reader.samples),
            "eval_dir": str(resolved_eval.name),
            "eval_samples": total_eval,
            "argmax_agreement_vs_fp32": round(argmax_agreement, 4),
            "mean_abs_prob_diff_vs_fp32": round(overall_mean_diff, 6),
            "max_abs_prob_diff_vs_fp32": round(overall_max_diff, 6),
        },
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

    metadata_path = out_path / "model_card.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Zapisano model card: {metadata_path}")

    classes_out_path = out_path / "classes.json"
    with open(classes_out_path, "w", encoding="utf-8") as f:
        json.dump({str(i): name for i, name in enumerate(class_names)}, f, indent=2)
    print(f"📄 Zapisano mapowanie klas: {classes_out_path}")

    # 9. Generowanie szablonu integracji w czystej Javie 17 (Android ADR-002)
    classes_java_literal = ", ".join(f'"{c}"' for c in class_names)
    android_snippet_path = out_path / "AcousticClassifierAndroid.java"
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

    # 10. Opcjonalna, atomowa synchronizacja z modułem aplikacji mobilnej Android (z weryfikacją SHA-256)
    android_assets_dir = PROJECT_ROOT / "android/app/src/main/assets"
    if sync_android:
        if not android_assets_dir.exists() or not android_assets_dir.is_dir():
            raise FileNotFoundError(f"Brak katalogu assets Androida: {android_assets_dir}")
        print("\n[Synchronizacja] Atomowa aktualizacja artefaktów w android/app/src/main/assets/...")
        for fname in ["best_hdd_cnn_model.onnx", "best_hdd_cnn_model_int8.onnx", "classes.json", "model_card.json"]:
            src_file = out_path / fname
            if src_file.exists():
                verified_hash = _atomic_copy_with_verify(src_file, android_assets_dir / fname)
                print(f"  -> Skopiowano i zweryfikowano SHA-256: {fname} ({verified_hash[:12]}...)")
        print("✅ Synchronizacja z aplikacją mobilną Android zakończona sukcesem.")
    else:
        print("\n[Info] Pominięto synchronizację z Androidem (użyj --sync-android, aby zaktualizować assets).")

    print("\n" + "=" * 70)
    print("🎉 SUKCES: Wszystkie modele produkcyjne zostały wyeksportowane i zweryfikowane!")
    print("=" * 70)
    return model_metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eksport modelu PyTorch do ONNX (FP32 + INT8 QDQ) i TorchScript.")
    parser.add_argument("--weights", default="training_output/best_hdd_cnn_model.pt", help="Ścieżka do wag modelu .pt")
    parser.add_argument("--output-dir", default="exported_models", help="Katalog wyjściowy")
    parser.add_argument("--classes", default="training_output/classes.json", help="Ścieżka do pliku classes.json")
    parser.add_argument("--calibration-dir", default="dataset_encoded/train", help="Katalog czystych tensorów kalibracyjnych .npy")
    parser.add_argument("--eval-dir", default="dataset_encoded/validate", help="Katalog rozłącznych tensorów walidacyjnych .npy")
    parser.add_argument("--max-calib-samples", type=int, default=128, help="Maksymalna liczba próbek kalibracyjnych QDQ")
    parser.add_argument("--sync-android", action="store_true", default=False, help="Atomowo zsynchronizuj artefakty z android/app/src/main/assets/")
    args = parser.parse_args()

    export_pipeline(
        weights_path=args.weights,
        output_dir=args.output_dir,
        classes_path=args.classes,
        calibration_dir=args.calibration_dir,
        eval_dir=args.eval_dir,
        max_calib_samples=args.max_calib_samples,
        sync_android=args.sync_android,
    )
