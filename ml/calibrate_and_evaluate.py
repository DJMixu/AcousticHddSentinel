"""
Kalibracja prototypów Open-Set OOD oraz eksport modelu.
Single Source of Truth: ADR-001 & AGENTS.md

Audyt M1 (2026-12-16):
- domyślny próg dolny OOD = min(fault_thresholds) z checkpointu (a nie stałe 0.30),
- wejściowy checkpoint nie jest nadpisywany: wynik trafia do <stem>.recalibrated.pt (chyba że --in-place),
- test_evaluation_summary.json jest uzupełniany (klucz "recalibration"), a nie zastępowany.
"""

import argparse
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from model_cnn import AcousticHddSentinelCNN
from dataset_pytorch import (
    resolve_dataset_dir,
    discover_classes_and_files,
    calibrate_open_set_prototypes,
    HddNpyDataset,
)
from hdd_audio_encoder import load_split_manifest
from train_cnn import spherical_kmeans
from export_model import export_pipeline

# Domyślny próg treningowy (train_cnn.py --ood-threshold-min), gdy checkpoint nie ma skalibrowanych progów.
TRAINING_DEFAULT_THRESHOLD_MIN = 0.20

# Metryki walidacyjne liczone przez train_cnn po kalibracji OOD; po zmianie biasu/progów są nieaktualne.
STALE_VAL_POST_OOD_KEYS = tuple(f"val_{m}_{s}" for s in ("post_ood", "insample") for m in ("loss", "acc", "macro_f1"))


def recalibrated_path_for(weights_path: Path) -> Path:
    """<katalog>/<stem>.recalibrated.pt obok wejściowego checkpointu."""
    return weights_path.with_name(f"{weights_path.stem}.recalibrated.pt")


def resolve_threshold_min(state: Dict[str, Any], requested: Optional[float]) -> float:
    """Jawna wartość z CLI albo min(fault_thresholds) z checkpointu (fallback: próg treningowy)."""
    if requested is not None:
        return float(requested)
    thr = state.get("fault_thresholds") if isinstance(state, dict) else None
    if thr is not None and thr.numel() > 0 and float(thr.min().item()) > 0.0:
        return float(thr.min().item())
    print(f"   [Uwaga] Checkpoint bez skalibrowanych progów OOD; threshold_min = {TRAINING_DEFAULT_THRESHOLD_MIN:.2f} (domyślny treningowy).")
    return TRAINING_DEFAULT_THRESHOLD_MIN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kalibracja OOD, ewaluacja testowa i eksport modelu.")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "training_output"))
    parser.add_argument("--weights", type=str, default=None,
                        help="Checkpoint wejściowy (domyślnie <output-dir>/best_hdd_cnn_model.pt)")
    parser.add_argument("--exported-dir", type=str, default=str(PROJECT_ROOT / "exported_models"))
    parser.add_argument("--sync-android", action="store_true", default=False)
    parser.add_argument("--ood-threshold-min", type=float, default=None,
                        help="Dolny próg przycinania kalibracji OOD (domyślnie min(fault_thresholds) z checkpointu)")
    parser.add_argument("--target-val-fpr", type=float, default=0.09,
                        help="Docelowy FPR na validate dla rekalibracji normal_logit_bias (<= 0 zachowuje bias z checkpointu)")
    parser.add_argument("--min-bias-recordings", type=int, default=15,
                        help="Minimalna liczba dysków 'normal' w validate do kalibracji biasu (audyt H1)")
    parser.add_argument("--in-place", action="store_true", default=False,
                        help="Nadpisz wejściowy checkpoint (domyślnie zapis do <stem>.recalibrated.pt)")
    parser.add_argument("--no-export", action="store_true", default=False, help="Pomiń eksport ONNX/TorchScript")
    parser.add_argument("--allow-legacy-split", action="store_true", default=False,
                        help="Zezwól na checkpoint bez split_manifest_sha256 (validate/test mogą zawierać nagrania treningowe)")
    parser.add_argument("--device", type=str, default=None, help="np. cpu albo cuda:0 (domyślnie auto)")
    return parser


def _check_split_manifest(ckpt: Dict[str, Any], dataset_dir: Path, allow_legacy: bool) -> Optional[str]:
    """Audyt M5: kalibracja i ewaluacja muszą używać tego samego podziału co trening."""
    expected = ckpt.get("split_manifest_sha256") if isinstance(ckpt, dict) else None
    if expected:
        load_split_manifest(dataset_dir, expected_sha256=expected)  # ValueError przy rozbieżności
        return expected
    msg = ("Checkpoint nie zawiera split_manifest_sha256 (model sprzed manifestu splitu): "
           "validate/test w dataset_dir mogą zawierać nagrania, na których model był trenowany.")
    if not allow_legacy:
        raise RuntimeError(msg + " Użyj --allow-legacy-split, aby mimo to kontynuować.")
    print("!" * 80 + f"\n[OSTRZEŻENIE] {msg}\n" + "!" * 80)
    return None


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Urządzenie: {device}")

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    exported_dir = Path(args.exported_dir)
    if not exported_dir.is_absolute():
        exported_dir = PROJECT_ROOT / exported_dir
    input_weights = Path(args.weights) if args.weights else output_dir / "best_hdd_cnn_model.pt"
    if not input_weights.is_absolute():
        input_weights = PROJECT_ROOT / input_weights
    out_weights = input_weights if args.in_place else recalibrated_path_for(input_weights)

    print(f"Klasy z {dataset_dir / 'train'}")
    classes, _, _ = discover_classes_and_files(dataset_dir / "train")
    _, test_files, test_labels = discover_classes_and_files(dataset_dir / "test", expected_classes=classes)
    test_ds = HddNpyDataset(test_files, test_labels, is_training=False, augment=False, preload=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    print(f"Klasy: {classes}")
    ckpt = torch.load(input_weights, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        ckpt = {"state_dict": ckpt}
    state = ckpt["state_dict"]
    ckpt_classes = ckpt.get("classes")
    if ckpt_classes is not None and list(ckpt_classes) != list(classes):
        raise ValueError(f"Klasy checkpointu {ckpt_classes} różnią się od klas zbioru {classes}")
    manifest_sha = _check_split_manifest(ckpt, dataset_dir, args.allow_legacy_split)

    use_smpc = bool(ckpt.get("use_smpc", False))
    if "use_smpc_head" in state:
        use_smpc = bool(state["use_smpc_head"].item())
    sub_t = state.get("smpc_prototypes")
    smpc_subcenters = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3

    model = AcousticHddSentinelCNN(
        num_classes=len(classes),
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    prev_normal_logit_bias = float(model.normal_logit_bias.item())
    prev_thresholds = [float(t) for t in model.fault_thresholds.detach().cpu().tolist()]
    threshold_min = resolve_threshold_min(state, args.ood_threshold_min)

    print(f"\n[1/3] Kalibracja prototypów i progów OOD bez SpecAugment (threshold_min={threshold_min:.2f})...")
    calib = calibrate_open_set_prototypes(
        model=model,
        dataset_dir=dataset_dir,
        classes=classes,
        batch_size=32,
        num_workers=0,
        device=device,
        percentile=5.0,
        threshold_min=threshold_min,
        threshold_max=0.65,
        gamma=12.0,
        use_smpc=use_smpc,
        smpc_subcenters=model.smpc_subcenters,
        spherical_kmeans_fn=spherical_kmeans,
        target_val_fpr=(args.target_val_fpr if args.target_val_fpr > 0 else None),
        min_bias_recordings=args.min_bias_recordings,
    )
    # set_fault_prototypes() zeruje normal_logit_bias; bez rekalibracji przywróć wartość z checkpointu.
    if args.target_val_fpr <= 0:
        model.normal_logit_bias.fill_(float(prev_normal_logit_bias))
    new_thresholds = [float(t) for t in model.fault_thresholds.detach().cpu().tolist()]
    print(f"   normal_logit_bias: {prev_normal_logit_bias:.2f} -> {float(model.normal_logit_bias.item()):.2f}")
    print(f"   fault_thresholds:  {[round(t, 4) for t in prev_thresholds]} -> {[round(t, 4) for t in new_thresholds]}")

    out_ckpt = dict(ckpt)
    out_ckpt["state_dict"] = model.state_dict()
    out_ckpt["open_set_calibrated"] = bool(model.use_open_set.item())
    out_ckpt["normal_logit_bias"] = float(model.normal_logit_bias.item())
    out_ckpt["recalibrated_from"] = str(input_weights)
    out_ckpt["recalibration_threshold_min"] = float(threshold_min)
    if args.target_val_fpr > 0:
        out_ckpt["bias_calibration"] = calib.get("val_bias_stats")
        out_ckpt["bias_source"] = "calibrate_and_evaluate:calibrate_normal_logit_bias"
        out_ckpt["bias_selected_on"] = str((dataset_dir / "validate").resolve())
    # Bez rekalibracji bias z checkpointu wejściowego: jego proweniencja przechodzi przez dict(ckpt).
    # Metryki val_*_post_ood z treningu dotyczą starego biasu/progów: nie przenoś ich do nowego pliku.
    for key in STALE_VAL_POST_OOD_KEYS:
        out_ckpt.pop(key, None)
    tmp_out = out_weights.with_name(out_weights.name + ".tmp")
    torch.save(out_ckpt, tmp_out)
    tmp_out.replace(out_weights)
    print(f"-> Zapisano wagi: {out_weights}" + (" (nadpisano wejście, --in-place)" if args.in_place else ""))

    print("\n[2/3] Ewaluacja na zbiorze testowym...")
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    total_loss = 0.0
    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b = x_b.to(device)
            y_b = y_b.to(device)
            logits = model(x_b, return_logits=True)
            total_loss += float(F.cross_entropy(logits, y_b).item()) * x_b.size(0)
            preds = torch.argmax(logits, dim=-1)
            y_true.extend(y_b.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    label_ids = list(range(len(classes)))
    test_loss = total_loss / max(1, len(y_true))
    test_acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    report_text = classification_report(y_true, y_pred, labels=label_ids, target_names=classes, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, labels=label_ids, target_names=classes, digits=4, output_dict=True, zero_division=0)
    print("\n" + report_text)

    report_name = "classification_report.txt" if args.in_place else "classification_report.recalibrated.txt"
    with open(output_dir / report_name, "w", encoding="utf-8") as f:
        f.write(report_text)

    recalibration = {
        "input_weights": str(input_weights),
        "output_weights": str(out_weights),
        "in_place": bool(args.in_place),
        "split_manifest_sha256": manifest_sha,
        "threshold_min": float(threshold_min),
        "fault_thresholds_before": prev_thresholds,
        "fault_thresholds_after": new_thresholds,
        "normal_logit_bias_before": prev_normal_logit_bias,
        "normal_logit_bias_after": float(model.normal_logit_bias.item()),
        "target_val_fpr": (args.target_val_fpr if args.target_val_fpr > 0 else None),
        "test_metrics": {"loss": float(test_loss), "accuracy": float(test_acc)},
        "detailed_metrics": report_dict,
        "total_test_samples": len(y_true),
    }
    summary_path = output_dir / "test_evaluation_summary.json"
    summary: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"   [Uwaga] Nieczytelny {summary_path}; zostanie utworzony od nowa.")
            summary = {}
    summary.setdefault("classes", classes)
    summary["recalibration"] = recalibration
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"-> Uzupełniono {summary_path} (klucz 'recalibration')")

    if args.no_export:
        print("\n[3/3] Eksport pominięty (--no-export).")
    else:
        print("\n[3/3] Eksport do ONNX z wbudowaną detekcją OOD...")
        export_pipeline(
            weights_path=str(out_weights),
            output_dir=str(exported_dir),
            classes_path=str(output_dir / "classes.json"),
            calibration_dir=str(dataset_dir / "train"),
            eval_dir=str(dataset_dir / "validate"),
            sync_android=args.sync_android,
        )

    print("\n[OK] Kalibracja, ewaluacja i eksport zakończone sukcesem!")
    return recalibration


if __name__ == "__main__":
    main()
