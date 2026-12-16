"""
Kalibracja prototypów Open-Set OOD oraz eksport modelu.
Single Source of Truth: ADR-001 & AGENTS.md
"""

import argparse
import sys
import json
from pathlib import Path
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
from train_cnn import spherical_kmeans
from export_model import export_pipeline


def main():
    parser = argparse.ArgumentParser(description="Kalibracja OOD, ewaluacja testowa i eksport modelu.")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "training_output"))
    parser.add_argument("--exported-dir", type=str, default=str(PROJECT_ROOT / "exported_models"))
    parser.add_argument("--sync-android", action="store_true", default=False)
    parser.add_argument("--ood-threshold-min", type=float, default=0.30,
                        help="Dolny próg przycinania kalibracji OOD (zgodny z treningiem smpc_v5/v6)")
    parser.add_argument("--target-val-fpr", type=float, default=0.09,
                        help="Docelowy FPR na validate dla rekalibracji normal_logit_bias (<= 0 zachowuje bias z checkpointu)")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    exported_dir = Path(args.exported_dir)
    if not exported_dir.is_absolute():
        exported_dir = PROJECT_ROOT / exported_dir
    best_model_path = output_dir / "best_hdd_cnn_model.pt"

    classes, _, _ = discover_classes_and_files(dataset_dir / "train")
    _, test_files, test_labels = discover_classes_and_files(dataset_dir / "test", expected_classes=classes)
    test_ds = HddNpyDataset(test_files, test_labels, is_training=False, augment=False, preload=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    print(f"Klasy: {classes}")
    ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    use_smpc = bool(ckpt.get("use_smpc", False)) if isinstance(ckpt, dict) else False
    if isinstance(state, dict) and "use_smpc_head" in state:
        use_smpc = bool(state["use_smpc_head"].item())
    sub_t = state.get("smpc_prototypes") if isinstance(state, dict) else None
    smpc_subcenters = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3

    model = AcousticHddSentinelCNN(
        num_classes=len(classes),
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    prev_normal_logit_bias = float(model.normal_logit_bias.item())

    print("\n[1/3] Kalibracja prototypów i progów OOD bez SpecAugment...")
    calibrate_open_set_prototypes(
        model=model,
        dataset_dir=dataset_dir,
        classes=classes,
        batch_size=32,
        num_workers=0,
        device=device,
        percentile=5.0,
        threshold_min=args.ood_threshold_min,
        threshold_max=0.65,
        gamma=12.0,
        use_smpc=use_smpc,
        smpc_subcenters=model.smpc_subcenters,
        spherical_kmeans_fn=spherical_kmeans,
        target_val_fpr=(args.target_val_fpr if args.target_val_fpr > 0 else None),
    )
    # set_fault_prototypes() zeruje normal_logit_bias; bez rekalibracji przywróć wartość z checkpointu.
    if args.target_val_fpr <= 0:
        model.normal_logit_bias.fill_(float(prev_normal_logit_bias))
    print(f"   normal_logit_bias: {prev_normal_logit_bias:.2f} -> {float(model.normal_logit_bias.item()):.2f}")

    ckpt["state_dict"] = model.state_dict()
    ckpt["open_set_calibrated"] = True
    ckpt["normal_logit_bias"] = float(model.normal_logit_bias.item())
    torch.save(ckpt, best_model_path)
    print(f"-> Zaktualizowano wagi w {best_model_path}")

    print("\n[2/3] Ewaluacja na zbiorze testowym...")
    model.eval()
    y_true = []
    y_pred = []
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

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    summary = {
        "test_metrics": {
            "loss": float(test_loss),
            "accuracy": float(test_acc),
        },
        "classes": classes,
        "detailed_metrics": report_dict,
        "total_test_samples": len(y_true),
    }
    with open(output_dir / "test_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[3/3] Eksport do ONNX z wbudowaną detekcją OOD...")
    export_pipeline(
        weights_path=str(best_model_path),
        output_dir=str(exported_dir),
        classes_path=str(output_dir / "classes.json"),
        calibration_dir=str(dataset_dir / "train"),
        eval_dir=str(dataset_dir / "validate"),
        sync_android=args.sync_android,
    )

    print("\n[OK] Kalibracja, ewaluacja i eksport zakończone sukcesem!")


if __name__ == "__main__":
    main()
