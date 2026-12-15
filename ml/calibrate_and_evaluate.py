"""
Kalibracja prototypów Open-Set OOD oraz eksport modelu.
Single Source of Truth: ADR-001 & AGENTS.md
"""

import os
import sys
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ml"))

from model_cnn import AcousticHddSentinelCNN
from dataset_pytorch import resolve_dataset_dir, create_pytorch_dataloaders, calibrate_open_set_prototypes
from train_cnn import spherical_kmeans
from export_model import export_pipeline


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    dataset_dir = resolve_dataset_dir(str(PROJECT_ROOT / "dataset_encoded"))
    output_dir = PROJECT_ROOT / "training_output"
    best_model_path = output_dir / "best_hdd_cnn_model.pt"

    _, _, test_loader, classes, _ = create_pytorch_dataloaders(
        dataset_dir=dataset_dir,
        batch_size=32,
        preload=True,
        num_workers=2
    )

    print(f"Klasy: {classes}")
    model = AcousticHddSentinelCNN(num_classes=len(classes)).to(device)
    ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print("\n[1/3] Kalibracja prototypów i progów OOD bez SpecAugment...")
    use_smpc = bool(ckpt.get("use_smpc", False)) or bool(model.use_smpc_head.item())
    calibrate_open_set_prototypes(
        model=model,
        dataset_dir=dataset_dir,
        classes=classes,
        batch_size=32,
        num_workers=2,
        device=device,
        percentile=5.0,
        threshold_min=0.35,
        threshold_max=0.65,
        gamma=12.0,
        use_smpc=use_smpc,
        smpc_subcenters=model.smpc_subcenters,
        spherical_kmeans_fn=spherical_kmeans,
    )

    ckpt["state_dict"] = model.state_dict()
    ckpt["open_set_calibrated"] = True
    torch.save(ckpt, best_model_path)
    print(f"-> Zaktualizowano wagi w {best_model_path}")

    print("\n[2/3] Ewaluacja na zbiorze testowym...")
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b = x_b.to(device)
            probs = model(x_b)
            preds = torch.argmax(probs, dim=-1)
            y_true.extend(y_b.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    report_text = classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True, zero_division=0)
    print("\n" + report_text)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    summary = {
        "classes": classes,
        "detailed_metrics": report_dict,
        "total_test_samples": len(y_true)
    }
    with open(output_dir / "test_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[3/3] Eksport do ONNX z wbudowaną detekcją OOD...")
    exported_dir = PROJECT_ROOT / "exported_models"
    export_pipeline(
        weights_path=str(best_model_path),
        output_dir=str(exported_dir),
        classes_path=str(output_dir / "classes.json")
    )

    # Kopiowanie wyeksportowanych modeli ONNX do katalogu assets aplikacji Android
    android_assets_dir = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets"
    if android_assets_dir.exists():
        for fname in ("best_hdd_cnn_model.onnx", "best_hdd_cnn_model_int8.onnx"):
            src = exported_dir / fname
            if src.exists():
                shutil.copy2(src, android_assets_dir / fname)
                print(f"-> Skopiowano {fname} do {android_assets_dir}")

    print("\n[OK] Kalibracja, ewaluacja i eksport zakończone sukcesem!")


if __name__ == "__main__":
    main()
