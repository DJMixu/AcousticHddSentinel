"""
HDD Acoustic Sentinel — Trening i Ewaluacja Komitetu Modeli (Seed Ensembling w PyTorch)
Single Source of Truth: ADR-001, AGENTS.md, NOTES.md

Moduł implementuje:
1. Trening N modeli 2D CNN o identycznej architekturze, ale z różnymi ziarnami losowości (seed).
2. Różną inicjalizację wag, różną kolejność próbek (shuffle) oraz różne maskowania SpecAugment/Dropout.
3. Inferencję komitetową (Soft Voting): uśrednianie wektorów prawdopodobieństw Softmax.
4. Ewaluację na zbiorze testowym z generowaniem macierzy pomyłek i raportu klasyfikacyjnego.
5. Zestawienie zysku: pojedyncze modele składowe vs Komitet (Ensemble).
6. Fuzję modeli do jednego modułu PyTorch dla jednolitej inferencji.
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model_cnn import build_hdd_cnn_model, AcousticHddSentinelCNN, FusedEnsemblePyTorch, INPUT_SHAPE
from dataset_pytorch import (
    resolve_dataset_dir,
    discover_classes_and_files,
    create_pytorch_dataloaders,
    calibrate_open_set_prototypes,
    HddNpyDataset,
)
from train_cnn import (
    SubCenterArcMarginLoss,
    plot_and_save_confusion_matrix,
    train_one_epoch,
    evaluate_epoch,
    spherical_kmeans,
)
from torch.utils.data import DataLoader


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str]
) -> Dict:
    y_pred = np.argmax(probs, axis=1)
    label_ids = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))

    report = classification_report(
        y_true, y_pred,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    per_class_f1 = {}
    for c_name in class_names:
        per_class_f1[c_name] = float(report[c_name]["f1-score"])

    return {
        "accuracy": acc,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "report": report,
        "predictions": y_pred
    }


def train_single_ensemble_member(
    seed: int,
    epochs: int,
    train_files: List[Path],
    train_labels: List[int],
    val_files: List[Path],
    val_labels: List[int],
    class_names: List[str],
    class_weights: torch.Tensor,
    output_model_path: Path,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 3e-4,
    dropout_rate: float = 0.35,
    patience: int = 10,
    use_smpc: bool = False,
    smpc_subcenters: int = 3,
    smpc_margin: float = 0.25,
    smpc_scale: float = 16.0,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    device: torch.device = torch.device("cpu")
) -> nn.Module:
    print(f"\n--- Trening modelu komitetu: Seed = {seed} ---")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if train_loader is None or val_loader is None:
        train_ds = HddNpyDataset(train_files, train_labels, is_training=True, augment=True, preload=True)
        val_ds = HddNpyDataset(val_files, val_labels, is_training=False, augment=False, preload=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_hdd_cnn_model(
        num_classes=len(class_names),
        dropout_rate=dropout_rate,
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
        smpc_scale=smpc_scale,
    ).to(device)

    if use_smpc:
        criterion = SubCenterArcMarginLoss(
            scale=smpc_scale,
            margin=smpc_margin,
            class_weights=class_weights.to(device),
            label_smoothing=0.03,
        )
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n != "smpc_prototypes"]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
            {"params": [model.smpc_prototypes], "lr": lr, "weight_decay": 0.0},
        ])
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.03)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    saved_best = False
    label_ids = list(range(len(class_names)))
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_targets, val_preds = evaluate_epoch(model, val_loader, criterion, device)
        val_macro_f1 = float(f1_score(val_targets, val_preds, labels=label_ids, average="macro", zero_division=0))
        scheduler.step(val_macro_f1)

        improved = (val_macro_f1 > best_val_macro_f1 + 1e-6) or (
            abs(val_macro_f1 - best_val_macro_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved and np.isfinite(val_loss):
            best_val_macro_f1 = val_macro_f1
            best_val_loss = val_loss
            patience_counter = 0
            saved_best = True
            torch.save(model.state_dict(), output_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [EarlyStopping] Seed {seed}: zatrzymanie po epoce {epoch} (val_macro_f1={best_val_macro_f1:.4f}).")
                break

    if not saved_best:
        raise RuntimeError(f"Nie zapisano żadnego poprawnego checkpointu dla seed={seed}.")

    # Załaduj najlepsze wagi (bezpieczna deserializacja)
    saved_obj = torch.load(output_model_path, map_location=device, weights_only=True)
    state_to_load = saved_obj["state_dict"] if isinstance(saved_obj, dict) and "state_dict" in saved_obj else saved_obj
    model.load_state_dict(state_to_load)
    model.eval()

    # Kalibracja prototypów Open-Set OOD bez SpecAugment (wspólna funkcja z dataset_pytorch.py)
    print("  -> Kalibracja prototypów Open-Set OOD (bez SpecAugment)...")
    calibrate_open_set_prototypes(
        model=model,
        train_files=train_files,
        train_labels=train_labels,
        val_files=val_files,
        val_labels=val_labels,
        classes=class_names,
        batch_size=batch_size,
        num_workers=0,
        device=device,
        percentile=5.0,
        threshold_min=0.35,
        threshold_max=0.65,
        gamma=12.0,
        use_smpc=use_smpc,
        smpc_subcenters=smpc_subcenters,
        spherical_kmeans_fn=spherical_kmeans,
    )
    checkpoint_data = {
        "seed": seed,
        "state_dict": model.state_dict(),
        "classes": class_names,
        "num_classes": len(class_names),
        "use_smpc": use_smpc,
        "open_set_calibrated": True,
        "val_macro_f1": best_val_macro_f1,
        "min_val_loss": best_val_loss
    }
    torch.save(checkpoint_data, output_model_path)
    print(f"  -> Zapisano model ze skalibrowanymi prototypami OOD: {output_model_path} (val_macro_f1: {best_val_macro_f1:.4f})")
    return model


def run_ensemble_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    seeds: Optional[List[int]] = None,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    use_smpc: bool = False,
    balance_by_recording: bool = True,
):
    seeds = [42, 123, 777] if seeds is None else list(seeds)
    print("=" * 70)
    print("TRENING KOMITETU MODELI 2D CNN (PYTORCH SEED ENSEMBLE)")
    print("=" * 70)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    train_loader, val_loader, test_loader, classes, class_weights = create_pytorch_dataloaders(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        num_workers=0,
        augment_train=True,
        preload=True,
        balance_by_recording=balance_by_recording,
    )
    train_files = train_loader.dataset.file_paths
    train_labels = train_loader.dataset.labels
    val_files = val_loader.dataset.file_paths
    val_labels = val_loader.dataset.labels

    output_dir.mkdir(parents=True, exist_ok=True)
    trained_models = []

    individual_metrics = {}
    model_probabilities = []
    y_test_batches = []

    for idx, seed in enumerate(seeds, start=1):
        m_path = output_dir / f"ensemble_model_{idx}_seed_{seed}.pt"
        model = train_single_ensemble_member(
            seed=seed,
            epochs=epochs,
            train_files=train_files,
            train_labels=train_labels,
            val_files=val_files,
            val_labels=val_labels,
            class_names=classes,
            class_weights=class_weights,
            output_model_path=m_path,
            batch_size=batch_size,
            lr=lr,
            use_smpc=use_smpc,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device
        )

        probs_batches = []
        collect_y = (idx == 1)
        with torch.no_grad():
            for x_b, y_b in test_loader:
                probs_batches.append(model(x_b.to(device), return_logits=False).cpu().numpy())
                if collect_y:
                    y_test_batches.append(y_b.numpy())
        if collect_y:
            y_test = np.concatenate(y_test_batches, axis=0)

        probs = np.concatenate(probs_batches, axis=0)
        model_probabilities.append(probs)

        model_cpu = model.cpu()
        trained_models.append(model_cpu)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        metrics = evaluate_predictions(y_test, probs, classes)
        individual_metrics[f"Seed {seed}"] = metrics
        print(f"  [Seed {seed}] Test Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")

    # Soft Voting
    ensemble_probs = np.mean(model_probabilities, axis=0)
    ensemble_metrics = evaluate_predictions(y_test, ensemble_probs, classes)

    # Zapis zfuzowanego modelu zgodnie ze ścieżką AGENTS.md
    fused_model = FusedEnsemblePyTorch(trained_models)
    fused_path = output_dir / "fused_ensemble_model.pt"
    torch.save({
        "state_dict": fused_model.state_dict(),
        "seeds": seeds,
        "classes": classes,
        "num_classes": len(classes),
        "use_smpc": use_smpc,
    }, fused_path)
    print(f"\n[OK] Zfuzowany model komitetu zapisany do: {fused_path}")

    # Podsumowanie
    print("\n" + "=" * 70)
    print("WYNIKI KOMITETU VS MODELE INDYWIDUALNE")
    print("=" * 70)
    print(f"{'Model':<15} | {'Accuracy':<10} | {'Weighted F1':<12} | {'Macro F1':<10}")
    print("-" * 55)
    for name, m in individual_metrics.items():
        print(f"{name:<15} | {m['accuracy']*100:6.2f}%    | {m['weighted_f1']*100:8.2f}%   | {m['macro_f1']*100:6.2f}%")
    print("-" * 55)
    print(f"{'KOMITET':<15} | {ensemble_metrics['accuracy']*100:6.2f}%    | {ensemble_metrics['weighted_f1']*100:8.2f}%   | {ensemble_metrics['macro_f1']*100:6.2f}%")
    print("=" * 70)

    plot_and_save_confusion_matrix(
        y_test, ensemble_metrics["predictions"], classes, output_dir / "ensemble_confusion_matrix.png"
    )

    summary = {
        "seeds": seeds,
        "classes": classes,
        "individual_metrics": {k: {m: v for m, v in val.items() if m != "predictions"} for k, val in individual_metrics.items()},
        "ensemble_metrics": {m: v for m, v in ensemble_metrics.items() if m != "predictions"}
    }
    with open(output_dir / "ensemble_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Trening komitetu modeli w PyTorch.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--use-smpc", action="store_true", default=False)
    parser.add_argument("--no-recording-balance", action="store_true", default=False)
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "training_output"))
    args = parser.parse_args()

    ds_dir = resolve_dataset_dir(args.dataset_dir)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    run_ensemble_pipeline(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_smpc=args.use_smpc,
        balance_by_recording=not args.no_recording_balance,
    )


if __name__ == "__main__":
    main()
