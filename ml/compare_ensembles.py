"""
HDD Acoustic Sentinel — Porównanie Komitetów Modeli (Ensembles) z Modelem Bazowym (PyTorch)
Single Source of Truth: ADR-001, AGENTS.md, NOTES.md

Skrypt:
1. Trenuje na GPU/CPU komitety modeli w PyTorch (Seed Ensembles z seeds=[42, 123, 777]) dla wybranych epok (np. 25, 30, 40).
2. Wczytuje i ewaluuje model bazowy (training_output/best_hdd_cnn_model.pt).
3. Porównuje wszystkie konfiguracje komitetów z modelem bazowym.
4. Generuje zbiorczy raport numeryczny (JSON, CSV) oraz wielopanelowy wykres (PNG).
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from torch.utils.data import DataLoader

from model_cnn import build_hdd_cnn_model, FusedEnsemblePyTorch
from dataset_pytorch import (
    resolve_dataset_dir,
    discover_classes_and_files,
    HddNpyDataset,
)
from train_ensemble import run_ensemble_pipeline, evaluate_predictions


def _extract_state_dict_and_smpc(checkpoint: object) -> Tuple[Dict[str, torch.Tensor], bool, int]:
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
        use_smpc = bool(checkpoint.get("use_smpc", False))
    else:
        state_dict = checkpoint
        use_smpc = False
    if isinstance(state_dict, dict):
        if "use_smpc_head" in state_dict:
            use_smpc = bool(state_dict["use_smpc_head"].item())
        sub_t = state_dict.get("smpc_prototypes")
        smpc_subcenters = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3
    else:
        smpc_subcenters = 3
    return state_dict, use_smpc, smpc_subcenters


def evaluate_single_pytorch_model(
    model_path: Path,
    test_loader,
    y_true: np.ndarray,
    class_names: List[str],
    device: torch.device
) -> Dict:
    """Ewaluuje pojedynczy zapisany model PyTorch na DataLoaderze testowym."""
    if not model_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku modelu: {model_path}")

    print(f"Wczytywanie modelu: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    state_dict, use_smpc, smpc_subcenters = _extract_state_dict_and_smpc(checkpoint)
    model = build_hdd_cnn_model(
        num_classes=len(class_names),
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    probs_list = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            p = model(x_b, return_logits=False)
            probs_list.append(p.cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)

    return evaluate_predictions(y_true, probs, class_names)


def evaluate_ensemble_models(
    member_paths: List[Path],
    test_loader,
    y_true: np.ndarray,
    class_names: List[str],
    device: torch.device,
    fused_path: Path = None
) -> Tuple[Dict[str, Dict], Dict]:
    """Ewaluuje członków komitetu oraz zagregowany komitet Soft Voting (FusedEnsemblePyTorch)."""
    member_metrics: Dict[str, Dict] = {}
    member_probs_list: List[np.ndarray] = []
    has_fused_file = fused_path is not None and fused_path.exists()

    members = []
    for p in member_paths:
        ckpt = torch.load(p, map_location=device, weights_only=True)
        state, use_smpc, smpc_subcenters = _extract_state_dict_and_smpc(ckpt)
        m = build_hdd_cnn_model(
            num_classes=len(class_names),
            use_smpc_head=use_smpc,
            smpc_subcenters=smpc_subcenters,
        )
        m.load_state_dict(state)
        m.to(device)
        m.eval()

        probs_batches = []
        with torch.no_grad():
            for x_b, _ in test_loader:
                probs_batches.append(m(x_b.to(device), return_logits=False).cpu().numpy())
        probs_arr = np.concatenate(probs_batches, axis=0)
        member_probs_list.append(probs_arr)
        member_metrics[p.stem] = evaluate_predictions(y_true, probs_arr, class_names)

        if has_fused_file:
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            members.append(m)

    if has_fused_file:
        fused_ckpt = torch.load(fused_path, map_location=device, weights_only=True)
        fused_state = fused_ckpt.get("state_dict") or fused_ckpt.get("model_state_dict") or fused_ckpt
        member_indices = {int(k.split(".")[1]) for k in fused_state.keys() if k.startswith("models.") and k.split(".")[1].isdigit()}
        n_members = max(member_indices) + 1 if member_indices else len(member_paths)
        fused_members = []
        for idx in range(n_members):
            prefix = f"models.{idx}."
            sub_state = {k[len(prefix):]: v for k, v in fused_state.items() if k.startswith(prefix)}
            _, use_smpc_i, sub_i = _extract_state_dict_and_smpc(sub_state)
            fused_members.append(build_hdd_cnn_model(
                num_classes=len(class_names),
                use_smpc_head=use_smpc_i,
                smpc_subcenters=sub_i,
            ))
        fused = FusedEnsemblePyTorch(fused_members)
        fused.load_state_dict(fused_state)
        fused.to(device)
        fused.eval()
        ens_batches = []
        with torch.no_grad():
            for x_b, _ in test_loader:
                ens_batches.append(fused(x_b.to(device), return_logits=False).cpu().numpy())
        ensemble_probs = np.concatenate(ens_batches, axis=0)
    else:
        ensemble_probs = np.mean(member_probs_list, axis=0)

    ensemble_metrics = evaluate_predictions(y_true, ensemble_probs, class_names)
    return member_metrics, ensemble_metrics


def _strip_predictions(metrics: Dict) -> Dict:
    return {k: v for k, v in metrics.items() if k != "predictions"}


def save_comparison_outputs(
    comparison: Dict[str, Dict],
    class_names: List[str],
    output_dir: Path
) -> None:
    """Zapisuje zestawienie porównawcze komitetu i modelu bazowego w formatach JSON, CSV i PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = {name: _strip_predictions(m) for name, m in comparison.items()}
    with open(output_dir / "ensemble_comparison.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    csv_path = output_dir / "ensemble_comparison.csv"
    fieldnames = ["model", "accuracy", "macro_f1", "weighted_f1"] + [f"f1_{c}" for c in class_names]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, m in serializable.items():
            row = {
                "model": name,
                "accuracy": f"{m['accuracy']:.6f}",
                "macro_f1": f"{m['macro_f1']:.6f}",
                "weighted_f1": f"{m['weighted_f1']:.6f}",
            }
            for c in class_names:
                row[f"f1_{c}"] = f"{m['per_class_f1'].get(c, 0.0):.6f}"
            writer.writerow(row)

    names = list(serializable.keys())
    accs = [serializable[n]["accuracy"] * 100.0 for n in names]
    macros = [serializable[n]["macro_f1"] * 100.0 for n in names]
    x = np.arange(len(names))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.bar(x - width / 2, accs, width, label="Accuracy (%)")
    ax1.bar(x + width / 2, macros, width, label="Macro F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right")
    ax1.set_ylim(0, 105)
    ax1.set_title("Baseline vs Ensemble (Accuracy & Macro F1)")
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    for c in class_names:
        c_f1s = [serializable[n]["per_class_f1"].get(c, 0.0) * 100.0 for n in names]
        ax2.plot(names, c_f1s, marker="o", label=c)
    ax2.set_ylim(0, 105)
    ax2.set_title("Per-Class F1 Comparison (%)")
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(output_dir / "ensemble_comparison.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Porównanie komitetów PyTorch z modelem bazowym.")
    parser.add_argument("--baseline-path", type=str, default=str(PROJECT_ROOT / "training_output" / "best_hdd_cnn_model.pt"))
    parser.add_argument("--ensemble-dir", type=str, default=str(PROJECT_ROOT / "training_output"))
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"))
    parser.add_argument("--train-epochs", type=int, default=None, help="Opcjonalny trening komitetu przed porównaniem")
    args = parser.parse_args()

    ds_dir = resolve_dataset_dir(args.dataset_dir)
    ensemble_dir = Path(args.ensemble_dir)
    if not ensemble_dir.is_absolute():
        ensemble_dir = PROJECT_ROOT / ensemble_dir
    baseline_path = Path(args.baseline_path)
    if not baseline_path.is_absolute():
        baseline_path = PROJECT_ROOT / baseline_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")
    classes, _, _ = discover_classes_and_files(ds_dir / "train")
    _, test_files, test_labels = discover_classes_and_files(ds_dir / "test", expected_classes=classes)
    test_ds = HddNpyDataset(test_files, test_labels, is_training=False, augment=False, preload=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    y_true = np.array(test_labels)

    if args.train_epochs is not None:
        run_ensemble_pipeline(
            dataset_dir=ds_dir,
            output_dir=ensemble_dir,
            epochs=args.train_epochs,
        )

    comparison: Dict[str, Dict] = {}
    baseline_metrics = evaluate_single_pytorch_model(baseline_path, test_loader, y_true, classes, device)
    comparison["Baseline"] = baseline_metrics

    member_paths = sorted(ensemble_dir.glob("ensemble_model_*_seed_*.pt"))
    fused_path = ensemble_dir / "fused_ensemble_model.pt"
    if not member_paths and not fused_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono modeli komitetu w {ensemble_dir}. "
            "Uruchom train_ensemble.py lub podaj --train-epochs N."
        )

    member_metrics, ensemble_metrics = evaluate_ensemble_models(
        member_paths=member_paths,
        test_loader=test_loader,
        y_true=y_true,
        class_names=classes,
        device=device,
        fused_path=fused_path,
    )
    comparison.update(member_metrics)
    comparison["Ensemble (Soft Voting)"] = ensemble_metrics

    print("\n" + "=" * 75)
    print(f"{'Model':<28} | {'Accuracy':<10} | {'Macro F1':<10} | {'Weighted F1':<10}")
    print("-" * 75)
    for name, m in comparison.items():
        print(f"{name:<28} | {m['accuracy']*100:6.2f}%    | {m['macro_f1']*100:6.2f}%    | {m['weighted_f1']*100:6.2f}%")
    print("=" * 75)

    save_comparison_outputs(comparison, classes, ensemble_dir)
    print(f"[OK] Zapisano raporty porównawcze do: {ensemble_dir}")


if __name__ == "__main__":
    main()
