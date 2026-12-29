"""
HDD Acoustic Sentinel — Porównanie Komitetów Modeli (Ensembles) z Modelem Bazowym (PyTorch)
Single Source of Truth: ADR-001, AGENTS.md, NOTES.md

Skrypt:
1. Opcjonalnie trenuje komitet (train_ensemble.run_ensemble_pipeline -> train_cnn.run_training), z --use-smpc.
2. Wczytuje model bazowy i członków komitetu (architektura z buforów checkpointu), sprawdza, czy
   fused_ensemble_model.pt odpowiada członkom (ValueError przy niezgodności).
3. Porównuje modele na zbiorze --split (domyślnie validate: ranking i wybór nie mogą korzystać z test).
   Progi OOD/bias członków kalibrowano na validate, więc to porównanie jest in-sample.
4. Generuje raport (JSON, CSV) oraz wykres (PNG).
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

from train_ensemble import (
    evaluate_predictions,
    extract_state_dict,
    load_member_model,
    predict_probs,
    run_ensemble_pipeline,
    seed_from_member_path,
    sorted_member_paths,
    split_loader,
    verify_fused_matches_members,
)
from dataset_pytorch import resolve_dataset_dir, discover_classes_and_files
from hdd_audio_encoder import check_checkpoint_manifest


def evaluate_single_pytorch_model(
    model_path: Path,
    loader,
    y_true: np.ndarray,
    class_names: List[str],
    device: torch.device
) -> Dict:
    """Ewaluuje pojedynczy zapisany model PyTorch na podanym DataLoaderze."""
    if not model_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku modelu: {model_path}")
    print(f"Wczytywanie modelu: {model_path}")
    model, _ = load_member_model(model_path, len(class_names), device)
    return evaluate_predictions(y_true, predict_probs(model, loader, device), class_names)


def evaluate_ensemble_models(
    member_paths: List[Path],
    loader,
    y_true: np.ndarray,
    class_names: List[str],
    device: torch.device,
    fused_path: Path = None
) -> Tuple[Dict[str, Dict], Dict]:
    """
    Ewaluuje członków komitetu oraz Soft Voting. Gdy fused_ensemble_model.pt istnieje, musi zawierać
    dokładnie tych członków (te same tensory, ta sama kolejność, zgodne seeds), inaczej ValueError.
    """
    if not member_paths:
        raise ValueError("Brak członków komitetu do ewaluacji.")
    member_metrics: Dict[str, Dict] = {}
    member_probs_list: List[np.ndarray] = []
    member_states = []
    for p in member_paths:
        m, ckpt = load_member_model(p, len(class_names), device)
        member_states.append(extract_state_dict(ckpt))
        probs_arr = predict_probs(m, loader, device)
        member_probs_list.append(probs_arr)
        member_metrics[p.stem] = evaluate_predictions(y_true, probs_arr, class_names)
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if fused_path is not None and Path(fused_path).exists():
        verify_fused_matches_members(
            torch.load(fused_path, map_location="cpu", weights_only=True),
            member_states,
            [seed_from_member_path(p) for p in member_paths],
        )
        print(f"[OK] {Path(fused_path).name} zgodny z {len(member_paths)} członkami.")
    # Soft Voting = średnia prawdopodobieństw członków (FusedEnsemblePyTorch.forward), zgodność sprawdzona wyżej.
    ensemble_probs = np.mean(member_probs_list, axis=0)
    ensemble_metrics = evaluate_predictions(y_true, ensemble_probs, class_names)
    return member_metrics, ensemble_metrics


def _strip_predictions(metrics: Dict) -> Dict:
    return {k: v for k, v in metrics.items() if k != "predictions"}


def save_comparison_outputs(
    comparison: Dict[str, Dict],
    class_names: List[str],
    output_dir: Path,
    split: str = "validate",
) -> None:
    """Zapisuje zestawienie porównawcze komitetu i modelu bazowego w formatach JSON, CSV i PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = {name: _strip_predictions(m) for name, m in comparison.items()}
    with open(output_dir / "ensemble_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "split": split,
            "in_sample_note": ("Progi OOD i normal_logit_bias kalibrowano na validate: porównanie in-sample."
                               if split == "validate" else "Test: raport końcowy, nie do wyboru wariantu."),
            "models": serializable,
        }, f, indent=2)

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
    ax1.set_title(f"Baseline vs Ensemble on {split} (Accuracy & Macro F1)")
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
    parser.add_argument("--ensemble-dir", type=str, default=str(PROJECT_ROOT / "training_output" / "ensemble"),
                        help="Katalog komitetu (domyślnie jak train_ensemble; stary komitet: training_output)")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "dataset_encoded"))
    parser.add_argument("--split", type=str, default="validate", choices=["validate", "test"],
                        help="Zbiór porównania (domyślnie validate; test tylko do raportu końcowego, nie do wyboru)")
    parser.add_argument("--train-epochs", type=int, default=None, help="Opcjonalny trening komitetu przed porównaniem")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Ziarna komitetu dla --train-epochs")
    parser.add_argument("--use-smpc", action="store_true", default=False, help="Głowica SMPC dla --train-epochs")
    parser.add_argument("--overwrite", action="store_true", default=False, help="Nadpisz istniejący komitet (--train-epochs)")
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
    if args.split == "test":
        print("[UWAGA] Porównanie na test: nie wybieraj na tej podstawie wariantu (użyj validate).")
    classes, _, _ = discover_classes_and_files(ds_dir / "train")

    if args.train_epochs is not None:
        run_ensemble_pipeline(
            dataset_dir=ds_dir,
            output_dir=ensemble_dir,
            seeds=args.seeds,
            use_smpc=args.use_smpc,
            overwrite=args.overwrite,
            epochs=args.train_epochs,
        )

    for p in [baseline_path, *sorted_member_paths(ensemble_dir)]:
        if p.is_file():
            check_checkpoint_manifest(torch.load(p, map_location="cpu", weights_only=True), ds_dir, p.name)
    loader, y_true = split_loader(ds_dir, args.split, classes)

    comparison: Dict[str, Dict] = {}
    comparison["Baseline"] = evaluate_single_pytorch_model(baseline_path, loader, y_true, classes, device)

    member_paths = sorted_member_paths(ensemble_dir)
    fused_path = ensemble_dir / "fused_ensemble_model.pt"
    if not member_paths:
        raise FileNotFoundError(
            f"Nie znaleziono modeli komitetu w {ensemble_dir}. "
            "Uruchom train_ensemble.py lub podaj --train-epochs N."
        )

    member_metrics, ensemble_metrics = evaluate_ensemble_models(
        member_paths=member_paths,
        loader=loader,
        y_true=y_true,
        class_names=classes,
        device=device,
        fused_path=fused_path,
    )
    comparison.update(member_metrics)
    comparison["Ensemble (Soft Voting)"] = ensemble_metrics

    ranked = sorted(comparison.items(), key=lambda kv: kv[1]["macro_f1"], reverse=True)
    print("\n" + "=" * 75)
    print(f"Ranking na '{args.split}' (macro F1)")
    print(f"{'Model':<28} | {'Accuracy':<10} | {'Macro F1':<10} | {'Weighted F1':<10}")
    print("-" * 75)
    for name, m in ranked:
        print(f"{name:<28} | {m['accuracy']*100:6.2f}%    | {m['macro_f1']*100:6.2f}%    | {m['weighted_f1']*100:6.2f}%")
    print("=" * 75)

    save_comparison_outputs(dict(ranked), classes, ensemble_dir, split=args.split)
    print(f"[OK] Zapisano raporty porównawcze do: {ensemble_dir}")


if __name__ == "__main__":
    main()
