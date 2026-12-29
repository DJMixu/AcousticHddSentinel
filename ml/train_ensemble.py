"""
HDD Acoustic Sentinel — Trening i Ewaluacja Komitetu Modeli (Seed Ensembling w PyTorch)
Single Source of Truth: ADR-001, AGENTS.md, NOTES.md

Moduł implementuje:
1. Trening N modeli przez `train_cnn.run_training` (te same flagi, domyślne wartości, kalibracja OOD/biasu
   i provenance co pojedynczy model), każdy z innym ziarnem, w osobnym podkatalogu `ensemble_member_<i>_seed_<s>/`.
2. Kopię checkpointu członka do `ensemble_model_<i>_seed_<s>.pt` oraz fuzję do `fused_ensemble_model.pt`
   (FusedEnsemblePyTorch, Soft Voting) z metadanymi (seeds, classes, use_smpc, member_files).
3. Ranking członków i komitetu na zbiorze `validate` (nie `test`). Uwaga: progi OOD i normal_logit_bias
   każdego członka są kalibrowane na validate, więc ten ranking jest in-sample (optymistyczny).

Użycie (każda flaga spoza --seeds/--output-dir trafia do train_cnn bez zmian):
    python ml/train_ensemble.py --seeds 42 123 777 --use-smpc --epochs 35 --output-dir training_output/ensemble
"""

import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model_cnn import build_hdd_cnn_model, FusedEnsemblePyTorch
from dataset_pytorch import discover_classes_and_files, HddNpyDataset
from hdd_audio_encoder import check_checkpoint_manifest
import train_cnn

DEFAULT_SEEDS = [42, 123, 777]
SELECTION_SPLIT = "validate"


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


def validate_seeds(seeds: Optional[Sequence[int]]) -> List[int]:
    """None -> DEFAULT_SEEDS; pusta lista lub duplikaty -> ValueError."""
    if seeds is None:
        return list(DEFAULT_SEEDS)
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("seeds nie może być puste: komitet wymaga co najmniej jednego modelu.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Powtórzone ziarna w seeds: {seeds}")
    return seeds


def train_cnn_kwargs_from_argv(argv: Sequence[str]) -> Dict[str, Any]:
    """
    Argumenty run_training dokładnie tak, jak zbudowałby je `python ml/train_cnn.py <argv>`
    (ten sam parser i te same domyślne wartości). train_cnn.main jest wywoływane z podmienionym
    run_training, które tylko zapamiętuje argumenty: nic nie jest trenowane.
    """
    captured: Dict[str, Any] = {}

    def _capture(**kwargs):
        captured.update(kwargs)

    original_run, original_argv = train_cnn.run_training, sys.argv
    try:
        train_cnn.run_training = _capture
        sys.argv = ["train_cnn.py", *argv]
        train_cnn.main()
    finally:
        train_cnn.run_training = original_run
        sys.argv = original_argv
    if not captured:
        raise RuntimeError("train_cnn.main nie wywołało run_training: nie można ustalić argumentów treningu.")
    return captured


def member_checkpoint_name(idx: int, seed: int) -> str:
    return f"ensemble_model_{idx}_seed_{seed}.pt"


def sorted_member_paths(ensemble_dir: Path) -> List[Path]:
    """ensemble_model_<i>_seed_<s>.pt posortowane numerycznie po i (glob sortuje _10_ przed _2_)."""
    paths = []
    for p in Path(ensemble_dir).glob("ensemble_model_*_seed_*.pt"):
        parts = p.stem.split("_")
        try:
            paths.append((int(parts[2]), int(parts[4]), p))
        except (IndexError, ValueError):
            continue
    return [p for _, _, p in sorted(paths)]


def seed_from_member_path(path: Path) -> int:
    return int(Path(path).stem.split("_")[4])


def extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def build_model_from_state(state: Dict[str, torch.Tensor], num_classes: int) -> torch.nn.Module:
    """Architektura (use_smpc, M) wynika z buforów state_dict, nie z domysłów."""
    use_smpc = bool(state["use_smpc_head"].item()) if "use_smpc_head" in state else False
    sub_t = state.get("smpc_prototypes")
    m = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3
    model = build_hdd_cnn_model(num_classes=num_classes, use_smpc_head=use_smpc, smpc_subcenters=m)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_member_model(path: Path, num_classes: int, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    """Zwraca (model, checkpoint); state_dict z pliku: extract_state_dict(checkpoint)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model_from_state(extract_state_dict(ckpt), num_classes).to(device)
    return model, ckpt


def verify_fused_matches_members(
    fused_ckpt: Any,
    member_states: Sequence[Dict[str, torch.Tensor]],
    member_seeds: Optional[Sequence[int]] = None,
) -> None:
    """
    ValueError, gdy fused_ensemble_model.pt nie odpowiada członkom: inna liczba modeli, inne klucze,
    inny tensor (porównanie dokładne) albo metadane `seeds` niezgodne z ziarnami z nazw plików.
    """
    fused_state = extract_state_dict(fused_ckpt)
    indices = {int(k.split(".")[1]) for k in fused_state if k.startswith("models.") and k.split(".")[1].isdigit()}
    if len(indices) != len(member_states) or indices != set(range(len(member_states))):
        raise ValueError(
            f"fused_ensemble_model.pt ma {len(indices)} modeli, a katalog {len(member_states)} członków."
        )
    for i, member in enumerate(member_states):
        prefix = f"models.{i}."
        sub = {k[len(prefix):]: v for k, v in fused_state.items() if k.startswith(prefix)}
        if set(sub) != set(member):
            raise ValueError(f"Model {i} komitetu ma inne klucze state_dict niż członek {i}.")
        for k, v in member.items():
            if not torch.equal(sub[k].cpu(), v.cpu()):
                raise ValueError(f"Model {i} komitetu różni się od członka {i} (tensor {k}).")
    fused_seeds = fused_ckpt.get("seeds") if isinstance(fused_ckpt, dict) and "state_dict" in fused_ckpt else None
    if fused_seeds is not None and member_seeds is not None and list(fused_seeds) != list(member_seeds):
        raise ValueError(f"Ziarna komitetu {list(fused_seeds)} != ziarna członków {list(member_seeds)}.")


def split_loader(dataset_dir: Path, split: str, classes: List[str], batch_size: int = 32) -> Tuple[DataLoader, np.ndarray]:
    _, files, labels = discover_classes_and_files(Path(dataset_dir) / split, expected_classes=classes)
    ds = HddNpyDataset(files, labels, is_training=False, augment=False, preload=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0), np.array(labels)


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = [model(x_b.to(device), return_logits=False).cpu().numpy() for x_b, _ in loader]
    return np.concatenate(out, axis=0)


def _strip(metrics: Dict) -> Dict:
    return {k: v for k, v in metrics.items() if k != "predictions"}


def run_ensemble_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    seeds: Optional[List[int]] = None,
    use_smpc: Optional[bool] = None,
    overwrite: bool = False,
    train_kwargs: Optional[Dict[str, Any]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """
    Trenuje członków przez train_cnn.run_training i zapisuje komitet.

    train_kwargs: pełne argumenty run_training (np. z train_cnn_kwargs_from_argv). Domyślnie: domyślne
    wartości CLI train_cnn. `overrides` (np. epochs=..., batch_size=..., lr=...) i `use_smpc` je nadpisują.
    seed, output_dir, dataset_dir i overwrite ustala komitet.
    """
    seeds = validate_seeds(seeds)
    output_dir = Path(output_dir)
    dataset_dir = Path(dataset_dir)
    base = dict(train_kwargs) if train_kwargs is not None else train_cnn_kwargs_from_argv(
        ["--dataset-dir", str(dataset_dir)]
    )
    base.update(overrides)
    if use_smpc is not None:
        base["use_smpc"] = bool(use_smpc)
    for k in ("seed", "output_dir", "dataset_dir", "overwrite"):
        base.pop(k, None)
    use_smpc_eff = bool(base.get("use_smpc", False))

    output_dir.mkdir(parents=True, exist_ok=True)
    fused_path = output_dir / "fused_ensemble_model.pt"
    targets = [output_dir / member_checkpoint_name(i, s) for i, s in enumerate(seeds, start=1)]
    existing = [p for p in targets + [fused_path] if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{existing[0]} już istnieje. Wybierz inny --output-dir albo podaj --overwrite."
        )
    stale = [p.name for p in sorted_member_paths(output_dir) if p not in targets]
    if stale:
        raise FileExistsError(f"{output_dir} zawiera członków innego komitetu: {stale}. Usuń je albo wybierz inny --output-dir.")

    print("=" * 70)
    print(f"TRENING KOMITETU MODELI (seeds={seeds}, use_smpc={use_smpc_eff}) przez train_cnn.run_training")
    print("=" * 70)

    member_states: List[Dict[str, torch.Tensor]] = []
    classes: Optional[List[str]] = None
    for (idx, seed), target in zip(enumerate(seeds, start=1), targets):
        member_dir = output_dir / f"ensemble_member_{idx}_seed_{seed}"
        hparams = {k: train_cnn._jsonable_hparam(v) for k, v in base.items() if k != "hparams"}
        hparams.update({"seed": seed, "output_dir": str(member_dir), "dataset_dir": str(dataset_dir), "ensemble_member": idx, "ensemble_seeds": list(seeds)})
        kwargs = dict(base)
        kwargs["hparams"] = hparams
        train_cnn.run_training(
            dataset_dir=dataset_dir,
            output_dir=member_dir,
            seed=seed,
            overwrite=overwrite,
            **kwargs,
        )
        src = member_dir / "best_hdd_cnn_model.pt"
        if not src.is_file():
            raise RuntimeError(f"run_training nie zapisało {src}")
        shutil.copy2(src, target)
        ckpt = torch.load(target, map_location="cpu", weights_only=True)
        if bool(ckpt.get("use_smpc", use_smpc_eff)) != use_smpc_eff:
            raise RuntimeError(f"{target}: use_smpc={ckpt.get('use_smpc')} != {use_smpc_eff}")
        if classes is None:
            classes = list(ckpt["classes"])
        elif list(ckpt["classes"]) != classes:
            raise RuntimeError(f"{target}: klasy {ckpt['classes']} != {classes}")
        member_states.append(extract_state_dict(ckpt))

    models = [build_model_from_state(st, len(classes)) for st in member_states]
    fused = FusedEnsemblePyTorch(models)
    fused_ckpt = {
        "state_dict": fused.state_dict(),
        "seeds": list(seeds),
        "classes": classes,
        "num_classes": len(classes),
        "use_smpc": use_smpc_eff,
        "member_files": [t.name for t in targets],
    }
    verify_fused_matches_members(fused_ckpt, member_states, seeds)
    torch.save(fused_ckpt, fused_path)
    print(f"\n[OK] Zfuzowany model komitetu zapisany do: {fused_path}")

    summary = evaluate_committee(dataset_dir, output_dir, classes, split=SELECTION_SPLIT)
    with open(output_dir / "ensemble_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def evaluate_committee(
    dataset_dir: Path,
    ensemble_dir: Path,
    classes: List[str],
    split: str = SELECTION_SPLIT,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Metryki członków i komitetu (Soft Voting) na `split`; sprawdza zgodność fused z członkami."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    member_paths = sorted_member_paths(ensemble_dir)
    if not member_paths:
        raise FileNotFoundError(f"Brak ensemble_model_*_seed_*.pt w {ensemble_dir}")
    loader, y_true = split_loader(dataset_dir, split, classes, batch_size)

    member_states, member_probs, member_metrics = [], [], {}
    for p in member_paths:
        model, ckpt = load_member_model(p, len(classes), device)
        check_checkpoint_manifest(ckpt, dataset_dir, p.name)
        if isinstance(ckpt, dict) and ckpt.get("classes") is not None and list(ckpt["classes"]) != list(classes):
            raise ValueError(f"{p.name}: klasy {ckpt['classes']} != {classes}")
        member_states.append(extract_state_dict(ckpt))
        probs = predict_probs(model, loader, device)
        member_probs.append(probs)
        member_metrics[p.stem] = _strip(evaluate_predictions(y_true, probs, classes))
        del model

    fused_path = Path(ensemble_dir) / "fused_ensemble_model.pt"
    if fused_path.exists():
        verify_fused_matches_members(
            torch.load(fused_path, map_location="cpu", weights_only=True),
            member_states,
            [seed_from_member_path(p) for p in member_paths],
        )
    ensemble_metrics = _strip(evaluate_predictions(y_true, np.mean(member_probs, axis=0), classes))

    ranking = sorted(member_metrics, key=lambda k: member_metrics[k]["macro_f1"], reverse=True)
    print(f"\nRanking na '{split}' (macro F1):")
    for name in ranking:
        m = member_metrics[name]
        print(f"  {name:<32} acc {m['accuracy']*100:6.2f}% | macro F1 {m['macro_f1']*100:6.2f}%")
    print(f"  {'KOMITET (Soft Voting)':<32} acc {ensemble_metrics['accuracy']*100:6.2f}% | "
          f"macro F1 {ensemble_metrics['macro_f1']*100:6.2f}%")
    return {
        "split": split,
        "in_sample_note": ("Progi OOD i normal_logit_bias członków kalibrowano na validate: "
                           "ranking na validate jest in-sample." if split == "validate" else ""),
        "seeds": [seed_from_member_path(p) for p in member_paths],
        "classes": list(classes),
        "ranking": ranking,
        "individual_metrics": member_metrics,
        "ensemble_metrics": ensemble_metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Trening komitetu modeli: każdy członek przez train_cnn.run_training. "
                    "Nieznane flagi są przekazywane do train_cnn (np. --use-smpc --epochs 35).",
        allow_abbrev=False,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "training_output" / "ensemble"))
    parser.add_argument("--overwrite", action="store_true", default=False)
    args, train_argv = parser.parse_known_args()

    for flag in ("--seed", "--output-dir", "--overwrite"):
        if any(a == flag or a.startswith(flag + "=") for a in train_argv):
            raise SystemExit(f"{flag} ustala komitet, nie podawaj go dla train_cnn.")
    train_kwargs = train_cnn_kwargs_from_argv(train_argv)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    run_ensemble_pipeline(
        dataset_dir=train_kwargs["dataset_dir"],
        output_dir=out_dir,
        seeds=args.seeds,
        overwrite=args.overwrite,
        train_kwargs=train_kwargs,
    )


if __name__ == "__main__":
    main()
