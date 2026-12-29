"""
HDD Acoustic Fault Detection - CNN Training Pipeline (Pure PyTorch)
Single Source of Truth: ADR-001, AGENTS.md

Główny potok treningowy sieci 2D CNN w PyTorch z:
1. Dataset & DataLoader wczytującym tensory .npy z dataset_encoded/{train,validate,test}.
2. Augmentacją SpecAugment (Time & Frequency Masking) w locie.
3. Ważeniem klas: WeightedRandomSampler z jednostkowymi wagami straty przy balance_by_recording=True
   lub zrównoważonymi wagami klas w funkcji straty przy wyłączonym samplerze.
4. Mechanizmem EarlyStopping oraz harmonogramem CosineAnnealingLR.
5. Pełną ewaluacją na zbiorze testowym, generowaniem macierzy pomyłek i raportów metryk.
"""

import csv
import os
import sys
import json
import time
import math
import random
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model_cnn import build_hdd_cnn_model, AcousticHddSentinelCNN, INPUT_SHAPE
from dataset_pytorch import (
    resolve_dataset_dir,
    create_pytorch_dataloaders,
    calibrate_open_set_prototypes,
    make_gpu_resident,
    drive_keys_for_npy,
)
from hdd_audio_encoder import SPLIT_MANIFEST_NAME, split_manifest_sha256
from torch.utils.data import DataLoader


class SubCenterArcMarginLoss(nn.Module):
    """
    Sub-Center Additive Angular Margin Loss (ArcFace).
    cos(theta_{y_i} + m) = cos(theta) * cos(m) - sin(theta) * sin(m)
    """

    def __init__(
        self,
        scale: float = 16.0,
        margin: float = 0.25,
        easy_margin: bool = False,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.scale = scale
        self.easy_margin = easy_margin
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.label_smoothing = label_smoothing
        self.set_margin(margin)

    def set_margin(self, margin: float) -> None:
        self.margin = float(margin)
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

    def forward(self, cosine_similarities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cosine = cosine_similarities
        eps = 1e-6
        cosine_clamped = torch.clamp(cosine, -1.0 + eps, 1.0 - eps)
        sine = torch.sqrt(torch.clamp(1.0 - torch.pow(cosine_clamped, 2), min=1e-6))

        phi = cosine_clamped * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine_clamped > 0, phi, cosine_clamped)
        else:
            phi = torch.where(cosine_clamped > self.th, phi, cosine_clamped - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, targets.view(-1, 1).long(), 1.0)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.scale

        weights = self.class_weights if self.class_weights is not None else None
        loss = F.cross_entropy(output, targets, weight=weights, label_smoothing=self.label_smoothing)
        return loss


def compute_orthogonality_loss(
    prototypes_weight: torch.Tensor,
    threshold: float = 0.30,
    reduction: str = "sum",
) -> torch.Tensor:
    """
    Wylicza karę ortogonalności sub-centrów na znormalizowanych sferycznie prototypach (K, M, D).
    Domyślnie reduction="sum" (suma po K * M * (M - 1) / 2 parach) — pod tę skalę dobrano
    --smpc-ortho-lambda w modelu smpc_v5. reduction="mean" dzieli przez liczbę par
    (przy K=4, M=3 kara jest wtedy 12x słabsza i wymaga przeskalowania lambdy).
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Nieobsługiwana redukcja '{reduction}'. Oczekiwano 'mean' lub 'sum'.")

    w_norm = F.normalize(prototypes_weight, p=2, dim=-1)  # (K, M, D)
    K, M, _ = w_norm.shape

    if M < 2:
        return torch.tensor(0.0, device=prototypes_weight.device, dtype=prototypes_weight.dtype)

    dot_prods = torch.bmm(w_norm, w_norm.transpose(1, 2))  # (K, M, M)
    triu_mask = torch.triu(
        torch.ones((M, M), device=prototypes_weight.device, dtype=torch.bool),
        diagonal=1,
    )
    pair_dots = dot_prods[:, triu_mask]  # (K, M * (M - 1) / 2)
    penalties = torch.clamp(pair_dots - threshold, min=0.0)

    if reduction == "sum":
        return penalties.sum()
    num_pairs = K * M * (M - 1) / 2.0
    return penalties.sum() / num_pairs


def compute_inter_class_separation_loss(
    prototypes_weight: torch.Tensor,
    threshold: float = 0.10,
    reduction: str = "sum",
) -> torch.Tensor:
    """
    Kara separacji międzyklasowej dla prototypów SMPC (K, M, D):
    odpycha dowolne pary podcentrów z różnych klas (k1 < k2), których cos > threshold,
    eliminując kolaps międzyklasowy w SubCenterArcMarginLoss.
    Domyślnie reduction="sum" — pod tę skalę dobrano --smpc-inter-lambda w modelu smpc_v5
    (inter_cos 0.101). reduction="mean" dzieli przez liczbę par międzyklasowych
    (przy K=4, M=3: 54 pary, czyli kara 54x słabsza przy tej samej lambdzie).
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Nieobsługiwana redukcja '{reduction}'. Oczekiwano 'mean' lub 'sum'.")

    w_norm = F.normalize(prototypes_weight, p=2, dim=-1)  # (K, M, D)
    K, M, D = w_norm.shape
    if K < 2:
        return torch.tensor(0.0, device=prototypes_weight.device, dtype=prototypes_weight.dtype)
    w_flat = w_norm.view(K * M, D)
    sim_mat = torch.matmul(w_flat, w_flat.t())  # (K*M, K*M)
    cls_ids = torch.arange(K, device=prototypes_weight.device).repeat_interleave(M)
    inter_mask = cls_ids.unsqueeze(1) < cls_ids.unsqueeze(0)
    inter_sims = sim_mat[inter_mask]
    penalties = torch.clamp(inter_sims - threshold, min=0.0).pow(2)
    if reduction == "sum":
        return penalties.sum()
    return penalties.mean()


@torch.no_grad()
def max_inter_class_prototype_cosine(prototypes_weight: torch.Tensor) -> float:
    """Zwraca maksymalne podobieństwo cosinusowe między prototypami różnych klas."""
    w_norm = F.normalize(prototypes_weight, p=2, dim=-1)
    K, M, D = w_norm.shape
    if K < 2:
        return 0.0
    w_flat = w_norm.view(K * M, D)
    sim_mat = torch.matmul(w_flat, w_flat.t())
    cls_ids = torch.arange(K, device=prototypes_weight.device).repeat_interleave(M)
    inter_mask = cls_ids.unsqueeze(1) < cls_ids.unsqueeze(0)
    return float(sim_mat[inter_mask].max().item())


def spherical_kmeans(features: torch.Tensor, k: int, max_iters: int = 50) -> torch.Tensor:
    """Sferyczny K-Means na hipersferze S^{D-1}."""
    features = F.normalize(features, p=2, dim=-1)
    n, d = features.shape
    if n <= k:
        centroids = features
        if n < k:
            pad = torch.randn(k - n, d, device=features.device)
            centroids = torch.cat([centroids, F.normalize(pad, p=2, dim=-1)], dim=0)
        return centroids

    indices = torch.randperm(n, device=features.device)[:k]
    centroids = F.normalize(features[indices].clone(), p=2, dim=-1)
    for _ in range(max_iters):
        sims = torch.matmul(features, centroids.t())
        labels = torch.argmax(sims, dim=-1)
        new_centroids = torch.zeros_like(centroids)
        for j in range(k):
            mask = (labels == j)
            if mask.sum() > 0:
                new_centroids[j] = features[mask].sum(dim=0)
            else:
                new_centroids[j] = features[torch.randint(0, n, (1,), device=features.device)[0]]
        new_centroids = F.normalize(new_centroids, p=2, dim=-1)
        if torch.allclose(centroids, new_centroids, atol=1e-4):
            break
        centroids = new_centroids
    return centroids


def plot_and_save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path
):
    """Generuje i zapisuje wykres macierzy pomyłek."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="PyTorch CNN Confusion Matrix (Test Set)",
        ylabel="True Label (Rzeczywista klasa)",
        xlabel="Predicted Label (Przewidziana klasa)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            text_str = f"{val}\n({pct:.1f}%)" if val > 0 else "0"
            ax.text(
                j, i, text_str,
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=9
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"      Zapisano macierz pomyłek: {output_path}")


def plot_and_save_training_curves(history: Dict[str, List[float]], output_path: Path):
    """Zapisuje wykres krzywych funkcji straty, dokładności i val_macro_f1."""
    has_f1 = "val_macro_f1" in history and len(history["val_macro_f1"]) > 0
    ncols = 3 if has_f1 else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5))
    ax1, ax2 = axes[0], axes[1]

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r--s", label="Val Loss")
    ax1.set_title("Krzywa funkcji straty (Loss)")
    ax1.set_xlabel("Epoka")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy")
    ax2.plot(epochs, history["val_acc"], "r--s", label="Val Accuracy")
    ax2.set_title("Krzywa dokładności (Accuracy)")
    ax2.set_xlabel("Epoka")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    if has_f1:
        ax3 = axes[2]
        ax3.plot(epochs, history["val_macro_f1"], "g-^", label="Val Macro F1")
        ax3.set_title("Krzywa Val Macro F1")
        ax3.set_xlabel("Epoka")
        ax3.set_ylabel("Macro F1")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"      Zapisano wykresy treningowe: {output_path}")


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    ortho_lambda: float = 0.10,
    ortho_threshold: float = 0.30,
    inter_lambda: float = 2.0,
    inter_threshold: float = 0.10,
    mixup_alpha: float = 0.0
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    is_smpc_loss = isinstance(criterion, SubCenterArcMarginLoss)
    use_smpc = bool(
        is_smpc_loss
        and getattr(model, "use_smpc_head", None) is not None
        and bool(model.use_smpc_head.item())
    )

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()
        if use_smpc:
            cos_sims = model(x_batch, return_cosines=True)
            margin_loss = criterion(cos_sims, y_batch)
            ortho_loss = compute_orthogonality_loss(model.smpc_prototypes, threshold=ortho_threshold)
            inter_loss = compute_inter_class_separation_loss(model.smpc_prototypes, threshold=inter_threshold)
            loss = margin_loss + ortho_lambda * ortho_loss + inter_lambda * inter_loss
            acc_targets = y_batch
            preds = torch.argmax(cos_sims, dim=-1)
        elif mixup_alpha > 0.0 and x_batch.size(0) > 1:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(x_batch.size(0), device=device)
            mixed_x = lam * x_batch + (1.0 - lam) * x_batch[perm]
            logits = model(mixed_x, return_logits=True)
            loss = lam * criterion(logits, y_batch) + (1.0 - lam) * criterion(logits, y_batch[perm])
            acc_targets = y_batch if lam >= 0.5 else y_batch[perm]
            preds = torch.argmax(logits, dim=-1)
        else:
            logits = model(x_batch, return_logits=True)
            loss = criterion(logits, y_batch)
            acc_targets = y_batch
            preds = torch.argmax(logits, dim=-1)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if use_smpc:
            with torch.no_grad():
                model.smpc_prototypes.data.copy_(F.normalize(model.smpc_prototypes.data, p=2, dim=-1))

        running_loss += loss.item() * x_batch.size(0)
        correct += (preds == acc_targets).sum().item()
        total += x_batch.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    is_smpc_loss = isinstance(criterion, SubCenterArcMarginLoss)
    class_weights = getattr(criterion, "class_weights", None) if is_smpc_loss else None
    label_smoothing = float(getattr(criterion, "label_smoothing", 0.0)) if is_smpc_loss else 0.0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits = model(x_batch, return_logits=True)
        if is_smpc_loss:
            # W ewaluacji liczymy czyste CrossEntropy bez treningowego marginesu ArcFace i bez podwójnego skalowania po OOD
            loss = F.cross_entropy(logits, y_batch, weight=class_weights, label_smoothing=label_smoothing)
        else:
            loss = criterion(logits, y_batch)

        running_loss += loss.item() * x_batch.size(0)
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == y_batch).sum().item()
        total += x_batch.size(0)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(y_batch.cpu().numpy().tolist())

    return running_loss / max(total, 1), correct / max(total, 1), np.array(all_targets), np.array(all_preds)


def save_window_logits_without_bias(model, dataset, classes, out_csv: Path, batch_size: int, device) -> int:
    """
    Zapisuje logity każdego okna z normal_logit_bias = 0 (bias dodaje się do logitu 'normal' addytywnie,
    więc można go dobrać później na predykcjach out-of-fold, bez ponownego treningu).
    Kolumny: file, label, logit_<klasa>... w kolejności dataset.file_paths (bez tasowania).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    saved_bias = float(model.normal_logit_bias.item())
    was_augment = getattr(dataset, "augment", False)
    rows = []
    try:
        dataset.augment = False
        model.normal_logit_bias.fill_(0.0)
        model.eval()
        with torch.no_grad():
            for x_b, _ in loader:
                rows.append(model(x_b.to(device), return_logits=True).detach().cpu().numpy())
    finally:
        model.normal_logit_bias.fill_(saved_bias)
        dataset.augment = was_augment
    logits = np.concatenate(rows, axis=0) if rows else np.zeros((0, len(classes)))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label"] + [f"logit_{c}" for c in classes])
        for path, label, row in zip(dataset.file_paths, dataset.labels, logits):
            writer.writerow([Path(path).name, classes[int(label)]] + [f"{v:.6f}" for v in row])
    return int(logits.shape[0])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_provenance(repo_dir: Optional[Path] = None) -> Dict[str, object]:
    """
    Commit i stan drzewa roboczego git dla proweniencji checkpointu. Brak gita, brak repozytorium
    albo błąd wywołania dają {"git_commit": None, "git_dirty": None} zamiast wyjątku.
    """
    cwd = str(repo_dir or PROJECT_ROOT)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd, capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit or None, "git_dirty": bool(status.strip())}


def enable_deterministic_mode(seed: int) -> None:
    """
    Opcjonalny tryb deterministyczny (--deterministic): ziarna RNG + torch.use_deterministic_algorithms
    z warn_only=True (operacje bez deterministycznej implementacji ostrzegają zamiast przerywać trening).
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def split_decay_params(named_params) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """
    Podział parametrów na (z weight decay, bez weight decay). Bez decay: parametry 1-D i skalarne
    (biasy, wagi BatchNorm/LayerNorm). Pomija parametry z requires_grad=False.
    """
    decay, no_decay = [], []
    for _name, p in named_params:
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    return decay, no_decay


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    use_smpc: bool,
    smpc_proto_lr_mult: float = 0.5,
    no_decay_norm_bias: bool = False,
) -> torch.optim.Optimizer:
    """
    AdamW zgodny z dotychczasowym przepisem. no_decay_norm_bias=True (flaga --no-decay-norm-bias)
    zdejmuje weight decay z biasów i wag BatchNorm; domyślnie False, więc przepis v5 się nie zmienia.
    """
    if use_smpc:
        backbone_named = [
            (name, p) for name, p in model.named_parameters()
            if p.requires_grad and name != "smpc_prototypes"
        ]
        proto_group = {"params": [model.smpc_prototypes], "lr": lr * smpc_proto_lr_mult, "weight_decay": 0.0}
        if no_decay_norm_bias:
            decay, no_decay = split_decay_params(backbone_named)
            groups = [{"params": decay, "lr": lr, "weight_decay": weight_decay}]
            if no_decay:
                groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
            return torch.optim.AdamW(groups + [proto_group])
        return torch.optim.AdamW([
            {"params": [p for _, p in backbone_named], "lr": lr, "weight_decay": weight_decay},
            proto_group,
        ])
    if no_decay_norm_bias:
        decay, no_decay = split_decay_params(model.named_parameters())
        groups = [{"params": decay, "weight_decay": weight_decay}]
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=lr)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def _jsonable_hparam(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable_hparam(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_hparam(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def hparams_from_call_args(call_args: Dict[str, object]) -> Dict[str, object]:
    """hparams z faktycznych argumentów run_training (gdy wywołano z kodu, np. train_ensemble)."""
    return {k: _jsonable_hparam(v) for k, v in call_args.items() if k != "hparams"}


def check_bias_calibration_feasible(
    val_dataset,
    classes: List[str],
    target_val_fpr: float,
    min_bias_recordings: int,
) -> Optional[int]:
    """
    Fail-fast przed epoką 1: kalibracja biasu 'normal' (krok 5.5/6) wymaga co najmniej
    min_bias_recordings dysków 'normal' w validate. Liczy dyski tą samą funkcją grupującą
    (drive_keys_for_npy) co calibrate_normal_logit_bias. Zwraca liczbę dysków albo None,
    gdy kalibracja biasu jest wyłączona; przy zbyt małej liczbie rzuca ValueError.
    """
    if target_val_fpr is None or target_val_fpr <= 0 or min_bias_recordings <= 0 or "normal" not in classes:
        return None
    normal_idx = classes.index("normal")
    n_rec = len(set(drive_keys_for_npy(
        [p for p, y in zip(val_dataset.file_paths, val_dataset.labels) if int(y) == normal_idx])))
    if n_rec < min_bias_recordings:
        raise ValueError(
            f"Za mało dysków 'normal' w validate do kalibracji biasu: {n_rec} < --min-bias-recordings "
            f"{min_bias_recordings} (przy --target-val-fpr {target_val_fpr}). Trening przerwany przed epoką 1. "
            f"Uruchom z --target-val-fpr 0 (bez kalibracji biasu na validate) albo użyj kalibracji "
            f"out-of-fold (scripts/cross_validate.py)."
        )
    return n_rec


def run_training(
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 3e-4,
    patience: int = 15,
    min_epochs: int = 15,
    device_name: Optional[str] = None,
    use_smpc: bool = False,
    smpc_subcenters: int = 3,
    smpc_margin: float = 0.10,
    smpc_margin_warmup_epochs: int = 5,
    smpc_proto_lr_mult: float = 0.5,
    smpc_scale: float = 16.0,
    smpc_ortho_lambda: float = 0.10,
    smpc_ortho_threshold: float = 0.30,
    smpc_inter_lambda: float = 2.0,
    smpc_inter_threshold: float = 0.10,
    normal_target_share: float = 0.40,
    normal_composition: Optional[Dict[str, float]] = None,
    normal_drive_cap: Optional[float] = 0.10,
    ood_threshold_min: float = 0.20,
    target_val_fpr: float = 0.09,
    label_smoothing: float = 0.03,
    mixup_alpha: float = 0.0,
    dropout_rate: float = 0.35,
    balance_by_recording: bool = True,
    seed: int = 777,
    hparams: Optional[Dict[str, object]] = None,
    overwrite: bool = False,
    min_bias_recordings: int = 0,
    save_test_logits: bool = False,
    gpu_resident: bool = True,
    deterministic: bool = False,
    no_decay_norm_bias: bool = False,
):
    # Snapshot argumentów wywołania przed utworzeniem innych zmiennych lokalnych.
    call_args = dict(locals())
    if not hparams:
        hparams = hparams_from_call_args(call_args)
    provenance = get_git_provenance()
    # Audyt M2: odmowa nadpisania istniejącego modelu (np. produkcyjnego v5) jeszcze przed epoką 1.
    best_model_path = Path(output_dir) / "best_hdd_cnn_model.pt"
    if best_model_path.exists() and not overwrite:
        raise FileExistsError(
            f"{best_model_path} już istnieje. Wybierz inny --output-dir albo podaj --overwrite."
        )
    seed_everything(seed)
    if deterministic:
        enable_deterministic_mode(seed)
        print("      Tryb deterministyczny: torch.use_deterministic_algorithms(True, warn_only=True)")

    print("=" * 70)
    print("TRENING MODELU 2D CNN W PYTORCH (ACOUSTIC HDD SENTINEL)")
    if use_smpc:
        print(f"TRYB: Sub-Center Multi-Prototype Cosine (SMPC, M={smpc_subcenters}, margin={smpc_margin}, scale={smpc_scale})")
    print("=" * 70)

    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        gpu_props = torch.cuda.get_device_properties(device)
        vram_gb = gpu_props.total_memory / (1024 ** 3)
        print(f"[1/6] Urządzenie obliczeniowe: {device} ({gpu_name}, {vram_gb:.2f} GB VRAM)")
    else:
        print(f"[1/6] Urządzenie obliczeniowe: {device}")

    print(
        f"[2/6] Przygotowywanie DataLoaderów z: {dataset_dir} "
        f"(balance_by_recording={balance_by_recording}, normal_target_share={normal_target_share})"
    )
    train_loader, val_loader, test_loader, classes, class_weights = create_pytorch_dataloaders(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        num_workers=0,
        augment_train=True,
        preload=True,
        balance_by_recording=balance_by_recording,
        normal_target_share=normal_target_share,
        seed=seed,
        normal_composition=normal_composition,
        normal_drive_cap=normal_drive_cap,
    )
    num_classes = len(classes)
    label_ids = list(range(num_classes))
    # Bramka biasu z kroku 5.5/6 sprawdzana przed epoką 1, żeby nie trenować na próżno.
    check_bias_calibration_feasible(val_loader.dataset, classes, target_val_fpr, min_bias_recordings)
    if target_val_fpr > 0 and "normal" in classes and classes.index("normal") not in val_loader.dataset.labels:
        raise ValueError("Brak okien 'normal' w validate: kalibracja biasu niemożliwa (użyj --target-val-fpr 0).")
    if balance_by_recording and isinstance(train_loader.sampler, torch.utils.data.WeightedRandomSampler):
        assert torch.allclose(class_weights, torch.ones_like(class_weights)), (
            "Wykryto próbę podwójnego ważenia klas: przy WeightedRandomSampler wagi straty muszą być jednostkowe."
        )
        class_weights = torch.ones_like(class_weights)
    if gpu_resident and device.type == "cuda":
        # Cały train/validate w VRAM, SpecAugment wektorowo na GPU; kolejność próbek z tego samego samplera.
        train_loader = make_gpu_resident(train_loader, device, seed=seed)
        val_loader = make_gpu_resident(val_loader, device, seed=seed)
        print(f"      GPU-resident: train={type(train_loader).__name__}, validate={type(val_loader).__name__}")
    print(f"      Wykryto {num_classes} klas: {classes}")
    print(f"      Zbalansowane wagi klas: {class_weights.tolist()}")

    print(f"[3/6] Inicjalizacja architektury AcousticHddSentinelCNN (dropout={dropout_rate}, weight_decay={weight_decay})...")
    model = build_hdd_cnn_model(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_smpc_head=use_smpc,
        smpc_subcenters=smpc_subcenters,
        smpc_scale=smpc_scale,
    )
    model = model.to(device)

    weights_tensor = class_weights.to(device)

    if use_smpc:
        criterion = SubCenterArcMarginLoss(
            scale=smpc_scale,
            margin=smpc_margin,
            class_weights=weights_tensor,
            label_smoothing=label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=label_smoothing)
    optimizer = build_optimizer(
        model, lr=lr, weight_decay=weight_decay, use_smpc=use_smpc,
        smpc_proto_lr_mult=smpc_proto_lr_mult, no_decay_norm_bias=no_decay_norm_bias,
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.02)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": []
    }

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    saved_best = False
    # W trakcie treningu zapis do pliku tymczasowego; os.replace dopiero po kalibracji (audyt M2).
    tmp_model_path = output_dir / "best_hdd_cnn_model.tmp.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(dataset_dir) / SPLIT_MANIFEST_NAME
    manifest_sha = split_manifest_sha256(dataset_dir) if manifest_path.exists() else None
    if manifest_sha is None:
        print(f"      [UWAGA] Brak {manifest_path}: checkpoint nie będzie powiązany z manifestem splitu.")

    eff_mixup = 0.0 if use_smpc else float(mixup_alpha)
    print(f"[4/6] Rozpoczęcie pętli treningowej ({epochs} epok, mixup_alpha={eff_mixup}, seed={seed})...")
    start_time = time.time()

    eff_warmup = smpc_margin_warmup_epochs if use_smpc else 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if use_smpc:
            if smpc_margin_warmup_epochs > 1 and epoch <= smpc_margin_warmup_epochs:
                curr_margin = smpc_margin * ((epoch - 1) / float(smpc_margin_warmup_epochs - 1))
            else:
                curr_margin = smpc_margin
            criterion.set_margin(curr_margin)
            if epochs > smpc_margin_warmup_epochs and epoch == smpc_margin_warmup_epochs:
                best_val_macro_f1 = -1.0
                best_val_loss = float("inf")
                patience_counter = 0
                saved_best = False

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            ortho_lambda=smpc_ortho_lambda, ortho_threshold=smpc_ortho_threshold,
            inter_lambda=smpc_inter_lambda, inter_threshold=smpc_inter_threshold,
            mixup_alpha=eff_mixup,
        )
        val_loss, val_acc, val_targets, val_preds = evaluate_epoch(
            model, val_loader, criterion, device
        )
        val_macro_f1 = float(f1_score(val_targets, val_preds, labels=label_ids, average="macro", zero_division=0))
        curr_lr = optimizer.param_groups[0]["lr"]

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)
        history["lr"].append(curr_lr)

        elapsed = time.time() - t0
        if use_smpc:
            max_inter_cos = max_inter_class_prototype_cosine(model.smpc_prototypes)
            margin_info = f" - m: {criterion.margin:.3f} - inter_cos: {max_inter_cos:.3f}"
        else:
            margin_info = ""
        print(
            f"Epoka {epoch:2d}/{epochs:2d} [{elapsed:.1f}s] - "
            f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
            f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - "
            f"val_macro_f1: {val_macro_f1:.4f} - lr: {curr_lr:.2e}{margin_info}"
        )

        improved = np.isfinite(val_loss) and (
            (val_macro_f1 > best_val_macro_f1 + 1e-6) or (
                abs(val_macro_f1 - best_val_macro_f1) <= 1e-6 and val_loss < best_val_loss
            )
        )
        if improved:
            best_val_macro_f1 = val_macro_f1
            best_val_loss = val_loss
            patience_counter = 0
            saved_best = True
            checkpoint = {
                "epoch": epoch,
                "seed": seed,
                "state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "classes": classes,
                "num_classes": num_classes,
                "use_smpc": use_smpc,
                "smpc_subcenters": int(smpc_subcenters),
                "smpc_scale": float(smpc_scale),
                "dropout_rate": float(dropout_rate),
                "hparams": dict(hparams or {}),
                "split_manifest_sha256": manifest_sha,
                "git_commit": provenance["git_commit"],
                "git_dirty": provenance["git_dirty"],
            }
            if use_smpc:
                checkpoint["smpc_prototypes"] = model.smpc_prototypes.data.cpu()
            torch.save(checkpoint, tmp_model_path)
            print(
                f"      -> Zapisano nowy najlepszy checkpoint: {tmp_model_path.name} "
                f"(val_macro_f1: {val_macro_f1:.4f}, val_loss: {val_loss:.4f})"
            )
        else:
            if epoch > max(min_epochs, eff_warmup):
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"      [EarlyStopping] Brak poprawy val_macro_f1 przez {patience} epok. Zatrzymanie treningu.")
                    break

    if not saved_best:
        raise RuntimeError("Trening nie zapisał żadnego poprawnego checkpointu (NaN w loss lub epochs=0).")

    total_time = time.time() - start_time
    print(f"\nTrening zakończony w {total_time:.1f} s.")

    print(f"[5/6] Wczytywanie najlepszego modelu do ewaluacji testowej...")
    best_checkpoint = torch.load(tmp_model_path, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["state_dict"])

    print(f"[5.5/6] Kalibracja prototypów Open-Set OOD bez SpecAugment (threshold_min={ood_threshold_min:.2f})...")
    calib = calibrate_open_set_prototypes(
        model=model,
        classes=classes,
        batch_size=batch_size,
        num_workers=0,
        device=device,
        percentile=5.0,
        threshold_min=ood_threshold_min,
        threshold_max=0.65,
        gamma=12.0,
        use_smpc=use_smpc,
        smpc_subcenters=smpc_subcenters,
        spherical_kmeans_fn=spherical_kmeans,
        train_ds=train_loader.dataset,
        val_ds=val_loader.dataset,
        target_val_fpr=(target_val_fpr if target_val_fpr > 0 else None),
        min_bias_recordings=min_bias_recordings,
    )

    val_loss_post, val_acc_post, val_targets_post, val_preds_post = evaluate_epoch(
        model, val_loader, criterion, device
    )
    val_macro_f1_post = float(f1_score(val_targets_post, val_preds_post, labels=label_ids, average="macro", zero_division=0))

    # Aktualizacja checkpointu o skalibrowane prototypy OOD. Metryki *_insample liczone są na tym samym
    # validate, który wybrał epokę, progi OOD i bias (audyt H1), więc są optymistyczne.
    best_checkpoint["state_dict"] = model.state_dict()
    best_checkpoint["open_set_calibrated"] = bool(model.use_open_set.item())
    best_checkpoint["bias_calibration"] = calib.get("val_bias_stats")
    best_checkpoint["normal_logit_bias"] = float(model.normal_logit_bias.item())
    # Proweniencja biasu i progów OOD (eksport przepisuje je do model_card.json).
    best_checkpoint["bias_source"] = (
        "train_cnn:calibrate_normal_logit_bias" if target_val_fpr > 0 else "train_cnn:none (bias 0)"
    )
    best_checkpoint["bias_selected_on"] = "validate" if target_val_fpr > 0 else "n/a"
    best_checkpoint["ood_threshold_min"] = float(ood_threshold_min)
    best_checkpoint["val_loss_insample"] = float(val_loss_post)
    best_checkpoint["val_acc_insample"] = float(val_acc_post)
    best_checkpoint["val_macro_f1_insample"] = float(val_macro_f1_post)
    torch.save(best_checkpoint, tmp_model_path)
    os.replace(tmp_model_path, best_model_path)
    print(
        f"      -> Walidacja in-sample (pre-OOD vs post-OOD): "
        f"val_macro_f1 {best_val_macro_f1:.4f} -> {val_macro_f1_post:.4f} | "
        f"val_acc {best_checkpoint['val_acc']:.4f} -> {val_acc_post:.4f} | "
        f"val_loss {best_val_loss:.4f} -> {val_loss_post:.4f}"
    )
    print(f"      -> Zapisano checkpoint z OOD: {best_model_path}")

    print(f"[6/6] Finalna ewaluacja na zbiorze testowym...")
    test_loss, test_acc, y_true, y_pred = evaluate_epoch(
        model, test_loader, criterion, device
    )

    print(f"\nWyniki na zbiorze testowym:")
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    report = classification_report(
        y_true, y_pred, labels=label_ids, target_names=classes, digits=4, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=label_ids, target_names=classes, digits=4, zero_division=0
    )
    print("\n" + report_text)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    summary = {
        "test_metrics": {
            "loss": float(test_loss),
            "accuracy": float(test_acc)
        },
        "validation_metrics": {
            "val_macro_f1": float(best_val_macro_f1),
            "val_acc": float(best_checkpoint["val_acc"]),
            "val_macro_f1_insample": float(val_macro_f1_post),
            "val_acc_insample": float(val_acc_post),
        },
        "normal_logit_bias": float(model.normal_logit_bias.item()),
        "split_manifest_sha256": manifest_sha,
        "hparams": dict(hparams or {}),
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "detailed_metrics": report,
        "classes": classes,
        "total_test_samples": int(len(y_true))
    }
    with open(output_dir / "test_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Zapis mapowania klas i historii epok (standardowy moduł csv)
    classes_info = {
        "classes": classes,
        "input_shape": list(INPUT_SHAPE)
    }
    with open(output_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes_info, f, indent=2)

    history_keys = list(history.keys())
    with open(output_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(history_keys)
        for row_idx in range(len(history["train_loss"])):
            writer.writerow([history[k][row_idx] for k in history_keys])

    plot_and_save_confusion_matrix(y_true, y_pred, classes, output_dir / "confusion_matrix.png")
    plot_and_save_training_curves(history, output_dir / "training_curves.png")

    if save_test_logits:
        out_csv = output_dir / "test_window_logits.csv"
        n_rows = save_window_logits_without_bias(model, test_loader.dataset, classes, out_csv, batch_size, device)
        print(f"      -> Logity okien testowych bez normal_logit_bias: {out_csv} ({n_rows} okien)")

    print(f"\n[OK] Pipeline treningowy PyTorch zakończony pomyślnie! Wyniki zapisano w: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Trening modelu 2D CNN w PyTorch dla Acoustic HDD Sentinel.")
    parser.add_argument("--epochs", type=int, default=45, help="Maksymalna liczba epok")
    parser.add_argument("--batch-size", type=int, default=32, help="Rozmiar batcha")
    parser.add_argument("--lr", type=float, default=1e-3, help="Współczynnik uczenia")
    parser.add_argument("--weight-decay", type=float, default=3e-4, help="Współczynnik weight decay (AdamW)")
    parser.add_argument("--dropout", type=float, default=0.35, help="Współczynnik dropout")
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="Parametr alpha dla Mixup (wyłączony domyślnie lub dla --use-smpc)")
    parser.add_argument("--no-recording-balance", action="store_true", default=False, help="Wyłącz WeightedRandomSampler równoważący nagrania")
    parser.add_argument("--dataset-dir", type=str, default="dataset_encoded", help="Ścieżka do dataset_encoded")
    parser.add_argument("--output-dir", type=str, default="training_output", help="Katalog wyjściowy")
    parser.add_argument("--patience", type=int, default=15, help="Cierpliwość EarlyStopping (wg val_macro_f1)")
    parser.add_argument("--min-epochs", type=int, default=15, help="Minimalna liczba epok przed uruchomieniem EarlyStopping")
    parser.add_argument("--seed", type=int, default=777, help="Ziarno losowości RNG")
    parser.add_argument("--use-smpc", action="store_true", default=False, help="Włącz architekturę Sub-Center Multi-Prototype Cosine (SMPC)")
    parser.add_argument("--smpc-subcenters", type=int, default=3, help="Liczba podcentrów na klasę uszkodzenia (M)")
    parser.add_argument("--smpc-margin", type=float, default=0.10, help="Margines kątowy ArcFace m (w radianach)")
    parser.add_argument("--smpc-margin-warmup-epochs", type=int, default=5, help="Liczba epok liniowego warmup marginesu ArcFace")
    parser.add_argument("--smpc-proto-lr-mult", type=float, default=0.5, help="Mnożnik LR dla prototypów SMPC")
    parser.add_argument("--smpc-scale", type=float, default=16.0, help="Czynnik skalowania s dla podobieństw cosinusowych")
    parser.add_argument("--smpc-ortho-lambda", type=float, default=0.10, help="Waga straty ortogonalności podcentrów")
    parser.add_argument("--smpc-ortho-threshold", type=float, default=0.30, help="Próg odpychania podcentrów w stracie ortogonalności")
    parser.add_argument("--smpc-inter-lambda", type=float, default=2.0, help="Waga kary separacji międzyklasowej prototypów")
    parser.add_argument("--smpc-inter-threshold", type=float, default=0.10, help="Próg odpychania międzyklasowego prototypów")
    parser.add_argument("--normal-target-share", type=float, default=0.40, help="Docelowy udział klasy 'normal' w samplerze")
    parser.add_argument("--normal-composition", type=str, default="real=0.65,oe=0.18,synth=0.17",
                        help="Skład klasy 'normal' w samplerze: udziały podgrup real/oe/synth")
    parser.add_argument("--normal-drive-cap", type=float, default=0.10,
                        help="Maks. udział jednego fizycznego dysku w podgrupie 'real' klasy 'normal' (0 = bez limitu)")
    parser.add_argument("--ood-threshold-min", type=float, default=0.20, help="Dolny próg przycinania kalibracji OOD")
    parser.add_argument("--target-val-fpr", type=float, default=0.09, help="Docelowy maksymalny FPR walidacyjny dla kalibracji normal_logit_bias (<= 0 wyłącza)")
    parser.add_argument("--label-smoothing", type=float, default=0.03, help="Wygładzanie etykiet w funkcji straty")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Pozwól nadpisać istniejący best_hdd_cnn_model.pt w --output-dir")
    parser.add_argument("--min-bias-recordings", type=int, default=15,
                        help="Minimalna liczba dysków 'normal' w validate do kalibracji biasu (audyt H1)")
    parser.add_argument("--no-gpu-resident", action="store_true", default=False,
                        help="Batche z DataLoadera na CPU (SpecAugment per próbka) zamiast zbioru w VRAM. "
                             "Tak trenowano v5, v6 i CV z 2026-12-17.")
    parser.add_argument("--save-test-logits", action="store_true", default=False,
                        help="Zapisz logity okien testowych bez biasu (test_window_logits.csv) do kalibracji out-of-fold")
    parser.add_argument("--deterministic", action="store_true", default=False,
                        help="torch.use_deterministic_algorithms(True, warn_only=True) + ziarna RNG (wolniej)")
    parser.add_argument("--no-decay-norm-bias", action="store_true", default=False,
                        help="Bez weight decay dla biasów i wag BatchNorm (parametry 1-D); domyślnie wyłączone")
    args = parser.parse_args()

    ds_dir = resolve_dataset_dir(args.dataset_dir)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    run_training(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_epochs=args.min_epochs,
        use_smpc=args.use_smpc,
        smpc_subcenters=args.smpc_subcenters,
        smpc_margin=args.smpc_margin,
        smpc_margin_warmup_epochs=args.smpc_margin_warmup_epochs,
        smpc_proto_lr_mult=args.smpc_proto_lr_mult,
        smpc_scale=args.smpc_scale,
        smpc_ortho_lambda=args.smpc_ortho_lambda,
        smpc_ortho_threshold=args.smpc_ortho_threshold,
        smpc_inter_lambda=args.smpc_inter_lambda,
        smpc_inter_threshold=args.smpc_inter_threshold,
        normal_target_share=args.normal_target_share,
        normal_composition={k.strip(): float(v) for k, v in (kv.split("=") for kv in args.normal_composition.split(","))},
        normal_drive_cap=(args.normal_drive_cap if args.normal_drive_cap > 0 else None),
        ood_threshold_min=args.ood_threshold_min,
        target_val_fpr=args.target_val_fpr,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        dropout_rate=args.dropout,
        balance_by_recording=not args.no_recording_balance,
        seed=args.seed,
        hparams=dict(vars(args)),
        overwrite=args.overwrite,
        min_bias_recordings=args.min_bias_recordings,
        save_test_logits=args.save_test_logits,
        gpu_resident=not args.no_gpu_resident,
        deterministic=args.deterministic,
        no_decay_norm_bias=args.no_decay_norm_bias,
    )


if __name__ == "__main__":
    main()
