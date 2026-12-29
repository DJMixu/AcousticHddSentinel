#!/usr/bin/env python3
"""
cross_validate.py — walidacja krzyżowa po fizycznych dyskach (decyzja 2026-12-16, audyt H1).

Kroki:
  prepare  Podział na 5 foldów (StratifiedGroupKFold: grupa = drive_id z data/recording_drive_map.csv,
           warstwa = klasa). synth_*, oe_*, github_hdds_* zawsze w train. W każdym foldzie ~15% dysków
           treningowych to wewnętrzny validate (WYŁĄCZNIE early stopping). Każde nagranie kodowane raz w trybie
           train i raz eval do cv_cache/; foldy to katalogi dowiązań cv_runs/folds/fold_k/{train,validate,test}
           z własnym split_manifest.json.
  train    Trening wariantu (A: seed 777; B: komitet 777+42+123; C: skład normal 0.80/0.10/0.10) w każdym foldzie
           bez kalibracji biasu w foldzie (--target-val-fpr 0), a potem zapis logitów BEZ normal_logit_bias dla
           okien sesji (9 s / 5 okien, krok 1.5 s, jak w aplikacji) wszystkich nagrań testowych foldu.
           Przerwany przebieg można wznowić: gotowe foldy są pomijane.
  analyze  osobny skrypt: scripts/cv_analyze.py (bias dobierany cross-fit na logitach pozostałych foldów).

Użycie:
  .venv_rocm/bin/python scripts/cross_validate.py prepare
  .venv_rocm/bin/python scripts/cross_validate.py train --variant A
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hdd_audio_encoder import (  # noqa: E402
    AUDIO_EXTENSIONS, CHUNK_DURATION, RMS_SILENCE_THRESHOLD, TARGET_SR, encode_audio_chunk, encode_file_to_dir,
    find_unmapped_files, load_drive_map, loop_pad_with_crossfade, resolve_group_key, split_manifest_sha256,
    write_split_manifest,
)
from ml.app_parity import session_verdict  # noqa: E402

CATEGORIZED = PROJECT_ROOT / "dataset_categorized"
CACHE = PROJECT_ROOT / "cv_cache"
RUNS = PROJECT_ROOT / "cv_runs"
N_FOLDS = 5
CV_SEED = 2026


def rep_paths(repeat: int):
    """Powtórzenie 0 = pierwotny podział (cv_runs/folds, cv_runs/variant_*); r > 0 = inny los foldów
    (cv_runs/rep{r}/folds, cv_runs/rep{r}/variant_*, seed CV_SEED + 1000 r). Cache tensorów jest wspólny."""
    if repeat == 0:
        return RUNS / "folds", RUNS, CV_SEED
    base = RUNS / f"rep{repeat}"
    return base / "folds", base, CV_SEED + 1000 * repeat
INNER_VAL_SPLITS = 7  # 1/7 ≈ 14% dysków treningowych foldu
TRAIN_ONLY_PREFIXES = ("synth_", "oe_", "github_hdds_")
CLASSES = ["beeping", "clicking", "normal", "scratching"]

# Przepis v5/v6 z TODO.md (krok 2). Bias i progi OOD NIE są dopasowywane w foldzie.
RECIPE = [
    "--use-smpc", "--epochs", "35", "--batch-size", "32", "--normal-target-share", "0.56",
    "--smpc-scale", "12.0", "--dropout", "0.40", "--weight-decay", "1e-3", "--label-smoothing", "0.06",
    "--ood-threshold-min", "0.30", "--target-val-fpr", "0",
]
VARIANTS = {
    "A": {"seeds": [777], "extra": []},
    "B": {"seeds": [777, 42, 123], "extra": [], "reuse_from": "A"},
    "C": {"seeds": [777], "extra": ["--normal-composition", "real=0.80,oe=0.10,synth=0.10"]},
}

WIN = int(CHUNK_DURATION * TARGET_SR)
STEP = WIN // 2
MAX_WINDOWS = 5
SESSION = WIN + (MAX_WINDOWS - 1) * STEP


# ----------------------------------------------------------------------------- prepare
def list_files():
    drive_map = load_drive_map()
    unmapped = find_unmapped_files(CATEGORIZED, drive_map)
    if unmapped:
        raise SystemExit(f"{len(unmapped)} nagrań bez drive_id w mapie dysków (dysk mógłby trafić do train i test): {unmapped}")
    out = []
    for cls in CLASSES:
        for p in sorted((CATEGORIZED / cls).iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                train_only = p.name.lower().startswith(TRAIN_ONLY_PREFIXES)
                out.append({"path": p, "cls": cls, "drive": resolve_group_key(p, cls, drive_map),
                            "train_only": train_only})
    return out


def group_strata(files):
    """Klasa dysku do stratyfikacji: dysk nagrany w kilku klasach dostaje klasę awarii o największej liczbie plików."""
    by_drive = defaultdict(Counter)
    for f in files:
        by_drive[f["drive"]][f["cls"]] += 1
    return {d: c.most_common(1)[0][0] for d, c in by_drive.items()}


def stratified_group_split(drives, strata, n_splits, seed):
    """Zwraca listę n_splits zbiorów dysków (StratifiedGroupKFold na poziomie dysków)."""
    from sklearn.model_selection import StratifiedGroupKFold
    drives = sorted(drives)
    y = [strata[d] for d in drives]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [{drives[i] for i in te} for _, te in sgkf.split(np.zeros(len(drives)), y, groups=drives)]


def cache_dir(path: Path, cls: str, mode: str) -> Path:
    """Katalog tensorów nagrania kluczowany treścią pliku: nowe audio pod tą samą nazwą = nowy katalog, a dowiązania
    innych powtórzeń (cv_runs/rep*/folds) nadal wskazują na niezmienione tensory."""
    return CACHE / mode / cls / f"{path.stem}.{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"


def _encode_job(job):
    warnings.simplefilter("ignore")
    path, cls, mode = job
    out = cache_dir(path, cls, mode)
    if not out.is_dir():
        tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        encode_file_to_dir(path, cls, tmp, is_train=(mode == "train"))
        os.replace(tmp, out)  # atomowo: przerwane kodowanie nie wygląda na gotowe
    return path, mode, len(cached_tensors(path, cls, mode))


def cached_tensors(path: Path, cls: str, mode: str):
    d = cache_dir(path, cls, mode)
    return sorted(d.glob("*.npy")) if d.is_dir() else []


def cmd_prepare(args):
    folds_dir, _, cv_seed = rep_paths(args.repeat)
    files = list_files()
    real = [f for f in files if not f["train_only"]]
    strata = group_strata(real)
    folds = stratified_group_split({f["drive"] for f in real}, strata, N_FOLDS, cv_seed)

    jobs = [(f["path"], f["cls"], mode) for f in files for mode in (("train", "eval") if not f["train_only"] else ("train",))]
    print(f"Kodowanie {len(jobs)} zadań do {CACHE} (pomija już zakodowane)...")
    with ProcessPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(_encode_job, jobs, chunksize=2), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}")

    if folds_dir.exists():
        shutil.rmtree(folds_dir)
    summary = []
    for k, test_drives in enumerate(folds):
        train_drives = {f["drive"] for f in real} - test_drives
        inner = stratified_group_split(train_drives, strata, INNER_VAL_SPLITS, cv_seed + k)[0]
        fold_dir = folds_dir / f"fold_{k}"
        manifest = []
        counts = defaultdict(Counter)  # liczba RÓŻNYCH dysków real per (split, klasa)
        for f in files:
            if f["train_only"] or f["drive"] in (train_drives - inner):
                split, mode = "train", "train"
            elif f["drive"] in inner:
                split, mode = "validate", "eval"
            else:
                split, mode = "test", "eval"
            tensors = cached_tensors(f["path"], f["cls"], mode)
            dst = fold_dir / split / f["cls"]
            dst.mkdir(parents=True, exist_ok=True)
            for t in tensors:
                os.symlink(t, dst / t.name)
            manifest.append({"file": f"{f['cls']}/{f['path'].name}", "class": f["cls"], "split": split,
                             "group_key": f["drive"], "n_tensors": len(tensors)})
        for split in ("train", "validate", "test"):
            for cls in CLASSES:
                counts[split][cls] = len({m["group_key"] for m in manifest
                                          if m["split"] == split and m["class"] == cls
                                          and not Path(m["file"]).name.lower().startswith(TRAIN_ONLY_PREFIXES)})
        write_split_manifest(fold_dir, manifest, ratios=(N_FOLDS, INNER_VAL_SPLITS, 0), seed=cv_seed)
        summary.append({"fold": k, "real_drives": {s: dict(c) for s, c in counts.items()}})
        print(f"fold {k}: dyski real (train / inner-val / test) per klasa: "
              + "; ".join(f"{c}: {counts['train'][c]}/{counts['validate'][c]}/{counts['test'][c]}" for c in CLASSES))
    (folds_dir / "folds.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- train
def session_windows(y: np.ndarray):
    """Sesje 9 s, okna 3 s z krokiem 1.5 s (jak AudioRecorder w aplikacji); krótkie nagranie -> 1 okno z loop-pad.

    Ten skrypt zapisuje tylko logity okien; werdykt sesji liczy wyłącznie ml/app_parity.session_verdict
    (>= 2 okna, wczesne zatrzymanie jak MainViewModel, ogony < 5 okien bez reguły 1-z-1), zob. session_is_fault.
    """
    if len(y) < WIN:
        return [[loop_pad_with_crossfade(y, WIN)]]
    out = []
    for s0 in range(0, len(y) - WIN + 1, SESSION):
        seg = y[s0:s0 + SESSION]
        wins = [seg[o:o + WIN] for o in range(0, len(seg) - WIN + 1, STEP)][:MAX_WINDOWS]
        if len(wins) >= 2 or (wins and not out):  # 1-oknowy ogon nie może być awarią (reguła >= 2): pomijany
            out.append(wins)
    return out


def session_is_fault(window_pfaults, threshold: float = 0.70) -> bool:
    """Werdykt sesji z P(fault) okien (okna wyciszone: P(fault) = 0) — jedyna reguła: app_parity.session_verdict."""
    return session_verdict(window_pfaults, threshold=threshold)


def session_logits(weights: Path, fold_dir: Path, out_csv: Path, device: str):
    import librosa
    import torch
    from model_cnn import AcousticHddSentinelCNN

    ckpt = torch.load(weights, map_location=device, weights_only=True)
    state = ckpt["state_dict"]
    m = int(state["smpc_prototypes"].shape[1]) if state.get("smpc_prototypes") is not None else 3
    model = AcousticHddSentinelCNN(num_classes=len(CLASSES), use_smpc_head=bool(ckpt.get("use_smpc")),
                                   smpc_subcenters=m).to(device)
    model.load_state_dict(state, strict=True)
    model.normal_logit_bias.fill_(0.0)  # bias dobiera cv_analyze.py (cross-fit)
    model.eval()

    manifest = json.loads((fold_dir / "split_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for item in manifest["files"]:
        if item["split"] != "test":
            continue
        path = CATEGORIZED / item["file"]
        y, _ = librosa.load(str(path), sr=TARGET_SR, mono=True)
        for s_idx, wins in enumerate(session_windows(y)):
            tensors, gated = [], []
            for w in wins:
                wz = w - float(np.mean(w))
                gated.append(int(float(np.sqrt(np.mean(wz ** 2))) < RMS_SILENCE_THRESHOLD))
                tensors.append(encode_audio_chunk(w, tensor_format="pytorch"))
            with torch.no_grad():
                logits = model(torch.from_numpy(np.stack(tensors)).to(device), return_logits=True).cpu().numpy()
            for w_idx, (lg, g) in enumerate(zip(logits, gated)):
                rows.append([item["file"], item["class"], item["group_key"], s_idx, w_idx, len(wins), g]
                            + [f"{v:.6f}" for v in lg])
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "drive", "session", "window", "n_windows", "gated"]
                   + [f"logit_{c}" for c in CLASSES])
        w.writerows(rows)
    return len(rows)


def run_manifest_sha(run_dir: Path):
    """Hash manifestu foldu, na którym powstał przebieg: run_meta.json, a dla starych przebiegów checkpoint."""
    meta = run_dir / "run_meta.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))["split_manifest_sha256"]
    weights = run_dir / "best_hdd_cnn_model.pt"
    if weights.exists():
        import torch
        return torch.load(weights, map_location="cpu", weights_only=True).get("split_manifest_sha256")
    return None


def assert_run_matches_fold(run_dir: Path, fold_dir: Path):
    got, want = run_manifest_sha(run_dir), split_manifest_sha256(fold_dir)
    if got != want:
        raise SystemExit(f"{run_dir}: przebieg z innego podziału (manifest {str(got)[:12]}, fold {want[:12]}). "
                         f"Przenieś stare cv_runs/variant_* albo przywróć foldy.")


def cmd_train(args):
    var = VARIANTS[args.variant]
    folds_dir, runs, _ = rep_paths(args.repeat)
    folds = sorted(folds_dir.glob("fold_*"))
    if len(folds) != N_FOLDS:
        raise SystemExit("Brak foldów: uruchom najpierw 'prepare'.")
    for fold_dir in folds:
        for seed in var["seeds"]:
            run_dir = runs / f"variant_{args.variant}" / fold_dir.name / f"seed_{seed}"
            src = var.get("reuse_from")
            if src:
                src_dir = runs / f"variant_{src}" / fold_dir.name / f"seed_{seed}"
                if (src_dir / "session_logits.csv").exists() and not run_dir.exists():
                    assert_run_matches_fold(src_dir, fold_dir)
                    run_dir.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(src_dir, run_dir, target_is_directory=True)
                    print(f"[{args.variant}] {fold_dir.name} seed {seed}: używa przebiegu wariantu {src}")
                    continue
            if (run_dir / "session_logits.csv").exists() or (run_dir / "best_hdd_cnn_model.pt").exists():
                assert_run_matches_fold(run_dir, fold_dir)
            if (run_dir / "session_logits.csv").exists():
                print(f"[{args.variant}] {fold_dir.name} seed {seed}: gotowe, pomijam")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            weights = run_dir / "best_hdd_cnn_model.pt"
            if not weights.exists():
                cmd = [sys.executable, str(PROJECT_ROOT / "ml" / "train_cnn.py"), *RECIPE, *var["extra"],
                       "--seed", str(seed), "--dataset-dir", str(fold_dir), "--output-dir", str(run_dir),
                       "--overwrite"]
                print(f"[{args.variant}] {fold_dir.name} seed {seed}: trening...", flush=True)
                with open(run_dir / "train.log", "w", encoding="utf-8") as log:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
            n = session_logits(weights, fold_dir, run_dir / "session_logits.tmp.csv", args.device)
            (run_dir / "run_meta.json").write_text(
                json.dumps({"split_manifest_sha256": split_manifest_sha256(fold_dir)}), encoding="utf-8")
            os.replace(run_dir / "session_logits.tmp.csv", run_dir / "session_logits.csv")
            print(f"[{args.variant}] {fold_dir.name} seed {seed}: {n} okien sesji zapisanych", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--repeat", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
