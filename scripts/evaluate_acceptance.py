#!/usr/bin/env python3
"""
evaluate_acceptance.py — Ocena modelu według kryteriów akceptacji v6 (decyzja 2026-12-16).

Odtwarza geometrię sesji aplikacji Android na surowych nagraniach z wybranego splitu:
  - sesja = 9 s audio, do 5 okien 3.0 s z krokiem 1.5 s (AudioRecorder: step = windowSize / 2),
  - okno z zero-mean RMS < 0.002 (surowy sygnał, przed wzmocnieniem) -> P(fault) = 0 (bramka ciszy),
  - P(fault) = P(beeping) + P(clicking) + P(scratching), okno awaryjne przy P(fault) >= 0.70,
  - werdykt sesji „awaria” przy >= 2 oknach awaryjnych z wczesnym zatrzymaniem jak w aplikacji
    (ml/app_parity.session_verdict; krótsze sesje bez reguły 1-z-1),
  - nagranie dzielone na kolejne, nienakładające się sesje 9 s.

To ocena samego CNN (bez strażnika DSP i fuzji) — ablacja z fuzją to osobny krok.

Metryki: FPR (sesje zdrowe oznaczone jako awaria) i czułość (sesje awaryjne wykryte).
Każdy fizyczny dysk ma równą wagę (średnia jego sesji); 95% CI z bootstrapu po dyskach.
Kryteria: FPR <= 5%, czułość >= 85%.

Split i dysk każdego nagrania pochodzą z dataset_encoded/split_manifest.json (audyt M5); hash manifestu
musi zgadzać się z checkpoint["split_manifest_sha256"] (inaczej błąd, chyba że --allow-legacy-split).
Raport (nie test): kod wyjścia 0 niezależnie od wyniku; werdykt jest w wypisanym podsumowaniu i JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.hdd_audio_encoder import (  # noqa: E402
    CHUNK_DURATION, RMS_SILENCE_THRESHOLD, TARGET_SR, encode_audio_chunk,
    OUTPUT_DIR, loop_pad_with_crossfade, load_split_manifest,
)
from ml.app_parity import session_verdict  # noqa: E402
from ml.model_cnn import AcousticHddSentinelCNN  # noqa: E402

WIN = int(CHUNK_DURATION * TARGET_SR)
STEP = WIN // 2
MAX_WINDOWS = 5
SESSION = WIN + (MAX_WINDOWS - 1) * STEP  # 9 s
FPR_MAX = 0.05
SENS_MIN = 0.85


def load_model(weights: Path, device: torch.device, num_classes: int):
    """Zwraca (model, checkpoint)."""
    ckpt = torch.load(weights, map_location=device, weights_only=True)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    use_smpc = bool(ckpt.get("use_smpc", False)) if isinstance(ckpt, dict) else False
    if "use_smpc_head" in state:
        use_smpc = bool(state["use_smpc_head"].item())
    sub_t = state.get("smpc_prototypes")
    m = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3
    model = AcousticHddSentinelCNN(num_classes=num_classes, use_smpc_head=use_smpc, smpc_subcenters=m).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ckpt


def manifest_items(ckpt, split: str, categorized_dir: Path, encoded_dir: Path, allow_legacy_split: bool = False):
    """
    [(ścieżka, klasa, dysk)] splitu z manifestu; dysk = group_key z manifestu.
    Checkpoint bez split_manifest_sha256 (v5/v6) -> RuntimeError, chyba że allow_legacy_split.
    """
    expected = ckpt.get("split_manifest_sha256") if isinstance(ckpt, dict) else None
    if not expected:
        msg = ("Checkpoint nie zawiera split_manifest_sha256 (model sprzed manifestu splitu): "
               "nie wiadomo, na których nagraniach był trenowany.")
        if not allow_legacy_split:
            raise RuntimeError(msg + " Użyj --allow-legacy-split, aby mimo to kontynuować.")
        print("!" * 80)
        print(f"[OSTRZEŻENIE] {msg}")
        print(f"[OSTRZEŻENIE] Split '{split}' może zawierać nagrania TRENINGOWE tego modelu; wyniki są zawyżone.")
        print("!" * 80)
    manifest = load_split_manifest(encoded_dir, expected_sha256=expected or None)
    return [(Path(categorized_dir) / f["file"], f["class"], f["group_key"])
            for f in manifest["files"] if f["split"] == split]


def sessions_of(y: np.ndarray):
    """Kolejne sesje 9 s; każda jako lista okien 3 s (jak w aplikacji). Krótkie nagranie -> 1 okno z loop-pad."""
    if len(y) < WIN:
        return [[loop_pad_with_crossfade(y, WIN)]]
    out = []
    for s0 in range(0, len(y) - WIN + 1, SESSION):
        seg = y[s0:s0 + SESSION]
        wins = [seg[o:o + WIN] for o in range(0, len(seg) - WIN + 1, STEP)][:MAX_WINDOWS]
        if len(wins) >= 2 or (wins and not out):  # 1-oknowy ogon nie może być awarią (reguła >= 2): pomijany
            out.append(wins)
    return out


def drive_bootstrap(drive_scores: list, n_boot: int, rng: np.random.Generator):
    arr = np.asarray(drive_scores, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    boots = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", choices=["train", "validate", "test"])
    ap.add_argument("--categorized-dir", default=str(PROJECT_ROOT / "dataset_categorized"))
    ap.add_argument("--encoded-dir", default=str(OUTPUT_DIR), help="Katalog z split_manifest.json")
    ap.add_argument("--allow-legacy-split", action="store_true",
                    help="Zezwól na checkpoint bez split_manifest_sha256 (split może zawierać nagrania treningowe)")
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="Ścieżka raportu JSON")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    classes = ["beeping", "clicking", "normal", "scratching"]
    normal_idx = classes.index("normal")
    model, ckpt = load_model(Path(args.weights), device, len(classes))

    items = manifest_items(ckpt, args.split, Path(args.categorized_dir), Path(args.encoded_dir),
                           args.allow_legacy_split)
    items = [(p, c, d) for p, c, d in items if not p.name.lower().startswith(("synth_", "oe_"))]

    per_drive = defaultdict(list)  # (is_fault, drive) -> lista werdyktów sesji
    per_recording = []
    for path, cls, drive in sorted(items):
        y, _ = librosa.load(str(path), sr=TARGET_SR, mono=True)
        is_fault = cls != "normal"
        verdicts = []
        for wins in sessions_of(y):
            tensors, gated = [], []
            for w in wins:
                wz = w - float(np.mean(w))
                gated.append(float(np.sqrt(np.mean(wz ** 2))) < RMS_SILENCE_THRESHOLD)
                tensors.append(encode_audio_chunk(w, tensor_format="pytorch"))
            with torch.no_grad():
                probs = model(torch.from_numpy(np.stack(tensors)).to(device)).cpu().numpy()
            p_fault = 1.0 - probs[:, normal_idx]
            p_fault[np.asarray(gated)] = 0.0
            verdicts.append(session_verdict(p_fault, threshold=args.threshold, silence=gated))
        per_drive[(is_fault, drive)].extend(verdicts)
        per_recording.append({"file": f"{cls}/{path.name}", "drive": drive, "sessions": len(verdicts),
                              "flagged": int(sum(verdicts))})

    rng = np.random.default_rng(args.seed)
    normal_scores = [np.mean(v) for (f, _), v in per_drive.items() if not f and v]
    fault_scores = [np.mean(v) for (f, _), v in per_drive.items() if f and v]
    fpr = drive_bootstrap(normal_scores, args.bootstrap, rng)
    sens = drive_bootstrap(fault_scores, args.bootstrap, rng)
    n_sess = lambda fault: sum(len(v) for (f, _), v in per_drive.items() if f == fault)

    report = {
        "weights": str(args.weights), "split": args.split, "threshold": args.threshold,
        "split_manifest_sha256": ckpt.get("split_manifest_sha256") if isinstance(ckpt, dict) else None,
        "evaluation": "CNN-only, sesje 9 s / 5 okien, >=2 okna awaryjne, bramka RMS 0.002, równa waga dysków",
        "normal": {"drives": len(normal_scores), "sessions": n_sess(False),
                   "fpr": fpr[0], "fpr_ci95": [fpr[1], fpr[2]]},
        "fault": {"drives": len(fault_scores), "sessions": n_sess(True),
                  "sensitivity": sens[0], "sensitivity_ci95": [sens[1], sens[2]]},
        "criteria": {"fpr_max": FPR_MAX, "sensitivity_min": SENS_MIN,
                     "fpr_point_ok": fpr[0] <= FPR_MAX, "fpr_ci_upper_ok": fpr[2] <= FPR_MAX,
                     "sensitivity_point_ok": sens[0] >= SENS_MIN, "sensitivity_ci_lower_ok": sens[1] >= SENS_MIN},
        "recordings": per_recording,
    }
    print(f"Split {args.split}: zdrowe dyski {len(normal_scores)} ({n_sess(False)} sesji), "
          f"uszkodzone dyski {len(fault_scores)} ({n_sess(True)} sesji)")
    print(f"FPR       = {fpr[0]*100:5.1f}%  (95% CI {fpr[1]*100:.1f}–{fpr[2]*100:.1f}%)   kryterium <= {FPR_MAX*100:.0f}%")
    print(f"Czułość   = {sens[0]*100:5.1f}%  (95% CI {sens[1]*100:.1f}–{sens[2]*100:.1f}%)   kryterium >= {SENS_MIN*100:.0f}%")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"Raport: {args.out}")


if __name__ == "__main__":
    main()
