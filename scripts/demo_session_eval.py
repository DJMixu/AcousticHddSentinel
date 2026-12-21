#!/usr/bin/env python3
"""Report (no asserts): app-parity SESSION verdicts on whole recordings, optionally through a simulated
speaker -> room -> microphone chain (the demo channel: a YouTube clip played from a laptop to the phone).

Session = up to 5 windows of 3 s with 1.5 s hop (MainViewModel), fault if >= 2 fault windows.
Non-fault verdict approximates computeFinalVerdict: 'normal' if RPM seen (and not all silence) or
(probNormal >= 0.55 and entropy <= 0.78 and ambient-OOD windows < half), else 'ambient'.

Input list: TSV/CSV with columns path,label (label in {fault, healthy, ambient}) [,group].
"""
import argparse, csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SR = 22050
WIN = int(3.0 * SR)
HOP = int(1.5 * SR)
OOD_KEYS = ("fan", "wentyl", "traffic", "ruch", "coil", "metronom", "silence", "cisza", "purifier", "aerodyn")


def speaker_chain(y, rng, strength=1.0):
    """Laptop speaker + room + phone mic. Deterministic given rng."""
    from scipy.signal import butter, sosfilt, fftconvolve
    hp = rng.uniform(120, 250) * strength + 20 * (1 - strength)
    sos = butter(4, hp, btype="highpass", fs=SR, output="sos")
    y = sosfilt(sos, y)
    lp = rng.uniform(6500, 10000)
    y = sosfilt(butter(4, lp, btype="lowpass", fs=SR, output="sos"), y)
    # speaker resonance bump 600-3000 Hz
    f0 = rng.uniform(600, 3000)
    sos = butter(2, [f0 / 1.4, f0 * 1.4], btype="bandpass", fs=SR, output="sos")
    y = y + rng.uniform(0.2, 0.8) * strength * sosfilt(sos, y)
    # soft clipping of cheap speaker
    drive = rng.uniform(1.0, 3.0)
    y = np.tanh(drive * y / (np.max(np.abs(y)) + 1e-9)) / np.tanh(drive)
    # room
    rt60 = rng.uniform(0.15, 0.5)
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0 / max(rng.uniform(0.3, 1.0), 1e-3)
    y = fftconvolve(y, ir)[: len(y)]
    # mic noise
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * rng.uniform(0.01, 0.08)
    snr_db = rng.uniform(20, 40)
    y = y + rng.standard_normal(len(y)) * np.sqrt(np.mean(y ** 2)) * 10 ** (-snr_db / 20)
    return y.astype(np.float32)


_PRED = None


def _init(model_path):
    global _PRED
    if model_path.endswith(".pt"):
        import torch
        torch.set_num_threads(1)
        from ml.train_ensemble import load_member_model
        from ml.app_parity import torch_predictor
        model, _ = load_member_model(model_path, 4, torch.device("cpu"))
        model.eval()
        _PRED = torch_predictor(model)
        return
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    from ml.app_parity import onnx_predictor
    _PRED = onnx_predictor(model_path)


def _entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def eval_file(args):
    path, label, chain, seed, start_frac = args
    import librosa
    from ml.app_parity import diagnose_chunk_app_parity
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception as e:  # noqa
        return {"path": path, "label": label, "error": str(e)}
    need = WIN + 4 * HOP
    if len(y) < WIN:
        return {"path": path, "label": label, "error": "too short"}
    start = int(max(0, len(y) - need) * start_frac)
    seg = y[start:start + need]
    if len(seg) < need:
        # the phone keeps recording after a short clip ends: pad with silence (audit M5)
        seg = np.concatenate([seg, np.zeros(need - len(seg), dtype=seg.dtype)])
    if chain:
        rng = np.random.default_rng(seed)
        seg = speaker_chain(seg, rng)
    else:
        # recorder-level normalisation like a phone at a sane distance
        seg = (seg / (np.sqrt(np.mean(seg ** 2)) + 1e-12) * 0.03).astype(np.float32)
    wins = []
    n_fault = 0
    for i in range(5):
        a = i * HOP
        if a + WIN > len(seg):
            break
        w = diagnose_chunk_app_parity(seg[a:a + WIN], _PRED)
        wins.append(w)
        # MainViewModel.onWindowReady early stopping (:351-372), audit H1
        f = w["is_fault_window"]
        n_fault += f
        conf = w["sanitized_probabilities"]["normal"]
        if n_fault >= 2:
            break
        if not f and w["has_rotation"] and conf >= 0.80:
            break
        if len(wins) >= 3 and not f and not wins[-2]["is_fault_window"] and not wins[-3]["is_fault_window"] and conf >= 0.70:
            break
    is_fault = n_fault >= 2  # 1-window rule only applies to a manual short stop, never simulated here
    avg = np.mean([[w["sanitized_probabilities"][k] for k in ("beeping", "clicking", "normal", "scratching")] for w in wins], 0)
    rpm = any(w["has_rotation"] for w in wins)
    ood = sum(1 for w in wins if w["guard_triggered"] and any(k in (w["guard_reason"] or "").lower() for k in OOD_KEYS))
    allsil = all(w["silence_gate"] for w in wins)
    if is_fault:
        verdict = "fault"
    elif rpm and not allsil:
        verdict = "normal"
    elif allsil or (ood > 0 and 2 * ood >= len(wins)) or avg[2] < 0.55 or _entropy(avg) > 0.78:
        verdict = "ambient"
    else:
        verdict = "normal"
    return {
        "path": path, "label": label, "verdict": verdict, "n_win": len(wins), "n_fault_win": int(n_fault),
        "max_raw_fault_p": float(max(1 - w["raw_probabilities"]["normal"] for w in wins)),
        "mean_fault_p": float(np.mean([w["fault_probability"] for w in wins])),
        "guard_vetoes": sum(1 for w in wins if w["guard_triggered"] and not w["silence_gate"]),
        "guard_reasons": sorted({(w["guard_reason"] or "")[:60] for w in wins if w["guard_triggered"]}),
        "rpm": rpm, "ood_windows": ood,
        "win_fault_p": [round(float(w["fault_probability"]), 4) for w in wins],
        "win_raw_fault_p": [round(float(1 - w["raw_probabilities"]["normal"]), 4) for w in wins],
        "win_guard": [bool(w["guard_triggered"] and not w["silence_gate"]) for w in wins],
        "win_silence": [bool(w["silence_gate"]) for w in wins],
        "avg_probs": [round(float(v), 4) for v in avg],
        "win_rotation": [bool(w["has_rotation"]) for w in wins],
        "win_normal": [round(float(w["sanitized_probabilities"]["normal"]), 4) for w in wins],
        "win_is_fault": [bool(w["is_fault_window"]) for w in wins],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--onnx", "--model", default=os.path.join(ROOT, "android/app/src/main/assets/best_hdd_cnn_model_int8.onnx"))
    ap.add_argument("--chain", action="store_true", help="simulate speaker->room->mic")
    ap.add_argument("--sessions", type=int, default=1, help="sessions per file (different start offsets / chain seeds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.list), delimiter="\t" if a.list.endswith(".tsv") else ","))
    jobs = []
    for i, r in enumerate(rows):
        for s in range(a.sessions):
            frac = 0.5 if a.sessions == 1 else (s + 0.5) / a.sessions
            jobs.append((r["path"], r["label"], a.chain, 1000 * i + s, frac))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.onnx,)) as ex:
        res = list(ex.map(eval_file, jobs, chunksize=4))
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in res if "error" not in r]
    print(f"{len(ok)} sessions ({len(res) - len(ok)} errors), chain={a.chain}, onnx={os.path.basename(a.onnx)}")
    for lab in ("fault", "healthy", "ambient"):
        rr = [r for r in ok if r["label"] == lab]
        if not rr:
            continue
        c = {v: sum(r["verdict"] == v for r in rr) for v in ("fault", "normal", "ambient")}
        print(f"  {lab:8s} n={len(rr):4d}  -> fault {c['fault']/len(rr):6.1%}  normal {c['normal']/len(rr):6.1%}  ambient {c['ambient']/len(rr):6.1%}")


if __name__ == "__main__":
    main()
