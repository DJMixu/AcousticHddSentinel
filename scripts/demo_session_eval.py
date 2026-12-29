#!/usr/bin/env python3
"""Report (no asserts): app-parity SESSION verdicts on whole recordings, optionally through a simulated
speaker -> room -> microphone chain (the demo channel: a YouTube clip played from a laptop to the phone).

Session = up to 5 windows of 3 s with 1.5 s hop (MainViewModel), fault if >= 2 fault windows.
Non-fault verdict approximates computeFinalVerdict: 'normal' if RPM seen (and not all silence) or
(probNormal >= 0.55 and entropy <= 0.78 and ambient-OOD windows < half), else 'ambient'.

Input list: TSV/CSV with columns path,label (label in {fault, healthy, ambient}) [,group] [,drive_id].
Without drive_id, the drive is looked up in data/recording_drive_map.csv by class/filename; per-drive
rates weight each physical drive equally.
"""
import argparse, csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml.dsp_adversarial_guard import DSPAdversarialGuard  # noqa: E402
from ml.playback_augment import speaker_chain  # noqa: E402

SR = 22050
WIN = int(3.0 * SR)
HOP = int(1.5 * SR)
# AudioRecorder: default raw mode (AudioPreferences.DEFAULT_RAW_AUDIO_MODE=true) opens VOICE_RECOGNITION first
# -> sourcePreGain = DspConstants.RAW_MIC_HARDWARE_PREGAIN (4.0); UNPROCESSED would give 8.0, non-raw mode 1.0.
DEFAULT_SOURCE_PRE_GAIN = 4.0
DRIVE_MAP = os.path.join(ROOT, "data", "recording_drive_map.csv")


class _FlagGuard(DSPAdversarialGuard):
    """DSPAdversarialGuard that records the per-window OOD detector flags (DspPhysicalGuard.SanitizationResult
    isAerodynamicFanOrPurifier / isCityTrafficNoise / isCoilWhine / isPeriodicMetronome), which the app counts
    as ambient-OOD windows in MainViewModel.java:299-305 (together with isSilenceGate)."""

    def protect_and_sanitize_predictions(self, *args, **kwargs):
        self.flags = {"fan": False, "city": False, "coil": False, "metronome": False}
        return super().protect_and_sanitize_predictions(*args, **kwargs)

    def _rec(self, key, res):
        if hasattr(self, "flags"):
            self.flags[key] = bool(res[0])
        return res

    def is_aerodynamic_fan(self, *a, **k):
        return self._rec("fan", super().is_aerodynamic_fan(*a, **k))

    def is_city_traffic_noise(self, *a, **k):
        return self._rec("city", super().is_city_traffic_noise(*a, **k))

    def is_coil_whine(self, *a, **k):
        return self._rec("coil", super().is_coil_whine(*a, **k))


_PRED = None
_GUARD = None


def _init(model_path):
    global _PRED, _GUARD
    _GUARD = _FlagGuard()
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
    _PRED = onnx_predictor(model_path, threads=1)  # jeden wątek na proces puli


def _entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def run_session(seg, pre_gain, predict, guard):
    """One app session on raw audio (before sourcePreGain): up to 5 windows with early stopping and the
    three-way verdict of MainViewModel.computeFinalVerdict. Returns (verdict, windows, mean probabilities)."""
    from ml.app_parity import (CLASSES, EARLY_STOP_NONE, ambient_ood_window,
                               diagnose_chunk_app_parity, early_stop_reason)
    wins = []
    n_fault = 0
    for i in range(5):
        a = i * HOP
        if a + WIN > len(seg):
            break
        guard.flags = {"fan": False, "city": False, "coil": False, "metronome": False}
        w = diagnose_chunk_app_parity(seg[a:a + WIN], predict, source_pre_gain=pre_gain, guard=guard)
        w["ood_flags"] = dict(guard.flags)
        # MainViewModel.isAmbientOodWindow: silence gate, or a guard flag whose veto moved mass to normal
        w["is_ood"] = ambient_ood_window(
            any(w["ood_flags"].values()), bool(w["silence_gate"]),
            [w["raw_probabilities"][k] for k in CLASSES],
            [w["sanitized_probabilities"][k] for k in CLASSES])
        wins.append(w)
        # MainViewModel.onWindowReady early stopping (:351-372), audit H1
        f = bool(w["is_fault_window"])
        n_fault += f
        conf = w["stop_confidence"]
        reason = early_stop_reason(n_fault, f, bool(w["has_rotation"]), conf, len(wins),
                                   len(wins) >= 2 and bool(wins[-2]["is_fault_window"] or wins[-2]["silence_gate"]),
                                   len(wins) >= 3 and bool(wins[-3]["is_fault_window"] or wins[-3]["silence_gate"]),
                                   silence_gate=bool(w["silence_gate"]))
        if reason != EARLY_STOP_NONE:
            break
    is_fault = n_fault >= 2  # 1-window rule only applies to a manual short stop, never simulated here
    avg = np.mean([[w["sanitized_probabilities"][k] for k in ("beeping", "clicking", "normal", "scratching")] for w in wins], 0)
    ood = sum(1 for w in wins if w["is_ood"])
    allsil = all(w["silence_gate"] for w in wins)
    if is_fault:
        verdict = "fault"
    # Rotacja nie nadpisuje niskiej pewności ani większości okien OOD (MainViewModel.computeFinalVerdict)
    elif allsil or (ood > 0 and 2 * ood >= len(wins)) or avg[2] < 0.55 or _entropy(avg) > 0.78:
        verdict = "ambient"
    else:
        verdict = "normal"
    return verdict, wins, avg


def eval_file(args):
    path, label, chain, seed, start_frac, pre_gain = args
    import librosa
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
        seg = speaker_chain(seg, SR, rng)
    else:
        # recorder-level normalisation like a phone at a sane distance
        seg = (seg / (np.sqrt(np.mean(seg ** 2)) + 1e-12) * 0.03).astype(np.float32)
    verdict, wins, avg = run_session(seg, pre_gain, _PRED, _GUARD)
    n_fault = sum(bool(w["is_fault_window"]) for w in wins)
    rpm = any(w["has_rotation"] for w in wins)
    ood = sum(1 for w in wins if w["is_ood"])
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
        "win_ood_flags": [w["ood_flags"] for w in wins],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--onnx", "--model", default=os.path.join(ROOT, "android/app/src/main/assets/best_hdd_cnn_model_int8.onnx"))
    ap.add_argument("--chain", action="store_true", help="simulate speaker->room->mic")
    ap.add_argument("--sessions", type=int, default=1, help="sessions per file (different start offsets / chain seeds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--source-pre-gain", type=float, default=DEFAULT_SOURCE_PRE_GAIN,
                    help="AudioRecorder sourcePreGain (app default 4.0 = raw mode on VOICE_RECOGNITION/MIC; 8.0 UNPROCESSED; 1.0 raw mode off)")
    ap.add_argument("--drive-map", default=DRIVE_MAP, help="CSV with plik,drive_id for per-drive aggregation")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.list), delimiter="\t" if a.list.endswith(".tsv") else ","))
    jobs = []
    for i, r in enumerate(rows):
        for s in range(a.sessions):
            frac = 0.5 if a.sessions == 1 else (s + 0.5) / a.sessions
            jobs.append((r["path"], r["label"], a.chain, 1000 * i + s, frac, a.source_pre_gain))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.onnx,)) as ex:
        res = list(ex.map(eval_file, jobs, chunksize=4))
    dmap = load_drive_map(a.drive_map)
    drive_of = {r["path"]: (r.get("drive_id") or "").strip() or lookup_drive(r["path"], dmap) for r in rows}
    for r in res:
        r["drive_id"] = drive_of.get(r["path"])
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in res if "error" not in r]
    print(f"{len(ok)} sessions ({len(res) - len(ok)} errors), chain={a.chain}, onnx={os.path.basename(a.onnx)}, "
          f"source_pre_gain={a.source_pre_gain}")
    for lab in ("fault", "healthy", "ambient"):
        rr = [r for r in ok if r["label"] == lab]
        if not rr:
            continue
        c = {v: sum(r["verdict"] == v for r in rr) for v in ("fault", "normal", "ambient")}
        print(f"  {lab:8s} n={len(rr):4d}  -> fault {c['fault']/len(rr):6.1%}  normal {c['normal']/len(rr):6.1%}  ambient {c['ambient']/len(rr):6.1%}")
    print_per_drive(ok)


def load_drive_map(path):
    """recording_drive_map.csv: plik (class/filename relative to dataset_categorized) -> drive_id."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {os.path.normpath(r["plik"]): r["drive_id"].strip()
                for r in csv.DictReader(f) if r.get("plik") and (r.get("drive_id") or "").strip()}


def lookup_drive(path, dmap):
    """drive_id for a recording path by matching its trailing class/filename (or filename) against the map."""
    if not dmap:
        return None
    parts = os.path.normpath(path).split(os.sep)
    for k in (os.path.join(*parts[-2:]) if len(parts) >= 2 else None, parts[-1]):
        if k and k in dmap:
            return dmap[k]
    base = parts[-1]
    hits = {d for key, d in dmap.items() if os.path.basename(key) == base}
    return hits.pop() if len(hits) == 1 else None


def print_per_drive(ok):
    """Equal weight per physical drive (CV protocol, AGENTS.md section 5); sessions without a drive id
    (demo clips, ambient) count as their own drive keyed by path."""
    known = sum(1 for r in ok if r.get("drive_id"))
    print(f"per-drive (equal weight per drive; drive id known for {known}/{len(ok)} sessions, others keyed by file):")
    for lab in ("fault", "healthy", "ambient"):
        by = {}
        for r in ok:
            if r["label"] == lab:
                by.setdefault(r.get("drive_id") or "file:" + r["path"], []).append(r["verdict"])
        if not by:
            continue
        frac = {v: float(np.mean([np.mean([x == v for x in vs]) for vs in by.values()])) for v in ("fault", "normal", "ambient")}
        print(f"  {lab:8s} drives={len(by):4d}  -> fault {frac['fault']:6.1%}  normal {frac['normal']:6.1%}  ambient {frac['ambient']:6.1%}")


if __name__ == "__main__":
    main()
