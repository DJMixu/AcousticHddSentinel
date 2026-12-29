#!/usr/bin/env python3
"""Ocena modelu na holdoucie z telefonu (data/holdout_phone/<klasa>/*.wav + *.json) dokładnie ścieżką aplikacji.

Dla każdego nagrania: surowe audio sesji (22 050 Hz, przed wzmocnieniem) i source_pre_gain_not_applied z metadanych →
prepareAudioChunk, bramka ciszy, RPM, model INT8, strażnik DSP, wczesne zatrzymanie i werdykt trójstanowy
(fault / normal / ambient) jak MainViewModel. Jednostką jest fizyczny dysk (równa waga), 95% CI z bootstrapu po dyskach.
Etykietą jest user_label (katalog), nigdy werdykt modelu zapisany w JSON.

Holdout nie może służyć do żadnej decyzji (bias, progi, wybór modelu): każde użycie do strojenia go zużywa.
Raport (nie test): kod 0 także przy niespełnionych kryteriach; 2 = brak danych, 1 = błędne pliki.

  python scripts/evaluate_phone_holdout.py [--model <onnx|pt>] [--out raport.json]
"""
import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import demo_session_eval as dse  # noqa: E402

CLASSES = ("beeping", "clicking", "normal", "scratching")
SESSION = dse.WIN + 4 * dse.HOP


def sessions_of(y: np.ndarray):
    """Kolejne sesje do 9 s; końcówka krótsza niż 2 okna jest pomijana, chyba że to całe nagranie."""
    out = []
    for a in range(0, max(1, len(y) - dse.WIN + 1), SESSION):
        seg = y[a:a + SESSION]
        if len(seg) >= dse.WIN + dse.HOP or (not out and len(seg) >= dse.WIN):
            out.append(seg)
    return out


def bootstrap(values, n_boot, seed):
    v = np.asarray(values, dtype=float)
    if not v.size:
        return None
    b = v[np.random.default_rng(seed).integers(0, v.size, (n_boot, v.size))].mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def evaluate(holdout: Path, predict, n_boot=5000, seed=0):
    import soundfile as sf
    from import_phone_sessions import normalize_drive_id, quality_notes
    guard = dse._FlagGuard()
    rows, errors = [], []
    for wav in sorted(holdout.glob("*/*.wav")):
        cls = wav.parent.name
        try:
            if cls not in CLASSES:
                raise ValueError(f"nieznana klasa katalogu {cls!r}")
            meta = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
            if meta.get("user_label") != cls:
                raise ValueError(f"user_label {meta.get('user_label')!r} niezgodny z katalogiem")
            drive = normalize_drive_id(meta.get("drive_id"))
            if not drive:
                raise ValueError("brak drive_id")
            gain = meta.get("source_pre_gain_not_applied")
            if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
                raise ValueError(f"brak poprawnego source_pre_gain_not_applied ({gain!r})")
            y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            if sr != dse.SR:
                raise ValueError(f"częstotliwość {sr} Hz zamiast {dse.SR}")
            segs = sessions_of(y.mean(axis=1))
            if not segs:
                raise ValueError("nagranie krótsze niż 3 s")
        except Exception as e:  # noqa: BLE001 - każdy zły plik ma trafić do raportu
            errors.append(f"{cls}/{wav.name}: {type(e).__name__}: {e}")
            continue
        for i, seg in enumerate(segs):
            verdict, wins, _ = dse.run_session(seg, float(gain), predict, guard)
            rows.append({"file": f"{cls}/{wav.name}", "session": i, "label": cls, "drive": drive, "verdict": verdict,
                         "windows": len(wins), "fault_windows": sum(bool(w["is_fault_window"]) for w in wins),
                         "silent_windows": sum(bool(w["silence_gate"]) for w in wins),
                         "raw_rms": [round(float(w["raw_rms"]), 6) for w in wins],
                         "audio_source": meta.get("audio_source"), "source_pre_gain": float(gain),
                         "mic_type": meta.get("mic_type"), "device": meta.get("device"), "quality": quality_notes(meta)})
    summary = {}
    for name, is_fault in (("healthy", False), ("fault", True)):
        sel = [r for r in rows if (r["label"] != "normal") == is_fault]
        by = defaultdict(list)
        for r in sel:
            by[r["drive"]].append(r["verdict"])
        summary[name] = {"drives": len(by), "sessions": len(sel), **{
            v: bootstrap([np.mean([x == v for x in vs]) for vs in by.values()], n_boot, seed)
            for v in ("fault", "normal", "ambient")}}
    gate = defaultdict(list)
    for r in rows:
        gate[f"{r['audio_source']} ×{r['source_pre_gain']:g}"] += r["raw_rms"]
    summary["raw_rms_by_source"] = {k: {"windows": len(v), "p10": float(np.percentile(v, 10)),
                                        "median": float(np.median(v)), "gated": float(np.mean(np.array(v) < 0.002))}
                                    for k, v in gate.items()}
    return {"summary": summary, "sessions": rows, "errors": errors}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", type=Path, default=ROOT / "data" / "holdout_phone")
    ap.add_argument("--model", default=str(ROOT / "android/app/src/main/assets/best_hdd_cnn_model_int8.onnx"))
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=None, help="Raport JSON")
    args = ap.parse_args(argv)
    if not any(args.holdout.glob("*/*.wav")):
        print(f"Brak nagrań w {args.holdout}: najpierw scripts/import_phone_sessions.py <zip>")
        return 2
    dse._init(str(args.model))
    rep = evaluate(args.holdout, dse._PRED, args.bootstrap)
    rep["model"] = {"path": Path(args.model).name, "sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest()}
    s = rep["summary"]

    def pct(t):
        return "brak danych" if t is None else f"{t[0]*100:5.1f}% (CI {t[1]*100:.1f}–{t[2]*100:.1f})"
    print(f"Model {rep['model']['path']} {rep['model']['sha256'][:12]}")
    for name, title in (("healthy", "Zdrowe"), ("fault", "Uszkodzone")):
        g = s[name]
        print(f"{title}: {g['drives']} dysków, {g['sessions']} sesji | awaria {pct(g['fault'])} | "
              f"sprawny {pct(g['normal'])} | brak pewnego wyniku {pct(g['ambient'])}")
    print("Kryteria: awaria u zdrowych (FPR) ≤ 5%, awaria u uszkodzonych (czułość) ≥ 85%")
    for k, g in s["raw_rms_by_source"].items():
        print(f"Poziom {k}: mediana rawRms {g['median']:.5f}, p10 {g['p10']:.5f}, okna pod bramką 0.002: {g['gated']:.0%}")
    n_q = sum(bool(r["quality"]) for r in rep["sessions"])
    if n_q:
        print(f"Sesje z ostrzeżeniem jakości (luka, przesterowanie): {n_q}")
    for e in rep["errors"]:
        print(f"[BŁĄD] {e}")
    if args.out:
        args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Raport: {args.out}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
