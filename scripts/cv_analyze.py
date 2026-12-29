#!/usr/bin/env python3
"""
cv_analyze.py — ocena walidacji krzyżowej po dyskach (scripts/cross_validate.py), kryteria akceptacji v6.

Dla każdego wariantu (A/B/C) i foldu k:
  1. normal_logit_bias dobierany CROSS-FIT: na logitach sesji z pozostałych 4 foldów (te dyski nie są dyskami
     testowymi foldu k), na poziomie sesji i z równą wagą dysków. Wybierany jest najmniejszy bias, przy którym
     FPR zdrowych dysków <= --target-fpr. Wymaga >= --min-normal-drives zdrowych dysków w puli (audyt H1).
  2. Ocena dysków testowych foldu k z tym biasem. Komitet (B): średnia prawdopodobieństw modeli, bias dodawany do
     logitu 'normal' każdego modelu.
Reguła sesji jak w aplikacji i scripts/evaluate_acceptance.py: okno awaryjne przy P(fault) >= 0.70, sesja
„awaria” przy >= 2 oknach wśród okien ocenionych przed wczesnym zatrzymaniem (ml/app_parity.session_verdict; brak
reguły 1 z 1 — sesja 1-oknowa nigdy nie jest awarią), okna z RMS < 0.002 mają P(fault) = 0.
Metryki: FPR i czułość z równą wagą dysków, 95% CI z bootstrapu po dyskach (179 dysków, każdy oceniany raz).

Ablacja --with-dsp: przed regułą sesji prawdopodobieństwa przechodzą przez DSPAdversarialGuard (ml/), tak jak
w MainViewModel.java (strażnik dla każdego okna). Python nie odwzorowuje 1:1 wejść Javy (audyt H3), więc to
przybliżenie.

Raport (nie test): kod wyjścia 0. Wynik: cv_runs/cv_report.json + tabela na stdout.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ml"), str(PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.app_parity import session_verdict  # noqa: E402

RUNS = PROJECT_ROOT / "cv_runs"
CLASSES = ["beeping", "clicking", "normal", "scratching"]
NORMAL = CLASSES.index("normal")
FAULT_THRESHOLD = 0.70
EXPECTED_SEEDS = {"A": (777,), "B": (777, 42, 123), "C": (777,)}  # = cross_validate.VARIANTS (test pilnuje zgodności)
# Jedna siatka biasu dla CNN i ablacji DSP (ta sama rozdzielczość); bias < 0 dopuszczalny.
BIAS_STEP = 0.05
BIAS_MIN, BIAS_MAX = -2.0, 8.0
BIAS_GRID = np.round(np.arange(BIAS_MIN, BIAS_MAX + 1e-9, BIAS_STEP), 4)


def load_run(csv_path: Path):
    """Zwraca (meta: lista krotek okien, logits: ndarray [n, 4])."""
    meta, logits = [], []
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["n_windows"]) == 1 and int(r["session"]) > 0:
                continue  # stare logity: 1-oknowy ogon, którego cross_validate.session_windows już nie tworzy
            meta.append((r["file"], r["class"], r["drive"], int(r["session"]), int(r["window"]),
                         int(r["n_windows"]), int(r["gated"])))
            logits.append([float(r[f"logit_{c}"]) for c in CLASSES])
    return meta, np.asarray(logits, dtype=np.float64)


def probs_with_bias(logit_list, bias: float) -> np.ndarray:
    out = 0.0
    for lg in logit_list:
        z = lg.copy()
        z[:, NORMAL] += bias
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out = out + e / e.sum(axis=1, keepdims=True)
    return out / len(logit_list)


def drive_scores(meta, p_fault, has_rotation=None, stop_conf=None):
    """Wynik dysku = odsetek sesji oznaczonych jako awaria. Zwraca {(is_fault, drive, class): score}."""
    sess = defaultdict(list)
    rot = has_rotation if has_rotation is not None else [False] * len(meta)
    conf = stop_conf if stop_conf is not None else [1.0 - pf for pf in p_fault]
    for (f, cls, drive, s, w, n, g), pf, r, c in zip(meta, p_fault, rot, conf):
        sess[(f, cls, drive, s, n)].append((w, 0.0 if g else float(pf), bool(r), float(c), bool(g)))  # okno wyciszone = nie-awaria
    per_drive = defaultdict(list)
    for (f, cls, drive, s, n), wins in sess.items():
        if len(wins) == 1 and s > 0:
            continue  # 1-oknowy ogon nagrania (jak cross_validate.session_windows); działa też na starych logitach
        wins.sort()  # kolejność okien ma znaczenie dla wczesnego zatrzymania
        per_drive[(cls != "normal", drive)].append(session_verdict(
            [x[1] for x in wins], threshold=FAULT_THRESHOLD, has_rotation=[x[2] for x in wins],
            normal_conf=[x[3] for x in wins], silence=[x[4] for x in wins]))
    return {k: float(np.mean(v)) for k, v in per_drive.items()}


def fpr_sens(scores):
    n = [v for (f, _), v in scores.items() if not f]
    a = [v for (f, _), v in scores.items() if f]
    return (float(np.mean(n)) if n else float("nan")), (float(np.mean(a)) if a else float("nan")), len(n), len(a)


def select_bias(grid, curves, pool, target_fpr, min_normal_drives):
    """Najmniejszy bias z FPR(puli) <= target_fpr. Zwraca (indeks, met). Gdy żaden bias nie spełnia celu:
    indeks o najniższym FPR (przy remisie najmniejszy bias) i met=False — wywołujący musi to zapisać."""
    best_bi, best_fpr = None, float("inf")
    for bi in range(len(grid)):
        merged = {}
        for k in pool:
            merged.update(curves[k][bi])
        fpr, _, n_norm, _ = fpr_sens(merged)
        if n_norm < min_normal_drives:
            raise SystemExit(f"Za mało zdrowych dysków w puli kalibracyjnej: {n_norm}")
        if fpr <= target_fpr:
            return bi, True
        if fpr < best_fpr:
            best_bi, best_fpr = bi, fpr
    return (best_bi if best_bi is not None else len(grid) - 1), False


def bootstrap(values, n_boot, rng):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [float("nan")] * 3
    boots = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return [float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _file_evidence(file_rel: str):
    """{(sesja, okno): (cechy strażnika, has_rotation)} nagrania; funkcja modułu, żeby działała w puli procesów."""
    import librosa
    from cross_validate import session_windows
    from dsp_adversarial_guard import DSPAdversarialGuard
    from hdd_audio_encoder import TARGET_SR, encode_audio_chunk
    from rpm_harmonics_analyzer import analyze_frequency_peaks
    guard = DSPAdversarialGuard()  # cechy nie zależą od wyłączonych reguł
    y, _ = librosa.load(str(PROJECT_ROOT / "dataset_categorized" / file_rel), sr=TARGET_SR, mono=True)
    items = {}
    for s, wins in enumerate(session_windows(y)):
        for w_idx, w in enumerate(wins):
            rpm = analyze_frequency_peaks(w)
            ev = guard.compute_evidence(encode_audio_chunk(w, tensor_format="pytorch"), waveform=w, rpm_result=rpm)
            items[(s, w_idx)] = (ev, bool(rpm.get("has_rotation")))
    return items


class DspCache:
    """Cechy strażnika DSP per okno liczone raz; decyzja (tania) osobno dla każdego biasu i zestawu reguł."""

    def __init__(self, veto_clicking_without_impulse: bool = True, disabled_rules=()):
        from dsp_adversarial_guard import DSPAdversarialGuard
        self.guard = DSPAdversarialGuard(veto_clicking_without_impulse=veto_clicking_without_impulse,
                                         disabled_rules=disabled_rules)
        self.mem = {}

    def preload(self, files, workers: int = 1):
        todo = sorted(set(files) - set(self.mem))
        if workers <= 1 or len(todo) < 2:
            for f in todo:
                self.windows(f)
            return
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            self.mem.update(zip(todo, pool.map(_file_evidence, todo, chunksize=1)))

    def windows(self, file_rel: str):
        if file_rel not in self.mem:
            self.mem[file_rel] = _file_evidence(file_rel)
        return self.mem[file_rel]

    def has_rotation(self, m) -> bool:
        return self.windows(m[0])[(m[3], m[4])][1]

    def apply(self, meta, probs):
        out = probs.copy()
        for i, (f, cls, drive, s, w, n, g) in enumerate(meta):
            out[i] = self.guard.sanitize_with_evidence(probs[i], self.windows(f)[(s, w)][0])[0]
        return out


_FORK_CTX = None


def _fork_fold_scores(job):
    fold, bias = job
    return _FORK_CTX[0](fold, bias, True)


def test_scores_for_variant(vdir: Path, args, dsp: DspCache | None):
    """Dla każdego trybu (cnn, cnn+dsp): oceny dysków testowych z biasem cross-fit, bias per fold,
    bias dopasowany na całej puli OOF (kandydat dla modelu produkcyjnego) i klasy dysków."""
    folds = sorted(p.name for p in vdir.glob("fold_*"))
    if len(folds) < 2:
        raise SystemExit(f"Za mało foldów w {vdir}")
    data = {}
    for fold in folds:
        runs = sorted((vdir / fold).glob("seed_*/session_logits.csv"))
        if not runs:
            raise SystemExit(f"Brak logitów: {vdir / fold}")
        loaded = [load_run(r) for r in runs]
        meta = loaded[0][0]
        for m, _ in loaded[1:]:
            assert m == meta, "Różne okna między seedami tego samego foldu"
        data[fold] = (meta, [lg for _, lg in loaded])

    drive_classes = defaultdict(set)
    for meta, _ in data.values():
        for (_, cls, drive, *_rest) in meta:
            drive_classes[drive].add(cls)

    def fold_scores(fold, bias, with_dsp):
        meta, lgs = data[fold]
        p = probs_with_bias(lgs, bias)
        rot = conf = None
        if with_dsp:
            raw_normal = p[:, NORMAL]
            p = dsp.apply(meta, p)
            conf = np.minimum(raw_normal, p[:, NORMAL])
            rot = [dsp.has_rotation(m) for m in meta]
        return drive_scores(meta, 1.0 - p[:, NORMAL], rot, conf)

    def first_ok(grid, curves, pool):
        return select_bias(grid, curves, pool, args.target_fpr, args.min_normal_drives)

    out = {}
    for with_dsp in [False] + ([True] if dsp is not None else []):
        # Ta sama siatka co CNN (różna rozdzielczość zmieniała wynik o rząd efektu DSP). Cechy strażnika liczone są
        # raz na okno, a pary (fold, bias) idą równolegle (fork dziedziczy pamięć podręczną).
        grid = BIAS_GRID
        if with_dsp:
            dsp.preload({m[0] for fold in folds for m in data[fold][0]}, args.workers)
            global _FORK_CTX
            _FORK_CTX = (fold_scores,)
            import multiprocessing as mp
            jobs = [(fold, float(b)) for fold in folds for b in grid]
            with mp.get_context("fork").Pool(args.workers) as pool:
                flat = pool.map(_fork_fold_scores, jobs, chunksize=1)
            curves = {fold: [] for fold in folds}
            for (fold, _), sc in zip(jobs, flat):
                curves[fold].append(sc)
        else:
            curves = {fold: [fold_scores(fold, b, False) for b in grid] for fold in folds}
        scores, biases, unmet = {}, {}, []
        mode = "cnn+dsp" if with_dsp else "cnn"
        for fold in folds:
            bi, met = first_ok(grid, curves, [k for k in folds if k != fold])
            biases[fold] = float(grid[bi])
            if not met:
                unmet.append(fold)
            scores.update(curves[fold][bi])
        pbi, pooled_met = first_ok(grid, curves, folds)
        pooled_bias = float(grid[pbi])
        if not pooled_met:
            unmet.append("pooled_oof")
        if unmet:
            print(f"UWAGA {vdir.name} {mode}: cel FPR {args.target_fpr} nieosiągalny na siatce "
                  f"[{BIAS_MIN}, {BIAS_MAX}] dla {unmet}; użyto biasu o najniższym FPR", file=sys.stderr)
        out[mode] = (scores, biases, pooled_bias, unmet)
    return out, drive_classes


def summarize(scores, drive_classes, args, extra=None):
    rng = np.random.default_rng(args.seed)
    normal_vals = [v for (f, _), v in scores.items() if not f]
    fault_vals = [v for (f, _), v in scores.items() if f]
    fpr = bootstrap(normal_vals, args.bootstrap, rng)
    sens = bootstrap(fault_vals, args.bootstrap, rng)
    per_class = {}
    for c in CLASSES:
        if c == "normal":
            continue
        vals = [v for (f, d), v in scores.items() if f and c in drive_classes.get(d, ())]
        if vals:
            per_class[c] = float(np.mean(vals))
    r = {"normal_drives": len(normal_vals), "fault_drives": len(fault_vals),
         "fpr": fpr[0], "fpr_ci95": fpr[1:], "sensitivity": sens[0], "sensitivity_ci95": sens[1:],
         "sensitivity_per_class": per_class,
         "criteria": {"fpr_point_ok": fpr[0] <= 0.05, "fpr_ci_upper_ok": fpr[2] <= 0.05,
                      "sensitivity_point_ok": sens[0] >= 0.85, "sensitivity_ci_lower_ok": sens[1] >= 0.85}}
    r.update(extra or {})
    return r


def paired_diff(sa, sb, args):
    """Różnica B − A na wspólnych dyskach, bootstrap par po dyskach: (FPR, czułość) z 95% CI."""
    rng = np.random.default_rng(args.seed + 1)
    res = {}
    for name, is_fault in (("fpr", False), ("sensitivity", True)):
        keys = sorted(k for k in sa if k[0] == is_fault and k in sb)
        d = np.array([sb[k] - sa[k] for k in keys])
        res[name] = bootstrap(d, args.bootstrap, rng) if len(d) else [float("nan")] * 3
    return res


def paired_diff_by_repeat(per_rep_a, per_rep_b, args):
    """B − A parowane w obrębie tego samego powtórzenia (B rep_k vs A rep_k, tylko wspólne powtórzenia).
    Różnica dysku = średnia (B_k − A_k) po wspólnych powtórzeniach; bootstrap par po dyskach."""
    common = sorted(set(per_rep_a) & set(per_rep_b))
    res = {"n_pairs": len(common), "repeats": common, "per_repeat": {}}
    if not common:
        res.update({"fpr": [float("nan")] * 3, "sensitivity": [float("nan")] * 3})
        return res
    deltas = defaultdict(list)
    for r in common:
        sa, sb = per_rep_a[r], per_rep_b[r]
        res["per_repeat"][str(r)] = paired_diff(sa, sb, args)
        for k in sa:
            if k in sb:
                deltas[k].append(sb[k] - sa[k])
    rng = np.random.default_rng(args.seed + 1)
    for name, is_fault in (("fpr", False), ("sensitivity", True)):
        d = [float(np.mean(v)) for k, v in sorted(deltas.items()) if k[0] == is_fault]
        res[name] = bootstrap(d, args.bootstrap, rng) if d else [float("nan")] * 3
    return res


def fmt(r):
    return (f"FPR {r['fpr']*100:5.1f}% (CI {r['fpr_ci95'][0]*100:4.1f}–{r['fpr_ci95'][1]*100:4.1f}) | "
            f"czułość {r['sensitivity']*100:5.1f}% (CI {r['sensitivity_ci95'][0]*100:4.1f}–{r['sensitivity_ci95'][1]*100:4.1f}) | "
            f"dyski {r['normal_drives']}/{r['fault_drives']} | per klasa "
            + ", ".join(f"{k} {x*100:.0f}%" for k, x in r["sensitivity_per_class"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="A,B,C")
    ap.add_argument("--repeats", default="0", help="Powtórzenia CV, np. 0,1,2 (0 = cv_runs/, r = cv_runs/rep{r}/)")
    ap.add_argument("--target-fpr", type=float, default=0.05)
    ap.add_argument("--min-normal-drives", type=int, default=15)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-dsp", action="store_true")
    ap.add_argument("--no-impulse-veto-off", action="store_true",
                    help="Ablacja: strażnik bez weta clicking 'brak impulsu' (domyślnie weto włączone, jak w aplikacji)")
    ap.add_argument("--disable-rule", action="append", default=[],
                    help="Ablacja leave-one-out: wyłącz regułę strażnika (no_impulse, fan, city, windage, coil_whine, "
                         "rotation_beep); można powtarzać")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-folds", type=int, default=5)
    ap.add_argument("--allow-stale", action="store_true", help="Nie sprawdzaj zgodności przebiegów z manifestem foldów")
    ap.add_argument("--out", default=None, help="Domyślnie cv_runs/cv_report_<warianty>_rep<powtórzenia>[_dsp].json")
    ap.add_argument("--summary", default=None, help="Domyślnie cv_runs/SUMMARY_<jak wyżej>.md")
    args = ap.parse_args()
    # Nazwa z parametrów: częściowa analiza nie nadpisuje pełnego SUMMARY.md / cv_report.json.
    tag = f"{args.variants}_rep{args.repeats}".replace(",", "").replace(" ", "") + ("_dsp" if args.with_dsp else "")
    args.out = args.out or str(RUNS / f"cv_report_{tag}.json")
    args.summary = args.summary or str(RUNS / f"SUMMARY_{tag}.md")

    dsp = (DspCache(veto_clicking_without_impulse=not args.no_impulse_veto_off, disabled_rules=args.disable_rule)
           if args.with_dsp else None)
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    repeats = [int(x) for x in args.repeats.split(",") if x.strip()]
    report = {"target_fpr": args.target_fpr, "fault_threshold": FAULT_THRESHOLD, "per_repeat": {}, "combined": {},
              "paired_vs_A": {}, "disabled_rules": sorted(set(args.disable_rule) | ({"no_impulse"} if args.no_impulse_veto_off else set())),
              "drive_scores": {}}  # {variant: {mode: {repeat: [[is_fault, drive, score], ...]}}} do porównań parowanych
    lines = [f"# Walidacja krzyżowa po dyskach — podsumowanie", "",
             f"Cel FPR przy doborze biasu (cross-fit): {args.target_fpr:.0%}. Kryteria: FPR ≤ 5%, czułość ≥ 85% "
             f"(sesja 9 s, ≥2 okna z P(fault) ≥ 0.70, równa waga dysków, 95% CI bootstrap po dyskach).", ""]
    all_scores = defaultdict(lambda: defaultdict(list))  # (variant, mode) -> drive key -> [score per repeat]
    rep_scores = defaultdict(dict)  # (variant, mode) -> repeat -> {drive key: score}
    drive_classes = defaultdict(set)
    for r in repeats:
        root = RUNS if r == 0 else RUNS / f"rep{r}"
        for v in variants:
            vdir = root / f"variant_{v}"
            fold_dirs = sorted(vdir.glob("fold_*")) if vdir.exists() else []
            if len(fold_dirs) < args.min_folds or any(not list(fd.glob("seed_*/session_logits.csv")) for fd in fold_dirs):
                if vdir.exists():
                    lines.append(f"- powt. {r}, {v}: niekompletny ({len(fold_dirs)} foldów), pominięty")
                continue
            missing = [f"{fd.name}/seed_{s}" for fd in fold_dirs for s in EXPECTED_SEEDS.get(v, ())
                       if not (fd / f"seed_{s}" / "session_logits.csv").exists()]
            if missing:
                lines.append(f"- powt. {r}, {v}: UWAGA niekompletny komitet (brak {missing}), pominięty")
                continue
            if not args.allow_stale:
                from cross_validate import assert_run_matches_fold
                for csv_path in vdir.glob("fold_*/seed_*/session_logits.csv"):
                    assert_run_matches_fold(csv_path.parent, root / "folds" / csv_path.parent.parent.name)
            modes, dc = test_scores_for_variant(vdir, args, dsp)
            for d, cs in dc.items():
                drive_classes[d] |= cs
            for mode, (scores, biases, pooled_bias, unmet) in modes.items():
                res = summarize(scores, dc, args, {"bias_per_fold": biases, "bias_pooled_oof": pooled_bias,
                                                   "bias_target_unmet": unmet})
                report["per_repeat"].setdefault(str(r), {}).setdefault(v, {})[mode] = res
                rep_scores[(v, mode)][r] = scores
                report["drive_scores"].setdefault(v, {}).setdefault(mode, {})[str(r)] = [
                    [bool(k[0]), k[1], float(val)] for k, val in sorted(scores.items())]
                for k, val in scores.items():
                    all_scores[(v, mode)][k].append(val)
                warn = f" | UWAGA: cel FPR nieosiągnięty dla {unmet}" if unmet else ""
                lines.append(f"- powt. {r}, {v} {mode}: {fmt(res)} | bias cross-fit {sorted(set(biases.values()))}, "
                             f"bias całej puli {pooled_bias}{warn}")
    lines += ["", "## Łącznie (średnia ocena dysku z powtórzeń)", ""]
    combined = {}
    for (v, mode), per_drive in sorted(all_scores.items()):
        sc = {k: float(np.mean(vals)) for k, vals in per_drive.items()}
        combined[(v, mode)] = sc
        n_rep = max(len(x) for x in per_drive.values())
        res = summarize(sc, drive_classes, args, {"repeats": n_rep})
        report["combined"].setdefault(v, {})[mode] = res
        ok = all(res["criteria"].values())
        lines.append(f"- **{v} {mode}** ({n_rep} powt.): {fmt(res)} | kryteria z CI: {'TAK' if ok else 'NIE'}")
    lines += ["", "## Różnica względem A (ten sam dysk i to samo powtórzenie, bootstrap par)", ""]
    for (v, mode) in sorted(combined):
        if v == "A" or ("A", mode) not in combined:
            continue
        d = paired_diff_by_repeat(rep_scores[("A", mode)], rep_scores[(v, mode)], args)
        report["paired_vs_A"].setdefault(v, {})[mode] = d
        if not d["n_pairs"]:
            lines.append(f"- {v} − A ({mode}): brak wspólnych powtórzeń, pominięto")
            continue
        lines.append(f"- {v} − A ({mode}, par powtórzeń: {d['n_pairs']}, powt. {d['repeats']}): ΔFPR {d['fpr'][0]*100:+.1f} pp (CI {d['fpr'][1]*100:+.1f}…{d['fpr'][2]*100:+.1f}), "
                     f"Δczułość {d['sensitivity'][0]*100:+.1f} pp (CI {d['sensitivity'][1]*100:+.1f}…{d['sensitivity'][2]*100:+.1f})")
    for v in variants:
        if ("%s" % v, "cnn") in combined and (v, "cnn+dsp") in combined:
            d = paired_diff(combined[(v, "cnn")], combined[(v, "cnn+dsp")], args)
            report["paired_vs_A"].setdefault(f"{v}_dsp_vs_cnn", {})["cnn+dsp"] = d
            lines.append(f"- {v}: DSP − CNN-only: ΔFPR {d['fpr'][0]*100:+.1f} pp (CI {d['fpr'][1]*100:+.1f}…{d['fpr'][2]*100:+.1f}), "
                         f"Δczułość {d['sensitivity'][0]*100:+.1f} pp (CI {d['sensitivity'][1]*100:+.1f}…{d['sensitivity'][2]*100:+.1f})")
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(args.summary).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Raport: {args.out}\nPodsumowanie: {args.summary}")


if __name__ == "__main__":
    main()
