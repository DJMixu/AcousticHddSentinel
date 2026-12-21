#!/usr/bin/env python3
"""Porównanie parowane dwóch raportów cv_analyze.py (np. strażnik pełny vs bez jednej reguły).

Wymaga pola "drive_scores" (cv_analyze.py od 2026-12-21). Różnica = other − base na tych samych dyskach
i powtórzeniach, bootstrap par po dyskach (paired_diff_by_repeat z cv_analyze.py).

  python scripts/compare_guard_ablation.py base.json other.json [other2.json ...] [--mode cnn+dsp]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_analyze import paired_diff_by_repeat  # noqa: E402


def load_scores(path, variant, mode):
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    if "drive_scores" not in rep:
        raise ValueError(f"{path}: brak drive_scores (raport sprzed 2026-12-21)")
    by_rep = rep["drive_scores"].get(variant, {}).get(mode, {})
    return {int(r): {(bool(f), d): float(s) for f, d, s in rows} for r, rows in by_rep.items()}, rep


def compare(base_path, other_path, variant, mode, bootstrap=5000, seed=0):
    base, _ = load_scores(base_path, variant, mode)
    other, rep = load_scores(other_path, variant, mode)
    args = argparse.Namespace(bootstrap=bootstrap, seed=seed)
    res = paired_diff_by_repeat(base, other, args)
    res["disabled_rules"] = rep.get("disabled_rules", [])
    return res


def fmt(res):
    f, s = res["fpr"], res["sensitivity"]
    per = ", ".join(f"powt. {r}: {v['sensitivity'][0] * 100:+.1f}" for r, v in sorted(res["per_repeat"].items()))
    return (f"ΔFPR {f[0] * 100:+.1f} pp (CI {f[1] * 100:+.1f}…{f[2] * 100:+.1f}), "
            f"Δczułość {s[0] * 100:+.1f} pp (CI {s[1] * 100:+.1f}…{s[2] * 100:+.1f}); par: {res['n_pairs']} ({per})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--mode", default="cnn+dsp")
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()
    for other in args.others:
        for v in [x for x in args.variants.split(",") if x]:
            res = compare(args.base, other, v, args.mode, args.bootstrap)
            if res["n_pairs"] == 0:
                continue
            print(f"{Path(other).name} [{v}] bez {res['disabled_rules']}: {fmt(res)}")


if __name__ == "__main__":
    main()
