#!/usr/bin/env python3
"""Rysuje docx/diagrams/fig6_evaluation_metrics.png z raportu walidacji krzyżowej po dyskach.

Wejście: cv_runs/cv_report_dsp_v2.json (domyślnie; strażnik DSP po poprawkach M7/M8/M10/L1-L3).
Dwa panele (forest plot): czułość i FPR na poziomie sesji, 95% CI bootstrap po dyskach,
dla wariantów A/B/C w trybach CNN-only i CNN + strażnik DSP. Linie kryteriów akceptacji.

    python scripts/plot_cv_metrics.py [--report cv_runs/cv_report_dsp_v2.json] [--out docx/diagrams/fig6_evaluation_metrics.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [
    ("A", "A: przepis v5"),
    ("B", "B: komitet 3 seedów"),
    ("C", "C: skład normal 80/10/10"),
]
MODES = [("cnn", "CNN", "#257de0"), ("cnn+dsp", "CNN + strażnik DSP", "#f47230")]
TEXT = "#1f1f1f"
TEXT2 = "#5c5c5c"
GRID = "#e3e3e3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ROOT / "cv_runs" / "cv_report_dsp_v2.json"))
    ap.add_argument("--out", default=str(ROOT / "docx" / "diagrams" / "fig6_evaluation_metrics.png"))
    args = ap.parse_args()

    rep = json.loads(Path(args.report).read_text())
    comb = rep["combined"]
    target_fpr = 0.05
    target_sens = 0.85

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panels = [
        (axes[0], "sensitivity", "Czułość wykrycia awarii (sesja 9 s)", target_sens, "cel ≥ 85%", (0, 100)),
        (axes[1], "fpr", "FPR na sprawnych dyskach (sesja 9 s)", target_fpr, "cel ≤ 5%", (0, 20)),
    ]
    ylabels = []
    for vi, (v, vlabel) in enumerate(VARIANTS):
        n_rep = comb[v]["cnn"]["repeats"]
        ylabels.append(f"{vlabel}\n({n_rep} powt.)")

    for ax, key, title, target, tlabel, xlim in panels:
        for vi, (v, _) in enumerate(VARIANTS):
            for mi, (mode, mlabel, color) in enumerate(MODES):
                m = comb[v][mode]
                y = vi + (mi - 0.5) * 0.32
                val = 100 * m[key]
                lo, hi = (100 * x for x in m[f"{key}_ci95"])
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter([val], [y], s=64, color=color, edgecolors="white", linewidths=2, zorder=3,
                           label=mlabel if vi == 0 else None)
                ax.text(hi + xlim[1] * 0.015, y, f"{val:.1f}%", va="center", fontsize=8.5, color=TEXT2)
        ax.axvline(100 * target, color=TEXT, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(100 * target, -0.62, f" {tlabel}", fontsize=9, color=TEXT, va="bottom")
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=11, color=TEXT, loc="left", pad=22)
        ax.set_xlabel("% dysków (95% CI, bootstrap po dyskach)", fontsize=9, color=TEXT2)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=9, length=0)

    axes[0].set_yticks(range(len(VARIANTS)))
    axes[0].set_yticklabels(ylabels, fontsize=9, color=TEXT)
    axes[0].set_ylim(len(VARIANTS) - 0.4, -0.6)
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)

    n_norm = comb["A"]["cnn"]["normal_drives"]
    n_fault = comb["A"]["cnn"]["fault_drives"]
    fig.suptitle(
        f"Walidacja krzyżowa po fizycznych dyskach (5 foldów, {n_norm} sprawnych / {n_fault} uszkodzonych dysków): "
        "żaden wariant nie spełnia kryteriów",
        fontsize=11.5, color=TEXT, x=0.01, ha="left",
    )
    fig.text(0.01, 0.01,
             f"Źródło: {Path(args.report).relative_to(ROOT) if Path(args.report).is_absolute() else args.report}. "
             "B ma 1 powtórzenie i dzieli seed 777 z A. Bias klasy normal dobierany cross-fit (cel FPR 5%).",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Zapisano {out}")


if __name__ == "__main__":
    main()
