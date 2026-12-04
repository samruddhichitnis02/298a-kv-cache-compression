"""Figure for review point 1: score against measured cache size at three budgets.

    python results/comparison/hybrid_figure.py

Reads the KVzip and RestoreKV runs at 5%, 10% and 20% in results/hybrid/longbench (the same 400 records
in every run) and writes report/figures/hybrid_score_vs_memory.png. Needs matplotlib.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
HYBRID = REPO / "results/hybrid/longbench"
MODEL = "Llama-3.1-8B-Instruct_"
BUDGETS = ("0.05", "0.1", "0.2")
METHODS = [("restorekv", "RestoreKV", "#257de0"), ("kvzip", "KVzip", "#f47230")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    return [r for r in map(json.loads, open(path)) if "record_id" in r]


def macro(rows):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(r["score"])
    return 100 * sum(sum(v) / len(v) for v in tasks.values()) / len(tasks)


def share(rows):
    return 100 * sum(r["document_cache_share_measured"] for r in rows) / len(rows)


def main():
    hybrid_ids = {r["record_id"] for r in load(HYBRID / f"{MODEL}none_0.0_pack4.jsonl")}
    full = macro([r for r in load(REPO / "results/longbench" / f"{MODEL}none_0.0.jsonl") if r["record_id"] in hybrid_ids])

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    ax.axhline(full, color=MUTED, linewidth=1, linestyle=(0, (1, 2)), zorder=1)
    ax.text(3.6, full + 0.4, f"Uncompressed {full:.2f}", color=MUTED, fontsize=8.5, ha="left", va="bottom")
    for key, name, color in METHODS:
        for bits, style, label in ((4, "-", "evict + 4-bit"), (16, (0, (4, 2)), "eviction only")):
            runs = [load(HYBRID / f"{MODEL}{key}_budget{b}_pack{bits}.jsonl") for b in BUDGETS]
            x, y = [share(r) for r in runs], [macro(r) for r in runs]
            ax.plot(x, y, color=color, linewidth=2, linestyle=style, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"{name}, {label}", zorder=3)
            if bits == 16:      # the 5% point is the one the text is about
                ax.annotate(f"{y[0]:.1f}", (x[0], y[0]), textcoords="offset points", xytext=(8, -3),
                            fontsize=8.5, color=INK, va="center")
            else:
                ax.annotate(f"{y[0]:.1f}", (x[0], y[0]), textcoords="offset points",
                            xytext=(8, 7 if key == "restorekv" else -9), fontsize=8.5, color=INK, va="center")
    ax.set_xticks([5, 10, 20])
    ax.set_xticklabels(["5%", "10%", "20%"])
    ax.set_xlim(3.5, 21)
    ax.set_ylim(25, 53)
    ax.set_xlabel("Measured document cache, share of the full cache", color=MUTED, fontsize=9)
    ax.set_ylabel("LongBench score (16 tasks, 400 records)", color=MUTED, fontsize=9)
    ax.set_title("At the same bytes, 4-bit hybrids hold up where eviction alone collapses",
                 loc="left", fontsize=10.5, color=INK, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK, handlelength=3.2)
    fig.tight_layout()
    out = REPO / "report/figures/hybrid_score_vs_memory.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
