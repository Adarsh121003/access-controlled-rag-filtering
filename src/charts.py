"""Charts from results/summary.csv: answer-in-context vs visibility, and latency vs quality."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed categorical order (validated palette, light mode).
SERIES = [
    ("C", "Pre-filter (exact) = in-graph filter", "#257de0"),
    ("A", "Post-filter, top-5", "#f47230"),
    ("B100", "Post-filter, over-fetch 100", "#00b894"),
    ("B500", "Post-filter, over-fetch 500", "#f2a600"),
]
LEVELS = [0.5, 0.1, 0.01]
LEVEL_LABELS = ["50%", "10%", "1%"]


def load() -> dict:
    out = {}
    with (RESULTS / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r["set"] == "main":
                out[(r["acl"], float(r["selectivity"]), r["method"])] = r
    return out


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=11)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def aic_panel(ax, data: dict, acl: str, title: str, label_ends: bool = True) -> None:
    x = list(range(len(LEVELS)))
    ends = []
    for method, name, color in SERIES:
        y = [float(data[(acl, s, method)]["answer_in_context"]) * 100 for s in LEVELS]
        ax.plot(x, y, color=color, linewidth=2.5, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=name, zorder=3)
        ends.append([y[-1], method, color])
    if label_ends:
        # Direct labels at the 1% end; nudge them apart so they never overlap.
        ends.sort()
        placed = []
        for y, method, _ in ends:
            pos = max(y, placed[-1] + 4.5) if placed else y
            placed.append(pos)
            ax.annotate(f"{y:.1f}%", (x[-1], pos), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=11, color=TEXT, annotation_clip=False)
    ax.set_xticks(x, LEVEL_LABELS)
    ax.set_xlim(-0.2, len(LEVELS) - 0.4)
    ax.set_ylim(40, 90)
    ax.set_yticks(range(40, 91, 10), [f"{v}%" for v in range(40, 91, 10)])
    ax.set_xlabel("Share of chunks the user may see", color=TEXT_2, fontsize=11)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13, fontweight="bold")
    style(ax)


def chart_answer_in_context(data: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    aic_panel(axes[0], data, "scattered", "Permissions scattered across chunks")
    aic_panel(axes[1], data, "clustered", "Permissions follow whole articles")
    axes[0].set_ylabel("Answer in the top-5 context", color=TEXT_2, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11,
               labelcolor=TEXT, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Post-filtering stays flat while exact filtering finds more answers as users see less",
                 x=0.06, ha="left", color=TEXT, fontsize=15, fontweight="bold")
    fig.text(0.06, 0.875, "SQuAD v1.1, 28,227 chunks, 300 questions per point, nomic-embed-text, HNSW ef=100. "
             "In-graph filter matches exact pre-filter on every question.",
             color=TEXT_2, fontsize=10.5)
    fig.tight_layout(rect=(0.04, 0.07, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def latency_panel(ax, data: dict, acl: str, sel: float) -> None:
    names = {"A": "Post-filter top-5", "B20": "Over-fetch 20", "B100": "Over-fetch 100",
             "B500": "Over-fetch 500", "C": "Pre-filter exact", "D": "In-graph filter (hnswlib)",
             "E": "One index per group"}
    offsets = {"A": (12, 0), "B20": (12, 0), "B100": (12, 0), "B500": (12, -6),
               "C": (12, 14), "D": (-14, 18), "E": (12, -18)}
    for m, name in names.items():
        r = data[(acl, sel, m)]
        x, y = float(r["latency_p50_ms"]), float(r["answer_in_context"]) * 100
        ax.scatter([x], [y], s=90, color="#257de0", edgecolor="white", linewidth=2, zorder=3)
        dx, dy = offsets[m]
        ax.annotate(f"{name}\n{x:.2f} ms, {y:.0f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=10.5, color=TEXT, ha="right" if dx < 0 else "left", va="center", linespacing=1.3)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 40)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
    ax.set_ylim(40, 95)
    ax.set_yticks(range(40, 91, 10), [f"{v}%" for v in range(40, 91, 10)])
    ax.set_xlabel("Median search latency per query, ms (log scale, 1 CPU thread)", color=TEXT_2, fontsize=11)
    ax.set_ylabel("Answer in the top-5 context", color=TEXT_2, fontsize=11)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=1)


def chart_latency(data: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    latency_panel(ax, data, "scattered", 0.01)
    fig.suptitle("When a user may see 1% of chunks: quality vs search time",
                 x=0.07, ha="left", color=TEXT, fontsize=15, fontweight="bold")
    fig.text(0.07, 0.875, "Scattered permissions, 300 questions. Up and left is better. "
             "Laptop CPU (i7-1185G7), search call only.", color=TEXT_2, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    data = load()
    chart_answer_in_context(data, RESULTS / "answer_in_context.png")
    chart_latency(data, RESULTS / "latency_vs_quality.png")
    print("wrote results/answer_in_context.png, results/latency_vs_quality.png")


if __name__ == "__main__":
    main()
