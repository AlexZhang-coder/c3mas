#!/usr/bin/env python3
"""Create the English C3-MAS responsibility-chain schematic (Figure 1)."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

COLORS = {
    "evidence": "#DDEAF2",
    "persona": "#DCE9DE",
    "strategy": "#F1E6D2",
    "risk": "#F1DEDA",
    "governance": "#E6E0EE",
    "ink": "#26343C",
    "muted": "#66757E",
    "det": "#3F6F8A",
    "llm": "#B8744E",
}


def box(ax, x, y, w, h, text, fill, kind="det", fontsize=7.2):
    edge = COLORS["det"] if kind == "det" else COLORS["llm"]
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.022",
        linewidth=1.05,
        edgecolor=edge,
        facecolor=fill,
        linestyle="-" if kind == "det" else "--",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25)
    return patch


def arrow(ax, start, end, color=None, connectionstyle="arc3,rad=0"):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.0,
        color=color or COLORS["muted"],
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(patch)


def main():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.06, top=0.91)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "C³-MAS separates evidence, representation, generation, review, and governance",
        y=0.965,
        fontsize=13,
        fontweight="bold",
        color=COLORS["ink"],
    )

    bands = [
        (0.80, "1  Evidence and preprocessing", COLORS["evidence"]),
        (0.63, "2  Persona cognition (CPAC)", COLORS["persona"]),
        (0.46, "3  Strategy generation and retrieval", COLORS["strategy"]),
        (0.27, "4  Cultural review and proxy risk (CRFE)", COLORS["risk"]),
        (0.08, "5  Validation and governance", COLORS["governance"]),
    ]
    for y, label, fill in bands:
        ax.add_patch(
            FancyBboxPatch(
                (0.015, y - 0.015),
                0.97,
                0.145,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor=fill,
                edgecolor="none",
                alpha=0.48,
            )
        )
        ax.text(0.028, y + 0.122, label, ha="left", va="center", fontsize=7.7, fontweight="bold", color=COLORS["ink"])

    # Layer 1
    box(ax, 0.05, 0.815, 0.18, 0.07, "Public X posts\nJSON / CSV", COLORS["evidence"], "det")
    box(ax, 0.31, 0.815, 0.25, 0.07, "Extraction, language checks,\nde-duplication, filtering, de-identification", COLORS["evidence"], "det", 6.7)
    box(ax, 0.66, 0.815, 0.22, 0.07, "Cleaned market records\n+ audit log", COLORS["evidence"], "det")
    arrow(ax, (0.23, 0.85), (0.31, 0.85))
    arrow(ax, (0.56, 0.85), (0.66, 0.85))

    # Layer 2
    box(ax, 0.05, 0.645, 0.18, 0.07, "Multilingual embeddings\n+ k-means (k = 4…12)", COLORS["persona"], "det")
    box(ax, 0.30, 0.645, 0.18, 0.07, "Evidence-linked\nlocal persona tags", COLORS["persona"], "llm")
    box(ax, 0.55, 0.645, 0.18, 0.07, "Label calibration\n(cosine ≥ 0.75)", COLORS["persona"], "det")
    box(ax, 0.80, 0.645, 0.15, 0.07, "8 shared dimensions\n+ local evidence", COLORS["persona"], "det", 6.8)
    arrow(ax, (0.23, 0.68), (0.30, 0.68))
    arrow(ax, (0.48, 0.68), (0.55, 0.68))
    arrow(ax, (0.73, 0.68), (0.80, 0.68))

    # Layer 3
    box(ax, 0.12, 0.475, 0.21, 0.07, "Trend and campaign brief", COLORS["strategy"], "llm")
    box(ax, 0.40, 0.475, 0.21, 0.07, "Cross-cultural retrieval\n(RAG evidence)", COLORS["strategy"], "det")
    box(ax, 0.69, 0.475, 0.19, 0.07, "Unlocalized draft S", COLORS["strategy"], "llm")
    arrow(ax, (0.33, 0.51), (0.40, 0.51))
    arrow(ax, (0.61, 0.51), (0.69, 0.51))

    # Layer 4
    box(ax, 0.06, 0.285, 0.20, 0.08, "Cultural check\nrisks + revision rationale", COLORS["risk"], "llm")
    box(ax, 0.33, 0.285, 0.17, 0.08, "Reviewed revision S′", COLORS["risk"], "llm")
    box(ax, 0.57, 0.285, 0.18, 0.08, "Fixed persona cards\n(same cards for S / S′)", COLORS["risk"], "det", 6.8)
    box(ax, 0.81, 0.285, 0.15, 0.08, "6 proxy dimensions\n+ paired differences", COLORS["risk"], "llm", 6.6)
    arrow(ax, (0.26, 0.325), (0.33, 0.325))
    arrow(ax, (0.50, 0.325), (0.57, 0.325))
    arrow(ax, (0.75, 0.325), (0.81, 0.325))

    # Layer 5
    box(ax, 0.05, 0.095, 0.20, 0.075, "4 × 4 model-family matrix", COLORS["governance"], "llm")
    box(ax, 0.32, 0.095, 0.20, 0.075, "Matched statistics\n+ sensitivity checks", COLORS["governance"], "det")
    box(ax, 0.59, 0.095, 0.18, 0.075, "Schema, retry, fuse\n+ provenance", COLORS["governance"], "det")
    box(ax, 0.84, 0.095, 0.12, 0.075, "Auditable\nfeedback", COLORS["governance"], "det")
    arrow(ax, (0.25, 0.132), (0.32, 0.132))
    arrow(ax, (0.52, 0.132), (0.59, 0.132))
    arrow(ax, (0.77, 0.132), (0.84, 0.132))
    # Compact inter-layer hand-off markers keep the responsibility chain clear
    # without implying that every object bypasses the explicit contracts.
    for upper, lower in ((0.79, 0.755), (0.615, 0.585), (0.445, 0.405), (0.255, 0.215)):
        arrow(ax, (0.975, upper), (0.975, lower))
    ax.text(0.972, 0.505, "structured\nhand-offs", ha="right", va="center", fontsize=5.9, color=COLORS["muted"], rotation=90)

    ax.text(0.035, 0.015, "Solid blue border = deterministic operation", fontsize=6.5, color=COLORS["det"], va="bottom")
    ax.text(0.31, 0.015, "Dashed orange border = LLM-assisted operation", fontsize=6.5, color=COLORS["llm"], va="bottom")
    ax.text(0.985, 0.015, "Feedback is retained for later updates; it does not overwrite completed results.", fontsize=6.5, color=COLORS["muted"], ha="right", va="bottom")

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "figure1_system_architecture"
    for suffix in ("png", "pdf", "svg"):
        kwargs = {"facecolor": "white"}
        if suffix == "png":
            kwargs["dpi"] = 300
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, **kwargs)
        shutil.copyfile(path, OUT / f"figure1.{suffix}")
    plt.close(fig)
    print(f"Figure 1 written to {OUT}")


if __name__ == "__main__":
    main()
