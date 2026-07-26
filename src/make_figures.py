#!/usr/bin/env python3
"""Build publication figures 2--6 from measured C3-MAS result artifacts.

The plotting code is deliberately data-driven.  Values shown in the figures,
including headline statistics in annotations, are loaded at run time from
``c3mas/results``.  Assertions guard the frozen manuscript claims against
accidental reuse of placeholder numbers.

Outputs
-------
For each figure, the script writes an English-labelled descriptive stem and a
short compatibility alias (``figure2`` ... ``figure6``) in PNG (300 dpi), PDF,
and SVG.  It also writes ``figure_source_manifest.json`` with source hashes,
derived headline values, export hashes, and figure contracts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


C3MAS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = C3MAS_ROOT / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS / "figures"

MARKETS = ["GB", "BR", "JP", "DE", "TH"]
MARKET_LABELS = {
    "GB": "United Kingdom",
    "BR": "Brazil",
    "JP": "Japan",
    "DE": "Germany",
    "TH": "Thailand*",
}
MARKET_SHORT = {"GB": "UK", "BR": "Brazil", "JP": "Japan", "DE": "Germany", "TH": "Thailand*"}

DIMENSION_LABELS = {
    "safety_trust": "Safety and trust",
    "price_sensitivity": "Price sensitivity",
    "family_scenario": "Family scenarios",
    "tech_rationality": "Technical rationality",
    "green_value": "Environmental value",
    "social_sharing": "Social sharing",
    "service_charging": "Service and charging",
    "brand_trust": "Brand trust",
}

SYSTEM_LABELS = {
    "C3MAS_full": "C³-MAS",
    "rag_llm": "RAG + LLM",
    "single_llm_cot": "Single LLM + CoT",
    "single_llm_schema": "Single LLM + schema",
    "camel_mas": "CAMEL-style MAS",
    "keyword_rule": "Keyword rules",
    "tfidf_cluster": "TF-IDF clustering",
}

FIGURE_STEMS = {
    2: "figure2_persona_distribution",
    3: "figure3_cpac_stability",
    4: "figure4_crfe_market",
    5: "figure5_ablation_baselines",
    6: "figure6_crossmodel_matrix",
}

# Low-saturation, color-vision-deficiency-friendly palette.  Condition identity
# is also carried by position, labels, and (for S/S') hatch/edge treatment.
COLORS = {
    "ink": "#26343C",
    "muted": "#687780",
    "grid": "#DDE3E6",
    "raw": "#B9BEC2",
    "calibrated": "#C7A267",
    "aligned": "#4E8792",
    "before": "#D18C82",
    "after": "#4C8094",
    "hero": "#3F7F8C",
    "comparator": "#C39A5A",
    "baseline": "#93A4AE",
}

MARKET_COLORS = ["#4E79A7", "#D58A5B", "#7E9F7A", "#9A82AE", "#62A1A1"]
HEATMAP = LinearSegmentedColormap.from_list(
    "c3mas_risk", ["#F7F9FA", "#D9E7EB", "#8EB5BF", "#496F7D"]
)

FIGURE_STYLES = ("legacy", "journal-clean")
CLEAN_FIGURE_SIZES = {
    2: [16.4 / 2.54, 9.2 / 2.54],
    3: [16.4 / 2.54, 8.0 / 2.54],
    4: [16.4 / 2.54, 8.2 / 2.54],
    5: [16.4 / 2.54, 8.2 / 2.54],
    6: [16.4 / 2.54, 8.8 / 2.54],
}


def apply_style() -> None:
    """Apply a compact publication style with editable vector text."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.2,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "figure.titlesize": 9.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(C3MAS_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def format_p(value: float, digits: int = 3) -> str:
    """Format a p-value without mathtext so SVG text remains editable."""

    if value == 0:
        return "0"
    if value < 0.001:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"{mantissa}e{int(exponent):+d}".replace("-", "−")
    return f"{value:.{digits}f}".lstrip("0")


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


def panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
    )


def annotate_vertical_bars(
    ax: plt.Axes,
    bars: Iterable[Any],
    formatter,
    pad: float,
    fontsize: float = 5.8,
    x_shift: float = 0.0,
    horizontal_alignment: str = "center",
) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2 + x_shift,
            value + pad,
            formatter(value),
            ha=horizontal_alignment,
            va="bottom",
            fontsize=fontsize,
        )


def save_bundle(fig: plt.Figure, output: Path, number: int, style: str = "legacy") -> list[Path]:
    """Save a descriptive bundle and byte-identical figure-number aliases."""

    output.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_STEMS[number]
    descriptive: list[Path] = []
    suffixes = ("png", "pdf", "svg", "tiff") if style == "journal-clean" else ("png", "pdf", "svg")
    for suffix in suffixes:
        path = output / f"{stem}.{suffix}"
        kwargs: dict[str, Any] = {"facecolor": "white"}
        if suffix == "png":
            kwargs["dpi"] = 300
        elif suffix == "tiff":
            from PIL import Image

            preview_600 = output / f".f{number}_600.png"
            raw_tiff = output / f".f{number}_raw.tif"
            fig.savefig(preview_600, facecolor="white", dpi=600)
            with Image.open(preview_600) as image:
                image.save(raw_tiff, format="TIFF", dpi=(600, 600))
            tiffcp = shutil.which("tiffcp")
            if tiffcp:
                path.unlink(missing_ok=True)
                subprocess.run(
                    [tiffcp, "-c", "lzw", str(raw_tiff), str(path)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            else:
                raw_tiff.replace(path)
            preview_600.unlink(missing_ok=True)
            raw_tiff.unlink(missing_ok=True)
            descriptive.append(path)
            continue
        fig.savefig(path, **kwargs)
        descriptive.append(path)
    plt.close(fig)

    aliases: list[Path] = []
    for source in descriptive:
        alias = output / f"figure{number}{source.suffix}"
        shutil.copyfile(source, alias)
        aliases.append(alias)
    return descriptive + aliases


def build_figure2(results: Path, output: Path, style: str = "legacy") -> tuple[list[Path], dict[str, Any]]:
    """Eight aligned persona dimensions across five markets."""

    distribution_path = results / "stage4" / "dimension_distribution.csv"
    summary_path = results / "stage4" / "crossmarket_summary.json"
    rows = read_csv(distribution_path)
    summary = read_json(summary_path)

    dimensions = [row["dimension"] for row in rows]
    missing = [dimension for dimension in dimensions if dimension not in DIMENSION_LABELS]
    if missing:
        raise ValueError(f"Unlabelled persona dimensions: {missing}")
    values = {
        market: np.array([float(row[market]) * 100.0 for row in rows]) for market in MARKETS
    }
    for market, series in values.items():
        if not np.isclose(series.sum(), 100.0, atol=0.15):
            raise AssertionError(f"Dimension shares for {market} do not sum to 100%")

    if style == "journal-clean":
        fig, ax = plt.subplots(figsize=CLEAN_FIGURE_SIZES[2])
        fig.subplots_adjust(left=0.245, right=0.985, bottom=0.17, top=0.83)
        y = np.arange(len(dimensions))
        height = 0.145
        offsets = np.linspace(-2, 2, len(MARKETS)) * height
        for market, color, offset in zip(MARKETS, MARKET_COLORS, offsets):
            ax.barh(
                y + offset,
                values[market],
                height * 0.90,
                label=MARKET_LABELS[market],
                color=color,
                edgecolor="white",
                linewidth=0.35,
            )
        ax.set_yticks(y, [DIMENSION_LABELS[d] for d in dimensions])
        ax.invert_yaxis()
        ax.set_xlabel("Share of aligned persona labels (%)")
        ax.set_xlim(0, max(float(v.max()) for v in values.values()) * 1.14)
        style_axis(ax, "x")
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.61, 0.985),
            ncol=5,
            columnspacing=1.05,
            handlelength=1.35,
            borderaxespad=0.0,
        )
        exports = save_bundle(fig, output, 2, style)
        metadata = {
            "core_conclusion": "A shared eight-dimension ontology preserves distinct market-level persona profiles.",
            "archetype": "quantitative grid",
            "style": style,
            "final_size_inches": CLEAN_FIGURE_SIZES[2],
            "sources": [distribution_path, summary_path],
            "derived": {
                "chi2": float(summary["chi2"]),
                "dof": int(summary["dof"]),
                "p": float(summary["chi2_p"]),
            },
        }
        return exports, metadata

    fig, ax = plt.subplots(figsize=(7.2, 4.25))
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.18, top=0.80)
    y = np.arange(len(dimensions))
    height = 0.145
    offsets = np.linspace(-2, 2, len(MARKETS)) * height
    for market, color, offset in zip(MARKETS, MARKET_COLORS, offsets):
        ax.barh(
            y + offset,
            values[market],
            height * 0.90,
            label=MARKET_LABELS[market],
            color=color,
            edgecolor="white",
            linewidth=0.35,
        )

    ax.set_yticks(y, [DIMENSION_LABELS[d] for d in dimensions])
    ax.invert_yaxis()
    ax.set_xlabel("Share of aligned persona labels (%)")
    ax.set_xlim(0, max(float(v.max()) for v in values.values()) * 1.14)
    style_axis(ax, "x")
    fig.suptitle("Aligned persona profiles retain market-specific structure", y=0.955, fontweight="bold")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.61, 0.895),
        ncol=5,
        columnspacing=1.25,
        handlelength=1.5,
    )
    fig.text(
        0.985,
        0.035,
        f"Across-market distribution: χ²({int(summary['dof'])}) = {float(summary['chi2']):.2f}, "
        f"p = {format_p(float(summary['chi2_p']))}   |   *Auxiliary market",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=COLORS["muted"],
    )

    exports = save_bundle(fig, output, 2)
    metadata = {
        "core_conclusion": "A shared eight-dimension ontology preserves distinct market-level persona profiles.",
        "archetype": "quantitative grid",
        "final_size_inches": [7.2, 4.25],
        "sources": [distribution_path, summary_path],
        "derived": {
            "chi2": float(summary["chi2"]),
            "dof": int(summary["dof"]),
            "p": float(summary["chi2_p"]),
        },
    }
    return exports, metadata


def build_figure3(results: Path, output: Path, style: str = "legacy") -> tuple[list[Path], dict[str, Any]]:
    """Raw, calibrated-label, and aligned-dimension CPAC stability."""

    source = results / "stage4" / "stability_summary.csv"
    rows = {row["market"]: row for row in read_csv(source)}
    stages = [
        ("Raw labels", "jaccard_raw_mean", COLORS["raw"]),
        ("Calibrated labels", "jaccard_cal_mean", COLORS["calibrated"]),
        ("Aligned dimensions", "jaccard_dim_mean", COLORS["aligned"]),
    ]
    series = {
        label: np.array([float(rows[market][field]) for market in MARKETS])
        for label, field, _ in stages
    }
    means = {label: float(values.mean()) for label, values in series.items()}
    run_counts = {int(rows[market]["n_runs"]) for market in MARKETS}
    if len(run_counts) != 1:
        raise AssertionError(f"Inconsistent CPAC run counts: {sorted(run_counts)}")

    if style == "journal-clean":
        fig, ax = plt.subplots(figsize=CLEAN_FIGURE_SIZES[3])
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.18, top=0.78)
        x = np.arange(len(MARKETS))
        width = 0.245
        offsets = [-width, 0.0, width]
        for (label, _, color), offset in zip(stages, offsets):
            bars = ax.bar(
                x + offset,
                series[label],
                width * 0.92,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                label=label,
            )
            annotate_vertical_bars(ax, bars, lambda value: f"{value:.2f}", 0.018, 5.3)
        ax.set_xticks(x, [MARKET_SHORT[market] for market in MARKETS])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Top-5 cross-run stability (Jaccard)")
        style_axis(ax, "y")
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=3,
            handlelength=1.55,
            borderaxespad=0.0,
        )
        exports = save_bundle(fig, output, 3, style)
        metadata = {
            "core_conclusion": "CPAC raises mean cross-run Top-5 stability from near zero to 0.37 after label calibration and 0.87 after dimension alignment.",
            "archetype": "quantitative grid",
            "style": style,
            "final_size_inches": CLEAN_FIGURE_SIZES[3],
            "sources": [source],
            "derived": {
                "raw_mean": means["Raw labels"],
                "calibrated_mean": means["Calibrated labels"],
                "aligned_mean": means["Aligned dimensions"],
                "runs_per_market": next(iter(run_counts)),
            },
        }
        return exports, metadata

    fig, ax = plt.subplots(figsize=(7.2, 3.55))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.75)
    x = np.arange(len(MARKETS))
    width = 0.245
    offsets = [-width, 0.0, width]
    for (label, _, color), offset in zip(stages, offsets):
        bars = ax.bar(
            x + offset,
            series[label],
            width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            label=label,
        )
        annotate_vertical_bars(ax, bars, lambda value: f"{value:.2f}", 0.018, 5.5)

    ax.set_xticks(x, [MARKET_SHORT[market] for market in MARKETS])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Top-5 cross-run stability (Jaccard)")
    style_axis(ax, "y")
    fig.suptitle("CPAC progressively stabilizes persona extraction", y=0.96, fontweight="bold")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.865), ncol=3, handlelength=1.7)
    ax.text(
        0.99,
        0.96,
        "Five-market mean: "
        f"{means['Raw labels']:.2f} → {means['Calibrated labels']:.2f} → "
        f"{means['Aligned dimensions']:.2f}\n"
        f"{next(iter(run_counts))} independent runs per market; *auxiliary market",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.3,
        color=COLORS["muted"],
    )

    exports = save_bundle(fig, output, 3)
    metadata = {
        "core_conclusion": "CPAC raises mean cross-run Top-5 stability from near zero to 0.37 after label calibration and 0.87 after dimension alignment.",
        "archetype": "quantitative grid",
        "final_size_inches": [7.2, 3.55],
        "sources": [source],
        "derived": {
            "raw_mean": means["Raw labels"],
            "calibrated_mean": means["Calibrated labels"],
            "aligned_mean": means["Aligned dimensions"],
            "runs_per_market": next(iter(run_counts)),
        },
    }
    return exports, metadata


def build_figure4(results: Path, output: Path, style: str = "legacy") -> tuple[list[Path], dict[str, Any]]:
    """Paired CRFE results for S and S-prime across five markets."""

    source = results / "crfe" / "crfe_main.json"
    payload = read_json(source)
    by_market = {row["market"]: row for row in payload["per_market"]}
    pooled = payload["pooled"]
    n_market = {int(by_market[market]["n_pairs"]) for market in MARKETS}
    if len(n_market) != 1:
        raise AssertionError(f"Inconsistent CRFE pair counts: {sorted(n_market)}")

    values = [
        (
            "Cultural misread rate",
            np.array([float(by_market[m]["misread_S_pct"]) for m in MARKETS]),
            np.array([float(by_market[m]["misread_Sp_pct"]) for m in MARKETS]),
            "Misread rate (%)",
            (0.0, 86.0),
            lambda value: f"{value:.1f}",
            1.3,
        ),
        (
            "Technical comprehension",
            np.array([float(by_market[m]["dims"]["tech_comprehension"]["S_mean"]) for m in MARKETS]),
            np.array([float(by_market[m]["dims"]["tech_comprehension"]["Sp_mean"]) for m in MARKETS]),
            "Mean score (1–5)",
            (0.0, 5.25),
            lambda value: f"{value:.2f}",
            0.07,
        ),
        (
            "Predicted interaction",
            np.array([float(by_market[m]["dims"]["predicted_interaction"]["S_mean"]) for m in MARKETS]),
            np.array([float(by_market[m]["dims"]["predicted_interaction"]["Sp_mean"]) for m in MARKETS]),
            "Predicted probability (0–1)",
            (0.0, 1.02),
            lambda value: f"{value:.2f}",
            0.018,
        ),
    ]

    if style == "journal-clean":
        fig, axes = plt.subplots(1, 3, figsize=CLEAN_FIGURE_SIZES[4])
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.285, top=0.82, wspace=0.34)
        x = np.arange(len(MARKETS))
        width = 0.34
        for index, (title, initial, revised, ylabel, ylim, formatter, pad) in enumerate(values):
            ax = axes[index]
            bars_initial = ax.bar(
                x - width / 2,
                initial,
                width,
                color=COLORS["before"],
                edgecolor="white",
                linewidth=0.45,
                hatch="//",
                label="S: unlocalized draft",
            )
            bars_revised = ax.bar(
                x + width / 2,
                revised,
                width,
                color=COLORS["after"],
                edgecolor="white",
                linewidth=0.45,
                label="S′: reviewed revision",
            )
            annotate_vertical_bars(
                ax, bars_initial, formatter, pad, 4.8, x_shift=-0.015, horizontal_alignment="right"
            )
            annotate_vertical_bars(
                ax, bars_revised, formatter, pad, 4.8, x_shift=0.015, horizontal_alignment="left"
            )
            ax.set_xticks(x, [MARKET_SHORT[market] for market in MARKETS], rotation=28, ha="right")
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=4)
            style_axis(ax, "y")
            panel_label(ax, chr(ord("a") + index), x=-0.15)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, borderaxespad=0.0)
        exports = save_bundle(fig, output, 4, style)
        metadata = {
            "core_conclusion": "Cross-cultural review reduces the pooled CRFE misread rate while generally preserving or improving technical comprehension and predicted interaction.",
            "archetype": "quantitative grid",
            "style": style,
            "final_size_inches": CLEAN_FIGURE_SIZES[4],
            "sources": [source],
            "derived": {
                "pooled_n": int(pooled["n_pairs"]),
                "misread_S_pct": float(pooled["misread_S_pct"]),
                "misread_Sp_pct": float(pooled["misread_Sp_pct"]),
                "reduction_pp": float(pooled["misread_reduction_pp"]),
                "reduction_ci_pp": [float(value) for value in pooled["reduction_ci_pp"]],
                "mcnemar_p": float(pooled["mcnemar_p"]),
            },
        }
        return exports, metadata

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.55))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.245, top=0.72, wspace=0.35)
    x = np.arange(len(MARKETS))
    width = 0.36
    for index, (title, initial, revised, ylabel, ylim, formatter, pad) in enumerate(values):
        ax = axes[index]
        bars_initial = ax.bar(
            x - width / 2,
            initial,
            width,
            color=COLORS["before"],
            edgecolor="white",
            linewidth=0.45,
            hatch="//",
            label="S: unlocalized draft",
        )
        bars_revised = ax.bar(
            x + width / 2,
            revised,
            width,
            color=COLORS["after"],
            edgecolor="white",
            linewidth=0.45,
            label="S′: reviewed revision",
        )
        annotate_vertical_bars(
            ax,
            bars_initial,
            formatter,
            pad,
            5.0,
            x_shift=-0.018,
            horizontal_alignment="right",
        )
        annotate_vertical_bars(
            ax,
            bars_revised,
            formatter,
            pad,
            5.0,
            x_shift=0.018,
            horizontal_alignment="left",
        )
        ax.set_xticks(x, [MARKET_SHORT[market] for market in MARKETS], rotation=28, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=5)
        style_axis(ax, "y")
        panel_label(ax, chr(ord("a") + index), x=-0.16)

    fig.suptitle("CRFE paired outcomes across five markets", y=0.965, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.865), ncol=2)
    axes[0].text(
        0.98,
        0.73,
        f"Pooled: {float(pooled['misread_S_pct']):.1f}% → "
        f"{float(pooled['misread_Sp_pct']):.1f}%\n"
        f"McNemar p = {format_p(float(pooled['mcnemar_p']))}",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        color=COLORS["muted"],
    )
    fig.text(
        0.99,
        0.035,
        f"{next(iter(n_market))} persona–scenario pairs per market; {int(pooled['n_pairs'])} pooled. "
        "S is the unlocalized, pre-review draft; *auxiliary market.",
        ha="right",
        va="bottom",
        fontsize=6.0,
        color=COLORS["muted"],
    )

    exports = save_bundle(fig, output, 4)
    metadata = {
        "core_conclusion": "Cross-cultural review reduces the pooled CRFE misread rate while generally preserving or improving technical comprehension and predicted interaction.",
        "archetype": "quantitative grid",
        "final_size_inches": [7.8, 3.55],
        "sources": [source],
        "derived": {
            "pooled_n": int(pooled["n_pairs"]),
            "misread_S_pct": float(pooled["misread_S_pct"]),
            "misread_Sp_pct": float(pooled["misread_Sp_pct"]),
            "reduction_pp": float(pooled["misread_reduction_pp"]),
            "reduction_ci_pp": [float(value) for value in pooled["reduction_ci_pp"]],
            "mcnemar_p": float(pooled["mcnemar_p"]),
        },
    }
    return exports, metadata


def build_figure5(results: Path, output: Path, style: str = "legacy") -> tuple[list[Path], dict[str, Any]]:
    """Seven-system continuous cultural-risk comparison."""

    table_path = results / "ablation" / "table7_full.csv"
    stats_path = results / "ablation" / "nemenyi_summary.json"
    table = {row["system"]: row for row in read_csv(table_path)}
    stats = read_json(stats_path)["baselines_continuous"]
    systems = list(stats["systems"])
    if set(systems) != set(table):
        raise AssertionError("System identities differ between Table 7 and Nemenyi results")

    means = {system: float(stats["means"][system]) for system in systems}
    for system in systems:
        if not math.isclose(float(table[system]["cont_risk"]), means[system], abs_tol=0.00051):
            raise AssertionError(f"Continuous-risk mismatch for {system}")
    ordered = sorted(systems, key=lambda system: means[system])
    c3mas = "C3MAS_full"
    comparator = "rag_llm"
    pairwise_p = float(stats["nemenyi_pvalues"][c3mas][comparator])
    sample_sizes = {int(table[system]["n"]) for system in systems}
    if sample_sizes != {int(stats["n_matched"])}:
        raise AssertionError("Matched-sample size differs between Table 7 and Nemenyi results")

    if style == "journal-clean":
        fig, ax = plt.subplots(figsize=CLEAN_FIGURE_SIZES[5])
        fig.subplots_adjust(left=0.27, right=0.985, bottom=0.19, top=0.90)
        y = np.arange(len(ordered))
        bar_colors = [
            COLORS["hero"] if system == c3mas else COLORS["comparator"] if system == comparator else COLORS["baseline"]
            for system in ordered
        ]
        bars = ax.barh(
            y,
            [means[system] for system in ordered],
            color=bar_colors,
            edgecolor="white",
            linewidth=0.5,
            height=0.68,
        )
        ax.set_yticks(y, [SYSTEM_LABELS[system] for system in ordered])
        ax.invert_yaxis()
        ax.set_xlim(0, max(means.values()) * 1.18)
        ax.set_xlabel("Mean continuous cultural-misread risk (lower is better)")
        style_axis(ax, "x")
        for bar, system in zip(bars, ordered):
            ax.text(
                bar.get_width() + max(means.values()) * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{means[system]:.3f}",
                ha="left",
                va="center",
                fontsize=6.4,
            )
        exports = save_bundle(fig, output, 5, style)
        metadata = {
            "core_conclusion": "C³-MAS has the lowest observed mean continuous risk, but its difference from RAG + LLM is not significant in the Nemenyi comparison.",
            "archetype": "quantitative comparison",
            "style": style,
            "final_size_inches": CLEAN_FIGURE_SIZES[5],
            "sources": [table_path, stats_path],
            "derived": {
                "n_matched": int(stats["n_matched"]),
                "friedman_chi2": float(stats["friedman_chi2"]),
                "friedman_df": len(systems) - 1,
                "friedman_p": float(stats["friedman_p"]),
                "c3mas_mean": means[c3mas],
                "rag_llm_mean": means[comparator],
                "c3mas_vs_rag_nemenyi_p": pairwise_p,
            },
        }
        return exports, metadata

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(left=0.235, right=0.98, bottom=0.18, top=0.78)
    y = np.arange(len(ordered))
    bar_colors = [
        COLORS["hero"] if system == c3mas else COLORS["comparator"] if system == comparator else COLORS["baseline"]
        for system in ordered
    ]
    bars = ax.barh(
        y,
        [means[system] for system in ordered],
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5,
        height=0.68,
    )
    ax.set_yticks(y, [SYSTEM_LABELS[system] for system in ordered])
    ax.invert_yaxis()
    ax.set_xlim(0, max(means.values()) * 1.18)
    ax.set_xlabel("Mean continuous cultural-misread risk (lower is better)")
    style_axis(ax, "x")
    for bar, system in zip(bars, ordered):
        ax.text(
            bar.get_width() + max(means.values()) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{means[system]:.3f}",
            ha="left",
            va="center",
            fontsize=6.2,
        )

    fig.suptitle("Seven-system comparison on continuous cultural risk", y=0.955, fontweight="bold")
    ax.text(
        0.99,
        0.95,
        f"Friedman χ²({len(systems) - 1}) = {float(stats['friedman_chi2']):.2f}, "
        f"p = {format_p(float(stats['friedman_p']))}; n = {int(stats['n_matched'])} matched cases\n"
        f"C³-MAS vs RAG + LLM: Nemenyi p = {pairwise_p:.4f} (not significant)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.3,
        color=COLORS["muted"],
    )

    exports = save_bundle(fig, output, 5)
    metadata = {
        "core_conclusion": "C³-MAS has the lowest observed mean continuous risk, but its difference from RAG + LLM is not significant in the Nemenyi comparison.",
        "archetype": "quantitative comparison",
        "final_size_inches": [7.2, 3.8],
        "sources": [table_path, stats_path],
        "derived": {
            "n_matched": int(stats["n_matched"]),
            "friedman_chi2": float(stats["friedman_chi2"]),
            "friedman_df": len(systems) - 1,
            "friedman_p": float(stats["friedman_p"]),
            "c3mas_mean": means[c3mas],
            "rag_llm_mean": means[comparator],
            "c3mas_vs_rag_nemenyi_p": pairwise_p,
        },
    }
    return exports, metadata


def csv_matrix(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    families = rows[0][1:]
    row_families = [row[0] for row in rows[1:]]
    if row_families != families:
        raise AssertionError(f"Generator/evaluator family ordering differs in {path.name}")
    matrix = np.array([[float(value) for value in row[1:]] for row in rows[1:]], dtype=float)
    return families, matrix


def build_figure6(results: Path, output: Path, style: str = "legacy") -> tuple[list[Path], dict[str, Any]]:
    """Cross-family generator-by-evaluator matrices for Brazil and the UK."""

    br_csv = results / "crfe_matrix" / "matrix_misread_BR.csv"
    gb_csv = results / "crfe_matrix" / "matrix_misread_GB.csv"
    summary_path = results / "crfe_matrix" / "matrix_summary.json"
    summary = read_json(summary_path)
    families_br, rounded_br = csv_matrix(br_csv)
    families_gb, rounded_gb = csv_matrix(gb_csv)
    if families_br != families_gb:
        raise AssertionError("Family ordering differs between market matrices")
    families = families_br

    matrices: dict[str, np.ndarray] = {}
    for market, rounded in (("BR", rounded_br), ("GB", rounded_gb)):
        exact_map = summary["per_market"][market]["misread_matrix"]
        exact = np.array(
            [[float(exact_map[generator][evaluator]) for evaluator in families] for generator in families]
        )
        if not np.allclose(exact, rounded, atol=0.051):
            raise AssertionError(f"Rounded CSV disagrees with exact matrix summary for {market}")
        matrices[market] = exact

    vmax = max(float(matrix.max()) for matrix in matrices.values())
    if vmax <= 0:
        raise AssertionError("Cross-model matrices contain no nonzero risk values")
    br = summary["per_market"]["BR"]
    gb = summary["per_market"]["GB"]
    pooled_diag_br_gb = (float(br["diag_mean"]) + float(gb["diag_mean"])) / 2.0
    pooled_offdiag_br_gb = (float(br["offdiag_mean"]) + float(gb["offdiag_mean"])) / 2.0
    pooled_gap_br_gb = pooled_offdiag_br_gb - pooled_diag_br_gb

    if style == "journal-clean":
        fig, axes = plt.subplots(1, 2, figsize=CLEAN_FIGURE_SIZES[6])
        fig.subplots_adjust(left=0.09, right=0.88, bottom=0.28, top=0.86, wspace=0.34)
        market_titles = {"BR": "Brazil", "GB": "United Kingdom"}
        image = None
        for index, market in enumerate(("BR", "GB")):
            ax = axes[index]
            matrix = matrices[market]
            image = ax.imshow(matrix, cmap=HEATMAP, vmin=0.0, vmax=vmax, aspect="equal")
            ax.set_xticks(range(len(families)), families, rotation=30, ha="right")
            ax.set_yticks(range(len(families)), families)
            ax.set_xlabel("Evaluator family")
            if index == 0:
                ax.set_ylabel("Generator family")
            ax.set_title(market_titles[market], pad=4)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    value = float(matrix[row, col])
                    ax.text(
                        col,
                        row,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=6.3,
                        color="white" if value > vmax * 0.52 else COLORS["ink"],
                    )
                    if row == col:
                        ax.add_patch(
                            Rectangle(
                                (col - 0.48, row - 0.48),
                                0.96,
                                0.96,
                                fill=False,
                                edgecolor=COLORS["comparator"],
                                linewidth=1.2,
                            )
                        )
            panel_label(ax, chr(ord("a") + index), x=-0.17)
        if image is None:
            raise AssertionError("No cross-model heatmap was drawn")
        colorbar_ax = fig.add_axes([0.905, 0.31, 0.022, 0.47])
        colorbar = fig.colorbar(image, cax=colorbar_ax)
        colorbar.set_label("Cultural misread rate (%)", rotation=90, labelpad=8)
        colorbar.outline.set_linewidth(0.5)
        exports = save_bundle(fig, output, 6, style)
        metadata = {
            "core_conclusion": "Evaluator-family rankings of generator risk are consistent, while the small same-family advantage remains non-significant.",
            "archetype": "quantitative heatmap grid",
            "style": style,
            "final_size_inches": CLEAN_FIGURE_SIZES[6],
            "sources": [br_csv, gb_csv, summary_path],
            "derived": {
                "kendall_w": {
                    "BR": float(br["kendall_w_offdiag"]),
                    "GB": float(gb["kendall_w_offdiag"]),
                },
                "pooled_diag_mean_pct": pooled_diag_br_gb,
                "pooled_offdiag_mean_pct": pooled_offdiag_br_gb,
                "pooled_selfpreference_gap_pp": pooled_gap_br_gb,
                "selfpreference_p": {
                    "BR": float(br["selfpref_p"]),
                    "GB": float(gb["selfpref_p"]),
                },
            },
        }
        return exports, metadata

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75))
    fig.subplots_adjust(left=0.085, right=0.89, bottom=0.26, top=0.76, wspace=0.32)
    market_titles = {"BR": "Brazil", "GB": "United Kingdom"}
    image = None
    for index, market in enumerate(("BR", "GB")):
        ax = axes[index]
        matrix = matrices[market]
        image = ax.imshow(matrix, cmap=HEATMAP, vmin=0.0, vmax=vmax, aspect="equal")
        ax.set_xticks(range(len(families)), families, rotation=30, ha="right")
        ax.set_yticks(range(len(families)), families)
        ax.set_xlabel("Evaluator family")
        if index == 0:
            ax.set_ylabel("Generator family")
        stats = summary["per_market"][market]
        ax.set_title(f"{market_titles[market]}  |  Kendall's W = {float(stats['kendall_w_offdiag']):.2f}")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = float(matrix[row, col])
                ax.text(
                    col,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="white" if value > vmax * 0.52 else COLORS["ink"],
                )
                if row == col:
                    ax.add_patch(
                        Rectangle(
                            (col - 0.48, row - 0.48),
                            0.96,
                            0.96,
                            fill=False,
                            edgecolor=COLORS["comparator"],
                            linewidth=1.2,
                        )
                    )
        panel_label(ax, chr(ord("a") + index), x=-0.17)

    if image is None:
        raise AssertionError("No cross-model heatmap was drawn")
    colorbar_ax = fig.add_axes([0.915, 0.29, 0.018, 0.43])
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Cultural misread rate (%)", rotation=90, labelpad=8)
    colorbar.outline.set_linewidth(0.5)

    fig.suptitle("Cross-family generation and evaluation of reviewed strategies", y=0.965, fontweight="bold")
    fig.text(
        0.5,
        0.055,
        "Gold outlines mark same-family self-evaluation. "
        f"Pooled diagonal = {pooled_diag_br_gb:.2f}%, "
        f"off-diagonal = {pooled_offdiag_br_gb:.2f}% "
        f"(observed same-family advantage = +{pooled_gap_br_gb:.2f} pp).\n"
        f"The tendency was not significant: Brazil p = {format_p(float(br['selfpref_p']))}; "
        f"UK p = {format_p(float(gb['selfpref_p']))}. Heatmaps show S′ binary misread rates; "
        "W uses evaluator-family rankings of continuous risk for S.",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color=COLORS["muted"],
    )

    exports = save_bundle(fig, output, 6)
    metadata = {
        "core_conclusion": "Evaluator-family rankings of generator risk are consistent, while the small same-family advantage remains non-significant.",
        "archetype": "quantitative heatmap grid",
        "final_size_inches": [7.2, 3.75],
        "sources": [br_csv, gb_csv, summary_path],
        "derived": {
            "kendall_w": {
                "BR": float(br["kendall_w_offdiag"]),
                "GB": float(gb["kendall_w_offdiag"]),
            },
            "pooled_diag_mean_pct": pooled_diag_br_gb,
            "pooled_offdiag_mean_pct": pooled_offdiag_br_gb,
            "pooled_selfpreference_gap_pp": pooled_gap_br_gb,
            "selfpreference_p": {
                "BR": float(br["selfpref_p"]),
                "GB": float(gb["selfpref_p"]),
            },
        },
    }
    return exports, metadata


def validate_frozen_headlines(contracts: dict[int, dict[str, Any]]) -> None:
    """Guard the manuscript's measured headline values (assertions only)."""

    figure3 = contracts[3]["derived"]
    assert round(figure3["raw_mean"], 2) == 0.02
    assert round(figure3["calibrated_mean"], 2) == 0.37
    assert round(figure3["aligned_mean"], 2) == 0.87

    figure4 = contracts[4]["derived"]
    assert round(figure4["misread_S_pct"], 1) == 43.3
    assert round(figure4["misread_Sp_pct"], 1) == 0.6

    figure5 = contracts[5]["derived"]
    assert round(figure5["friedman_chi2"], 4) == 80.2303
    assert math.isclose(figure5["friedman_p"], 3.2021500919462644e-15, rel_tol=1e-12)
    assert round(figure5["c3mas_vs_rag_nemenyi_p"], 4) == 0.9607

    figure6 = contracts[6]["derived"]
    assert round(figure6["pooled_selfpreference_gap_pp"], 2) == 2.95
    assert round(figure6["kendall_w"]["BR"], 2) == 0.90
    assert round(figure6["kendall_w"]["GB"], 2) == 1.00
    assert figure6["selfpreference_p"]["BR"] >= 0.05
    assert figure6["selfpreference_p"]["GB"] >= 0.05


def validate_exports(exports: list[Path], contracts: dict[int, dict[str, Any]], style: str = "legacy") -> dict[str, Any]:
    """Check format presence, PNG resolution, and editable SVG text."""

    from PIL import Image

    suffixes = ("png", "pdf", "svg", "tiff") if style == "journal-clean" else ("png", "pdf", "svg")
    expected = {f"figure{number}.{suffix}" for number in range(2, 7) for suffix in suffixes}
    actual = {path.name for path in exports}
    missing = sorted(expected - actual)
    if missing:
        raise AssertionError(f"Missing compatibility exports: {missing}")

    checks: dict[str, Any] = {"png": {}, "svg_editable_text": {}, "pdf_header": {}}
    if style == "journal-clean":
        checks["tiff"] = {}
    for number, contract in contracts.items():
        png = next(path for path in exports if path.name == f"figure{number}.png")
        with Image.open(png) as image:
            width, height = image.size
            dpi = image.info.get("dpi", (0.0, 0.0))
        expected_width = round(float(contract["final_size_inches"][0]) * 300)
        expected_height = round(float(contract["final_size_inches"][1]) * 300)
        if abs(width - expected_width) > 2 or abs(height - expected_height) > 2:
            raise AssertionError(
                f"Unexpected PNG dimensions for Figure {number}: {(width, height)} vs "
                f"{(expected_width, expected_height)}"
            )
        if min(float(dpi[0]), float(dpi[1])) < 299.0:
            raise AssertionError(f"Figure {number} PNG is not 300 dpi: {dpi}")
        checks["png"][str(number)] = {"pixels": [width, height], "dpi": [float(dpi[0]), float(dpi[1])]}

        svg = next(path for path in exports if path.name == f"figure{number}.svg")
        svg_text = svg.read_text(encoding="utf-8")
        editable = "<text" in svg_text and "font-family" in svg_text
        if not editable:
            raise AssertionError(f"Figure {number} SVG does not contain editable text")
        checks["svg_editable_text"][str(number)] = True

        pdf = next(path for path in exports if path.name == f"figure{number}.pdf")
        pdf_bytes = pdf.read_bytes()
        valid_pdf = pdf_bytes.startswith(b"%PDF")
        if not valid_pdf:
            raise AssertionError(f"Figure {number} PDF header is invalid")
        checks["pdf_header"][str(number)] = True
        if style == "journal-clean":
            tiff = next(path for path in exports if path.name == f"figure{number}.tiff")
            with Image.open(tiff) as image:
                tiff_dpi = image.info.get("dpi", (0.0, 0.0))
            if min(float(tiff_dpi[0]), float(tiff_dpi[1])) < 599.0:
                raise AssertionError(f"Figure {number} TIFF is not 600 dpi: {tiff_dpi}")
            checks["tiff"][str(number)] = {"dpi": [float(tiff_dpi[0]), float(tiff_dpi[1])]}
    return checks


def write_manifest(
    output: Path,
    exports: list[Path],
    contracts: dict[int, dict[str, Any]],
    export_checks: dict[str, Any],
    style: str = "legacy",
) -> Path:
    source_paths = sorted(
        {path.resolve() for contract in contracts.values() for path in contract["sources"]},
        key=lambda path: path.as_posix(),
    )
    serialized_contracts: dict[str, Any] = {}
    for number, contract in contracts.items():
        serialized = dict(contract)
        serialized["sources"] = [relative_to_project(path) for path in contract["sources"]]
        serialized_contracts[f"figure{number}"] = serialized

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "script": relative_to_project(Path(__file__)),
            "script_sha256": sha256(Path(__file__)),
            "python": sys.version.split()[0],
            "matplotlib": mpl.__version__,
            "backend": "Python/matplotlib (Agg)",
            "style": style,
        },
        "export_contract": {
            "formats": ["PNG", "PDF", "SVG", "TIFF"] if style == "journal-clean" else ["PNG", "PDF", "SVG"],
            "png_dpi": 300,
            "tiff_dpi": 600 if style == "journal-clean" else None,
            "svg_fonttype": mpl.rcParams["svg.fonttype"],
            "pdf_fonttype": mpl.rcParams["pdf.fonttype"],
            "font_family": list(mpl.rcParams["font.sans-serif"]),
            "aliases": "Each descriptive stem has a byte-identical figureN alias.",
        },
        "figure_contracts": serialized_contracts,
        "headline_assertions": "passed",
        "export_checks": export_checks,
        "sources": [
            {
                "path": relative_to_project(path),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in source_paths
        ],
        "exports": [
            {"file": path.name, "sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in sorted(exports, key=lambda path: path.name)
        ],
    }
    manifest_path = output / "figure_source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="Measured result-artifact directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Figure export directory")
    parser.add_argument("--style", choices=FIGURE_STYLES, default="legacy", help="Figure style/export contract")
    args = parser.parse_args()

    results = args.results.resolve()
    output = args.output.resolve()
    apply_style()

    builders = {
        2: build_figure2,
        3: build_figure3,
        4: build_figure4,
        5: build_figure5,
        6: build_figure6,
    }
    exports: list[Path] = []
    contracts: dict[int, dict[str, Any]] = {}
    for number, builder in builders.items():
        figure_exports, contract = builder(results, output, args.style)
        exports.extend(figure_exports)
        contracts[number] = contract
        print(f"Figure {number}: wrote {len(figure_exports)} files")

    validate_frozen_headlines(contracts)
    export_checks = validate_exports(exports, contracts, args.style)
    manifest = write_manifest(output, exports, contracts, export_checks, args.style)
    print(f"Generated {len(exports)} exports in {output}")
    print(f"Source manifest: {manifest}")


if __name__ == "__main__":
    main()
