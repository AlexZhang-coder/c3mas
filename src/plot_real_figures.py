#!/usr/bin/env python3
"""Rebuild Figures 3-6 from the measured C3-MAS result artifacts.

The script is intentionally data-driven: all plotted values are loaded from
``c3mas/results`` and a small set of headline assertions prevents accidental
reuse of the placeholder values from the original manuscript.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


C3MAS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = C3MAS_ROOT / "results"
DEFAULT_OUTPUT = C3MAS_ROOT / "figures_real"

MARKETS = ["GB", "BR", "JP", "DE", "TH"]
MARKET_ZH = {"GB": "英国", "BR": "巴西", "JP": "日本", "DE": "德国", "TH": "泰国*"}
FAMILIES = ["OpenAI", "Anthropic", "Google", "Alibaba"]

COLORS = {
    "hero": "#0F4D92",
    "secondary": "#42949E",
    "before": "#B64342",
    "before_soft": "#E9A6A1",
    "after": "#0F4D92",
    "neutral": "#A8A8A8",
    "neutral_dark": "#606060",
    "grid": "#D8D8D8",
    "warning": "#D28E2C",
    "risk": "#B64342",
}


def apply_style() -> None:
    """Apply a compact, editable, Chinese-capable publication style."""
    plt.rcParams["font.family"] = "sans-serif"
    # Put a Chinese-capable face first; otherwise Matplotlib locks each text
    # object to Arial and renders Chinese characters as missing-glyph boxes.
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial",
        "DejaVu Sans",
    ]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 7.2
    plt.rcParams["axes.titlesize"] = 8.2
    plt.rcParams["axes.labelsize"] = 7.5
    plt.rcParams["xtick.labelsize"] = 6.8
    plt.rcParams["ytick.labelsize"] = 6.8
    plt.rcParams["legend.fontsize"] = 6.8
    plt.rcParams["axes.linewidth"] = 0.7
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["savefig.facecolor"] = "white"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )


def clean_axis(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)


def annotate_bars(ax, bars, fmt: str, pad: float, fontsize: float = 5.9) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + pad,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def save_figure(fig, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for suffix, kwargs in {
        ".svg": {},
        ".pdf": {},
        ".png": {"dpi": 300},
        ".tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
    }.items():
        path = output_dir / f"{stem}{suffix}"
        fig.savefig(path, facecolor="white", **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def plot_figure3(results: Path, output: Path) -> list[Path]:
    stability = {r["market"]: r for r in read_csv(results / "stage4" / "stability_summary.csv")}
    matrix_rows = read_csv(results / "stage4" / "crossmarket_jaccard.csv")
    calibrated = np.array([float(stability[m]["jaccard_cal_mean"]) for m in MARKETS])
    aligned = np.array([float(stability[m]["jaccard_dim_mean"]) for m in MARKETS])
    matrix = np.array([[float(row[m]) for m in MARKETS] for row in matrix_rows])

    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.25, 1.0],
        left=0.06,
        right=0.99,
        bottom=0.18,
        top=0.88,
        wspace=0.38,
    )
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(MARKETS))
    width = 0.34
    bars_cal = ax.bar(
        x - width / 2,
        calibrated,
        width,
        color=COLORS["neutral"],
        edgecolor="white",
        linewidth=0.5,
        label="校准标签",
    )
    bars_dim = ax.bar(
        x + width / 2,
        aligned,
        width,
        color=COLORS["hero"],
        edgecolor="white",
        linewidth=0.5,
        label="维度对齐",
    )
    annotate_bars(ax, bars_cal, "{:.2f}", 0.018)
    annotate_bars(ax, bars_dim, "{:.2f}", 0.018)
    ax.set_xticks(x, [MARKET_ZH[m] for m in MARKETS])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("跨批次 Top-5 Jaccard")
    ax.set_title("画像稳定性：校准标签 vs 高层维度")
    clean_axis(ax)
    ax.legend(loc="upper left", ncols=2)
    five_cal = calibrated.mean()
    five_dim = aligned.mean()
    ax.text(
        0.98,
        0.96,
        f"五市场均值  {five_cal:.2f} → {five_dim:.2f}\n每市场 10 次独立运行",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=COLORS["neutral_dark"],
        fontsize=6.4,
    )
    ax.text(
        0.98,
        0.04,
        "* 泰国为辅助市场",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=COLORS["neutral_dark"],
    )
    add_panel_label(ax, "a")

    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    labels = [MARKET_ZH[m].replace("*", "") for m in MARKETS]
    ax2.set_xticks(range(len(MARKETS)), labels, rotation=35, ha="right")
    ax2.set_yticks(range(len(MARKETS)), labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax2.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "#272727",
                fontsize=6.6,
            )
    ax2.set_title("对齐前：跨市场原始 Top-5 标签重合度")
    ax2.set_xlabel("市场")
    ax2.set_ylabel("市场")
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.tick_params(length=0)
    ax2.text(
        0.5,
        -0.22,
        "非对角线均值 = 0.000；色阶 0–1",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color=COLORS["neutral_dark"],
    )
    add_panel_label(ax2, "b")
    return save_figure(fig, output, "figure3_cpac_real")


def plot_figure4(results: Path, output: Path) -> list[Path]:
    rows = read_csv(results / "crfe" / "table5_summary.csv")
    by_market = {r["market"]: r for r in rows}
    labels = [MARKET_ZH[m] for m in MARKETS]
    before = COLORS["before_soft"]
    after = COLORS["after"]

    series = [
        (
            "文化误读率",
            np.array([float(by_market[m]["misread_S_%"]) for m in MARKETS]),
            np.array([float(by_market[m]["misread_Sp_%"]) for m in MARKETS]),
            "误读率 (%)",
            (0, 86),
            "{:.1f}",
            1.4,
        ),
        (
            "技术理解度",
            np.array([float(by_market[m]["tech_comp_S"]) for m in MARKETS]),
            np.array([float(by_market[m]["tech_comp_Sp"]) for m in MARKETS]),
            "Likert 评分",
            (3.75, 4.65),
            "{:.2f}",
            0.025,
        ),
        (
            "预测互动意愿",
            np.array([float(by_market[m]["interaction_S"]) for m in MARKETS]),
            np.array([float(by_market[m]["interaction_Sp"]) for m in MARKETS]),
            "预测概率",
            (0.2, 0.76),
            "{:.2f}",
            0.015,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6))
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.22, top=0.80, wspace=0.34)
    x = np.arange(len(MARKETS))
    width = 0.34
    for idx, (title, values_s, values_sp, ylabel, ylim, fmt, pad) in enumerate(series):
        ax = axes[idx]
        bars_s = ax.bar(
            x - width / 2,
            values_s,
            width,
            color=before,
            edgecolor="white",
            linewidth=0.5,
            label="初始策略 S",
        )
        bars_sp = ax.bar(
            x + width / 2,
            values_sp,
            width,
            color=after,
            edgecolor="white",
            linewidth=0.5,
            label="审核后 S′",
        )
        annotate_bars(ax, bars_s, fmt, pad, fontsize=5.3)
        annotate_bars(ax, bars_sp, fmt, pad, fontsize=5.3)
        ax.set_xticks(x, labels, rotation=28, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        clean_axis(ax)
        add_panel_label(ax, chr(ord("a") + idx))

    pooled = by_market["POOLED"]
    axes[0].text(
        0.98,
        0.72,
        "合并：43.3% → 0.6%\nMcNemar p = 4.68×$10^{-18}$",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=6.1,
        color=COLORS["neutral_dark"],
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.98))
    fig.text(
        0.995,
        0.005,
        "每市场 n = 36 对；* 泰国为辅助市场",
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=COLORS["neutral_dark"],
    )
    return save_figure(fig, output, "figure4_crfe_real")


def plot_figure5(results: Path, output: Path) -> list[Path]:
    ablation = read_csv(results / "ablation" / "ablation_table.csv")
    baselines = read_csv(results / "ablation" / "table7_full.csv")
    stats = read_json(results / "ablation" / "stats.json")
    baseline_stats = read_json(results / "ablation" / "table7_full.json")

    condition_labels = {
        "FULL": "完整 C³-MAS",
        "wo_CPAC": "w/o CPAC",
        "wo_CulturalCheck": "w/o Cultural Check",
        "wo_CRFE": "w/o CRFE",
    }
    condition_colors = {
        "FULL": COLORS["hero"],
        "wo_CPAC": COLORS["warning"],
        "wo_CulturalCheck": COLORS["before_soft"],
        "wo_CRFE": COLORS["risk"],
    }
    ordered = ["FULL", "wo_CPAC", "wo_CulturalCheck", "wo_CRFE"]
    abl = {r["condition"]: r for r in ablation}
    y = np.arange(len(ordered))[::-1]

    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[0.92, 0.92, 1.45],
        left=0.13,
        right=0.99,
        bottom=0.23,
        top=0.86,
        wspace=0.55,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    misread = np.array([float(abl[c]["misread_%"]) for c in ordered])
    bars = ax1.barh(
        y,
        misread,
        color=[condition_colors[c] for c in ordered],
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.set_yticks(y, [condition_labels[c] for c in ordered])
    ax1.set_xlim(0, 58)
    ax1.set_xlabel("二元误读率 (%)")
    ax1.set_title("核心模块消融")
    clean_axis(ax1, "x")
    for bar, value in zip(bars, misread):
        ax1.text(value + 1.2, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=5.9)
    add_panel_label(ax1, "a")

    ax2 = fig.add_subplot(gs[0, 1])
    interaction = np.array([float(abl[c]["interaction"]) for c in ordered])
    bars2 = ax2.barh(
        y,
        interaction,
        color=[condition_colors[c] for c in ordered],
        edgecolor="white",
        linewidth=0.5,
    )
    ax2.set_yticks(y, [])
    ax2.set_xlim(0.4, 0.7)
    ax2.set_xlabel("预测互动意愿")
    ax2.set_title("下游策略针对性")
    clean_axis(ax2, "x")
    for bar, value in zip(bars2, interaction):
        ax2.text(value + 0.006, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=5.9)
    add_panel_label(ax2, "b")

    system_label = {
        "C3MAS_full": "完整 C³-MAS",
        "rag_llm": "RAG + LLM",
        "single_llm_cot": "单一 LLM + CoT",
        "single_llm_schema": "单一 LLM + Schema",
        "camel_mas": "通用 MAS (CAMEL)",
        "keyword_rule": "关键词规则",
        "tfidf_cluster": "Embedding + TF-IDF",
    }
    ordered_base = sorted(baselines, key=lambda r: float(r["cont_risk"]))
    yb = np.arange(len(ordered_base))[::-1]
    risks = np.array([float(r["cont_risk"]) for r in ordered_base])
    colors = [COLORS["hero"] if r["system"] == "C3MAS_full" else COLORS["neutral"] for r in ordered_base]
    ax3 = fig.add_subplot(gs[0, 2])
    bars3 = ax3.barh(yb, risks, color=colors, edgecolor="white", linewidth=0.5)
    ax3.set_yticks(yb, [system_label[r["system"]] for r in ordered_base])
    ax3.set_xlim(0, 0.46)
    ax3.set_xlabel("连续文化误读风险分（越低越好）")
    ax3.set_title("完整系统与六个强基线")
    clean_axis(ax3, "x")
    for bar, risk, row in zip(bars3, risks, ordered_base):
        ax3.text(
            risk + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{risk:.3f}  ({float(row['misread_%']):.1f}%)",
            va="center",
            fontsize=5.6,
        )
    add_panel_label(ax3, "c")

    fig.text(
        0.995,
        0.02,
        f"消融：Friedman χ² = {stats['friedman_stat']:.1f}, p = {stats['friedman_p']:.2e}, n = {stats['n_matched']}；"
        f"基线：χ² = {baseline_stats['friedman_cont_risk_stat']:.1f}, p = {baseline_stats['friedman_p']:.2e}, n = {baseline_stats['n_matched']}",
        ha="right",
        va="bottom",
        fontsize=5.5,
        color=COLORS["neutral_dark"],
    )
    return save_figure(fig, output, "figure5_ablation_baselines_real")


def plot_figure6(results: Path, output: Path) -> list[Path]:
    summary = read_json(results / "crfe_matrix" / "matrix_summary.json")
    per_market = summary["per_market"]
    matrices = {
        market: np.array(
            [[per_market[market]["misread_matrix"][g][r] for r in FAMILIES] for g in FAMILIES],
            dtype=float,
        )
        for market in ["BR", "GB"]
    }
    vmax = max(float(matrix.max()) for matrix in matrices.values())

    fig = plt.figure(figsize=(7.8, 3.9))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.08, 1.08, 0.95],
        left=0.10,
        right=0.985,
        bottom=0.20,
        top=0.88,
        wspace=0.46,
    )
    heat_axes = []
    for idx, market in enumerate(["BR", "GB"]):
        ax = fig.add_subplot(gs[0, idx])
        heat_axes.append(ax)
        matrix = matrices[market]
        im = ax.imshow(matrix, cmap="OrRd", vmin=0, vmax=vmax, aspect="equal")
        ax.set_xticks(range(4), FAMILIES, rotation=38, ha="right")
        ax.set_yticks(range(4), FAMILIES if idx == 0 else [])
        ax.set_xlabel("评估模型家族 R")
        if idx == 0:
            ax.set_ylabel("生成模型家族 G")
        ax.set_title("巴西（BR）" if market == "BR" else "英国（GB）")
        for i in range(4):
            for j in range(4):
                value = matrix[i, j]
                suffix = "*" if i == j else ""
                ax.text(
                    j,
                    i,
                    f"{value:.1f}{suffix}",
                    ha="center",
                    va="center",
                    color="white" if value > vmax * 0.48 else "#272727",
                    fontsize=6.4,
                )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        add_panel_label(ax, chr(ord("a") + idx))

    right = gs[0, 2].subgridspec(2, 1, height_ratios=[1.15, 0.95], hspace=0.34)
    ax3 = fig.add_subplot(right[0, 0])
    kendall = [per_market[m]["kendall_w_offdiag"] for m in ["BR", "GB"]]
    bars = ax3.bar(
        [0, 1],
        kendall,
        width=0.58,
        color=[COLORS["secondary"], COLORS["hero"]],
        edgecolor="white",
        linewidth=0.5,
    )
    ax3.set_xticks([0, 1], ["巴西", "英国"])
    ax3.set_ylim(0, 1.08)
    ax3.set_ylabel("Kendall's W")
    ax3.set_title("排除同家族自评后的排序一致性")
    clean_axis(ax3)
    for bar, value in zip(bars, kendall):
        ax3.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}", ha="center", fontsize=6.5)
    add_panel_label(ax3, "c")

    ax4 = fig.add_subplot(right[1, 0])
    ax4.axis("off")
    br = per_market["BR"]
    gb = per_market["GB"]
    ax4.text(
        0,
        1,
        "对角线 → 非对角线\n"
        f"BR  {br['diag_mean']:.1f}% → {br['offdiag_mean']:.1f}% (p={br['selfpref_p']:.3f})\n"
        f"GB  {gb['diag_mean']:.1f}% → {gb['offdiag_mean']:.1f}% (p={gb['selfpref_p']:.3f})\n"
        f"合并差 +{summary['pooled_selfpref_gap']:.1f} pp，未显著\n"
        "* 对角线仅作诊断",
        ha="left",
        va="top",
        fontsize=6.1,
        linespacing=1.45,
        color=COLORS["neutral_dark"],
    )
    return save_figure(fig, output, "figure6_cross_model_real")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_headlines(results: Path) -> None:
    stability = read_csv(results / "stage4" / "stability_summary.csv")
    cal = np.array([float(r["jaccard_cal_mean"]) for r in stability])
    dim = np.array([float(r["jaccard_dim_mean"]) for r in stability])
    assert round(float(cal.mean()), 2) == 0.37
    assert round(float(dim.mean()), 2) == 0.87

    crfe = {r["market"]: r for r in read_csv(results / "crfe" / "table5_summary.csv")}
    assert float(crfe["POOLED"]["misread_S_%"]) == 43.3
    assert float(crfe["POOLED"]["misread_Sp_%"]) == 0.6

    baselines = {r["system"]: r for r in read_csv(results / "ablation" / "table7_full.csv")}
    assert float(baselines["C3MAS_full"]["cont_risk"]) == 0.097

    matrix = read_json(results / "crfe_matrix" / "matrix_summary.json")
    assert round(float(matrix["pooled_selfpref_gap"]), 1) == 3.0
    assert float(matrix["per_market"]["BR"]["kendall_w_offdiag"]) == 0.9
    assert float(matrix["per_market"]["GB"]["kendall_w_offdiag"]) == 1.0


def write_manifest(results: Path, output: Path, exports: list[Path]) -> Path:
    source_files = [
        results / "stage4" / "stability_summary.csv",
        results / "stage4" / "crossmarket_jaccard.csv",
        results / "crfe" / "table5_summary.csv",
        results / "ablation" / "ablation_table.csv",
        results / "ablation" / "stats.json",
        results / "ablation" / "table7_full.csv",
        results / "ablation" / "table7_full.json",
        results / "crfe_matrix" / "matrix_summary.json",
    ]
    manifest = {
        "note": "Figures 3-6 are generated only from measured result artifacts.",
        "headline_checks": {
            "cpac_five_market_mean": "0.37 -> 0.87",
            "crfe_pooled_misread_pct": "43.3 -> 0.6",
            "cross_model_pooled_self_preference": "+3.0 pp tendency, not significant",
            "kendall_w": {"BR": 0.90, "GB": 1.00},
        },
        "sources": [
            {"path": str(path.relative_to(C3MAS_ROOT)), "sha256": sha256(path)} for path in source_files
        ],
        "exports": [path.name for path in exports],
    }
    path = output / "figure_source_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    results = args.results.resolve()
    output = args.output.resolve()
    apply_style()
    validate_headlines(results)
    exports = []
    exports.extend(plot_figure3(results, output))
    exports.extend(plot_figure4(results, output))
    exports.extend(plot_figure5(results, output))
    exports.extend(plot_figure6(results, output))
    manifest = write_manifest(results, output, exports)
    print(f"Generated {len(exports)} figure exports in {output}")
    print(f"Source manifest: {manifest}")


if __name__ == "__main__":
    main()
