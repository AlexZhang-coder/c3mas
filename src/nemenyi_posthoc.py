"""Recover matched ablation/baseline records and run Friedman/Nemenyi tests.

The per-condition JSON lists were written in asynchronous completion order and
do not contain card identifiers. The provenance log retains identifiers in each
successful call tag. This script joins list order to successful-call timestamp
order, reconstructs the 48 market/scenario/card blocks, validates aggregate
means against the published tables, and writes the post-hoc results.

No new model/API calls are made.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare, rankdata


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ABLATION = RESULTS / "ablation"
CRFE = RESULTS / "crfe"
PROVENANCE = RESULTS / "provenance" / "llm_calls.jsonl"
SCENARIOS = ["new_vehicle_launch", "tech_brand_day", "festival_promotion"]
MARKETS = ["BR", "GB"]
N_CARDS = 8


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def provenance_successes() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with PROVENANCE.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("model_returned") and record.get("tag"):
                grouped[record["tag"]].append(record)
    return grouped


SUCCESS = provenance_successes()


def tag_prefix(condition: str, market: str, scenario: str) -> str:
    if condition in {"keyword_rule", "tfidf_cluster", "single_llm_schema", "camel_mas"}:
        return f"bl:{condition}:{market}:{scenario}:"
    return f"abl:{condition}:{market}:{scenario}:"


def recover_condition(condition: str, market: str, metric: str) -> dict[str, float]:
    data = read_json(ABLATION / f"{condition}_{market}.json")
    recovered: dict[str, float] = {}
    for scenario in SCENARIOS:
        records = data[scenario]
        if len(records) != N_CARDS:
            raise ValueError(f"{condition}/{market}/{scenario}: expected 8 records, got {len(records)}")
        prefix = tag_prefix(condition, market, scenario)
        successes = []
        for tag, attempts in SUCCESS.items():
            if not tag.startswith(prefix):
                continue
            latest = max(attempts, key=lambda item: item["ts"])
            successes.append(latest)
        successes.sort(key=lambda item: item["ts"])
        if len(successes) != N_CARDS:
            raise ValueError(
                f"{condition}/{market}/{scenario}: expected 8 successful provenance tags, got {len(successes)}"
            )
        for result, provenance in zip(records, successes):
            card_id = provenance["tag"].split(":")[-1]
            key = f"{market}|{scenario}|{card_id}"
            recovered[key] = float(result[metric])
    return recovered


def recover_full(market: str, metric: str) -> dict[str, float]:
    data = read_json(CRFE / f"evals_{market}.json")
    cards = read_json(CRFE / f"cards_{market}.json")["cards"][:N_CARDS]
    card_ids = [card["card_id"] for card in cards]
    recovered: dict[str, float] = {}
    for scenario in SCENARIOS:
        for card_id in card_ids:
            key = f"{market}|{scenario}|{card_id}"
            recovered[key] = float(data[scenario][card_id]["S_prime"][metric])
    return recovered


def build_frame(names: list[str], metric: str) -> pd.DataFrame:
    columns: dict[str, dict[str, float]] = {}
    for name in names:
        values: dict[str, float] = {}
        for market in MARKETS:
            if name == "C3MAS_full":
                values.update(recover_full(market, metric))
            else:
                values.update(recover_condition(name, market, metric))
        columns[name] = values
    frame = pd.DataFrame(columns).sort_index()
    if frame.shape != (48, len(names)) or frame.isna().any().any():
        raise ValueError(f"Incomplete matched frame: {frame.shape}, missing={int(frame.isna().sum().sum())}")
    return frame


def analyze(label: str, metric: str, frame: pd.DataFrame) -> dict:
    friedman = friedmanchisquare(*(frame[column].to_numpy() for column in frame.columns))
    p_values = sp.posthoc_nemenyi_friedman(frame.to_numpy())
    p_values.index = frame.columns
    p_values.columns = frame.columns
    ranks = np.vstack([rankdata(row, method="average") for row in frame.to_numpy()])
    average_ranks = pd.Series(ranks.mean(axis=0), index=frame.columns, name="average_rank")

    metric_slug = "binary" if metric == "would_be_misread" else "risk"
    prefix = f"{label}_{metric_slug}"
    frame.to_csv(ABLATION / f"{prefix}_matched_records.csv", index_label="block")
    p_values.to_csv(ABLATION / f"{prefix}_nemenyi_pvalues.csv")
    average_ranks.to_csv(ABLATION / f"{prefix}_average_ranks.csv", header=True)

    return {
        "metric": metric,
        "n_matched": int(len(frame)),
        "systems": list(frame.columns),
        "means": {key: float(value) for key, value in frame.mean().items()},
        "friedman_chi2": float(friedman.statistic),
        "friedman_p": float(friedman.pvalue),
        "average_ranks": {key: float(value) for key, value in average_ranks.items()},
        "nemenyi_pvalues": {
            row: {column: float(p_values.loc[row, column]) for column in p_values.columns}
            for row in p_values.index
        },
    }


def main() -> None:
    ablation_names = ["C3MAS_full", "wo_CPAC", "wo_CulturalCheck", "wo_CRFE"]
    baseline_names = [
        "C3MAS_full",
        "keyword_rule",
        "tfidf_cluster",
        "single_llm_cot",
        "single_llm_schema",
        "rag_llm",
        "camel_mas",
    ]

    outputs = {
        "ablation_binary": analyze(
            "ablation", "would_be_misread", build_frame(ablation_names, "would_be_misread")
        ),
        "ablation_continuous": analyze(
            "ablation", "cultural_symbol_misread", build_frame(ablation_names, "cultural_symbol_misread")
        ),
        "baselines_continuous": analyze(
            "baselines", "cultural_symbol_misread", build_frame(baseline_names, "cultural_symbol_misread")
        ),
    }

    expected_baseline_means = read_json(ABLATION / "table7_full.json")["rows"]
    for system, mean in outputs["baselines_continuous"]["means"].items():
        expected = float(expected_baseline_means[system]["cont_risk"])
        if abs(mean - expected) > 1e-12:
            raise ValueError(f"Aggregate mismatch for {system}: recovered {mean}, expected {expected}")

    (ABLATION / "nemenyi_summary.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
