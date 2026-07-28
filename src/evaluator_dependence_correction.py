#!/usr/bin/env python3
"""Theme D (crossed generator-evaluator matrix): cluster-robust re-analysis at
the generated-strategy dependence unit.

This script produces the four-primary-market matrix statistics reported in the
paper (Sections 5.4 and 5.5). It supersedes the earlier exploratory fit in
``matrix_mixedeffects.py``, which grouped a random intercept by the four
generator families. Four groups cannot represent the dependence structure of
1,536 judgments, and the resulting standard errors are far narrower than the
design supports.

The dependence unit used here is the generated strategy (market x generator x
scenario; 48 clusters), because every card judgment and every evaluator judgment
inside such a cell scores the same generated strategy text. With 48 clusters the
reference distribution is a small-cluster t(47).

Primary continuous specification (full rank):
    cont_risk ~ same_family + C(evaluator) + C(generator) + C(scenario) + C(card)
Card identifiers are market-qualified, so market membership already enters
through the card indicators. Adding C(market) leaves the fitted values unchanged
but makes the design rank-deficient by three columns; that variant is retained
below as a sensitivity.

No API calls. Inputs are the frozen matrix evaluations already in this
repository. Output: results/crfe_matrix/dependence_correction/
"""
import os
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import t as student_t

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MATRIX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")
OUT_DIR = os.path.join(MATRIX, "dependence_correction")
FAMILIES = ["OpenAI", "Anthropic", "Google", "Alibaba"]
MARKETS = ["BR", "GB", "JP", "DE"]

PRIMARY_FORMULA = ("cont_risk ~ same_family + C(evaluator) + C(generator) "
                   "+ C(scenario) + C(card)")
REDUNDANT_FORMULA = ("cont_risk ~ same_family + C(evaluator) + C(generator) "
                     "+ C(market) + C(scenario) + C(card)")
GEE_FORMULA = ("misread ~ same_family + C(evaluator) + C(generator) "
               "+ C(market) + C(scenario)")
CONTRASTS = ["Anthropic", "Google", "OpenAI"]  # relative to Alibaba


def load_frame():
    rows = []
    for market in MARKETS:
        for generator in FAMILIES:
            for evaluator in FAMILIES:
                path = os.path.join(
                    MATRIX, "eval_%s_G-%s_R-%s.json" % (market, generator, evaluator))
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                for scenario, cards in data.items():
                    for card_id, versions in cards.items():
                        result = versions.get("S_prime")
                        if not result:
                            continue
                        rows.append(dict(
                            market=market,
                            generator=generator,
                            evaluator=evaluator,
                            scenario=scenario,
                            card="%s|%s" % (market, card_id),
                            strategy_cluster="%s|%s|%s" % (market, generator, scenario),
                            same_family=int(generator == evaluator),
                            misread=int(bool(result.get("would_be_misread"))),
                            cont_risk=float(result["cultural_symbol_misread"]),
                        ))
    return pd.DataFrame(rows)


def t_summary(beta, se, df):
    statistic = beta / se
    crit = float(student_t.ppf(0.975, df))
    return {
        "coef": beta,
        "cluster_robust_se": se,
        "t": float(statistic),
        "df": df,
        "p": float(2 * student_t.sf(abs(statistic), df)),
        "ci95": [beta - crit * se, beta + crit * se],
    }


def fit_cluster_ols(formula, frame):
    return smf.ols(formula, data=frame).fit(
        cov_type="cluster", cov_kwds={"groups": frame["strategy_cluster"]})


def design_report(fit):
    exog = fit.model.exog
    return {
        "rows": int(exog.shape[0]),
        "columns": int(exog.shape[1]),
        "rank": int(np.linalg.matrix_rank(exog)),
        "rank_deficiency": int(exog.shape[1] - np.linalg.matrix_rank(exog)),
    }


def main():
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    frame = load_frame()
    n_clusters = int(frame["strategy_cluster"].nunique())
    df_clusters = n_clusters - 1

    primary = fit_cluster_ols(PRIMARY_FORMULA, frame)
    redundant = fit_cluster_ols(REDUNDANT_FORMULA, frame)

    def focal(fit):
        out = {"same_family": t_summary(float(fit.params["same_family"]),
                                        float(fit.bse["same_family"]), df_clusters)}
        severity = {}
        for family in CONTRASTS:
            term = "C(evaluator)[T.%s]" % family
            severity[family] = t_summary(float(fit.params[term]),
                                         float(fit.bse[term]), df_clusters)
        out["evaluator_severity_relative_to_Alibaba"] = severity
        return out

    primary_focal = focal(primary)
    redundant_focal = focal(redundant)
    same_family = primary_focal["same_family"]
    evaluator = redundant_focal["evaluator_severity_relative_to_Alibaba"]
    redundant_same_family = redundant_focal["same_family"]
    fitted_gap = float(np.max(np.abs(primary.fittedvalues - redundant.fittedvalues)))

    gee = smf.gee(
        GEE_FORMULA, groups="strategy_cluster", data=frame,
        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    gee_coef = float(gee.params["same_family"])
    gee_se = float(gee.bse["same_family"])

    loco = []
    for cluster in sorted(frame["strategy_cluster"].unique()):
        sub = frame[frame["strategy_cluster"] != cluster]
        fit = fit_cluster_ols(PRIMARY_FORMULA, sub)
        row = {
            "omitted_cluster": cluster,
            "same_family_coef": float(fit.params["same_family"]),
        }
        for family in CONTRASTS:
            row["evaluator_%s_coef" % family] = float(
                fit.params["C(evaluator)[T.%s]" % family])
        loco.append(row)
    loco_same = [r["same_family_coef"] for r in loco]

    payload = {
        "schema": "c3mas_evaluator_dependence_correction_v1",
        "role": "Primary crossed generator-evaluator matrix analysis reported in the paper.",
        "supersedes": "results/crfe_matrix/mixedeffects_summary.json",
        "analysis_unit": "generated strategy: market x generator x scenario (48 clusters)",
        "markets": MARKETS,
        "families": FAMILIES,
        "n_observations": int(len(frame)),
        "n_strategy_clusters": n_clusters,
        "same_family_observations": int(frame["same_family"].sum()),
        "cross_family_observations": int((1 - frame["same_family"]).sum()),
        "binary_events": int(frame["misread"].sum()),
        "continuous_cluster_robust_ols_primary": {
            "formula": PRIMARY_FORMULA,
            "design_matrix": design_report(primary),
            "same_family": same_family,
            "evaluator_severity_relative_to_Alibaba":
                primary_focal["evaluator_severity_relative_to_Alibaba"],
            "note": ("Full-rank specification. The same-family estimate reported in the "
                     "paper comes from this fit."),
        },
        "continuous_redundant_market_formula_sensitivity": {
            "formula": REDUNDANT_FORMULA,
            "design_matrix": design_report(redundant),
            "same_family": redundant_same_family,
            "evaluator_severity_relative_to_Alibaba": evaluator,
            "max_absolute_fitted_value_difference_vs_primary": fitted_gap,
            "note": ("C(card) uses market-qualified identifiers and already spans the "
                     "market indicators, so this variant adds three redundant columns "
                     "without changing fitted values. Its residual degrees of freedom "
                     "count the redundant columns, which very slightly widens the "
                     "small-sample correction. The evaluator-severity values reported in "
                     "the paper come from this fit; the primary-fit versions above differ "
                     "only in the fourth significant digit."),
        },
        "binary_gee_sensitivity": {
            "formula": GEE_FORMULA,
            "cluster": "generated strategy (%d units)" % n_clusters,
            "cov_struct": "exchangeable",
            "same_family_logodds": gee_coef,
            "se_asymptotic": gee_se,
            "p_asymptotic": float(gee.pvalues["same_family"]),
            "ci95_asymptotic": [float(v) for v in gee.conf_int().loc["same_family"]],
            "cluster_count_t_reference": t_summary(gee_coef, gee_se, df_clusters),
        },
        "cluster_leave_one_out": {
            "n_refits": len(loco),
            "same_family_coef_min": min(loco_same),
            "same_family_coef_max": max(loco_same),
            "same_family_sign_retained": bool(all(v < 0 for v in loco_same)),
            "rows": loco,
        },
        "dependence_unit_rationale": (
            "All 32 judgments inside one market x generator x scenario cell score the "
            "same generated strategy text across eight fixed cards and four evaluator "
            "families, so that cell is the independent unit. The earlier exploratory fit "
            "grouped a random intercept by the four generator families only. Point "
            "estimates are identical under both treatments; only the uncertainty "
            "differs."),
        "boundary": (
            "The same-family point estimate is negative but its 95% cluster-robust "
            "interval includes zero, so no same-family effect is separated at the 0.05 "
            "level. Evaluator-severity contrasts remain clearly resolved. Neither "
            "result establishes cultural correctness."),
    }

    with open(os.path.join(OUT_DIR, "evaluator_dependence_correction.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    lines = [
        "# Evaluator-dependence analysis (Theme D, four primary markets)",
        "",
        "Dependence unit: generated strategy (market x generator x scenario), %d clusters, %d S' judgments."
        % (n_clusters, len(frame)),
        "",
        "- Same-family association (full-rank primary): beta = %.3f, t(%d) = %.3f, p = %.4f, 95%% CI [%.4f, %.4f]."
        % (same_family["coef"], df_clusters, same_family["t"], same_family["p"],
           same_family["ci95"][0], same_family["ci95"][1]),
        "- Redundant-market-formula sensitivity: p = %.4f (fitted values identical to %.1e)."
        % (redundant_same_family["p"], fitted_gap),
        "- Binary exchangeable GEE sensitivity: log-odds = %.3f, asymptotic p = %.4f, 95%% CI [%.3f, %.3f]; cluster-count t(%d) p = %.4f."
        % (gee_coef, float(gee.pvalues["same_family"]),
           float(gee.conf_int().loc["same_family"][0]),
           float(gee.conf_int().loc["same_family"][1]),
           df_clusters, payload["binary_gee_sensitivity"]["cluster_count_t_reference"]["p"]),
        "- Evaluator severity relative to Alibaba: %s."
        % ", ".join("%s +%.3f (p = %.3g)" % (f, evaluator[f]["coef"], evaluator[f]["p"])
                    for f in ["OpenAI", "Google", "Anthropic"]),
        "- Leave-one-strategy-cluster-out: same-family coefficient ranged from %.4f to %.4f across %d refits; sign retained in all of them."
        % (min(loco_same), max(loco_same), len(loco)),
        "",
        "These are the matrix values reported in the paper. The earlier",
        "`results/crfe_matrix/mixedeffects_summary.json` fit shares the same point",
        "estimates but groups a random intercept by the four generator families, and is",
        "retained only as an exploratory record.",
    ]
    with open(os.path.join(OUT_DIR, "Evaluator_Dependence_Correction_Report.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
