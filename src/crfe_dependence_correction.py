#!/usr/bin/env python3
"""Theme B (CRFE review checkpoint): cluster-robust re-analysis at the
market x scenario dependence unit.

This script produces the four-primary-market CRFE statistics reported in the
paper (Section 5.2 / Table 4 discussion). It supersedes the earlier
exploratory fit in ``crfe_mixedeffects.py``, which grouped a random intercept
by the three repeated scenario names. Three groups give a boundary variance
estimate (scenario ICC = 0.000), and the resulting standard errors are those of
a model that treats all 288 version-level observations as independent.

The dependence unit used here is the market x scenario strategy unit (12
clusters), because every card judgment within one market x scenario pair is a
judgment of the same generated strategy text. With 12 clusters the reference
distribution is a small-cluster t(11) rather than a normal.

Reported quantities
  * continuous cluster-robust OLS  : beta(S' - S), t(11), p, 95% CI
  * leave-one-cluster-out refits   : coefficient range over the 12 clusters
  * binary exchangeable GEE        : asymptotic sensitivity
  * collapsed 12-unit Wilcoxon     : most conservative check

No API calls. Inputs are the frozen evaluation records already in this
repository. Output: results/crfe/dependence_correction/
"""
import os
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
OUT_DIR = os.path.join(CR, "dependence_correction")
MARKETS = ["GB", "BR", "JP", "DE"]  # 4 primary markets (auxiliary TH excluded)

FORMULA = "cont_risk ~ is_reviewed + C(market)"
GEE_FORMULA = "misread ~ is_reviewed + C(market)"


def load_frame():
    rows = []
    for mk in MARKETS:
        with open(os.path.join(CR, "evals_%s.json" % mk), encoding="utf-8") as fh:
            data = json.load(fh)
        for scenario, cards in data.items():
            for card_id, versions in cards.items():
                for version in ("S", "S_prime"):
                    result = versions.get(version)
                    if not result:
                        continue
                    rows.append(dict(
                        market=mk,
                        scenario=scenario,
                        market_scenario="%s|%s" % (mk, scenario),
                        card=str(card_id),
                        is_reviewed=int(version == "S_prime"),
                        misread=int(bool(result.get("would_be_misread"))),
                        cont_risk=float(result["cultural_symbol_misread"]),
                    ))
    return pd.DataFrame(rows)


def cluster_ols(frame):
    return smf.ols(FORMULA, data=frame).fit(
        cov_type="cluster", cov_kwds={"groups": frame["market_scenario"]})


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


def main():
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    frame = load_frame()
    groups = frame["market_scenario"]
    n_clusters = int(groups.nunique())
    df_small = n_clusters - 1

    ols = cluster_ols(frame)
    beta = float(ols.params["is_reviewed"])
    se = float(ols.bse["is_reviewed"])
    continuous = t_summary(beta, se, df_small)
    continuous["formula"] = FORMULA
    continuous["cluster"] = "market x scenario (%d units)" % n_clusters
    continuous["normal_reference_p_from_statsmodels"] = float(ols.pvalues["is_reviewed"])
    continuous["statsmodels_conf_int"] = [float(v) for v in ols.conf_int().loc["is_reviewed"]]
    continuous["design_matrix"] = {
        "rows": int(ols.model.exog.shape[0]),
        "columns": int(ols.model.exog.shape[1]),
        "rank": int(np.linalg.matrix_rank(ols.model.exog)),
    }

    # leave-one-cluster-out refits
    loco = []
    for cluster in sorted(groups.unique()):
        sub = frame[groups != cluster]
        fit = smf.ols(FORMULA, data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["market_scenario"]})
        loco.append({
            "omitted_cluster": cluster,
            "review_coef": float(fit.params["is_reviewed"]),
            "cluster_robust_se": float(fit.bse["is_reviewed"]),
        })
    loco_coefs = [r["review_coef"] for r in loco]

    gee = smf.gee(
        GEE_FORMULA, groups="market_scenario", data=frame,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    collapsed = (
        frame.groupby(["market", "scenario", "is_reviewed"])["misread"]
        .mean().reset_index()
        .pivot_table(index=["market", "scenario"], columns="is_reviewed", values="misread")
        .dropna()
    )
    w_stat, w_p = wilcoxon(collapsed[0], collapsed[1])

    reviewed = frame[frame["is_reviewed"] == 1]
    reviewed_events = reviewed[reviewed["misread"] == 1]

    payload = {
        "schema": "c3mas_crfe_dependence_correction_v1",
        "role": "Primary four-primary-market CRFE analysis reported in the paper.",
        "supersedes": "results/crfe/mixedeffects_summary.json",
        "analysis_unit": "market x scenario generated strategy (12 clusters)",
        "markets": MARKETS,
        "n_observations": int(len(frame)),
        "n_pairs": int(len(frame) // 2),
        "n_market_scenario_clusters": n_clusters,
        "binary_events": int(frame["misread"].sum()),
        "reviewed_binary_events": int(reviewed_events.shape[0]),
        "reviewed_event_clusters": sorted(reviewed_events["market_scenario"].unique().tolist()),
        "continuous_cluster_robust_ols": continuous,
        "cluster_leave_one_out": {
            "n_refits": len(loco),
            "review_coef_min": min(loco_coefs),
            "review_coef_max": max(loco_coefs),
            "rows": loco,
        },
        "binary_gee_sensitivity": {
            "formula": GEE_FORMULA,
            "cluster": "market x scenario (%d units)" % n_clusters,
            "cov_struct": "exchangeable",
            "review_logodds": float(gee.params["is_reviewed"]),
            "se_asymptotic": float(gee.bse["is_reviewed"]),
            "p_asymptotic": float(gee.pvalues["is_reviewed"]),
            "ci95_asymptotic": [float(v) for v in gee.conf_int().loc["is_reviewed"]],
            "note": ("Exactly one reviewed observation remains positive, so this "
                     "asymptotic fit is near-separated and is reported only as a "
                     "sensitivity."),
        },
        "collapsed_unit_wilcoxon": {
            "n_units": int(len(collapsed)),
            "mean_S": float(collapsed[0].mean()),
            "mean_S_prime": float(collapsed[1].mean()),
            "statistic": float(w_stat),
            "p": float(w_p),
        },
        "dependence_unit_rationale": (
            "All twelve card judgments inside one market x scenario pair evaluate the "
            "same generated strategy text, so that pair is the independent unit. The "
            "earlier exploratory fit grouped a random intercept by the three scenario "
            "names; with only three groups the variance component is estimated at its "
            "boundary and the resulting standard errors correspond to independent "
            "observations. Point estimates are identical under both treatments; only "
            "the uncertainty differs."),
    }

    with open(os.path.join(OUT_DIR, "crfe_dependence_correction.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    lines = [
        "# CRFE dependence-unit analysis (Theme B, four primary markets)",
        "",
        "Dependence unit: market x scenario generated strategy, %d clusters, %d version-level observations."
        % (n_clusters, len(frame)),
        "",
        "- Continuous risk: beta(S'-S) = %.3f, cluster-robust SE = %.3f, t(%d) = %.2f, p = %.3g, 95%% CI [%.3f, %.3f]."
        % (beta, se, df_small, continuous["t"], continuous["p"],
           continuous["ci95"][0], continuous["ci95"][1]),
        "- Leave-one-cluster-out: review coefficient ranged from %.3f to %.3f across %d refits."
        % (min(loco_coefs), max(loco_coefs), len(loco)),
        "- Binary exchangeable GEE sensitivity: log-odds = %.2f, asymptotic p = %.3g."
        % (float(gee.params["is_reviewed"]), float(gee.pvalues["is_reviewed"])),
        "- Collapsed %d-unit Wilcoxon: %.1f%% -> %.1f%%, p = %.6f."
        % (len(collapsed), collapsed[0].mean() * 100, collapsed[1].mean() * 100, w_p),
        "",
        "These are the four-primary-market values reported in the paper. The earlier",
        "`results/crfe/mixedeffects_summary.json` fit shares the same point estimate but",
        "reports normal-reference intervals from a three-group random-intercept model,",
        "and is retained only as an exploratory record.",
    ]
    with open(os.path.join(OUT_DIR, "CRFE_Dependence_Correction_Report.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
