#!/usr/bin/env python3
"""Experiment C (relay-free core): mixed-effects re-analysis of the EXISTING
CRFE main result, addressing Reviewer 2's "effective N << 180" critique.

The headline 43.3%->0.6% used McNemar on 180 pairs, but those pairs share only
3 scenario templates per market -> scenario-level dependence inflates apparent N.
Here we model that dependence explicitly:
  - item-level data: market x scenario x card x variant (S vs S')
  - fixed effect: variant (S' vs S) -- the review effect
  - random intercepts: scenario, card (nested structure), market as fixed
This gives a review effect estimate that ACCOUNTS FOR the shared-scenario
dependence, so the reduction is not overstated by treating pairs as independent.

Also reports an ICC-style variance decomposition (how much variance sits at the
scenario level) to quantify the dependence Reviewer 2 flagged.

No new API calls. Output: results/crfe/mixedeffects_summary.json
"""
import os, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["GB", "BR", "JP", "DE"]  # 4 main markets (exclude auxiliary TH)

def load():
    rows = []
    for mk in MARKETS:
        d = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
        for scen in d:
            for cid in d[scen]:
                for variant in ("S", "S_prime"):
                    e = d[scen][cid].get(variant)
                    if not e:
                        continue
                    rows.append(dict(
                        market=mk, scenario=scen, card=str(cid),
                        variant=variant, is_reviewed=1 if variant == "S_prime" else 0,
                        misread=1 if e.get("would_be_misread") else 0,
                        cont_risk=float(e.get("cultural_symbol_misread", np.nan)),
                    ))
    return pd.DataFrame(rows)

def main():
    df = load()
    out = {"n_obs": int(len(df)), "n_markets": df.market.nunique(),
           "n_scenarios_per_market": int(df.groupby("market")["scenario"].nunique().mean()),
           "markets": MARKETS}
    print(f"Loaded {len(df)} item-level evals "
          f"({df.scenario.nunique()} scenarios x {df.card.nunique()} cards x {df.market.nunique()} markets x 2 variants)")

    # ---- naive (ignoring dependence): pooled misread rates ----
    for v, name in [(0, "S"), (1, "S_prime")]:
        sub = df[df.is_reviewed == v]
        print(f"  {name:8s} misread rate = {sub.misread.mean()*100:.1f}%  (n={len(sub)})")
    out["naive_misread_S"] = float(df[df.is_reviewed == 0].misread.mean())
    out["naive_misread_Sp"] = float(df[df.is_reviewed == 1].misread.mean())

    # ---- mixed-effects on continuous risk: variant fixed, scenario random ----
    # (linear mixed model; scenario as random intercept, market as fixed control)
    try:
        m = smf.mixedlm("cont_risk ~ is_reviewed + C(market)", df,
                        groups=df["scenario"])
        r = m.fit(reml=False, method="lbfgs")
        b = float(r.params["is_reviewed"]); p = float(r.pvalues["is_reviewed"])
        ci = r.conf_int().loc["is_reviewed"].tolist()
        # variance decomposition: scenario-level vs residual
        grp_var = float(r.cov_re.iloc[0, 0]) if r.cov_re is not None else float("nan")
        resid_var = float(r.scale)
        icc = grp_var / (grp_var + resid_var) if (grp_var + resid_var) > 0 else float("nan")
        out["mixed_continuous"] = dict(review_coef=b, p=p, ci_low=float(ci[0]), ci_high=float(ci[1]),
                                       scenario_var=grp_var, resid_var=resid_var, scenario_icc=icc)
        print(f"\n[continuous risk] review effect (S'-S) = {b:+.4f} 95%CI[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.2e}")
        print(f"  scenario-level ICC = {icc:.3f} (share of variance at scenario level -- the dependence R2 flagged)")
    except Exception as e:
        out["mixed_continuous"] = {"error": str(e)}
        print("  [continuous] failed:", e)

    # ---- binary misread via GEE clustered by scenario (accounts for dependence) ----
    try:
        gee = smf.gee("misread ~ is_reviewed + C(market)", groups="scenario",
                      data=df, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable())
        rg = gee.fit()
        b = float(rg.params["is_reviewed"]); p = float(rg.pvalues["is_reviewed"])
        # odds ratio
        orr = float(np.exp(b))
        out["gee_binary"] = dict(review_logodds=b, odds_ratio=orr, p=p,
            note="clustered by scenario -> robust to shared-scenario dependence")
        print(f"[binary misread] review log-odds = {b:+.3f} (OR={orr:.3f}) p={p:.2e} "
              f"(GEE clustered by scenario)")
    except Exception as e:
        out["gee_binary"] = {"error": str(e)}
        print("  [binary GEE] failed:", e)

    # ---- scenario-collapsed test: mean per scenario, paired (most conservative) ----
    # This is the "effective N = n_scenarios" extreme Reviewer 2 implies.
    try:
        agg = df.groupby(["market", "scenario", "is_reviewed"])["misread"].mean().reset_index()
        piv = agg.pivot_table(index=["market", "scenario"], columns="is_reviewed", values="misread")
        piv = piv.dropna()
        from scipy.stats import wilcoxon
        w, wp = wilcoxon(piv[0], piv[1])
        out["scenario_collapsed"] = dict(n_units=int(len(piv)),
            mean_S=float(piv[0].mean()), mean_Sp=float(piv[1].mean()), wilcoxon_p=float(wp))
        print(f"[conservative: scenario-collapsed] n={len(piv)} units, "
              f"S={piv[0].mean()*100:.1f}% -> S'={piv[1].mean()*100:.1f}%, Wilcoxon p={wp:.4f}")
    except Exception as e:
        out["scenario_collapsed"] = {"error": str(e)}
        print("  [scenario-collapsed] failed:", e)

    json.dump(out, open(os.path.join(CR, "mixedeffects_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\nSaved -> results/crfe/mixedeffects_summary.json")

if __name__ == "__main__":
    main()
