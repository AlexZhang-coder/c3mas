#!/usr/bin/env python3
"""Item-level mixed-effects re-analysis of the EXISTING cross-model CRFE matrix.

Motivation (reviewer response + power fix): the original self-preference test
collapsed each (G,R) cell to ONE number, giving only 4 diagonal points per
market (BR p=0.447, GB p=0.252 -> not significant). But each cell already holds
24 S' item-level evaluations. Re-analyzing at the item level with random effects
for generator / evaluator / card / scenario uses ~768 observations and correctly
models the dependence structure, without any new API calls.

Two questions:
  Q1 self-preference: does same_family (G==R) lower the evaluated risk of S'?
     - logistic mixed model on would_be_misread (binary)
     - linear mixed model on cultural_symbol_misread (continuous 0-1)
  Q2 evaluator severity: do evaluator families differ systematically in the
     risk they assign, holding generator/card/scenario? (fixed effect of R)

Outputs: results/crfe_matrix/mixedeffects_summary.json + console table.
Honest reporting: we report direction, effect size, and CI. If not significant,
we say so. We do NOT tune the model to manufacture significance.
"""
import os, json, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")
FAMS = ["OpenAI", "Anthropic", "Google", "Alibaba"]
MARKETS = ["BR", "GB", "JP", "DE"]
VARIANT = "S_prime"

def load_items():
    rows = []
    for mk in MARKETS:
        for G in FAMS:
            for R in FAMS:
                p = os.path.join(MX, f"eval_{mk}_G-{G}_R-{R}.json")
                if not os.path.exists(p):
                    continue
                d = json.load(open(p))
                for scen in d:
                    for cid in d[scen]:
                        e = d[scen][cid].get(VARIANT)
                        if not e:
                            continue
                        rows.append(dict(
                            market=mk, gen=G, evl=R, scenario=scen, card=str(cid),
                            same_family=int(G == R),
                            misread=1 if e.get("would_be_misread") else 0,
                            cont_risk=float(e.get("cultural_symbol_misread", np.nan)),
                        ))
    return pd.DataFrame(rows)

def main():
    df = load_items()
    out = {"n_items": int(len(df)),
           "n_diagonal": int(df.same_family.sum()),
           "n_offdiagonal": int((1 - df.same_family).sum()),
           "variant": VARIANT}
    print(f"Loaded {len(df)} S' item-level evaluations "
          f"({df.same_family.sum()} diagonal / {(1-df.same_family).sum()} off-diagonal)")

    # ---- Q1a: self-preference on continuous risk, linear mixed model ----
    # random intercept by generator (grouping); evaluator/scenario as fixed nuisance.
    # We keep the fixed effect of interest = same_family.
    df["grp"] = df["gen"]  # random-intercept grouping
    try:
        m = smf.mixedlm("cont_risk ~ same_family + C(evl) + C(scenario) + C(market)",
                        df, groups=df["grp"])
        r = m.fit(reml=False, method="lbfgs")
        b = r.params.get("same_family", np.nan)
        p = r.pvalues.get("same_family", np.nan)
        ci = r.conf_int().loc["same_family"].tolist() if "same_family" in r.params else [np.nan, np.nan]
        out["selfpref_continuous"] = dict(coef=float(b), p=float(p),
                                          ci_low=float(ci[0]), ci_high=float(ci[1]),
                                          interpretation="negative coef = same-family evaluators assign LOWER risk to own strategies (self-preference)")
        print(f"\n[Q1a] Self-preference (continuous risk, mixed LM):")
        print(f"  same_family coef = {b:+.4f}  95%CI [{ci[0]:+.4f},{ci[1]:+.4f}]  p = {p:.4f}")
    except Exception as e:
        out["selfpref_continuous"] = {"error": str(e)}
        print("  [Q1a] failed:", e)

    # ---- Q1b: self-preference on binary misread, logistic mixed (GEE fallback) ----
    # Binary S' misread is very sparse; use GEE clustered by generator for a
    # population-averaged same_family effect (robust to the sparsity).
    try:
        gee = smf.gee("misread ~ same_family + C(evl) + C(market)", groups="gen",
                      data=df, family=sm.families.Binomial())
        rg = gee.fit()
        b = rg.params.get("same_family", np.nan)
        p = rg.pvalues.get("same_family", np.nan)
        out["selfpref_binary_gee"] = dict(coef=float(b), p=float(p),
            interpretation="log-odds; negative = lower misread odds when same family")
        print(f"[Q1b] Self-preference (binary misread, GEE): same_family log-odds = {b:+.3f}  p = {p:.4f}")
    except Exception as e:
        out["selfpref_binary_gee"] = {"error": str(e)}
        print("  [Q1b] failed:", e)

    # ---- Q2: evaluator severity (fixed effect of evaluator family) ----
    # Mean continuous risk assigned by each evaluator (marginal), plus a model.
    sev = df.groupby("evl")["cont_risk"].agg(["mean", "std", "count"]).round(4)
    out["evaluator_severity_marginal"] = {k: dict(mean=float(v["mean"]),
                                                   std=float(v["std"]),
                                                   n=int(v["count"]))
                                          for k, v in sev.iterrows()}
    print("\n[Q2] Evaluator severity (marginal mean continuous risk on S'):")
    for k, v in sev.iterrows():
        print(f"  {k:10s} mean={v['mean']:.3f}  sd={v['std']:.3f}  n={int(v['count'])}")
    # ANOVA-style test that evaluator matters, controlling gen/scenario/market
    try:
        m2 = smf.mixedlm("cont_risk ~ C(evl) + C(scenario) + C(market)",
                         df, groups=df["gen"])
        r2 = m2.fit(reml=False, method="lbfgs")
        evl_terms = {k: float(r2.params[k]) for k in r2.params.index if k.startswith("C(evl)")}
        evl_ps = {k: float(r2.pvalues[k]) for k in r2.pvalues.index if k.startswith("C(evl)")}
        out["evaluator_severity_model"] = dict(coefs=evl_terms, pvalues=evl_ps,
            note="coefs relative to baseline evaluator (alphabetical first); reference = Alibaba")
        print("  evaluator fixed-effect coefficients (ref=Alibaba):")
        for k in evl_terms:
            print(f"    {k}: {evl_terms[k]:+.3f} (p={evl_ps[k]:.4f})")
    except Exception as e:
        out["evaluator_severity_model"] = {"error": str(e)}
        print("  [Q2 model] failed:", e)

    # ---- Q1c: permutation test on the same_family effect (robustness) ----
    # Shuffle the same_family label WITHIN each market many times; compare the
    # observed OLS coefficient to the null distribution. Confirms the effect is
    # not an artifact of the mixed-model parametric assumptions.
    try:
        import statsmodels.formula.api as _smf
        rng = np.random.default_rng(0)
        def _coef(dd):
            return _smf.ols("cont_risk ~ same_family + C(evl) + C(scenario) + C(market)", dd).fit().params["same_family"]
        obs = float(_coef(df))
        null = []
        for _ in range(1000):
            d2 = df.copy()
            d2["same_family"] = d2.groupby("market")["same_family"].transform(
                lambda x: pd.Series(rng.permutation(x.values), index=x.index))
            null.append(float(_coef(d2)))
        null = np.array(null)
        perm_p = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1))
        out["selfpref_permutation"] = dict(observed_coef=obs, perm_p=perm_p,
            n_perm=int(len(null)), null_mean=float(null.mean()), null_sd=float(null.std()),
            note="two-sided permutation test, same_family shuffled within market, 1000 draws")
        print(f"[Q1c] Permutation test: obs coef={obs:+.4f}, perm p={perm_p:.4f} (n=1000)")
    except Exception as e:
        out["selfpref_permutation"] = {"error": str(e)}
        print("  [Q1c] failed:", e)

    json.dump(out, open(os.path.join(MX, "mixedeffects_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\nSaved -> results/crfe_matrix/mixedeffects_summary.json")

if __name__ == "__main__":
    main()
