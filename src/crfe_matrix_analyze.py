#!/usr/bin/env python3
"""Cross-model CRFE matrix analysis (paper Table 8 + 5.6 findings).

For each (market, G, R) cell: misread rate on S' (deployed, reviewed strategy),
using would_be_misread. Also continuous cultural_symbol_misread.

Key outputs:
- misread-rate matrix per market (G rows x R cols)
- self-preference: diagonal (G==R) vs off-diagonal mean misread + paired t-test
- cross-evaluator agreement Kendall's W over the off-diagonal evaluators'
  risk rankings of the (G,scenario,card) strategies
- aggregation: median (main) and trimmed mean (sensitivity)

Outputs: results/crfe_matrix/matrix_summary.json + matrix_misread_{MK}.csv
"""
import os, json, itertools
import numpy as np
from scipy.stats import ttest_rel

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")
MARKETS = ["BR", "GB", "JP", "DE"]
FAMS = ["OpenAI", "Anthropic", "Google", "Alibaba"]
VARIANT = "S_prime"   # evaluate the deployed (reviewed) strategy

def cell_path(mk, G, R):
    return os.path.join(MX, f"eval_{mk}_G-{G}_R-{R}.json")

def cell_records(mk, G, R):
    """Return list of (scenario, card_id, misread_bool, cont_risk) for VARIANT."""
    d = json.load(open(cell_path(mk, G, R)))
    recs = []
    for scen in d:
        for cid in d[scen]:
            e = d[scen][cid].get(VARIANT)
            if e:
                recs.append((scen, cid,
                             1 if e.get("would_be_misread") else 0,
                             float(e.get("cultural_symbol_misread", np.nan))))
    return recs

def misread_rate(mk, G, R):
    recs = cell_records(mk, G, R)
    if not recs: return np.nan
    return 100.0 * np.mean([r[2] for r in recs])

def cont_risk(mk, G, R):
    recs = cell_records(mk, G, R)
    return float(np.nanmean([r[3] for r in recs])) if recs else np.nan

def cont_risk_variant(mk, G, R, variant):
    d = json.load(open(cell_path(mk, G, R)))
    vals = [float(d[s][c][variant]["cultural_symbol_misread"])
            for s in d for c in d[s] if variant in d[s][c]]
    return float(np.nanmean(vals)) if vals else np.nan

def kendall_w(rankings):
    """rankings: list of rank-vectors (one per rater) over same items. Returns W."""
    R = np.array(rankings, float)  # raters x items
    m, n = R.shape
    if m < 2 or n < 2: return np.nan
    col_sum = R.sum(axis=0)
    S = np.sum((col_sum - col_sum.mean())**2)
    # correction not accounting ties (approx)
    W = 12*S / (m**2 * (n**3 - n))
    return float(W)

def main():
    summary = {"variant": VARIANT, "per_market": {}}
    for mk in MARKETS:
        # misread matrix
        M = np.array([[misread_rate(mk, G, R) for R in FAMS] for G in FAMS])
        C = np.array([[cont_risk(mk, G, R) for R in FAMS] for G in FAMS])
        # save csv
        import csv
        with open(os.path.join(MX, f"matrix_misread_{mk}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["G\\R"]+FAMS)
            for i, G in enumerate(FAMS):
                w.writerow([G]+[f"{M[i,j]:.1f}" for j in range(len(FAMS))])
        diag = [M[i, i] for i in range(len(FAMS))]
        off = [M[i, j] for i in range(len(FAMS)) for j in range(len(FAMS)) if i != j]
        # paired diag vs off (per generator: diag_i vs mean off-diag_i)
        off_by_gen = [np.mean([M[i, j] for j in range(len(FAMS)) if j != i]) for i in range(len(FAMS))]
        try:
            t_stat, t_p = ttest_rel(diag, off_by_gen)
        except Exception:
            t_stat, t_p = np.nan, np.nan
        # cross-evaluator agreement (paper 5.6 Kendall's W): do the evaluator
        # families AGREE on ranking generators by the risk of their strategies?
        # Cont-risk on S (unlocalized, more variance). rank generators per evaluator.
        from scipy.stats import rankdata
        Cs = np.array([[cont_risk_variant(mk, G, R, "S") for R in FAMS] for G in FAMS])
        rank_by_eval = [rankdata(Cs[:, j]) for j in range(len(FAMS))]  # per evaluator
        rr = np.array(rank_by_eval)  # evaluators x generators
        W = kendall_w(rr)
        summary["per_market"][mk] = dict(
            misread_matrix={FAMS[i]: {FAMS[j]: float(M[i, j]) for j in range(len(FAMS))} for i in range(len(FAMS))},
            diag_mean=float(np.mean(diag)), offdiag_mean=float(np.mean(off)),
            self_pref_gap=float(np.mean(off) - np.mean(diag)),
            selfpref_t=float(t_stat), selfpref_p=float(t_p),
            offdiag_median=float(np.median(off)),
            offdiag_trimmed_mean=float(np.mean(sorted(off)[1:-1])) if len(off) > 2 else float(np.mean(off)),
            kendall_w_offdiag=W,
            cont_risk_diag=float(np.nanmean(np.diag(C))),
            cont_risk_off=float(np.nanmean([C[i,j] for i in range(len(FAMS)) for j in range(len(FAMS)) if i!=j])))
    # pooled self-preference across markets
    all_diag = [summary["per_market"][mk]["diag_mean"] for mk in MARKETS]
    all_off = [summary["per_market"][mk]["offdiag_mean"] for mk in MARKETS]
    summary["pooled_diag_mean"] = float(np.mean(all_diag))
    summary["pooled_offdiag_mean"] = float(np.mean(all_off))
    summary["pooled_selfpref_gap"] = float(np.mean(all_off) - np.mean(all_diag))
    json.dump(summary, open(os.path.join(MX, "matrix_summary.json"), "w"),
              ensure_ascii=False, indent=2)
    for mk in MARKETS:
        s = summary["per_market"][mk]
        print(f"{mk}: diag(self)={s['diag_mean']:.1f}% off(cross)={s['offdiag_mean']:.1f}% "
              f"self-pref gap={s['self_pref_gap']:+.1f}pp (p={s['selfpref_p']:.3f}) "
              f"Kendall W={s['kendall_w_offdiag']:.3f}")
    print(f"POOLED self-pref: diag={summary['pooled_diag_mean']:.1f}% "
          f"off={summary['pooled_offdiag_mean']:.1f}% gap={summary['pooled_selfpref_gap']:+.1f}pp")

if __name__ == "__main__":
    main()
