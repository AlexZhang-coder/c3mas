#!/usr/bin/env python3
"""CPAC cross-market comparability (paper Table 3 + dimension distribution).

Uses the stage-2 base run (run 0) per market.

(A) Before alignment: pairwise Top-5 RAW-label Jaccard between markets
    (expected ~0 -> demonstrates 'markets are natively incomparable').
(B) After alignment: each market's share-weighted distribution over the 8
    high-level dimensions; chi-square test of independence across markets;
    report each market's dominant dimensions.
Outputs: results/stage4/crossmarket_jaccard.csv, dimension_distribution.csv,
         crossmarket_summary.json
"""
import os, json, itertools
import numpy as np
import cpac_config as C

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2 = os.path.join(BASE, "c3mas", "results", "stage2")
S1 = os.path.join(BASE, "c3mas", "results", "stage1")
S4 = os.path.join(BASE, "c3mas", "results", "stage4")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]

def norm(s): return " ".join(str(s).strip().lower().replace("_"," ").replace("-"," ").split())

def load_base(mk):
    return json.load(open(os.path.join(S2, f"{mk}_personas.json")))

def market_top5_raw(mk):
    import pandas as pd
    personas = {d["cluster"]: d["persona"] for d in load_base(mk)}
    summ = pd.read_csv(os.path.join(S1, f"{mk}_cluster_summary.csv"))
    w = {}
    for _, row in summ.iterrows():
        c = int(row["cluster"]); share = float(row["share"])
        for t in personas.get(c, {}).get("dynamic_persona_tags", []):
            lab = norm(t); w[lab] = w.get(lab, 0.0) + share
    return [l for l,_ in sorted(w.items(), key=lambda x:-x[1])[:5]]

def market_dim_dist(mk):
    import pandas as pd
    personas = {d["cluster"]: d["persona"] for d in load_base(mk)}
    summ = pd.read_csv(os.path.join(S1, f"{mk}_cluster_summary.csv"))
    agg = {d: 0.0 for d in C.HIGH_LEVEL_DIMS}
    for _, row in summ.iterrows():
        c = int(row["cluster"]); share = float(row["share"])
        ds = personas.get(c, {}).get("dimension_scores", {})
        for d, v in ds.items():
            if d in agg:
                try: agg[d] += share * float(v)
                except (TypeError, ValueError): pass
    tot = sum(agg.values()) or 1.0
    return {d: agg[d]/tot for d in C.HIGH_LEVEL_DIMS}  # normalized distribution

def jaccard(a,b):
    A,B=set(a),set(b)
    return len(A&B)/len(A|B) if (A or B) else 1.0

def main():
    os.makedirs(S4, exist_ok=True)
    # (A) cross-market raw Top-5 Jaccard
    tops = {m: market_top5_raw(m) for m in MARKETS}
    import csv
    with open(os.path.join(S4, "crossmarket_jaccard.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["market"]+MARKETS)
        for mi in MARKETS:
            w.writerow([mi]+[f"{jaccard(tops[mi],tops[mj]):.3f}" for mj in MARKETS])
    offdiag = [jaccard(tops[a],tops[b]) for a,b in itertools.combinations(MARKETS,2)]
    # (B) dimension distributions
    dists = {m: market_dim_dist(m) for m in MARKETS}
    with open(os.path.join(S4, "dimension_distribution.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dimension"]+MARKETS)
        for d in C.HIGH_LEVEL_DIMS:
            w.writerow([d]+[f"{dists[m][d]:.4f}" for m in MARKETS])
    # chi-square across markets (contingency: dims x markets, using share-weighted mass)
    from scipy.stats import chi2_contingency
    table = np.array([[dists[m][d] for m in MARKETS] for d in C.HIGH_LEVEL_DIMS])
    # scale to pseudo-counts by market cleaned size for a meaningful test
    sizes = {}
    import pandas as pd
    for m in MARKETS:
        sizes[m] = len(pd.read_csv(os.path.join(BASE,"clean",f"{m}_clean.csv")))
    counts = np.array([[dists[m][d]*sizes[m] for m in MARKETS] for d in C.HIGH_LEVEL_DIMS])
    chi2, p, dof, _ = chi2_contingency(counts)
    # dominant dims per market
    dom = {m: sorted(dists[m].items(), key=lambda x:-x[1])[:3] for m in MARKETS}
    summary = dict(
        crossmarket_raw_jaccard_offdiag_mean=float(np.mean(offdiag)),
        crossmarket_raw_jaccard_max=float(np.max(offdiag)),
        chi2=float(chi2), chi2_p=float(p), dof=int(dof),
        dominant_dims={m:[(d,round(v,3)) for d,v in dom[m]] for m in MARKETS})
    json.dump(summary, open(os.path.join(S4,"crossmarket_summary.json"),"w"),
              ensure_ascii=False, indent=2)
    print("cross-market RAW Top-5 Jaccard: mean=%.3f max=%.3f"%(
        np.mean(offdiag), np.max(offdiag)))
    print("dimension chi-square: chi2=%.1f p=%.2e dof=%d"%(chi2,p,dof))
    for m in MARKETS:
        print(f"  {m} dominant:", [(d,round(v,3)) for d,v in dom[m]])

if __name__ == "__main__":
    main()
