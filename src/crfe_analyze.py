#!/usr/bin/env python3
"""CRFE analysis (paper Table 5): paired S vs S' comparison.

misread rate = fraction of (card,scenario) evaluations with would_be_misread=True.
Paired unit = one (scenario, card): compare S vs S'.
- McNemar test on would_be_misread (S vs S').
- Wilcoxon signed-rank on tech_comprehension.
- Paired t / Wilcoxon on predicted_interaction and other Likert dims.
- Bootstrap 95% CI on the misread-rate reduction.

Outputs: results/crfe/table5_summary.csv, crfe_main.json
"""
import os, json, sys
import numpy as np
import crfe_config as CF

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
B = 10000
SEED = 42

def load(mk):
    return json.load(open(os.path.join(CR, f"evals_{mk}.json")))

def collect(mk):
    d = load(mk)
    rows = []  # per (scenario,card): dict of S and Sp scores
    for scen in d:
        for cid in d[scen]:
            e = d[scen][cid]
            if "S" in e and "S_prime" in e:
                rows.append((scen, cid, e["S"], e["S_prime"]))
    return rows

def boot_ci_diff(paired_s, paired_sp, B=B, seed=SEED):
    """bootstrap CI for mean(sp - s)."""
    s = np.array(paired_s, float); sp = np.array(paired_sp, float)
    diff = sp - s
    rng = np.random.RandomState(seed)
    means = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(B)]
    return float(diff.mean()), float(np.percentile(means,2.5)), float(np.percentile(means,97.5))

def mcnemar(b, c):
    """b = S-misread & S'-ok ; c = S-ok & S'-misread. Exact-ish with continuity."""
    from scipy.stats import chi2
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1)**2 / (b + c)
    p = float(chi2.sf(stat, 1))
    return float(stat), p

def analyze_market(mk):
    rows = collect(mk)
    S_mis = [1 if r[2].get("would_be_misread") else 0 for r in rows]
    Sp_mis = [1 if r[3].get("would_be_misread") else 0 for r in rows]
    n = len(rows)
    mis_S = 100.0*sum(S_mis)/n
    mis_Sp = 100.0*sum(Sp_mis)/n
    b = sum(1 for i in range(n) if S_mis[i]==1 and Sp_mis[i]==0)
    c = sum(1 for i in range(n) if S_mis[i]==0 and Sp_mis[i]==1)
    stat, p = mcnemar(b, c)
    # misread rate reduction bootstrap (paired on 0/1)
    m_red, lo, hi = boot_ci_diff(S_mis, Sp_mis)  # sp - s (negative = improvement)
    red_pp = -(m_red*100); lo_pp=-(hi*100); hi_pp=-(lo*100)
    # Likert dims
    def arr(key, variant): return [r[variant].get(key) for r in rows]
    from scipy.stats import wilcoxon, ttest_rel
    dim_stats = {}
    for dim in CF.RISK_DIMS:
        s = np.array([x for x in arr(dim,2)],float)
        sp= np.array([x for x in arr(dim,3)],float)
        try:
            w_p = float(wilcoxon(sp, s, zero_method="wilcox").pvalue)
        except Exception:
            w_p = float("nan")
        dim_stats[dim] = dict(S_mean=float(np.nanmean(s)), Sp_mean=float(np.nanmean(sp)),
                              delta=float(np.nanmean(sp-s)), wilcoxon_p=w_p)
    return dict(market=mk, n_pairs=n,
                misread_S_pct=mis_S, misread_Sp_pct=mis_Sp,
                misread_reduction_pp=red_pp, reduction_ci_pp=[lo_pp,hi_pp],
                mcnemar_b=b, mcnemar_c=c, mcnemar_stat=stat, mcnemar_p=p,
                dims=dim_stats)

def main():
    mks = [a for a in sys.argv[1:] if a in MARKETS] or MARKETS
    res = [analyze_market(m) for m in mks]
    # pooled across markets
    allrows = [r for m in MARKETS for r in collect(m)]
    S_mis=[1 if r[2].get("would_be_misread") else 0 for r in allrows]
    Sp_mis=[1 if r[3].get("would_be_misread") else 0 for r in allrows]
    n=len(allrows)
    pooled = dict(n_pairs=n, misread_S_pct=100*sum(S_mis)/n,
                  misread_Sp_pct=100*sum(Sp_mis)/n)
    b=sum(1 for i in range(n) if S_mis[i]==1 and Sp_mis[i]==0)
    c=sum(1 for i in range(n) if S_mis[i]==0 and Sp_mis[i]==1)
    st,p=mcnemar(b,c); pooled["mcnemar_stat"]=st; pooled["mcnemar_p"]=p
    m_red,lo,hi=boot_ci_diff(S_mis,Sp_mis)
    pooled["misread_reduction_pp"]=-(m_red*100)
    pooled["reduction_ci_pp"]=[-(hi*100),-(lo*100)]
    out = dict(pooled=pooled, per_market=res)
    json.dump(out, open(os.path.join(CR,"crfe_main.json"),"w"), ensure_ascii=False, indent=2)
    # csv
    import csv
    with open(os.path.join(CR,"table5_summary.csv"),"w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["market","n_pairs","misread_S_%","misread_Sp_%","reduction_pp",
                    "mcnemar_p","tech_comp_S","tech_comp_Sp","interaction_S","interaction_Sp"])
        for r in res:
            tc=r["dims"]["tech_comprehension"]; it=r["dims"]["predicted_interaction"]
            w.writerow([r["market"],r["n_pairs"],f"{r['misread_S_pct']:.1f}",
                f"{r['misread_Sp_pct']:.1f}",f"{r['misread_reduction_pp']:.1f}",
                f"{r['mcnemar_p']:.2e}",f"{tc['S_mean']:.2f}",f"{tc['Sp_mean']:.2f}",
                f"{it['S_mean']:.3f}",f"{it['Sp_mean']:.3f}"])
        w.writerow(["POOLED",pooled["n_pairs"],f"{pooled['misread_S_pct']:.1f}",
            f"{pooled['misread_Sp_pct']:.1f}",f"{pooled['misread_reduction_pp']:.1f}",
            f"{pooled['mcnemar_p']:.2e}","","","",""])
    print(f"POOLED misread: {pooled['misread_S_pct']:.1f}% -> {pooled['misread_Sp_pct']:.1f}% "
          f"(reduction {pooled['misread_reduction_pp']:.1f}pp, McNemar p={pooled['mcnemar_p']:.2e})")
    for r in res:
        tc=r["dims"]["tech_comprehension"]
        print(f"  {r['market']}: {r['misread_S_pct']:.1f}->{r['misread_Sp_pct']:.1f}% "
              f"tech {tc['S_mean']:.2f}->{tc['Sp_mean']:.2f} (p={r['mcnemar_p']:.1e})")

if __name__ == "__main__":
    main()
