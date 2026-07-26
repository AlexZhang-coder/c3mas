#!/usr/bin/env python3
"""Analyze LLM-simulated expert & user evaluation (paper 5.7 pre-validation).

- ICC(A,2): inter-expert agreement on an overall score (mean of 6 dims,
  stereotype reverse-coded).
- Expert overall vs CRFE proxy: Spearman rho, Kendall tau (proxy = -cont_risk,
  since lower risk should mean higher expert score).
- User rating vs CRFE proxy interaction: Spearman rho (per market + pooled).
- prefer_revised rate (users preferring S').

Outputs: results/sim_eval/sim_eval_summary.json
"""
import os, json
import numpy as np
from scipy.stats import spearmanr, kendalltau

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(BASE, "c3mas", "results", "sim_eval")

def icc_a2(matrix):
    """ICC(A,2): two-way random, absolute agreement, average of k raters.
    matrix: n_subjects x k_raters."""
    X = np.asarray(matrix, float)
    n, k = X.shape
    grand = X.mean()
    row_m = X.mean(1); col_m = X.mean(0)
    SST = ((X - grand)**2).sum()
    SSR = k*((row_m - grand)**2).sum()      # between subjects
    SSC = n*((col_m - grand)**2).sum()      # between raters
    SSE = SST - SSR - SSC
    MSR = SSR/(n-1); MSC = SSC/(k-1); MSE = SSE/((n-1)*(k-1))
    denom = MSR + (MSC - MSE)/n
    return float((MSR - MSE)/denom) if denom != 0 else float("nan")

def expert_overall(scores):
    """mean of 6 dims, stereotype_risk already 1-5 with 5=good (no reverse needed
    per prompt: 1=high risk,5=no risk)."""
    dims = ["cultural_fit","clarity","tech_comprehension","stereotype_risk",
            "brand_trust","interaction_willingness"]
    vals = [scores.get(d) for d in dims if isinstance(scores.get(d),(int,float))]
    return float(np.mean(vals)) if vals else np.nan

def analyze_expert():
    d = json.load(open(os.path.join(SE, "expert_scores.json")))
    pairs = d["pairs"]
    pids = sorted(pairs)
    experts = sorted({e for p in pairs for e in pairs[p]["scores"]})
    # build subject x rater matrix of overall scores
    M = []
    proxy_cont = []; proxy_mis = []
    expert_mean = []
    for pid in pids:
        row = []
        for e in experts:
            sc = pairs[pid]["scores"].get(e)
            row.append(expert_overall(sc) if sc else np.nan)
        if any(np.isnan(row)):
            continue
        M.append(row)
        expert_mean.append(np.mean(row))
        proxy_cont.append(pairs[pid]["meta"].get("proxy_cont_risk"))
        proxy_mis.append(pairs[pid]["meta"].get("proxy_misread"))
    M = np.array(M)
    icc = icc_a2(M)
    # correlation: expert overall (higher=better) vs proxy risk (higher=worse) -> expect negative;
    # report against -risk so positive = agreement
    em = np.array(expert_mean)
    pc = np.array([x if x is not None else np.nan for x in proxy_cont])
    valid = ~np.isnan(pc)
    rho, prho = spearmanr(em[valid], -pc[valid]) if valid.sum() > 2 else (np.nan, np.nan)
    tau, ptau = kendalltau(em[valid], -pc[valid]) if valid.sum() > 2 else (np.nan, np.nan)
    return dict(n_pairs=len(M), n_experts=len(experts), icc_a2=icc,
                expert_proxy_spearman=float(rho), expert_proxy_spearman_p=float(prho),
                expert_proxy_kendall=float(tau), expert_proxy_kendall_p=float(ptau))

def analyze_user():
    d = json.load(open(os.path.join(SE, "user_scores.json")))
    users = d["users"]
    by_market = {}
    all_u = []; all_p = []
    prefer = []
    for k in users:
        u = users[k]; sc = u.get("score")
        if not sc: continue
        rating = sc.get("interaction_willingness")
        proxy = u.get("proxy_interaction")
        if isinstance(rating,(int,float)) and isinstance(proxy,(int,float)):
            by_market.setdefault(u["market"], ([],[]))
            by_market[u["market"]][0].append(rating)
            by_market[u["market"]][1].append(proxy)
            all_u.append(rating); all_p.append(proxy)
        if isinstance(sc.get("prefer_revised"), bool):
            prefer.append(1 if sc["prefer_revised"] else 0)
    per_mkt = {}
    for mk,(u,p) in by_market.items():
        if len(set(p))>1 and len(u)>2:
            rho,pp = spearmanr(u,p); per_mkt[mk]=float(rho)
        else:
            per_mkt[mk]=None
    pooled_rho, pooled_p = (spearmanr(all_u, all_p) if len(set(all_p))>1 else (np.nan,np.nan))
    return dict(n_user_ratings=len(all_u), prefer_revised_rate=float(np.mean(prefer)) if prefer else None,
                user_proxy_spearman_pooled=float(pooled_rho), pooled_p=float(pooled_p),
                user_proxy_spearman_by_market=per_mkt)

def main():
    exp = analyze_expert(); usr = analyze_user()
    out = dict(note="LLM-SIMULATED pre-validation (experts=Anthropic, users=Google). "
                    "NOT a human study. Real human evaluation is future work.",
               expert=exp, user=usr)
    json.dump(out, open(os.path.join(SE,"sim_eval_summary.json"),"w"), ensure_ascii=False, indent=2)
    print("=== SIMULATED expert (Anthropic) ===")
    print(f"  ICC(A,2) inter-expert = {exp['icc_a2']:.3f}  (n_pairs={exp['n_pairs']}, {exp['n_experts']} experts)")
    print(f"  expert vs proxy: Spearman={exp['expert_proxy_spearman']:.3f} (p={exp['expert_proxy_spearman_p']:.3f}), "
          f"Kendall={exp['expert_proxy_kendall']:.3f}")
    print("=== SIMULATED users (Google) ===")
    print(f"  user vs proxy interaction: pooled Spearman={usr['user_proxy_spearman_pooled']:.3f} (p={usr['pooled_p']:.3f})")
    print(f"  by market: {usr['user_proxy_spearman_by_market']}")
    print(f"  prefer revised (S') rate = {usr['prefer_revised_rate']}")

if __name__ == "__main__":
    main()
