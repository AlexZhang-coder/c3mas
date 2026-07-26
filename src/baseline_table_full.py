#!/usr/bin/env python3
"""Build the full Table 7 (all 6 baselines + FULL) and Table 6 extras.
Pools BR+GB. Friedman across all systems on the continuous risk metric
(binary misread saturates for localized outputs)."""
import os, json
import numpy as np
from scipy.stats import friedmanchisquare

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
AB = os.path.join(BASE, "c3mas", "results", "ablation")
MARKETS = ["BR", "GB"]
N_CARDS = 8

def evs_full(mk):
    d = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
    cids = [c["card_id"] for c in json.load(open(os.path.join(CR,f"cards_{mk}.json")))["cards"][:N_CARDS]]
    out=[]
    for scen in d:
        for cid in d[scen]:
            if cid in cids and "S_prime" in d[scen][cid]:
                out.append(d[scen][cid]["S_prime"])
    return out

def evs_file(name, mk):
    p = os.path.join(AB, f"{name}_{mk}.json")
    if not os.path.exists(p): return []
    d = json.load(open(p)); out=[]
    for scen in d:
        if isinstance(d[scen], list): out.extend(d[scen])
    return out

def summ(ev):
    if not ev: return None
    mis=100*np.mean([1 if e.get("would_be_misread") else 0 for e in ev])
    def m(k): return float(np.nanmean([e.get(k,np.nan) for e in ev]))
    return dict(n=len(ev), misread=mis, cont_risk=m("cultural_symbol_misread"),
                tech=m("tech_comprehension"), interaction=m("predicted_interaction"),
                emotional=m("emotional_appropriateness"), brand=m("brand_trust_impact"))

SYSTEMS = [
    ("C3MAS_full", "full"),
    ("keyword_rule","keyword_rule"),
    ("tfidf_cluster","tfidf_cluster"),
    ("single_llm_cot","single_llm_cot"),
    ("single_llm_schema","single_llm_schema"),
    ("rag_llm","rag_llm"),
    ("camel_mas","camel_mas"),
]

def pooled(name):
    ev=[]
    for mk in MARKETS:
        ev.extend(evs_full(mk) if name=="full" else evs_file(name, mk))
    return ev

def main():
    rows={}
    for disp,name in SYSTEMS:
        rows[disp]=summ(pooled(name))
    # Friedman across systems on continuous risk, matched by (market,scenario,card) index
    def series(name):
        vals=[]
        for mk in MARKETS:
            ev = evs_full(mk) if name=="full" else evs_file(name, mk)
            vals.extend([e.get("cultural_symbol_misread",np.nan) for e in ev])
        return vals
    ser={d:series(n) for d,n in SYSTEMS}
    L=min(len(v) for v in ser.values())
    mats=[np.array(ser[d][:L]) for d,_ in SYSTEMS]
    fr_stat,fr_p=friedmanchisquare(*mats)
    # save
    out=dict(rows=rows, friedman_cont_risk_stat=float(fr_stat), friedman_p=float(fr_p),
             systems=[d for d,_ in SYSTEMS], n_matched=L)
    json.dump(out, open(os.path.join(AB,"table7_full.json"),"w"), ensure_ascii=False, indent=2)
    import csv
    with open(os.path.join(AB,"table7_full.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["system","n","misread_%","cont_risk","tech","interaction","emotional","brand_trust"])
        for d,_ in SYSTEMS:
            r=rows[d]
            if r: w.writerow([d,r["n"],f"{r['misread']:.1f}",f"{r['cont_risk']:.3f}",
                              f"{r['tech']:.2f}",f"{r['interaction']:.3f}",f"{r['emotional']:.2f}",f"{r['brand']:.2f}"])
    print("=== Table 7 (pooled BR+GB, all systems) ===")
    for d,_ in SYSTEMS:
        r=rows[d]
        if r: print(f"  {d:20s} misread={r['misread']:5.1f}%  cont_risk={r['cont_risk']:.3f}  "
                    f"tech={r['tech']:.2f}  interaction={r['interaction']:.3f}")
    print(f"Friedman (cont_risk across {len(SYSTEMS)} systems): chi2={fr_stat:.2f} p={fr_p:.2e} n={L}")

if __name__=="__main__":
    main()
