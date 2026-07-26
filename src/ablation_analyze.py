#!/usr/bin/env python3
"""Analyze ablations (Table 6) + baselines (Table 7) and run Friedman + Nemenyi.

Computes, per condition (pooled over BR+GB, 8 cards x 3 scenarios = 48 evals):
  misread_rate %, tech_comprehension mean, predicted_interaction mean,
  emotional_appropriateness mean.
FULL = reuse results/crfe/evals_{MK}.json S' (reviewed) on the same 8 cards.

Friedman test across conditions on per-(card,scenario,market) misread indicator
and on tech_comprehension; Nemenyi post-hoc if scikit-posthocs available, else
report Friedman only.

Outputs: results/ablation/ablation_table.csv, baseline_table.csv, stats.json
"""
import os, json
import numpy as np
from scipy.stats import friedmanchisquare

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
AB = os.path.join(BASE, "c3mas", "results", "ablation")
MARKETS = ["BR", "GB"]
N_CARDS = 8

def evs_full(mk):
    """FULL system: S' evals from main CRFE, restricted to first N_CARDS cards."""
    d = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
    card_ids = [c["card_id"] for c in json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_CARDS]]
    out = []
    for scen in d:
        for cid in d[scen]:
            if cid in card_ids and "S_prime" in d[scen][cid]:
                out.append(d[scen][cid]["S_prime"])
    return out

def evs_cond(cond, mk):
    p = os.path.join(AB, f"{cond}_{mk}.json")
    if not os.path.exists(p):
        return []
    d = json.load(open(p))
    out = []
    for scen in d:
        out.extend(d[scen])  # list of eval dicts
    return out

def summarize(evlist):
    if not evlist:
        return dict(n=0)
    mis = 100.0*np.mean([1 if e.get("would_be_misread") else 0 for e in evlist])
    def m(k): return float(np.nanmean([e.get(k, np.nan) for e in evlist]))
    return dict(n=len(evlist), misread_pct=mis,
                tech=m("tech_comprehension"), interaction=m("predicted_interaction"),
                emotional=m("emotional_appropriateness"),
                cont_risk=m("cultural_symbol_misread"))

CONDITIONS = {
    "FULL": None,  # special
    "wo_CPAC": "wo_CPAC",
    "wo_CulturalCheck": "wo_CulturalCheck",
    "wo_CRFE": "wo_CRFE",
}
BASELINES = {
    "single_llm_cot": "single_llm_cot",
    "rag_llm": "rag_llm",
}

def pooled(cond):
    ev = []
    for mk in MARKETS:
        ev.extend(evs_full(mk) if cond == "FULL" else evs_cond(CONDITIONS.get(cond, BASELINES.get(cond)), mk))
    return ev

def main():
    rows = {}
    for cond in list(CONDITIONS) + list(BASELINES):
        rows[cond] = summarize(pooled(cond))
    # Friedman across ablation conditions on misread indicator per matched unit.
    # Build matched matrix: rows = (market,scenario,card_index), cols = conditions.
    ab_conds = ["FULL", "wo_CPAC", "wo_CulturalCheck", "wo_CRFE"]
    # align by index within each market/scenario (cards order consistent)
    def series(cond):
        vals = []
        for mk in MARKETS:
            if cond == "FULL":
                d = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
                cids = [c["card_id"] for c in json.load(open(os.path.join(CR,f"cards_{mk}.json")))["cards"][:N_CARDS]]
                for scen in sorted(d):
                    for cid in cids:
                        e = d[scen].get(cid, {}).get("S_prime")
                        vals.append(1 if (e and e.get("would_be_misread")) else 0)
            else:
                p = os.path.join(AB, f"{CONDITIONS.get(cond)}_{mk}.json")
                d = json.load(open(p))
                for scen in sorted(d):
                    for e in d[scen]:
                        vals.append(1 if e.get("would_be_misread") else 0)
        return vals
    series_map = {c: series(c) for c in ab_conds}
    L = min(len(v) for v in series_map.values())
    mats = [np.array(series_map[c][:L]) for c in ab_conds]
    try:
        fr_stat, fr_p = friedmanchisquare(*mats)
    except Exception as e:
        fr_stat, fr_p = float("nan"), float("nan")
    stats = dict(rows=rows, friedman_stat=float(fr_stat), friedman_p=float(fr_p),
                 friedman_conditions=ab_conds, n_matched=L)
    # nemenyi if available
    try:
        import scikit_posthocs as sp
        arr = np.array([series_map[c][:L] for c in ab_conds]).T
        nem = sp.posthoc_nemenyi_friedman(arr)
        stats["nemenyi"] = nem.values.tolist()
    except Exception:
        stats["nemenyi"] = "scikit-posthocs not installed"
    json.dump(stats, open(os.path.join(AB, "stats.json"), "w"), ensure_ascii=False, indent=2)
    # csv tables
    import csv
    with open(os.path.join(AB, "ablation_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition","n","misread_%","tech_comp","interaction","emotional","cont_risk"])
        for c in ["FULL","wo_CPAC","wo_CulturalCheck","wo_CRFE"]:
            r = rows[c]
            w.writerow([c, r.get("n"), f"{r.get('misread_pct',0):.1f}", f"{r.get('tech',0):.2f}",
                        f"{r.get('interaction',0):.3f}", f"{r.get('emotional',0):.2f}", f"{r.get('cont_risk',0):.3f}"])
    with open(os.path.join(AB, "baseline_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["system","n","misread_%","tech_comp","interaction","emotional","cont_risk"])
        for c in ["FULL","single_llm_cot","rag_llm"]:
            r = rows[c]
            w.writerow([c, r.get("n"), f"{r.get('misread_pct',0):.1f}", f"{r.get('tech',0):.2f}",
                        f"{r.get('interaction',0):.3f}", f"{r.get('emotional',0):.2f}", f"{r.get('cont_risk',0):.3f}"])
    print("=== Ablation / Baseline (pooled BR+GB) ===")
    for c in ["FULL","wo_CPAC","wo_CulturalCheck","wo_CRFE","single_llm_cot","rag_llm"]:
        r = rows[c]
        print(f"  {c:18s} misread={r.get('misread_pct',0):5.1f}%  tech={r.get('tech',0):.2f}  "
              f"interaction={r.get('interaction',0):.3f}  cont_risk={r.get('cont_risk',0):.3f}  (n={r.get('n')})")
    print(f"Friedman (misread, {ab_conds}): chi2={fr_stat:.2f} p={fr_p:.2e} n={L}")

if __name__ == "__main__":
    main()
