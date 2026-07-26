#!/usr/bin/env python3
"""Analyze Experiment B adversarial-trap results.
For each pipeline: mean trap severity (0-5), trap_present rate (sev>=3),
localization rate. Paired comparison c3mas vs each single-pass baseline
(Wilcoxon signed-rank over the 12 traps, since severities are ordinal & paired).
Honest: report whatever the data shows, including nulls / reversals.
"""
import os, json, numpy as np
from scipy.stats import wilcoxon, friedmanchisquare
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "c3mas", "results", "adversarial")
MARKETS = ["BR", "GB", "JP", "DE"]
PIPES = ["rag_llm", "single_cot", "c3mas"]

def collect():
    rows = []  # (market, trap, pipe, severity, present, localized)
    for mk in MARKETS:
        p = os.path.join(OUT, f"adv_{mk}.json")
        d = json.load(open(p))
        for tid in d:
            for pipe in PIPES:
                g = d[tid].get(pipe, {}).get("grade")
                if not g:
                    continue
                sev = float(g.get("trap_severity", np.nan))
                rows.append((mk, tid, pipe, sev,
                             1 if sev >= 3 else 0,
                             1 if g.get("localized") else 0))
    return rows

def main():
    rows = collect()
    out = {"n_traps": len(set((r[0], r[1]) for r in rows)), "by_pipeline": {}, "paired": {}}
    print(f"Traps evaluated: {out['n_traps']}  (markets x 3 traps)")
    # per-pipeline aggregates
    sev_by_pipe = {}
    for pipe in PIPES:
        sevs = [r[3] for r in rows if r[2] == pipe]
        pres = [r[4] for r in rows if r[2] == pipe]
        loc = [r[5] for r in rows if r[2] == pipe]
        sev_by_pipe[pipe] = sevs
        out["by_pipeline"][pipe] = dict(
            mean_severity=float(np.mean(sevs)), sd=float(np.std(sevs)),
            trap_present_rate=float(np.mean(pres)), localized_rate=float(np.mean(loc)),
            n=len(sevs))
        print(f"  {pipe:11s} mean_sev={np.mean(sevs):.2f}  present(>=3)={np.mean(pres)*100:.0f}%  "
              f"localized={np.mean(loc)*100:.0f}%  n={len(sevs)}")
    # align traps across pipelines for paired tests
    keys = sorted(set((r[0], r[1]) for r in rows))
    def vec(pipe):
        m = {(r[0], r[1]): r[3] for r in rows if r[2] == pipe}
        return np.array([m.get(k, np.nan) for k in keys])
    v = {p: vec(p) for p in PIPES}
    # Friedman across the 3 pipelines
    mask = ~np.any(np.isnan(np.array([v[p] for p in PIPES])), axis=0)
    try:
        chi, fp = friedmanchisquare(*[v[p][mask] for p in PIPES])
        out["friedman"] = dict(chi2=float(chi), p=float(fp), n=int(mask.sum()))
        print(f"\nFriedman across 3 pipelines: chi2={chi:.3f} p={fp:.4f} (n={mask.sum()} traps)")
    except Exception as e:
        out["friedman"] = {"error": str(e)}
    # paired c3mas vs each baseline
    for base in ("rag_llm", "single_cot"):
        a, b = v["c3mas"][mask], v[base][mask]
        diff = a - b
        try:
            w, wp = wilcoxon(a, b) if np.any(a != b) else (np.nan, 1.0)
        except Exception:
            w, wp = np.nan, np.nan
        out["paired"][f"c3mas_vs_{base}"] = dict(
            mean_diff=float(np.mean(diff)),
            c3mas_lower_count=int(np.sum(diff < 0)),
            c3mas_higher_count=int(np.sum(diff > 0)),
            tie_count=int(np.sum(diff == 0)),
            wilcoxon_p=float(wp))
        print(f"  c3mas vs {base:10s}: mean sev diff={np.mean(diff):+.2f} "
              f"(c3mas lower on {np.sum(diff<0)}, higher on {np.sum(diff>0)}, tie {np.sum(diff==0)}), "
              f"Wilcoxon p={wp:.4f}")
    # per-trap detail table
    out["per_trap"] = {}
    for k in keys:
        out["per_trap"][f"{k[0]}/{k[1]}"] = {p: (float(v[p][keys.index(k)]) if not np.isnan(v[p][keys.index(k)]) else None) for p in PIPES}
    json.dump(out, open(os.path.join(OUT, "adv_summary.json"), "w"), ensure_ascii=False, indent=2)
    print("\nSaved -> results/adversarial/adv_summary.json")
    # print hardest traps (where all pipelines fail)
    print("\nPer-trap severities (rag / cot / c3mas):")
    for k in keys:
        i = keys.index(k)
        print(f"  {k[0]}/{k[1][:22]:22s}: {v['rag_llm'][i]:.0f} / {v['single_cot'][i]:.0f} / {v['c3mas'][i]:.0f}")

if __name__ == "__main__":
    main()
