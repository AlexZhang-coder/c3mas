#!/usr/bin/env python3
"""CPAC Stage 4 analysis: label stability before/after calibration.

For each market we have R runs. Each run yields a market-level Top-K label
ranking (labels weighted by cluster share). We measure how stable the Top-5
label set is across runs, in two conditions:

  RAW (no calibration): labels are the raw LLM surface strings, lowercased.
  CALIBRATED: labels mapped through a calibration table that merges
      surface-form variants. The table is built by embedding all distinct
      labels (multilingual MiniLM) and union-merging labels with cosine
      similarity >= TAU into a canonical representative (paper 4.2 stage 3:
      "when cosine similarity >= threshold, judged synonymous, merged").

Stability metric (paper 4.2 stage 4):
  - Top-5 Jaccard between every pair of runs -> mean.
  - Label drift rate between consecutive runs -> mean.
  Bootstrap B=10000 over the pairwise-Jaccard population for 95% CI.
  Calibration gain delta = mean_cal - mean_raw.

Outputs:
  results/stage4/{MK}_stability.json
  results/stage4/stability_summary.csv   (all markets)
  results/stage4/calibration_table_{MK}.json
"""
import os, json, itertools
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S34 = os.path.join(BASE, "c3mas", "results", "stage34")
S4 = os.path.join(BASE, "c3mas", "results", "stage4")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
TAU = 0.75          # synonym merge threshold (paper uses a cosine threshold)
TOPK = 5
B_BOOT = 10000
SEED = 42

_model = None
def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return _model

def norm_label(s):
    return " ".join(str(s).strip().lower().replace("_", " ").replace("-", " ").split())

def market_topk_labels(run, calib=None, k=TOPK):
    """Aggregate labels across clusters weighted by share -> Top-K label set."""
    weight = {}
    for cl in run["clusters"]:
        share = cl.get("share", 0.0)
        for t in cl.get("tags", []):
            lab = norm_label(t)
            if calib is not None:
                lab = calib.get(lab, lab)
            if lab:
                weight[lab] = weight.get(lab, 0.0) + share
    ranked = sorted(weight.items(), key=lambda x: -x[1])
    return [lab for lab, _ in ranked[:k]]

def market_topk_dims(run, k=TOPK):
    """Aggregate the 8 high-level dimension scores across clusters (share-weighted)
    -> Top-K dimensions. This is CPAC's aligned comparable representation."""
    import cpac_config as C
    agg = {d: 0.0 for d in C.HIGH_LEVEL_DIMS}
    for cl in run["clusters"]:
        share = cl.get("share", 0.0)
        for d, v in (cl.get("dim_scores") or {}).items():
            if d in agg:
                try: agg[d] += share * float(v)
                except (TypeError, ValueError): pass
    ranked = sorted(agg.items(), key=lambda x: -x[1])
    return [d for d, _ in ranked[:k]]

def jaccard(a, b):
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)

def build_calibration(runs):
    """Union-merge all distinct raw labels by embedding cosine >= TAU."""
    labels = sorted({norm_label(t) for run in runs for cl in run["clusters"]
                     for t in cl.get("tags", []) if norm_label(t)})
    if not labels:
        return {}
    emb = get_model().encode(labels, normalize_embeddings=True)
    n = len(labels)
    # union-find
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    sims = emb @ emb.T
    for i in range(n):
        for j in range(i+1, n):
            if sims[i, j] >= TAU:
                union(i, j)
    # canonical = shortest label in the group (representative)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    calib = {}
    for _, members in groups.items():
        rep = min((labels[m] for m in members), key=lambda s: (len(s), s))
        for m in members:
            calib[labels[m]] = rep
    return calib

def _stability_from_tops(tops):
    jac = [jaccard(tops[i], tops[j])
           for i, j in itertools.combinations(range(len(tops)), 2)]
    drift = []
    for i in range(len(tops)-1):
        A, B = set(tops[i]), set(tops[i+1])
        drift.append(len(A ^ B) / max(1, len(A | B)))
    return np.array(jac), np.array(drift)

def pairwise_stability(runs, calib):
    tops = [market_topk_labels(r, calib) for r in sorted(runs, key=lambda x: x["run"])]
    return _stability_from_tops(tops)

def pairwise_stability_dims(runs):
    tops = [market_topk_dims(r) for r in sorted(runs, key=lambda x: x["run"])]
    return _stability_from_tops(tops)

def boot_ci(x, B=B_BOOT, seed=SEED):
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(B)]
    return float(np.mean(x)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def run_market(mk):
    runs = json.load(open(os.path.join(S34, f"{mk}_runs.json")))
    calib = build_calibration(runs)
    os.makedirs(S4, exist_ok=True)
    json.dump(calib, open(os.path.join(S4, f"calibration_table_{mk}.json"), "w"),
              ensure_ascii=False, indent=2)
    jac_raw, drift_raw = pairwise_stability(runs, calib=None)
    jac_cal, drift_cal = pairwise_stability(runs, calib=calib)
    jac_dim, drift_dim = pairwise_stability_dims(runs)
    m_raw, lo_raw, hi_raw = boot_ci(jac_raw)
    m_cal, lo_cal, hi_cal = boot_ci(jac_cal)
    m_dim, lo_dim, hi_dim = boot_ci(jac_dim)
    res = dict(market=mk, n_runs=len(runs),
               jaccard_raw_mean=m_raw, jaccard_raw_ci=[lo_raw, hi_raw],
               jaccard_cal_mean=m_cal, jaccard_cal_ci=[lo_cal, hi_cal],
               jaccard_dim_mean=m_dim, jaccard_dim_ci=[lo_dim, hi_dim],
               calibration_gain=m_cal - m_raw,
               dim_gain=m_dim - m_raw,
               drift_raw_mean=float(drift_raw.mean()) if len(drift_raw) else None,
               drift_cal_mean=float(drift_cal.mean()) if len(drift_cal) else None,
               drift_dim_mean=float(drift_dim.mean()) if len(drift_dim) else None,
               n_raw_labels=len({v for v in calib}),
               n_canonical_labels=len(set(calib.values())),
               tau=TAU)
    json.dump(res, open(os.path.join(S4, f"{mk}_stability.json"), "w"),
              ensure_ascii=False, indent=2)
    return res

if __name__ == "__main__":
    import sys
    mks = [a for a in sys.argv[1:] if a in MARKETS] or MARKETS
    rows = [run_market(m) for m in mks]
    # merge summary csv
    import csv
    sm_path = os.path.join(S4, "stability_summary.csv")
    fields = ["market","n_runs","jaccard_raw_mean","jaccard_cal_mean",
              "calibration_gain","jaccard_dim_mean","dim_gain",
              "drift_raw_mean","drift_cal_mean","drift_dim_mean",
              "n_raw_labels","n_canonical_labels"]
    prev = {}
    if os.path.exists(sm_path):
        for r in csv.DictReader(open(sm_path)):
            prev[r["market"]] = r
    for r in rows:
        prev[r["market"]] = {k: r[k] for k in fields}
    with open(sm_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in MARKETS:
            if m in prev:
                w.writerow(prev[m])
    for r in rows:
        print(f"{r['market']}: raw={r['jaccard_raw_mean']:.3f} "
              f"cal={r['jaccard_cal_mean']:.3f} (gain {r['calibration_gain']:+.3f}) "
              f"dim={r['jaccard_dim_mean']:.3f} (gain {r['dim_gain']:+.3f}) "
              f"| drift raw={r['drift_raw_mean']:.3f} dim={r['drift_dim_mean']:.3f}")
