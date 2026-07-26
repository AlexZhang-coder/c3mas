#!/usr/bin/env python3
"""CPAC Stage 3-4 data collection: R bootstrap CPAC runs per market.

Each run r (r>=1):
  - bootstrap-resample post indices (with replacement)
  - re-cluster resampled embeddings with the market's k* (fixed)
  - LLM-tag each cluster (temp 0.2): dynamic_persona_tags + dimension_scores + share
Run 0 is seeded from stage-2 base tagging (full data, no resample).

Concurrency: N_WORKERS parallel API calls (network-bound). Resumable: saves
after every completed cluster. Re-invoke until ALL_RUNS_DONE.

Output: results/stage34/{MK}_runs.json
"""
import os, json, sys, time, hashlib, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.cluster import KMeans
import cpac_config as C
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S1 = os.path.join(BASE, "c3mas", "results", "stage1")
S2 = os.path.join(BASE, "c3mas", "results", "stage2")
S34 = os.path.join(BASE, "c3mas", "results", "stage34")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
R_RUNS = 10
EVID = 20
SEED0 = 42
N_WORKERS = 8

def market_k(mk):
    p = os.path.join(S1, f"{mk}_cluster_summary.csv")
    return sum(1 for _ in open(p)) - 1

def load_emb_texts(mk):
    import pandas as pd
    emb = np.load(os.path.join(S1, f"{mk}_embeddings.npy"))
    df = pd.read_csv(os.path.join(BASE, "clean", f"{mk}_clean.csv"))
    df = df[df["text"].notna()].reset_index(drop=True)
    return emb, df

def base_run_from_stage2(mk):
    import pandas as pd
    personas = {d["cluster"]: d["persona"] for d in
                json.load(open(os.path.join(S2, f"{mk}_personas.json")))}
    summ = pd.read_csv(os.path.join(S1, f"{mk}_cluster_summary.csv"))
    clusters = []
    for _, row in summ.iterrows():
        c = int(row["cluster"]); p = personas.get(c, {})
        clusters.append(dict(cluster=c, share=float(row["share"]),
                             tags=p.get("dynamic_persona_tags", []),
                             dim_scores=p.get("dimension_scores", {})))
    return dict(run=0, seed=SEED0, clusters=clusters)

def top_evidence_idx(emb_sub, labels, k, topn):
    out = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            out[c] = []; continue
        cen = emb_sub[idx].mean(0); cen /= (np.linalg.norm(cen)+1e-9)
        sims = emb_sub[idx] @ cen
        out[c] = idx[np.argsort(-sims)][:topn].tolist()
    return out

def _save(mk, out_runs):
    os.makedirs(S34, exist_ok=True)
    json.dump(sorted(out_runs, key=lambda x: x["run"]),
              open(os.path.join(S34, f"{mk}_runs.json"), "w"),
              ensure_ascii=False, indent=2)

def run_one(mk, r, emb, df, k, out_runs, budget_end):
    seed = 1000*r + (int(hashlib.md5(mk.encode()).hexdigest(), 16) % 997)
    rng = np.random.RandomState(seed)
    n = len(emb)
    uniq = np.unique(rng.randint(0, n, size=n))
    emb_sub = emb[uniq]
    km = KMeans(n_clusters=k, random_state=SEED0, n_init=5)
    labels = km.fit_predict(emb_sub)
    sizes = np.bincount(labels, minlength=k); shares = sizes / sizes.sum()
    ev = top_evidence_idx(emb_sub, labels, k, EVID)
    existing = next((x for x in out_runs if x["run"] == r), None)
    if existing is None:
        existing = dict(run=r, seed=int(seed), clusters=[]); out_runs.append(existing)
    done_clusters = {c["cluster"] for c in existing["clusters"]}
    todo = [c for c in range(k) if c not in done_clusters]
    if time.time() > budget_end:
        return False

    def tag_cluster(c):
        texts = [str(df.iloc[uniq[i]]["text"]) for i in ev[c]]
        if not texts:
            return dict(cluster=c, share=float(shares[c]), tags=[], dim_scores={})
        persona, _ = chat_json(C.persona_prompt(mk, texts),
                               schema_hint=C.PERSONA_SCHEMA_HINT,
                               tag=f"persona:{mk}:r{r}:c{c}", temperature=0.2,
                               max_tokens=1200)
        return dict(cluster=c, share=float(shares[c]),
                    tags=persona.get("dynamic_persona_tags", []),
                    dim_scores=persona.get("dimension_scores", {}))

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(tag_cluster, c): c for c in todo}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                with lock:
                    existing["clusters"].append(res); _save(mk, out_runs)
            except Exception as e:
                print(f"  {mk} r{r} c{futs[fut]} failed: {e}")
    return len({c["cluster"] for c in existing["clusters"]}) >= k

def process_market(mk, budget_s):
    out_path = os.path.join(S34, f"{mk}_runs.json")
    out_runs = json.load(open(out_path)) if os.path.exists(out_path) else []
    if 0 not in {x["run"] for x in out_runs}:
        out_runs.append(base_run_from_stage2(mk)); _save(mk, out_runs)
    emb, df = load_emb_texts(mk)
    k = market_k(mk)
    budget_end = time.time() + budget_s
    for r in range(1, R_RUNS):
        rec = next((x for x in out_runs if x["run"] == r), None)
        if rec and len({c["cluster"] for c in rec["clusters"]}) >= k:
            continue
        if not run_one(mk, r, emb, df, k, out_runs, budget_end):
            return False
    return True

if __name__ == "__main__":
    args = sys.argv[1:]
    mks = [a for a in args if a in MARKETS] or MARKETS
    all_done = True
    for mk in mks:
        d = process_market(mk, 34.0)
        runs = json.load(open(os.path.join(S34, f"{mk}_runs.json")))
        k = market_k(mk)
        complete = sum(1 for x in runs
                       if len({c['cluster'] for c in x['clusters']}) >= k)
        print(f"{mk}: {complete}/{R_RUNS} runs complete")
        all_done = all_done and d
        if not d:
            break
    if all_done:
        print("ALL_RUNS_DONE")
