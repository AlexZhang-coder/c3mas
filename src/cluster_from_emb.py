#!/usr/bin/env python3
"""CPAC Stage 1b: K-Means auto-k over precomputed embeddings.
Loads results/stage1/{MK}_embeddings.npy (built by embed_all.py) and the
matching cleaned CSV, runs the k-search, picks k*, writes cluster artifacts.
Fast & CPU-only.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLEAN = os.path.join(BASE, "clean")
OUT   = os.path.join(BASE, "c3mas", "results", "stage1")
K_MIN, K_MAX, N_MIN, TOP_EV, SEED = 4, 12, 50, 50, 42
MARKETS = ["GB", "BR", "JP", "DE", "TH"]

def choose_k(emb):
    rows, cand = [], []
    # silhouette on a sample for speed if large
    for k in range(K_MIN, K_MAX + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(emb)
        sizes = np.bincount(labels, minlength=k); min_size = int(sizes.min())
        feasible = min_size >= N_MIN
        # silhouette sample cap for very large n
        if len(emb) > 4000:
            rng = np.random.RandomState(SEED)
            idx = rng.choice(len(emb), 4000, replace=False)
            sil = float(silhouette_score(emb[idx], labels[idx], metric="cosine"))
        else:
            sil = float(silhouette_score(emb, labels, metric="cosine"))
        dbi = float(davies_bouldin_score(emb, labels))
        rows.append(dict(k=k, silhouette=sil, dbi=dbi,
                         min_cluster_size=min_size, feasible=feasible))
        cand.append((k, labels, sil, dbi, feasible))
    feas = [c for c in cand if c[4]]; pool = feas if feas else cand
    sils = np.array([c[2] for c in pool]); dbis = np.array([c[3] for c in pool])
    def rank_norm(x):
        return x.argsort().argsort().astype(float)/(len(x)-1) if len(x)>1 else np.zeros_like(x)
    combined = 0.5*rank_norm(sils) + 0.5*rank_norm(-dbis)
    best = int(combined.argmax())
    cmap = {pool[i][0]: float(combined[i]) for i in range(len(pool))}
    for r in rows: r["combined"] = cmap.get(r["k"], float("nan"))
    return pool[best][0], pool[best][1], rows

def run(mk):
    emb = np.load(os.path.join(OUT, f"{mk}_embeddings.npy"))
    df = pd.read_csv(os.path.join(CLEAN, f"{mk}_clean.csv"))
    df = df[df["text"].notna()].reset_index(drop=True)
    assert len(df) == len(emb), f"{mk} len mismatch {len(df)} vs {len(emb)}"
    k_star, labels, search = choose_k(emb)
    np.save(os.path.join(OUT, f"{mk}_labels.npy"), labels)
    pd.DataFrame(search).to_csv(os.path.join(OUT, f"{mk}_k_search.csv"), index=False)
    sizes = np.bincount(labels, minlength=k_star)
    pd.DataFrame({"cluster": range(k_star), "size": sizes,
                  "share": sizes/sizes.sum()}).to_csv(
        os.path.join(OUT, f"{mk}_cluster_summary.csv"), index=False)
    # top evidence
    ev = []
    for c in range(k_star):
        idx = np.where(labels == c)[0]
        centroid = emb[idx].mean(axis=0); centroid /= (np.linalg.norm(centroid)+1e-9)
        sims = emb[idx] @ centroid
        order_local = np.argsort(-sims)[:TOP_EV]
        for rank, li in enumerate(order_local):
            gi = idx[li]
            ev.append(dict(cluster=int(c), rank=int(rank), sim=float(sims[li]),
                           tweet_id=str(df.iloc[gi]["tweet_id"]),
                           text=str(df.iloc[gi]["text"])))
    with open(os.path.join(OUT, f"{mk}_evidence.jsonl"), "w", encoding="utf-8") as f:
        for r in ev: f.write(json.dumps(r, ensure_ascii=False)+"\n")
    srow = [r for r in search if r["k"] == k_star][0]
    return dict(market=mk, n=len(df), k_star=k_star, sil=srow["silhouette"],
                dbi=srow["dbi"], sizes=sizes.tolist())

if __name__ == "__main__":
    import sys
    mks = sys.argv[1:] if len(sys.argv) > 1 else MARKETS
    res = [run(m) for m in mks]
    # merge into overview
    ov_path = os.path.join(OUT, "_stage1_overview.json")
    prev = {}
    if os.path.exists(ov_path):
        prev = {r["market"]: r for r in json.load(open(ov_path))}
    for r in res: prev[r["market"]] = r
    json.dump(list(prev.values()), open(ov_path, "w"), ensure_ascii=False, indent=2)
    for r in res:
        print(f"{r['market']}: n={r['n']} k*={r['k_star']} sil={r['sil']:.3f} dbi={r['dbi']:.3f}")
