#!/usr/bin/env python3
"""
C3-MAS / CPAC Stage 1: Intra-market clustering.

For each market:
  1. Load cleaned tweets (clean/{MK}_clean.csv).
  2. Embed text with paraphrase-multilingual-MiniLM-L12-v2 (384-dim).
  3. K-Means over k in [K_MIN, K_MAX], enforcing min cluster size N_MIN=50,
     select k* by combined score of Silhouette (higher better) and
     Davies-Bouldin index (lower better).
  4. For each cluster keep Top-50 posts nearest to the centroid as evidence.

Outputs (per market) under c3mas/results/stage1/:
  {MK}_embeddings.npy      float32 [n, 384]
  {MK}_labels.npy          int     [n]   final cluster assignment
  {MK}_k_search.csv        k, silhouette, dbi, combined, min_cluster_size, feasible
  {MK}_evidence.jsonl      one row per (cluster, rank<=50) with tweet_id + text
  {MK}_cluster_summary.csv cluster, size, share

Embeddings are cached to c3mas/cache so re-runs are cheap.
No API keys needed; fully local & reproducible.
"""
import os, json, argparse, hashlib
import numpy as np
import pandas as pd

BASE = os.environ.get("C3MAS_BASE",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CLEAN_DIR = os.path.join(BASE, "clean")
OUT_DIR   = os.path.join(BASE, "c3mas", "results", "stage1")
CACHE_DIR = os.path.join(BASE, "c3mas", "cache")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

K_MIN, K_MAX = 4, 12
N_MIN = 50          # minimum cluster size constraint
TOP_EVIDENCE = 50   # posts kept per cluster
SEED = 42

MARKETS = ["GB", "BR", "JP", "DE", "TH"]


def log(*a):
    print("[stage1]", *a, flush=True)


def embed_texts(texts, market):
    """Embed with caching keyed on a hash of the text list."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    h = hashlib.md5(("||".join(texts)).encode("utf-8")).hexdigest()[:12]
    cache_path = os.path.join(CACHE_DIR, f"{market}_emb_{h}.npy")
    if os.path.exists(cache_path):
        log(f"{market}: load cached embeddings {cache_path}")
        return np.load(cache_path)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    log(f"{market}: encoding {len(texts)} texts ...")
    emb = model.encode(texts, batch_size=64, show_progress_bar=False,
                       normalize_embeddings=True)  # cosine == dot on normalized
    emb = np.asarray(emb, dtype=np.float32)
    np.save(cache_path, emb)
    return emb


def choose_k(emb):
    """Search k in [K_MIN,K_MAX]. Return (k_star, labels, search_rows).
    Combined score: rank-normalize silhouette (asc) and -DBI (asc), average.
    Only k whose min cluster size >= N_MIN are feasible for selection."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    rows, cand = [], []
    for k in range(K_MIN, K_MAX + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(emb)
        sizes = np.bincount(labels, minlength=k)
        min_size = int(sizes.min())
        feasible = min_size >= N_MIN
        sil = float(silhouette_score(emb, labels, metric="cosine"))
        dbi = float(davies_bouldin_score(emb, labels))
        rows.append(dict(k=k, silhouette=sil, dbi=dbi,
                         min_cluster_size=min_size, feasible=feasible))
        cand.append((k, labels, sil, dbi, feasible))
    # combined score over feasible candidates
    feas = [c for c in cand if c[4]]
    pool = feas if feas else cand
    sils = np.array([c[2] for c in pool]); dbis = np.array([c[3] for c in pool])
    def rank_norm(x):  # higher = better
        order = x.argsort().argsort().astype(float)
        return order / (len(x) - 1) if len(x) > 1 else np.zeros_like(x)
    combined = 0.5 * rank_norm(sils) + 0.5 * rank_norm(-dbis)
    best = int(combined.argmax())
    k_star, labels_star = pool[best][0], pool[best][1]
    # attach combined score back to rows
    cmap = {pool[i][0]: float(combined[i]) for i in range(len(pool))}
    for r in rows:
        r["combined"] = cmap.get(r["k"], float("nan"))
    return k_star, labels_star, rows


def top_evidence(emb, labels, df, k):
    """For each cluster, indices of TOP_EVIDENCE posts nearest centroid (cosine)."""
    ev = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        centroid = emb[idx].mean(axis=0)
        centroid /= (np.linalg.norm(centroid) + 1e-9)
        sims = emb[idx] @ centroid
        order = idx[np.argsort(-sims)][:TOP_EVIDENCE]
        for rank, gi in enumerate(order):
            ev.append(dict(cluster=int(c), rank=int(rank),
                           tweet_id=str(df.iloc[gi]["tweet_id"]),
                           sim=float(sims[np.argsort(-sims)][rank]) if rank < len(sims) else None,
                           text=str(df.iloc[gi]["text"])))
    return ev


def run_market(market):
    path = os.path.join(CLEAN_DIR, f"{market}_clean.csv")
    df = pd.read_csv(path)
    df = df[df["text"].notna()].reset_index(drop=True)
    texts = df["text"].astype(str).tolist()
    emb = embed_texts(texts, market)
    k_star, labels, search = choose_k(emb)
    log(f"{market}: n={len(df)} k*={k_star}")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, f"{market}_embeddings.npy"), emb)
    np.save(os.path.join(OUT_DIR, f"{market}_labels.npy"), labels)
    pd.DataFrame(search).to_csv(os.path.join(OUT_DIR, f"{market}_k_search.csv"), index=False)

    sizes = np.bincount(labels, minlength=k_star)
    summ = pd.DataFrame({"cluster": range(k_star), "size": sizes,
                         "share": sizes / sizes.sum()})
    summ.to_csv(os.path.join(OUT_DIR, f"{market}_cluster_summary.csv"), index=False)

    ev = top_evidence(emb, labels, df, k_star)
    with open(os.path.join(OUT_DIR, f"{market}_evidence.jsonl"), "w", encoding="utf-8") as f:
        for row in ev:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return dict(market=market, n=len(df), k_star=k_star,
                sizes=sizes.tolist(),
                sil=[r for r in search if r["k"] == k_star][0]["silhouette"],
                dbi=[r for r in search if r["k"] == k_star][0]["dbi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="*", default=MARKETS)
    args = ap.parse_args()
    results = [run_market(m) for m in args.markets]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "_stage1_overview.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("DONE")
    for r in results:
        log(f"  {r['market']}: n={r['n']} k*={r['k_star']} "
            f"sil={r['sil']:.3f} dbi={r['dbi']:.3f}")


if __name__ == "__main__":
    main()
