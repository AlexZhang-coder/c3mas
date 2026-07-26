#!/usr/bin/env python3
"""Load the model ONCE, then embed remaining texts across all markets within a
time budget. Resumable via per-market progress files. Re-invoke until it prints
ALL_COMPLETE.
"""
import os, sys, time
import numpy as np
import pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch; torch.set_num_threads(2)

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLEAN = os.path.join(BASE, "clean")
CACHE = os.path.join(BASE, "c3mas", "cache")
OUT   = os.path.join(BASE, "c3mas", "results", "stage1")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM, BATCH = 384, 64
MARKETS = ["GB", "BR", "JP", "DE", "TH"]

def load_done(mk):
    f = os.path.join(CACHE, f"{mk}_emb_done.txt")
    return int(open(f).read().strip() or 0) if os.path.exists(f) else 0

def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    # figure out what's left
    data = {}
    for mk in MARKETS:
        df = pd.read_csv(os.path.join(CLEAN, f"{mk}_clean.csv"))
        df = df[df["text"].notna()].reset_index(drop=True)
        data[mk] = df["text"].astype(str).tolist()
    incomplete = [mk for mk in MARKETS if load_done(mk) < len(data[mk])]
    if not incomplete:
        print("ALL_COMPLETE"); return
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    t0 = time.time()
    for mk in incomplete:
        texts = data[mk]; n = len(texts)
        prog = os.path.join(CACHE, f"{mk}_emb_progress.f32")
        mm = np.memmap(prog, dtype=np.float32,
                       mode=("r+" if os.path.exists(prog) else "w+"), shape=(n, DIM))
        i = load_done(mk)
        while i < n and (time.time() - t0) < budget:
            j = min(i + BATCH, n)
            v = model.encode(texts[i:j], batch_size=BATCH, normalize_embeddings=True)
            mm[i:j] = np.asarray(v, dtype=np.float32); i = j
            mm.flush(); open(os.path.join(CACHE, f"{mk}_emb_done.txt"), "w").write(str(i))
        if i >= n:
            np.save(os.path.join(OUT, f"{mk}_embeddings.npy"), np.array(mm))
            print(f"{mk} COMPLETE {n}")
        else:
            print(f"{mk} {i}/{n} ({100*i/n:.0f}%)")
        if (time.time() - t0) >= budget:
            break
    if all(load_done(mk) >= len(data[mk]) for mk in MARKETS):
        print("ALL_COMPLETE")

if __name__ == "__main__":
    main()
