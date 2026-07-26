#!/usr/bin/env python3
"""Resumable embedder. Embeds one market's texts in slices, appending to a
memmap-backed .npy-like progress file so it survives the sandbox's 45s window.

Usage: python3 embed_resumable.py MK [max_seconds]
Re-invoke until it prints 'MARKET_COMPLETE'.
Progress: cache/{MK}_emb_progress.f32 (raw float32 [n,384]) + {MK}_emb_done.txt (int count)
Final:    results/stage1/{MK}_embeddings.npy
"""
import os, sys, time
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
torch.set_num_threads(2)

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLEAN = os.path.join(BASE, "clean")
CACHE = os.path.join(BASE, "c3mas", "cache")
OUT   = os.path.join(BASE, "c3mas", "results", "stage1")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384
BATCH = 64

def main():
    mk = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 38.0
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(CLEAN, f"{mk}_clean.csv"))
    df = df[df["text"].notna()].reset_index(drop=True)
    texts = df["text"].astype(str).tolist()
    n = len(texts)
    prog = os.path.join(CACHE, f"{mk}_emb_progress.f32")
    donef = os.path.join(CACHE, f"{mk}_emb_done.txt")
    mm = np.memmap(prog, dtype=np.float32, mode=("r+" if os.path.exists(prog) else "w+"),
                   shape=(n, DIM))
    done = 0
    if os.path.exists(donef):
        done = int(open(donef).read().strip() or 0)
    if done >= n:
        np.save(os.path.join(OUT, f"{mk}_embeddings.npy"), np.array(mm))
        print(f"{mk} MARKET_COMPLETE n={n}"); return
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    t0 = time.time()
    i = done
    while i < n and (time.time() - t0) < budget:
        j = min(i + BATCH, n)
        v = model.encode(texts[i:j], batch_size=BATCH, normalize_embeddings=True)
        mm[i:j] = np.asarray(v, dtype=np.float32)
        i = j
        mm.flush()
        open(donef, "w").write(str(i))
    print(f"{mk} progress {i}/{n} ({100*i/n:.1f}%)")
    if i >= n:
        np.save(os.path.join(OUT, f"{mk}_embeddings.npy"), np.array(mm))
        print(f"{mk} MARKET_COMPLETE n={n}")

if __name__ == "__main__":
    main()
