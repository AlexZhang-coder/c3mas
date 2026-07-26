#!/usr/bin/env python3
"""Internal-budget driver for JP+DE matrix evaluation on a flaky relay.
Loops cell-by-cell within a single process until an internal 40s budget,
saving after every item (via crfe_matrix_evaluate.run_cell). Prints progress.
Re-invoke until it prints ALL_JPDE_EVAL_DONE.
"""
import os, sys, json, time, glob
import crfe_matrix_evaluate as E
import crfe_config as CF
import providers as P

MX = E.MX
MARKETS = ["JP", "DE"]
FAMS = P.FAMILIES
TARGET = len(CF.SCENARIOS) * E.N_CARDS * 2  # 48 per cell

def items(mk, G, R):
    p = os.path.join(MX, f"eval_{mk}_G-{G}_R-{R}.json")
    if not os.path.exists(p): return 0
    d = json.load(open(p))
    return sum(1 for s in d for c in d[s] for k in d[s][c] if k in ("S", "S_prime"))

def main():
    budget_end = time.time() + 40
    for mk in MARKETS:
        for G in FAMS:
            for R in FAMS:
                if time.time() > budget_end:
                    break
                if items(mk, G, R) >= TARGET:
                    continue
                try:
                    E.run_cell(mk, G, R, budget_end)
                except Exception as e:
                    print(f"  cell {mk} G{G} R{R} err: {str(e)[:80]}")
    # progress
    tot = full = 0
    for mk in MARKETS:
        for G in FAMS:
            for R in FAMS:
                n = items(mk, G, R); tot += n
                if n >= TARGET: full += 1
    print(f"progress: {tot}/{len(MARKETS)*len(FAMS)*len(FAMS)*TARGET} items, {full}/32 cells full")
    if full >= 32:
        print("ALL_JPDE_EVAL_DONE")

if __name__ == "__main__":
    main()
