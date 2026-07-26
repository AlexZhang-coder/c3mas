#!/usr/bin/env python3
"""Cross-model CRFE matrix, part 2: full G x R evaluation.

For each generator family G and evaluator family R, evaluate BOTH S and S'
(from G's strategies) against 8 fixed cards x 3 scenarios, in markets BR & GB.
The evaluator family R does the scoring.

This yields, per (market, G, R): misread rate for S and S' -> reduction, plus
the 6-dim scores. Diagonal (G==R) = same-family self-eval; off-diagonal =
cross-family. Self-preference = diagonal vs off-diagonal misread gap.

Output: results/crfe_matrix/eval_{MK}_G-{G}_R-{R}.json
Concurrent + resumable. Re-invoke until ALL_MATRIX_EVAL_DONE.
"""
import os, json, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import crfe_config as CF
import providers as P
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["BR", "GB", "JP", "DE"]
N_CARDS = 8          # cards per cell (paper: ~8 personas x 3 scenarios = 24 evals/cell)
N_WORKERS = 10

def cards(mk):
    return json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_CARDS]

def strategies(mk, G):
    return json.load(open(os.path.join(MX, f"strat_{mk}_{G}.json")))["strategies"]

def run_cell(mk, G, R, budget_end):
    op = os.path.join(MX, f"eval_{mk}_G-{G}_R-{R}.json")
    data = json.load(open(op)) if os.path.exists(op) else {}
    strat = strategies(mk, G); cs = cards(mk); rkw = P.kw(R)
    tasks = []
    for scen, sp in strat.items():
        data.setdefault(scen, {})
        for card in cs:
            cid = card["card_id"]; data[scen].setdefault(cid, {})
            for key in ["S", "S_prime"]:
                if key not in data[scen][cid]:
                    tasks.append((scen, card, cid, key, sp[key]))
    if not tasks:
        return True
    lock = threading.Lock()
    def do(t):
        scen, card, cid, key, strat_obj = t
        obj, mret = chat_json(CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                                             json.dumps(strat_obj, ensure_ascii=False)),
                              tag=f"mx_eval:{mk}:G{G}:R{R}:{scen}:{cid}:{key}",
                              temperature=0.2, max_tokens=400, **rkw)
        obj["_model"] = mret
        return scen, cid, key, obj
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                scen, cid, key, obj = fut.result()
                with lock:
                    data[scen][cid][key] = obj
                    json.dump(data, open(op, "w"), ensure_ascii=False)
            except Exception as e:
                print(f"  fail {mk} G{G} R{R} {futs[fut][2]}:{futs[fut][3]}: {e}")
    total = len(strat) * len(cs) * 2
    have = sum(1 for s in data for c in data[s] for k in data[s][c])
    return have >= total

def main():
    args = sys.argv[1:]
    fams = P.FAMILIES
    mks = [a for a in args if a in MARKETS] or MARKETS
    only_G = [a.split("G=")[1] for a in args if a.startswith("G=")]
    budget_end = time.time() + 38
    done_all = True
    for mk in mks:
        for G in (only_G or fams):
            for R in fams:
                if time.time() > budget_end:
                    done_all = False; break
                c = run_cell(mk, G, R, budget_end)
                if not c: done_all = False
            else:
                continue
            break
    # report
    have_cells = 0; total_cells = len(MARKETS)*len(fams)*len(fams)
    for mk in MARKETS:
        for G in fams:
            for R in fams:
                op = os.path.join(MX, f"eval_{mk}_G-{G}_R-{R}.json")
                if os.path.exists(op):
                    d = json.load(open(op))
                    have = sum(1 for s in d for c in d[s] for k in d[s][c])
                    if have >= len(CF.SCENARIOS)*N_CARDS*2:
                        have_cells += 1
    print(f"cells complete: {have_cells}/{total_cells}")
    if have_cells >= total_cells:
        print("ALL_MATRIX_EVAL_DONE")

if __name__ == "__main__":
    main()
