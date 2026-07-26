#!/usr/bin/env python3
"""Cross-model CRFE matrix, part 1: each generator family G produces strategies
(S initial unlocalized + S' reviewed) for markets BR & GB, 3 scenarios.
Concurrent across (market, family, scenario). Resumable per (market,family).
Output: results/crfe_matrix/strat_{MK}_{G}.json
"""
import os, json, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import crfe_config as CF
import providers as P
from llm_client import chat_json
from crfe_strategies import personas_brief

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")
MARKETS = ["BR", "GB", "JP", "DE"]
N_WORKERS = 8

def load(mk, G):
    out = os.path.join(MX, f"strat_{mk}_{G}.json")
    return out, (json.load(open(out)) if os.path.exists(out)
                 else {"market": mk, "gen_family": G, "strategies": {}})

def main():
    os.makedirs(MX, exist_ok=True)
    args = sys.argv[1:]
    fams = [a for a in args if a in P.FAMILIES] or P.FAMILIES
    mks = [a for a in args if a in MARKETS] or MARKETS
    briefs = {mk: personas_brief(mk) for mk in mks}
    # build task list of missing (mk,G,scen)
    tasks = []
    states = {}
    for mk in mks:
        for G in fams:
            out, data = load(mk, G); states[(mk, G)] = (out, data)
            for scen in CF.SCENARIOS:
                if scen not in data["strategies"]:
                    tasks.append((mk, G, scen))
    if not tasks:
        print("ALL_MATRIX_STRAT_DONE"); return
    lock = threading.Lock()

    def do(t):
        mk, G, scen = t
        gkw = P.kw(G)
        s_obj, m1 = chat_json(CF.gen_prompt(mk, scen, briefs[mk]), schema_hint=CF.STRAT_SCHEMA,
                              tag=f"mx_gen:{mk}:{G}:{scen}", temperature=0.7, max_tokens=1600, **gkw)
        sp_obj, m2 = chat_json(CF.review_prompt(mk, scen, json.dumps(s_obj, ensure_ascii=False)),
                               schema_hint=CF.STRAT_SCHEMA,
                               tag=f"mx_rev:{mk}:{G}:{scen}", temperature=0.7, max_tokens=1600, **gkw)
        return mk, G, scen, {"S": s_obj, "S_prime": sp_obj, "gen_model": m1, "review_model": m2}

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                mk, G, scen, rec = fut.result()
                with lock:
                    out, data = states[(mk, G)]
                    data["strategies"][scen] = rec
                    json.dump(data, open(out, "w"), ensure_ascii=False, indent=2)
                    print(f"{mk}/{G}:{scen} done")
            except Exception as e:
                print(f"  fail {futs[fut]}: {e}")
    alldone = all(len(load(mk, G)[1]["strategies"]) >= len(CF.SCENARIOS)
                  for mk in mks for G in fams)
    if alldone: print("ALL_MATRIX_STRAT_DONE")

if __name__ == "__main__":
    main()
