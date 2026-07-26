#!/usr/bin/env python3
"""CRFE step 3: evaluate S and S' against the 12 fixed persona cards.

For each (market, scenario, card, variant in {S,S'}): risk evaluator R (temp 0.2)
scores 6 dimensions + would_be_misread. Concurrent + resumable at the
(scenario, card, variant) granularity.

--eval-model lets you pick which model plays R (default from .env). This is how
the cross-model matrix will reuse the same code with different families later.

Output: results/crfe/evals_{MK}[__R-{model}].json
  {scenario: {card_id: {S:{...scores...}, S_prime:{...}}}}
"""
import os, json, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import crfe_config as CF
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
N_WORKERS = 8

def out_path(mk, eval_model):
    tag = "" if not eval_model else f"__R-{eval_model.replace('/','-')}"
    return os.path.join(CR, f"evals_{mk}{tag}.json")

def run_market(mk, eval_model, budget_end):
    import time
    strategies = json.load(open(os.path.join(CR, f"strategies_{mk}.json")))["strategies"]
    cards = json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"]
    op = out_path(mk, eval_model)
    data = json.load(open(op)) if os.path.exists(op) else {}
    lock = threading.Lock()

    tasks = []
    for scen, sp in strategies.items():
        data.setdefault(scen, {})
        for card in cards:
            cid = card["card_id"]
            data[scen].setdefault(cid, {})
            for variant, key in [("S", "S"), ("S_prime", "S_prime")]:
                if key in data[scen][cid]:
                    continue
                tasks.append((scen, card, cid, variant, key, sp[variant]))

    if not tasks:
        return True

    def do(task):
        scen, card, cid, variant, key, strat = task
        card_str = json.dumps(card, ensure_ascii=False)
        strat_str = json.dumps(strat, ensure_ascii=False)
        model_kw = {"model": eval_model} if eval_model else {}
        obj, mret = chat_json(CF.eval_prompt(mk, card_str, strat_str),
                              tag=f"crfe_eval:{mk}:{scen}:{cid}:{key}",
                              temperature=0.2, max_tokens=400, **model_kw)
        obj["_model"] = mret
        return scen, cid, key, obj

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            if time.time() > budget_end:
                # let running ones finish saving; stop submitting more is not possible here,
                # but we save whatever completes
                pass
            try:
                scen, cid, key, obj = fut.result()
                with lock:
                    data[scen][cid][key] = obj
                    json.dump(data, open(op, "w"), ensure_ascii=False)
            except Exception as e:
                t = futs[fut]
                print(f"  fail {mk}:{t[0]}:{t[2]}:{t[4]}: {e}")

    # completeness
    total = len(strategies) * len(cards) * 2
    have = sum(1 for scen in data for cid in data[scen] for k in data[scen][cid])
    print(f"{mk}: {have}/{total} evals"
          + (" COMPLETE" if have >= total else ""))
    return have >= total

if __name__ == "__main__":
    import time
    args = sys.argv[1:]
    eval_model = None
    if "--eval-model" in args:
        i = args.index("--eval-model"); eval_model = args[i+1]
        args = args[:i] + args[i+2:]
    mks = [a for a in args if a in MARKETS] or MARKETS
    budget_end = time.time() + 36
    ok = True
    for mk in mks:
        ok = run_market(mk, eval_model, budget_end) and ok
        if time.time() > budget_end:
            ok = False; break
    if ok: print("ALL_EVALS_DONE")
