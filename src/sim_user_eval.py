#!/usr/bin/env python3
"""LLM-SIMULATED user evaluation (paper 5.7 pre-validation).

Each market's 12 fixed cards act as simulated native users. Each user compares
S vs S' for each scenario and rates S'. Uses Gemini family (distinct from GPT
main-eval and Claude experts). Computes user rating vs CRFE proxy correlation.

Output: results/sim_eval/user_scores.json  (resumable). Re-invoke until SIM_USER_DONE.
"""
import os, json, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import sim_eval_config as S
import providers as P
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
SE = os.path.join(BASE, "c3mas", "results", "sim_eval")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
USER_FAMILY = "Google"
N_WORKERS = 8
N_USERS = 12   # use the 12 fixed cards as users

def main():
    os.makedirs(SE, exist_ok=True)
    op = os.path.join(SE, "user_scores.json")
    data = json.load(open(op)) if os.path.exists(op) else {"users": {}, "user_family": USER_FAMILY}
    ukw = P.kw(USER_FAMILY)
    tasks = []
    for mk in MARKETS:
        strat = json.load(open(os.path.join(CR, f"strategies_{mk}.json")))["strategies"]
        cards = json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_USERS]
        evals = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
        for scen, sp in strat.items():
            # proxy interaction for S' this scenario
            cell = evals.get(scen, {})
            inter = [cell[c]["S_prime"].get("predicted_interaction") for c in cell if "S_prime" in cell[c]]
            proxy_inter = sum(inter)/len(inter) if inter else None
            for card in cards:
                key = f"{mk}:{scen}:{card['card_id']}"
                data["users"].setdefault(key, dict(market=mk, scenario=scen,
                                                    proxy_interaction=proxy_inter, score=None))
                if data["users"][key]["score"] is None:
                    tasks.append((mk, scen, card, sp))
    if not tasks:
        print("SIM_USER_DONE"); return
    lock = threading.Lock()
    def do(t):
        mk, scen, card, sp = t
        obj, mret = chat_json(S.user_prompt(mk, json.dumps(card, ensure_ascii=False),
                                            json.dumps(sp["S"], ensure_ascii=False),
                                            json.dumps(sp["S_prime"], ensure_ascii=False)),
                              tag=f"sim_user:{mk}:{scen}:{card['card_id']}",
                              temperature=0.3, max_tokens=250, **ukw)
        obj["_model"] = mret
        return f"{mk}:{scen}:{card['card_id']}", obj
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                key, obj = fut.result()
                with lock:
                    data["users"][key]["score"] = obj
                    json.dump(data, open(op, "w"), ensure_ascii=False)
            except Exception as e:
                print(f"  fail: {e}")
    done = all(data["users"][k]["score"] is not None for k in data["users"])
    n = sum(1 for k in data["users"] if data["users"][k]["score"] is not None)
    print(f"user scores: {n}/{len(data['users'])}" + (" SIM_USER_DONE" if done else ""))

if __name__ == "__main__":
    main()
