#!/usr/bin/env python3
"""LLM-SIMULATED expert evaluation (paper 5.7 pre-validation).

Samples persona-strategy pairs across markets. Each pair is scored by 8
simulated experts (Claude family, distinct from the GPT main evaluator, to
avoid self-preference). Stores raw scores for ICC + correlation analysis.

Output: results/sim_eval/expert_scores.json
Resumable per (pair_id, expert). Re-invoke until SIM_EXPERT_DONE.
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
EXPERT_FAMILY = "Anthropic"   # distinct from GPT main-eval
N_WORKERS = 8
N_PAIRS_PER_MARKET = 4        # 5 markets x 4 = 20 pairs x 3 scenarios sampled below

def build_pairs():
    """Persona-strategy pairs: for each market & scenario, pair the market
    persona summary with the reviewed strategy S'. Also attach the CRFE proxy
    (mean misread + interaction over cards for that scenario's S')."""
    pairs = []
    for mk in MARKETS:
        strat = json.load(open(os.path.join(CR, f"strategies_{mk}.json")))["strategies"]
        personas = json.load(open(os.path.join(CR.replace("crfe","stage2"), f"{mk}_personas.json")))
        psum = "; ".join(p["persona"].get("persona_summary","")[:120] for p in personas[:3])
        evals = json.load(open(os.path.join(CR, f"evals_{mk}.json")))
        for scen, sp in strat.items():
            # proxy from main CRFE eval of S'
            cell = evals.get(scen, {})
            mis = []; inter = []
            for cid in cell:
                e = cell[cid].get("S_prime")
                if e:
                    mis.append(1 if e.get("would_be_misread") else 0)
                    inter.append(e.get("predicted_interaction", 0))
            proxy_risk = 100.0*sum(mis)/len(mis) if mis else None
            proxy_inter = sum(inter)/len(inter) if inter else None
            proxy_cont = None
            conts=[cell[cid]["S_prime"].get("cultural_symbol_misread") for cid in cell if "S_prime" in cell[cid]]
            if conts: proxy_cont=sum(conts)/len(conts)
            pairs.append(dict(pair_id=f"{mk}:{scen}", market=mk, scenario=scen,
                              persona_summary=psum,
                              strategy=sp["S_prime"],
                              proxy_misread=proxy_risk, proxy_interaction=proxy_inter,
                              proxy_cont_risk=proxy_cont))
    return pairs

def main():
    os.makedirs(SE, exist_ok=True)
    op = os.path.join(SE, "expert_scores.json")
    data = json.load(open(op)) if os.path.exists(op) else {"pairs": {}, "expert_family": EXPERT_FAMILY}
    pairs = build_pairs()
    ekw = P.kw(EXPERT_FAMILY)
    tasks = []
    for pr in pairs:
        pid = pr["pair_id"]; data["pairs"].setdefault(pid, dict(meta={k:pr[k] for k in
             ["market","scenario","proxy_misread","proxy_interaction","proxy_cont_risk"]}, scores={}))
        for eid, edesc in S.EXPERT_PROFILES:
            if eid not in data["pairs"][pid]["scores"]:
                tasks.append((pr, eid, edesc))
    if not tasks:
        print("SIM_EXPERT_DONE"); return
    lock = threading.Lock()
    def do(t):
        pr, eid, edesc = t
        obj, mret = chat_json(S.expert_prompt(edesc, pr["market"], pr["persona_summary"],
                                              json.dumps(pr["strategy"], ensure_ascii=False)),
                              tag=f"sim_expert:{pr['pair_id']}:{eid}",
                              temperature=0.3, max_tokens=300, **ekw)
        obj["_model"] = mret
        return pr["pair_id"], eid, obj
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                pid, eid, obj = fut.result()
                with lock:
                    data["pairs"][pid]["scores"][eid] = obj
                    json.dump(data, open(op, "w"), ensure_ascii=False)
            except Exception as e:
                print(f"  fail {futs[fut][0]['pair_id']}:{futs[fut][1]}: {e}")
    done = all(len(data["pairs"][p]["scores"]) >= len(S.EXPERT_PROFILES) for p in data["pairs"])
    n = sum(len(data["pairs"][p]["scores"]) for p in data["pairs"])
    print(f"expert scores: {n}/{len(pairs)*len(S.EXPERT_PROFILES)}" + (" SIM_EXPERT_DONE" if done else ""))

if __name__ == "__main__":
    main()
