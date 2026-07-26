#!/usr/bin/env python3
"""CRFE step 1-2: generate initial strategy S (temp 0.7) and reviewed S' for
each (market, scenario). Grounded in the market's real CPAC persona summaries.
Resumable. Output: results/crfe/strategies_{MK}.json
"""
import os, json, sys
import crfe_config as CF
import cpac_config as C
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2 = os.path.join(BASE, "c3mas", "results", "stage2")
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]

def personas_brief(mk):
    personas = json.load(open(os.path.join(S2, f"{mk}_personas.json")))
    lines = []
    for d in personas:
        p = d["persona"]
        lines.append(f"- cluster {d['cluster']}: {', '.join(p.get('dynamic_persona_tags',[])[:4])}"
                     f" | pains: {', '.join(p.get('user_pain_points',[])[:3])}")
    return "\n".join(lines)

def run_market(mk):
    os.makedirs(CR, exist_ok=True)
    out = os.path.join(CR, f"strategies_{mk}.json")
    data = json.load(open(out)) if os.path.exists(out) else {"market": mk, "strategies": {}}
    brief = personas_brief(mk)
    for scen in CF.SCENARIOS:
        if scen in data["strategies"]:
            continue
        s_obj, m1 = chat_json(CF.gen_prompt(mk, scen, brief), schema_hint=CF.STRAT_SCHEMA,
                              tag=f"crfe_gen:{mk}:{scen}", temperature=0.7, max_tokens=1600)
        sp_obj, m2 = chat_json(CF.review_prompt(mk, scen, json.dumps(s_obj, ensure_ascii=False)),
                               schema_hint=CF.STRAT_SCHEMA,
                               tag=f"crfe_rev:{mk}:{scen}", temperature=0.7, max_tokens=1600)
        data["strategies"][scen] = {"S": s_obj, "S_prime": sp_obj,
                                    "gen_model": m1, "review_model": m2}
        json.dump(data, open(out, "w"), ensure_ascii=False, indent=2)
        print(f"{mk}:{scen} S+S' done")
    complete = len(data["strategies"]) >= len(CF.SCENARIOS)
    print(f"{mk}: {len(data['strategies'])}/{len(CF.SCENARIOS)} scenarios"
          + (" COMPLETE" if complete else ""))
    return complete

if __name__ == "__main__":
    mks = [a for a in sys.argv[1:] if a in MARKETS] or MARKETS
    ok = True
    for mk in mks:
        ok = run_market(mk) and ok
    if ok: print("ALL_STRATEGIES_DONE")
