#!/usr/bin/env python3
"""Robust single-step filler for missing matrix strategies on a flaky relay.
Persists S and S' separately so a 503 mid-task never discards completed work.
Usage: python3 fill_matrix_strat.py MK G   (e.g. JP OpenAI)
Re-invoke until it prints DONE.
"""
import os, sys, json
import crfe_config as CF, providers as P
from crfe_strategies import personas_brief
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MX = os.path.join(BASE, "c3mas", "results", "crfe_matrix")

def main():
    mk, G = sys.argv[1], sys.argv[2]
    p = os.path.join(MX, f"strat_{mk}_{G}.json")
    data = json.load(open(p)) if os.path.exists(p) else {"market": mk, "gen_family": G, "strategies": {}}
    brief = personas_brief(mk); kw = P.kw(G)
    # staging file for half-done (S without S')
    stage = os.path.join(MX, f".stage_{mk}_{G}.json")
    half = json.load(open(stage)) if os.path.exists(stage) else {}
    for scen in CF.SCENARIOS:
        if scen in data["strategies"]:
            continue
        # step 1: S (reuse staged if present)
        if scen in half:
            s_obj = half[scen]
        else:
            s_obj, m1 = chat_json(CF.gen_prompt(mk, scen, brief), schema_hint=CF.STRAT_SCHEMA,
                                  tag=f"fill_gen:{mk}:{G}:{scen}", temperature=0.7, max_tokens=1600, **kw)
            half[scen] = s_obj
            json.dump(half, open(stage, "w"), ensure_ascii=False)
            print(f"  {mk}/{G}:{scen} S staged")
        # step 2: S'
        sp_obj, m2 = chat_json(CF.review_prompt(mk, scen, json.dumps(s_obj, ensure_ascii=False)),
                               schema_hint=CF.STRAT_SCHEMA,
                               tag=f"fill_rev:{mk}:{G}:{scen}", temperature=0.7, max_tokens=1600, **kw)
        data["strategies"][scen] = {"S": s_obj, "S_prime": sp_obj,
                                    "gen_model": kw["model"], "review_model": m2}
        json.dump(data, open(p, "w"), ensure_ascii=False, indent=2)
        half.pop(scen, None)
        try: json.dump(half, open(stage, "w"), ensure_ascii=False)
        except Exception: pass
        print(f"  {mk}/{G}:{scen} COMPLETE ({len(data['strategies'])}/{len(CF.SCENARIOS)})")
    if len(data["strategies"]) >= len(CF.SCENARIOS):
        try:
            open(stage,'w').write('{}')
        except Exception: pass
        print("DONE")

if __name__ == "__main__":
    main()
