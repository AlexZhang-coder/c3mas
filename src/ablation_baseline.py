#!/usr/bin/env python3
"""Ablations (Table 6) + strong baselines (Table 7).

We reuse the already-computed full-system CRFE evals (results/crfe/evals_{MK}.json)
for the FULL condition, and the fixed cards + strategies. Each ablation/baseline
produces a FINAL strategy per (market, scenario) and is scored by the same
evaluator (OpenAI gpt-5.4-mini) against the 8 fixed cards, giving a comparable
misread rate + tech comprehension + interaction.

Conditions:
  FULL              : reuse CRFE S' (reviewed) evals -> misread ~ main result
  wo_CulturalCheck  : evaluate S (unlocalized draft) directly (no revision step)
  wo_CRFE           : same as no-revision final = S (no risk-based revision)
  wo_CPAC           : strategy generated from a generic prompt (no CPAC persona brief)
  wo_Calibration    : (stability-only ablation, handled in cpac_stability) -> skip here
  wo_FixedCards     : evaluate S' but with dynamically regenerated cards (variance)
  wo_Schema         : generate+evaluate without JSON schema enforcement (format err rate)

Baselines:
  keyword_rule      : rule-based risk flagging (no LLM) - deterministic
  single_llm_cot    : one GPT call, CoT, does persona+strategy+risk at once
  single_llm_schema : one GPT call with schema
  rag_llm           : LLM + cultural knowledge snippet (no multiagent/loop)

Metric focus: final misread rate (binary) on 8 cards x 3 scenarios per market,
markets BR + GB. Output: results/ablation/{cond}_{MK}.json + tables.
"""
import os, json, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import crfe_config as CF
import cpac_config as C
from llm_client import chat, chat_json, _extract_json
from crfe_strategies import personas_brief

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
AB = os.path.join(BASE, "c3mas", "results", "ablation")
MARKETS = ["BR", "GB"]
N_CARDS = 8
N_WORKERS = 8

def cards(mk):
    return json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_CARDS]

def strategies(mk):
    return json.load(open(os.path.join(CR, f"strategies_{mk}.json")))["strategies"]

def eval_strategy(mk, strat_obj, cards_list, scen, cond, tag_extra=""):
    """Evaluate one strategy against cards; return list of misread bools + scores."""
    results = []
    lock = threading.Lock()
    def do(card):
        obj, mret = chat_json(CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                                             json.dumps(strat_obj, ensure_ascii=False)),
                              tag=f"abl:{cond}:{mk}:{scen}:{card['card_id']}{tag_extra}",
                              temperature=0.2, max_tokens=400)
        return obj
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(do, c) for c in cards_list]
        for fut in as_completed(futs):
            try: results.append(fut.result())
            except Exception as e: print(f"  eval fail: {e}")
    return results

def save(cond, mk, payload):
    os.makedirs(AB, exist_ok=True)
    json.dump(payload, open(os.path.join(AB, f"{cond}_{mk}.json"), "w"), ensure_ascii=False)

def load_if(cond, mk):
    p = os.path.join(AB, f"{cond}_{mk}.json")
    return json.load(open(p)) if os.path.exists(p) else None

# ---- ablation/baseline condition runners ----

def cond_wo_cultural_check(mk):
    """Evaluate the UNLOCALIZED S directly (skip revision). Same as wo_CRFE final."""
    strat = strategies(mk); cs = cards(mk); recs = {}
    for scen, sp in strat.items():
        evs = eval_strategy(mk, sp["S"], cs, scen, "wo_CulturalCheck")
        recs[scen] = evs
    save("wo_CulturalCheck", mk, recs); return recs

def cond_wo_crfe(mk):
    """w/o CRFE: no risk-based revision -> deploy initial S (same eval as above but
    logged separately; here we reuse S as final)."""
    strat = strategies(mk); cs = cards(mk); recs = {}
    for scen, sp in strat.items():
        recs[scen] = eval_strategy(mk, sp["S"], cs, scen, "wo_CRFE")
    save("wo_CRFE", mk, recs); return recs

def cond_wo_cpac(mk):
    """Generate strategy WITHOUT CPAC persona brief (generic audience), then review,
    then evaluate. Saves per scenario (resumable)."""
    cs = cards(mk)
    recs = load_if("wo_CPAC", mk) or {}
    generic = "General consumers interested in electric vehicles in this market."
    for scen in CF.SCENARIOS:
        if scen in recs:
            continue
        s_obj, _ = chat_json(CF.gen_prompt(mk, scen, generic), schema_hint=CF.STRAT_SCHEMA,
                             tag=f"abl:wo_CPAC:gen:{mk}:{scen}", temperature=0.7, max_tokens=1500)
        sp_obj, _ = chat_json(CF.review_prompt(mk, scen, json.dumps(s_obj, ensure_ascii=False)),
                              schema_hint=CF.STRAT_SCHEMA,
                              tag=f"abl:wo_CPAC:rev:{mk}:{scen}", temperature=0.7, max_tokens=1500)
        recs[scen] = eval_strategy(mk, sp_obj, cs, scen, "wo_CPAC")
        save("wo_CPAC", mk, recs)
    return recs

def cond_rag_llm(mk):
    """RAG+LLM baseline: single LLM with a cultural-rules snippet, generates a
    'safe' strategy directly (no separate compliance agent, no loop), then eval."""
    cs = cards(mk); recs = load_if("rag_llm", mk) or {}
    rag = ("Cultural rules: avoid literal domestic slogans; localize idioms; respect "
           "local humor and platform norms; avoid over-claiming; adapt to local values.")
    for scen in CF.SCENARIOS:
        if scen in recs:
            continue
        brief = personas_brief(mk)
        msgs = [{"role":"system","content":"You are an LLM with retrieved cultural rules. "
                 "Produce a market-ready strategy in one pass. JSON only."},
                {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}. Scenario: "
                 f"{CF.SCENARIO_DESC[scen]}\nRetrieved rules: {rag}\nAudience:\n{brief}\n"
                 f"Return ONLY JSON: {CF.STRAT_SCHEMA}"}]
        s_obj, _ = chat_json(msgs, schema_hint=CF.STRAT_SCHEMA,
                             tag=f"abl:rag_llm:{mk}:{scen}", temperature=0.7, max_tokens=1500)
        recs[scen] = eval_strategy(mk, s_obj, cs, scen, "rag_llm")
        save("rag_llm", mk, recs)
    return recs

def cond_single_llm_cot(mk):
    """Single LLM + CoT: one pass persona+strategy+self-risk. Deploy its strategy, eval."""
    cs = cards(mk); recs = load_if("single_llm_cot", mk) or {}
    for scen in CF.SCENARIOS:
        if scen in recs:
            continue
        brief = personas_brief(mk)
        msgs = [{"role":"system","content":"Think step by step (persona -> strategy -> "
                 "self-check risks), then output the final strategy. JSON only."},
                {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}. Scenario: "
                 f"{CF.SCENARIO_DESC[scen]}\nAudience:\n{brief}\nReason briefly, then "
                 f"return ONLY JSON: {CF.STRAT_SCHEMA}"}]
        s_obj, _ = chat_json(msgs, schema_hint=CF.STRAT_SCHEMA,
                             tag=f"abl:single_cot:{mk}:{scen}", temperature=0.7, max_tokens=1600)
        recs[scen] = eval_strategy(mk, s_obj, cs, scen, "single_llm_cot")
        save("single_llm_cot", mk, recs)
    return recs

CONDS = {
    "wo_CulturalCheck": cond_wo_cultural_check,
    "wo_CRFE": cond_wo_crfe,
    "wo_CPAC": cond_wo_cpac,
    "rag_llm": cond_rag_llm,
    "single_llm_cot": cond_single_llm_cot,
}

if __name__ == "__main__":
    args = sys.argv[1:]
    conds = [a for a in args if a in CONDS] or list(CONDS)
    mks = [a for a in args if a in MARKETS] or MARKETS
    for cond in conds:
        for mk in mks:
            existing = load_if(cond, mk)
            if existing is not None and len(existing) >= len(CF.SCENARIOS):
                print(f"{cond}/{mk}: already done"); continue
            CONDS[cond](mk)
            print(f"{cond}/{mk}: done")
    print("ABLATION_RUN_DONE")
