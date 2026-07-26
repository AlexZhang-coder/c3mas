#!/usr/bin/env python3
"""Four remaining baselines (paper Table 7):
  keyword_rule      : rule-based strategy from a fixed template + keyword slots (no LLM gen)
  tfidf_cluster     : TF-IDF top terms per market drive a templated strategy (no LLM persona)
  single_llm_schema : one LLM call with JSON schema producing final strategy
  camel_mas         : simplified 2-role CAMEL-style dialog (planner+writer), no CPAC/CRFE

Each produces a final strategy per (market,scenario), evaluated by the SAME GPT
evaluator against the 8 fixed cards -> comparable misread rate + cont risk + interaction.
Markets BR + GB. Resumable per (baseline,market). Output: results/ablation/{bl}_{MK}.json
"""
import os, json, sys, threading, re, math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import crfe_config as CF
import cpac_config as C
from llm_client import chat_json
from crfe_strategies import personas_brief

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
CLEAN = os.path.join(BASE, "clean")
AB = os.path.join(BASE, "c3mas", "results", "ablation")
MARKETS = ["BR", "GB"]
N_CARDS = 8
N_WORKERS = 8

def cards(mk):
    return json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_CARDS]

def eval_strategy(mk, strat_obj, scen, bl):
    cs = cards(mk); out = []
    lock = threading.Lock()
    def do(card):
        obj,_ = chat_json(CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                                         json.dumps(strat_obj, ensure_ascii=False)),
                          tag=f"bl:{bl}:{mk}:{scen}:{card['card_id']}", temperature=0.2, max_tokens=400)
        return obj
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs=[ex.submit(do,c) for c in cs]
        for f in as_completed(futs):
            try: out.append(f.result())
            except Exception as e: print("  eval fail",e)
    return out

def top_terms(mk, k=15):
    """TF-IDF-ish: top distinctive terms from this market vs others."""
    import pandas as pd
    texts = {}
    for m in MARKETS + ["JP","DE","TH"]:
        try:
            df = pd.read_csv(os.path.join(CLEAN, f"{m}_clean.csv"))
            texts[m] = " ".join(df["text"].astype(str).tolist()[:2000]).lower()
        except Exception: pass
    def toks(s): return re.findall(r"[a-zA-ZÀ-ÿ]{4,}", s)
    docs = {m: Counter(toks(t)) for m,t in texts.items()}
    N = len(docs)
    df_count = Counter()
    for m in docs:
        for w in docs[m]: df_count[w]+=1
    tf = docs[mk]
    scores = {}
    for w,c in tf.items():
        idf = math.log(N/(1+df_count[w]))
        scores[w] = c*idf
    return [w for w,_ in sorted(scores.items(), key=lambda x:-x[1])[:k]]

# ---- baselines ----
def bl_keyword_rule(mk, scen):
    """Deterministic templated strategy (no LLM). Domestic-style, minimal localization."""
    return {
        "headline": f"Advanced Chinese NEV for {C.MARKET_NAME.get(mk,mk)}",
        "positioning": "High-tech, long-range, value-for-money electric vehicle.",
        "key_messages": ["Leading battery tech", "Long range", "Competitive price", "Smart cabin"],
        "localized_copy": "Experience the future of mobility. Advanced technology, long range, great value.",
        "visual_narrative": "Sleek car, city skyline, tech overlays.",
        "platform_plan": "Post on X with product specs and images."}

def bl_tfidf_cluster(mk, scen):
    terms = top_terms(mk)
    return {
        "headline": f"NEV highlights for {C.MARKET_NAME.get(mk,mk)}",
        "positioning": "Strategy built from top market keywords (TF-IDF), no LLM persona.",
        "key_messages": terms[:5],
        "localized_copy": "Featuring: " + ", ".join(terms[:8]),
        "visual_narrative": "Keyword-driven imagery.",
        "platform_plan": "X posts emphasizing: " + ", ".join(terms[:4])}

def bl_single_llm_schema(mk, scen):
    brief = personas_brief(mk)
    msgs=[{"role":"system","content":"Produce a market-ready NEV strategy in ONE pass. JSON only."},
          {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}. Scenario: {CF.SCENARIO_DESC[scen]}\n"
           f"Audience:\n{brief}\nReturn ONLY JSON: {CF.STRAT_SCHEMA}"}]
    obj,_ = chat_json(msgs, schema_hint=CF.STRAT_SCHEMA, tag=f"bl:single_schema:{mk}:{scen}",
                      temperature=0.7, max_tokens=1500)
    return obj

def bl_camel_mas(mk, scen):
    """Simplified CAMEL: planner proposes brief, writer produces strategy. No CPAC/CRFE."""
    brief = personas_brief(mk)
    plan,_ = chat_json([{"role":"system","content":"You are a PLANNER agent. Output a short "
                         "campaign brief as JSON {\"brief\": str}."},
                        {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}, scenario "
                         f"{CF.SCENARIO_DESC[scen]}. Audience:\n{brief}\nReturn JSON {{\"brief\":str}}"}],
                       tag=f"bl:camel:plan:{mk}:{scen}", temperature=0.7, max_tokens=500)
    writer,_ = chat_json([{"role":"system","content":"You are a WRITER agent. Turn the brief into a "
                           "full strategy. JSON only."},
                          {"role":"user","content":f"Brief: {plan.get('brief','')}\n"
                           f"Return ONLY JSON: {CF.STRAT_SCHEMA}"}],
                         tag=f"bl:camel:write:{mk}:{scen}", temperature=0.7, max_tokens=1500)
    return writer

BASELINES = {
    "keyword_rule": bl_keyword_rule,
    "tfidf_cluster": bl_tfidf_cluster,
    "single_llm_schema": bl_single_llm_schema,
    "camel_mas": bl_camel_mas,
}

def run(bl, mk):
    op = os.path.join(AB, f"{bl}_{mk}.json")
    recs = json.load(open(op)) if os.path.exists(op) else {}
    for scen in CF.SCENARIOS:
        if scen in recs:
            continue
        strat = BASELINES[bl](mk, scen)
        recs[scen] = eval_strategy(mk, strat, scen, bl)
        os.makedirs(AB, exist_ok=True); json.dump(recs, open(op,"w"), ensure_ascii=False)
    return len(recs) >= len(CF.SCENARIOS)

if __name__ == "__main__":
    args = sys.argv[1:]
    bls = [a for a in args if a in BASELINES] or list(BASELINES)
    mks = [a for a in args if a in MARKETS] or MARKETS
    for bl in bls:
        for mk in mks:
            op = os.path.join(AB, f"{bl}_{mk}.json")
            if os.path.exists(op) and len(json.load(open(op))) >= len(CF.SCENARIOS):
                print(f"{bl}/{mk} done"); continue
            run(bl, mk); print(f"{bl}/{mk} done")
    print("BASELINES_EXTRA_DONE")
