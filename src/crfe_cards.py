#!/usr/bin/env python3
"""CRFE step 0: build FIXED virtual persona cards (paper 4.3).

12 cards per market, grounded in that market's real CPAC output (cluster
personas + dimension profile). Cards are generated ONCE and then frozen
(saved to results/crfe/cards_{MK}.json). Evaluation reuses these fixed cards
across all strategies so the evaluation condition is stable.

Each card: demographics_summary, consumption_behavior, cultural_values (list),
language_platform_habits, source_cluster (which CPAC cluster it derives from).
"""
import os, json, sys
import cpac_config as C
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2 = os.path.join(BASE, "c3mas", "results", "stage2")
CR = os.path.join(BASE, "c3mas", "results", "crfe")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
CARDS_PER_MARKET = 12

CARD_SCHEMA = ('{"cards":[{"card_id":str,"demographics_summary":str,'
   '"consumption_behavior":str,"cultural_values":[str],'
   '"language_platform_habits":str,"source_cluster":int}]}')

def build_prompt(mk, personas):
    blocks = []
    for d in personas:
        p = d["persona"]
        blocks.append(json.dumps({
            "cluster": d["cluster"],
            "tags": p.get("dynamic_persona_tags", []),
            "pain_points": p.get("user_pain_points", []),
            "drivers": p.get("psychological_drivers", []),
            "summary": p.get("persona_summary", ""),
            "dimension_scores": p.get("dimension_scores", {}),
        }, ensure_ascii=False))
    joined = "\n".join(blocks)
    sys = ("You construct fixed virtual persona cards for evaluating cross-cultural "
           "marketing strategies for Chinese NEV brands. Cards must be realistic, "
           "diverse, and grounded in the provided market clusters. Output valid JSON only.")
    usr = f"""Market: {C.MARKET_NAME.get(mk, mk)} ({mk}).
Below are this market's audience clusters from real social-media analysis (CPAC output):
{joined}

Create EXACTLY {CARDS_PER_MARKET} distinct virtual persona cards representing the
range of real buyers in this market. Spread them across the clusters above
(use source_cluster to indicate the primary cluster each card derives from;
cover as many clusters as possible). Each card MUST have:
- card_id: like "{mk}-01"
- demographics_summary: age range, family structure, occupation type
- consumption_behavior: purchase budget, info channels, decision cycle
- cultural_values: list of 2-4 value tags (e.g. "collectivist leaning", "eco identity")
- language_platform_habits: preferred platforms & info-reception style
- source_cluster: integer cluster id this card is grounded in

Return ONLY JSON of shape: {CARD_SCHEMA}
"""
    return [{"role": "system", "content": sys}, {"role": "user", "content": usr}]

def run_market(mk):
    os.makedirs(CR, exist_ok=True)
    out = os.path.join(CR, f"cards_{mk}.json")
    if os.path.exists(out):
        cards = json.load(open(out))
        if len(cards.get("cards", [])) >= CARDS_PER_MARKET:
            print(f"{mk}: already have {len(cards['cards'])} cards"); return True
    personas = json.load(open(os.path.join(S2, f"{mk}_personas.json")))
    obj, model = chat_json(build_prompt(mk, personas), schema_hint=CARD_SCHEMA,
                           tag=f"crfe_cards:{mk}", temperature=0.4, max_tokens=3000)
    cards = obj.get("cards", [])
    # normalize count
    cards = cards[:CARDS_PER_MARKET]
    json.dump({"market": mk, "n": len(cards), "model": model, "cards": cards},
              open(out, "w"), ensure_ascii=False, indent=2)
    print(f"{mk}: built {len(cards)} cards (model {model})")
    return len(cards) >= CARDS_PER_MARKET

if __name__ == "__main__":
    mks = [a for a in sys.argv[1:] if a in MARKETS] or MARKETS
    ok = all(run_market(m) for m in mks)
    print("ALL_CARDS_DONE" if ok else "INCOMPLETE")
