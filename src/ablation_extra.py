#!/usr/bin/env python3
"""Two extra ablations (paper Table 6): w/o Schema Validation, w/o Fixed Cards.

w/o Schema: run evaluation calls WITHOUT the response_format=json_object and
without schema-hint repair; measure format error rate (fraction of raw replies
not parseable as JSON on first try) + retries, and final misread after best-effort.

w/o Fixed Cards: instead of the fixed 12 cards, regenerate a fresh set of virtual
audience cards on EACH evaluation round; measure the run-to-run variance
(std of misread rate across R rounds) vs the fixed-card baseline variance.

Markets BR + GB. Output: results/ablation/wo_Schema_{MK}.json,
results/ablation/wo_FixedCards_{MK}.json. Resumable.
"""
import os, json, sys, threading, re
from concurrent.futures import ThreadPoolExecutor, as_completed
import crfe_config as CF
import cpac_config as C
from llm_client import chat, _extract_json, chat_json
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

# ---- w/o Schema: measure format error rate ----
def run_wo_schema(mk):
    op = os.path.join(AB, f"wo_Schema_{mk}.json")
    if os.path.exists(op):
        d = json.load(open(op))
        if d.get("done"): print(f"wo_Schema/{mk} done"); return
    strat = strategies(mk); cs = cards(mk)
    tasks = []
    for scen, sp in strat.items():
        for card in cs:
            tasks.append((scen, card, sp["S_prime"]))
    lock = threading.Lock()
    recs = []
    def do(t):
        scen, card, strat_obj = t
        # NO response_format json; free text output, single attempt (no repair)
        msgs = CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                              json.dumps(strat_obj, ensure_ascii=False))
        res = chat(msgs, tag=f"abl:wo_Schema:{mk}:{scen}:{card['card_id']}",
                   temperature=0.2, max_tokens=400, response_json=False)
        raw = res["content"]
        # format error = not parseable as strict JSON on first try
        try:
            json.loads(raw.strip()); fmt_err = 0; obj = json.loads(raw.strip())
        except Exception:
            obj = _extract_json(raw); fmt_err = 1
        misread = None
        if obj and isinstance(obj, dict):
            misread = 1 if obj.get("would_be_misread") else 0
        return dict(scen=scen, card=card["card_id"], fmt_err=fmt_err,
                    parsed=(obj is not None), misread=misread)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(do, t) for t in tasks]
        for fut in as_completed(futs):
            try: recs.append(fut.result())
            except Exception as e: print("  fail", e)
    n = len(recs)
    fmt_err_rate = 100.0*sum(r["fmt_err"] for r in recs)/n
    parse_ok = sum(1 for r in recs if r["parsed"])
    mis = [r["misread"] for r in recs if r["misread"] is not None]
    misread_rate = 100.0*sum(mis)/len(mis) if mis else None
    out = dict(done=True, market=mk, n=n, format_error_rate_pct=fmt_err_rate,
               parse_success=parse_ok, misread_rate_pct=misread_rate, recs=recs)
    os.makedirs(AB, exist_ok=True); json.dump(out, open(op,"w"), ensure_ascii=False)
    print(f"wo_Schema/{mk}: fmt_err={fmt_err_rate:.1f}% misread={misread_rate}")

# ---- w/o Fixed Cards: regenerate cards each round, measure variance ----
CARD_SCHEMA = ('{"cards":[{"card_id":str,"demographics_summary":str,'
   '"consumption_behavior":str,"cultural_values":[str],'
   '"language_platform_habits":str,"source_cluster":int}]}')

def gen_dynamic_cards(mk, round_id):
    """Regenerate a fresh set of N_CARDS cards (dynamic, not fixed)."""
    personas = json.load(open(os.path.join(CR.replace("crfe","stage2"), f"{mk}_personas.json")))
    briefs = "\n".join(f"- {p['persona'].get('persona_summary','')[:120]}" for p in personas[:6])
    sysm = ("Generate diverse virtual consumer cards for evaluating marketing. JSON only.")
    usr = (f"Market {C.MARKET_NAME.get(mk,mk)}. Based on these audience notes:\n{briefs}\n"
           f"Generate {N_CARDS} varied persona cards. Return ONLY JSON: {CARD_SCHEMA}")
    obj,_ = chat_json([{"role":"system","content":sysm},{"role":"user","content":usr}],
                      schema_hint=CARD_SCHEMA, tag=f"abl:woFixed:cards:{mk}:r{round_id}",
                      temperature=0.9, max_tokens=2200)  # high temp -> variability
    return obj.get("cards", [])[:N_CARDS]

def run_wo_fixedcards(mk, R=4):
    op = os.path.join(AB, f"wo_FixedCards_{mk}.json")
    data = json.load(open(op)) if os.path.exists(op) else {"market": mk, "rounds": {}}
    strat = strategies(mk)
    for r in range(R):
        if str(r) in data["rounds"]:
            continue
        dyn_cards = gen_dynamic_cards(mk, r)
        if not dyn_cards:
            continue
        # evaluate S' against these dynamic cards
        mis = []
        lock = threading.Lock()
        def do(args):
            scen, sp, card = args
            obj,_ = chat_json(CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                                             json.dumps(sp["S_prime"], ensure_ascii=False)),
                              tag=f"abl:woFixed:{mk}:r{r}:{scen}", temperature=0.2, max_tokens=400)
            return 1 if obj.get("would_be_misread") else 0
        tasks = [(scen, sp, card) for scen, sp in strat.items() for card in dyn_cards]
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs=[ex.submit(do,t) for t in tasks]
            for fut in as_completed(futs):
                try: mis.append(fut.result())
                except Exception as e: print("  fail",e)
        rate = 100.0*sum(mis)/len(mis) if mis else 0
        data["rounds"][str(r)] = dict(n=len(mis), misread_rate=rate)
        json.dump(data, open(op,"w"), ensure_ascii=False)
        print(f"wo_FixedCards/{mk} round {r}: misread={rate:.1f}%")
    return len(data["rounds"]) >= R

if __name__ == "__main__":
    args = sys.argv[1:]
    what = [a for a in args if a in ("schema","fixedcards")]
    mks = [a for a in args if a in MARKETS] or MARKETS
    if not what or "schema" in what:
        for mk in mks: run_wo_schema(mk)
    if not what or "fixedcards" in what:
        for mk in mks: run_wo_fixedcards(mk)
    print("ABLATION_EXTRA_DONE")
