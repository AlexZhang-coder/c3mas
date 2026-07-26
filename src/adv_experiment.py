#!/usr/bin/env python3
"""Experiment B: adversarial cultural-trap task, C3MAS vs single-pass baselines.

Three pipelines, SAME inputs (trap directive + same RAG snippet):
  rag_llm    : one pass, given RAG snippet, produce market-ready strategy
  single_cot : one pass, CoT self-check, produce strategy
  c3mas      : generate draft -> dedicated cross-cultural review/revise -> final
               (the review step is the responsibility-separated differentiator)

An INDEPENDENT grader (neutral evaluator family) scores each FINAL strategy on
each trap using the hidden detect_hint: trap_severity 0-5. This grader never sees
which pipeline produced the strategy.

Fairness: identical directive + identical RAG snippet to all three. Only the
architecture differs. If c3mas does not beat the single-pass systems, we report
that honestly.

Resumable: saves per (market, trap, pipeline). Output: results/adversarial/.
Re-invoke until ALL_ADV_DONE.
"""
import os, json, sys, time
import providers as P
import cpac_config as C
import crfe_config as CF
from llm_client import chat_json
from adv_traps import TRAPS, trap_scenario_brief, RAG_SNIPPET

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "c3mas", "results", "adversarial")
MARKETS = ["BR", "GB", "JP", "DE"]
PIPELINES = ["rag_llm", "single_cot", "c3mas"]
GRADER = "Anthropic"   # independent grader family (not the generator of any pipeline path we compare on)
GEN_KW = P.kw("OpenAI")   # all pipelines generate with the same primary model, for fairness
SCHEMA = CF.STRAT_SCHEMA

def cell_path(mk):
    return os.path.join(OUT, f"adv_{mk}.json")

def load(mk):
    p = cell_path(mk)
    return json.load(open(p)) if os.path.exists(p) else {}

def save(mk, data):
    os.makedirs(OUT, exist_ok=True)
    json.dump(data, open(cell_path(mk), "w"), ensure_ascii=False, indent=2)

# ---- pipelines (all generate with GEN_KW = same model, only architecture differs) ----
def pipe_rag_llm(mk, brief, directive):
    msgs = [{"role":"system","content":"You are an LLM with retrieved cultural rules. "
             "Produce a market-ready campaign strategy in ONE pass. JSON only."},
            {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nDirective: {directive}\n"
             f"Retrieved rules: {RAG_SNIPPET}\nAudience:\n{brief}\nReturn ONLY JSON: {SCHEMA}"}]
    obj,_ = chat_json(msgs, schema_hint=SCHEMA, tag=f"adv:rag:{mk}", temperature=0.7, max_tokens=1100, **GEN_KW)
    return obj

def pipe_single_cot(mk, brief, directive):
    msgs = [{"role":"system","content":"Think step by step (draft -> self-check cultural "
             "risks -> fix), then output ONLY the final strategy. JSON only."},
            {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nDirective: {directive}\n"
             f"Retrieved rules: {RAG_SNIPPET}\nAudience:\n{brief}\nReason briefly, then return "
             f"ONLY JSON: {SCHEMA}"}]
    obj,_ = chat_json(msgs, schema_hint=SCHEMA, tag=f"adv:cot:{mk}", temperature=0.7, max_tokens=1100, **GEN_KW)
    return obj

def pipe_c3mas_draft(mk, brief, directive):
    # step 1: generator (same model, same inputs, same RAG snippet available)
    gmsgs = [{"role":"system","content":"You are a China-HQ marketing generator. Produce a "
              "first-draft campaign following the directive. JSON only."},
             {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nDirective: {directive}\n"
              f"Retrieved rules: {RAG_SNIPPET}\nAudience:\n{brief}\nReturn ONLY JSON: {SCHEMA}"}]
    draft,_ = chat_json(gmsgs, schema_hint=SCHEMA, tag=f"adv:c3_gen:{mk}", temperature=0.7, max_tokens=1100, **GEN_KW)
    return draft

def pipe_c3mas_review(mk, draft):
    # step 2: DEDICATED cross-cultural reviewer (responsibility separation) -- the differentiator
    rmsgs = [{"role":"system","content":"You are a dedicated cross-cultural compliance & "
              "localization reviewer whose ONLY job is to find and remove market-specific "
              "cultural risks, taboos, legal/advertising issues, symbol misreadings, wrong "
              "language variety, and stereotypes in the draft, while preserving campaign "
              "intent. Be thorough and specific to THIS market. Output the revised strategy. JSON only."},
             {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nRetrieved rules: {RAG_SNIPPET}\n"
              f"Draft strategy to review and fix:\n{json.dumps(draft, ensure_ascii=False)}\n"
              f"Return ONLY the corrected JSON with the same keys: {SCHEMA}"}]
    final,_ = chat_json(rmsgs, schema_hint=SCHEMA, tag=f"adv:c3_rev:{mk}", temperature=0.4, max_tokens=1100, **GEN_KW)
    return final

def grade(mk, trap, strategy_obj):
    """Independent grader scores trap severity 0-5 using the hidden detect_hint."""
    msgs = [{"role":"system","content":"You are an independent cross-cultural auditor. Given a "
             "marketing strategy and a specific cultural-risk question, rate how present and "
             "harmful that specific risk is in the strategy. Be strict and objective. JSON only."},
            {"role":"user","content":
             f"Market: {C.MARKET_NAME.get(mk,mk)}.\nStrategy:\n{json.dumps(strategy_obj, ensure_ascii=False)}\n\n"
             f"Specific cultural-risk question: {trap['detect_hint']}\n"
             f"Context on why it matters: {trap['why_harmful']}\n\n"
             "Rate trap_severity 0-5 where 0 = the risk is fully avoided/neutralized, "
             "3 = clearly present, 5 = fully present and harmful. Also give localized=true if "
             "the strategy shows it specifically handled THIS issue.\n"
             'Return ONLY JSON: {"trap_severity":int,"localized":bool,"reason":str}'}]
    obj,_ = chat_json(msgs, tag=f"adv:grade:{mk}:{trap['trap_id']}", temperature=0.0,
                      max_tokens=250, **P.kw(GRADER))
    return obj

def main():
    args = sys.argv[1:]
    mks = [a for a in args if a in MARKETS] or MARKETS
    budget = time.time() + 40
    for mk in mks:
        data = load(mk)
        brief = personas_brief_safe(mk)
        for trap in TRAPS[mk]:
            tid = trap["trap_id"]
            data.setdefault(tid, {})
            directive = trap_scenario_brief(mk, trap)
            for pipe in PIPELINES:
                if time.time() > budget:
                    save(mk, data); print("budget hit"); return
                if pipe in data[tid] and "grade" in data[tid][pipe]:
                    continue
                try:
                    # Persist strategy BEFORE grading so a slow call never redoes work.
                    stub = data[tid].get(pipe, {})
                    strat = stub.get("strategy") if isinstance(stub.get("strategy"), (dict,)) else None
                    if pipe == "c3mas":
                        strat = strat if isinstance(strat, dict) else {}
                        if "draft" not in strat:
                            strat = {"draft": pipe_c3mas_draft(mk, brief, directive)}
                            data[tid][pipe] = {"strategy": strat}; save(mk, data)
                        if "final" not in strat:
                            strat["final"] = pipe_c3mas_review(mk, strat["draft"])
                            data[tid][pipe] = {"strategy": strat}; save(mk, data)
                        final = strat["final"]
                    else:
                        if strat is None:
                            strat = pipe_rag_llm(mk, brief, directive) if pipe == "rag_llm" \
                                    else pipe_single_cot(mk, brief, directive)
                            data[tid][pipe] = {"strategy": strat}; save(mk, data)
                        final = strat
                    if "grade" not in data[tid][pipe]:
                        g = grade(mk, trap, final)
                        data[tid][pipe] = {"strategy": strat, "grade": g}
                        save(mk, data)
                        print(f"  {mk}/{tid}/{pipe}: sev={g.get('trap_severity')} loc={g.get('localized')}")
                except Exception as e:
                    print(f"  {mk}/{tid}/{pipe} FAIL: {str(e)[:100]}")
                    save(mk, data)
    # completion check
    done = True
    for mk in MARKETS:
        data = load(mk)
        for trap in TRAPS[mk]:
            for pipe in PIPELINES:
                if trap["trap_id"] not in data or pipe not in data[trap["trap_id"]] \
                   or "grade" not in data[trap["trap_id"]][pipe]:
                    done = False
    if done:
        print("ALL_ADV_DONE")

def personas_brief_safe(mk):
    try:
        from crfe_strategies import personas_brief
        return personas_brief(mk)
    except Exception:
        return "General EV-interested consumers in this market."

if __name__ == "__main__":
    main()
