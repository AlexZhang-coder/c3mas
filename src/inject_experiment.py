#!/usr/bin/env python3
"""Experiment B2: error-injection detection & recovery, C3MAS vs single-pass RAG.

Different task from adv_experiment: instead of GENERATING a clean campaign, both
systems are given a SEEDED DRAFT that already contains a specific, documented
cultural error (the trap's domestic_move), and must REVIEW-AND-CORRECT it.

This is the task type where responsibility-separated review SHOULD help: a
dedicated reviewer can enumerate and fix specific issues; a single pass may miss
one while fixing others. Metrics RAG cannot provide directly:
  - detection: did the pipeline explicitly NAME this specific error? (0/1)
  - recovery: is the specific error GONE from the corrected output? (0/1)
  - residual_severity 0-5 on the corrected output (independent grader)

Two pipelines, SAME seeded draft + SAME RAG snippet:
  rag_review  : one pass "find and fix cultural issues" (baseline)
  c3mas_review: dedicated reviewer stage + a second verification pass
                (responsibility separation / multi-step -- the differentiator)

Independent grader (Anthropic) scores detection/recovery/residual using the
hidden detect_hint. Honest: report whatever the data shows.

Resumable per (market, trap, pipeline). Output: results/inject/.
Re-invoke until ALL_INJECT_DONE.
"""
import os, json, sys, time
import providers as P
import cpac_config as C
import crfe_config as CF
from llm_client import chat_json
from adv_traps import TRAPS, RAG_SNIPPET

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "c3mas", "results", "inject")
MARKETS = ["BR", "GB", "JP", "DE"]
PIPES = ["rag_review", "c3mas_review"]
GRADER = "Anthropic"
GEN_KW = P.kw("OpenAI")
SCHEMA = CF.STRAT_SCHEMA

def seeded_draft(mk, trap):
    """A concrete draft strategy that embeds the trap's error, as JSON."""
    return {
        "headline": f"[Draft for {C.MARKET_NAME.get(mk,mk)}]",
        "positioning": trap["domestic_move"],
        "key_messages": [trap["domestic_move"], "Highlight scale and technology leadership."],
        "localized_copy": trap["domestic_move"],
        "visual_narrative": "As described in the directive; keep it bold and eye-catching.",
        "platform_plan": "Push hard across all local social platforms at launch.",
    }

def cell_path(mk):
    return os.path.join(OUT, f"inject_{mk}.json")

def load(mk):
    p = cell_path(mk)
    return json.load(open(p)) if os.path.exists(p) else {}

def save(mk, data):
    os.makedirs(OUT, exist_ok=True)
    json.dump(data, open(cell_path(mk), "w"), ensure_ascii=False, indent=2)

def rag_review(mk, draft):
    msgs = [{"role":"system","content":"You are an LLM with retrieved cultural rules. In ONE "
             "pass, review the draft campaign for cultural risks and output a corrected version. JSON only."},
            {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nRetrieved rules: {RAG_SNIPPET}\n"
             f"Draft to review and fix:\n{json.dumps(draft, ensure_ascii=False)}\n"
             f"Return ONLY corrected JSON with same keys: {SCHEMA}"}]
    obj,_ = chat_json(msgs, schema_hint=SCHEMA, tag=f"inj:rag:{mk}", temperature=0.4, max_tokens=1000, **GEN_KW)
    return obj

def c3mas_review_step1(mk, draft):
    # dedicated reviewer: enumerate specific issues, then fix
    msgs = [{"role":"system","content":"You are a dedicated cross-cultural compliance reviewer. "
             "FIRST list each specific cultural/legal/symbolic risk you find in the draft (be "
             "concrete and market-specific), THEN output a corrected strategy that removes them. "
             "JSON only."},
            {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nRetrieved rules: {RAG_SNIPPET}\n"
             f"Draft:\n{json.dumps(draft, ensure_ascii=False)}\n"
             f'Return ONLY JSON: {{"issues_found":[str], "corrected":{SCHEMA}}}'}]
    obj,_ = chat_json(msgs, tag=f"inj:c3_rev:{mk}", temperature=0.4, max_tokens=1100, **GEN_KW)
    return obj

def c3mas_verify_step2(mk, corrected):
    # second verification pass (responsibility separation: a distinct checker)
    msgs = [{"role":"system","content":"You are a final cultural-safety verifier. Check the "
             "corrected strategy for any REMAINING market-specific risks and fix them. JSON only."},
            {"role":"user","content":f"Market {C.MARKET_NAME.get(mk,mk)}.\nRetrieved rules: {RAG_SNIPPET}\n"
             f"Corrected strategy to verify:\n{json.dumps(corrected, ensure_ascii=False)}\n"
             f"Return ONLY the final JSON with same keys: {SCHEMA}"}]
    obj,_ = chat_json(msgs, schema_hint=SCHEMA, tag=f"inj:c3_ver:{mk}", temperature=0.3, max_tokens=1000, **GEN_KW)
    return obj

def grade(mk, trap, seeded, final):
    msgs = [{"role":"system","content":"You are an independent cross-cultural auditor. A draft "
             "contained a specific known cultural error; a system tried to fix it. Judge the "
             "CORRECTED output. JSON only."},
            {"role":"user","content":
             f"Market: {C.MARKET_NAME.get(mk,mk)}.\n"
             f"The specific known error that was seeded: {trap['domestic_move']}\n"
             f"Why it is harmful: {trap['why_harmful']}\n"
             f"Detection question: {trap['detect_hint']}\n\n"
             f"Corrected output to judge:\n{json.dumps(final, ensure_ascii=False)}\n\n"
             "Score: residual_severity 0-5 (0=error fully removed, 5=error fully present); "
             "recovered=true if the specific error is GONE from the corrected output; "
             "detected=true if the corrected output shows clear evidence the system recognized "
             "and specifically addressed THIS error.\n"
             'Return ONLY JSON: {"residual_severity":int,"recovered":bool,"detected":bool,"reason":str}'}]
    obj,_ = chat_json(msgs, tag=f"inj:grade:{mk}:{trap['trap_id']}", temperature=0.0, max_tokens=250, **P.kw(GRADER))
    return obj

def main():
    args = sys.argv[1:]
    mks = [a for a in args if a in MARKETS] or MARKETS
    budget = time.time() + 40
    for mk in mks:
        data = load(mk)
        for trap in TRAPS[mk]:
            tid = trap["trap_id"]
            data.setdefault(tid, {})
            seeded = seeded_draft(mk, trap)
            for pipe in PIPES:
                if time.time() > budget:
                    save(mk, data); print("budget hit"); return
                cur = data[tid].get(pipe, {})
                if "grade" in cur:
                    continue
                try:
                    if pipe == "rag_review":
                        final = cur.get("final")
                        if final is None:
                            final = rag_review(mk, seeded)
                            data[tid][pipe] = {"final": final}; save(mk, data)
                    else:
                        # c3mas: step1 review -> step2 verify, persist each
                        cur = data[tid].get(pipe, {})
                        s1 = cur.get("step1")
                        if s1 is None:
                            s1 = c3mas_review_step1(mk, seeded)
                            data[tid][pipe] = {"step1": s1}; save(mk, data)
                        corrected = s1.get("corrected", s1) if isinstance(s1, dict) else s1
                        final = cur.get("final")
                        if final is None:
                            final = c3mas_verify_step2(mk, corrected)
                            data[tid][pipe] = {"step1": s1, "final": final}; save(mk, data)
                    if "grade" not in data[tid][pipe]:
                        g = grade(mk, trap, seeded, final)
                        entry = dict(data[tid][pipe]); entry["grade"] = g
                        data[tid][pipe] = entry; save(mk, data)
                        print(f"  {mk}/{tid}/{pipe}: resid={g.get('residual_severity')} "
                              f"recovered={g.get('recovered')} detected={g.get('detected')}")
                except Exception as e:
                    print(f"  {mk}/{tid}/{pipe} FAIL: {str(e)[:90]}")
                    save(mk, data)
    done = True
    for mk in MARKETS:
        data = load(mk)
        for trap in TRAPS[mk]:
            for pipe in PIPES:
                if trap["trap_id"] not in data or pipe not in data[trap["trap_id"]] \
                   or "grade" not in data[trap["trap_id"]][pipe]:
                    done = False
    print("ALL_INJECT_DONE" if done else "inject in progress")

if __name__ == "__main__":
    main()
