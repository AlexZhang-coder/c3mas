#!/usr/bin/env python3
"""CPAC Stage 2: LLM persona tagging per cluster (temp 0.2, JSON schema).
Reads stage1 evidence, calls the LLM once per cluster, writes persona JSON.
Resumable: skips clusters already tagged. Re-invoke until ALL_TAGGED.

Output: results/stage2/{MK}_personas.json  (list of {cluster, persona, model})
"""
import os, json, sys
import cpac_config as C
from llm_client import chat_json

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S1 = os.path.join(BASE, "c3mas", "results", "stage1")
S2 = os.path.join(BASE, "c3mas", "results", "stage2")
MARKETS = ["GB", "BR", "JP", "DE", "TH"]
EVID_PER_CLUSTER = 30   # use top-30 of the 50 evidence posts (token budget)

def load_evidence(mk):
    by = {}
    for line in open(os.path.join(S1, f"{mk}_evidence.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(r["cluster"], []).append(r)
    for c in by:
        by[c] = sorted(by[c], key=lambda x: x["rank"])[:EVID_PER_CLUSTER]
    return by

def run_market(mk, budget_clusters=99):
    os.makedirs(S2, exist_ok=True)
    out_path = os.path.join(S2, f"{mk}_personas.json")
    done = {}
    if os.path.exists(out_path):
        done = {d["cluster"]: d for d in json.load(open(out_path))}
    by = load_evidence(mk)
    n_new = 0
    for c in sorted(by):
        if c in done:
            continue
        if n_new >= budget_clusters:
            break
        texts = [r["text"] for r in by[c]]
        persona, model = chat_json(C.persona_prompt(mk, texts),
                                   schema_hint=C.PERSONA_SCHEMA_HINT,
                                   tag=f"persona:{mk}:c{c}", temperature=0.2,
                                   max_tokens=1400)
        done[c] = dict(cluster=c, persona=persona, model=model)
        n_new += 1
        # persist after each call (resumable)
        json.dump([done[k] for k in sorted(done)], open(out_path, "w"),
                  ensure_ascii=False, indent=2)
        print(f"{mk} c{c} tagged -> tags={persona.get('dynamic_persona_tags')}")
    total_clusters = len(by)
    complete = len(done) >= total_clusters
    print(f"{mk}: {len(done)}/{total_clusters} clusters tagged"
          + (" COMPLETE" if complete else ""))
    return complete

if __name__ == "__main__":
    args = sys.argv[1:]
    budget = int(args[0]) if args and args[0].isdigit() else 99
    mks = [a for a in args if not a.isdigit()] or MARKETS
    all_done = True
    for mk in mks:
        c = run_market(mk, budget_clusters=budget)
        all_done = all_done and c
    if all_done:
        print("ALL_TAGGED")
