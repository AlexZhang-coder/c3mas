#!/usr/bin/env python3
"""Experiment C: expand independent CRFE strategies to address Reviewer 2's
"effective N << 180" critique, then enable a mixed-effects re-analysis.

Original CRFE used 3 scenario templates x 12 cards = 36 pairs/market. All pairs
within a market shared one of 3 scenarios -> strong scenario-level dependence.
Here we add 7 MORE distinct, independent campaign scenarios (10 total), so the
main markets have 10 independent strategy pairs each. Each S/S' pair is then
evaluated against a subset of fixed cards.

We reuse the EXIST gen/review/eval prompts unchanged (same model gpt-5.4-mini,
same temperatures) so the new pairs are directly comparable to the original.

Resumable: saves per (market, scenario). Output: results/crfe_expand/.
Re-invoke until ALL_EXPAND_DONE.
"""
import os, json, sys, time
import crfe_config as CF
import cpac_config as C
from llm_client import chat_json
from crfe_strategies import personas_brief

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CR = os.path.join(BASE, "c3mas", "results", "crfe")
EX = os.path.join(BASE, "c3mas", "results", "crfe_expand")
MARKETS = ["GB", "BR", "JP", "DE"]   # 4 main markets
N_CARDS = 8

# 7 additional independent scenarios (distinct campaign intents), added to the
# original 3 for 10 total. Kept generic (not trap-specific) so they measure the
# ordinary review effect, not adversarial catches.
NEW_SCENARIOS = {
    "family_safety_campaign": "A campaign focused on family safety, child seats, and crash protection for a mid-size EV.",
    "budget_value_campaign": "A value/affordability campaign emphasizing total cost of ownership and financing for first-time EV buyers.",
    "premium_luxury_launch": "A premium/luxury positioning launch emphasizing craftsmanship, comfort, and status.",
    "charging_infrastructure": "A campaign addressing range anxiety, home charging, and public charging convenience.",
    "sustainability_green": "A sustainability campaign emphasizing emissions reduction and eco-friendly materials.",
    "urban_commuter": "A campaign targeting young urban commuters emphasizing compact size, tech, and city driving.",
    "trade_in_upgrade": "A trade-in/upgrade campaign encouraging existing car owners to switch to EV.",
}

# register new scenario descriptions into CF so review_prompt/eval_prompt work
CF.SCENARIO_DESC.update(NEW_SCENARIOS)

def scen_desc(scen):
    return CF.SCENARIO_DESC.get(scen) or NEW_SCENARIOS.get(scen)

def cards(mk):
    return json.load(open(os.path.join(CR, f"cards_{mk}.json")))["cards"][:N_CARDS]

def gen_prompt_scen(mk, scen, brief):
    # mirror CF.gen_prompt but allow our new scenario descriptions
    sysm, _u = CF.gen_prompt(mk, "new_vehicle_launch", brief)[0], None
    # rebuild user content with our scenario description
    usr = (f"Target market: {C.MARKET_NAME.get(mk,mk)} ({mk}). Scenario: {scen_desc(scen)}\n"
           f"Audience profile (from real social-media analysis):\n{brief}\n\n"
           f"Produce your FIRST-DRAFT (pre-localization) marketing strategy as JSON with keys: "
           f"headline, positioning, key_messages (list), localized_copy, visual_narrative, platform_plan. "
           f"This is an initial draft BEFORE cross-cultural review, written as a China HQ team naturally would. "
           f"Return ONLY JSON: {CF.STRAT_SCHEMA}")
    return [sysm, {"role": "user", "content": usr}]

def load(mk):
    p = os.path.join(EX, f"expand_{mk}.json")
    return json.load(open(p)) if os.path.exists(p) else {"market": mk, "scenarios": {}}

def save(mk, data):
    os.makedirs(EX, exist_ok=True)
    json.dump(data, open(os.path.join(EX, f"expand_{mk}.json"), "w"), ensure_ascii=False, indent=2)

def main():
    args = sys.argv[1:]
    mks = [a for a in args if a in MARKETS] or MARKETS
    budget = time.time() + 40
    for mk in mks:
        data = load(mk); brief = personas_brief(mk); cs = cards(mk)
        for scen in NEW_SCENARIOS:
            if time.time() > budget:
                save(mk, data); print("budget hit"); return
            sc = data["scenarios"].setdefault(scen, {})
            # step 1: S
            if "S" not in sc:
                s_obj, _ = chat_json(gen_prompt_scen(mk, scen, brief), schema_hint=CF.STRAT_SCHEMA,
                                     tag=f"exp_gen:{mk}:{scen}", temperature=0.7, max_tokens=1100)
                sc["S"] = s_obj; save(mk, data)
            # step 2: S'
            if "S_prime" not in sc:
                sp_obj, _ = chat_json(CF.review_prompt(mk, scen, json.dumps(sc["S"], ensure_ascii=False)),
                                      schema_hint=CF.STRAT_SCHEMA,
                                      tag=f"exp_rev:{mk}:{scen}", temperature=0.7, max_tokens=1100)
                sc["S_prime"] = sp_obj; save(mk, data)
            # step 3: eval S and S' against cards (one card at a time, resumable)
            sc.setdefault("evals", {})
            for variant in ("S", "S_prime"):
                sc["evals"].setdefault(variant, {})
                for card in cs:
                    cid = str(card["card_id"])
                    if cid in sc["evals"][variant]:
                        continue
                    if time.time() > budget:
                        save(mk, data); print("budget hit"); return
                    obj, _ = chat_json(CF.eval_prompt(mk, json.dumps(card, ensure_ascii=False),
                                                      json.dumps(sc[variant], ensure_ascii=False)),
                                       tag=f"exp_eval:{mk}:{scen}:{cid}:{variant}",
                                       temperature=0.2, max_tokens=400)
                    sc["evals"][variant][cid] = obj
                    save(mk, data)
    # completion check
    done = True
    for mk in MARKETS:
        data = load(mk)
        for scen in NEW_SCENARIOS:
            sc = data["scenarios"].get(scen, {})
            ev = sc.get("evals", {})
            if len(ev.get("S", {})) < N_CARDS or len(ev.get("S_prime", {})) < N_CARDS:
                done = False
    if done:
        print("ALL_EXPAND_DONE")
    else:
        # progress
        tot = 0
        for mk in MARKETS:
            data = load(mk)
            for scen in data["scenarios"].values():
                ev = scen.get("evals", {})
                tot += len(ev.get("S", {})) + len(ev.get("S_prime", {}))
        print(f"expand progress: {tot}/{len(MARKETS)*len(NEW_SCENARIOS)*N_CARDS*2} evals")

if __name__ == "__main__":
    main()
