#!/usr/bin/env python3
"""Prompts for LLM-SIMULATED expert & user evaluation (paper 5.7).

IMPORTANT: this is explicitly SIMULATED pre-validation. The paper must state
the evaluators are LLMs, not humans, and list real human evaluation as future
work. Nothing here is presented as a real human study.

Experts are simulated with a DIFFERENT model family than the main CRFE
evaluator, to avoid self-preference. Users are simulated as market natives.
"""
import cpac_config as C

EXPERT_PROFILES = [
    ("cross_cultural_1", "cross-cultural communication scholar"),
    ("cross_cultural_2", "cross-cultural communication scholar"),
    ("cross_cultural_3", "cross-cultural communication scholar"),
    ("consumer_1", "consumer behavior researcher"),
    ("consumer_2", "consumer behavior researcher"),
    ("brand_1", "overseas brand consultant"),
    ("brand_2", "overseas brand consultant"),
    ("nev_1", "new-energy-vehicle industry analyst"),
]
# 6 expert scoring dimensions (paper 5.7)
EXPERT_DIMS = ["cultural_fit", "clarity", "tech_comprehension",
               "stereotype_risk", "brand_trust", "interaction_willingness"]
# stereotype_risk is reverse-coded (higher raw = worse); we invert in analysis.

EXPERT_SCHEMA = ('{"cultural_fit":float,"clarity":float,"tech_comprehension":float,'
                 '"stereotype_risk":float,"brand_trust":float,"interaction_willingness":float}')

def expert_prompt(profile_desc, mk, persona_summary, strategy_json):
    sysm = (f"You are a {profile_desc} performing a DOUBLE-BLIND expert review of a "
            f"cross-cultural marketing strategy. Score rigorously and independently "
            f"on a 1-5 Likert scale. JSON only.")
    usr = f"""Market: {C.MARKET_NAME.get(mk,mk)} ({mk}).
Audience persona (analysis output):
{persona_summary}

Marketing strategy under review:
{strategy_json}

Score 1-5 (5=best) on each dimension:
- cultural_fit: appropriateness for this market's culture
- clarity: message clarity
- tech_comprehension: how understandable the tech claims are
- stereotype_risk: risk of relying on stereotypes (1=high risk, 5=no risk)
- brand_trust: effect on brand trust
- interaction_willingness: likely audience engagement
Return ONLY JSON: {EXPERT_SCHEMA}"""
    return [{"role":"system","content":sysm},{"role":"user","content":usr}]

USER_SCHEMA = ('{"cultural_fit":float,"comprehension":float,'
               '"interaction_willingness":float,"prefer_revised":bool}')

def user_prompt(mk, card, strategy_S, strategy_Sprime):
    sysm = (f"You are a native consumer in {C.MARKET_NAME.get(mk,mk)} with basic EV "
            f"knowledge and moderate social-media use. Compare two ad strategies "
            f"honestly from your own cultural perspective. JSON only.")
    usr = f"""Your profile:
{card}

Strategy A:
{strategy_S}

Strategy B:
{strategy_Sprime}

Rate Strategy B (the one you'd more likely see deployed) 1-5 on cultural_fit,
comprehension, interaction_willingness; and set prefer_revised=true if you prefer
Strategy B over Strategy A.
Return ONLY JSON: {USER_SCHEMA}"""
    return [{"role":"system","content":sysm},{"role":"user","content":usr}]
