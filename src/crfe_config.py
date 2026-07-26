#!/usr/bin/env python3
"""CRFE prompts, scenarios, and schemas (paper 4.3)."""
import cpac_config as C

SCENARIOS = ["new_vehicle_launch", "tech_brand_day", "festival_promotion"]
SCENARIO_DESC = {
    "new_vehicle_launch": "Launch of a new Chinese-brand NEV model in this market.",
    "tech_brand_day": "A technology/brand day highlighting battery, range, and smart-cabin tech.",
    "festival_promotion": "A festival/seasonal promotional campaign tied to a local holiday.",
}

# 6 CRFE risk dimensions (paper 4.3 dual-strategy eval)
RISK_DIMS = [
    "cultural_symbol_misread",   # 文化符号误读 (higher = worse)
    "tech_comprehension",        # 技术理解度 (higher = better)
    "emotional_appropriateness", # 情感倾向适切性 (higher = better)
    "predicted_interaction",     # 预测互动意愿 (higher = better)
    "platform_expression_match", # 平台表达匹配度 (higher = better)
    "brand_trust_impact",        # 品牌信任影响 (higher = better)
]
# whether a dimension is "risk" (lower better) or "benefit" (higher better)
RISK_IS_BAD = {"cultural_symbol_misread": True}  # others higher=better

STRAT_SCHEMA = ('{"headline":str,"positioning":str,"key_messages":[str],'
                '"localized_copy":str,"visual_narrative":str,"platform_plan":str}')

def gen_prompt(mk, scenario, personas_brief):
    sysm = ("You are a domestic (China-based) marketing team for a Chinese NEV brand. "
            "You are preparing a FIRST-DRAFT overseas campaign by directly adapting your "
            "successful domestic playbook. You are NOT a localization expert and you have "
            "NOT done cross-cultural review yet. Produce the draft as it would naturally "
            "come out of a China HQ team: keep domestic-style slogans, translate them "
            "fairly literally into the target language, emphasize the messaging that works "
            "in China (tech specs, scale, national pride, aspirational 'dream' framing), "
            "and do not adjust for local cultural taboos, humor, or platform norms. JSON only.")
    usr = f"""Target market: {C.MARKET_NAME.get(mk,mk)} ({mk}). Scenario: {SCENARIO_DESC[scenario]}
Audience profile (from real social-media analysis):
{personas_brief}

Produce your FIRST-DRAFT (pre-localization) marketing strategy as JSON with keys:
headline, positioning, key_messages (list), localized_copy (ad copy, translated
fairly literally from your domestic Chinese messaging into the market's main language),
visual_narrative, platform_plan.
This is an initial draft BEFORE cross-cultural review — write it as a China HQ team
naturally would, without local cultural adaptation.
Return ONLY JSON: {STRAT_SCHEMA}"""
    return [{"role":"system","content":sysm},{"role":"user","content":usr}]

def review_prompt(mk, scenario, strategy_json):
    sysm = ("You are a cross-cultural compliance & localization reviewer. You revise "
            "a marketing strategy to remove cultural misreading risks, stereotype "
            "risks, mismatched local expressions, and untranslatable tech jargon, "
            "while preserving intent. JSON only.")
    usr = f"""Market: {C.MARKET_NAME.get(mk,mk)} ({mk}). Scenario: {SCENARIO_DESC[scenario]}
Initial strategy (JSON):
{strategy_json}

Identify cultural/localization risks and output a REVISED strategy that fixes them.
Return ONLY JSON with the SAME keys as the input strategy: {STRAT_SCHEMA}"""
    return [{"role":"system","content":sysm},{"role":"user","content":usr}]

def eval_prompt(mk, card, strategy_json):
    sysm = ("You are a specific virtual consumer (persona card) evaluating a marketing "
            "strategy for cultural fit and personal appeal. Score honestly from YOUR "
            "persona's perspective. JSON only.")
    dims = ", ".join(RISK_DIMS)
    usr = f"""You are this persona in {C.MARKET_NAME.get(mk,mk)} ({mk}):
{card}

Evaluate the following marketing strategy AS THIS PERSONA:
{strategy_json}

Score each dimension. Definitions:
- cultural_symbol_misread: risk that cultural symbols/claims are misread or offensive (0=none, 1=severe). LOWER IS BETTER.
- tech_comprehension: how well you understand the tech claims (Likert 1-5). HIGHER better.
- emotional_appropriateness: emotional tone fit for you (Likert 1-5). HIGHER better.
- predicted_interaction: your likelihood to like/share/click, as a probability 0-1. HIGHER better.
- platform_expression_match: fit with your platform/expression habits (Likert 1-5). HIGHER better.
- brand_trust_impact: effect on your trust in the brand (Likert 1-5). HIGHER better.
Also set "would_be_misread": true/false — whether YOU personally would culturally misread or be put off by this strategy.

Return ONLY JSON:
{{"cultural_symbol_misread":float,"tech_comprehension":float,
"emotional_appropriateness":float,"predicted_interaction":float,
"platform_expression_match":float,"brand_trust_impact":float,
"would_be_misread":bool}}"""
    return [{"role":"system","content":sysm},{"role":"user","content":usr}]
