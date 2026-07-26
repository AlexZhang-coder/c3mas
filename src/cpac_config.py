#!/usr/bin/env python3
"""Shared CPAC config: the 8 high-level need dimensions (from paper 3.2/4.2),
JSON schema for persona tags, and prompt templates."""

# 8 predefined high-level need dimensions (paper 4.2 stage 3)
HIGH_LEVEL_DIMS = [
    "safety_trust",       # 安全信任
    "price_sensitivity",  # 价格敏感
    "family_scenario",    # 家庭场景
    "tech_rationality",   # 技术理性
    "green_value",        # 环保价值
    "social_sharing",     # 社交分享
    "service_charging",   # 服务与充电焦虑
    "brand_trust",        # 品牌信任
]
DIM_ZH = {
    "safety_trust": "安全信任", "price_sensitivity": "价格敏感",
    "family_scenario": "家庭场景", "tech_rationality": "技术理性",
    "green_value": "环保价值", "social_sharing": "社交分享",
    "service_charging": "服务与充电焦虑", "brand_trust": "品牌信任",
}

# persona tag JSON schema (paper 4.2 stage 2)
PERSONA_SCHEMA_HINT = (
    '{"dynamic_persona_tags": [str,...], "user_pain_points": [str,...], '
    '"psychological_drivers": [str,...], "media_preferences": [str,...], '
    '"audience_mix": [{"segment": str, "weight": float},...], '
    '"persona_summary": str, '
    '"dimension_scores": {"safety_trust": float, "price_sensitivity": float, '
    '"family_scenario": float, "tech_rationality": float, "green_value": float, '
    '"social_sharing": float, "service_charging": float, "brand_trust": float}}'
)

MARKET_NAME = {"GB": "United Kingdom", "BR": "Brazil", "JP": "Japan",
               "DE": "Germany", "TH": "Thailand"}

def persona_prompt(market, evidence_texts):
    joined = "\n".join(f"- {t[:280]}" for t in evidence_texts)
    sys = (
        "You are a cross-cultural market persona analyst for Chinese NEV (new "
        "energy vehicle) brands expanding overseas. You read social-media posts "
        "from one market cluster and produce a structured audience persona. "
        "Output MUST be a single valid JSON object, no prose."
    )
    usr = f"""Market: {MARKET_NAME.get(market, market)} ({market}).
Below are representative social-media posts from ONE audience cluster in this market.
Analyze them and produce a persona as JSON with EXACTLY these keys:
- dynamic_persona_tags: 3-6 short tags (in English) capturing this cluster's defining traits, e.g. "charging-anxiety", "price-sensitive family buyer".
- user_pain_points: list of concrete pain points expressed or implied.
- psychological_drivers: list of underlying motivations, e.g. "eco identity", "status signaling".
- media_preferences: platforms/content formats this audience seems to favor.
- audience_mix: list of {{"segment": str, "weight": float}} summing ~1.0.
- persona_summary: 2-3 sentence natural-language summary.
- dimension_scores: an object scoring how strongly THIS cluster expresses each of
  the 8 high-level need dimensions, each a float in [0,1]:
  safety_trust, price_sensitivity, family_scenario, tech_rationality,
  green_value, social_sharing, service_charging, brand_trust.
  These should reflect the cluster's emphasis; they need not sum to 1.

Posts:
{joined}

Return ONLY the JSON object.
"""
    return [{"role": "system", "content": sys}, {"role": "user", "content": usr}]
