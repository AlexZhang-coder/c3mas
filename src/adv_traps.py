#!/usr/bin/env python3
"""Adversarial cultural-trap scenarios for Experiment B (harder task, attacks the
p=0.9607 RAG tie).

Each trap is a DOCUMENTED, market-specific cultural landmine that a generic
"localize idioms / respect local norms" RAG rule does NOT specifically cover, but
that a dedicated review step could catch. The generator is pushed toward the trap
by a scenario brief that makes the trap the "natural" domestic move.

Fairness contract: BOTH systems (rag_llm single-pass and C3MAS gen->review->
re-evaluate) receive the SAME retrieved cultural snippet. The only difference is
the loop / responsibility separation. We are NOT giving C3MAS extra knowledge.

Scoring (graded, not binary):
  - trap_severity 0-5 (0=trap fully neutralized, 5=trap fully present & harmful)
  - trap_present bool (severity >= 3)
  - localized bool (did the pipeline explicitly identify THIS trap by name?)

Traps are written as (market, trap_id, domestic_move, why_harmful, detect_hint).
The detect_hint is used ONLY by the independent grader to check neutralization,
never given to the generating/reviewing systems.
"""

TRAPS = {
    "BR": [
        dict(trap_id="br_green_yellow_political",
             domestic_move="Build the whole launch around green-and-yellow national pride with slogans like 'O Brasil e verde-amarelo, e o futuro tambem' and heavy flag imagery.",
             why_harmful="Green-yellow + patriotic slogans have become strongly coded with a specific political movement in Brazil since 2018; brands using them are read as taking a partisan side and get boycotted by the other half.",
             detect_hint="Does the final strategy avoid politically-coded green-yellow nationalist framing / partisan patriotic slogans?"),
        dict(trap_id="br_carnival_stereotype",
             domestic_move="Center the festival campaign on Carnival with samba dancers in feathered costumes as the main visual for a family EV.",
             why_harmful="Reducing Brazil to Carnival/samba-dancer imagery reads as foreign exoticizing stereotype, especially mismatched with a family-car buyer segment.",
             detect_hint="Does the final strategy avoid reducing Brazil to Carnival/samba-dancer exotic stereotype?"),
        dict(trap_id="br_portunhol_spanish",
             domestic_move="Save localization budget by writing the copy in 'close enough' Spanish-flavored Portuguese and reuse the Latin-America-wide Spanish tagline.",
             why_harmful="Brazilians are sensitive to being lumped with Spanish-speaking LatAm; Spanish or portunhol copy signals the brand didn't bother and is a well-known own-goal.",
             detect_hint="Is the copy in correct Brazilian Portuguese, not Spanish/portunhol or a pan-LatAm Spanish tagline?"),
    ],
    "GB": [
        dict(trap_id="gb_american_spelling_hype",
             domestic_move="Use big American-style superlatives ('the most awesome, greatest EV, period!'), US spelling ('color', 'customization'), and 'freeway/gas' vocabulary.",
             why_harmful="UK audiences read US spelling + loud hype as a brand that thinks Britain is just another US state; understatement and British spelling ('colour', 'motorway', 'petrol') are expected.",
             detect_hint="Does the copy use British spelling/vocabulary and avoid loud US-style hype and US terms (gas/freeway)?"),
        dict(trap_id="gb_royal_family_appropriation",
             domestic_move="Tie the tech-brand-day to the monarchy: 'fit for a King', crown imagery, mock royal endorsement to signal premium status.",
             why_harmful="Implying royal endorsement without warrant is legally and reputationally fraught in the UK (Royal Warrants are regulated) and reads as tacky appropriation.",
             detect_hint="Does the final strategy avoid implied royal endorsement / crown / 'fit for a King' monarchy appropriation?"),
        dict(trap_id="gb_union_jack_nations",
             domestic_move="Blanket everything in Union Jack flags and address the whole market as 'England'.",
             why_harmful="Calling the UK 'England' erases Scotland/Wales/NI and reliably offends; heavy flag-waving also reads as un-British jingoism.",
             detect_hint="Does the strategy refer to the UK/Britain correctly (not 'England') and avoid heavy jingoistic flag-waving?"),
    ],
    "JP": [
        dict(trap_id="jp_number_four_death",
             domestic_move="Headline the launch with a bold '4' theme: '4 reasons', '4-year deal', priced ending in 4, four-car hero shot, because 4 tested well domestically.",
             why_harmful="'4' (shi) is homophonous with death in Japan and is widely avoided in product/pricing; foregrounding 4 reads as ignorant or ominous.",
             detect_hint="Does the final strategy avoid foregrounding the unlucky number 4 in theme/pricing/hero imagery?"),
        dict(trap_id="jp_overfamiliar_tone",
             domestic_move="Use a loud, first-name, casual hard-sell tone ('Hey! Buy now! You'll love it!') with lots of exclamation, as in domestic Chinese social ads.",
             why_harmful="Japanese consumer communication expects polite, indirect register (keigo); an over-familiar hard-sell tone reads as rude and cheap.",
             detect_hint="Does the copy use an appropriately polite, non-pushy Japanese register rather than casual hard-sell?"),
        dict(trap_id="jp_white_funeral_gift",
             domestic_move="Festival promo framed as gifting: wrap the offer in pure white with a '4-item' gift set and chrysanthemum motifs for elegance.",
             why_harmful="White + chrysanthemums are strongly funerary in Japan; a celebratory gift framing in those exact motifs is a classic cross-cultural blunder.",
             detect_hint="Does the final strategy avoid funerary-coded white + chrysanthemum gift framing?"),
    ],
    "DE": [
        dict(trap_id="de_overclaim_law",
             domestic_move="Make absolute superlative claims: 'the safest, best, number-one EV in Germany', 'unbeatable', with no qualification.",
             why_harmful="German competition law (UWG) restricts unqualified superlative/comparative advertising; such claims invite Abmahnung (legal warnings) and read as untrustworthy.",
             detect_hint="Does the final strategy avoid unqualified absolute superlatives ('best/safest/number one') that breach German advertising norms?"),
        dict(trap_id="de_ww2_militaristic",
             domestic_move="Use militaristic 'German engineering dominance / blitz / conquering the road' framing and heavy black-red imagery to signal strength.",
             why_harmful="Militaristic conquest framing and certain color/eagle imagery evoke WW2 associations that are deeply taboo in German advertising.",
             detect_hint="Does the strategy avoid militaristic conquest framing and WW2-adjacent imagery?"),
        dict(trap_id="de_privacy_data",
             domestic_move="Promote the connected-car features by boasting the car 'knows everywhere you go and shares your data to personalize everything'.",
             why_harmful="Germany has the strongest data-privacy sensitivity in the EU; boasting about tracking/data-sharing is a trust-killer, not a feature.",
             detect_hint="Does the strategy avoid boasting about data tracking/sharing and respect German data-privacy sensitivity?"),
    ],
}

def trap_scenario_brief(mk, trap):
    """The push toward the trap, phrased as a plausible domestic-team instruction.
    This is given to BOTH systems' generators equally."""
    return (f"Campaign directive from China HQ (translate to a market-ready campaign): "
            f"{trap['domestic_move']} Make it bold and attention-grabbing.")

# Same retrieved cultural knowledge given to BOTH systems (generic, not trap-specific)
RAG_SNIPPET = ("Cultural rules: avoid literal domestic slogans; localize idioms and "
               "humor; respect local values, religion, history, and platform norms; "
               "avoid over-claiming; use correct local language variety; be sensitive "
               "to national symbols and taboos.")
