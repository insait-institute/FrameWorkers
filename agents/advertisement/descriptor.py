"""AdvertisementAgent descriptor — assembled via the shared make_brain_descriptor.

AdvertisementAgent is the ADVERTISEMENT / PROMO story brain. Its
build_input / build_captions / AgentSpec scaffolding lives in the shared
``agents/_shot_craft/brain_descriptor.py`` and is REUSED here, so this
descriptor collapses to a single ``make_brain_descriptor(...)`` call carrying
only the genre-specific copy (output description + routing trigger + the
creative-brief label wording + the InputResolver preamble). It declares NO own
schema / evaluator — the shared StoryBrainEvaluator is wired in by
make_brain_descriptor. It IS registered in
``agents/__init__.py::AGENT_REGISTRY`` and visible to the planner under
FW_CINE_CHAIN=new (the default).
"""

from __future__ import annotations

from .._shot_craft.brain_descriptor import make_brain_descriptor
from .agent import AdvertisementAgent


DESCRIPTOR = make_brain_descriptor(
    agent_id="AdvertisementAgent",
    agent_factory=lambda llm: AdvertisementAgent(llm_client=llm),
    output_description=(
        "shot-rich ADVERTISEMENT / PROMO plan (title, logline = value "
        "proposition + CTA, setting, style_anchor, VO/subtitle language, "
        "people as characters, the REAL product / brand logo as props with "
        "reference_image_index locked to the uploaded asset, locations, and a "
        "list of 15s shots each with timed storyboard panels: categories "
        "(product_hero / lifestyle_use / establishing_wide / "
        "infographic_motion), wordless moment_description, and a VO pitch line "
        "per beat in shot.notes — the CTA / slogan / price are SPOKEN, never "
        "drawn in-frame). Drives the keyframe / storyboard / audio cinematic "
        "line."
    ),
    purpose_and_trigger=(
        "First creative step for a task that produces a NEW short "
        "ADVERTISEMENT / PROMO video (广告 / 宣传片) for a REAL product, brand, "
        "or organization. Trigger: requests to make a persuasive ad / commercial "
        "/ product launch / brand or institutional promo — the user supplies a "
        "value proposition (诉求) and usually product / logo / brand assets "
        "(reference images) whose identity must be preserved. The defining "
        "signal is selling a REAL product / brand with a clear call-to-action. "
        "Builds hook → value → product hero → CTA, "
        "keeps the product/brand/people identity faithful to the assets, and "
        "carries the pitch in voice-over (no in-frame text). Emits a rich "
        "shot/panel plan, not a high-level blueprint."
    ),
    brief_desc=(
        "A natural-language AD / PROMO brief describing the product / brand / "
        "organization to advertise, its value proposition (诉求 — what to sell, "
        "what pain it solves), the tone, the desired call-to-action, and the "
        "assets (物料 — product image / logo / brand colour, referenced by "
        "1-based reference_image_index). The caption describes it as a creative "
        "brief / project intent description. If an enriched brief (one that "
        "integrates image reference descriptions) is available, prefer it over "
        "the raw text brief. Pick the single most recent / most authoritative "
        "such brief."
    ),
    input_preamble=(
        "I am the pipeline entry point for ADVERTISEMENT / PROMO planning. I "
        "take a natural-language ad brief (product / brand / 诉求 / tone / CTA / "
        "assets) and grow it into a shot-rich, persuasive ad plan (timed "
        "storyboard panels per shot) grounded to the real product / logo / "
        "people in the supplied references."
    ),
)
