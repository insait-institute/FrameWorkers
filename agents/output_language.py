"""The deliverable's spoken + subtitle language — one policy, one place.

WHY THIS EXISTS (measured 2026-09-11, booth run 8b07a94d): the visitor typed
``An old chef recounts his forty years of craftsmanship in his noodle shop.``
— entirely in English — and the film came back speaking Mandarin with Mandarin
burned-in subtitles. Nothing was broken: the brains are told to take the spoken
language from the goal "when stated, otherwise INFER from ``setting``", and a
noodle shop infers Mandarin. Two of three English probes went that way; the
third ("why the sky is blue") stayed English only because it had no regional
setting to infer from.

At a booth whose audience reads English that default is wrong, and it cannot be
fixed by asking visitors to say "in English" — so the language is pinned here
and every producer reads it from this module.

``FW_OUTPUT_LANGUAGE`` holds an IETF tag (default ``en``). Set it to another tag
to ship another language, or to an empty string to restore the old
infer-from-setting behaviour.

Note for anyone editing ``_shot_craft/story_schema.py`` instead: Pydantic Field
descriptions never reach the model. ``base_agent.py`` builds the system message
as ``INPUT_REJECTION_RULE + self.system_prompt()`` and injects no
``model_json_schema()``, so a schema description is documentation only — the
live sites are the brains' own prompts and the code chokepoints.
"""
from __future__ import annotations

import os

# Tag -> the name a prompt should use for it. Falls back to the tag itself so an
# unlisted tag still produces a usable (if terse) instruction.
_NAMES = {
    "en": "English",
    "zh": "Mandarin Chinese",
    "ja": "Japanese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
}

_raw = (os.getenv("FW_OUTPUT_LANGUAGE", "en") or "").strip()

#: True when a single output language is being enforced (the booth default).
FORCED: bool = bool(_raw)
#: Short IETF tag the compositor matches subtitle tracks against, e.g. ``en``.
TAG: str = _raw.lower()
#: Full IETF tag for producers that use one (the illustrated chain), e.g. ``en-US``.
FULL_TAG: str = {"en": "en-US", "zh": "zh-CN"}.get(TAG, TAG)
#: Human-readable name for prompts, e.g. ``English``.
NAME: str = _NAMES.get(TAG, _raw)


def primary_subtag(tag: str) -> str:
    """``en-US`` -> ``en``. Subtitle tracks are tagged inconsistently across the
    chains (the cine narrator writes ``en``, the illustrated narrator ``en-US``)
    and the compositor compared them with exact equality, so a pinned ``en``
    silently matched nothing and fell through to burning every track."""
    return (tag or "").strip().lower().split("-")[0]


#: Rendered verbatim into every story brain's prompt. The last sentence is
#: load-bearing: each brain also carries its own older "infer from setting"
#: field spec, and this has to win over all of them.
OUTPUT_LANGUAGE_RULE: str = (
    f"OUTPUT LANGUAGE IS FIXED — this film is watched by a {NAME}-speaking "
    f"audience. Set `dialogue_language` to '{NAME}' and `subtitle_language` to "
    f"'{TAG}', whatever language the brief itself is written in and wherever the "
    f"story is set. Write EVERY spoken string in {NAME}: each panel's `dialogue`, "
    f"every `VO:` line in `shot.notes`, and any in-world on-screen words you call "
    f"for. A story set outside the {NAME}-speaking world keeps its real place "
    f"names, food and customs — it simply speaks about them in {NAME} (a Beijing "
    f"noodle shop is still a Beijing noodle shop; the chef says his lines in "
    f"{NAME}). Never switch the spoken language to match the setting. This rule "
    f"OVERRIDES every other language instruction in this prompt, including any "
    f"that tells you to infer the language from the setting, the source work, or "
    f"the brief's own language."
) if FORCED else ""
