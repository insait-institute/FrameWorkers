"""Per-category guidance-doc loader for ShotPromptAgent (agents/ framework form).

Each ``ShotCategory`` maps to a ``guidance/<value>.md`` doc carrying that
category's prompt vocabulary, panel-rhythm advice, and SFX register. The
shot-prompt LLM weaves the matching docs into its per-shot prompt.

Ported from ``sub_agents/_guidance_loader.py``. Two deliberate changes for the
agents/ FORM:
  * ``_GUIDANCE_DIR`` is package-local (``agents/shot_prompt/guidance``) — only
    shot_prompt consumes guidance in the integrated chain, so the docs live in
    this package (no premature sharing in ``_shot_craft``).
  * ``ShotCategory`` is imported from ``agents._shot_craft.categories`` (the
    single source of truth for the integrated chain), not from sub_agents.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .._shot_craft.categories import ShotCategory

logger = logging.getLogger(__name__)

_GUIDANCE_DIR = Path(__file__).parent / "guidance"


def load_guidance(categories: list[ShotCategory]) -> str:
    """Concat the .md guidance docs for the given categories (separated by ---).

    A category whose ``<value>.md`` is absent is SKIPPED with a warning rather
    than crashing the shot — so a newly-added ShotCategory without its guidance
    doc yet degrades gracefully (the shot still renders, just without that
    category's vocabulary) instead of raising FileNotFoundError mid-pipeline.
    """
    chunks: list[str] = []
    for c in categories:
        path = _GUIDANCE_DIR / f"{c.value}.md"
        if not path.is_file():
            logger.warning(
                "[guidance] no guidance doc for category %r (%s) — skipping",
                c.value, path.name,
            )
            continue
        chunks.append(path.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(chunks)


def active_categories_for_shot_panels(
    panel_categories: list[list[ShotCategory]],
) -> list[ShotCategory]:
    """Unique sorted categories across a shot's panels.

    Takes the per-panel category lists (the agent extracts these from its own
    loose-in re-read of the upstream shot) and returns the de-duplicated,
    value-sorted set so guidance loading is deterministic.
    """
    return sorted(
        {c for panel in panel_categories for c in panel},
        key=lambda c: c.value,
    )
