"""IllustrationAgent (sub_agents) — render one illustration per picture-book page.

Decoupled from the storybook PLAN (StorybookAgent) and the VOICEOVER agent. Takes a
planned ``StorybookOutput``, renders page 1 first as the shared style anchor,
then pages 2..N in parallel using page 1 as the i2i reference so style +
recurring characters stay consistent across the book. Fills each page's
``image_path`` and returns the ordered image paths.

Independent of the voiceover agent (it writes ONLY ``image_path``), so the two run
concurrently over the same plan. Mirrors agents/illustration (IllustrationAgent),
the eventual Director-integration target.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from ..keyframe.agent import _gpt_image_2_call
from ..storybook.schema import StorybookOutput


async def run(
    plan: StorybookOutput,
    *,
    output_dir: Path,
    reference_images: Optional[list[str]] = None,
) -> list[str]:
    """Render one 1536x1024 illustration per page; return image paths in page order.

    Per-page resume: an already-rendered ``page_NN.png`` is reused (skip re-pay /
    re-sample). Page 1 is rendered first and is the i2i style anchor for the rest.
    """
    pages = plan.pages
    images_dir = Path(output_dir) / "pages"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"[illustration] rendering {len(pages)} page illustrations (page-1 anchor)...")

    # Page 1 first — it is the shared i2i style anchor for every other page.
    page1_path = images_dir / "page_01.png"
    if not page1_path.is_file():
        await _gpt_image_2_call(
            prompt=pages[0].image_prompt,
            out_path=page1_path,
            refs=reference_images,
            size="1536x1024",
        )
    pages[0].image_path = str(page1_path)

    async def _render_page(i: int) -> None:
        img_path = images_dir / f"page_{i + 1:02d}.png"
        if not img_path.is_file():
            await _gpt_image_2_call(
                prompt=pages[i].image_prompt,
                out_path=img_path,
                refs=[str(page1_path)],
                size="1536x1024",
            )
        pages[i].image_path = str(img_path)

    await asyncio.gather(*[_render_page(i) for i in range(1, len(pages))])
    print(f"[illustration] OK · {len(pages)} illustrations in {images_dir}")
    return [pg.image_path for pg in pages]
