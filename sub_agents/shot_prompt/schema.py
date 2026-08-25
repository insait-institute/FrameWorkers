"""ShotPromptAgent — text-crafter output schema.

Per-shot artifact: the assembled video-generation text prompt plus the image
set that pairs with it (driver passes both to the chosen video backend).

The image set is the single storyboard sheet (carries identity + scene per
panel); the ``[Image N]`` tags in text_prompt are 1-based indices into it.
Character / location anchors are KeyframeAgent-internal (used as i2i refs when
rendering the storyboard) and are NOT passed to the video model directly.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ShotPromptOutput(BaseModel):
    shot_id: str
    text_prompt: str = Field(
        description="Full video-gen prompt with Chinese sections "
                    "[设定] [风格] [参考图] [镜头] [物理] [时间轴] [对白] [音效] [约束]. "
                    "[Image N] tags reference video_image_refs."
    )
    video_image_refs: list[str] = Field(
        min_length=1,
        description="Image paths the video model receives — the storyboard sheet for "
                    "this shot. [Image 1]..[Image N] in text_prompt are 1-based indices "
                    "into this list.",
    )
