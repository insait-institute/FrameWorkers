"""Video evaluator — rule-driven audit + per-shot prompt-patch repair for rendered
shot clips. The video-stage mirror of ``keyframe_evaluator``.

Pipeline placement: runs per shot AFTER ``_call_video`` and BEFORE concat /
narration (so a repaired clip keeps the same duration and downstream
audio/subtitle stay in sync). One review pass; on a blocking, video-introduced
defect it patches the prompt and regenerates that ONE shot (N=1), then keeps the
better of the two. Upstream (storyboard) defects are reported as warnings, not
repaired. Gated by ``FW_VIDEO_REVIEW=1`` in the pipeline (off by default).

  - ``rules``  : the VideoRule registry (append a rule to add a check).
  - ``frames`` : time-ordered frame sampling + speech transcript (the evidence).
  - ``engine`` : evidence assembly + pointed-VLM detection → EvalResult; patch_prompt.
  - ``schema`` : RuleViolation / EvalResult (reused from keyframe_evaluator).
"""
from . import engine, frames, rules, schema  # noqa: F401
