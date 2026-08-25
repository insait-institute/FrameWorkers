"""Runtime models for the video evaluator.

We reuse the keyframe evaluator's ``RuleViolation`` / ``EvalResult`` verbatim —
the violation SHAPE (rule_id / severity / target / observed / repair) is the same
contract whether the artifact is a keyframe or a rendered shot clip. Only the
rule SET (``rules.py``) and the evidence (frames + audio vs panels + anchors)
differ. ``flip_panel`` is always False here (no image-flip repair for video).

For a shot clip:
  - ``target``   = the shot id (e.g. "sh_003").
  - ``repair``   = a PROMPT-PATCH directive (what to add/strengthen on regen),
                   NOT an i2i edit instruction.
  - a violation whose defect is ALSO present in the source storyboard is marked
    ``severity="warning"`` by the detector (upstream origin → not video-introduced;
    regenerating the shot would not fix it).
"""
from __future__ import annotations

from ..keyframe_evaluator.schema import EvalResult, RuleViolation  # noqa: F401

__all__ = ["EvalResult", "RuleViolation"]
