"""Keyframe evaluator — rule-driven audit + localized repair for rendered keyframes.

Replaces the old free-form ``sub_agents/audit/`` (one VLM self-selecting axes vs
free text). Here the checks are a DECLARATIVE rule registry (``rules.py``) mined
from real production defects: guaranteed coverage, relational evidence (panel +
sibling panels + the anchor), facing-normalized laterality, anchors audited
before panels, and a localized (edit-or-flip) repair per violation.

  - ``rules``   : the Rule registry (grows over time — append a Rule to add a check).
  - ``engine``  : evidence assembly + pointed-VLM detection → EvalResult.
  - ``schema``  : RuleViolation / EvalResult.
  - ``distill`` : turn a newly-observed failure into a Rule DRAFT (self-improvement).
"""
from . import distill, engine, rules, schema  # noqa: F401
