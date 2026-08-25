"""Keyframe-sheet VLM audit — rule-driven post-render audit + LOCALIZED repair.

Re-absorbed from the ``sub_agents/keyframe_evaluator`` debug sandbox (the
self-healing craft built across 94 real defects / 12 production runs). The
keyframe_sheet materializer runs this loop AFTER rendering, in-memory, before
persist: render → VLM-evaluate against the rule checklist → repair only the
offending panel (flip or single-panel i2i) → re-evaluate. It NEVER re-rolls a
whole sheet (the core debugged invariant — a re-roll regenerates the panels
that were already correct).

  - ``rules``  : the Rule registry — SCOPED to the two dimensions that matter
                 most here: (1) anchor matches its look_description + cultural
                 setting; (2) panels follow their anchors (identity). The full
                 sub_agents R01-R18 set (laterality / anatomy / prop continuity /
                 …) is intentionally NOT carried — it was more than this stage
                 needs; re-absorb a specific rule later if a defect mode warrants.
  - ``engine`` : evidence assembly + pointed-VLM detection → EvalResult.
                 Path-based ({type,path} media); the materializer adapts its
                 in-memory bytes via per-evaluation tempfiles.
  - ``schema`` : RuleViolation / EvalResult.

NOTE — ``distill.py`` is intentionally NOT copied here. It is the rule-GROWTH
tool (LLM draft → human review → append a Rule), a DEV-TIME sandbox activity:
new defect modes are discovered + distilled in ``sub_agents`` and the FROZEN,
human-reviewed rule set is re-absorbed here. agents/ production runs the rules,
it does not author them.
"""
from . import engine, rules, schema  # noqa: F401
