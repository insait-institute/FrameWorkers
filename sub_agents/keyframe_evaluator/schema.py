"""Runtime models for the keyframe evaluator.

A ``RuleViolation`` is one detected breach of a registry ``Rule`` against a
specific artifact (an anchor image, or a numbered panel of a storyboard sheet).
``EvalResult`` aggregates the violations for one evaluated artifact.

These are deliberately small and stable: the rule SET grows (see ``rules.py``),
the violation SHAPE does not.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class RuleViolation(BaseModel):
    rule_id: str = Field(description="id of the registry Rule that was breached.")
    severity: str = Field(description="'blocking' | 'warning' (copied from the rule, "
                                      "but the detector may downgrade an ambiguous read to warning).")
    target: str = Field(
        description="which artifact/region: an anchor id, or a panel number like 'p3'. "
                    "For cross-panel rules, the panel that should be EDITED to restore consistency."
    )
    observed: str = Field(description="what is actually wrong, concretely (the deviation seen).")
    repair: str = Field(
        description="the rule's repair_directive with placeholders resolved for THIS violation "
                    "(a localized i2i edit instruction for the single target panel/anchor)."
    )
    flip_panel: bool = Field(
        default=False,
        description="True only for laterality breaches where ALL side-bound features mirrored "
                    "together (a coherent whole-panel horizontal flip) — then flipping the panel "
                    "is the correct repair instead of a per-feature i2i edit.",
    )


class EvalResult(BaseModel):
    """All violations found for ONE evaluated artifact (an anchor, or a whole sheet)."""
    artifact: str = Field(description="what was evaluated: anchor id, or 'sh_NNN sheet'.")
    violations: list[RuleViolation] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """No BLOCKING violation. Warning-only still passes (callers inspect warnings)."""
        return not any(v.severity == "blocking" for v in self.violations)

    @property
    def blocking(self) -> list[RuleViolation]:
        return [v for v in self.violations if v.severity == "blocking"]
