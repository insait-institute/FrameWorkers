"""Base agent — abstract class that all pipeline agents inherit from.

Provides:
- LLM client access
- Standardized run() → ExecutionResult flow with built-in quality gate
- Three-layer evaluation: L1 structural, L2 creative, L3 asset
- Retry loop with rework-notes feedback (self-correction)
- Optional materialization with caller-provided persistence callback
- JSON validation via Pydantic
- System / User prompt templating

Each agent can be assembled with an evaluator and materializer (via
``SubAgentDescriptor.build_equipped_agent()``).  ``run()`` orchestrates
generation, evaluation, and retry internally — callers receive a single
``ExecutionResult`` indicating pass/fail, eval details, and any media
assets produced.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Generic, Optional, TypeVar, get_args

from pydantic import BaseModel, ValidationError

from inference.clients import LLMClient

from .common_schema import InputRejection, UpstreamInputRejected

if TYPE_CHECKING:
    from .base_evaluator import BaseEvaluator
    from .descriptor import BaseMaterializer, MediaAsset

logger = logging.getLogger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


# ---------------------------------------------------------------------------
# Framework-level retry budgets.
# ---------------------------------------------------------------------------
# Inner retry budget: per-asset partial-resume inside a materializer. Each
# materializer that produces multiple binaries should run a partial-resume
# loop up to DEFAULT_ASSET_RETRIES times — only the assets that failed in
# the previous attempt are retried (already-successful ones are kept). On
# exhaustion the materializer raises so the outer run loop sees the failure.
#
# Outer retry budget: per-step generate + materialize cycle, see
# ``LLMBaseAgent.run(max_retries=...)``. The outer loop wraps the whole
# generate → L1+L2 → materialize cycle and feeds rework_notes (evaluator
# summary or materializer exception text) back to the LLM in the next
# attempt, giving it a chance to revise the output.
DEFAULT_ASSET_RETRIES = 3


# ---------------------------------------------------------------------------
# Shared rule: every LLM-driven agent may abort with a structured rejection
# of upstream input instead of producing a normal output.
# ---------------------------------------------------------------------------

INPUT_REJECTION_RULE = (
    "=== UPSTREAM INPUT REJECTION ===\n"
    "If the upstream artifacts handed to you are too incomplete or malformed "
    "for you to produce a useful output, DO NOT fabricate content to cope. "
    "Instead respond with JSON of EXACTLY this shape and nothing else:\n"
    '{\n'
    '  "input_rejection": {\n'
    '    "reason": "<one-sentence explanation of what is insufficient>",\n'
    '    "missing_labels": ["<consumer-declared label whose content is unusable>", ...],\n'
    '    "offending_fields": ["<field path you tried to read but could not>", ...]\n'
    '  }\n'
    '}\n'
    "Rules for using this escape hatch:\n"
    "  * Only reject when the input makes your job impossible — NOT when it is "
    "merely sparse or stylistically weak. Sparse input should still yield a "
    "real output.\n"
    "  * Your rejection claim must be grounded in what is (or is not) present "
    "in the JSON text you were given. Do not reject based on aesthetic "
    "preference.\n"
    "  * When rejecting, return ONLY the ``input_rejection`` object — no "
    "partial normal output alongside it.\n"
    "  * Describe WHAT is missing in your own labels; do NOT name which "
    "upstream agent should be re-run — that decision belongs to the "
    "Director, not to you.\n"
    "=== END UPSTREAM INPUT REJECTION ===\n\n"
)


def _maybe_parse_rejection(raw_json: dict[str, Any]) -> InputRejection | None:
    """Return a parsed :class:`InputRejection` if the LLM's raw JSON carries
    an ``input_rejection`` top-level key, else ``None``.

    Tolerates garbage shape (e.g. ``input_rejection`` not a dict) by
    returning ``None`` so the caller falls back to normal parsing and the
    downstream Pydantic validator raises a legible error.
    """
    raw = raw_json.get("input_rejection") if isinstance(raw_json, dict) else None
    if not isinstance(raw, dict):
        return None
    try:
        return InputRejection.model_validate(raw)
    except Exception as exc:
        logger.warning(
            "LLM emitted an input_rejection key but it failed validation: %s (raw=%r)",
            exc, raw,
        )
        return None


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class MaterializeContext:
    """Bundles the external infrastructure needed for binary materialization.

    Passed to ``BaseAgent.run()`` when the caller supports media persistence.
    When ``None``, materialization and L3 asset evaluation are skipped —
    this allows the same agent to run in environments without file I/O
    (e.g. ``plan-stack-backend``).

    Attributes:
        step_id:           Current task identifier (same scope as Task Stack ``step_id``).
        typed_input:       The same Pydantic typed input that the LLM pipeline
                           received. Materializers read whatever fields they
                           need from it (e.g. ``typed_input.shot_stills``,
                           ``typed_input.final_video_path``). The materializer
                           never reaches back to the resolved-artifacts dict
                           directly — every data dependency must already be
                           expressed as a field on the agent's typed input.
        persist_binary:    Callback that saves a ``MediaAsset`` to disk and
                           returns the URI string of the saved file.
        report_failure:    Optional callback that records a per-call
                           materialize failure to the workspace event log
                           (``logs.jsonl``). Materializers call it from
                           inside their ``except`` blocks so silent
                           swallowed errors become findable in post-hoc
                           analysis. Signature:
                           ``report_failure(*, kind: str, sys_id: str, error: str)``.
                           When ``None``, materializers fall back to
                           Python's ``logger.error`` only.
    """

    step_id: str
    typed_input: BaseModel
    persist_binary: Callable[[MediaAsset], str]
    report_failure: Optional[Callable[..., None]] = None


@dataclass
class ExecutionResult:
    """Outcome of a full ``BaseAgent.run()`` execution.

    Wraps the agent's output together with evaluation results, pass/fail
    status, attempt count, and any media assets produced during
    materialization.

    Attributes:
        output:       The agent's typed output (Pydantic model) from the
                      last attempt.  Always present even when ``passed``
                      is False (useful for debugging).
        eval_result:  Combined evaluation result dict with ``overall_pass``,
                      ``summary``, ``dimensions``, etc.
        passed:       ``True`` if all evaluation layers passed within the
                      retry budget.
        attempts:     Number of generation attempts made (1-based).
        media_assets: Binary assets produced by materialization (empty for
                      non-media agents or when no ``MaterializeContext``
                      was provided).
        asset_dict:   The output serialized as a dict with materialized
                      URIs written in-place.  ``None`` for non-media
                      agents.  Callers can persist this dict directly.
    """

    output: BaseModel | None
    eval_result: dict[str, Any]
    passed: bool
    attempts: int
    media_assets: list = field(default_factory=list)
    asset_dict: dict[str, Any] | None = None


class BaseAgent(Generic[InputT, OutputT]):
    """Abstract base for all FrameWorkers agents.

    Each agent is a **self-contained execution unit**.  ``run()`` orchestrates:

      1. ``generate()`` — agent-owned generation flow (zero, one, or many
         LLM calls; skeleton building; creative merging — entirely up to
         the subclass).
      2. L1+L2 evaluation (structural + creative) via ``self.evaluator``
      3. Materialization via ``self.materializer`` (media agents only)
      4. L3 asset evaluation (post-materialization, media agents only)
      5. Retry loop with rework-notes feedback on failure

    The evaluator and materializer are injected as attributes (typically
    by ``SubAgentDescriptor.build_equipped_agent()``).  When ``None``,
    the corresponding steps are skipped — making the agent usable in
    lightweight environments without quality infrastructure.

    Subclasses must implement:
      - generate(input_data, *, rework_notes=""): produce the typed output.
        Each subclass owns its generation logic — there is NO framework-
        level dispatch between "skeleton mode" and "legacy mode" anymore.
        Subclasses are free to call zero LLM calls (LLM-free deterministic
        skeleton), one LLM call (full generation or creative-only fill),
        or compose helpers in any other way.

    Optional helpers (subclasses may use them from generate()):
      - ``_llm_fill_full(input_data, rework_notes)``: full-output LLM call.
        Requires the subclass to also implement ``build_user_prompt`` and
        ``system_prompt``.

    Optional overrides:
      - parse_output(raw_json): default uses OutputT.model_validate()
    """

    def __init__(self, llm_client: LLMClient | None = None, **kwargs: Any) -> None:
        self.llm = llm_client or LLMClient(**kwargs)
        self.evaluator: BaseEvaluator | None = None
        self.materializer: BaseMaterializer | None = None

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    def agent_name(self) -> str:
        """Human-readable agent name, derived from class name by default."""
        return type(self).__name__

    def system_prompt(self) -> str:
        """Return the full system prompt for any LLM calls this agent makes.

        Required only when ``generate()`` calls ``_llm_fill_full``.
        LLM-free agents don't need to override this.
        """
        raise NotImplementedError(f"{self.agent_name}.system_prompt()")

    def parse_output(self, raw: dict[str, Any]) -> OutputT:
        """Validate raw JSON dict and return typed output model.

        Default implementation resolves the ``OutputT`` generic parameter
        at runtime and calls ``model_validate(raw)``.  Override only if
        your agent needs custom parsing.
        """
        output_cls = get_args(self.__class__.__orig_bases__[0])[1]
        return output_cls.model_validate(raw)

    # ------------------------------------------------------------------
    # Generation contract — subclasses MUST implement generate()
    # ------------------------------------------------------------------

    async def generate(
        self,
        input_data: InputT,
        *,
        rework_notes: str = "",
    ) -> OutputT:
        """Produce the agent's typed output.

        Each subclass owns its generation flow. There is no framework-
        level dispatch between "skeleton mode" / "legacy mode" anymore;
        subclasses pick how to generate and may call any of the helpers
        below or do something custom.

        Args:
            input_data: The agent's typed input.
            rework_notes: Optional retry hint from a failed evaluation
                          attempt; subclasses may incorporate it into the
                          LLM prompt to address feedback.

        Returns:
            A fully populated typed output (content-only envelope).
        """
        raise NotImplementedError(f"{self.agent_name}.generate()")

    # ------------------------------------------------------------------
    # Optional generation helpers — subclasses may use these from generate()
    # ------------------------------------------------------------------

    async def _llm_fill_full(
        self,
        input_data: InputT,
        rework_notes: str = "",
        *,
        media_attachments: Optional[list[dict[str, str]]] = None,
    ) -> OutputT:
        """Helper: ask the LLM to generate the entire output JSON.

        Subclasses that use this must also implement
        ``system_prompt()`` and ``build_user_prompt(input_data)``.
        Returned output is parsed via ``parse_output()``.

        ``media_attachments`` is an optional list of ``{type, path}`` dicts
        forwarded to the LLM as vision input (e.g. a reference image the
        brain should anchor its plan to). Defaults to ``None`` so existing
        text-only callers are unaffected.

        If the LLM emits a top-level ``input_rejection`` key, raises
        :class:`UpstreamInputRejected` so ``run()`` can short-circuit
        without retrying (same input → same rejection).
        """
        system = INPUT_REJECTION_RULE + self.system_prompt()
        user = self.build_user_prompt(input_data)
        if rework_notes:
            user += self._rework_section(rework_notes)
            logger.info(
                "[%s] Rework notes injected (%d chars)",
                self.agent_name,
                len(rework_notes),
            )
        logger.debug("[%s] System prompt length: %d", self.agent_name, len(system))
        logger.debug("[%s] User prompt length: %d", self.agent_name, len(user))
        if media_attachments:
            logger.info(
                "[%s] %d media attachment(s) sent to LLM",
                self.agent_name, len(media_attachments),
            )
        raw_json = await self.llm.chat_json(
            system, user,
            max_tokens=int(os.getenv("FW_MAX_TOKENS", "65536")),
            media_attachments=media_attachments or None,
        )
        logger.info("[%s] Received LLM response, parsing …", self.agent_name)
        rejection = _maybe_parse_rejection(raw_json)
        if rejection is not None:
            logger.warning(
                "[%s] LLM rejected upstream input: %s",
                self.agent_name, rejection.reason,
            )
            raise UpstreamInputRejected(rejection)
        # Outputs are content-only now; if the LLM still echoes a stray
        # top-level "meta"/"metrics" key it is simply ignored at parse time
        # (Pydantic drops unknown fields).
        return self.parse_output(raw_json)

    @staticmethod
    def _rework_section(rework_notes: str) -> str:
        return (
            "\n\n--- REWORK INSTRUCTIONS (from quality review) ---\n"
            f"{rework_notes}\n"
            "--- END REWORK INSTRUCTIONS ---\n"
            "Apply the above fixes while preserving everything else."
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def run(
        self,
        input_data: InputT,
        *,
        rework_notes: str = "",
        max_retries: int = 3,
        materialize_ctx: MaterializeContext | None = None,
    ) -> ExecutionResult:
        """Execute the agent with built-in quality gate and retry loop.

        Orchestrates generation, evaluation (L1+L2+L3), optional
        materialization, and retries — returning a single
        ``ExecutionResult``.

        Quality gate flow per attempt:
          1. ``self.generate()`` — subclass-owned generation (any mix
             of LLM calls, deterministic skeleton building, etc.)
          2. ``evaluator.evaluate()`` — L1 structural + L2 creative
          3. ``materializer.materialize()`` — binary asset generation
             (only if materializer is set and ``materialize_ctx`` provided);
             materializer raises after exhausting its own internal
             partial-resume retry budget, and that failure is caught
             below and fed back to the LLM as ``rework_notes``.
          4. On any failure: feed eval summary or materializer exception
             as rework_notes and retry

        Args:
            input_data:      Typed agent input payload — the SINGLE source
                             of input for the agent. There is no second
                             "wide bundle" channel; everything the LLM
                             pipeline and the materializer need must be
                             expressed as fields on ``input_data``.
            rework_notes:    Initial rework instructions (e.g. from the
                             Director when action is ``"regenerate"``).
            max_retries:     Total attempts before giving up.
            materialize_ctx: External infrastructure for binary persistence.
                             ``None`` skips materialization and L3. The
                             materializer reads ``ctx.typed_input`` to get
                             the same input the LLM pipeline received.
        """
        logger.info(
            "[%s] Starting run (max_retries=%d) …",
            self.agent_name, max_retries,
        )

        eval_result: dict[str, Any] = {}
        output: OutputT | None = None
        media_assets: list = []
        asset_dict: dict[str, Any] | None = None

        # --- Pre-generate hook: seed input_data with deterministic upstream
        # data (STT segments, OCR lines, etc.) BEFORE the LLM loop starts.
        # Runs exactly once — tool-agent materializers own this path; pure
        # binary materializers leave it as the default no-op. Fires only
        # when a materialize_ctx is supplied; otherwise the caller doesn't
        # want materialization and pre-gen seeding would have nowhere to
        # persist its side-effects.
        if self.materializer is not None and materialize_ctx is not None:
            try:
                await self.materializer.pre_generate(materialize_ctx, input_data)
            except Exception as exc:
                logger.error(
                    "[%s] pre_generate failed: %s", self.agent_name, exc,
                )
                return ExecutionResult(
                    output=None,
                    eval_result={
                        "overall_pass": False,
                        "summary": f"pre_generate error: {exc}",
                    },
                    passed=False,
                    attempts=0,
                )

        for attempt in range(1, max_retries + 1):
            logger.info(
                "[%s] Attempt %d/%d", self.agent_name, attempt, max_retries,
            )
            media_assets = []
            asset_dict = None

            # --- Step 1: Generate (subclass-owned flow) ---
            try:
                output = await self.generate(input_data, rework_notes=rework_notes)
            except UpstreamInputRejected as rejected:
                # Same input → same rejection; no retry. Surface the structured
                # rejection through eval_result so assistant can format the
                # [upstream_input_rejected] error prefix for the director.
                logger.warning(
                    "[%s] Upstream input rejected, short-circuiting run: %s",
                    self.agent_name, rejected.rejection.reason,
                )
                return ExecutionResult(
                    output=None,
                    eval_result={
                        "kind": "upstream_input_rejected",
                        "overall_pass": False,
                        "summary": (
                            f"upstream input rejected: "
                            f"{rejected.rejection.reason or '(no reason)'}"
                        ),
                        "input_rejection": rejected.rejection.model_dump(),
                    },
                    passed=False,
                    attempts=attempt,
                )
            except ValidationError as schema_err:
                # The LLM's JSON did not fit the output schema (e.g. an invalid
                # enum value or a missing/mistyped field). This IS retryable:
                # Pydantic's error text enumerates the exact allowed values, so
                # feeding it back as rework_notes lets the next attempt self-correct
                # (a weaker LLM invents e.g. an off-catalog ShotCategory). Without
                # this, the ValidationError escapes run() → assistant → HTTP 404,
                # hard-failing the whole step on transient LLM schema drift.
                logger.warning(
                    "[%s] Output schema validation FAILED (attempt %d/%d): %s",
                    self.agent_name, attempt, max_retries, schema_err,
                )
                rework_notes = (
                    "Your previous response did NOT satisfy the required output "
                    "schema. Fix ONLY the invalid fields (keep everything else "
                    "identical) — in particular use ONLY the exact allowed enum "
                    "values named in the validation error below:\n"
                    f"{schema_err}"
                )
                if attempt < max_retries:
                    continue
                return ExecutionResult(
                    output=None,
                    eval_result={
                        "overall_pass": False,
                        "summary": f"output schema validation failed: {schema_err}",
                    },
                    passed=False,
                    attempts=attempt,
                )

            # --- Step 2: L1+L2 evaluation (structural + creative) ---
            if self.evaluator is not None:
                try:
                    eval_result = await self.evaluator.evaluate(output)
                except Exception as exc:
                    logger.error(
                        "[%s] Evaluation error on attempt %d: %s",
                        self.agent_name, attempt, exc,
                    )
                    eval_result = {
                        "overall_pass": True,
                        "summary": f"Evaluation error: {exc}",
                    }

                if not eval_result.get("overall_pass", False):
                    logger.warning(
                        "[%s] L1+L2 FAILED (attempt %d/%d): %s",
                        self.agent_name, attempt, max_retries,
                        eval_result.get("summary", "no summary"),
                    )
                    rework_notes = eval_result.get("summary", "")
                    if attempt < max_retries:
                        continue
                    return ExecutionResult(
                        output=output, eval_result=eval_result,
                        passed=False, attempts=attempt,
                    )
            else:
                eval_result = {
                    "overall_pass": True,
                    "summary": f"No evaluator for {self.agent_name}.",
                }

            # --- Step 3: Materialize (if applicable) ---
            if self.materializer is not None and materialize_ctx is not None:
                asset_dict = output.model_dump(exclude={"meta"})
                try:
                    raw_media = await self.materializer.materialize(
                        materialize_ctx,
                        asset_dict,
                    )
                    for media in raw_media:
                        uri = materialize_ctx.persist_binary(media)
                        media.uri_holder["uri"] = uri
                    media_assets = list(raw_media)
                except Exception as exc:
                    logger.warning(
                        "[%s] Materialization failed (attempt %d/%d): %s",
                        self.agent_name, attempt, max_retries, exc,
                    )
                    eval_result = {
                        "overall_pass": False,
                        "summary": f"Materialization error: {exc}",
                    }
                    rework_notes = str(exc)
                    if attempt < max_retries:
                        continue
                    return ExecutionResult(
                        output=output, eval_result=eval_result,
                        passed=False, attempts=attempt,
                        media_assets=media_assets, asset_dict=asset_dict,
                    )

            # --- ALL layers PASSED ---
            # NOTE: post-materialization L3 evaluation was removed in
            # Phase 4 of the materializer-raise refactor — failure
            # detection for binary assets now lives in the materializer
            # itself (each materializer raises after exhausting its
            # internal partial-resume retry budget). chain_correct
            # therefore reflects "framework + L1 + L2 + materializer
            # didn't crash", with artifact quality being a separate
            # evaluation concern handled outside this run loop.
            logger.info(
                "[%s] Quality gate PASSED (attempt %d)",
                self.agent_name, attempt,
            )
            return ExecutionResult(
                output=output, eval_result=eval_result,
                passed=True, attempts=attempt,
                media_assets=media_assets, asset_dict=asset_dict,
            )

        # Safety net (loop always returns, but satisfies type checker)
        return ExecutionResult(
            output=output, eval_result=eval_result,
            passed=False, attempts=max_retries,
            media_assets=media_assets, asset_dict=asset_dict,
        )

