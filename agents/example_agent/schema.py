"""Schema definitions for ExamplePipelineAgent.

This is a **template** -- copy this package and modify it to create a new
pipeline agent.  The schema defines the Pydantic input/output contract.

Key conventions:
  - Input class: <Agent>Input(BaseModel)
  - Output class: <Agent>Output(BaseModel) with a content sub-model
  - All string fields default to "" (not None) per JSON output rules
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Output sub-models
# ---------------------------------------------------------------------------

class SummaryContent(BaseModel):
    """The creative content produced by the agent."""

    # ISO 639-1 code of the asset's primary language (zh/en/ja/...). Lives on
    # content (the output's only block); propagates downstream. Replaces Meta.
    language: str = "en"
    title: str = Field("", description="A short title for the summary")
    summary: str = Field(
        "", description="The generated summary text",
        json_schema_extra={"creative": True},
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="Extracted key points from the input",
    )
    word_count: int = Field(0, description="Word count of the summary")


# ---------------------------------------------------------------------------
# Top-level I/O
# ---------------------------------------------------------------------------

class ExamplePipelineInput(BaseModel):
    """Input payload for ExamplePipelineAgent.

    source_text is the domain-specific input this agent processes.
    """

    source_text: str = Field("", description="The text to summarize")


class ExamplePipelineOutput(BaseModel):
    """Output payload for ExamplePipelineAgent."""

    content: SummaryContent = Field(default_factory=SummaryContent)
