"""Verdict schemas.

These do double duty: they validate what comes back, and their JSON Schema is
handed to vLLM as a structured-output constraint so the model is *decoded* into
shape rather than asked nicely and parsed hopefully. A judge that emits
unparseable text is a judge that silently drops cases from your metrics.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# The 6-archetype taxonomy from career-ops/modes/_shared.md § Archetype
# Detection. Kept verbatim -- these strings are compared against frozen golden
# labels, so rewording them silently breaks agreement scoring.
ARCHETYPES = (
    "AI Platform / LLMOps",
    "Agentic / Automation",
    "Technical AI PM",
    "AI Solutions Architect",
    "AI Forward Deployed",
    "AI Transformation",
)


class FitVerdict(BaseModel):
    """A career-ops fit evaluation: archetype gate + 1-5 global score."""

    reasoning: str = Field(
        description="Two to four sentences citing the JD signals that drove the "
        "archetype call and the score. No preamble."
    )
    archetype: Literal[ARCHETYPES] = Field(  # type: ignore[valid-type]
        description="The single best-fitting archetype from the taxonomy."
    )
    secondary_archetype: Optional[Literal[ARCHETYPES]] = Field(  # type: ignore[valid-type]
        default=None,
        description="Set only for genuine hybrids, else null.",
    )
    score: float = Field(
        ge=1.0, le=5.0, description="Global fit score, 1.0-5.0, one decimal."
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Concrete blockers found in the JD. Empty list if none.",
    )


class PairwiseVerdict(BaseModel):
    """Which of two candidate outputs better satisfies the instruction."""

    reasoning: str = Field(
        description="Two to four sentences comparing the two responses on the "
        "stated criteria. Decide on substance, not length or formatting."
    )
    winner: Literal["A", "B", "tie"] = Field(
        description="'A', 'B', or 'tie' when they are genuinely equivalent."
    )
    confidence: Literal["low", "medium", "high"]


class RubricVerdict(BaseModel):
    """Generic single-output quality rating against a supplied rubric."""

    reasoning: str = Field(description="Two to four sentences of justification.")
    score: int = Field(ge=1, le=5, description="Overall quality, 1-5.")
    dimension_scores: dict[str, int] = Field(
        default_factory=dict,
        description="Per-dimension 1-5 scores keyed by the rubric's dimension names.",
    )


class FaithfulnessVerdict(BaseModel):
    """Groundedness check -- did the generated text invent anything?

    Mirrors the repo's hard rule (career-ops/modes/_shared.md § NEVER #1:
    "Invent experience or metrics"), which is the failure mode that actually
    matters for generated resumes and cover letters.
    """

    reasoning: str = Field(description="Two to four sentences.")
    faithful: bool = Field(
        description="True only if every factual claim is supported by the source."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Verbatim quotes of claims absent from the source. Empty if faithful.",
    )
    severity: Literal["none", "minor", "major"] = Field(
        description="'major' for invented experience, employers, credentials or metrics."
    )


def json_schema(model: type[BaseModel]) -> dict:
    """Pydantic model -> a JSON Schema vLLM's structured-output backend accepts.

    `additionalProperties: false` is forced on every object: without it the
    constraint permits extra keys, and the model will happily emit chatty ones.
    """
    schema = model.model_json_schema()

    def _close(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "additionalProperties" not in node:
                node["additionalProperties"] = False
            for value in node.values():
                _close(value)
        elif isinstance(node, list):
            for value in node:
                _close(value)

    _close(schema)
    return schema
