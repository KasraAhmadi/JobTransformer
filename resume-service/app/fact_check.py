"""Post-generation fact gate.

Mirrors the spirit of career-ops's own verify-cv-facts.mjs "hard gate before
PDF rendering": a small 2B model cannot be trusted to self-police numeric
claims (observed: it wrote "reduced latency by 95%" when the source's own
numbers work out to ~82%). Prompting alone doesn't reliably prevent this, so
this pass strips any percentage claim that doesn't appear verbatim in the
source resume, and reports what it removed so the caller isn't silently
served a quietly-edited document.
"""
import re

_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
# Split on sentence boundaries so a bad claim can be dropped without mangling
# the rest of a bullet ("Cut latency. Reduced errors by 95%." -> drop clause 2).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _verified_percentages(resume: str) -> set[str]:
    return {m.group().replace(" ", "") for m in _PERCENT_RE.finditer(resume)}


def _clean_text(text: str, verified: set[str], warnings: list[str], where: str) -> str:
    if not isinstance(text, str) or "%" not in text:
        return text

    sentences = _SENTENCE_SPLIT_RE.split(text)
    kept = []
    for sentence in sentences:
        matches = [m.group().replace(" ", "") for m in _PERCENT_RE.finditer(sentence)]
        unverified = [m for m in matches if m not in verified]
        if unverified:
            warnings.append(f"{where}: dropped unverified claim {unverified} in {sentence!r}")
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def verify_and_clean(payload: dict, resume: str) -> tuple[dict, list[str]]:
    """Strip any percentage claim in the generated payload not present verbatim
    in the source resume. Returns (cleaned_payload, warnings)."""
    verified = _verified_percentages(resume)
    warnings: list[str] = []

    if "summary" in payload:
        payload["summary"] = _clean_text(payload["summary"], verified, warnings, "summary")

    for job in payload.get("experience", []):
        job["bullets"] = [
            b for b in (
                _clean_text(bullet, verified, warnings, f"experience[{job.get('company', '?')}]")
                for bullet in job.get("bullets", [])
            ) if b
        ]

    for project in payload.get("projects", []):
        if "description" in project:
            project["description"] = _clean_text(
                project["description"], verified, warnings, f"project[{project.get('name', '?')}]"
            )

    return payload, warnings
