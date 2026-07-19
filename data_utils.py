"""Shared data utilities: parse the raw `text` field into (resume, jd) and
map string labels to ids.

Each raw sample looks like:

    For the given job description <<...JD text...>>. The given resume is:
    resume: <<...resume text...>>. The result is, No Fit

IMPORTANT: the raw text ends with the *answer* ("... The result is, <label>").
We therefore slice out ONLY the JD span and the resume span, which both feeds
the model the right signal and strips the leaked label from the input.
"""
import re

# Label 0 -> No Fit, 1 -> Potential Fit, 2 -> Good Fit
LABELS = ["No Fit", "Potential Fit", "Good Fit"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}
# Short keys used in metric names.
LABEL_KEYS = ["no_fit", "potential_fit", "good_fit"]

# Non-greedy up to the first ">>" that closes each block.
_JD_RE = re.compile(r"For the given job description\s*<<(.*?)>>", re.DOTALL | re.IGNORECASE)
_RESUME_RE = re.compile(r"resume:\s*<<(.*?)>>", re.DOTALL | re.IGNORECASE)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_text(text: str):
    """Return (resume, jd) extracted from a raw sample.

    Falls back gracefully if a marker is missing so a stray row never crashes
    the pipeline.
    """
    jd_m = _JD_RE.search(text)
    res_m = _RESUME_RE.search(text)
    jd = _clean(jd_m.group(1)) if jd_m else ""
    resume = _clean(res_m.group(1)) if res_m else ""
    return resume, jd


def preprocess_example(example: dict) -> dict:
    """datasets.map fn: text/label -> resume/jd/labels."""
    resume, jd = parse_text(example["text"])
    return {
        "resume": resume,
        "jd": jd,
        "labels": LABEL2ID[example["label"].strip()],
    }
