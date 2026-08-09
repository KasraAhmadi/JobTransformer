#!/usr/bin/env python3
"""Build two deduplicated pools -- resumes.json and job_descriptions.json --
from every raw dataset under data/raw/.

Every record in both files has the same three keys and nothing else:

    {"id": "<source>:<kind>:<source_id>", "source": "<dataset>", "text": "..."}

Uniformity is the point -- no source contributes fields the others lack, so
anything consuming these pools can assume one shape. Per-source extras (skills
lists, categories, match scores) are deliberately dropped; `id` still encodes
the originating dataset and row, so richer fields can be rejoined from raw/
when a specific task needs them.

Matching is deliberately not preserved: the goal here is volume.

    .venv/bin/python build_pool.py
    .venv/bin/python build_pool.py --min-resume 400     # stricter length floor

Adding a source: write a function that yields Record objects and register it in
SOURCES. Everything else -- dedup, length filtering, counting, manifest -- is
handled for you.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

# Data locations are shared across the pipeline; see paths.py.
from paths import DATA_STORE  # noqa: E402

ROOT = DATA_STORE
RAW = ROOT / "raw"

# Length floors, in characters. These exist to drop parse failures and stubs,
# not to curate quality -- anything above the floor gets in.
DEFAULT_MIN_RESUME = 200
DEFAULT_MIN_JD = 120

@dataclass
class Record:
    text: str
    source: str
    source_id: str
    kind: str  # "resume" | "jd"

# ---------------------------------------------------------------------------
# Normalisation + dedup
# ---------------------------------------------------------------------------

_WS = re.compile(r"\s+")

def clean(text: object) -> str:
    """Collapse whitespace and strip. Keeps content, kills formatting noise."""
    if text is None:
        return ""
    s = str(text).replace("\r\n", "\n").replace("\xa0", " ")
    # Preserve paragraph breaks, collapse everything else.
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def fingerprint(text: str) -> str:
    """Hash for dedup: case- and whitespace-insensitive.

    resume-jd-match is built by crossing a resume pool against a JD pool, so the
    same document recurs dozens of times under different labels. Without this
    the "pool" would be mostly duplicates.
    """
    return hashlib.sha1(_WS.sub(" ", text.lower()).strip().encode("utf-8")).hexdigest()

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def resume_score_details() -> Iterator[Record]:
    """callmeech/resume-score-details -- 1031 paired JSON files, both sides raw."""
    src = "callmeech/resume-score-details"
    files = sorted((RAW / "resume-score-details").glob("*.json"))
    for path in files:
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        inp = blob.get("input") or {}
        sid = path.stem

        resume = clean(inp.get("resume"))
        if resume:
            yield Record(resume, src, sid, "resume")

        jd = clean(inp.get("job_description"))
        if jd:
            yield Record(jd, src, sid, "jd")

# `For the given job description <<JD>> the resume: <<RESUME>>. The result is, LABEL`
_PAIR_RE = re.compile(
    r"For the given job description\s*<<(?P<jd>.*?)>>\s*the resume:\s*<<(?P<resume>.*?)>>\s*\."
    r"\s*The result is,\s*(?P<label>.*)$",
    re.DOTALL,
)

def resume_jd_match() -> Iterator[Record]:
    """facehuggerapoorv/resume-jd-match -- 8000 rows, both sides in one string.

    Heavily cross-sampled, so dedup collapses this hard. That is the point:
    the unique documents underneath are what the pool wants.
    """
    import pandas as pd

    src = "facehuggerapoorv/resume-jd-match"
    for split in ("train", "test"):
        path = RAW / "resume-jd-match" / "data" / f"{split}-00000-of-00001.parquet"
        if not path.is_file():
            continue
        df = pd.read_parquet(path)
        for i, row in enumerate(df.itertuples(index=False)):
            m = _PAIR_RE.search(str(row.text))
            if not m:
                continue
            sid = f"{split}-{i}"
            jd = clean(m.group("jd"))
            resume = clean(m.group("resume"))
            if jd:
                yield Record(jd, src, sid, "jd")
            if resume:
                yield Record(resume, src, sid, "resume")

def job_titles_and_descriptions() -> Iterator[Record]:
    """NxtGenIntern/job_titles_and_descriptions -- 289 short synthetic JDs.

    The `Job Description` column is a single sentence, so title and skills are
    folded into the text; on their own the summaries fall under the length floor
    and carry too little signal to be usable as a JD.
    """
    import pandas as pd

    src = "NxtGenIntern/job_titles_and_descriptions"
    path = RAW / "job_titles_and_descriptions" / "new_jobs.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path)
    for i, row in df.iterrows():
        title = clean(row.get("Job Title"))
        skills = clean(row.get("Skills"))
        desc = clean(row.get("Job Description"))
        if not desc:
            continue
        text = "\n\n".join(
            p for p in (title, desc, f"Required skills: {skills}" if skills else "") if p
        )
        yield Record(text, src, str(i), "jd")

def job_descriptions() -> Iterator[Record]:
    """jacob-hugging-face/job-descriptions -- 853 real postings with structure."""
    import pandas as pd

    src = "jacob-hugging-face/job-descriptions"
    path = RAW / "job-descriptions" / "training_data.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path)
    for i, row in df.iterrows():
        jd = clean(row.get("job_description"))
        if not jd:
            continue
        title = clean(row.get("position_title"))
        company = clean(row.get("company_name"))
        header = " -- ".join(p for p in (title, company) if p)
        text = f"{header}\n\n{jd}" if header else jd
        yield Record(text, src, str(i), "jd")

# --- Kaggle sources --------------------------------------------------------

def _listish(value: object) -> list[str]:
    """Several Kaggle columns hold Python list literals as strings.

    e.g. "['Big Data', 'Hadoop', 'Hive']". Fall back to treating the value as a
    plain scalar when it is not a literal.
    """
    import ast

    s = clean(value)
    if not s or s.lower() == "nan":
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [clean(x) for x in parsed if clean(x)]
        except (ValueError, SyntaxError):
            pass
    return [s]

def _section(title: str, body: object) -> str:
    """Render one resume/JD section, or nothing when the field is empty."""
    if isinstance(body, (list, tuple)):
        body = ", ".join(str(b) for b in body if str(b).strip())
    text = clean(body)
    return f"{title}:\n{text}" if text and text.lower() != "nan" else ""

def kaggle_resume_dataset() -> Iterator[Record]:
    """saugataroyarghya/resume-dataset -- 9544 rows, 35 structured columns.

    Stored as parsed fields rather than prose, so the resume text is
    reassembled from them. The same rows also carry a job-requirement side
    (`job_position_name`, `educationaL_requirements`, `skills_required`, ...),
    which yields JDs.
    """
    import pandas as pd

    src = "kaggle/saugataroyarghya/resume-dataset"
    path = RAW / "kaggle-resume-dataset" / "resume_data.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path, low_memory=False)
    # The job-position column carries a UTF-8 BOM in the header.
    pos_col = next((c for c in df.columns if c.lstrip("﻿") == "job_position_name"), None)

    for i, row in df.iterrows():
        skills = _listish(row.get("skills"))
        resume = "\n\n".join(
            p
            for p in (
                _section("Objective", row.get("career_objective")),
                _section("Skills", skills),
                _section("Education", _listish(row.get("degree_names"))),
                _section("Institutions", _listish(row.get("educational_institution_name"))),
                _section("Field of study", _listish(row.get("major_field_of_studies"))),
                _section("Positions held", _listish(row.get("positions"))),
                _section("Companies", _listish(row.get("professional_company_names"))),
                _section("Responsibilities", row.get("responsibilities")),
                _section("Certifications", _listish(row.get("certification_skills"))),
                _section("Languages", _listish(row.get("languages"))),
            )
            if p
        )
        if resume:
            yield Record(resume, src, str(i), "resume")

        title = clean(row.get(pos_col)) if pos_col else ""
        jd = "\n\n".join(
            p
            for p in (
                title,
                _section("Educational requirements", row.get("educationaL_requirements")),
                _section("Experience requirements", row.get("experiencere_requirement")),
                _section("Responsibilities", row.get("responsibilities.1")),
                _section("Required skills", _listish(row.get("skills_required"))),
            )
            if p
        )
        if jd:
            yield Record(jd, src, str(i), "jd")

def kaggle_resume_and_job_description(include_weak_jd: bool = False) -> Iterator[Record]:
    """sayyedfaizan95/resume-and-job-description -- 1200 synthetic records.

    `Target_Job_Description` is *not* a job description despite the name: it
    holds candidate objective statements ("Seeking a challenging role as a
    Software Developer..."), only 333 of them unique across 1200 rows. Feeding
    those into the JD pool would quietly contaminate it, so they are skipped
    unless --include-weak-jd is passed.
    """
    import pandas as pd

    src = "kaggle/sayyedfaizan95/resume-and-job-description"
    path = RAW / "kaggle-resume-and-job-description" / "resume_dataset_1200.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path)

    for i, row in df.iterrows():
        resume = "\n\n".join(
            p
            for p in (
                _section("Current title", row.get("Current_Job_Title")),
                _section("Education", row.get("Degrees")),
                _section("Institution", row.get("Institute_Name")),
                _section("Field of study", row.get("Field_of_Study")),
                _section("Graduation year", row.get("Graduation_Year")),
                _section("Years of experience", row.get("Experience_Years")),
                _section("Previous titles", row.get("Previous_Job_Titles")),
                _section("Skills", row.get("Skills")),
                _section("Certifications", row.get("Certifications")),
            )
            if p
        )
        if resume:
            yield Record(resume, src, str(i), "resume")

        if include_weak_jd:
            jd = clean(row.get("Target_Job_Description"))
            if jd:
                yield Record(jd, src, str(i), "jd")

def kaggle_resume_classification() -> Iterator[Record]:
    """hassnainzaidi/resume-classification-dataset-for-nlp -- 2484 real resumes.

    Raw text is already extracted in `Resume_str`, so the 2484 source PDFs are
    left alone. Categorised across 24 domains.
    """
    import pandas as pd

    src = "kaggle/hassnainzaidi/resume-classification-dataset-for-nlp"
    path = RAW / "kaggle-resume-classification" / "Resume" / "Resume.csv"
    if not path.is_file():
        return
    df = pd.read_csv(path)
    for i, row in df.iterrows():
        text = clean(row.get("Resume_str"))
        if not text:
            continue
        yield Record(text, src, str(row.get("ID") or i), "resume")

# --- Large scraped ("wild") sources ----------------------------------------

def _iter_frames(name: str):
    """Yield each data file in raw/<name>/ as its own DataFrame.

    These repos ship as parquet, csv or jsonl depending on who uploaded them,
    and some are heavily sharded -- linkedin-job-scrape is 488 parquet files.
    Yielding one shard at a time keeps peak memory at a single shard instead of
    the whole dataset, which matters on a 15 GB box also running vLLM.
    """
    import pandas as pd

    root = RAW / name
    if not root.is_dir():
        return

    for pattern, reader in (
        ("**/*.parquet", pd.read_parquet),
        ("**/*.csv", lambda p: pd.read_csv(p, low_memory=False)),
        ("**/*.jsonl", lambda p: pd.read_json(p, lines=True)),
    ):
        # `.cache/huggingface/` holds download metadata, not data.
        paths = sorted(p for p in root.glob(pattern) if ".cache" not in p.parts)
        if not paths:
            continue
        for p in paths:
            try:
                yield reader(p)
            except Exception as exc:  # noqa: BLE001 - skip unreadable shards
                print(f"    ! {name}/{p.name}: {type(exc).__name__}: {exc}")
        return  # first format that matches wins

def _emit(name: str, src: str, kind: str, text_col: str, header_cols=()) -> Iterator[Record]:
    """Yield one Record per row, optionally prefixing a title/company header."""
    row_no = 0
    for df in _iter_frames(name):
        if text_col not in df.columns:
            continue
        for _, row in df.iterrows():
            row_no += 1
            body = clean(row.get(text_col))
            if not body:
                continue
            header = " -- ".join(
                p for p in (clean(row.get(c)) for c in header_cols) if p and p.lower() != "nan"
            )
            text = f"{header}\n\n{body}" if header else body
            yield Record(text, src, str(row_no), kind)

def linkedin_job_scrape() -> Iterator[Record]:
    """ryang2/linkedin-job-scrape -- 166k scraped LinkedIn postings, full text."""
    yield from _emit(
        "linkedin-job-scrape",
        "ryang2/linkedin-job-scrape",
        "jd",
        "job_description",
        ("job_title", "company_name"),
    )

def linkedin_job_postings() -> Iterator[Record]:
    """xanderios/linkedin-job-postings -- 33k LinkedIn postings with salary data."""
    yield from _emit(
        "linkedin-job-postings",
        "xanderios/linkedin-job-postings",
        "jd",
        "description",
        ("title",),
    )

def lang_uk_job_descriptions() -> Iterator[Record]:
    """lang-uk/recruitment-dataset-job-descriptions-english -- 142k real postings.

    English-language subset of a Ukrainian tech job board. High volume, but the
    postings run short, so they pull the JD length distribution down.
    """
    yield from _emit(
        "lang-uk-job-descriptions",
        "lang-uk/recruitment-dataset-job-descriptions-english",
        "jd",
        "Long Description",
        ("Position", "Company Name"),
    )

def lang_uk_candidate_profiles() -> Iterator[Record]:
    """lang-uk/recruitment-dataset-candidate-profiles-english -- 210k CVs.

    Candidate side of the same job board. `CV` already folds in the highlights
    and free-text sections, so it is used directly.
    """
    yield from _emit(
        "lang-uk-candidate-profiles",
        "lang-uk/recruitment-dataset-candidate-profiles-english",
        "resume",
        "CV",
        ("Position",),
    )

def resume_dataset_32k() -> Iterator[Record]:
    """InferencePrince555/Resume-Dataset -- 32k resumes in `Resume_test`."""
    yield from _emit(
        "resume-dataset-32k",
        "InferencePrince555/Resume-Dataset",
        "resume",
        "Resume_test",
    )

SOURCES: dict[str, Callable[..., Iterator[Record]]] = {
    "resume-score-details": resume_score_details,
    "resume-jd-match": resume_jd_match,
    "job_titles_and_descriptions": job_titles_and_descriptions,
    "job-descriptions": job_descriptions,
    "kaggle-resume-dataset": kaggle_resume_dataset,
    "kaggle-resume-and-job-description": kaggle_resume_and_job_description,
    "kaggle-resume-classification": kaggle_resume_classification,
    # Large scraped sources -- these dominate both pools by volume.
    "linkedin-job-scrape": linkedin_job_scrape,
    "linkedin-job-postings": linkedin_job_postings,
    "lang-uk-job-descriptions": lang_uk_job_descriptions,
    "lang-uk-candidate-profiles": lang_uk_candidate_profiles,
    "resume-dataset-32k": resume_dataset_32k,
}

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build resume and JD pools from data/raw/.")
    ap.add_argument("--min-resume", type=int, default=DEFAULT_MIN_RESUME)
    ap.add_argument("--min-jd", type=int, default=DEFAULT_MIN_JD)
    ap.add_argument("--outdir", default=str(ROOT))
    ap.add_argument(
        "--include-weak-jd",
        action="store_true",
        help="also pool resume-and-job-description's Target_Job_Description column, "
        "which holds candidate objective statements rather than real JDs",
    )
    args = ap.parse_args(argv)

    floors = {"resume": args.min_resume, "jd": args.min_jd}
    seen: dict[str, set[str]] = {"resume": set(), "jd": set()}
    stats: dict[str, Counter] = {}

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    targets = {
        "resume": outdir / "resumes.json",
        "jd": outdir / "job_descriptions.json",
    }

    # Records are written as they are accepted rather than accumulated. At this
    # scale (~600k documents, >2 GB of text) holding both pools in memory while
    # a vLLM server shares the box risks an OOM that would take the server with
    # it. Only the dedup fingerprints, lengths and counts are kept resident.
    handles = {k: p.open("w", encoding="utf-8") for k, p in targets.items()}
    written: dict[str, int] = {"resume": 0, "jd": 0}
    lengths: dict[str, list[int]] = {"resume": [], "jd": []}
    by_source: dict[str, Counter] = {"resume": Counter(), "jd": Counter()}
    for fh in handles.values():
        fh.write("[\n")

    for name, fn in SOURCES.items():
        counter: Counter = Counter()
        if not (RAW / name).exists():
            print(f"  {name:<32} SKIPPED (not downloaded)")
            stats[name] = Counter(missing=1)
            continue
        kwargs = (
            {"include_weak_jd": args.include_weak_jd}
            if name == "kaggle-resume-and-job-description"
            else {}
        )
        for rec in fn(**kwargs):
            counter[f"{rec.kind}_seen"] += 1
            if len(rec.text) < floors[rec.kind]:
                counter[f"{rec.kind}_too_short"] += 1
                continue
            fp = fingerprint(rec.text)
            if fp in seen[rec.kind]:
                counter[f"{rec.kind}_duplicate"] += 1
                continue
            seen[rec.kind].add(fp)
            counter[f"{rec.kind}_kept"] += 1

            # One record per line inside a JSON array: a single valid JSON
            # document, but greppable and far smaller than indented output.
            # Fixed three-key shape, identical for every record in both pools.
            fh = handles[rec.kind]
            if written[rec.kind]:
                fh.write(",\n")
            fh.write(
                json.dumps(
                    {
                        "id": f"{name}:{rec.kind}:{rec.source_id}",
                        "source": rec.source,
                        "text": rec.text,
                    },
                    ensure_ascii=False,
                )
            )
            written[rec.kind] += 1
            lengths[rec.kind].append(len(rec.text))
            by_source[rec.kind][rec.source] += 1

        stats[name] = counter
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counter.items()))
        print(f"  {name:<32} {summary}")

    for fh in handles.values():
        fh.write("\n]\n")
        fh.close()

    manifest = {
        "generated_by": "build_pool.py",
        "length_floors": floors,
        "totals": {
            "resumes": written["resume"],
            "job_descriptions": written["jd"],
        },
        "per_source": {k: dict(v) for k, v in stats.items()},
        "by_source_totals": {kind: dict(c) for kind, c in by_source.items()},
    }
    (outdir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    for kind, path in targets.items():
        mb = path.stat().st_size / 1e6
        chars = sorted(lengths[kind])
        median = chars[len(chars) // 2] if chars else 0
        print(f"{path.name:<24} {written[kind]:>7} records  {mb:>8.1f} MB  median {median} chars")
    print(f"{'MANIFEST.json':<24} per-source counts and dedup stats")
    return 0

if __name__ == "__main__":
    sys.exit(main())
