"""Subprocess wrapper around the vendored career-ops PDF pipeline.

build-cv-html.mjs and generate-pdf.mjs are used unmodified (MIT, from
santifer/career-ops) -- this module only shells out to them. generate-pdf.mjs
enforces that its output path stays inside the pdf-pipeline/ directory (a
path-traversal guard in the upstream script), so all work happens under
pdf-pipeline/work/<request-id>/.
"""
import json
import subprocess
import uuid
from pathlib import Path

PIPELINE_DIR = Path("/home/kasra_research/resume-service/pdf-pipeline")
WORK_DIR = PIPELINE_DIR / "work"


class PdfPipelineError(RuntimeError):
    pass


def render_pdf(payload: dict) -> Path:
    """Run payload -> HTML -> PDF, return the absolute path to the PDF."""
    request_id = uuid.uuid4().hex[:12]
    work_dir = WORK_DIR / request_id
    work_dir.mkdir(parents=True, exist_ok=True)

    input_json = work_dir / "payload.json"
    input_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    html_path = work_dir / "cv.html"
    _run_node(["build-cv-html.mjs", str(input_json), str(html_path)], step="build-cv-html.mjs")

    page_format = payload.get("page_format", "letter")
    if page_format not in ("letter", "a4"):
        page_format = "letter"
    pdf_rel = f"work/{request_id}/cv.pdf"
    _run_node(
        ["generate-pdf.mjs", str(html_path), pdf_rel, f"--format={page_format}"],
        step="generate-pdf.mjs",
    )

    pdf_path = PIPELINE_DIR / pdf_rel
    if not pdf_path.exists():
        raise PdfPipelineError("generate-pdf.mjs reported success but no PDF was written")
    return pdf_path


def _run_node(args: list[str], step: str):
    proc = subprocess.run(
        ["node", *args], cwd=PIPELINE_DIR, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise PdfPipelineError(f"{step} failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
