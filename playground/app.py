"""Local phase-5 evaluation and interpretability playground."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from inference import InferenceError, explainer
from pdf_text import extract_pdf_text
from segment import (
    ORDERS,
    DEFAULT_JD_MIN_WORDS,
    DEFAULT_MERGE_BELOW_WORDS,
    DEFAULT_ORDER,
    DEFAULT_RESUME_MIN_WORDS,
)


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
SAMPLES = ROOT / "samples"

app = FastAPI(title="Phase 5 Fit Lens", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return explainer.status


@app.get("/api/samples")
def samples():
    return [json.loads(path.read_text()) for path in sorted(SAMPLES.glob("*.json"))]


async def _resolve_text(text: str, upload: UploadFile | None, label: str) -> str:
    if text and text.strip():
        return text.strip()
    if upload is None:
        return ""
    data = await upload.read()
    if not data:
        return ""
    filename = upload.filename or f"{label}.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"{label} upload must be a PDF")
    try:
        return extract_pdf_text(data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evaluate")
async def evaluate(
    resume_text: str = Form(""),
    jd_text: str = Form(""),
    # Segmentation thresholds, in words: the length at which a paragraph becomes
    # long enough to split further. Defaults come from tuning/REPORT.md.
    resume_min_words: int = Form(DEFAULT_RESUME_MIN_WORDS),
    jd_min_words: int = Form(DEFAULT_JD_MIN_WORDS),
    merge_below_words: int = Form(DEFAULT_MERGE_BELOW_WORDS),
    order: str = Form(DEFAULT_ORDER),
    resume_file: UploadFile | None = File(None),
    jd_file: UploadFile | None = File(None),
):
    resume = await _resolve_text(resume_text, resume_file, "Resume")
    jd = await _resolve_text(jd_text, jd_file, "JD")
    if not resume or not jd:
        raise HTTPException(
            status_code=400,
            detail="Provide both a resume and a JD as text or PDF.",
        )
    # Bad input is a client error; InferenceError maps to 503, which is for a
    # model/runtime problem the caller cannot fix by changing the request.
    if order not in ORDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown split order '{order}'. Use {' or '.join(ORDERS)}.",
        )
    try:
        return explainer.evaluate(resume, jd, resume_min_words, jd_min_words,
                                  merge_below_words, order)
    except InferenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc
