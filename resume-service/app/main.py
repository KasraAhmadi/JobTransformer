"""Resume inference service.

Endpoints:
  POST /evaluate         {resume, jd} -> {label: fit|maybe|not_fit, scores}
  POST /generate         {resume, jd} -> tailored resume PDF (binary response)
  POST /generate/stream  {resume, jd} -> Server-Sent Events: token deltas while
                          the model writes, then one final "pdf" event with the
                          rendered PDF (base64) once the pipeline finishes.

Both models load once at startup and stay resident (GPU: Tesla P4, 7.68GB).
See app/classifier.py and app/generator.py for the per-model design notes.
"""
import asyncio
import base64
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.classifier import MODEL_DIR as CLASSIFIER_MODEL_DIR
from app.classifier import classifier
from app.fact_check import verify_and_clean
from app.generator import _extract_json, generator
from app.pdf_pipeline import PdfPipelineError, render_pdf

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("resume-service")

app = FastAPI(title="Resume Inference Service")

_SENTINEL = object()


class EvalRequest(BaseModel):
    resume: str = Field(..., min_length=1)
    jd: str = Field(..., min_length=1)


class EvalResponse(BaseModel):
    label: str
    scores: dict


@app.on_event("startup")
def load_models():
    log.info("loading generator (Qwen3.5-2B)...")
    generator.load()
    log.info("generator loaded")
    try:
        log.info("loading classifier from %s...", CLASSIFIER_MODEL_DIR)
        classifier.load()
        log.info("classifier loaded")
    except FileNotFoundError as e:
        log.warning("classifier not loaded yet: %s", e)


@app.get("/health")
def health():
    return {
        "generator_loaded": generator.is_loaded,
        "classifier_loaded": classifier.is_loaded,
    }


@app.post("/evaluate", response_model=EvalResponse)
def evaluate(req: EvalRequest):
    if not classifier.is_loaded:
        try:
            classifier.load()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    result = classifier.classify(req.resume, req.jd)
    return EvalResponse(label=result.label, scores=result.scores)


def _finalize_pdf(payload: dict, resume: str) -> tuple[Path, str, list[str]]:
    """payload -> (fact-checked) PDF path + suggested filename + warnings."""
    payload, warnings = verify_and_clean(payload, resume)
    if warnings:
        log.warning("fact-check stripped %d unverified claim(s): %s", len(warnings), warnings)
    pdf_path = render_pdf(payload)  # raises PdfPipelineError
    name = (payload.get("candidate") or {}).get("name", "candidate")
    filename = f"resume-{name.replace(' ', '-').lower()}.pdf"
    return pdf_path, filename, warnings


@app.post("/generate")
def generate(req: EvalRequest):
    if not generator.is_loaded:
        raise HTTPException(status_code=503, detail="Generator not loaded")
    try:
        payload = generator.generate_payload(req.resume, req.jd)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"Model did not return valid JSON: {e}")

    try:
        pdf_path, filename, warnings = _finalize_pdf(payload, req.resume)
    except PdfPipelineError as e:
        raise HTTPException(status_code=500, detail=str(e))

    headers = {"X-Fact-Check-Warnings": str(len(warnings))}
    return FileResponse(pdf_path, media_type="application/pdf", filename=filename, headers=headers)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _next_or_sentinel(it):
    try:
        return next(it)
    except StopIteration:
        return _SENTINEL


@app.post("/generate/stream")
async def generate_stream(req: EvalRequest):
    """SSE stream: {"type": "token", "text": "..."} deltas while generating,
    then one {"type": "pdf", "filename", "content_base64", "warnings"} event,
    or {"type": "error", "message"} if something failed along the way."""
    if not generator.is_loaded:
        raise HTTPException(status_code=503, detail="Generator not loaded")

    async def event_source():
        loop = asyncio.get_event_loop()
        chunks: list[str] = []
        try:
            sync_iter = iter(generator.stream_generate(req.resume, req.jd))
            while True:
                chunk = await loop.run_in_executor(None, _next_or_sentinel, sync_iter)
                if chunk is _SENTINEL:
                    break
                chunks.append(chunk)
                yield _sse({"type": "token", "text": chunk})
        except Exception as e:
            log.exception("streaming generation failed")
            yield _sse({"type": "error", "message": str(e)})
            return

        try:
            payload = _extract_json("".join(chunks))
        except ValueError as e:
            yield _sse({"type": "error", "message": f"Model did not return valid JSON: {e}"})
            return

        try:
            pdf_path, filename, warnings = await loop.run_in_executor(
                None, _finalize_pdf, payload, req.resume
            )
        except PdfPipelineError as e:
            yield _sse({"type": "error", "message": str(e)})
            return

        pdf_bytes = await loop.run_in_executor(None, pdf_path.read_bytes)
        yield _sse({
            "type": "pdf",
            "filename": filename,
            "warnings": warnings,
            "content_base64": base64.b64encode(pdf_bytes).decode("ascii"),
        })

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
