"""Client for the local vLLM judge server.

Wraps the OpenAI-compatible endpoint with the three things a judging harness
actually needs: schema-constrained decoding, bounded concurrency, and verdicts
that carry enough provenance to audit later.

All judging criteria live in the template (see judge/template.py). Nothing in
this module knows what makes a good answer.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from openai import OpenAI
from pydantic import ValidationError

from judge.config import SETTINGS, Settings
from judge.template import DictVerdict, Template


@dataclass
class JudgeResult:
    """One verdict plus everything needed to audit or replay it."""

    case_id: str
    template: str
    verdict: Any | None
    raw: str = ""
    error: str | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict is not None

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "template": self.template,
            "verdict": self.verdict.model_dump() if self.verdict else None,
            "error": self.error,
            "latency_s": round(self.latency_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            **({"thinking": self.reasoning} if self.reasoning else {}),
            **({"meta": self.meta} if self.meta else {}),
        }


class JudgeClient:
    def __init__(self, settings: Settings = SETTINGS):
        self.s = settings
        # Retries are handled in _call so a schema-violating response can be
        # retried the same way a transport error is; the SDK's own retry layer
        # only sees HTTP failures.
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.request_timeout,
            max_retries=0,
        )

    # -- single call --------------------------------------------------------

    def judge(self, template: Template, case: dict, case_id: str = "") -> JudgeResult:
        case_id = case_id or str(case.get("id") or "case")
        messages = [
            {"role": "system", "content": template.system},
            {"role": "user", "content": template.render(case)},
        ]
        return self._call(template, messages, case_id)

    def _call(self, template: Template, messages: list[dict], case_id: str) -> JudgeResult:
        extra_body: dict[str, Any] = {
            # Qwen3.5's chat template gates its reasoning block on this kwarg.
            "chat_template_kwargs": {"enable_thinking": self.s.thinking},
        }

        last_error = ""
        started = time.perf_counter()
        for attempt in range(self.s.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.s.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.s.temperature,
                    top_p=self.s.top_p,
                    seed=self.s.seed,
                    max_tokens=self.s.max_tokens,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": template.schema_name,
                            "schema": template.schema_json,
                            "strict": True,
                        },
                    },
                    extra_body=extra_body,
                )
                choice = resp.choices[0]
                raw = choice.message.content or ""
                # vLLM surfaces the thinking block separately when a reasoning
                # parser is enabled; keep it for auditing, never for scoring.
                thinking = getattr(choice.message, "reasoning_content", "") or ""

                verdict = template.parse(raw)
                usage = resp.usage
                return JudgeResult(
                    case_id=case_id,
                    template=template.name,
                    verdict=verdict,
                    raw=raw,
                    latency_s=time.perf_counter() - started,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    reasoning=thinking,
                )
            except (ValidationError, json.JSONDecodeError) as exc:
                # Structured decoding makes this rare; it still happens when the
                # verdict is truncated by max_tokens mid-object.
                last_error = f"schema: {exc}"
            except Exception as exc:  # transport, server, timeout
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.s.max_retries - 1:
                time.sleep(1.5 * (attempt + 1))

        return JudgeResult(
            case_id=case_id,
            template=template.name,
            verdict=None,
            error=last_error,
            latency_s=time.perf_counter() - started,
        )

    # -- batch --------------------------------------------------------------

    def judge_many(
        self,
        template: Template,
        cases: Sequence[dict],
        on_result: Callable[[int, int, JudgeResult], None] | None = None,
    ) -> list[JudgeResult]:
        """Judge a batch, preserving input order.

        Concurrency is capped at the server's max_num_seqs; extra threads would
        only queue inside vLLM while holding open sockets.
        """
        results: list[JudgeResult | None] = [None] * len(cases)
        with ThreadPoolExecutor(max_workers=self.s.concurrency) as pool:
            futures = {
                pool.submit(self.judge, template, case, str(case.get("id") or i)): i
                for i, case in enumerate(cases)
            }
            # Report progress in completion order; store by index so the
            # returned list still lines up with the input.
            for done, future in enumerate(as_completed(futures), 1):
                idx = futures[future]
                results[idx] = future.result()
                if on_result:
                    on_result(done, len(cases), results[idx])
        return [r for r in results if r is not None]

    # -- pairwise with position-swap debiasing ------------------------------

    def judge_pairwise_debiased(self, template: Template, case: dict) -> JudgeResult:
        """Run A/B in both orders and only call a winner if both agree.

        Position bias is the dominant artefact in pairwise LLM judging: the same
        model will prefer whichever response it read first on a meaningful
        fraction of ties. Running both orders converts that bias into a visible
        disagreement instead of a silent vote.

        Requires a template whose schema has a `winner` field of A/B/tie.
        """
        if not template.is_pairwise:
            raise SystemExit(
                f"template {template.name!r} has no `winner` field -- "
                f"position-swap debiasing does not apply to it"
            )

        case_id = str(case.get("id") or "case")
        swapped = dict(case)
        swapped["response_a"], swapped["response_b"] = (
            case["response_b"],
            case["response_a"],
        )

        first = self.judge(template, case, f"{case_id}#ab")
        second = self.judge(template, swapped, f"{case_id}#ba")

        if not (first.ok and second.ok):
            failed = first if not first.ok else second
            return JudgeResult(
                case_id=case_id,
                template=template.name,
                verdict=None,
                error=failed.error,
                latency_s=first.latency_s + second.latency_s,
            )

        # In the swapped run the labels are inverted, so map back to the
        # original orientation before comparing.
        flip = {"A": "B", "B": "A", "tie": "tie"}
        w1 = first.verdict.winner
        w2 = flip.get(second.verdict.winner, second.verdict.winner)

        consistent = w1 == w2
        merged_data = dict(first.verdict.model_dump())
        merged_data["winner"] = w1 if consistent else "tie"
        if "confidence" in merged_data and not consistent:
            merged_data["confidence"] = "low"
        merged = (
            template.model(**merged_data) if template.model else DictVerdict(merged_data)
        )

        return JudgeResult(
            case_id=case_id,
            template=template.name,
            verdict=merged,
            latency_s=first.latency_s + second.latency_s,
            prompt_tokens=first.prompt_tokens + second.prompt_tokens,
            completion_tokens=first.completion_tokens + second.completion_tokens,
            meta={
                "order_ab": w1,
                "order_ba": w2,
                "position_consistent": consistent,
                "verdict_ab": first.verdict.model_dump(),
                "verdict_ba": second.verdict.model_dump(),
            },
        )

    def health(self) -> tuple[bool, str]:
        try:
            models = self.client.models.list()
            served = [m.id for m in models.data]
            if self.s.model not in served:
                return False, f"server is up but serves {served}, not {self.s.model!r}"
            return True, f"ok -- serving {self.s.model}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"


def load_jsonl(path: str) -> list[dict]:
    cases = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON -- {exc}") from None
    return cases


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
