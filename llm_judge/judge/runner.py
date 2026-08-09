"""CLI: run a judging template over a JSONL case file and report agreement.

    python -m judge.runner --template career_ops_fit --input data/career_ops_golden.jsonl
    python -m judge.runner --template pairwise --input data/sample_pairwise.jsonl --swap
    python -m judge.runner --template ./my-templates/strict.yaml --input cases.jsonl

The template owns the judging criteria; this module only orchestrates. When
cases carry a `label`, the runner scores the judge against it -- archetype
exact-match as the gate, score as a tolerance-banded secondary signal, the same
metric career-ops/eval-golden.mjs uses, so a local judge is directly comparable
to the frozen reference labels.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from judge import template as templates
from judge.client import JudgeClient, load_jsonl, write_jsonl
from judge.config import RESULTS_DIR, SETTINGS, Settings

# Same defaults as career-ops/eval-golden.mjs, so numbers are comparable.
SCORE_TOLERANCE = 0.5
MIN_ARCHETYPE_AGREEMENT = 0.8


def _summary_block(verdict) -> str:
    """Emit the `---SCORE_SUMMARY---` contract every career-ops *-eval.mjs uses."""
    return (
        "---SCORE_SUMMARY---\n"
        f"SCORE: {verdict.score}\n"
        f"ARCHETYPE: {verdict.archetype}\n"
        "---END_SUMMARY---"
    )


def _field(verdict, name):
    try:
        return getattr(verdict, name)
    except AttributeError:
        return None


def _score_against_labels(results, cases_by_id) -> dict:
    """Agreement metrics for any template whose cases carry `label`.

    Keyed off which label fields are present rather than off the template name,
    so a user-supplied template gets the same scoring for free as long as its
    verdict exposes matching field names.
    """
    rows, deltas = [], []
    archetype_hits = archetype_total = 0
    score_hits = score_total = 0

    for r in results:
        label = (cases_by_id.get(r.case_id) or {}).get("label")
        if not (r.ok and isinstance(label, dict)):
            continue

        row: dict = {"case": r.case_id}

        got_archetype = _field(r.verdict, "archetype")
        if "archetype" in label and got_archetype is not None:
            hit = str(got_archetype).lower() == str(label["archetype"]).lower()
            archetype_hits += hit
            archetype_total += 1
            row |= {
                "archetype": got_archetype,
                "label_archetype": label["archetype"],
                "archetype_ok": hit,
            }

        got_score = _field(r.verdict, "score")
        if "score" in label and got_score is not None:
            delta = abs(float(got_score) - float(label["score"]))
            hit = delta <= SCORE_TOLERANCE
            score_hits += hit
            score_total += 1
            deltas.append(delta)
            row |= {
                "score": got_score,
                "label_score": label["score"],
                "delta": round(delta, 2),
                "score_ok": hit,
            }

        if len(row) > 1:
            rows.append(row)

    if not rows:
        return {}

    metrics: dict = {"labeled_cases": len(rows), "rows": rows}
    if archetype_total:
        agreement = archetype_hits / archetype_total
        metrics |= {
            "archetype_agreement": agreement,
            "gate_passed": agreement >= MIN_ARCHETYPE_AGREEMENT,
            "gate_threshold": MIN_ARCHETYPE_AGREEMENT,
        }
    if score_total:
        metrics |= {
            "score_agreement": score_hits / score_total,
            "mean_abs_score_delta": statistics.mean(deltas),
            "score_tolerance": SCORE_TOLERANCE,
        }
    return metrics


def _print_label_table(metrics: dict) -> None:
    has_archetype = "archetype_agreement" in metrics
    has_score = "score_agreement" in metrics

    header = f"\n{'case':<32}"
    if has_archetype:
        header += f" {'archetype':<26} {'label':<26}"
    if has_score:
        header += f" {'score':>6} {'lbl':>5} {'d':>5}"
    print(header)
    width = 32 + (54 if has_archetype else 0) + (19 if has_score else 0) + 8
    print("-" * width)

    for row in metrics["rows"]:
        line = f"{row['case']:<32}"
        if has_archetype:
            line += f" {str(row.get('archetype', '')):<26} {str(row.get('label_archetype', '')):<26}"
        if has_score:
            flag = "" if row.get("score_ok", True) else "!"
            line += f" {row.get('score', ''):>6} {row.get('label_score', ''):>5} {row.get('delta', ''):>5}{flag}"
        if has_archetype:
            line += "  OK " if row.get("archetype_ok") else "  MISS"
        print(line)

    print("-" * width)
    if has_archetype:
        print(
            f"archetype agreement : {metrics['archetype_agreement']:.0%} "
            f"({'PASS' if metrics['gate_passed'] else 'FAIL'} "
            f"vs {metrics['gate_threshold']:.0%} gate)"
        )
    if has_score:
        print(
            f"score agreement     : {metrics['score_agreement']:.0%} "
            f"(within +/-{SCORE_TOLERANCE})"
        )
        print(f"mean |delta score|  : {metrics['mean_abs_score_delta']:.2f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="judge.runner",
        description="Run the local Qwen3.5-9B judge over a case file using a template.",
    )
    ap.add_argument(
        "--template",
        "--rubric",
        dest="template",
        help="template name from templates/, or a path to a .yaml template",
    )
    ap.add_argument("--input", help="JSONL, one case per line")
    ap.add_argument("--output", help="JSONL verdicts (default: results/<template>-<ts>.jsonl)")
    ap.add_argument("--limit", type=int, help="only judge the first N cases")
    ap.add_argument(
        "--swap",
        action="store_true",
        help="pairwise templates only: run both A/B orders and require agreement (2x cost)",
    )
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3.5 reasoning mode")
    ap.add_argument("--concurrency", type=int, help=f"default {SETTINGS.concurrency}")
    ap.add_argument("--temperature", type=float, help=f"default {SETTINGS.temperature}")
    ap.add_argument("--top-p", type=float, help=f"default {SETTINGS.top_p}")
    ap.add_argument(
        "--summary-block",
        action="store_true",
        help="also print the ---SCORE_SUMMARY--- block per case (needs score+archetype)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="render the first case's prompt and exit, without calling the model",
    )
    ap.add_argument("--list-templates", action="store_true", help="list templates and exit")
    args = ap.parse_args(argv)

    if args.list_templates:
        print(f"templates in {templates.TEMPLATES_DIR}:")
        for name in templates.available():
            t = templates.load(name)
            print(f"  {name:<20} {t.description}")
        print(f"\nbuilt-in verdict schemas: {', '.join(sorted(templates.BUILTIN_SCHEMAS))}")
        return 0

    if not args.template or not args.input:
        ap.error("--template and --input are required (or use --list-templates)")

    tmpl = templates.validate(args.template)
    cases = load_jsonl(args.input)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print(f"no cases in {args.input}", file=sys.stderr)
        return 2

    for i, case in enumerate(cases):
        case.setdefault("id", str(i))
    cases_by_id = {str(c["id"]): c for c in cases}

    if args.dry_run:
        print(f"template: {tmpl.name}  ({tmpl.path})")
        print(f"schema  : {tmpl.schema_name}\n")
        print("=== system ===")
        print(tmpl.system)
        print("\n=== user (case 1) ===")
        print(tmpl.render(cases[0]))
        return 0

    settings = Settings(
        thinking=args.thinking or SETTINGS.thinking,
        concurrency=args.concurrency or SETTINGS.concurrency,
        temperature=(
            args.temperature if args.temperature is not None else SETTINGS.temperature
        ),
        top_p=args.top_p if args.top_p is not None else SETTINGS.top_p,
    )
    client = JudgeClient(settings)

    healthy, message = client.health()
    if not healthy:
        print(f"judge server not reachable: {message}", file=sys.stderr)
        print("start it with:  ./scripts/serve.sh", file=sys.stderr)
        return 2

    print(f"server  : {message}  (thinking={'on' if settings.thinking else 'off'})")
    print(f"template: {tmpl.name} -- {tmpl.description}")
    print(f"          {tmpl.path}")
    print(f"cases   : {len(cases)} from {args.input}\n")

    started = time.perf_counter()

    if args.swap:
        results = []
        for n, case in enumerate(cases, 1):
            result = client.judge_pairwise_debiased(tmpl, case)
            flag = "" if result.meta.get("position_consistent", True) else "  [position-inconsistent]"
            state = result.verdict.winner if result.ok else f"ERROR {result.error}"
            print(f"[{n}/{len(cases)}] {result.case_id}: {state}{flag}")
            results.append(result)
    else:
        def progress(done: int, total: int, result) -> None:
            state = "ok" if result.ok else f"ERROR {result.error}"
            print(f"[{done}/{total}] {result.case_id}: {state} ({result.latency_s:.1f}s)")

        results = client.judge_many(tmpl, cases, on_result=progress)

    elapsed = time.perf_counter() - started
    failures = [r for r in results if not r.ok]
    completion_tokens = sum(r.completion_tokens for r in results)

    out_path = (
        Path(args.output)
        if args.output
        else RESULTS_DIR / f"{tmpl.name}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(str(out_path), (r.to_dict() for r in results))

    print(f"\n{len(results) - len(failures)}/{len(results)} judged in {elapsed:.1f}s")
    if completion_tokens:
        print(f"generated {completion_tokens} tokens ({completion_tokens / elapsed:.1f} tok/s)")
    if failures:
        print(f"{len(failures)} failed:")
        for f in failures[:5]:
            print(f"  {f.case_id}: {f.error}")
    print(f"verdicts -> {out_path}")

    if args.summary_block:
        print()
        for r in results:
            if r.ok and _field(r.verdict, "score") is not None:
                print(f"# {r.case_id}\n{_summary_block(r.verdict)}\n")

    metrics = _score_against_labels(results, cases_by_id)
    if metrics:
        _print_label_table(metrics)

    if args.swap and results:
        consistent = sum(1 for r in results if r.meta.get("position_consistent"))
        print(
            f"position consistency: {consistent}/{len(results)} "
            f"({consistent / len(results):.0%})"
        )

    if metrics:
        metrics_path = out_path.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"metrics  -> {metrics_path}")
        if "gate_passed" in metrics:
            return 0 if metrics["gate_passed"] else 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
