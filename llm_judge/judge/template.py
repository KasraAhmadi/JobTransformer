"""User-authored judging templates.

A template is a YAML file that owns everything about how a case is judged:
the standing instructions (`system`), how the case is rendered into a prompt
(`user`, a Jinja2 template), and the shape the verdict is decoded into
(`schema`). Nothing about the judging criteria lives in Python -- edit the
YAML, rerun, done.

    name: my-pairwise
    description: how my team compares two drafts
    schema: pairwise              # built-in shape, or `schema_json:` / `schema_file:`
    system: |
      You are an impartial judge...
    user: |
      ## Instruction

      {{ instruction }}

      {% if criteria %}## Criteria

      {{ criteria }}

      {% endif %}## Response A

      {{ response_a }}

      ## Response B

      {{ response_b }}

Every key of a case object is exposed to the Jinja context, so a template can
use any field your JSONL carries. Fields your template cannot do without go in
`required_fields`: a case missing one fails loudly instead of quietly rendering
a prompt with a hole in it. Anything else is optional and renders empty, so
`{% if criteria %}` works as expected.

Templates resolve by name from `templates/` or by path:

    --template pairwise
    --template ./my-templates/strict-pairwise.yaml
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, Undefined
from pydantic import BaseModel, ValidationError

from judge.config import ROOT
from judge.schema import (
    FaithfulnessVerdict,
    FitVerdict,
    PairwiseVerdict,
    RubricVerdict,
    json_schema,
)

TEMPLATES_DIR = ROOT / "templates"

# Named verdict shapes a template can reference. Anything else needs an
# explicit `schema_json:` / `schema_file:`.
BUILTIN_SCHEMAS: dict[str, type[BaseModel]] = {
    "pairwise": PairwiseVerdict,
    "fit": FitVerdict,
    "rubric": RubricVerdict,
    "faithfulness": FaithfulnessVerdict,
}

# Undefined (not StrictUndefined): absent fields must stay falsy so the
# `{% if optional %}` idiom works. Fields that must be present are declared in
# the template's `required_fields` and checked before rendering -- that is the
# loud failure, rather than every optional field needing a guard.
_ENV = Environment(undefined=Undefined, trim_blocks=False, lstrip_blocks=False)


class DictVerdict:
    """Verdict backed by a plain dict, for templates with a custom schema.

    vLLM decodes under the supplied JSON Schema, so the payload already
    conforms; this just gives it the same attribute access the pydantic
    verdicts have so downstream code does not need to branch.
    """

    def __init__(self, data: dict):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(
                f"verdict has no field {name!r}; template schema returned "
                f"{sorted(self._data)}"
            ) from None

    def model_dump(self) -> dict:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"DictVerdict({self._data!r})"


@dataclass(frozen=True)
class Template:
    name: str
    system: str
    user: str
    schema_json: dict
    schema_name: str
    description: str = ""
    model: type[BaseModel] | None = None
    path: Path | None = None
    required_fields: tuple[str, ...] = ()

    def render(self, case: dict) -> str:
        """Render a case into the user turn."""
        missing = [f for f in self.required_fields if f not in case]
        if missing:
            raise SystemExit(
                f"template {self.name!r}: case {case.get('id', '?')!r} is missing "
                f"required field(s) {missing}"
            )
        return _ENV.from_string(self.user).render(**case).strip()

    def parse(self, raw: str) -> Any:
        """Decode a raw completion into a verdict object."""
        if self.model is not None:
            return self.model.model_validate_json(raw)
        return DictVerdict(json.loads(raw))

    @property
    def is_pairwise(self) -> bool:
        """Whether --swap position-debiasing applies to this template."""
        props = self.schema_json.get("properties", {})
        return "winner" in props


def _resolve_schema(spec: dict, source: Path) -> tuple[dict, str, type[BaseModel] | None]:
    named = spec.get("schema")
    inline = spec.get("schema_json")
    from_file = spec.get("schema_file")

    provided = [k for k in ("schema", "schema_json", "schema_file") if spec.get(k)]
    if len(provided) != 1:
        raise SystemExit(
            f"{source}: give exactly one of schema / schema_json / schema_file "
            f"(got {provided or 'none'})"
        )

    if named:
        if named not in BUILTIN_SCHEMAS:
            raise SystemExit(
                f"{source}: unknown schema {named!r}; "
                f"built-ins are {sorted(BUILTIN_SCHEMAS)}, or supply schema_json/schema_file"
            )
        model = BUILTIN_SCHEMAS[named]
        return json_schema(model), model.__name__, model

    if from_file:
        schema_path = (source.parent / from_file).resolve()
        if not schema_path.is_file():
            raise SystemExit(f"{source}: schema_file not found: {schema_path}")
        inline = json.loads(schema_path.read_text(encoding="utf-8"))

    if not isinstance(inline, dict):
        raise SystemExit(f"{source}: schema_json must be a JSON Schema object")
    return inline, str(spec.get("schema_name") or "Verdict"), None


def load(ref: str) -> Template:
    """Load a template by name (from templates/) or by path."""
    candidates = [Path(ref)]
    if not ref.endswith((".yaml", ".yml")):
        candidates += [TEMPLATES_DIR / f"{ref}.yaml", TEMPLATES_DIR / f"{ref}.yml"]

    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise SystemExit(
            f"template {ref!r} not found. Available: {', '.join(available()) or '(none)'}\n"
            f"  (looked in {TEMPLATES_DIR} and as a literal path)"
        )

    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SystemExit(f"{path}: invalid YAML -- {exc}") from None
    if not isinstance(spec, dict):
        raise SystemExit(f"{path}: template must be a YAML mapping")

    for key in ("system", "user"):
        if not str(spec.get(key) or "").strip():
            raise SystemExit(f"{path}: missing required key {key!r}")

    schema_json, schema_name, model = _resolve_schema(spec, path)

    required = spec.get("required_fields") or []
    if not isinstance(required, list):
        raise SystemExit(f"{path}: required_fields must be a list")

    return Template(
        name=str(spec.get("name") or path.stem),
        system=str(spec["system"]).strip(),
        user=str(spec["user"]),
        schema_json=schema_json,
        schema_name=schema_name,
        description=str(spec.get("description") or ""),
        model=model,
        path=path,
        required_fields=tuple(str(f) for f in required),
    )


def available() -> list[str]:
    if not TEMPLATES_DIR.is_dir():
        return []
    return sorted(p.stem for p in TEMPLATES_DIR.glob("*.y*ml"))


def validate(ref: str) -> Template:
    """Load a template and smoke-test its Jinja rendering."""
    template = load(ref)
    try:
        _ENV.from_string(template.user)
    except Exception as exc:
        raise SystemExit(f"{template.path}: invalid Jinja in `user` -- {exc}") from None
    return template


__all__ = ["Template", "DictVerdict", "load", "available", "validate", "BUILTIN_SCHEMAS"]
