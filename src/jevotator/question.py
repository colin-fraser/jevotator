"""Question DSL parser, parameter rendering, and question directory index."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .errors import MissingParameterError, QuestionParseError
from .yaml_utils import load_yaml

QuestionKind = Literal["choice", "text", "json"]
_VALID_KINDS = {"choice", "text", "json"}
_FIELD_TYPE_ALIASES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "object": "object",
    "array": "array",
}
_CHOICE_RE = re.compile(
    r"^-\s+(?:\*\*([A-Za-z_][A-Za-z0-9_-]*)\*\*|`([A-Za-z_][A-Za-z0-9_-]*)`|([A-Za-z_][A-Za-z0-9_-]*))\s*:\s*(.*)$"
)
_SECTION_HEADING_RE = re.compile(
    r"^##\s+([A-Za-z_][A-Za-z0-9_/-]*)(?:\s+\[(choice|text|json)\])?\s*$"
)
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})\s*([A-Za-z0-9_-]*)\s*$")
_PARAM_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\}\}")
_DEFAULT_EXTENSIONS = (".txt", ".q", ".md")


def canonical_sha(obj: Any) -> str:
    """Short deterministic SHA-256 hex digest over canonical JSON."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RenderedQuestion:
    """A fully parameterized question ready to send to any backend."""

    id: str
    instructions: str
    choices: dict[str, str]
    sha: str
    kind: QuestionKind = "choice"
    schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class Question:
    """A parsed question template from the question DSL (`choice`, `text`, or `json`)."""

    id: str
    instructions: str
    choices: dict[str, str] = field(default_factory=dict)
    kind: QuestionKind = "choice"
    schema: dict[str, Any] | None = None
    defaults: dict[str, Any] = field(default_factory=dict)
    state_keys: tuple[str, ...] | None = None
    description: str | None = None
    source_path: Path | None = None

    @property
    def choice_names(self) -> tuple[str, ...]:
        return tuple(self.choices.keys())

    @property
    def params(self) -> tuple[str, ...]:
        """Ordered unique template parameter names referenced by this question."""
        found: list[str] = []
        seen: set[str] = set()

        def _scan(obj: Any) -> None:
            if isinstance(obj, str):
                for match in _PARAM_RE.finditer(obj):
                    name = match.group(1)
                    if name not in seen:
                        seen.add(name)
                        found.append(name)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _scan(v)
            elif isinstance(obj, list):
                for item in obj:
                    _scan(item)

        _scan(self.instructions)
        for text in self.choices.values():
            _scan(text)
        if self.schema is not None:
            _scan(self.schema)
        return tuple(found)

    @property
    def required_params(self) -> tuple[str, ...]:
        """Template parameters that have no default value."""
        return tuple(p for p in self.params if p not in self.defaults)

    def render(self, values: Mapping[str, Any] | None = None) -> RenderedQuestion:
        """Substitute {{param}} placeholders and compute a content hash."""
        merged: dict[str, Any] = dict(self.defaults)
        if values:
            for k, v in values.items():
                if v is not None:
                    merged[k] = v

        def _sub(text: str) -> str:
            def _replace(match: re.Match[str]) -> str:
                key = match.group(1)
                if key not in merged or merged[key] is None:
                    raise MissingParameterError(
                        f"Question {self.id!r} requires parameter {key!r}, "
                        f"which was not provided by the input row, battery params, or question defaults."
                    )
                return str(merged[key])

            return _PARAM_RE.sub(_replace, text)

        def _sub_obj(obj: Any) -> Any:
            if isinstance(obj, str):
                return _sub(obj)
            if isinstance(obj, dict):
                return {k: _sub_obj(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sub_obj(item) for item in obj]
            return obj

        rendered_instructions = _sub(self.instructions)
        rendered_choices = {label: _sub(desc) for label, desc in self.choices.items()}
        rendered_schema = _sub_obj(self.schema) if self.schema is not None else None
        if self.kind == "choice":
            sha_payload: dict[str, Any] = {
                "instructions": rendered_instructions,
                "choices": list(rendered_choices.items()),
            }
        elif self.kind == "json":
            sha_payload = {
                "kind": "json",
                "instructions": rendered_instructions,
                "schema": rendered_schema,
            }
        else:
            sha_payload = {
                "kind": self.kind,
                "instructions": rendered_instructions,
            }
        sha = canonical_sha(sha_payload)
        return RenderedQuestion(
            id=self.id,
            instructions=rendered_instructions,
            choices=rendered_choices,
            sha=sha,
            kind=self.kind,
            schema=rendered_schema,
        )


def _split_frontmatter(text: str, source_label: str) -> tuple[dict[str, Any], str, int]:
    """Split optional leading YAML frontmatter (`--- ... ---`) from body text."""
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text, 0

    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        raise QuestionParseError(
            f"{source_label}: opening '---' frontmatter delimiter has no closing '---'"
        )

    raw_meta = "\n".join(lines[1:end_idx])
    meta = load_yaml(raw_meta) if raw_meta.strip() else {}
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise QuestionParseError(f"{source_label}: frontmatter must be a YAML mapping")

    body = "\n".join(lines[end_idx + 1 :])
    return meta, body, end_idx + 1


def parse_question(
    text: str,
    question_id: str,
    source_path: Path | None = None,
) -> Question:
    """Parse a single question text/markdown file into a Question object."""
    source_label = str(source_path) if source_path else question_id
    meta, body, line_offset = _split_frontmatter(text, source_label)
    return _parse_question_body(meta, body, question_id, source_path, source_label, line_offset)


def _compile_field_type(spec: Any, source_label: str, field_name: str) -> dict[str, Any]:
    """Compile a concise `fields:` spec into standard JSON Schema."""
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key not in _FIELD_TYPE_ALIASES:
            raise QuestionParseError(
                f"{source_label}: unknown type {spec!r} for field {field_name!r}; "
                f"expected one of {sorted(_FIELD_TYPE_ALIASES)}"
            )
        return {"type": _FIELD_TYPE_ALIASES[key]}
    if isinstance(spec, list):
        if len(spec) != 1:
            raise QuestionParseError(
                f"{source_label}: array shorthand for field {field_name!r} must have 1 element "
                f"(e.g. [string]), got {spec!r}"
            )
        return {
            "type": "array",
            "items": _compile_field_type(spec[0], source_label, f"{field_name}[]"),
        }
    if isinstance(spec, dict):
        if "fields" in spec:
            sub = _compile_fields_schema(spec["fields"], f"{source_label}.{field_name}")
            if "description" in spec:
                sub["description"] = spec["description"]
            return sub
        out = dict(spec)
        if "type" in out and isinstance(out["type"], str):
            norm = out["type"].strip().lower()
            if norm in _FIELD_TYPE_ALIASES:
                out["type"] = _FIELD_TYPE_ALIASES[norm]
        return out
    raise QuestionParseError(
        f"{source_label}: invalid field spec {spec!r} for field {field_name!r}"
    )


def _compile_fields_schema(raw_fields: Any, source_label: str) -> dict[str, Any]:
    if not isinstance(raw_fields, dict) or not raw_fields:
        raise QuestionParseError(
            f"{source_label}: frontmatter 'fields' must be a non-empty mapping of {{field: type}}"
        )
    properties: dict[str, Any] = {}
    for fname, fspec in raw_fields.items():
        if not isinstance(fname, str) or not fname.strip():
            raise QuestionParseError(f"{source_label}: field names in 'fields' must be non-empty strings")
        properties[fname.strip()] = _compile_field_type(fspec, source_label, fname.strip())
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


def _extract_leading_blockquote(body: str) -> tuple[str | None, str, int]:
    """Extract an optional leading Markdown blockquote (`> ...`) as human-only description.

    Only consumes a blockquote appearing before any instruction text; blockquotes later
    in the instructions are left untouched.
    """
    lines = body.splitlines()
    first_idx: int | None = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break
    if first_idx is None or not lines[first_idx].startswith(">"):
        return None, body, 0

    paras: list[list[str]] = [[]]
    end_idx = first_idx
    for j in range(first_idx, len(lines)):
        line = lines[j]
        if not line.startswith(">"):
            break
        end_idx = j + 1
        content = line[1:]
        if content.startswith(" "):
            content = content[1:]
        content = content.strip()
        if not content:
            if paras[-1]:
                paras.append([])
        else:
            paras[-1].append(content)

    desc = "\n\n".join(" ".join(p) for p in paras if p).strip() or None
    rest = "\n".join(lines[end_idx:])
    return desc, rest, end_idx


def _extract_leading_yaml_fence(body: str, source_label: str) -> tuple[dict[str, Any], str, int]:
    """If a section body starts with a ```yaml / ```yml code fence, parse it as metadata."""
    lines = body.splitlines()
    first_idx: int | None = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break
    if first_idx is None:
        return {}, body, 0

    m = _FENCE_OPEN_RE.match(lines[first_idx].strip())
    if not m or m.group(2).lower() not in ("yaml", "yml"):
        return {}, body, 0

    fence = m.group(1)
    fence_char = fence[0]
    fence_len = len(fence)
    close_idx: int | None = None
    for j in range(first_idx + 1, len(lines)):
        s = lines[j].strip()
        if s and set(s) == {fence_char} and len(s) >= fence_len:
            close_idx = j
            break
    if close_idx is None:
        raise QuestionParseError(
            f"{source_label}: unclosed ```yaml metadata block in question section"
        )

    raw_yaml = "\n".join(lines[first_idx + 1 : close_idx])
    meta = load_yaml(raw_yaml) if raw_yaml.strip() else {}
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise QuestionParseError(f"{source_label}: YAML metadata block must be a mapping")

    rest = "\n".join(lines[close_idx + 1 :])
    return meta, rest, close_idx + 1


def _split_markdown_sections(
    body: str,
    line_offset: int,
) -> list[tuple[str, str | None, str, int]]:
    """Split a Markdown body into (question_id, inline_kind, section_body, start_line) sections on `##` headings.

    Ignores `##` lines inside fenced code blocks and preserves `###` subheadings inside section bodies.
    """
    lines = body.splitlines()
    sections: list[tuple[str, str | None, list[str], int]] = []
    in_fence_char: str | None = None
    in_fence_len = 0

    for idx, line in enumerate(lines, start=1 + line_offset):
        stripped = line.strip()
        if in_fence_char is not None:
            if stripped and set(stripped) == {in_fence_char} and len(stripped) >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
            if sections:
                sections[-1][2].append(line)
            continue

        fence_m = _FENCE_OPEN_RE.match(stripped)
        if fence_m:
            in_fence_char = fence_m.group(1)[0]
            in_fence_len = len(fence_m.group(1))
            if sections:
                sections[-1][2].append(line)
            continue

        head_m = _SECTION_HEADING_RE.match(line)
        if head_m:
            qid = head_m.group(1).strip()
            inline_kind = head_m.group(2)
            sections.append((qid, inline_kind, [], idx))
            continue

        if sections:
            sections[-1][2].append(line)

    return [(qid, kind, "\n".join(sec_lines), start) for qid, kind, sec_lines, start in sections]


def _parse_question_body(
    meta: Mapping[str, Any],
    body: str,
    question_id: str,
    source_path: Path | None,
    source_label: str,
    line_offset: int,
) -> Question:
    allowed_meta = {"type", "schema", "fields", "defaults", "state", "description"}
    unknown_meta = set(meta.keys()) - allowed_meta
    if unknown_meta:
        raise QuestionParseError(
            f"{source_label}: unknown metadata key(s): {', '.join(sorted(unknown_meta))}"
        )

    raw_kind = meta.get("type", "choice")
    if not isinstance(raw_kind, str) or raw_kind.strip().lower() not in _VALID_KINDS:
        raise QuestionParseError(
            f"{source_label}: frontmatter 'type' must be one of {sorted(_VALID_KINDS)}, got {raw_kind!r}"
        )
    kind: QuestionKind = raw_kind.strip().lower()  # type: ignore[assignment]

    has_schema = "schema" in meta and meta["schema"] is not None
    has_fields = "fields" in meta and meta["fields"] is not None
    if (has_schema or has_fields) and kind != "json":
        raise QuestionParseError(
            f"{source_label}: 'schema' / 'fields' metadata is only valid when type is 'json'"
        )
    if has_schema and has_fields:
        raise QuestionParseError(
            f"{source_label}: specify either 'schema' or 'fields', not both"
        )

    schema: dict[str, Any] | None = None
    if has_schema:
        raw_schema = meta["schema"]
        if not isinstance(raw_schema, dict):
            raise QuestionParseError(f"{source_label}: 'schema' must be a JSON Schema mapping")
        schema = dict(raw_schema)
    elif has_fields:
        schema = _compile_fields_schema(meta["fields"], source_label)

    defaults = meta.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise QuestionParseError(f"{source_label}: 'defaults' must be a mapping")

    state_raw = meta.get("state")
    state_keys: tuple[str, ...] | None = None
    if state_raw is not None:
        if isinstance(state_raw, str):
            state_keys = tuple(s.strip() for s in state_raw.split(",") if s.strip())
        elif isinstance(state_raw, list) and all(isinstance(s, str) for s in state_raw):
            state_keys = tuple(state_raw)
        else:
            raise QuestionParseError(
                f"{source_label}: 'state' must be a list of field names"
            )

    description = meta.get("description")
    if description is not None and not isinstance(description, str):
        raise QuestionParseError(f"{source_label}: 'description' must be a string")

    bq_desc, body, bq_lines = _extract_leading_blockquote(body)
    line_offset += bq_lines
    if bq_desc is not None:
        if description is not None:
            raise QuestionParseError(
                f"{source_label}: specify 'description' either in metadata or as a leading '>' "
                f"blockquote, not both"
            )
        description = bq_desc

    if kind in ("text", "json"):
        instructions = body.strip()
        if not instructions:
            raise QuestionParseError(f"{source_label}: question instructions are empty")
        return Question(
            id=question_id,
            instructions=instructions,
            choices={},
            kind=kind,
            schema=schema,
            defaults=dict(defaults),
            state_keys=state_keys,
            description=description,
            source_path=source_path,
        )

    instruction_lines: list[str] = []
    choices: dict[str, list[list[str]]] = {}
    current_label: str | None = None
    pending_blank = False

    for idx, raw_line in enumerate(body.splitlines(), start=1 + line_offset):
        stripped = raw_line.strip()
        choice_match = _CHOICE_RE.match(raw_line)

        if choice_match:
            label = choice_match.group(1) or choice_match.group(2) or choice_match.group(3)
            rest = choice_match.group(4).strip()
            if label in choices:
                raise QuestionParseError(
                    f"{source_label}:{idx}: duplicate choice label {label!r}"
                )
            current_label = label
            choices[label] = [[rest]] if rest else [[]]
            pending_blank = False
            continue

        if current_label is None:
            instruction_lines.append(raw_line)
            continue

        if not stripped:
            pending_blank = True
            continue

        if raw_line[0] in (" ", "\t"):
            paras = choices[current_label]
            if pending_blank and paras[-1]:
                paras.append([stripped])
            else:
                paras[-1].append(stripped)
            pending_blank = False
            continue

        raise QuestionParseError(
            f"{source_label}:{idx}: unexpected unindented line after choices started. "
            f"Indent continuation lines or start a new choice with '- label: ...'"
        )

    instructions = "\n".join(instruction_lines).strip()
    if not instructions:
        raise QuestionParseError(f"{source_label}: question instructions are empty")

    if len(choices) < 2:
        raise QuestionParseError(
            f"{source_label}: a choice question must define at least 2 choices "
            f"(found {len(choices)})"
        )

    rendered_choices: dict[str, str] = {}
    for label, paras in choices.items():
        joined = "\n\n".join(" ".join(p) for p in paras if p).strip()
        if not joined:
            raise QuestionParseError(
                f"{source_label}: choice {label!r} has an empty description"
            )
        rendered_choices[label] = joined

    return Question(
        id=question_id,
        instructions=instructions,
        choices=rendered_choices,
        defaults=dict(defaults),
        state_keys=state_keys,
        description=description,
        source_path=source_path,
    )


def parse_questions(
    text: str,
    default_id: str | None = None,
    source_path: Path | None = None,
    namespace_prefix: str = "",
) -> list[Question]:
    """Parse either a multi-question Markdown file (`## <id>` sections) or a single-question file.

    Multi-question Markdown format:
        Optional file-level YAML frontmatter (`--- ... ---`):
          - defaults: {param: value}   (inherited by all sections)
          - state: [field1, field2]    (inherited by all sections)
          - namespace: true | "prefix" (optional ID prefix; true uses file stem)
          - description: "..."

        Optional intro text / `# Title` before the first `##` is ignored.

        Each `## <question_id>` (or `## <question_id> [text|json|choice]`) starts a question,
        optionally followed by a leading ```yaml metadata block (`type`, `fields`, `schema`,
        `defaults`, `state`, `description`).
    """
    source_label = str(source_path) if source_path else (default_id or "<markdown>")
    meta, body, line_offset = _split_frontmatter(text, source_label)

    sections = _split_markdown_sections(body, line_offset)
    if not sections:
        if default_id is None:
            if source_path is not None:
                default_id = source_path.stem
            else:
                raise QuestionParseError(
                    f"{source_label}: no '## <question_id>' sections found and no default_id provided"
                )
        return [_parse_question_body(meta, body, default_id, source_path, source_label, line_offset)]

    # Multi-question Markdown bank
    allowed_file_meta = {"defaults", "state", "namespace", "description"}
    unknown_file = set(meta.keys()) - allowed_file_meta
    if unknown_file:
        raise QuestionParseError(
            f"{source_label}: unknown file-level frontmatter key(s) in multi-question file: "
            f"{', '.join(sorted(unknown_file))}"
        )

    file_defaults = meta.get("defaults") or {}
    if not isinstance(file_defaults, dict):
        raise QuestionParseError(f"{source_label}: frontmatter 'defaults' must be a mapping")
    file_state = meta.get("state")

    ns_raw = meta.get("namespace")
    ns_parts: list[str] = [p for p in namespace_prefix.strip("/").split("/") if p]
    if ns_raw is True:
        stem = source_path.stem if source_path is not None else (default_id or "")
        if stem:
            ns_parts.append(stem)
    elif isinstance(ns_raw, str):
        cleaned = ns_raw.strip("/")
        if cleaned:
            ns_parts.append(cleaned)
    elif ns_raw not in (None, False):
        raise QuestionParseError(
            f"{source_label}: frontmatter 'namespace' must be a string or boolean, got {ns_raw!r}"
        )
    prefix = "/".join(ns_parts)

    questions: list[Question] = []
    seen_ids: set[str] = set()

    for raw_qid, inline_kind, sec_body, start_line in sections:
        full_id = f"{prefix}/{raw_qid}" if prefix else raw_qid
        sec_label = f"{source_label}:{start_line} ({full_id})"
        if full_id in seen_ids:
            raise QuestionParseError(f"{sec_label}: duplicate question ID {full_id!r} in file")
        seen_ids.add(full_id)

        sec_meta, remaining_body, fence_lines = _extract_leading_yaml_fence(sec_body, sec_label)
        if not sec_meta:
            bq_first, after_bq, bq_lines = _extract_leading_blockquote(sec_body)
            if bq_first is not None:
                sec_meta, remaining_body, more_fence = _extract_leading_yaml_fence(after_bq, sec_label)
                if "description" in sec_meta and sec_meta["description"] is not None:
                    raise QuestionParseError(
                        f"{sec_label}: specify 'description' either in metadata or as a leading '>' "
                        f"blockquote, not both"
                    )
                sec_meta = {**sec_meta, "description": bq_first}
                fence_lines = bq_lines + more_fence
        if inline_kind is not None:
            if "type" in sec_meta and str(sec_meta["type"]).strip().lower() != inline_kind:
                raise QuestionParseError(
                    f"{sec_label}: heading type [{inline_kind}] conflicts with YAML block type {sec_meta['type']!r}"
                )
            sec_meta = {**sec_meta, "type": inline_kind}

        merged_meta: dict[str, Any] = dict(sec_meta)
        q_defaults = sec_meta.get("defaults") or {}
        if not isinstance(q_defaults, dict):
            raise QuestionParseError(f"{sec_label}: 'defaults' must be a mapping")
        if file_defaults or q_defaults:
            merged_meta["defaults"] = {**file_defaults, **q_defaults}
        if "state" not in merged_meta and file_state is not None:
            merged_meta["state"] = file_state

        q = _parse_question_body(
            meta=merged_meta,
            body=remaining_body,
            question_id=full_id,
            source_path=source_path,
            source_label=sec_label,
            line_offset=start_line + fence_lines,
        )
        questions.append(q)

    return questions


class QuestionIndex(Mapping[str, Question]):
    """In-memory index of Question definitions loaded from a directory, Markdown file, or dict."""

    def __init__(self, questions: Mapping[str, Question] | None = None) -> None:
        self._questions: dict[str, Question] = dict(questions) if questions else {}

    @classmethod
    def from_file(cls, path: str | Path, default_id: str | None = None) -> QuestionIndex:
        """Load one or many questions from a single file (e.g. a multi-question Markdown file)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Question file does not exist: {p}")
        if not p.is_file():
            raise IsADirectoryError(f"Expected a question file, got directory: {p}")
        qs = parse_questions(p.read_text(encoding="utf-8"), default_id=default_id or p.stem, source_path=p)
        return cls({q.id: q for q in qs})

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        extensions: tuple[str, ...] = _DEFAULT_EXTENSIONS,
    ) -> QuestionIndex:
        """Load questions from either a directory or a single question/Markdown file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Questions path does not exist: {p}")
        if p.is_file():
            return cls.from_file(p)
        return cls.from_dir(p, extensions=extensions)

    @classmethod
    def from_dir(
        cls,
        directory: str | Path,
        extensions: tuple[str, ...] = _DEFAULT_EXTENSIONS,
    ) -> QuestionIndex:
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Questions directory does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Questions path is not a directory: {root}")

        ext_set = {e.lower() for e in extensions}
        loaded: dict[str, Question] = {}

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if path.name.lower() == "readme.md":
                continue
            if path.suffix.lower() not in ext_set:
                continue

            default_qid = rel.with_suffix("").as_posix()
            parent_ns = rel.parent.as_posix() if rel.parent != Path(".") else ""
            text = path.read_text(encoding="utf-8")

            if path.suffix.lower() == ".md":
                qs = parse_questions(
                    text,
                    default_id=default_qid,
                    source_path=path,
                    namespace_prefix=parent_ns,
                )
            else:
                qs = [parse_question(text, default_qid, source_path=path)]

            for q in qs:
                if q.id in loaded:
                    raise QuestionParseError(
                        f"Duplicate question ID {q.id!r} from {loaded[q.id].source_path} and {path}. "
                        f"Set 'namespace:' in frontmatter or rename one."
                    )
                loaded[q.id] = q

        return cls(loaded)

    def register(self, question: Question) -> None:
        self._questions[question.id] = question

    def __getitem__(self, key: str) -> Question:
        return self._questions[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._questions)

    def __len__(self) -> int:
        return len(self._questions)

    def __repr__(self) -> str:
        return f"QuestionIndex({sorted(self._questions.keys())!r})"
