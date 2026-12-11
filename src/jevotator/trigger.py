"""Branch trigger expressions for conditional batteries and pure-YAML JSON field matchers.

Supported choice trigger forms:
  - "a1"                  -> argmax choice is a1 (or battery default trigger)
  - "a1 | a2"             -> argmax choice is a1 or a2 (or summed prob under threshold)
  - "!no_assertion"       -> argmax choice is NOT no_assertion (or 1 - p under threshold)
  - "!(a1 | a2)"          -> argmax choice is neither a1 nor a2
  - "a1 (>= 0.25)"        -> p(a1) >= 0.25
  - "a1 | a2 (> 0.3)"     -> p(a1) + p(a2) > 0.3
  - "!none (>= 0.2)"      -> 1 - p(none) >= 0.2
  - "*" or "always"       -> always fires

Supported JSON `FieldMatcher` forms (used in `case:` on `type: json` questions):
  - exact scalar:         true, false, null, 3, 0.7, "factual"
  - union:                "factual | normative" or YAML list [factual, normative]
  - negation:             "!none", "!null", "!(factual | normative)"
  - numeric comparison:   ">= 0.7", "> 3", "<= 2", "< -5"
  - emptiness / length:   "nonempty", "empty", "len > 0", "len >= 2", "len == 0"
  - containment:          "contains metaphor", "!contains spam", "not contains spam"
  - wildcard:             "*" or "always"
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .errors import TriggerParseError

_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_COMP_RE = re.compile(r"^(>=|>|<=|<)\s*([0-9]*\.?[0-9]+)$")
_TRAILING_COMP_RE = re.compile(r"^(.*?)\s*\(\s*(>=|>|<=|<)\s*([0-9]*\.?[0-9]+)\s*\)\s*$")

_SIGNED_COMP_RE = re.compile(r"^(>=|>|<=|<)\s*(-?(?:[0-9]+\.?[0-9]*|\.[0-9]+))$")
_EQ_COMP_RE = re.compile(r"^(==|!=)\s*(.+)$")
_OP_PREFIX_RE = re.compile(r"^(?:>=|>|<=|<|==|!=|=)")
_LEN_COMP_RE = re.compile(r"^len\s*(==|!=|>=|>|<=|<)\s*([0-9]+)$")
_LEN_LIKE_RE = re.compile(r"^len(?:\s*[=<>!]|\s+\S)")
_CONTAINS_RE = re.compile(r"^(?:(!|not\s+))?contains\s+(.+)$")
_CONTAINS_LIKE_RE = re.compile(r"^(?:!|not\s+)?contains(?:\s|$)")
_INT_RE = re.compile(r"^-?[0-9]+$")
_FLOAT_RE = re.compile(r"^-?[0-9]+\.[0-9]+$")
_FIELD_SEG_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")

_MISSING: Any = object()


# ---------------------------------------------------------------------------
# Choice triggers
# ---------------------------------------------------------------------------


def _parse_comparator(text: str) -> tuple[str, float]:
    m = _COMP_RE.match(text.strip())
    if not m:
        raise TriggerParseError(
            f"Invalid threshold comparator {text!r}; expected e.g. '>= 0.25' or '> 0.5'"
        )
    op = m.group(1)
    val = float(m.group(2))
    if not (0.0 <= val <= 1.0):
        raise TriggerParseError(f"Probability threshold must be between 0 and 1, got {val}")
    return op, val


def _compare(p: float, op: str, threshold: float) -> bool:
    if op == ">=":
        return p >= threshold
    if op == ">":
        return p > threshold
    if op == "<=":
        return p <= threshold
    if op == "<":
        return p < threshold
    raise TriggerParseError(f"Unknown comparator operator {op!r}")


@dataclass(frozen=True)
class Trigger:
    """Compiled branch trigger condition for choice questions (or '*' wildcard)."""

    raw: str
    always: bool = False
    negated: bool = False
    labels: tuple[str, ...] = ()
    op: str | None = None
    threshold: float | None = None

    @property
    def uses_probability(self) -> bool:
        return self.op is not None

    @property
    def referenced_labels(self) -> frozenset[str]:
        return frozenset(self.labels)

    def matches(
        self,
        choice: str | None,
        probabilities: Mapping[str, float] | None = None,
    ) -> bool:
        """Evaluate whether this trigger fires given a parent question's answer."""
        if self.always:
            return True

        if self.op is not None and self.threshold is not None:
            if probabilities is not None:
                p_in = sum(float(probabilities.get(lab, 0.0)) for lab in self.labels)
            else:
                p_in = 1.0 if (choice in self.labels) else 0.0
            p = max(0.0, min(1.0, (1.0 - p_in) if self.negated else p_in))
            return _compare(p, self.op, self.threshold)

        if choice is None:
            return False
        in_set = choice in self.labels
        return (not in_set) if self.negated else in_set


def parse_default_trigger(default: str) -> tuple[str | None, float | None]:
    """Validate and parse a battery-level default trigger ('argmax' or comparator like '>= 0.25')."""
    text = default.strip()
    if text.lower() == "argmax":
        return None, None
    return _parse_comparator(text)


def parse_trigger(expr: str | bool, default: str = "argmax") -> Trigger:
    """Parse a choice branch key expression into a Trigger."""
    if isinstance(expr, bool):
        raw = "true" if expr else "false"
    elif isinstance(expr, str):
        raw = expr.strip()
    else:
        raise TriggerParseError(f"Trigger expression must be a string, got {type(expr).__name__}")

    if not raw:
        raise TriggerParseError("Trigger expression cannot be empty")

    if raw in ("*", "always"):
        return Trigger(raw=raw, always=True)

    op: str | None = None
    threshold: float | None = None
    body = raw

    m = _TRAILING_COMP_RE.match(raw)
    if m:
        body = m.group(1).strip()
        op = m.group(2)
        threshold = float(m.group(3))
        if not (0.0 <= threshold <= 1.0):
            raise TriggerParseError(
                f"Probability threshold in {raw!r} must be between 0 and 1, got {threshold}"
            )
    else:
        op, threshold = parse_default_trigger(default)

    negated = False
    if body.startswith("!"):
        negated = True
        body = body[1:].strip()
        if body.startswith("(") and body.endswith(")"):
            body = body[1:-1].strip()
    elif body.startswith("(") and body.endswith(")"):
        body = body[1:-1].strip()

    if not body:
        raise TriggerParseError(f"Trigger expression {raw!r} has no choice label")

    parts = [p.strip() for p in body.split("|")]
    labels: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if not _LABEL_RE.match(part):
            raise TriggerParseError(
                f"Invalid choice label {part!r} in trigger expression {raw!r}"
            )
        if part not in seen:
            seen.add(part)
            labels.append(part)

    return Trigger(
        raw=raw,
        always=False,
        negated=negated,
        labels=tuple(labels),
        op=op,
        threshold=threshold,
    )


# ---------------------------------------------------------------------------
# Pure-YAML JSON field paths & single-field matchers (`case:`)
# ---------------------------------------------------------------------------


def parse_field_path(path: str) -> tuple[str | int, ...]:
    """Parse a JSON field path (`kind`, `meta.verified`, `items[0].kind`, `$`, `$[0]`)."""
    if not isinstance(path, str) or not path.strip():
        raise TriggerParseError(f"Field path must be a non-empty string, got {path!r}")
    s = path.strip()
    if s == "$":
        return ()

    segments: list[str | int] = []
    pos = 0
    if s.startswith("$"):
        pos = 1
        if pos < len(s) and s[pos] == ".":
            pos += 1
            if pos >= len(s):
                raise TriggerParseError(f"Invalid field path {path!r}")

    while pos < len(s):
        if s[pos] == "[":
            end = s.find("]", pos + 1)
            if end == -1:
                raise TriggerParseError(f"Unclosed '[' in field path {path!r}")
            idx_str = s[pos + 1 : end].strip()
            if not _INT_RE.match(idx_str):
                raise TriggerParseError(f"Array index in field path {path!r} must be an integer")
            segments.append(int(idx_str))
            pos = end + 1
            if pos < len(s):
                if s[pos] == ".":
                    pos += 1
                    if pos >= len(s):
                        raise TriggerParseError(f"Trailing '.' in field path {path!r}")
                elif s[pos] != "[":
                    raise TriggerParseError(f"Invalid syntax in field path {path!r}")
        else:
            # Consume up to next '.' or '['
            end = pos
            while end < len(s) and s[end] not in (".", "["):
                end += 1
            seg = s[pos:end]
            if not _FIELD_SEG_RE.match(seg):
                raise TriggerParseError(f"Invalid field segment {seg!r} in field path {path!r}")
            segments.append(seg)
            pos = end
            if pos < len(s) and s[pos] == ".":
                pos += 1
                if pos >= len(s):
                    raise TriggerParseError(f"Trailing '.' in field path {path!r}")

    return tuple(segments)


def format_field_path(segments: tuple[str | int, ...]) -> str:
    if not segments:
        return "$"
    parts: list[str] = []
    for i, seg in enumerate(segments):
        if isinstance(seg, int):
            parts.append(f"$[{seg}]" if i == 0 else f"[{seg}]")
        else:
            parts.append(seg if i == 0 else f".{seg}")
    return "".join(parts)


def resolve_field_path(data: Any, segments: tuple[str | int, ...]) -> Any:
    """Resolve a parsed field path against decoded JSON data.

    Missing optional keys on a dict resolve to `None`; traversing through a non-dict or
    an out-of-bounds list index returns `_MISSING`.
    """
    cur = data
    for seg in segments:
        if isinstance(seg, str):
            if isinstance(cur, Mapping):
                if seg in cur:
                    cur = cur[seg]
                else:
                    return None
            else:
                return _MISSING
        else:
            if isinstance(cur, list) and -len(cur) <= seg < len(cur):
                cur = cur[seg]
            else:
                return _MISSING
    return cur


def _is_json_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_json_number(a) and _is_json_number(b):
        return float(a) == float(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _compare_op(lhs: float, op: str, rhs: float) -> bool:
    if op == "==":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == ">=":
        return lhs >= rhs
    if op == ">":
        return lhs > rhs
    if op == "<=":
        return lhs <= rhs
    if op == "<":
        return lhs < rhs
    return False


def _unquote(text: str) -> tuple[bool, str]:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return True, text[1:-1]
    return False, text


def _parse_scalar_token(token: str) -> Any:
    s = token.strip()
    quoted, inner = _unquote(s)
    if quoted:
        return inner
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


@dataclass(frozen=True)
class FieldMatcher:
    """Single-field matcher for pure-YAML JSON branching (`case:`)."""

    raw: str
    kind: str  # always | values | compare | len | empty | nonempty | contains
    values: tuple[Any, ...] = ()
    negated: bool = False
    op: str | None = None
    number: float | int | None = None
    from_list: bool = False

    def matches(self, value: Any) -> bool:
        """Evaluate whether this matcher matches a resolved JSON field value."""
        if self.kind == "always":
            return True
        if value is _MISSING:
            return False

        if self.kind == "values":
            in_set = any(_json_equal(value, v) for v in self.values)
            return (not in_set) if self.negated else in_set

        if self.kind == "compare":
            if not _is_json_number(value) or self.op is None or self.number is None:
                return False
            return _compare_op(float(value), self.op, float(self.number))

        if self.kind == "empty":
            if value is None:
                return True
            if isinstance(value, str):
                return len(value.strip()) == 0
            return isinstance(value, (list, Mapping)) and len(value) == 0

        if self.kind == "nonempty":
            if value is None:
                return False
            if isinstance(value, str):
                return len(value.strip()) > 0
            return isinstance(value, (list, Mapping)) and len(value) > 0

        if self.kind == "len":
            if not isinstance(value, (list, str, Mapping)) or self.op is None or self.number is None:
                return False
            return _compare_op(float(len(value)), self.op, float(self.number))

        if self.kind == "contains":
            if isinstance(value, list):
                found = any(_json_equal(target, elem) for target in self.values for elem in value)
            elif isinstance(value, str):
                found = any(isinstance(target, str) and (target in value) for target in self.values)
            elif isinstance(value, Mapping):
                found = any(isinstance(target, str) and (target in value) for target in self.values)
            elif value is None:
                found = False
            else:
                return False
            return (not found) if self.negated else found

        return False


def _reject_operator_in_union(part: str, raw: str) -> None:
    if _unquote(part)[0]:
        return
    if (
        _OP_PREFIX_RE.match(part)
        or _LEN_COMP_RE.match(part)
        or _LEN_LIKE_RE.match(part)
        or _CONTAINS_LIKE_RE.match(part)
        or part.startswith("!")
        or part in ("empty", "nonempty")
    ):
        raise TriggerParseError(
            f"Union matcher {raw!r} only combines scalar values (found {part!r}); "
            f"use separate 'case:' branches for comparators, length, or contains checks"
        )


def _parse_contains_targets(arg: str, raw: str) -> tuple[Any, ...]:
    arg_s = arg.strip()
    if not arg_s:
        raise TriggerParseError(f"Containment matcher {raw!r} is missing a value")
    quoted, inner = _unquote(arg_s)
    if quoted:
        return (inner,)
    if "|" in arg_s:
        parts = [p.strip() for p in arg_s.split("|")]
        if any(not p for p in parts):
            raise TriggerParseError(f"Empty alternative in containment matcher {raw!r}")
        for p in parts:
            _reject_operator_in_union(p, raw)
        return tuple(_parse_scalar_token(p) for p in parts)
    return (_parse_scalar_token(arg_s),)


def parse_field_matcher(raw: Any) -> FieldMatcher:
    """Parse a YAML scalar, list, or matcher string into a compiled FieldMatcher."""
    if raw is None:
        return FieldMatcher(raw="null", kind="values", values=(None,))
    if isinstance(raw, bool):
        return FieldMatcher(raw="true" if raw else "false", kind="values", values=(raw,))
    if isinstance(raw, (int, float)):
        return FieldMatcher(raw=str(raw), kind="values", values=(raw,))
    if isinstance(raw, list):
        if not raw:
            raise TriggerParseError("Matcher list cannot be empty (use 'empty' to match empty arrays)")
        vals: list[Any] = []
        for elem in raw:
            if elem is not None and not isinstance(elem, (bool, int, float, str)):
                raise TriggerParseError(
                    f"Matcher list elements must be scalars, got {type(elem).__name__}"
                )
            vals.append(elem)
        return FieldMatcher(raw=repr(raw), kind="values", values=tuple(vals), from_list=True)

    if not isinstance(raw, str):
        raise TriggerParseError(
            f"Field matcher must be a scalar, list, or matcher string, got {type(raw).__name__}"
        )

    s = raw.strip()
    if not s:
        return FieldMatcher(raw=raw, kind="values", values=("",))

    # Explicit inner quotes act as a literal string escape hatch (e.g. '"empty"', '"== 3"').
    quoted, inner = _unquote(s)
    if quoted:
        return FieldMatcher(raw=s, kind="values", values=(inner,))

    if s in ("*", "always"):
        return FieldMatcher(raw=s, kind="always")
    if s == "nonempty":
        return FieldMatcher(raw=s, kind="nonempty")
    if s == "empty":
        return FieldMatcher(raw=s, kind="empty")

    m_len = _LEN_COMP_RE.match(s)
    if m_len:
        return FieldMatcher(raw=s, kind="len", op=m_len.group(1), number=int(m_len.group(2)))
    if _LEN_LIKE_RE.match(s):
        raise TriggerParseError(
            f"Invalid length matcher {raw!r}; expected e.g. 'len > 0' or 'len >= 2'"
        )

    m_eq = _EQ_COMP_RE.match(s)
    if m_eq:
        op, rhs = m_eq.group(1), m_eq.group(2).strip()
        if not rhs:
            raise TriggerParseError(f"Matcher {raw!r} is missing a value after {op!r}")
        if not _unquote(rhs)[0] and ("|" in rhs or _OP_PREFIX_RE.match(rhs)):
            raise TriggerParseError(
                f"Invalid value {rhs!r} in matcher {raw!r}; expected a single scalar value"
            )
        return FieldMatcher(
            raw=s,
            kind="values",
            values=(_parse_scalar_token(rhs),),
            negated=(op == "!="),
        )

    m_comp = _SIGNED_COMP_RE.match(s)
    if m_comp:
        num_str = m_comp.group(2)
        num: int | float = int(num_str) if _INT_RE.match(num_str) else float(num_str)
        return FieldMatcher(raw=s, kind="compare", op=m_comp.group(1), number=num)

    m_cont = _CONTAINS_RE.match(s)
    if m_cont:
        neg = m_cont.group(1) is not None
        targets = _parse_contains_targets(m_cont.group(2), raw)
        return FieldMatcher(raw=s, kind="contains", values=targets, negated=neg)
    if s in ("!contains", "not contains"):
        raise TriggerParseError(f"Containment matcher {raw!r} is missing a value")

    if _OP_PREFIX_RE.match(s):
        if "|" in s:
            raise TriggerParseError(
                f"Union matcher {raw!r} only combines scalar values; "
                f"use separate 'case:' branches for numeric comparators"
            )
        raise TriggerParseError(
            f"Invalid comparator matcher {raw!r}; expected e.g. '>= 0.7', '< 3', '== 3', or '!= 3'"
        )

    negated = False
    body = s
    if body.startswith("!"):
        negated = True
        body = body[1:].strip()
        if not body:
            raise TriggerParseError(f"Negated matcher {raw!r} has no value")
        if body.startswith("(") and body.endswith(")"):
            body = body[1:-1].strip()
            if not body:
                raise TriggerParseError(f"Negated matcher {raw!r} has no value")
        if body == "empty":
            return FieldMatcher(raw=s, kind="nonempty")
        if body == "nonempty":
            return FieldMatcher(raw=s, kind="empty")
        m_inner_cont = _CONTAINS_RE.match(body)
        if m_inner_cont:
            if m_inner_cont.group(1) is not None:
                raise TriggerParseError(f"Double negation in matcher {raw!r} is not supported")
            targets = _parse_contains_targets(m_inner_cont.group(2), raw)
            return FieldMatcher(raw=s, kind="contains", values=targets, negated=True)
        if _LEN_COMP_RE.match(body) or _LEN_LIKE_RE.match(body):
            raise TriggerParseError(
                f"Cannot negate length matcher {raw!r}; use the inverse comparator instead (e.g. 'len < 5')"
            )
        if _SIGNED_COMP_RE.match(body) or _OP_PREFIX_RE.match(body):
            raise TriggerParseError(
                f"Cannot negate comparator matcher {raw!r}; use the inverse comparator instead (e.g. '< 0.7')"
            )
        if body.startswith("!"):
            raise TriggerParseError(f"Double negation in matcher {raw!r} is not supported")

    if "|" in body:
        parts = [p.strip() for p in body.split("|")]
        if any(not p for p in parts):
            raise TriggerParseError(f"Empty alternative in union matcher {raw!r}")
        for p in parts:
            _reject_operator_in_union(p, raw)
        vals = [_parse_scalar_token(p) for p in parts]
        return FieldMatcher(raw=s, kind="values", values=tuple(vals), negated=negated)

    if negated:
        return FieldMatcher(
            raw=s,
            kind="values",
            values=(_parse_scalar_token(body),),
            negated=True,
        )

    return FieldMatcher(raw=s, kind="values", values=(s,))


# ---------------------------------------------------------------------------
# Schema-aware static validation for JSON field matchers
# ---------------------------------------------------------------------------


def unwrap_nullable_schema(
    schema: Mapping[str, Any],
) -> tuple[Mapping[str, Any] | None, set[str] | None, bool]:
    """Extract effective non-null subschema, allowed JSON types, and nullability."""
    if "$ref" in schema or "allOf" in schema:
        return None, None, True

    for comb in ("anyOf", "oneOf"):
        branches = schema.get(comb)
        if isinstance(branches, list) and branches:
            non_null: list[Mapping[str, Any]] = []
            nullable = False
            for br in branches:
                if not isinstance(br, Mapping):
                    return None, None, True
                if br.get("type") == "null":
                    nullable = True
                else:
                    non_null.append(br)
            if len(non_null) == 1:
                eff, types, inner_null = unwrap_nullable_schema(non_null[0])
                is_null = nullable or inner_null
                if types is not None and is_null:
                    types = set(types) | {"null"}
                return eff, types, is_null
            if non_null:
                union_types: set[str] = {"null"} if nullable else set()
                for br in non_null:
                    _, bt, _ = unwrap_nullable_schema(br)
                    if bt is None:
                        return None, None, nullable
                    union_types.update(bt)
                return None, union_types, nullable
            return None, {"null"}, True

    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        types_set: set[str] | None = {raw_type}
        nullable = raw_type == "null"
    elif isinstance(raw_type, list) and all(isinstance(t, str) for t in raw_type):
        types_set = set(raw_type)
        nullable = "null" in types_set
    elif "properties" in schema:
        types_set = {"object"}
        nullable = False
    elif "items" in schema:
        types_set = {"array"}
        nullable = False
    else:
        types_set = None
        nullable = True

    return schema, types_set, nullable


def _resolve_field_schema(
    root_schema: Mapping[str, Any],
    segments: tuple[str | int, ...],
) -> tuple[Mapping[str, Any] | None, str | None]:
    cur: Mapping[str, Any] | None = root_schema
    traversed: list[str | int] = []

    for seg in segments:
        if cur is None:
            return None, None
        eff, allowed_types, _ = unwrap_nullable_schema(cur)
        if isinstance(seg, str):
            if allowed_types is not None and "object" not in allowed_types:
                loc = format_field_path(tuple(traversed)) if traversed else "root"
                non_null = sorted(allowed_types - {"null"}) or sorted(allowed_types)
                return None, f"cannot access field {seg!r} on {loc} (schema type: {non_null})"
            if eff is None:
                return None, None
            props = eff.get("properties")
            if isinstance(props, Mapping):
                if seg in props and isinstance(props[seg], Mapping):
                    cur = props[seg]
                elif seg in props:
                    cur = None
                else:
                    addl = eff.get("additionalProperties")
                    if addl is True:
                        return None, None
                    if isinstance(addl, Mapping):
                        cur = addl
                    else:
                        return None, f"unknown field {seg!r}; valid fields are {list(props.keys())}"
            else:
                return None, None
        else:
            if allowed_types is not None and "array" not in allowed_types:
                loc = format_field_path(tuple(traversed)) if traversed else "root"
                non_null = sorted(allowed_types - {"null"}) or sorted(allowed_types)
                return None, f"cannot index [{seg}] on {loc} (schema type: {non_null})"
            if eff is None:
                return None, None
            items = eff.get("items")
            cur = items if isinstance(items, Mapping) else None
        traversed.append(seg)

    return cur, None


def _literal_json_type(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, Mapping):
        return "object"
    return type(val).__name__


def _type_compatible(lit_type: str, allowed_types: set[str]) -> bool:
    if lit_type in allowed_types:
        return True
    if lit_type in ("integer", "number") and (allowed_types & {"integer", "number"}):
        return True
    return False


def validate_field_matcher(
    field_path: str,
    segments: tuple[str | int, ...],
    matcher: FieldMatcher,
    schema: Mapping[str, Any] | None,
    *,
    question_id: str,
) -> list[str]:
    """Validate one `(field_path, FieldMatcher)` condition against an optional JSON Schema."""
    if schema is None:
        return []

    errors: list[str] = []
    prefix = f"Case condition {field_path}: {matcher.raw!r} on json question {question_id!r}"

    fschema, err = _resolve_field_schema(schema, segments)
    if err is not None:
        return [f"{prefix}: {err}."]
    if fschema is None or matcher.kind == "always":
        return []

    eff, allowed_types, _ = unwrap_nullable_schema(fschema)
    non_null = (
        sorted(allowed_types - {"null"}) or sorted(allowed_types)
        if allowed_types is not None
        else None
    )

    if matcher.kind == "values":
        if (
            allowed_types is not None
            and (allowed_types - {"null"}) == {"array"}
            and any(v is not None for v in matcher.values)
        ):
            errors.append(
                f"{prefix} matches scalar value(s) against array field {field_path!r}; "
                f"use 'nonempty', 'empty', 'len > 0', or 'contains ...'."
            )
            return errors
        for val in matcher.values:
            if val is None:
                continue
            lit_type = _literal_json_type(val)
            if allowed_types is not None and not _type_compatible(lit_type, allowed_types):
                errors.append(
                    f"{prefix} compares {field_path!r} (type {non_null}) against {val!r} ({lit_type})."
                )
                continue
            if eff is not None and isinstance(eff.get("enum"), list):
                enum_vals = eff["enum"]
                if not any(_json_equal(val, ev) for ev in enum_vals):
                    errors.append(
                        f"{prefix} references unknown enum value {val!r} for {field_path!r}; "
                        f"allowed values are {enum_vals}."
                    )

    elif matcher.kind == "compare":
        if allowed_types is not None and not (allowed_types & {"integer", "number"}):
            errors.append(
                f"{prefix} uses numeric comparison on {field_path!r} of non-numeric type {non_null}."
            )

    elif matcher.kind in ("empty", "nonempty", "len"):
        if allowed_types is not None and not (allowed_types & {"array", "string", "object"}):
            errors.append(
                f"{prefix} uses {matcher.kind!r} on {field_path!r} of type {non_null} "
                f"(expected array, string, or object)."
            )

    elif matcher.kind == "contains":
        if allowed_types is not None and not (allowed_types & {"array", "string", "object"}):
            errors.append(
                f"{prefix} uses 'contains' on {field_path!r} of type {non_null} "
                f"(expected array, string, or object)."
            )
        elif (
            eff is not None
            and allowed_types is not None
            and (allowed_types - {"null"}) == {"array"}
            and isinstance(eff.get("items"), Mapping)
        ):
            item_eff, item_types, _ = unwrap_nullable_schema(eff["items"])
            for val in matcher.values:
                if val is None:
                    continue
                lit_type = _literal_json_type(val)
                if item_types is not None and not _type_compatible(lit_type, item_types):
                    item_non_null = sorted(item_types - {"null"}) or sorted(item_types)
                    errors.append(
                        f"{prefix} checks 'contains' with {val!r} ({lit_type}) against "
                        f"{field_path}[] of type {item_non_null}."
                    )
                elif item_eff is not None and isinstance(item_eff.get("enum"), list):
                    enum_vals = item_eff["enum"]
                    if not any(_json_equal(val, ev) for ev in enum_vals):
                        errors.append(
                            f"{prefix} checks 'contains' with unknown enum value {val!r} for "
                            f"{field_path}[]; allowed values are {enum_vals}."
                        )

    return errors
