"""Branch trigger expressions for conditional batteries.

Supported trigger forms:
  - "a1"                  -> argmax choice is a1 (or battery default trigger)
  - "a1 | a2"             -> argmax choice is a1 or a2 (or summed prob under threshold)
  - "!no_assertion"       -> argmax choice is NOT no_assertion (or 1 - p under threshold)
  - "!(a1 | a2)"          -> argmax choice is neither a1 nor a2
  - "a1 (>= 0.25)"        -> p(a1) >= 0.25
  - "a1 | a2 (> 0.3)"     -> p(a1) + p(a2) > 0.3
  - "!none (>= 0.2)"      -> 1 - p(none) >= 0.2
  - "*" or "always"       -> always fires
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from .errors import TriggerParseError

_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_COMP_RE = re.compile(r"^(>=|>|<=|<)\s*([0-9]*\.?[0-9]+)$")
_TRAILING_COMP_RE = re.compile(r"^(.*?)\s*\(\s*(>=|>|<=|<)\s*([0-9]*\.?[0-9]+)\s*\)\s*$")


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
    """Compiled branch trigger condition."""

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
    """Parse a branch key expression into a Trigger."""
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
