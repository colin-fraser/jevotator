"""Mock annotator backend for local testing, dry runs, and as a custom-backend reference."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from typing import Any

from ..question import RenderedQuestion, canonical_sha
from . import Answer, Backend, DecideResult

ResolverFn = Callable[[Mapping[str, Any], str, RenderedQuestion], Answer | str | Mapping[str, float]]


class MockBackend(Backend):
    """Deterministic local backend that requires no API calls.

    Useful for validating batteries end-to-end, unit tests, and demonstrating the Backend API.
    """

    name = "mock"

    def __init__(
        self,
        model: str = "mock-v1",
        default: str = "first",
        answers: Mapping[str, str | Mapping[str, float]] | None = None,
        resolver: ResolverFn | None = None,
        supports_probabilities: bool = True,
        usd_per_call: float = 0.0,
    ) -> None:
        if default not in ("first", "hash", "uniform"):
            raise ValueError(f"MockBackend default must be 'first', 'hash', or 'uniform'; got {default!r}")
        self.model = model
        self.default = default
        self.answers = dict(answers) if answers else {}
        self.resolver = resolver
        self._supports_probabilities = supports_probabilities
        self._usd_per_call = float(usd_per_call)
        self.calls: list[tuple[dict[str, Any], list[str]]] = []

    @property
    def cache_identity(self) -> str:
        return f"mock:{self.model}"

    @property
    def supports_probabilities(self) -> bool:
        return self._supports_probabilities

    @property
    def supported_question_types(self) -> frozenset[str]:
        return frozenset({"choice", "text", "json"})

    @property
    def default_usd_per_call(self) -> float:
        return self._usd_per_call

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        self.calls.append((dict(state), list(questions.keys())))
        out: dict[str, Answer] = {}
        state_sha = canonical_sha(dict(state))

        for alias, rq in questions.items():
            if self.resolver is not None:
                res = self.resolver(state, alias, rq)
                out[alias] = self._coerce(res, rq)
                continue

            if alias in self.answers:
                out[alias] = self._coerce(self.answers[alias], rq)
                continue
            if rq.id in self.answers:
                out[alias] = self._coerce(self.answers[rq.id], rq)
                continue

            if rq.kind == "text":
                out[alias] = Answer(text=f"mock:{alias}")
                continue
            if rq.kind == "json":
                out[alias] = Answer(data=_mock_json_for_schema(rq.schema, alias))
                continue

            labels = list(rq.choices.keys())
            if self.default == "first":
                out[alias] = self._from_choice(labels[0], labels)
            elif self.default == "uniform":
                p = 1.0 / len(labels)
                probs = {lab: p for lab in labels} if self._supports_probabilities else None
                out[alias] = Answer(choice=labels[0], probabilities=probs, confidence=p)
            else:  # "hash"
                digest = hashlib.sha256(f"{state_sha}:{rq.sha}:{alias}".encode()).digest()
                picked = labels[digest[0] % len(labels)]
                out[alias] = self._from_choice(picked, labels)

        return DecideResult(
            answers=out,
            cost_usd=self._usd_per_call,
            usage={"cost": self._usd_per_call, "mock": True},
        )

    def _from_choice(self, choice: str, labels: list[str]) -> Answer:
        if not self._supports_probabilities:
            return Answer(choice=choice, probabilities=None, confidence=None)
        if len(labels) == 1:
            return Answer(choice=choice, probabilities={choice: 1.0}, confidence=1.0)
        main_p = 0.85
        rem_p = (1.0 - main_p) / (len(labels) - 1)
        probs = {lab: (main_p if lab == choice else rem_p) for lab in labels}
        return Answer(choice=choice, probabilities=probs, confidence=main_p)

    def _coerce(
        self,
        val: Answer | str | Mapping[str, float],
        rq: RenderedQuestion,
    ) -> Answer:
        if isinstance(val, Answer):
            return val
        if rq.kind == "text":
            if isinstance(val, str):
                return Answer(text=val)
            raise TypeError(f"Unsupported mock answer type for text question: {type(val).__name__}")
        if rq.kind == "json":
            return Answer(data=val)
        labels = list(rq.choices.keys())
        if isinstance(val, str):
            return self._from_choice(val, labels)
        if isinstance(val, Mapping):
            probs = {str(k): float(v) for k, v in val.items()}
            best = max(probs.items(), key=lambda kv: kv[1])[0] if probs else None
            conf = probs[best] if best is not None else None
            return Answer(
                choice=best,
                probabilities=probs if self._supports_probabilities else None,
                confidence=conf,
            )
        raise TypeError(f"Unsupported mock answer type: {type(val).__name__}")


def _mock_json_for_schema(schema: Mapping[str, Any] | None, name: str) -> Any:
    if not schema:
        return {"mock": name}
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    t = schema.get("type")
    if isinstance(t, list) and t:
        t = t[0]
    if t == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        return {k: _mock_json_for_schema(v, k) for k, v in props.items()}
    if t == "array":
        return []
    if t == "integer":
        return 0
    if t == "number":
        return 0.0
    if t == "boolean":
        return False
    if t == "null":
        return None
    return f"mock:{name}"
