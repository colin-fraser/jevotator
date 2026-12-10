"""Pluggable annotator backend protocol and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..errors import BackendError
from ..question import RenderedQuestion


@dataclass(frozen=True)
class Answer:
    """Standardized answer returned by any annotator backend for one question."""

    choice: str | None = None
    text: str | None = None
    data: Any = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    raw: dict[str, Any] | None = None

    @property
    def value(self) -> Any:
        """Primary value (`choice`, `text`, or structured JSON `data`)."""
        if self.choice is not None:
            return self.choice
        if self.text is not None:
            return self.text
        return self.data

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.data is not None and self.choice is None and self.text is None:
            out["data"] = self.data
        elif self.text is not None and self.choice is None:
            out["text"] = self.text
            if self.data is not None:
                out["data"] = self.data
        else:
            out["choice"] = self.choice
            if self.text is not None:
                out["text"] = self.text
            if self.data is not None:
                out["data"] = self.data
        if self.probabilities is not None:
            out["probabilities"] = dict(self.probabilities)
        if self.confidence is not None:
            out["confidence"] = self.confidence
        if self.raw is not None:
            out["raw"] = self.raw
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Answer:
        probs = data.get("probabilities")
        return cls(
            choice=data.get("choice"),
            text=data.get("text"),
            data=data.get("data"),
            probabilities={str(k): float(v) for k, v in probs.items()} if probs is not None else None,
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            raw=data.get("raw"),
        )


@dataclass(frozen=True)
class DecideResult:
    """Result of one batched backend call across sibling questions for a single item."""

    answers: dict[str, Answer]
    cost_usd: float | None = None
    usage: dict[str, Any] | None = None


class Backend(ABC):
    """Minimal interface for any annotator backend."""

    name: str = "custom"

    @property
    @abstractmethod
    def cache_identity(self) -> str:
        """Stable identifier combining backend + model/config for content-addressed caching."""

    @property
    def supports_probabilities(self) -> bool:
        """Whether this backend returns calibrated per-choice probabilities."""
        return True

    @property
    def supported_question_types(self) -> frozenset[str]:
        """Set of question kinds this backend can answer (e.g. {'choice'} or {'choice', 'text'})."""
        return frozenset({"choice"})

    @property
    def default_usd_per_call(self) -> float:
        """Fallback cost estimate per API call before cache history is available."""
        return 0.0

    @abstractmethod
    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        """Evaluate a batch of sibling RenderedQuestions on one item's state."""


BackendFactory = Callable[..., Backend]
_REGISTRY: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Register a custom annotator backend by name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name cannot be empty")
    _REGISTRY[key] = factory


def list_backends() -> list[str]:
    """Return sorted names of all registered annotator backends."""
    return sorted(_REGISTRY.keys())


def get_backend(
    name: str,
    model: str | None = None,
    **config: Any,
) -> Backend:
    """Instantiate a registered backend by name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise BackendError(
            f"Unknown backend {name!r}. Registered backends: {', '.join(list_backends()) or '(none)'}"
        )
    factory = _REGISTRY[key]
    kwargs = dict(config)
    if model is not None:
        kwargs["model"] = model
    return factory(**kwargs)


# Register built-in backends on import.
from .chat import ChatBackend  # noqa: E402
from .decisions import DecisionsBackend  # noqa: E402
from .jev import JevBackend  # noqa: E402
from .mock import MockBackend  # noqa: E402

register_backend("chat", ChatBackend)
register_backend("decisions", DecisionsBackend)
register_backend("jev", JevBackend)
register_backend("mock", MockBackend)

__all__ = [
    "Answer",
    "Backend",
    "BackendFactory",
    "ChatBackend",
    "DecideResult",
    "DecisionsBackend",
    "JevBackend",
    "MockBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]
