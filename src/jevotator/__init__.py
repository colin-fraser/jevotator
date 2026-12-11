"""jevotator: simple config-based framework for Jev and multi-backend text annotators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .agreement import (
    AgreementReport,
    AuditAgreementReport,
    QuestionAgreement,
    compute_agreement,
)
from .backends import (
    Answer,
    Backend,
    ChatBackend,
    DecideResult,
    DecisionsBackend,
    JevBackend,
    MockBackend,
    get_backend,
    list_backends,
    register_backend,
)
from .battery import (
    AnnotatorSpec,
    AuditSpec,
    Battery,
    Branch,
    CaseBlock,
    CaseCondition,
    CaseRule,
    QuestionNode,
)
from .cache import AnswerCache
from .errors import (
    BackendError,
    BatteryValidationError,
    BudgetExceededError,
    JevotatorError,
    MissingParameterError,
    QuestionParseError,
    TriggerParseError,
)
from .io import read_rows, write_results
from .migrate import migrate_questions, questions_to_markdown
from .question import Question, QuestionIndex, RenderedQuestion, parse_question, parse_questions
from .runner import BackendQuote, ItemResult, Quote, Runner, RunResult
from .trigger import FieldMatcher, Trigger, parse_field_matcher, parse_trigger


def annotate(
    battery: Battery | str | Path,
    questions: QuestionIndex | str | Path,
    data: Sequence[Mapping[str, Any]] | str | Path,
    *,
    backend: Backend | str | None = None,
    model: str | None = None,
    annotators: Mapping[str, Backend] | None = None,
    cache: AnswerCache | str | Path | None = ".jevotator_cache.jsonl",
    threads: int = 8,
    max_usd: float | None = None,
) -> RunResult:
    """High-level one-call entry point for running a battery over rows or a CSV/JSON file."""
    bat = battery if isinstance(battery, Battery) else Battery.from_yaml(battery)
    idx = questions if isinstance(questions, QuestionIndex) else QuestionIndex.from_path(questions)
    rows = read_rows(data) if isinstance(data, (str, Path)) else data

    override_be: Backend | None = None
    if isinstance(backend, Backend):
        override_be = backend
    elif isinstance(backend, str):
        override_be = get_backend(backend, model=model)
    elif model is not None:
        spec = bat.default_spec()
        override_be = get_backend(spec.backend, model=model, **spec.backend_config)

    runner = Runner(
        battery=bat,
        index=idx,
        backend=override_be,
        cache=cache,
        annotators=annotators,
    )
    return runner.run(rows, threads=threads, max_usd=max_usd)


__all__ = [
    "AgreementReport",
    "AnnotatorSpec",
    "Answer",
    "AnswerCache",
    "AuditAgreementReport",
    "AuditSpec",
    "Backend",
    "BackendError",
    "BackendQuote",
    "Battery",
    "BatteryValidationError",
    "Branch",
    "BudgetExceededError",
    "CaseBlock",
    "CaseCondition",
    "CaseRule",
    "ChatBackend",
    "DecideResult",
    "DecisionsBackend",
    "FieldMatcher",
    "ItemResult",
    "JevBackend",
    "JevotatorError",
    "MissingParameterError",
    "MockBackend",
    "Question",
    "QuestionAgreement",
    "QuestionIndex",
    "QuestionNode",
    "QuestionParseError",
    "Quote",
    "RenderedQuestion",
    "RunResult",
    "Runner",
    "Trigger",
    "TriggerParseError",
    "annotate",
    "compute_agreement",
    "get_backend",
    "list_backends",
    "migrate_questions",
    "parse_field_matcher",
    "parse_question",
    "parse_questions",
    "parse_trigger",
    "questions_to_markdown",
    "read_rows",
    "register_backend",
    "write_results",
]
