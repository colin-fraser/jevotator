"""Battery YAML parser, question-tree representation, and static validator."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .errors import BatteryValidationError, TriggerParseError
from .question import Question, QuestionIndex, canonical_sha
from .trigger import (
    FieldMatcher,
    Trigger,
    parse_default_trigger,
    parse_field_matcher,
    parse_field_path,
    parse_trigger,
    resolve_field_path,
    unwrap_nullable_schema,
    validate_field_matcher,
)
from .yaml_utils import load_yaml

_ALLOWED_BATTERY_KEYS = {
    "name",
    "backend",
    "model",
    "backend_config",
    "max_concurrency",
    "rate_limit",
    "annotators",
    "default_annotator",
    "audit",
    "id",
    "state",
    "params",
    "trigger",
    "questions",
}
_ALLOWED_NODE_KEYS = {
    "question",
    "as",
    "with",
    "then",
    "case",
    "annotator",
    "backend",
    "model",
    "backend_config",
    "sample",
    "seed",
}
_ANNOTATOR_SPEC_KEYS = {"backend", "model", "backend_config", "max_concurrency", "rate_limit"}
_ALLOWED_AUDIT_KEYS = {
    "name",
    "annotator",
    "backend",
    "model",
    "backend_config",
    "max_concurrency",
    "rate_limit",
    "sample",
    "seed",
    "questions",
    "mode",
}
_VALID_AUDIT_MODES = {"independent", "mirror_primary", "both"}


@dataclass(frozen=True)
class AnnotatorSpec:
    """Configuration identifying a backend instance (backend name + model + extra kwargs)."""

    backend: str = "jev"
    model: str | None = None
    backend_config: dict[str, Any] = field(default_factory=dict)
    max_concurrency: int | None = None
    rate_limit: float | None = None

    def key(self) -> tuple[str, str | None, str]:
        """Hashable identity key for deduplicating backend instances (excludes rate/concurrency)."""
        return (self.backend.strip().lower(), self.model, canonical_sha(self.backend_config))


@dataclass(frozen=True)
class AuditSpec:
    """Configuration for a quality-control / multi-annotation audit pass over sampled rows."""

    name: str
    annotator: str | None = None
    backend: str | None = None
    model: str | None = None
    backend_config: dict[str, Any] = field(default_factory=dict)
    max_concurrency: int | None = None
    rate_limit: float | None = None
    sample: float | int = 1.0  # float in (0, 1] = fraction; int >= 1 = exact count
    seed: int = 0
    questions: tuple[str, ...] | None = None  # optional subset of aliases to audit
    mode: str = "independent"  # independent | mirror_primary | both


@dataclass(frozen=True)
class Branch:
    """Conditional follow-up questions attached to a parent QuestionNode."""

    trigger: Trigger
    children: tuple[QuestionNode, ...]


@dataclass(frozen=True)
class CaseCondition:
    """One `(field_path, FieldMatcher)` predicate inside a JSON `CaseRule`."""

    field_path: str
    segments: tuple[str | int, ...]
    matcher: FieldMatcher

    def matches(self, data: Any) -> bool:
        return self.matcher.matches(resolve_field_path(data, self.segments))


@dataclass(frozen=True)
class CaseRule:
    """One `when` or `else` clause inside a JSON `CaseBlock`."""

    conditions: tuple[CaseCondition, ...]
    children: tuple[QuestionNode, ...]
    is_else: bool = False

    def matches(self, data: Any) -> bool:
        if self.is_else:
            return True
        return all(cond.matches(data) for cond in self.conditions)


@dataclass(frozen=True)
class CaseBlock:
    """A group of JSON case rules (first-match for `case:` list; all-match per field in `case:` map)."""

    rules: tuple[CaseRule, ...]
    first_match: bool = True

    def matching_children(self, data: Any) -> list[QuestionNode]:
        out: list[QuestionNode] = []
        matched_any = False
        else_rule: CaseRule | None = None
        for rule in self.rules:
            if rule.is_else:
                else_rule = rule
                continue
            if rule.matches(data):
                matched_any = True
                out.extend(rule.children)
                if self.first_match:
                    break
        if not matched_any and else_rule is not None:
            out.extend(else_rule.children)
        return out


@dataclass(frozen=True)
class QuestionNode:
    """One question invocation inside a battery tree."""

    question_id: str
    alias: str
    with_params: dict[str, Any] = field(default_factory=dict)
    branches: tuple[Branch, ...] = ()
    cases: tuple[CaseBlock, ...] = ()
    annotator: str | None = None
    backend: str | None = None
    model: str | None = None
    backend_config: dict[str, Any] = field(default_factory=dict)
    sample: float | None = None  # optional fraction in (0, 1] for per-node sampling
    seed: int = 0

    def child_nodes(self) -> Iterator[QuestionNode]:
        """Yield all direct child QuestionNodes across both `then:` branches and `case:` blocks."""
        for br in self.branches:
            yield from br.children
        for block in self.cases:
            for rule in block.rules:
                yield from rule.children


@dataclass(frozen=True)
class Battery:
    """A config-defined annotation battery (question tree + execution settings)."""

    name: str
    roots: tuple[QuestionNode, ...]
    backend: str = "jev"
    model: str | None = None
    backend_config: dict[str, Any] = field(default_factory=dict)
    max_concurrency: int | None = None
    rate_limit: float | None = None
    annotators: dict[str, AnnotatorSpec] = field(default_factory=dict)
    default_annotator: str | None = None
    audits: tuple[AuditSpec, ...] = ()
    id_col: str | None = None
    state_cols: tuple[str, ...] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    default_trigger: str = "argmax"
    source_path: Path | None = None

    @classmethod
    def from_yaml(
        cls,
        source: str | Path,
        name: str | None = None,
    ) -> Battery:
        """Load a Battery from a YAML file path."""
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        return cls.from_yaml_str(text, name=name or path.stem, source_path=path)

    @classmethod
    def from_yaml_str(
        cls,
        text: str,
        name: str = "battery",
        source_path: Path | None = None,
    ) -> Battery:
        """Parse a Battery from a YAML string."""
        data = load_yaml(text)
        return cls.from_dict(data, name=name, source_path=source_path)

    @classmethod
    def from_dict(
        cls,
        data: Any,
        name: str = "battery",
        source_path: Path | None = None,
    ) -> Battery:
        """Build a Battery from a decoded YAML structure (list or mapping)."""
        if isinstance(data, list):
            default_trigger = "argmax"
            roots = _parse_node_list(data, default_trigger=default_trigger, ctx="root")
            return cls(
                name=name,
                roots=roots,
                source_path=source_path,
            )

        if not isinstance(data, dict):
            raise BatteryValidationError(
                f"Battery YAML must be a list of questions or a mapping, got {type(data).__name__}"
            )

        unknown = set(data.keys()) - _ALLOWED_BATTERY_KEYS
        if unknown:
            raise BatteryValidationError(
                f"Unknown top-level battery key(s): {', '.join(sorted(unknown))}"
            )

        if "questions" not in data:
            raise BatteryValidationError("Battery mapping must contain a 'questions' list")

        b_name = str(data.get("name") or name)
        backend = str(data.get("backend") or "jev")
        model = str(data["model"]) if data.get("model") is not None else None

        backend_config = data.get("backend_config") or {}
        if not isinstance(backend_config, dict):
            raise BatteryValidationError("'backend_config' must be a mapping")

        max_concurrency = _parse_positive_int(data.get("max_concurrency"), "max_concurrency")
        rate_limit = _parse_positive_float(data.get("rate_limit"), "rate_limit")

        annotators = _parse_annotators(data.get("annotators"))
        default_annotator = (
            str(data["default_annotator"]) if data.get("default_annotator") is not None else None
        )
        audits = _parse_audits(data.get("audit"))

        id_col = str(data["id"]) if data.get("id") is not None else None

        state_raw = data.get("state")
        state_cols: tuple[str, ...] | None = None
        if state_raw is not None:
            if isinstance(state_raw, str):
                state_cols = tuple(s.strip() for s in state_raw.split(",") if s.strip())
            elif isinstance(state_raw, list) and all(isinstance(s, str) for s in state_raw):
                state_cols = tuple(state_raw)
            else:
                raise BatteryValidationError("'state' must be a list of column/field names")

        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise BatteryValidationError("'params' must be a mapping")

        default_trigger = str(data.get("trigger") or "argmax")
        try:
            parse_default_trigger(default_trigger)
        except TriggerParseError as exc:
            raise BatteryValidationError(f"Invalid battery 'trigger': {exc}") from exc

        roots = _parse_node_list(data["questions"], default_trigger=default_trigger, ctx="questions")
        return cls(
            name=b_name,
            roots=roots,
            backend=backend,
            model=model,
            backend_config=dict(backend_config),
            max_concurrency=max_concurrency,
            rate_limit=rate_limit,
            annotators=annotators,
            default_annotator=default_annotator,
            audits=audits,
            id_col=id_col,
            state_cols=state_cols,
            params=dict(params),
            default_trigger=default_trigger,
            source_path=source_path,
        )

    def default_spec(self) -> AnnotatorSpec:
        """Resolve the battery's default AnnotatorSpec."""
        if self.default_annotator is not None:
            if self.default_annotator not in self.annotators:
                raise BatteryValidationError(
                    f"default_annotator {self.default_annotator!r} is not defined in 'annotators' "
                    f"(available: {sorted(self.annotators.keys())})."
                )
            return self.annotators[self.default_annotator]
        return AnnotatorSpec(
            backend=self.backend,
            model=self.model,
            backend_config=dict(self.backend_config),
            max_concurrency=self.max_concurrency,
            rate_limit=self.rate_limit,
        )

    def resolve_annotator(self, node: QuestionNode) -> AnnotatorSpec:
        """Resolve the effective AnnotatorSpec for a QuestionNode."""
        if node.annotator is not None:
            if node.annotator not in self.annotators:
                raise BatteryValidationError(
                    f"Question {node.alias!r} references unknown annotator {node.annotator!r}; "
                    f"defined annotators: {sorted(self.annotators.keys())}."
                )
            base = self.annotators[node.annotator]
        else:
            base = self.default_spec()

        if node.backend is None and node.model is None and not node.backend_config:
            return base

        switching_backend = (
            node.backend is not None and node.backend.strip().lower() != base.backend.strip().lower()
        )
        eff_backend = node.backend if node.backend is not None else base.backend
        if switching_backend:
            eff_model = node.model
            eff_config = dict(node.backend_config)
        else:
            eff_model = node.model if node.model is not None else base.model
            eff_config = {**base.backend_config, **node.backend_config}

        return AnnotatorSpec(
            backend=eff_backend,
            model=eff_model,
            backend_config=eff_config,
            max_concurrency=None if switching_backend else base.max_concurrency,
            rate_limit=None if switching_backend else base.rate_limit,
        )

    def resolve_audit_annotator(self, audit: AuditSpec) -> AnnotatorSpec:
        """Resolve the effective AnnotatorSpec for an AuditSpec."""
        if audit.annotator is not None:
            if audit.annotator not in self.annotators:
                raise BatteryValidationError(
                    f"Audit {audit.name!r} references unknown annotator {audit.annotator!r}; "
                    f"defined annotators: {sorted(self.annotators.keys())}."
                )
            base = self.annotators[audit.annotator]
        elif audit.backend is not None:
            base = AnnotatorSpec(backend=audit.backend)
        else:
            raise BatteryValidationError(
                f"Audit {audit.name!r} must specify an 'annotator' (from annotators:) or a 'backend'."
            )

        if audit.backend is None and audit.model is None and not audit.backend_config and audit.max_concurrency is None and audit.rate_limit is None:
            return base

        switching_backend = (
            audit.backend is not None and audit.backend.strip().lower() != base.backend.strip().lower()
        )
        eff_backend = audit.backend if audit.backend is not None else base.backend
        if switching_backend:
            eff_model = audit.model
            eff_config = dict(audit.backend_config)
            eff_conc = audit.max_concurrency
            eff_rate = audit.rate_limit
        else:
            eff_model = audit.model if audit.model is not None else base.model
            eff_config = {**base.backend_config, **audit.backend_config}
            eff_conc = audit.max_concurrency if audit.max_concurrency is not None else base.max_concurrency
            eff_rate = audit.rate_limit if audit.rate_limit is not None else base.rate_limit

        return AnnotatorSpec(
            backend=eff_backend,
            model=eff_model,
            backend_config=eff_config,
            max_concurrency=eff_conc,
            rate_limit=eff_rate,
        )

    def audit_target_aliases(self, audit: AuditSpec) -> list[tuple[str, str]]:
        """Ordered (alias, question_id) pairs targeted by an AuditSpec."""
        all_aliases = self.unique_aliases()
        if audit.questions is None:
            return all_aliases
        target_set = set(audit.questions)
        return [(a, qid) for a, qid in all_aliases if a in target_set]

    def all_nodes(self) -> list[QuestionNode]:
        """All QuestionNodes in depth-first traversal order."""
        out: list[QuestionNode] = []

        def _walk(nodes: tuple[QuestionNode, ...]) -> None:
            for node in nodes:
                out.append(node)
                _walk(tuple(node.child_nodes()))

        _walk(self.roots)
        return out

    def unique_aliases(self) -> list[tuple[str, str]]:
        """Ordered unique (alias, question_id) pairs across the entire battery."""
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for node in self.all_nodes():
            if node.alias not in seen:
                seen.add(node.alias)
                out.append((node.alias, node.question_id))
        return out

    def extract_state(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Build the state mapping sent to an annotator backend for one input row."""
        if self.state_cols is not None:
            missing = [c for c in self.state_cols if c not in row]
            if missing:
                raise BatteryValidationError(
                    f"Input row is missing declared state column(s): {', '.join(missing)}"
                )
            return {c: row[c] for c in self.state_cols}
        return {k: v for k, v in row.items() if k != self.id_col}

    def resolve_params(
        self,
        node: QuestionNode,
        question: Question,
        row: Mapping[str, Any],
        answered: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge parameter values: question defaults < battery params < row < answers.<alias> < node with."""
        merged: dict[str, Any] = dict(question.defaults)
        merged.update(self.params)
        merged.update(row)
        if answered:
            for alias, ans in answered.items():
                val = getattr(ans, "value", ans)
                if val is None:
                    continue
                if isinstance(val, (dict, list)):
                    merged[f"answers.{alias}"] = json.dumps(val, ensure_ascii=False)
                    if isinstance(val, dict):
                        _flatten_answer_dict(merged, f"answers.{alias}", val)
                else:
                    merged[f"answers.{alias}"] = val
        merged.update(node.with_params)
        return merged

    def validate(
        self,
        index: QuestionIndex,
        input_columns: Collection[str] | None = None,
        supports_probabilities: bool | Callable[[QuestionNode], bool] = True,
        backend_name: str | Callable[[QuestionNode], str] | None = None,
        supported_question_types: Collection[str] | Callable[[QuestionNode], Collection[str]] | None = None,
        audit_backend_info: Callable[[AuditSpec], tuple[str, bool, Collection[str]]] | None = None,
    ) -> list[str]:
        """Validate this battery against a QuestionIndex and optional input column set.

        Raises BatteryValidationError on errors. Returns a list of non-fatal warnings (if any).
        """
        errors: list[str] = []
        warnings: list[str] = []

        if not self.roots:
            errors.append("Battery has no questions.")

        if self.default_annotator is not None and self.default_annotator not in self.annotators:
            errors.append(
                f"default_annotator {self.default_annotator!r} is not defined in 'annotators' "
                f"(available: {sorted(self.annotators.keys())})."
            )

        seen_aliases: dict[str, tuple[str, dict[str, Any], tuple[str, str | None, str] | None]] = {}
        input_col_set = set(input_columns) if input_columns is not None else None

        if input_col_set is not None:
            if self.id_col is not None and self.id_col not in input_col_set:
                errors.append(
                    f"Declared id column {self.id_col!r} not found in input columns "
                    f"({sorted(input_col_set)})."
                )
            if self.state_cols is not None:
                missing_state = [c for c in self.state_cols if c not in input_col_set]
                if missing_state:
                    errors.append(
                        f"Declared state column(s) {missing_state} not found in input columns "
                        f"({sorted(input_col_set)})."
                    )

        def _check(node: QuestionNode, ancestors: tuple[tuple[str, str], ...]) -> None:
            ancestor_aliases = tuple(a for a, _ in ancestors)
            if node.alias in ancestor_aliases:
                errors.append(
                    f"Question alias {node.alias!r} appears inside its own branch "
                    f"(path: {' -> '.join((*ancestor_aliases, node.alias))})."
                )

            spec: AnnotatorSpec | None = None
            try:
                spec = self.resolve_annotator(node)
            except BatteryValidationError as exc:
                errors.append(str(exc))

            prev = seen_aliases.get(node.alias)
            sig = (node.question_id, node.with_params, spec.key() if spec else None)
            if prev is not None and prev != sig:
                errors.append(
                    f"Duplicate alias {node.alias!r} used with conflicting question/params/annotator. "
                    f"Use 'as:' to give one a distinct alias."
                )
            else:
                seen_aliases[node.alias] = sig

            if node.question_id not in index:
                errors.append(
                    f"Unknown question {node.question_id!r} (referenced as {node.alias!r}). "
                    f"Available: {', '.join(sorted(index.keys())) or '(none)'}"
                )
                return

            q = index[node.question_id]

            if input_col_set is not None:
                ancestor_map = dict(ancestors)
                available = (
                    set(q.defaults)
                    | set(self.params)
                    | input_col_set
                    | set(node.with_params)
                )
                missing_p: list[str] = []
                for p in q.params:
                    if p in available:
                        continue
                    if _is_valid_ancestor_param(p, ancestor_map, index):
                        continue
                    missing_p.append(p)
                if missing_p:
                    errors.append(
                        f"Question {node.question_id!r} (alias {node.alias!r}) requires parameter(s) "
                        f"{missing_p}, not provided by input columns, battery params, ancestor answers, "
                        f"node 'with', or defaults."
                    )

            node_supports_probs = (
                supports_probabilities(node)
                if callable(supports_probabilities)
                else bool(supports_probabilities)
            )
            if callable(backend_name):
                active_backend = backend_name(node)
            elif backend_name is not None:
                active_backend = backend_name
            elif spec is not None:
                active_backend = spec.backend
            else:
                active_backend = self.backend

            if supported_question_types is not None:
                node_types = (
                    set(supported_question_types(node))
                    if callable(supported_question_types)
                    else set(supported_question_types)
                )
                if q.kind not in node_types:
                    errors.append(
                        f"Question {node.question_id!r} (alias {node.alias!r}) has type {q.kind!r}, "
                        f"which is not supported by backend {active_backend!r} "
                        f"(supported: {sorted(node_types)})."
                    )

            valid_choices = set(q.choices.keys())
            for br in node.branches:
                if q.kind == "text":
                    if not br.trigger.always:
                        errors.append(
                            f"Branch {br.trigger.raw!r} on text question {node.question_id!r} "
                            f"cannot match choice labels; use '*' / 'always' to chain unconditionally."
                        )
                elif q.kind == "json":
                    if not br.trigger.always:
                        errors.append(
                            f"Branch {br.trigger.raw!r} on json question {node.question_id!r} "
                            f"cannot match choice labels; use 'case:' to branch on JSON fields, "
                            f"or '*' / 'always' to chain unconditionally."
                        )
                else:
                    bad_labels = sorted(br.trigger.referenced_labels - valid_choices)
                    if bad_labels:
                        errors.append(
                            f"Branch {br.trigger.raw!r} on question {node.question_id!r} references "
                            f"unknown choice(s) {bad_labels}; valid choices are {list(q.choices.keys())}."
                        )
                    if br.trigger.uses_probability and not node_supports_probs:
                        errors.append(
                            f"Branch {br.trigger.raw!r} on question {node.question_id!r} uses a "
                            f"probability threshold, but backend {active_backend!r} does not provide probabilities."
                        )
                for child in br.children:
                    _check(child, (*ancestors, (node.alias, node.question_id)))

            if node.cases:
                if q.kind != "json":
                    errors.append(
                        f"Question {node.question_id!r} (alias {node.alias!r}) has type {q.kind!r}; "
                        f"'case:' is only valid on 'json' questions (use 'then:' for choice questions)."
                    )
                for block in node.cases:
                    for rule in block.rules:
                        if q.kind == "json":
                            for cond in rule.conditions:
                                errors.extend(
                                    validate_field_matcher(
                                        cond.field_path,
                                        cond.segments,
                                        cond.matcher,
                                        q.schema,
                                        question_id=node.question_id,
                                    )
                                )
                        for child in rule.children:
                            _check(child, (*ancestors, (node.alias, node.question_id)))

        for root in self.roots:
            _check(root, ())

        # Validate audit specs
        alias_to_qid = dict(self.unique_aliases())
        seen_audit_names: set[str] = set()
        has_prob_triggers = any(
            n.question_id in index
            and index[n.question_id].kind == "choice"
            and br.trigger.uses_probability
            for n in self.all_nodes()
            for br in n.branches
        )
        for audit in self.audits:
            if audit.name in seen_audit_names:
                errors.append(
                    f"Duplicate audit name {audit.name!r}; set distinct 'name:' values on audit entries."
                )
            seen_audit_names.add(audit.name)

            try:
                self.resolve_audit_annotator(audit)
            except BatteryValidationError as exc:
                errors.append(str(exc))

            if audit.questions is not None:
                unknown_q = [a for a in audit.questions if a not in alias_to_qid]
                if unknown_q:
                    errors.append(
                        f"Audit {audit.name!r} references unknown question alias(es) {unknown_q}; "
                        f"available: {list(alias_to_qid.keys())}."
                    )

            if audit_backend_info is not None:
                try:
                    be_name, be_probs, be_types = audit_backend_info(audit)
                except BatteryValidationError:
                    be_name, be_probs, be_types = audit.backend or audit.name, True, {"choice", "text", "json"}

                # Check every question this audit might execute is supported by the audit backend.
                if audit.mode == "mirror_primary" and audit.questions is not None:
                    checked_aliases = [a for a in audit.questions if a in alias_to_qid]
                elif audit.questions is not None:
                    checked_aliases = list(_required_aliases_for_targets(self.roots, set(audit.questions)))
                else:
                    checked_aliases = list(alias_to_qid.keys())

                be_type_set = set(be_types)
                for a in checked_aliases:
                    qid = alias_to_qid.get(a)
                    if qid and qid in index:
                        q = index[qid]
                        if q.kind not in be_type_set:
                            errors.append(
                                f"Audit {audit.name!r} (backend {be_name!r}) cannot evaluate question "
                                f"{qid!r} (alias {a!r}) of type {q.kind!r} (supported: {sorted(be_type_set)})."
                            )

                if audit.mode in ("independent", "both") and has_prob_triggers and not be_probs:
                    warnings.append(
                        f"Audit {audit.name!r} uses backend {be_name!r} (no probabilities) with mode={audit.mode!r}; "
                        f"probability branch triggers will fall back to argmax matching during audit traversal."
                    )

        if errors:
            bullet_list = "\n  - ".join(errors)
            raise BatteryValidationError(f"Battery {self.name!r} failed validation:\n  - {bullet_list}")

        return warnings


def _flatten_answer_dict(target: dict[str, Any], prefix: str, obj: Mapping[str, Any]) -> None:
    for k, v in obj.items():
        if v is None:
            continue
        key = f"{prefix}.{k}"
        if isinstance(v, dict):
            target[key] = json.dumps(v, ensure_ascii=False)
            _flatten_answer_dict(target, key, v)
        elif isinstance(v, list):
            target[key] = json.dumps(v, ensure_ascii=False)
        else:
            target[key] = v


def _is_valid_ancestor_param(
    param: str,
    ancestor_map: Mapping[str, str],
    index: QuestionIndex,
) -> bool:
    if not param.startswith("answers."):
        return False
    rest = param[len("answers.") :]
    parts = rest.split(".")
    alias = parts[0]
    if alias not in ancestor_map:
        return False
    if len(parts) == 1:
        return True
    qid = ancestor_map[alias]
    if qid not in index:
        return True
    q = index[qid]
    if q.kind != "json":
        return False
    if q.schema is None:
        return True
    cur: Any = q.schema
    for field_name in parts[1:]:
        if not isinstance(cur, Mapping):
            return False
        eff, _, _ = unwrap_nullable_schema(cur)
        if eff is None:
            return True
        props = eff.get("properties")
        if not isinstance(props, Mapping) or field_name not in props:
            if eff.get("additionalProperties") is True:
                return True
            if isinstance(eff.get("additionalProperties"), Mapping):
                cur = eff["additionalProperties"]
                continue
            return False
        cur = props[field_name]
    return True


def _required_aliases_for_targets(
    roots: tuple[QuestionNode, ...],
    targets: set[str],
) -> set[str]:
    """Return target aliases plus all ancestor aliases needed to reach them in the tree."""
    needed: set[str] = set()

    def _walk(node: QuestionNode, ancestors: list[str]) -> None:
        if node.alias in targets:
            needed.add(node.alias)
            needed.update(ancestors)
        for child in node.child_nodes():
            _walk(child, [*ancestors, node.alias])

    for r in roots:
        _walk(r, [])
    return needed


def _parse_audit_sample(raw: Any, ctx: str) -> float | int:
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "all"):
        return 1.0
    if isinstance(raw, bool):
        raise BatteryValidationError(f"{ctx}.sample must be a fraction in (0, 1] or positive integer, got {raw!r}")
    if isinstance(raw, int):
        if raw < 1:
            raise BatteryValidationError(f"{ctx}.sample integer count must be >= 1, got {raw!r}")
        return raw
    if isinstance(raw, float):
        if not (0.0 < raw <= 1.0):
            raise BatteryValidationError(f"{ctx}.sample fraction must be in (0.0, 1.0], got {raw!r}")
        return raw
    raise BatteryValidationError(f"{ctx}.sample must be a fraction (0..1], positive int, or 'all', got {raw!r}")


def _parse_audits(raw: Any) -> tuple[AuditSpec, ...]:
    if raw is None:
        return ()
    entries = [raw] if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise BatteryValidationError("'audit' must be a mapping or a list of audit mappings")

    out: list[AuditSpec] = []
    for i, item in enumerate(entries):
        ctx = f"audit[{i}]"
        if not isinstance(item, dict):
            raise BatteryValidationError(f"{ctx}: expected a mapping, got {type(item).__name__}")
        unknown = set(item.keys()) - _ALLOWED_AUDIT_KEYS
        if unknown:
            raise BatteryValidationError(f"{ctx}: unknown audit key(s): {', '.join(sorted(unknown))}")

        annotator = item.get("annotator")
        if annotator is not None and (not isinstance(annotator, str) or not annotator.strip()):
            raise BatteryValidationError(f"{ctx}.annotator must be a non-empty string")
        backend = item.get("backend")
        if backend is not None and (not isinstance(backend, str) or not backend.strip()):
            raise BatteryValidationError(f"{ctx}.backend must be a non-empty string")
        model = str(item["model"]) if item.get("model") is not None else None
        backend_config = item.get("backend_config") or {}
        if not isinstance(backend_config, dict):
            raise BatteryValidationError(f"{ctx}.backend_config must be a mapping")

        name_raw = item.get("name")
        if name_raw is not None:
            if not isinstance(name_raw, str) or not name_raw.strip():
                raise BatteryValidationError(f"{ctx}.name must be a non-empty string")
            name = name_raw.strip()
        elif annotator is not None:
            name = annotator.strip()
        elif backend is not None:
            name = backend.strip()
        else:
            raise BatteryValidationError(f"{ctx}: must specify 'annotator' or 'backend'")

        sample = _parse_audit_sample(item.get("sample"), ctx)
        seed_raw = item.get("seed", 0)
        if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
            raise BatteryValidationError(f"{ctx}.seed must be an integer, got {seed_raw!r}")

        q_raw = item.get("questions")
        questions: tuple[str, ...] | None = None
        if q_raw is not None:
            if isinstance(q_raw, str):
                questions = (q_raw.strip(),)
            elif isinstance(q_raw, list) and all(isinstance(x, str) and x.strip() for x in q_raw):
                questions = tuple(x.strip() for x in q_raw)
            else:
                raise BatteryValidationError(f"{ctx}.questions must be a list of question aliases")

        mode = str(item.get("mode") or "independent").strip().lower()
        if mode not in _VALID_AUDIT_MODES:
            raise BatteryValidationError(
                f"{ctx}.mode must be one of {sorted(_VALID_AUDIT_MODES)}, got {mode!r}"
            )

        out.append(
            AuditSpec(
                name=name,
                annotator=annotator.strip() if annotator is not None else None,
                backend=backend.strip() if backend is not None else None,
                model=model,
                backend_config=dict(backend_config),
                max_concurrency=_parse_positive_int(item.get("max_concurrency"), f"{ctx}.max_concurrency"),
                rate_limit=_parse_positive_float(item.get("rate_limit"), f"{ctx}.rate_limit"),
                sample=sample,
                seed=seed_raw,
                questions=questions,
                mode=mode,
            )
        )
    return tuple(out)


def _parse_positive_int(raw: Any, field_name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise BatteryValidationError(f"{field_name!r} must be a positive integer, got {raw!r}")
    return raw


def _parse_positive_float(raw: Any, field_name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or float(raw) <= 0:
        raise BatteryValidationError(f"{field_name!r} must be a positive number, got {raw!r}")
    return float(raw)


def _parse_annotators(raw: Any) -> dict[str, AnnotatorSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BatteryValidationError("'annotators' must be a mapping of {name: {backend, model, ...}}")
    out: dict[str, AnnotatorSpec] = {}
    for name, cfg in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise BatteryValidationError("Annotator name in 'annotators' must be a non-empty string")
        if isinstance(cfg, str):
            # Shorthand: `fast: jev`
            out[name.strip()] = AnnotatorSpec(backend=cfg.strip())
            continue
        if not isinstance(cfg, dict):
            raise BatteryValidationError(
                f"Annotator {name!r} must be a mapping (or backend name string), got {type(cfg).__name__}"
            )
        backend = cfg.get("backend")
        if not isinstance(backend, str) or not backend.strip():
            raise BatteryValidationError(f"Annotator {name!r} must specify a 'backend' string")
        model = str(cfg["model"]) if cfg.get("model") is not None else None
        extra_cfg = dict(cfg.get("backend_config") or {})
        if not isinstance(cfg.get("backend_config") or {}, dict):
            raise BatteryValidationError(f"Annotator {name!r}.backend_config must be a mapping")
        max_conc = _parse_positive_int(cfg.get("max_concurrency"), f"annotators.{name}.max_concurrency")
        rate_lim = _parse_positive_float(cfg.get("rate_limit"), f"annotators.{name}.rate_limit")
        # Any additional keys (e.g. `temperature`, `reasoning`, `url`) are forwarded as backend_config
        # so annotator definitions stay concise and ergonomic.
        for k, v in cfg.items():
            if k not in _ANNOTATOR_SPEC_KEYS:
                extra_cfg[k] = v
        out[name.strip()] = AnnotatorSpec(
            backend=backend.strip(),
            model=model,
            backend_config=extra_cfg,
            max_concurrency=max_conc,
            rate_limit=rate_lim,
        )
    return out


def _parse_node_list(items: Any, default_trigger: str, ctx: str) -> tuple[QuestionNode, ...]:
    if not isinstance(items, list):
        raise BatteryValidationError(f"{ctx}: expected a list of questions, got {type(items).__name__}")
    return tuple(_parse_node(item, default_trigger=default_trigger, ctx=f"{ctx}[{i}]") for i, item in enumerate(items))


def _parse_branch_target(target: Any, default_trigger: str, ctx: str) -> tuple[QuestionNode, ...]:
    if target is None:
        raise BatteryValidationError(f"{ctx}: branch target cannot be empty")
    if isinstance(target, list):
        if not target:
            raise BatteryValidationError(f"{ctx}: branch target list cannot be empty")
        return _parse_node_list(target, default_trigger=default_trigger, ctx=ctx)
    return (_parse_node(target, default_trigger=default_trigger, ctx=ctx),)


def _parse_branches(raw_branches: Any, default_trigger: str, ctx: str) -> tuple[Branch, ...]:
    if raw_branches is None:
        return ()
    if not isinstance(raw_branches, dict):
        raise BatteryValidationError(
            f"{ctx}: branch map must be a mapping of {{answer_trigger: follow_up}}, "
            f"got {type(raw_branches).__name__}"
        )
    branches: list[Branch] = []
    for raw_expr, target in raw_branches.items():
        try:
            trig = parse_trigger(raw_expr, default=default_trigger)
        except TriggerParseError as exc:
            raise BatteryValidationError(f"{ctx}: invalid branch trigger {raw_expr!r}: {exc}") from exc
        children = _parse_branch_target(target, default_trigger=default_trigger, ctx=f"{ctx}.{trig.raw}")
        branches.append(Branch(trigger=trig, children=children))
    return tuple(branches)


def _parse_cases(raw_cases: Any, default_trigger: str, ctx: str) -> tuple[CaseBlock, ...]:
    if raw_cases is None:
        return ()

    if isinstance(raw_cases, list):
        if not raw_cases:
            raise BatteryValidationError(f"{ctx}: 'case' list cannot be empty")
        rules: list[CaseRule] = []
        has_when = False
        for i, entry in enumerate(raw_cases):
            ectx = f"{ctx}[{i}]"
            if not isinstance(entry, dict) or not entry:
                raise BatteryValidationError(
                    f"{ectx}: expected a '{{when: ..., then: ...}}' or '{{else: ...}}' mapping"
                )
            if "else" in entry:
                extra = set(entry.keys()) - {"else"}
                if extra:
                    raise BatteryValidationError(
                        f"{ectx}: 'else' clause cannot have extra key(s): {', '.join(sorted(extra))}"
                    )
                if i != len(raw_cases) - 1:
                    raise BatteryValidationError(f"{ectx}: 'else' must be the last clause in 'case'")
                children = _parse_branch_target(entry["else"], default_trigger=default_trigger, ctx=f"{ectx}.else")
                rules.append(CaseRule(conditions=(), children=children, is_else=True))
                continue

            unknown = set(entry.keys()) - {"when", "then"}
            if unknown:
                raise BatteryValidationError(
                    f"{ectx}: unknown case clause key(s): {', '.join(sorted(unknown))} "
                    f"(expected 'when'/'then' or 'else')"
                )
            if "when" not in entry or "then" not in entry:
                raise BatteryValidationError(f"{ectx}: case clause must specify both 'when' and 'then'")

            when_raw = entry["when"]
            if not isinstance(when_raw, dict) or not when_raw:
                raise BatteryValidationError(
                    f"{ectx}.when: must be a non-empty mapping of {{field: condition}}"
                )
            conds: list[CaseCondition] = []
            for raw_field, raw_matcher in when_raw.items():
                if not isinstance(raw_field, str) or not raw_field.strip():
                    raise BatteryValidationError(f"{ectx}.when: field names must be non-empty strings")
                fp = raw_field.strip()
                try:
                    segs = parse_field_path(fp)
                    matcher = parse_field_matcher(raw_matcher)
                except TriggerParseError as exc:
                    raise BatteryValidationError(f"{ectx}.when.{fp}: {exc}") from exc
                conds.append(CaseCondition(field_path=fp, segments=segs, matcher=matcher))

            children = _parse_branch_target(entry["then"], default_trigger=default_trigger, ctx=f"{ectx}.then")
            rules.append(CaseRule(conditions=tuple(conds), children=children))
            has_when = True

        if not has_when:
            raise BatteryValidationError(f"{ctx}: 'case' list must contain at least one 'when' clause")
        return (CaseBlock(rules=tuple(rules), first_match=True),)

    if isinstance(raw_cases, dict):
        if not raw_cases:
            raise BatteryValidationError(f"{ctx}: 'case' mapping cannot be empty")
        blocks: list[CaseBlock] = []
        for raw_field, raw_map in raw_cases.items():
            if not isinstance(raw_field, str) or not raw_field.strip():
                raise BatteryValidationError(f"{ctx}: field name in 'case' must be a non-empty string")
            fp = raw_field.strip()
            try:
                segs = parse_field_path(fp)
            except TriggerParseError as exc:
                raise BatteryValidationError(f"{ctx}.{fp}: {exc}") from exc

            if not isinstance(raw_map, dict) or not raw_map:
                raise BatteryValidationError(
                    f"{ctx}.{fp}: expected a non-empty mapping of {{value_matcher: follow_up}}"
                )

            field_rules: list[CaseRule] = []
            else_rule: CaseRule | None = None
            for raw_key, target in raw_map.items():
                if isinstance(raw_key, str) and raw_key.strip() == "else":
                    if else_rule is not None:
                        raise BatteryValidationError(f"{ctx}.{fp}: duplicate 'else' branch")
                    children = _parse_branch_target(
                        target, default_trigger=default_trigger, ctx=f"{ctx}.{fp}.else"
                    )
                    else_rule = CaseRule(conditions=(), children=children, is_else=True)
                    continue

                try:
                    matcher = parse_field_matcher(raw_key)
                except TriggerParseError as exc:
                    raise BatteryValidationError(
                        f"{ctx}.{fp}: invalid matcher {raw_key!r}: {exc}"
                    ) from exc
                children = _parse_branch_target(
                    target, default_trigger=default_trigger, ctx=f"{ctx}.{fp}.{matcher.raw}"
                )
                field_rules.append(
                    CaseRule(
                        conditions=(CaseCondition(field_path=fp, segments=segs, matcher=matcher),),
                        children=children,
                    )
                )

            if not field_rules:
                raise BatteryValidationError(
                    f"{ctx}.{fp}: must contain at least one matcher branch besides 'else'"
                )
            if else_rule is not None:
                field_rules.append(else_rule)
            blocks.append(CaseBlock(rules=tuple(field_rules), first_match=False))
        return tuple(blocks)

    raise BatteryValidationError(
        f"{ctx}: 'case' must be a list of when/then clauses or a mapping of {{field: {{matcher: follow_up}}}}, "
        f"got {type(raw_cases).__name__}"
    )


def _parse_node(item: Any, default_trigger: str, ctx: str) -> QuestionNode:
    if isinstance(item, str):
        qid = item.strip()
        if not qid:
            raise BatteryValidationError(f"{ctx}: question name cannot be empty")
        return QuestionNode(question_id=qid, alias=qid)

    if not isinstance(item, dict) or not item:
        raise BatteryValidationError(
            f"{ctx}: expected a question name or mapping, got {type(item).__name__}"
        )

    # Explicit object node: {question: ..., as: ..., with: ..., then: ..., annotator/backend/model/backend_config}
    if "question" in item:
        unknown = set(item.keys()) - _ALLOWED_NODE_KEYS
        if unknown:
            raise BatteryValidationError(
                f"{ctx}: unknown question node key(s): {', '.join(sorted(unknown))}"
            )
        qid = item["question"]
        if not isinstance(qid, str) or not qid.strip():
            raise BatteryValidationError(f"{ctx}.question: must be a non-empty string")
        qid = qid.strip()
        alias = item.get("as", qid)
        if not isinstance(alias, str) or not alias.strip():
            raise BatteryValidationError(f"{ctx}.as: must be a non-empty string")
        alias = alias.strip()

        with_params = item.get("with") or {}
        if not isinstance(with_params, dict):
            raise BatteryValidationError(f"{ctx}.with: must be a mapping")

        annotator = item.get("annotator")
        if annotator is not None and (not isinstance(annotator, str) or not annotator.strip()):
            raise BatteryValidationError(f"{ctx}.annotator: must be a non-empty string")

        node_backend = item.get("backend")
        if node_backend is not None and (not isinstance(node_backend, str) or not node_backend.strip()):
            raise BatteryValidationError(f"{ctx}.backend: must be a non-empty string")

        node_model = str(item["model"]) if item.get("model") is not None else None

        node_backend_config = item.get("backend_config") or {}
        if not isinstance(node_backend_config, dict):
            raise BatteryValidationError(f"{ctx}.backend_config: must be a mapping")

        node_sample_raw = item.get("sample")
        node_sample: float | None = None
        if node_sample_raw is not None:
            if isinstance(node_sample_raw, bool) or not isinstance(node_sample_raw, (int, float)):
                raise BatteryValidationError(
                    f"{ctx}.sample must be a fraction in (0.0, 1.0], got {node_sample_raw!r}"
                )
            val_f = float(node_sample_raw)
            if not (0.0 < val_f <= 1.0):
                raise BatteryValidationError(
                    f"{ctx}.sample on a question node must be a fraction in (0.0, 1.0], got {node_sample_raw!r} "
                    f"(use top-level 'audit.sample' for exact integer row counts)"
                )
            node_sample = val_f

        node_seed_raw = item.get("seed", 0)
        if isinstance(node_seed_raw, bool) or not isinstance(node_seed_raw, int):
            raise BatteryValidationError(f"{ctx}.seed must be an integer, got {node_seed_raw!r}")

        if item.get("then") is not None and item.get("case") is not None:
            raise BatteryValidationError(f"{ctx}({alias}): specify either 'then' or 'case', not both")
        branches = _parse_branches(item.get("then"), default_trigger=default_trigger, ctx=f"{ctx}({alias})")
        cases = _parse_cases(item.get("case"), default_trigger=default_trigger, ctx=f"{ctx}({alias}).case")
        return QuestionNode(
            question_id=qid,
            alias=alias,
            with_params=dict(with_params),
            branches=branches,
            cases=cases,
            annotator=annotator.strip() if annotator is not None else None,
            backend=node_backend.strip() if node_backend is not None else None,
            model=node_model,
            backend_config=dict(node_backend_config),
            sample=node_sample,
            seed=node_seed_raw,
        )

    # Shorthand branching node: { q2: { a1: q3, ... } }
    if len(item) != 1:
        raise BatteryValidationError(
            f"{ctx}: shorthand question mapping must have exactly one key (the question name), "
            f"got {list(item.keys())}. Use explicit '{{question: ..., then: ...}}' for extra options."
        )

    (raw_qid, raw_branches), = item.items()
    if not isinstance(raw_qid, str) or not raw_qid.strip():
        raise BatteryValidationError(f"{ctx}: question name must be a non-empty string")
    qid = raw_qid.strip()
    branches = _parse_branches(raw_branches, default_trigger=default_trigger, ctx=f"{ctx}({qid})")
    return QuestionNode(question_id=qid, alias=qid, branches=branches)
