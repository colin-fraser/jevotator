"""Inter-annotator agreement and quality-control report utilities (pure Python)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


def _canonical_label(val: Any) -> str:
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True, ensure_ascii=False)
    return str(val)


def _cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Compute Cohen's kappa over paired discrete labels."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    c_a = Counter(a for a, _ in pairs)
    c_b = Counter(b for _, b in pairs)
    labels = set(c_a) | set(c_b)
    pe = sum((c_a[lab] / n) * (c_b[lab] / n) for lab in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


@dataclass(frozen=True)
class QuestionAgreement:
    """Agreement statistics between primary and audit annotator on one question."""

    alias: str
    audit_name: str
    kind: str
    n_audited_rows: int
    n_both_answered: int
    n_primary_only: int
    n_audit_only: int
    n_agree: int
    exact_agreement: float | None
    cohens_kappa: float | None
    disagreements: list[tuple[str, str, int]] = field(default_factory=list)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "audit_name": self.audit_name,
            "kind": self.kind,
            "n_audited_rows": self.n_audited_rows,
            "n_both_answered": self.n_both_answered,
            "n_primary_only": self.n_primary_only,
            "n_audit_only": self.n_audit_only,
            "n_agree": self.n_agree,
            "exact_agreement": self.exact_agreement,
            "cohens_kappa": self.cohens_kappa,
            "disagreements": [
                {"primary": p, "audit": a, "count": c} for p, a, c in self.disagreements
            ],
            "confusion": self.confusion,
        }


@dataclass(frozen=True)
class AuditAgreementReport:
    """Agreement summary for one audit annotator across all audited questions."""

    audit_name: str
    n_audited_rows: int
    questions: dict[str, QuestionAgreement]

    def summary(self, max_disagreements: int = 3) -> str:
        lines = [f"Audit '{self.audit_name}' ({self.n_audited_rows} sampled row(s)):"]
        if not self.questions:
            lines.append("  (no questions audited)")
            return "\n".join(lines)

        header = f"  {'question':<20} {'n':>5} {'agree':>8} {'kappa':>7}  {'branch diff':<13} top disagreements"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for alias, qa in self.questions.items():
            agree_s = f"{qa.exact_agreement * 100:6.1f}%" if qa.exact_agreement is not None else "    n/a"
            kappa_s = f"{qa.cohens_kappa:7.3f}" if qa.cohens_kappa is not None else "    n/a"
            bdiff = f"+{qa.n_primary_only}p / +{qa.n_audit_only}a" if (qa.n_primary_only or qa.n_audit_only) else "-"
            dis_parts = [
                f"{p}->{a} ({c})" for p, a, c in qa.disagreements[:max_disagreements]
            ]
            dis_s = ", ".join(dis_parts) if dis_parts else "-"
            lines.append(
                f"  {alias:<20} {qa.n_both_answered:>5} {agree_s:>8} {kappa_s:>7}  {bdiff:<13} {dis_s}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_name": self.audit_name,
            "n_audited_rows": self.n_audited_rows,
            "questions": {k: v.to_dict() for k, v in self.questions.items()},
        }


@dataclass(frozen=True)
class AgreementReport:
    """Agreement report across all audit passes in a run."""

    by_audit: dict[str, AuditAgreementReport]

    def summary(self, max_disagreements: int = 3) -> str:
        if not self.by_audit:
            return "No audit runs present."
        return "\n\n".join(
            rep.summary(max_disagreements=max_disagreements)
            for rep in self.by_audit.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {name: rep.to_dict() for name, rep in self.by_audit.items()}


def _answer_value_and_kind(raw: Any) -> tuple[Any, str]:
    """Extract (value, kind) from either an Answer instance or a serialized answer dict."""
    if hasattr(raw, "value"):
        if getattr(raw, "choice", None) is not None:
            return raw.choice, "choice"
        if getattr(raw, "text", None) is not None:
            return raw.text, "text"
        if getattr(raw, "data", None) is not None:
            return raw.data, "json"
        return None, "choice"
    if isinstance(raw, Mapping):
        if "choice" in raw and raw["choice"] is not None:
            return raw["choice"], "choice"
        if "text" in raw and raw["text"] is not None:
            return raw["text"], "text"
        if "data" in raw and raw["data"] is not None:
            return raw["data"], "json"
    return None, "choice"


def compute_agreement(
    records: Sequence[Mapping[str, Any]],
    question_order: Mapping[str, Sequence[str]] | None = None,
    question_kinds: Mapping[str, str] | None = None,
) -> AgreementReport:
    """Compute AgreementReport from nested records (`answers` + `audits` dicts per row)."""
    # Discover all audit names present across records (preserving order).
    audit_names: list[str] = []
    if question_order:
        for name in question_order:
            if name not in audit_names:
                audit_names.append(name)
    for rec in records:
        audits = rec.get("audits") or {}
        if isinstance(audits, Mapping):
            for name in audits:
                if name not in audit_names:
                    audit_names.append(name)

    by_audit: dict[str, AuditAgreementReport] = {}
    for audit_name in audit_names:
        sampled_rows = [
            rec
            for rec in records
            if isinstance(rec.get("audits"), Mapping) and audit_name in rec["audits"]
        ]
        aliases: list[str] = []
        if question_order and audit_name in question_order:
            aliases = list(question_order[audit_name])
        else:
            seen_a: set[str] = set()
            for rec in sampled_rows:
                for src in (rec.get("answers") or {}, (rec.get("audits") or {}).get(audit_name) or {}):
                    if isinstance(src, Mapping):
                        for a in src:
                            if a not in seen_a:
                                seen_a.add(a)
                                aliases.append(a)

        q_reports: dict[str, QuestionAgreement] = {}
        for alias in aliases:
            pairs: list[tuple[str, str]] = []
            n_primary_only = 0
            n_audit_only = 0
            inferred_kind = (question_kinds or {}).get(alias)

            for rec in sampled_rows:
                p_map = rec.get("answers") or {}
                a_map = (rec.get("audits") or {}).get(audit_name) or {}
                p_raw = p_map.get(alias) if isinstance(p_map, Mapping) else None
                a_raw = a_map.get(alias) if isinstance(a_map, Mapping) else None

                p_val, p_kind = _answer_value_and_kind(p_raw) if p_raw is not None else (None, "choice")
                a_val, a_kind = _answer_value_and_kind(a_raw) if a_raw is not None else (None, "choice")

                if inferred_kind is None and p_raw is not None:
                    inferred_kind = p_kind
                elif inferred_kind is None and a_raw is not None:
                    inferred_kind = a_kind

                if p_val is not None and a_val is not None:
                    pairs.append((_canonical_label(p_val), _canonical_label(a_val)))
                elif p_val is not None:
                    n_primary_only += 1
                elif a_val is not None:
                    n_audit_only += 1

            kind = inferred_kind or "choice"
            n_both = len(pairs)
            n_agree = sum(1 for p, a in pairs if p == a)
            exact = (n_agree / n_both) if n_both > 0 else None
            kappa = _cohens_kappa(pairs) if (kind == "choice" and n_both > 0) else None

            dis_counter: Counter[tuple[str, str]] = Counter()
            conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for p, a in pairs:
                conf[p][a] += 1
                if p != a:
                    dis_counter[(p, a)] += 1

            disagreements = [
                (p, a, c)
                for (p, a), c in sorted(dis_counter.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            confusion = {p: dict(sorted(inner.items())) for p, inner in sorted(conf.items())}

            q_reports[alias] = QuestionAgreement(
                alias=alias,
                audit_name=audit_name,
                kind=kind,
                n_audited_rows=len(sampled_rows),
                n_both_answered=n_both,
                n_primary_only=n_primary_only,
                n_audit_only=n_audit_only,
                n_agree=n_agree,
                exact_agreement=exact,
                cohens_kappa=kappa,
                disagreements=disagreements,
                confusion=confusion,
            )

        by_audit[audit_name] = AuditAgreementReport(
            audit_name=audit_name,
            n_audited_rows=len(sampled_rows),
            questions=q_reports,
        )

    return AgreementReport(by_audit=by_audit)
