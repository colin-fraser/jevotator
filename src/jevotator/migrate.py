"""Utility for migrating single-question files into a multi-question Markdown bank."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .errors import QuestionParseError
from .question import Question, QuestionIndex, parse_questions


def _dump_yaml_block(data: Mapping[str, Any]) -> str:
    return yaml.safe_dump(
        dict(data),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")


def _format_blockquote(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        if line.strip():
            out_lines.append(f"> {line}")
        else:
            out_lines.append(">")
    return "\n".join(out_lines)


def _format_choice(label: str, desc: str, bold: bool) -> str:
    styled = f"**{label}**" if bold else label
    paras = desc.split("\n\n")
    first_lines = paras[0].splitlines()
    lines = [f"- {styled}: {first_lines[0]}"]
    for extra in first_lines[1:]:
        lines.append(f"  {extra}")
    for para in paras[1:]:
        lines.append("")
        for pline in para.splitlines():
            lines.append(f"  {pline}")
    return "\n".join(lines)


def questions_to_markdown(
    questions: QuestionIndex | Sequence[Question],
    *,
    title: str | None = None,
    bold_choices: bool = True,
    verify: bool = True,
) -> str:
    """Serialize a QuestionIndex (or sequence of Questions) into a multi-question Markdown bank.

    Lifts defaults/state shared by all questions into file-level YAML frontmatter and
    optionally verifies lossless round-trip equivalence (including identical content hashes
    for 100% cache preservation).
    """
    q_list: list[Question] = (
        [questions[k] for k in sorted(questions.keys())]
        if isinstance(questions, QuestionIndex)
        else list(questions)
    )
    if not q_list:
        raise QuestionParseError("Cannot migrate an empty question index")

    # Lift defaults identical across ALL questions into file-level frontmatter.
    shared_defaults: dict[str, Any] = {}
    first_defaults = q_list[0].defaults
    for k, v in first_defaults.items():
        if all(k in q.defaults and q.defaults[k] == v for q in q_list[1:]):
            shared_defaults[k] = v

    # Lift state_keys identical across ALL questions (when non-None) into file-level frontmatter.
    shared_state: tuple[str, ...] | None = None
    if q_list[0].state_keys is not None and all(q.state_keys == q_list[0].state_keys for q in q_list[1:]):
        shared_state = q_list[0].state_keys

    parts: list[str] = []

    file_meta: dict[str, Any] = {}
    if shared_defaults:
        file_meta["defaults"] = shared_defaults
    if shared_state is not None:
        file_meta["state"] = list(shared_state)

    if file_meta:
        parts.append("---\n" + _dump_yaml_block(file_meta) + "\n---")

    if title:
        parts.append(f"# {title}")

    for q in q_list:
        sec: list[str] = []
        heading = f"## {q.id}" if q.kind == "choice" else f"## {q.id} [{q.kind}]"
        sec.append(heading)

        if q.description:
            sec.append("")
            sec.append(_format_blockquote(q.description))

        sec_meta: dict[str, Any] = {}
        extra_defaults = {
            k: v
            for k, v in q.defaults.items()
            if k not in shared_defaults or shared_defaults[k] != v
        }
        if extra_defaults:
            sec_meta["defaults"] = extra_defaults
        if q.state_keys is not None and q.state_keys != shared_state:
            sec_meta["state"] = list(q.state_keys)
        if q.kind == "json" and q.schema is not None:
            sec_meta["schema"] = q.schema

        if sec_meta:
            sec.append("")
            sec.append("```yaml\n" + _dump_yaml_block(sec_meta) + "\n```")

        sec.append("")
        sec.append(q.instructions)

        if q.kind == "choice":
            sec.append("")
            for label, desc in q.choices.items():
                sec.append(_format_choice(label, desc, bold=bold_choices))

        parts.append("\n".join(sec))

    markdown = "\n\n".join(parts) + "\n"

    if verify:
        _verify_roundtrip(q_list, markdown)

    return markdown


def _verify_roundtrip(originals: Sequence[Question], markdown: str) -> None:
    reparsed = parse_questions(markdown)
    if len(reparsed) != len(originals):
        raise QuestionParseError(
            f"Migration verification failed: expected {len(originals)} questions, "
            f"reparsed {len(reparsed)}"
        )

    for orig, new in zip(originals, reparsed):
        if orig.id != new.id or orig.kind != new.kind:
            raise QuestionParseError(
                f"Migration verification failed for {orig.id!r}: id/kind mismatch "
                f"({orig.id}/{orig.kind} vs {new.id}/{new.kind})"
            )
        if orig.instructions != new.instructions or orig.choices != new.choices:
            raise QuestionParseError(
                f"Migration verification failed for {orig.id!r}: instructions or choices changed"
            )
        if orig.schema != new.schema or orig.defaults != new.defaults:
            raise QuestionParseError(
                f"Migration verification failed for {orig.id!r}: schema or defaults changed"
            )
        if orig.description != new.description:
            raise QuestionParseError(
                f"Migration verification failed for {orig.id!r}: description changed"
            )
        # Verify identical RenderedQuestion.sha using dummy values for any required params.
        dummy = {p: f"<{p}>" for p in orig.params}
        if orig.render(dummy).sha != new.render(dummy).sha:
            raise QuestionParseError(
                f"Migration verification failed for {orig.id!r}: content hash changed "
                f"(would invalidate cache)"
            )


def migrate_questions(
    source: str | Path,
    output: str | Path | None = None,
    *,
    title: str | None = None,
    bold_choices: bool = True,
    overwrite: bool = False,
    verify: bool = True,
) -> tuple[str, int]:
    """Migrate questions from a directory (or file) into a single Markdown question bank.

    Returns `(markdown_text, n_questions)`. If `output` is given, writes it to disk.
    """
    index = QuestionIndex.from_path(source)
    markdown = questions_to_markdown(
        index,
        title=title,
        bold_choices=bold_choices,
        verify=verify,
    )
    if output is not None:
        out_path = Path(output)
        if out_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output file already exists: {out_path} (pass overwrite=True / --overwrite to replace)"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    return markdown, len(index)
