"""Tests for multi-question Markdown files (`## <id>` sections, bold/backtick labels, namespaces)."""

from pathlib import Path

import pytest

from jevotator import (
    QuestionIndex,
    QuestionParseError,
    annotate,
    parse_questions,
)
from jevotator.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_parse_multi_question_markdown_with_all_types_and_inheritance():
    md = """---
defaults:
  unit: sentence
state: [preceding_text, sentence]
---
# My Rubric

Introductory notes ignored by parser.

## has_assertion

Does `{{unit}}` make an assertion?

### Quick tip
Read `{{unit}}` in context.

- **yes**: Makes a claim.
- `no`: Question or fragment.

## explain [text]

Explain the move in `{{unit}}`:
```
## not_a_heading_inside_code_block
```
- mention X
- mention Y

## extract [json]
```yaml
defaults:
  unit: clause
fields:
  ordinary: string
  grander: string
```

Extract the pair from `{{unit}}`.
"""
    qs = parse_questions(md)
    assert [q.id for q in qs] == ["has_assertion", "explain", "extract"]

    q0, q1, q2 = qs
    assert q0.kind == "choice"
    assert list(q0.choices.keys()) == ["yes", "no"]
    assert q0.defaults == {"unit": "sentence"}
    assert q0.state_keys == ("preceding_text", "sentence")
    assert "### Quick tip" in q0.instructions

    assert q1.kind == "text"
    assert q1.defaults == {"unit": "sentence"}
    assert "## not_a_heading_inside_code_block" in q1.instructions
    assert "- mention X" in q1.instructions

    assert q2.kind == "json"
    assert q2.defaults == {"unit": "clause"}  # section overrides file default
    assert q2.state_keys == ("preceding_text", "sentence")  # inherited
    assert q2.schema["required"] == ["ordinary", "grander"]


def test_markdown_namespaces_and_directory_mixing(tmp_path: Path):
    # Top-level multi-question .md with namespace: true -> uses stem ("scope/...")
    (tmp_path / "scope.md").write_text(
        """---
namespace: true
---
## subject

Subject?

- a: A
- b: B
""",
        encoding="utf-8",
    )
    # Multi-question .md with custom namespace string
    (tmp_path / "extra.md").write_text(
        """---
namespace: custom
---
## tone

Tone?

- warm: Warm
- cold: Cold
""",
        encoding="utf-8",
    )
    # Nested directory without frontmatter namespace -> inherits subdir name
    sub = tmp_path / "rhetoric"
    sub.mkdir()
    (sub / "bank.md").write_text(
        "## reframe\n\nReframe?\n\n- yes: Yes\n- no: No\n",
        encoding="utf-8",
    )
    # Single-question .md (no ## headings) still works as before!
    (tmp_path / "solo.md").write_text(
        "Solo question?\n\n- **x**: X\n- **y**: Y\n",
        encoding="utf-8",
    )

    idx = QuestionIndex.from_dir(tmp_path)
    assert sorted(idx.keys()) == ["custom/tone", "rhetoric/reframe", "scope/subject", "solo"]
    assert idx["solo"].choice_names == ("x", "y")

    # Duplicate ID across two files fails loudly
    (tmp_path / "dup.md").write_text("## solo\n\nDup?\n\n- a: A\n- b: B\n", encoding="utf-8")
    with pytest.raises(QuestionParseError, match="Duplicate question ID 'solo'"):
        QuestionIndex.from_dir(tmp_path)


def test_markdown_error_cases():
    # Conflicting heading [text] vs YAML block type: json
    bad = "## q1 [text]\n```yaml\ntype: json\n```\nHi.\n"
    with pytest.raises(QuestionParseError, match="conflicts"):
        parse_questions(bad)

    # Duplicate section ID within same file
    dup = "## q1\n\nA?\n\n- x: X\n- y: Y\n\n## q1\n\nB?\n\n- x: X\n- y: Y\n"
    with pytest.raises(QuestionParseError, match="duplicate question ID"):
        parse_questions(dup)


def test_blockquote_descriptions_excluded_from_prompt_and_cache_hash():
    md_v1 = """## has_assertion

> Human-only rationale explaining why we gate on assertions first.
> Second line of context.

Does `sentence` make an assertion?
> This later blockquote is an example inside the prompt and MUST be kept.

- **yes**: Makes a claim.
- **no**: No claim.

## extract [json]

> Note placed BEFORE the yaml config block.

```yaml
fields:
  claim: string
```

Extract the claim from `sentence`.
"""
    md_v2 = md_v1.replace("Second line of context.", "Completely rewritten human note.")

    q1, q_ext = parse_questions(md_v1)
    q1_v2, _ = parse_questions(md_v2)

    assert q1.description == "Human-only rationale explaining why we gate on assertions first. Second line of context."
    assert "Human-only rationale" not in q1.instructions
    assert "> This later blockquote is an example inside the prompt and MUST be kept." in q1.instructions
    # Editing human description must NOT change the rendered question or cache hash!
    assert q1.render().instructions == q1_v2.render().instructions
    assert q1.render().sha == q1_v2.render().sha

    # Blockquote placed before ```yaml block also works cleanly
    assert q_ext.kind == "json"
    assert q_ext.description == "Note placed BEFORE the yaml config block."
    assert q_ext.instructions == "Extract the claim from `sentence`."
    assert q_ext.schema["required"] == ["claim"]

    # Both metadata description AND leading '>' blockquote raises a clear error
    both_md = """## q1
```yaml
description: From yaml
```
> From blockquote

Ask?

- a: A
- b: B
"""
    with pytest.raises(QuestionParseError, match="not both"):
        parse_questions(both_md)


def test_single_file_markdown_bank_end_to_end_and_cli(capsys):
    md_bank = EXAMPLES / "questions.md"
    idx = QuestionIndex.from_path(md_bank)
    assert sorted(idx.keys()) == [
        "claim",
        "contestability",
        "explain_reframe",
        "extract_reframe",
        "has_assertion",
        "reframe",
        "subject",
    ]

    res = annotate(
        battery=EXAMPLES / "batteries" / "hybrid.yaml",
        questions=md_bank,
        data=EXAMPLES / "sample.csv",
        backend="mock",
        cache=None,
    )
    assert len(res.items) == 4

    assert main(["questions", "-q", str(md_bank)]) == 0
    out = capsys.readouterr().out
    assert "explain_reframe  type=text" in out
    assert "extract_reframe  type=json" in out

    assert (
        main(
            [
                "validate",
                str(EXAMPLES / "batteries" / "hybrid.yaml"),
                "-q",
                str(md_bank),
                "-i",
                str(EXAMPLES / "sample.csv"),
            ]
        )
        == 0
    )
    assert "OK:" in capsys.readouterr().out
