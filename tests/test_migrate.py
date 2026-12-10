"""Tests for migrating single-question files into a multi-question Markdown bank with 100% cache preservation."""

from pathlib import Path

import pytest

from jevotator import (
    QuestionIndex,
    annotate,
    migrate_questions,
)
from jevotator.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_migrate_examples_dir_preserves_100_percent_of_cache(tmp_path: Path):
    cache_path = tmp_path / "cache.jsonl"
    migrated_md = tmp_path / "migrated.md"

    # 1. Run battery against the single-question directory to populate cache.
    res_before = annotate(
        battery=EXAMPLES / "batteries" / "scope.yaml",
        questions=EXAMPLES / "questions",
        data=EXAMPLES / "sample.csv",
        backend="mock",
        cache=cache_path,
    )
    assert res_before.total_api_calls > 0

    # 2. Migrate examples/questions/ -> single Markdown file (with built-in round-trip SHA check).
    md_text, count = migrate_questions(
        EXAMPLES / "questions",
        output=migrated_md,
        title="Scope & Reframe",
    )
    assert count == 7
    assert "# Scope & Reframe" in md_text
    # Shared default `unit: sentence` was lifted to file-level frontmatter!
    assert "unit: sentence" in md_text.split("## ", 1)[0]

    # 3. Re-run the exact same battery against the migrated Markdown file using the SAME cache:
    # MUST be 0 API calls (100% cache hit!).
    res_after = annotate(
        battery=EXAMPLES / "batteries" / "scope.yaml",
        questions=migrated_md,
        data=EXAMPLES / "sample.csv",
        backend="mock",
        cache=cache_path,
    )
    assert res_after.total_api_calls == 0
    assert res_after.total_cache_hits > 0
    assert res_after.to_nested_records() == res_before.to_nested_records()


def test_migrate_handles_subdirs_descriptions_multiline_choices_and_mixed_types(tmp_path: Path):
    qdir = tmp_path / "questions"
    (qdir / "scope").mkdir(parents=True)

    (qdir / "scope" / "subject.txt").write_text(
        """---
defaults:
  unit: sentence
  extra: foo
state: [preceding_text, sentence]
description: |
  Tracks whether the claim is grounded.

  Second paragraph of human note.
---
What is `{{unit}}` about ({{extra}})?

- particular: First paragraph of particular.

  Second paragraph of particular.
- abstraction: An abstract idea.
""",
        encoding="utf-8",
    )
    (qdir / "note.txt").write_text(
        """---
type: text
defaults:
  unit: sentence
state: [preceding_text, sentence]
---
Explain `{{unit}}` briefly.
""",
        encoding="utf-8",
    )
    (qdir / "extract.txt").write_text(
        """---
type: json
defaults:
  unit: sentence
state: [preceding_text, sentence]
fields:
  topic: string
  tags: [string]
---
Extract topic and tags from `{{unit}}`.
""",
        encoding="utf-8",
    )

    out_md = tmp_path / "bank.md"
    md, n = migrate_questions(qdir, output=out_md)
    assert n == 3
    assert "## scope/subject" in md
    assert "## note [text]" in md
    assert "## extract [json]" in md

    orig_idx = QuestionIndex.from_dir(qdir)
    new_idx = QuestionIndex.from_file(out_md)
    assert sorted(orig_idx.keys()) == sorted(new_idx.keys())
    for qid in orig_idx:
        o, r = orig_idx[qid], new_idx[qid]
        assert o.kind == r.kind
        assert o.instructions == r.instructions
        assert o.choices == r.choices
        assert o.schema == r.schema
        assert o.defaults == r.defaults
        assert o.state_keys == r.state_keys
        assert o.description == r.description
        assert o.render().sha == r.render().sha

    # Refuses overwrite by default; succeeds with overwrite=True
    with pytest.raises(FileExistsError):
        migrate_questions(qdir, output=out_md)
    migrate_questions(qdir, output=out_md, overwrite=True, bold_choices=False)
    assert "- particular:" in out_md.read_text(encoding="utf-8")


def test_cli_migrate_stdout_and_file(tmp_path: Path, capsys):
    assert main(["migrate", str(EXAMPLES / "questions"), "--plain-choices"]) == 0
    stdout = capsys.readouterr().out
    assert "## has_assertion" in stdout
    assert "- yes:" in stdout

    out_file = tmp_path / "out.md"
    assert main(["migrate", str(EXAMPLES / "questions"), "-o", str(out_file)]) == 0
    err = capsys.readouterr().err
    assert "Migrated 7 question(s)" in err
    assert "100% hash-identical" in err
    assert out_file.exists()

    # Without --overwrite, second write fails cleanly
    assert main(["migrate", str(EXAMPLES / "questions"), "-o", str(out_file)]) == 1
    assert "already exists" in capsys.readouterr().err
