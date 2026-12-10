"""Tests for Question DSL parsing, parameterization, and QuestionIndex."""

from pathlib import Path

import pytest

from jevotator import MissingParameterError, QuestionIndex, QuestionParseError, parse_question


def test_parse_minimal_question():
    text = """
Does `sentence` contain a metaphor?

- yes: Uses figurative language: e.g. "time is a thief".
- no: Uses strictly literal language,
  even if descriptive.
"""
    q = parse_question(text, "metaphor")
    assert q.id == "metaphor"
    assert q.instructions == "Does `sentence` contain a metaphor?"
    assert list(q.choices.keys()) == ["yes", "no"]
    assert q.choices["yes"] == 'Uses figurative language: e.g. "time is a thief".'
    assert q.choices["no"] == "Uses strictly literal language, even if descriptive."
    assert q.params == ()


def test_parse_frontmatter_and_parameterization():
    text = """---
defaults:
  unit: sentence
state: [preceding_text, sentence]
description: Scope subject dimension
---
What is the assertion in `{{unit}}` about regarding {{topic}}?

- particular: About a particular {{unit}} referent.
  Second line of paragraph 1.

  Second paragraph for particular.
- generic: About kinds or ideas in general.
"""
    q = parse_question(text, "subject")
    assert q.defaults == {"unit": "sentence"}
    assert q.state_keys == ("preceding_text", "sentence")
    assert q.params == ("unit", "topic")
    assert q.required_params == ("topic",)

    r1 = q.render({"topic": "trust"})
    assert "in `sentence` about regarding trust?" in r1.instructions
    assert "About a particular sentence referent. Second line of paragraph 1.\n\nSecond paragraph for particular." == r1.choices["particular"]

    r2 = q.render({"unit": "paragraph", "topic": "trust"})
    assert r1.sha != r2.sha

    # Empty string is a valid parameter value (e.g., empty preceding_text)
    r3 = q.render({"topic": ""})
    assert "regarding ?" in r3.instructions

    with pytest.raises(MissingParameterError):
        q.render({})


def test_parse_errors():
    with pytest.raises(QuestionParseError):
        parse_question("- a: only choices\n- b: no instructions", "bad1")

    with pytest.raises(QuestionParseError):
        parse_question("Only one choice?\n\n- only: one", "bad2")

    with pytest.raises(QuestionParseError):
        parse_question("Dup?\n\n- a: first\n- a: second", "bad3")

    with pytest.raises(QuestionParseError):
        parse_question("Bad indent?\n\n- a: first\nunindented stray line\n- b: second", "bad4")

    with pytest.raises(QuestionParseError):
        parse_question("---\ndefaults:\n  a: 1\nNo closing fence", "bad5")


def test_question_index_from_dir(tmp_path: Path):
    (tmp_path / "q1.txt").write_text("Ask q1?\n\n- a: A\n- b: B\n", encoding="utf-8")
    sub = tmp_path / "scope"
    sub.mkdir()
    (sub / "subject.q").write_text("Ask subject?\n\n- x: X\n- y: Y\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Not a question\n", encoding="utf-8")
    (tmp_path / ".hidden.txt").write_text("Hidden?\n\n- a: A\n- b: B\n", encoding="utf-8")

    idx = QuestionIndex.from_dir(tmp_path)
    assert sorted(idx.keys()) == ["q1", "scope/subject"]
    assert idx["scope/subject"].choice_names == ("x", "y")

    # Duplicate stem across extensions fails loudly
    (tmp_path / "q1.md").write_text("Dup?\n\n- a: A\n- b: B\n", encoding="utf-8")
    with pytest.raises(QuestionParseError):
        QuestionIndex.from_dir(tmp_path)
