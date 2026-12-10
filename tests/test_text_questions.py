"""Tests for free-text (type: text) questions across DSL, validation, ChatBackend, cache, and chaining."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jevotator import (
    AnswerCache,
    Battery,
    BatteryValidationError,
    ChatBackend,
    MockBackend,
    QuestionIndex,
    QuestionParseError,
    Runner,
    parse_question,
)


def test_parse_free_text_question_preserves_bullets_and_params():
    raw = """---
type: text
defaults:
  unit: sentence
---
Explain the rhetorical move in `{{unit}}`:
- mention the ordinary reading
- mention the grander replacement
"""
    q = parse_question(raw, "explain")
    assert q.kind == "text"
    assert q.choices == {}
    assert q.params == ("unit",)
    assert "- mention the ordinary reading" in q.instructions

    r1 = q.render()
    assert r1.kind == "text"
    assert "in `sentence`" in r1.instructions
    r2 = q.render({"unit": "paragraph"})
    assert r1.sha != r2.sha

    with pytest.raises(QuestionParseError, match="frontmatter 'type'"):
        parse_question("---\ntype: bogus\n---\nHello?", "bad")

    with pytest.raises(QuestionParseError, match="empty"):
        parse_question("---\ntype: text\n---\n   \n", "empty")


def test_chat_backend_mixed_choice_and_free_text_wave():
    q_choice = parse_question("Is it figurative?\n\n- yes: Yes\n- no: No", "fig").render()
    q_text = parse_question("---\ntype: text\n---\nExplain why in one line.", "why").render()

    be = ChatBackend(model="openai/gpt-4.1-mini", api_key="test-key", reasoning=True)
    assert "text" in be.supported_question_types

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "fig": {"reason": "Uses architectural metaphor.", "choice": "yes"},
                            "why": "Trust is likened to physical architecture.",
                        }
                    )
                }
            }
        ],
        "usage": {"cost": 0.0003},
    }

    with patch.object(be._session, "post", return_value=mock_resp) as post:
        res = be.decide({"sentence": "Trust is architecture."}, {"fig": q_choice, "why": q_text})

    schema = post.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["fig"]["required"] == ["reason", "choice"]
    assert schema["properties"]["why"] == {"type": "string"}

    assert res.answers["fig"].choice == "yes"
    assert res.answers["why"].text == "Trust is likened to physical architecture."
    assert res.answers["why"].value == "Trust is likened to physical architecture."
    assert res.answers["why"].choice is None


def test_validation_blocks_text_on_decisions_and_label_branches_on_text():
    idx = QuestionIndex(
        {
            "explain": parse_question("---\ntype: text\n---\nExplain `sentence`.", "explain"),
            "follow": parse_question("Follow?\n\n- a: A\n- b: B", "follow"),
        }
    )

    # Jev / Decisions backend does not support free-text questions
    bat_jev = Battery.from_yaml_str("backend: jev\nquestions:\n  - explain\n")
    with pytest.raises(BatteryValidationError, match="type 'text'.*not supported by backend 'jev'"):
        Runner(bat_jev, idx).validate([{"sentence": "Hi."}])

    # Label trigger on free-text question is rejected
    bat_bad_branch = Battery.from_yaml_str(
        "backend: chat\nmodel: openai/gpt-4.1-mini\nquestions:\n  - explain:\n      yes: follow\n"
    )
    with pytest.raises(BatteryValidationError, match="cannot match choice labels"):
        Runner(bat_bad_branch, idx).validate([{"sentence": "Hi."}])

    # Unconditional '*' chaining from a free-text question into a choice question is allowed!
    bat_chain = Battery.from_yaml_str(
        """
annotators:
  writer: { backend: chat, model: openai/gpt-4.1-mini }
  scorer: { backend: jev, model: typesafe/jev-1.13 }
questions:
  - question: explain
    annotator: writer
    then:
      "*":
        question: follow
        annotator: scorer
"""
    )
    Runner(bat_chain, idx).validate([{"sentence": "Hi."}])


def test_free_text_chaining_via_answers_param_cache_and_flat_csv(tmp_path: Path):
    idx = QuestionIndex(
        {
            "extract": parse_question("---\ntype: text\n---\nExtract the core claim from `sentence`.", "extract"),
            "rate": parse_question(
                "Rate this extracted claim: {{answers.extract}}\n\n- strong: Strong\n- weak: Weak",
                "rate",
            ),
        }
    )
    bat = Battery.from_yaml_str(
        """
questions:
  - extract:
      "*": rate
"""
    )

    seen_prompts: list[str] = []

    def resolver(_state, alias, rq):
        seen_prompts.append(rq.instructions)
        if alias == "extract":
            return "Trust is the foundation of society."
        return "strong"

    cache_path = tmp_path / "text_cache.jsonl"
    be = MockBackend(resolver=resolver)
    runner = Runner(bat, idx, backend=be, cache=cache_path)
    res = runner.run([{"sentence": "Trust matters a lot."}])

    assert seen_prompts[1] == "Rate this extracted claim: Trust is the foundation of society."
    assert res.items[0].answers["extract"].text == "Trust is the foundation of society."
    assert res.items[0].answers["rate"].choice == "strong"

    # Flat rows put text directly in `<alias>` with no `p_extract_*` columns
    flat = res.to_flat_rows(include_probabilities=True)
    assert flat[0]["extract"] == "Trust is the foundation of society."
    assert not any(k.startswith("p_extract_") for k in flat[0])
    assert flat[0]["rate"] == "strong"
    assert "p_rate_strong" in flat[0]

    # Nested records serialize text cleanly as {"text": "..."}
    nested = res.to_nested_records()
    assert nested[0]["answers"]["extract"] == {"text": "Trust is the foundation of society."}

    # Reload cache from disk -> 0 API calls on re-run!
    reloaded = AnswerCache(cache_path)
    res2 = Runner(bat, idx, backend=MockBackend(resolver=resolver), cache=reloaded).run(
        [{"sentence": "Trust matters a lot."}]
    )
    assert res2.total_api_calls == 0
    assert res2.total_cache_hits == 2
    assert res2.items[0].answers["extract"].text == "Trust is the foundation of society."
