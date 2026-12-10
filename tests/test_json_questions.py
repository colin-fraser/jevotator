"""Tests for structured JSON questions (`type: json` with `schema:` or `fields:`)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jevotator import (
    AnswerCache,
    BackendError,
    Battery,
    BatteryValidationError,
    ChatBackend,
    MockBackend,
    QuestionIndex,
    QuestionParseError,
    Runner,
    parse_question,
)


def test_parse_json_question_fields_shorthand_and_full_schema():
    raw_fields = """---
type: json
fields:
  ordinary_reading: string
  grander_reading: { type: string, description: "The replacement in {{unit}}" }
  phrases: [string]
  score: integer
defaults:
  unit: sentence
---
Extract the reframe structure from `{{unit}}`.
"""
    q = parse_question(raw_fields, "extract")
    assert q.kind == "json"
    assert q.params == ("unit",)
    assert q.schema == {
        "type": "object",
        "properties": {
            "ordinary_reading": {"type": "string"},
            "grander_reading": {"type": "string", "description": "The replacement in {{unit}}"},
            "phrases": {"type": "array", "items": {"type": "string"}},
            "score": {"type": "integer"},
        },
        "required": ["ordinary_reading", "grander_reading", "phrases", "score"],
        "additionalProperties": False,
    }

    r1 = q.render()
    assert r1.schema["properties"]["grander_reading"]["description"] == "The replacement in sentence"
    r2 = q.render({"unit": "paragraph"})
    assert r1.sha != r2.sha

    # Full JSON Schema form
    raw_schema = """---
type: json
schema:
  type: object
  properties:
    items:
      type: array
      items:
        type: object
        properties:
          name: { type: string }
          kind: { type: string, enum: [person, place] }
---
List entities.
"""
    q_full = parse_question(raw_schema, "entities")
    assert q_full.kind == "json"
    assert q_full.schema["properties"]["items"]["type"] == "array"

    # Errors
    with pytest.raises(QuestionParseError, match="only valid when type is 'json'"):
        parse_question("---\nfields:\n  a: string\n---\nAsk?\n\n- x: X\n- y: Y", "bad1")
    with pytest.raises(QuestionParseError, match="not both"):
        parse_question("---\ntype: json\nschema: {type: object}\nfields:\n  a: string\n---\nHi", "bad2")


def test_chat_backend_strict_json_schema_embedding_and_validation():
    q_json = parse_question(
        """---
type: json
schema:
  type: object
  properties:
    ordinary: { type: string }
    grander:  { type: string }
    tags:
      type: array
      items: { type: string }
---
Extract ordinary and grander readings.
""",
        "extract",
    ).render()
    q_choice = parse_question("Is it figurative?\n\n- yes: Yes\n- no: No", "fig").render()

    be = ChatBackend(model="openai/gpt-4.1-mini", api_key="k")
    assert "json" in be.supported_question_types

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "extract": {
                                "ordinary": "a feeling",
                                "grander": "the architecture of human connection",
                                "tags": ["metaphor", "trust"],
                            },
                            "fig": "yes",
                        }
                    )
                }
            }
        ],
        "usage": {"cost": 0.0004},
    }

    with patch.object(be._session, "post", return_value=mock_resp) as post:
        res = be.decide({"sentence": "Trust isn't just a feeling..."}, {"extract": q_json, "fig": q_choice})

    rf = post.call_args.kwargs["json"]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True
    # _strictify_schema automatically fills `required` and `additionalProperties: false`
    ext_schema = rf["json_schema"]["schema"]["properties"]["extract"]
    assert ext_schema["additionalProperties"] is False
    assert set(ext_schema["required"]) == {"ordinary", "grander", "tags"}
    assert rf["json_schema"]["schema"]["properties"]["fig"] == {"type": "string", "enum": ["yes", "no"]}

    assert res.answers["extract"].data == {
        "ordinary": "a feeling",
        "grander": "the architecture of human connection",
        "tags": ["metaphor", "trust"],
    }
    assert res.answers["fig"].choice == "yes"

    # Malformed type from non-strict model is caught by built-in validator
    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "extract": {"ordinary": "ok", "grander": "ok", "tags": "not-a-list"},
                            "fig": "yes",
                        }
                    )
                }
            }
        ]
    }
    with patch.object(be._session, "post", return_value=bad_resp):
        with pytest.raises(BackendError, match="expected JSON type 'array'"):
            be.decide({"sentence": "hi"}, {"extract": q_json, "fig": q_choice})


def test_chat_backend_unconstrained_json_uses_json_object_mode():
    q_free = parse_question("---\ntype: json\n---\nReturn any relevant metadata as JSON.", "meta").render()
    be = ChatBackend(model="openai/gpt-4.1-mini", api_key="k", response_format="auto")

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"meta": {"tone": "solemn", "words": 12}}'}}]
    }
    with patch.object(be._session, "post", return_value=mock_resp) as post:
        res = be.decide({"sentence": "Hi."}, {"meta": q_free})

    assert post.call_args.kwargs["json"]["response_format"] == {"type": "json_object"}
    assert res.answers["meta"].data == {"tone": "solemn", "words": 12}


def test_json_chaining_field_interpolation_cache_and_validation(tmp_path: Path):
    idx = QuestionIndex(
        {
            "extract": parse_question(
                """---
type: json
fields:
  ordinary: string
  grander: string
---
Extract ordinary and grander readings from `sentence`.
""",
                "extract",
            ),
            "judge_grander": parse_question(
                "Is '{{answers.extract.grander}}' grandiose?\n\n- yes: Yes\n- no: No",
                "judge_grander",
            ),
            "bad_field_ref": parse_question(
                "Check '{{answers.extract.nonexistent}}'?\n\n- yes: Yes\n- no: No",
                "bad_field_ref",
            ),
        }
    )

    # Validation catches referencing a non-existent schema field on ancestor JSON question
    bat_bad_field = Battery.from_yaml_str("backend: mock\nquestions:\n  - extract:\n      '*': bad_field_ref\n")
    with pytest.raises(BatteryValidationError, match="answers.extract.nonexistent"):
        Runner(bat_bad_field, idx).validate([{"sentence": "Hi."}])

    # Validation catches type: json on Jev backend
    bat_jev = Battery.from_yaml_str("backend: jev\nquestions:\n  - extract\n")
    with pytest.raises(BatteryValidationError, match="type 'json'.*not supported by backend 'jev'"):
        Runner(bat_jev, idx).validate([{"sentence": "Hi."}])

    # End-to-end chaining: Wave 1 JSON extraction -> Wave 2 classifies extracted field!
    bat = Battery.from_yaml_str("questions:\n  - extract:\n      '*': judge_grander\n")
    seen_prompts: list[str] = []

    def resolver(_state, alias, rq):
        seen_prompts.append(rq.instructions)
        if alias == "extract":
            return {"ordinary": "exercise", "grander": "meditation"}
        return "yes"

    cache_path = tmp_path / "json_cache.jsonl"
    res = Runner(bat, idx, backend=MockBackend(resolver=resolver), cache=cache_path).run(
        [{"sentence": "Running isn't just exercise; it's meditation."}]
    )

    assert seen_prompts[1] == "Is 'meditation' grandiose?"
    assert res.items[0].answers["extract"].data == {"ordinary": "exercise", "grander": "meditation"}
    assert res.items[0].answers["judge_grander"].choice == "yes"

    # Flat CSV serializes JSON cleanly as a JSON string in `<alias>`, no `p_extract_*` columns
    flat = res.to_flat_rows()
    assert json.loads(flat[0]["extract"]) == {"ordinary": "exercise", "grander": "meditation"}
    assert not any(k.startswith("p_extract_") for k in flat[0])

    # Nested JSON keeps real structured dict under `data`
    nested = res.to_nested_records()
    assert nested[0]["answers"]["extract"] == {"data": {"ordinary": "exercise", "grander": "meditation"}}

    # Cache round-trip from disk -> 0 API calls
    res2 = Runner(bat, idx, backend=MockBackend(resolver=resolver), cache=AnswerCache(cache_path)).run(
        [{"sentence": "Running isn't just exercise; it's meditation."}]
    )
    assert res2.total_api_calls == 0
    assert res2.items[0].answers["extract"].data == {"ordinary": "exercise", "grander": "meditation"}
