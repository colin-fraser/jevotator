"""Tests for pure-YAML `case:` branching on structured JSON questions (`type: json`)."""

import json
from pathlib import Path

import pytest

from jevotator import (
    AnswerCache,
    Battery,
    BatteryValidationError,
    MockBackend,
    QuestionIndex,
    Runner,
    TriggerParseError,
    parse_field_matcher,
    parse_question,
)
from jevotator.cli import main
from jevotator.trigger import parse_field_path, resolve_field_path


# ---------------------------------------------------------------------------
# FieldMatcher & field path parsing/evaluation
# ---------------------------------------------------------------------------


def test_field_path_parsing_and_resolution():
    data = {
        "kind": "factual",
        "speaker": None,
        "meta": {"verified": True, "role": "expert"},
        "items": [{"name": "a", "score": 2}, {"name": "b", "score": 5}],
    }
    assert parse_field_path("kind") == ("kind",)
    assert parse_field_path("meta.verified") == ("meta", "verified")
    assert parse_field_path("items[0].name") == ("items", 0, "name")
    assert parse_field_path("items[-1].score") == ("items", -1, "score")
    assert parse_field_path("$") == ()
    assert parse_field_path("$[0]") == (0,)
    assert parse_field_path("$.meta.role") == ("meta", "role")

    assert resolve_field_path(data, ("kind",)) == "factual"
    assert resolve_field_path(data, ("meta", "verified")) is True
    assert resolve_field_path(data, ("items", 0, "name")) == "a"
    assert resolve_field_path(data, ("items", -1, "score")) == 5
    # Missing optional key on dict resolves to None
    assert resolve_field_path(data, ("missing",)) is None
    # Traversing through None or out-of-bounds index yields _MISSING (never matches non-always)
    m_missing = resolve_field_path(data, ("speaker", "name"))
    assert not parse_field_matcher("!Alice").matches(m_missing)
    assert not parse_field_matcher(None).matches(m_missing)
    assert parse_field_matcher("*").matches(m_missing)
    m_oob = resolve_field_path(data, ("items", 99, "name"))
    assert not parse_field_matcher("!a").matches(m_oob)

    for bad_path in ["", "   ", "meta.", "items[", "items[abc]", "123bad", "items[0]bad"]:
        with pytest.raises(TriggerParseError):
            parse_field_path(bad_path)


def test_field_matcher_scalars_unions_negation_and_bool_safety():
    # Exact scalars
    assert parse_field_matcher(True).matches(True)
    assert not parse_field_matcher(True).matches(1)  # JSON bool != int!
    assert not parse_field_matcher(False).matches(0)
    assert not parse_field_matcher(1).matches(True)
    assert parse_field_matcher(3).matches(3)
    assert parse_field_matcher(3).matches(3.0)
    assert not parse_field_matcher(3).matches("3")
    assert parse_field_matcher(None).matches(None)
    assert not parse_field_matcher(None).matches("")
    assert parse_field_matcher("factual").matches("factual")
    assert not parse_field_matcher("factual").matches("normative")

    # Unions (pipe syntax & YAML list)
    m_pipe = parse_field_matcher("factual | normative")
    assert m_pipe.matches("factual")
    assert m_pipe.matches("normative")
    assert not m_pipe.matches("none")

    m_list = parse_field_matcher(["factual", "normative"])
    assert m_list.matches("factual")
    assert not m_list.matches("none")

    m_num_pipe = parse_field_matcher("1 | 2 | 3")
    assert m_num_pipe.matches(2)
    assert not m_num_pipe.matches(True)

    # Negation
    assert parse_field_matcher("!none").matches("factual")
    assert not parse_field_matcher("!none").matches("none")
    assert parse_field_matcher("!null").matches("anything")
    assert parse_field_matcher("!null").matches(False)
    assert parse_field_matcher("!null").matches(0)
    assert not parse_field_matcher("!null").matches(None)
    assert parse_field_matcher("!true").matches(False)
    assert not parse_field_matcher("!true").matches(True)
    assert parse_field_matcher("!(none | other)").matches("factual")
    assert not parse_field_matcher("!(none | other)").matches("none")
    assert not parse_field_matcher("!(none | other)").matches("other")

    # Quoted string escape hatch (matching literal "empty" / "nonempty" / "*")
    assert parse_field_matcher('"empty"').matches("empty")
    assert not parse_field_matcher('"empty"').matches([])
    assert parse_field_matcher("'*'").matches("*")
    assert not parse_field_matcher("'*'").matches("other")

    # Wildcard
    assert parse_field_matcher("*").matches(None)
    assert parse_field_matcher("always").matches(123)


def test_field_matcher_comparisons_length_emptiness_and_contains():
    # Numeric comparators
    assert parse_field_matcher(">= 0.7").matches(0.7)
    assert parse_field_matcher(">= 0.7").matches(0.95)
    assert not parse_field_matcher(">= 0.7").matches(0.5)
    assert not parse_field_matcher(">= 0").matches(True)  # bool is not a JSON number!
    assert parse_field_matcher("< -5.5").matches(-6.0)
    assert not parse_field_matcher("< -5.5").matches(-5.5)

    # Emptiness and length (`empty` matches null, "", whitespace-only, [], {})
    assert parse_field_matcher("nonempty").matches(["a"])
    assert parse_field_matcher("nonempty").matches("hi")
    assert parse_field_matcher("nonempty").matches({"k": 1})
    assert not parse_field_matcher("nonempty").matches([])
    assert not parse_field_matcher("nonempty").matches("")
    assert not parse_field_matcher("nonempty").matches("   ")
    assert not parse_field_matcher("nonempty").matches(None)
    assert parse_field_matcher("!empty").matches(["a"])

    assert parse_field_matcher("empty").matches([])
    assert parse_field_matcher("empty").matches("")
    assert parse_field_matcher("empty").matches("   ")
    assert parse_field_matcher("empty").matches({})
    assert parse_field_matcher("empty").matches(None)
    assert not parse_field_matcher("empty").matches(0)
    assert not parse_field_matcher("empty").matches(False)
    assert not parse_field_matcher("empty").matches(["a"])
    assert parse_field_matcher("!nonempty").matches([])
    assert parse_field_matcher("!nonempty").matches(None)

    assert parse_field_matcher("len >= 2").matches(["a", "b"])
    assert not parse_field_matcher("len >= 2").matches(["a"])
    assert parse_field_matcher("len == 0").matches([])
    assert not parse_field_matcher("len == 0").matches(None)
    assert parse_field_matcher("len > 0").matches("hello")
    assert not parse_field_matcher("len > 0").matches(42)

    # Explicit == / != scalar matchers
    assert parse_field_matcher("== 3").matches(3)
    assert not parse_field_matcher("== 3").matches("== 3")
    assert not parse_field_matcher("== 3").matches(True)
    assert parse_field_matcher("!= 3").matches(4)
    assert not parse_field_matcher("!= 3").matches(3)
    assert parse_field_matcher("!= null").matches("x")
    assert not parse_field_matcher("!= null").matches(None)
    assert parse_field_matcher("!= none").matches("factual")
    assert not parse_field_matcher("!= none").matches("none")
    # Quoted literal escape hatch still works for operator-like strings
    assert parse_field_matcher('"== 3"').matches("== 3")
    assert parse_field_matcher('"> 3 | < 1"').matches("> 3 | < 1")
    # Normal words starting with len/contains still match as plain strings
    assert parse_field_matcher("length").matches("length")
    assert parse_field_matcher("container").matches("container")

    # Containment (array, string, dict)
    assert parse_field_matcher("contains metaphor").matches(["metaphor", "trust"])
    assert not parse_field_matcher("contains metaphor").matches(["irony"])
    assert parse_field_matcher("contains metaphor | hyperbole").matches(["hyperbole"])
    assert not parse_field_matcher("contains metaphor | hyperbole").matches(["irony"])
    assert parse_field_matcher("!contains spam | ads").matches(["metaphor"])
    assert not parse_field_matcher("!contains spam | ads").matches(["ads"])
    assert parse_field_matcher('contains "a | b"').matches("foo a | b bar")
    assert not parse_field_matcher('contains "a | b"').matches("foo a bar")
    assert parse_field_matcher("contains 2").matches([1, 2, 3])
    assert not parse_field_matcher("contains 1").matches([True])
    assert parse_field_matcher('contains "trust me"').matches("Please trust me on this")
    assert parse_field_matcher("contains role").matches({"role": "expert"})
    assert parse_field_matcher("!contains spam").matches(["metaphor"])
    assert parse_field_matcher("!(contains spam)").matches(["metaphor"])
    assert not parse_field_matcher("!(contains spam)").matches(["spam"])
    assert parse_field_matcher("not contains spam").matches([])
    assert not parse_field_matcher("!contains spam").matches(["spam"])

    # Invalid / ambiguous matchers MUST raise TriggerParseError rather than silently becoming strings
    for bad in [
        [],
        [{"a": 1}],
        "!",
        "!()",
        "a | ",
        " | b",
        {"x": 1},
        "!len >= 5",
        "!(len >= 5)",
        "!(>= 0.7)",
        "!>= 0.7",
        "> 3 | < 1",
        ">= 0.7 | <= 0.2",
        "factual | > 3",
        "len == 0 | contains foo",
        "= 3",
        ">= abc",
        "len >= abc",
        "len = 5",
        "== ",
        "!= ",
        "== a | b",
        "!contains",
        "not contains",
        "!!none",
        "!(!contains spam)",
    ]:
        with pytest.raises(TriggerParseError):
            parse_field_matcher(bad)


# ---------------------------------------------------------------------------
# Battery parsing & static validation
# ---------------------------------------------------------------------------


def _json_test_index() -> QuestionIndex:
    return QuestionIndex(
        {
            "triage": parse_question(
                """---
type: json
fields:
  is_claim: boolean
  kind: { type: string, enum: [factual, normative, predictive, none] }
  score: integer
  confidence: number
  phrases: [string]
  tags:
    type: array
    items: { type: string, enum: [metaphor, hyperbole, irony] }
  speaker:
    anyOf:
      - type: object
        properties:
          name: { type: string }
          role: { type: string, enum: [expert, layperson] }
      - type: "null"
  note: { type: [string, null] }
---
Triage the sentence.
""",
                "triage",
            ),
            "root_list": parse_question(
                """---
type: json
schema:
  type: array
  items:
    type: object
    properties:
      label: { type: string, enum: [urgent, info] }
---
Return a list of labeled items.
""",
                "root_list",
            ),
            "free_json": parse_question(
                "---\ntype: json\n---\nReturn arbitrary JSON.",
                "free_json",
            ),
            "open_obj": parse_question(
                """---
type: json
schema:
  type: object
  properties:
    known: { type: string }
  additionalProperties: true
---
Return extensible JSON.
""",
                "open_obj",
            ),
            "choice_q": parse_question("Is it good?\n\n- yes: Yes\n- no: No", "choice_q"),
            "text_q": parse_question("---\ntype: text\n---\nExplain why.", "text_q"),
            "follow_a": parse_question("Follow A?\n\n- yes: Yes\n- no: No", "follow_a"),
            "follow_b": parse_question("Follow B?\n\n- yes: Yes\n- no: No", "follow_b"),
            "follow_speaker": parse_question(
                "Verify speaker {{answers.triage.speaker.name}}?\n\n- yes: Yes\n- no: No",
                "follow_speaker",
            ),
        }
    )


def test_validation_accepts_both_case_forms():
    idx = _json_test_index()
    yaml_str = """
backend: mock
trigger: ">= 0.25"
questions:
  # Form 1: case list (when/then/else)
  - question: triage
    case:
      - when:
          is_claim: true
          kind: [factual, normative]
          confidence: ">= 0.7"
          phrases: nonempty
          tags: contains metaphor
          speaker: "!null"
          speaker.role: expert
        then: follow_speaker
      - when:
          score: ">= 2.5"
        then:
          - follow_a
      - else: follow_b

  # Form 2: case mapping (field switches)
  - question: triage
    as: triage_switch
    case:
      kind:
        factual: follow_a
        normative | predictive: follow_a
        "!none": follow_a
        else: follow_b
      confidence:
        ">= 0.7": follow_a
      is_claim:
        true: follow_a
      phrases:
        len >= 1: follow_a
      note:
        null: follow_b
        "!null": follow_a

  # Root array with $ and $[0]
  - question: root_list
    case:
      - when:
          $: nonempty
          $[0].label: urgent
        then: follow_a

  # Unconstrained json & additionalProperties: true
  - question: free_json
    case:
      anything.nested:
        ">= 1": follow_a
  - question: open_obj
    case:
      dynamic_key:
        ok: follow_a
"""
    bat = Battery.from_yaml_str(yaml_str)
    assert bat.validate(idx, input_columns={"sentence"}) == []


def test_validation_catches_invalid_case_structures_and_schemas():
    idx = _json_test_index()

    # Structural YAML errors in `case:`
    with pytest.raises(BatteryValidationError, match="either 'then' or 'case', not both"):
        Battery.from_yaml_str(
            """
- question: triage
  then: { '*': follow_a }
  case:
    is_claim: { true: follow_b }
"""
        )

    with pytest.raises(BatteryValidationError, match="'case' list cannot be empty"):
        Battery.from_yaml_str("- question: triage\n  case: []")

    with pytest.raises(BatteryValidationError, match="'case' mapping cannot be empty"):
        Battery.from_yaml_str("- question: triage\n  case: {}")

    with pytest.raises(BatteryValidationError, match="'else' must be the last clause"):
        Battery.from_yaml_str(
            """
- question: triage
  case:
    - else: follow_b
    - when: { is_claim: true }
      then: follow_a
"""
        )

    with pytest.raises(BatteryValidationError, match="at least one 'when' clause"):
        Battery.from_yaml_str("- question: triage\n  case:\n    - else: follow_b")

    with pytest.raises(BatteryValidationError, match="at least one matcher branch besides 'else'"):
        Battery.from_yaml_str("- question: triage\n  case:\n    kind:\n      else: follow_b")

    with pytest.raises(BatteryValidationError, match="must specify both 'when' and 'then'"):
        Battery.from_yaml_str("- question: triage\n  case:\n    - when: { is_claim: true }")

    # `case:` on non-JSON question
    with pytest.raises(BatteryValidationError, match="'case:' is only valid on 'json' questions"):
        Battery.from_yaml_str(
            "- question: choice_q\n  case:\n    yes: { true: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="'case:' is only valid on 'json' questions"):
        Battery.from_yaml_str(
            "- question: text_q\n  case:\n    $: { nonempty: follow_a }"
        ).validate(idx)

    # Choice-style branch under `then:` on JSON question hints to use `case:`
    with pytest.raises(BatteryValidationError, match="use 'case:' to branch on JSON fields"):
        Battery.from_yaml_str("- triage:\n    factual: follow_a").validate(idx)

    # Schema validation errors
    with pytest.raises(BatteryValidationError, match="unknown field 'is_cliam'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    is_cliam: { true: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="unknown enum value 'factul'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    kind: { factul: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="unknown enum value 'bogus'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    - when: { kind: [factual, bogus] }\n      then: follow_a"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="unknown enum value 'sarcasm'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    tags: { contains metaphor | sarcasm: follow_a }"
        ).validate(idx)

    # YAML 1.2 keeps bare yes/no as strings in BOTH enum schemas and case matchers
    q_yn = parse_question(
        "---\ntype: json\nfields:\n  ok: { type: string, enum: [yes, no] }\n---\nSay yes or no.",
        "yn",
    )
    yn_idx = QuestionIndex({"yn": q_yn, "follow_a": idx["follow_a"], "follow_b": idx["follow_b"]})
    bat_yn = Battery.from_yaml_str(
        """
- question: yn
  case:
    ok:
      yes: follow_a
      no: follow_b
"""
    )
    bat_yn.validate(yn_idx)
    res_yn = Runner(bat_yn, yn_idx, backend=MockBackend(answers={"yn": {"ok": "yes"}, "follow_a": "yes"})).run(
        [{"sentence": "hi"}]
    )
    assert "follow_a" in res_yn.items[0].answers
    assert "follow_b" not in res_yn.items[0].answers

    with pytest.raises(BatteryValidationError, match="unknown enum value 'guru'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    speaker.role: { guru: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="boolean.*string"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    is_claim: { yes: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="non-numeric type"):
        Battery.from_yaml_str(
            '- question: triage\n  case:\n    is_claim: { ">= 1": follow_a }'
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="expected array, string, or object"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    score: { nonempty: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="expected array, string, or object"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    score: { contains x: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="against array field 'phrases'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    - when: { phrases: [a, b] }\n      then: follow_a"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match="cannot access field 'foo'"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    phrases.foo: { ok: follow_a }"
        ).validate(idx)

    with pytest.raises(BatteryValidationError, match=r"cannot index \[0\]"):
        Battery.from_yaml_str(
            "- question: triage\n  case:\n    kind[0]: { f: follow_a }"
        ).validate(idx)


# ---------------------------------------------------------------------------
# End-to-end Runner, first-match vs field-switch, quoting, caching, audits, CLI
# ---------------------------------------------------------------------------


def test_case_list_first_match_quote_and_cache(tmp_path: Path):
    idx = QuestionIndex(
        {
            "triage": parse_question(
                """---
type: json
fields:
  is_claim: boolean
  kind: { type: string, enum: [factual, normative, none] }
  confidence: number
  phrases: [string]
---
Triage sentence.
""",
                "triage",
            ),
            "check_factual": parse_question(
                "Verify factual claim with phrases {{answers.triage.phrases}}?\n\n- supported: S\n- dubious: D",
                "check_factual",
            ),
            "low_conf_review": parse_question(
                "Review low-confidence claim?\n\n- valid: V\n- noise: N",
                "low_conf_review",
            ),
            "non_claim_reason": parse_question(
                "Why is it not a claim?\n\n- question: Q\n- greeting: G",
                "non_claim_reason",
            ),
        }
    )

    # First-match ordered `case:` list:
    # Rule 1 matches high-conf factual claims with phrases;
    # Rule 2 catches all other `is_claim: true` rows (must NOT fire if Rule 1 already matched!);
    # `else` catches non-claims.
    bat = Battery.from_yaml_str(
        """
id: id
state: [sentence]
questions:
  - question: triage
    case:
      - when:
          is_claim: true
          kind: factual
          confidence: ">= 0.7"
          phrases: nonempty
        then: check_factual
      - when:
          is_claim: true
        then: low_conf_review
      - else: non_claim_reason
"""
    )

    rows = [
        {"id": "1", "sentence": "Water boils at 100C."},
        {"id": "2", "sentence": "Maybe it will rain."},
        {"id": "3", "sentence": "Hello there!"},
    ]

    triage_by_sent = {
        "Water boils at 100C.": {
            "is_claim": True,
            "kind": "factual",
            "confidence": 0.95,
            "phrases": ["boils at 100C"],
        },
        "Maybe it will rain.": {
            "is_claim": True,
            "kind": "factual",
            "confidence": 0.40,
            "phrases": [],
        },
        "Hello there!": {
            "is_claim": False,
            "kind": "none",
            "confidence": 0.99,
            "phrases": [],
        },
    }

    def resolver(state, alias, _rq):
        if alias == "triage":
            return triage_by_sent[state["sentence"]]
        if alias == "check_factual":
            return "supported"
        if alias == "low_conf_review":
            return "valid"
        return "greeting"

    cache_path = tmp_path / "cache.jsonl"
    be = MockBackend(resolver=resolver, usd_per_call=0.01)
    runner = Runner(bat, idx, backend=be, cache=cache_path)

    q_cold = runner.quote(rows)
    assert q_cold.known_uncached_calls == 3
    assert q_cold.max_conditional_calls == 3

    res = runner.run(rows, threads=2)
    by_id = {it.row["id"]: it for it in res.items}

    # Row 1 matches Rule 1 ONLY (first-match stops before Rule 2!)
    assert set(by_id["1"].answers.keys()) == {"triage", "check_factual"}
    assert by_id["1"].answers["check_factual"].choice == "supported"

    # Row 2 fails Rule 1 (confidence < 0.7), falls through to Rule 2
    assert set(by_id["2"].answers.keys()) == {"triage", "low_conf_review"}
    assert by_id["2"].answers["low_conf_review"].choice == "valid"

    # Row 3 fails both `when` rules, hits `else`
    assert set(by_id["3"].answers.keys()) == {"triage", "non_claim_reason"}
    assert by_id["3"].answers["non_claim_reason"].choice == "greeting"

    # Warm re-run from disk cache -> 0 API calls
    runner2 = Runner(bat, idx, backend=MockBackend(resolver=resolver), cache=AnswerCache(cache_path))
    q_warm = runner2.quote(rows)
    assert q_warm.known_uncached_calls == 0
    assert q_warm.max_conditional_calls == 0
    assert q_warm.known_cached_questions == 6
    assert runner2.run(rows).total_api_calls == 0

    # Partial cache: adding a new branch on cached JSON answers lets quote() determine exact calls
    bat_ext = Battery.from_yaml_str(
        """
id: id
state: [sentence]
questions:
  - question: triage
    case:
      confidence:
        "< 0.5": non_claim_reason
"""
    )
    q_ext = Runner(bat_ext, idx, backend=MockBackend(resolver=resolver), cache=AnswerCache(cache_path)).quote(rows)
    assert q_ext.known_uncached_calls == 1  # only Row 2 has confidence 0.40 and hasn't run non_claim_reason
    assert q_ext.max_conditional_calls == 0


def test_nested_choice_and_json_case_branching(tmp_path: Path):
    idx = QuestionIndex(
        {
            "gate": parse_question("Proceed?\n\n- yes: Yes\n- no: No", "gate"),
            "extract": parse_question(
                """---
type: json
fields:
  category: { type: string, enum: [metaphor, literal] }
  score: integer
---
Extract category and score.
""",
                "extract",
            ),
            "verify": parse_question("Verify?\n\n- ok: OK\n- bad: Bad", "verify"),
            "escalate": parse_question("Escalate?\n\n- urgent: U\n- normal: N", "escalate"),
        }
    )
    bat = Battery.from_yaml_str(
        """
questions:
  - gate:
      yes:
        question: extract
        case:
          category:
            metaphor:
              verify:
                bad: escalate
"""
    )
    res = Runner(
        bat,
        idx,
        backend=MockBackend(
            answers={
                "gate": "yes",
                "extract": {"category": "metaphor", "score": 5},
                "verify": "bad",
                "escalate": "urgent",
            }
        ),
        cache=tmp_path / "nested.jsonl",
    ).run([{"sentence": "A metaphor."}])
    assert res.items[0].waves == 4
    assert res.items[0].answers["escalate"].choice == "urgent"


def test_case_mapping_multi_field_wave_batching_and_audits(tmp_path: Path):
    idx = _json_test_index()
    bat = Battery.from_yaml_str(
        """
annotators:
  extractor: { backend: mock, model: ext-v1 }
  fast:      { backend: mock, model: fast-v1 }
  auditor:   { backend: mock, model: audit-v1 }
default_annotator: fast
id: id
state: [sentence]

questions:
  - question: triage
    annotator: extractor
    case:
      kind:
        factual | normative: follow_a
        else: follow_b
      phrases:
        len >= 1: follow_speaker

audit:
  name: qc
  annotator: auditor
  sample: 1.0
  mode: independent
"""
    )

    ext_be = MockBackend(
        model="ext-v1",
        resolver=lambda st, alias, _rq: (
            {
                "is_claim": True,
                "kind": "factual",
                "score": 5,
                "confidence": 0.9,
                "phrases": ["p1"],
                "tags": [],
                "speaker": {"name": "Alice", "role": "expert"},
                "note": None,
            }
            if st["sentence"] == "S1"
            else {
                "is_claim": False,
                "kind": "none",
                "score": 0,
                "confidence": 0.9,
                "phrases": [],
                "tags": [],
                "speaker": None,
                "note": None,
            }
        ),
    )
    fast_be = MockBackend(model="fast-v1", answers={"follow_a": "yes", "follow_b": "no", "follow_speaker": "yes"})
    # Auditor treats S2 as factual too -> branch divergence on follow_a / follow_b!
    audit_be = MockBackend(
        model="audit-v1",
        resolver=lambda st, alias, _rq: (
            {
                "is_claim": True,
                "kind": "factual",
                "score": 4,
                "confidence": 0.8,
                "phrases": [],
                "tags": [],
                "speaker": None,
                "note": None,
            }
            if alias == "triage"
            else "yes"
        ),
    )

    rows = [{"id": "1", "sentence": "S1"}, {"id": "2", "sentence": "S2"}]
    res = Runner(
        bat,
        idx,
        annotators={"extractor": ext_be, "fast": fast_be, "auditor": audit_be},
        cache=tmp_path / "audit_cache.jsonl",
    ).run(rows)

    by_id = {it.row["id"]: it for it in res.items}
    # Row 1 matched BOTH `kind` (`follow_a`) AND `phrases` (`follow_speaker`) batched in Wave 2!
    assert set(by_id["1"].answers.keys()) == {"triage", "follow_a", "follow_speaker"}
    assert by_id["1"].waves == 2
    assert by_id["1"].api_calls == 2 + 2  # 2 primary waves + 2 audit waves

    # Row 2 hit `else` on `kind` (`follow_b`) and didn't match `phrases`
    assert set(by_id["2"].answers.keys()) == {"triage", "follow_b"}

    # Audit divergence reflected cleanly in agreement report
    rep = res.agreement().by_audit["qc"]
    assert rep.questions["follow_a"].n_both_answered == 1
    assert rep.questions["follow_a"].n_audit_only == 1
    assert rep.questions["follow_b"].n_primary_only == 1


def test_cli_validate_quote_and_run_with_case(tmp_path: Path, capsys):
    qfile = tmp_path / "questions.md"
    qfile.write_text(
        """## extract [json]

```yaml
fields:
  has_reframe: boolean
  score: integer
```

Extract reframe flag and score.

## deep_check

Check the reframe carefully.

- high: High impact
- low: Low impact
""",
        encoding="utf-8",
    )

    bfile = tmp_path / "battery.yaml"
    bfile.write_text(
        """
backend: mock
id: id
state: [sentence]
questions:
  - question: extract
    case:
      - when:
          has_reframe: true
        then: deep_check
      - when:
          score: ">= 0"
        then: deep_check
""",
        encoding="utf-8",
    )

    dfile = tmp_path / "data.json"
    dfile.write_text(json.dumps([{"id": "1", "sentence": "Example."}]), encoding="utf-8")
    out_file = tmp_path / "out.json"

    assert main(["validate", str(bfile), "-q", str(qfile), "-i", str(dfile)]) == 0
    assert "OK:" in capsys.readouterr().out

    assert main(["quote", str(bfile), "-q", str(qfile), "-i", str(dfile), "--no-cache"]) == 0
    assert "Estimated USD:" in capsys.readouterr().out

    assert (
        main(
            [
                "run",
                str(bfile),
                "-q",
                str(qfile),
                "-i",
                str(dfile),
                "--no-cache",
                "-o",
                str(out_file),
                "--quiet",
            ]
        )
        == 0
    )
    recs = json.loads(out_file.read_text(encoding="utf-8"))
    assert recs[0]["answers"]["extract"]["data"] == {"has_reframe": False, "score": 0}
    assert recs[0]["answers"]["deep_check"]["choice"] == "high"
