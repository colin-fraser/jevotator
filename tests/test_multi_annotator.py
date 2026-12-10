"""Tests for routing different questions in one battery to different annotators."""

from pathlib import Path

import pytest

from jevotator import (
    Battery,
    BatteryValidationError,
    MockBackend,
    QuestionIndex,
    Runner,
    annotate,
    parse_question,
)
from jevotator.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def _index() -> QuestionIndex:
    return QuestionIndex(
        {
            "q1": parse_question("Q1?\n\n- yes: Yes\n- no: No", "q1"),
            "q2": parse_question("Q2?\n\n- a1: A1\n- a2: A2", "q2"),
            "q3": parse_question("Q3?\n\n- x: X\n- y: Y", "q3"),
            "q4": parse_question("Q4?\n\n- p: P\n- q: Q", "q4"),
        }
    )


def test_named_annotators_wave_grouping_and_conditional_escalation(tmp_path: Path):
    bat = Battery.from_yaml_str(
        """
name: hybrid-test
id: id
state: [text]
annotators:
  fast:
    backend: mock
    model: fast-v1
    usd_per_call: 0.001
  judge:
    backend: mock
    model: judge-v1
    supports_probabilities: false
    usd_per_call: 0.05
default_annotator: fast

questions:
  - q1
  - q2:
      a1 (>= 0.25):
        question: q3
        annotator: judge
  - question: q4
    annotator: judge
"""
    )
    fast_be = MockBackend(
        model="fast-v1",
        resolver=lambda st, alias, _rq: (
            {"a1": 0.30, "a2": 0.70}
            if alias == "q2" and "escalate" in st["text"]
            else {"a1": 0.05, "a2": 0.95}
            if alias == "q2"
            else "yes"
        ),
        usd_per_call=0.001,
    )
    judge_be = MockBackend(
        model="judge-v1",
        answers={"q3": "y", "q4": "q"},
        supports_probabilities=False,
        usd_per_call=0.05,
    )

    rows = [
        {"id": "r1", "text": "escalate this one"},
        {"id": "r2", "text": "plain row"},
    ]
    runner = Runner(
        bat,
        _index(),
        annotators={"fast": fast_be, "judge": judge_be},
        cache=tmp_path / "cache.jsonl",
    )

    # Quote breaks down calls & USD per backend
    quote = runner.quote(rows)
    assert len(quote.by_backend) == 2
    assert quote.by_backend["mock:fast-v1"].known_uncached_calls == 2
    assert quote.by_backend["mock:fast-v1"].max_conditional_calls == 0
    assert quote.by_backend["mock:judge-v1"].known_uncached_calls == 2
    assert quote.by_backend["mock:judge-v1"].max_conditional_calls == 2
    assert "By backend:" in quote.summary()

    res = runner.run(rows, threads=1)
    # Wave 1 batches [q1, q2] on fast_be and [q4] on judge_be for each row.
    # Wave 2 runs [q3] on judge_be ONLY for row 1 (p(a1)=0.30 >= 0.25).
    assert fast_be.calls == [
        ({"text": "escalate this one"}, ["q1", "q2"]),
        ({"text": "plain row"}, ["q1", "q2"]),
    ]
    assert judge_be.calls == [
        ({"text": "escalate this one"}, ["q4"]),
        ({"text": "escalate this one"}, ["q3"]),
        ({"text": "plain row"}, ["q4"]),
    ]

    assert res.items[0].answers["q3"].choice == "y"
    assert "q3" not in res.items[1].answers
    assert res.items[0].answers["q4"].choice == "q"

    # Flat rows emit p_* columns ONLY for probability-supporting annotators (fast), not judge!
    flat = res.to_flat_rows(include_probabilities=True)
    assert "p_q1_yes" in flat[0]
    assert "p_q2_a1" in flat[0]
    assert "q3" in flat[0] and "p_q3_x" not in flat[0]
    assert "q4" in flat[0] and "p_q4_p" not in flat[0]


def test_inline_per_node_backend_and_side_by_side_comparison(tmp_path: Path):
    bat = Battery.from_yaml_str(
        """
backend: mock
model: m-default
questions:
  - question: q1
    as: q1_a
    model: model-a
  - question: q1
    as: q1_b
    backend: mock
    model: model-b
    backend_config:
      answers:
        q1: "no"
"""
    )
    res = annotate(bat, _index(), [{"text": "same input"}], cache=tmp_path / "c.jsonl")
    assert res.total_api_calls == 2
    assert res.items[0].answers["q1_a"].choice == "yes"
    assert res.items[0].answers["q1_b"].choice == "no"


def test_per_node_validation_for_annotators_and_probabilities():
    idx = _index()

    # Unknown annotator name
    bat_unknown = Battery.from_yaml_str(
        """
annotators:
  fast:
    backend: mock
questions:
  - question: q1
    annotator: missing_one
"""
    )
    with pytest.raises(BatteryValidationError, match="unknown annotator 'missing_one'"):
        Runner(bat_unknown, idx).validate()

    # Valid hybrid: jev node uses probability threshold, chat node is leaf (no prob trigger)
    bat_ok = Battery.from_yaml_str(
        """
annotators:
  fast:
    backend: jev
  judge:
    backend: chat
    model: openai/gpt-4.1-mini
default_annotator: fast
questions:
  - q2:
      a1 (>= 0.25):
        question: q3
        annotator: judge
"""
    )
    Runner(bat_ok, idx).validate()

    # Invalid hybrid: chat node itself tries to branch on probability threshold
    bat_bad = Battery.from_yaml_str(
        """
annotators:
  fast:
    backend: jev
  judge:
    backend: chat
    model: openai/gpt-4.1-mini
default_annotator: fast
questions:
  - question: q2
    annotator: judge
    then:
      a1 (>= 0.25): q3
"""
    )
    with pytest.raises(BatteryValidationError, match="backend 'chat' does not provide probabilities"):
        Runner(bat_bad, idx).validate()


def test_cli_hybrid_example_validate_quote_and_mock_override(tmp_path: Path, capsys):
    hybrid_yaml = str(EXAMPLES / "batteries" / "hybrid.yaml")
    sample_csv = str(EXAMPLES / "sample.csv")

    assert main(["validate", hybrid_yaml, "-i", sample_csv]) == 0
    val_out = capsys.readouterr().out
    assert "decisions:typesafe/jev-1.13" in val_out
    assert "chat:openai/gpt-4.1-mini" in val_out

    assert main(["quote", hybrid_yaml, "-i", sample_csv, "--no-cache"]) == 0
    quote_out = capsys.readouterr().out
    assert "By backend:" in quote_out
    assert "decisions:typesafe/jev-1.13" in quote_out
    assert "chat:openai/gpt-4.1-mini" in quote_out

    # --backend mock overrides all nodes so hybrid batteries can be dry-run locally for free
    out_csv = tmp_path / "hybrid_mock.csv"
    assert (
        main(
            [
                "run",
                hybrid_yaml,
                "-i",
                sample_csv,
                "--backend",
                "mock",
                "--no-cache",
                "-o",
                str(out_csv),
                "--quiet",
            ]
        )
        == 0
    )
    assert out_csv.exists()
