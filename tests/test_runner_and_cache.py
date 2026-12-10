"""Tests for wave execution, branching, per-question caching, quoting, and budget safety."""

from pathlib import Path

import pytest

from jevotator import (
    Answer,
    AnswerCache,
    Backend,
    Battery,
    BudgetExceededError,
    DecideResult,
    MockBackend,
    QuestionIndex,
    Runner,
    parse_question,
    register_backend,
)


def _index() -> QuestionIndex:
    return QuestionIndex(
        {
            "q1": parse_question("Q1?\n\n- y: Yes\n- n: No", "q1"),
            "q2": parse_question("Q2?\n\n- a1: A1\n- a2: A2", "q2"),
            "q3": parse_question("Q3?\n\n- x: X\n- z: Z", "q3"),
            "q4": parse_question("Q4?\n\n- p: P\n- q: Q", "q4"),
        }
    )


def test_wave_batching_and_conditional_branching():
    bat = Battery.from_yaml_str(
        """
id: id
state: [text]
questions:
  - q1
  - q2:
      a1: q3
  - q4
"""
    )
    rows = [
        {"id": "r1", "text": "triggers q3"},
        {"id": "r2", "text": "skips q3"},
    ]

    def resolver(state, alias, _rq):
        if alias == "q2":
            return "a1" if "triggers" in state["text"] else "a2"
        return next(iter(_rq.choices))

    backend = MockBackend(resolver=resolver, usd_per_call=0.01)
    runner = Runner(bat, _index(), backend=backend)
    res = runner.run(rows, threads=1)

    # Row 1: wave 1 = [q1, q2, q4], wave 2 = [q3] -> 2 calls
    # Row 2: wave 1 = [q1, q2, q4] -> 1 call
    assert res.total_api_calls == 3
    assert res.items[0].waves == 2
    assert set(res.items[0].answers.keys()) == {"q1", "q2", "q3", "q4"}
    assert res.items[1].waves == 1
    assert set(res.items[1].answers.keys()) == {"q1", "q2", "q4"}

    # Verify sibling batching in wave 1
    assert backend.calls[0][1] == ["q1", "q2", "q4"]
    assert backend.calls[1][1] == ["q3"]
    assert backend.calls[2][1] == ["q1", "q2", "q4"]


def test_probability_threshold_branching():
    bat = Battery.from_yaml_str(
        """
- q2:
    a1 (>= 0.25): q3
"""
    )

    def resolver(_state, alias, _rq):
        if alias == "q2":
            # argmax is a2, but p(a1) = 0.30 >= 0.25 -> should still ask q3!
            return {"a2": 0.70, "a1": 0.30}
        return "x"

    res = Runner(bat, _index(), backend=MockBackend(resolver=resolver)).run([{"text": "hi"}])
    assert res.items[0].answers["q2"].choice == "a2"
    assert res.items[0].answers["q3"].choice == "x"


def test_per_question_cache_reuse_across_batteries_and_edits(tmp_path: Path):
    cache_path = tmp_path / "cache.jsonl"
    idx = _index()
    rows = [{"text": "hello world"}]

    # Run battery A: [q1, q2]
    bat_a = Battery.from_yaml_str("- q1\n- q2")
    be1 = MockBackend(model="m1", default="first", usd_per_call=0.002)
    r1 = Runner(bat_a, idx, backend=be1, cache=cache_path).run(rows)
    assert r1.total_api_calls == 1
    assert r1.total_cache_hits == 0

    # Re-run battery A with a fresh cache loaded from disk -> 0 API calls
    be2 = MockBackend(model="m1", default="first", usd_per_call=0.002)
    r2 = Runner(bat_a, idx, backend=be2, cache=cache_path).run(rows)
    assert r2.total_api_calls == 0
    assert r2.total_cache_hits == 2

    # Run battery B: [q1, q4] -> q1 is a cache hit, only q4 hits backend!
    bat_b = Battery.from_yaml_str("- q1\n- q4")
    be3 = MockBackend(model="m1", default="first", usd_per_call=0.002)
    r3 = Runner(bat_b, idx, backend=be3, cache=cache_path).run(rows)
    assert r3.total_api_calls == 1
    assert r3.total_cache_hits == 1
    assert be3.calls == [({"text": "hello world"}, ["q4"])]

    # Edit q1 wording -> only q1 misses, q4 stays cached!
    idx_edited = QuestionIndex(
        {
            **dict(idx),
            "q1": parse_question("Q1 revised wording?\n\n- y: Yes\n- n: No", "q1"),
        }
    )
    be4 = MockBackend(model="m1", default="first", usd_per_call=0.002)
    r4 = Runner(bat_b, idx_edited, backend=be4, cache=cache_path).run(rows)
    assert r4.total_api_calls == 1
    assert r4.total_cache_hits == 1
    assert be4.calls == [({"text": "hello world"}, ["q1"])]

    # Corrupt trailing line in cache is safely ignored
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write("{broken json line\n")
    reloaded = AnswerCache(cache_path)
    assert len(reloaded) >= 4


def test_quote_and_budget_guardrails(tmp_path: Path):
    bat = Battery.from_yaml_str("- q2:\n    a1: q3")
    rows = [{"text": f"row {i}"} for i in range(5)]
    be = MockBackend(answers={"q2": "a1"}, usd_per_call=0.10)
    cache_path = tmp_path / "c.jsonl"
    runner = Runner(bat, _index(), backend=be, cache=cache_path)

    q = runner.quote(rows)
    assert q.known_uncached_calls == 5
    assert q.max_conditional_calls == 5
    assert pytest.approx(q.est_usd_min) == 0.50
    assert pytest.approx(q.est_usd_max) == 1.00

    # Pre-flight abort when min estimate > max_usd (0 calls made)
    with pytest.raises(BudgetExceededError):
        runner.run(rows, max_usd=0.20)
    assert len(be.calls) == 0

    # Mid-run abort: wave 1 costs 0.50, wave 2 pushes over 0.65; paid answers are still cached!
    with pytest.raises(BudgetExceededError):
        runner.run(rows, threads=1, max_usd=0.65)
    assert len(AnswerCache(cache_path)) > 0


def test_concurrency_preserves_order_and_custom_backend():
    class CustomRuleBackend(Backend):
        name = "rule_test"

        @property
        def cache_identity(self) -> str:
            return "rule_test:v1"

        @property
        def supports_probabilities(self) -> bool:
            return False

        def decide(self, state, questions):
            return DecideResult(
                answers={
                    alias: Answer(choice="y" if int(state["n"]) % 2 == 0 else "n")
                    for alias in questions
                },
                cost_usd=0.0,
            )

    register_backend("rule_test", CustomRuleBackend)
    bat = Battery.from_yaml_str("backend: rule_test\nquestions:\n  - q1\n")
    rows = [{"n": i} for i in range(20)]
    res = Runner(bat, _index()).run(rows, threads=4)
    assert [it.row["n"] for it in res.items] == list(range(20))
    assert [it.answers["q1"].choice for it in res.items] == [
        "y" if i % 2 == 0 else "n" for i in range(20)
    ]
