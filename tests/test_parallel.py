"""Tests for row-level parallelism, within-wave multi-backend concurrency, limiters, and cancellation."""

import threading
import time
from pathlib import Path

import pytest

from jevotator import (
    Answer,
    AnswerCache,
    Backend,
    Battery,
    BudgetExceededError,
    DecideResult,
    QuestionIndex,
    Runner,
    parse_question,
)


def _index() -> QuestionIndex:
    return QuestionIndex(
        {
            "q1": parse_question("Q1?\n\n- a: A\n- b: B", "q1"),
            "q2": parse_question("Q2?\n\n- x: X\n- y: Y", "q2"),
        }
    )


def test_row_level_parallel_execution():
    barrier = threading.Barrier(4, timeout=2.0)

    class BarrierBackend(Backend):
        name = "barrier"

        @property
        def cache_identity(self) -> str:
            return "barrier:v1"

        def decide(self, state, questions):
            # Only passes if all 4 rows are running concurrently!
            barrier.wait()
            return DecideResult(answers={k: Answer(choice="a") for k in questions})

    bat = Battery.from_yaml_str("- q1")
    rows = [{"i": i} for i in range(4)]
    res = Runner(bat, _index(), backend=BarrierBackend()).run(rows, threads=4)
    assert [it.row["i"] for it in res.items] == [0, 1, 2, 3]


def test_within_wave_multi_backend_parallelism():
    # Both annotators in Wave 1 must reach the barrier simultaneously even on a SINGLE row.
    barrier = threading.Barrier(2, timeout=2.0)

    class SyncBackend(Backend):
        def __init__(self, ident: str, choice: str) -> None:
            self._ident = ident
            self._choice = choice

        @property
        def cache_identity(self) -> str:
            return self._ident

        def decide(self, state, questions):
            barrier.wait()
            return DecideResult(answers={k: Answer(choice=self._choice) for k in questions})

    bat = Battery.from_yaml_str(
        """
annotators:
  be_a: { backend: mock, model: a }
  be_b: { backend: mock, model: b }
questions:
  - question: q1
    annotator: be_a
  - question: q2
    annotator: be_b
"""
    )
    runner = Runner(
        bat,
        _index(),
        annotators={"be_a": SyncBackend("be_a:1", "a"), "be_b": SyncBackend("be_b:1", "x")},
    )
    res = runner.run([{"text": "single row"}], threads=4)
    assert res.items[0].answers["q1"].choice == "a"
    assert res.items[0].answers["q2"].choice == "x"


def test_per_annotator_max_concurrency_and_rate_limit():
    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0

    class TrackingBackend(Backend):
        name = "track"

        @property
        def cache_identity(self) -> str:
            return "track:v1"

        def decide(self, state, questions):
            nonlocal in_flight, peak_in_flight
            with lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
            time.sleep(0.03)
            with lock:
                in_flight -= 1
            return DecideResult(answers={k: Answer(choice="a") for k in questions})

    bat = Battery.from_yaml_str(
        """
annotators:
  capped:
    backend: mock
    max_concurrency: 2
default_annotator: capped
questions:
  - q1
"""
    )
    rows = [{"i": i} for i in range(10)]
    res = Runner(bat, _index(), annotators={"capped": TrackingBackend()}).run(rows, threads=8)
    assert len(res.items) == 10
    assert peak_in_flight == 2

    # Rate limit test: 4 calls at 25 req/s => at least 3 * 0.04s = 0.12s
    bat_rate = Battery.from_yaml_str(
        """
annotators:
  paced:
    backend: mock
    rate_limit: 25
default_annotator: paced
questions:
  - q1
"""
    )
    t0 = time.monotonic()
    Runner(bat_rate, _index(), annotators={"paced": TrackingBackend()}).run(
        [{"i": i} for i in range(4)],
        threads=4,
    )
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.11


def test_fail_fast_cancellation_on_budget_exceeded(tmp_path: Path):
    calls = 0
    lock = threading.Lock()

    class CostlyBackend(Backend):
        name = "costly"

        @property
        def cache_identity(self) -> str:
            return "costly:v1"

        @property
        def default_usd_per_call(self) -> float:
            # Low default quote so pre-flight passes, then actual cost trips mid-run budget.
            return 0.001

        def decide(self, state, questions):
            nonlocal calls
            time.sleep(0.02)
            with lock:
                calls += 1
            return DecideResult(
                answers={k: Answer(choice="a") for k in questions},
                cost_usd=0.25,
            )

    cache_path = tmp_path / "cancel_cache.jsonl"
    bat = Battery.from_yaml_str("- q1")
    rows = [{"i": i} for i in range(30)]
    runner = Runner(bat, _index(), backend=CostlyBackend(), cache=cache_path)

    with pytest.raises(BudgetExceededError):
        runner.run(rows, threads=2, max_usd=0.40)

    # Cancelled early: far fewer than 30 rows ran, and completed calls were cached.
    assert calls < 10
    assert len(AnswerCache(cache_path)) == calls
