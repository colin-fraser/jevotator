"""Wave-batched battery runner supporting per-question annotators, caching, quoting, and budgets."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import Answer, Backend, get_backend
from .battery import AnnotatorSpec, Battery, QuestionNode
from .cache import AnswerCache
from .errors import BatteryValidationError, BudgetExceededError
from .question import QuestionIndex, RenderedQuestion, canonical_sha


@dataclass(frozen=True)
class ItemResult:
    """Annotation result for a single input row."""

    index: int
    row: dict[str, Any]
    state: dict[str, Any]
    answers: dict[str, Answer]
    waves: int
    api_calls: int
    cache_hits: int
    cost_usd: float


@dataclass(frozen=True)
class BackendQuote:
    """Per-backend work and cost breakdown inside a Quote."""

    backend_id: str
    known_cached_questions: int
    known_uncached_questions: int
    known_uncached_calls: int
    max_conditional_calls: int
    usd_per_call: float
    usd_per_call_source: str
    est_usd_min: float
    est_usd_max: float


@dataclass(frozen=True)
class Quote:
    """Dry-run work and cost estimate for running a battery over a dataset."""

    battery_name: str
    backend_id: str
    n_items: int
    known_cached_questions: int
    known_uncached_questions: int
    known_uncached_calls: int
    max_conditional_calls: int
    usd_per_call: float
    usd_per_call_source: str
    est_usd_min: float
    est_usd_max: float
    by_backend: dict[str, BackendQuote] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Battery:        {self.battery_name}",
            f"Backend:        {self.backend_id}",
            f"Items:          {self.n_items}",
            f"Cached Qs:      {self.known_cached_questions}",
            f"Uncached Qs:    {self.known_uncached_questions} (known)",
            f"API calls:      {self.known_uncached_calls} known"
            + (
                f" (up to {self.known_uncached_calls + self.max_conditional_calls} if all branches fire)"
                if self.max_conditional_calls > 0
                else ""
            ),
        ]
        if len(self.by_backend) <= 1:
            lines.append(f"Rate:           ${self.usd_per_call:.5f}/call ({self.usd_per_call_source})")
        else:
            lines.append("By backend:")
            for bid, bq in self.by_backend.items():
                cond = (
                    f" (+{bq.max_conditional_calls} cond)"
                    if bq.max_conditional_calls > 0
                    else ""
                )
                lines.append(
                    f"  - {bid}: {bq.known_uncached_calls} known{cond} calls, "
                    f"${bq.est_usd_min:.4f}"
                    + (f"..${bq.est_usd_max:.4f}" if bq.max_conditional_calls > 0 else "")
                    + f" (@ ${bq.usd_per_call:.5f}/call {bq.usd_per_call_source})"
                )
        lines.append(
            f"Estimated USD:  ${self.est_usd_min:.4f}"
            + (
                f" .. ${self.est_usd_max:.4f} (worst-case branches)"
                if self.max_conditional_calls > 0
                else ""
            )
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class RunResult:
    """Aggregate result of running a battery over a dataset."""

    battery: Battery
    index: QuestionIndex
    items: list[ItemResult]
    total_api_calls: int
    total_cache_hits: int
    total_cost_usd: float
    elapsed_seconds: float
    alias_supports_probabilities: dict[str, bool] = field(default_factory=dict)

    def to_flat_rows(self, include_probabilities: bool = True) -> list[dict[str, Any]]:
        """Flatten results to one dict per item with `<alias>` and `p_<alias>_<choice>` columns."""
        aliases = self.battery.unique_aliases()
        out: list[dict[str, Any]] = []
        for item in self.items:
            rec: dict[str, Any] = dict(item.row)
            for alias, qid in aliases:
                ans = item.answers.get(alias)
                rec[alias] = ans.choice if ans is not None else None
                emit_probs = include_probabilities and self.alias_supports_probabilities.get(alias, True)
                if emit_probs:
                    q = self.index[qid]
                    probs = ans.probabilities if ans is not None else None
                    for choice_name in q.choices:
                        col = f"p_{alias}_{choice_name}"
                        rec[col] = probs.get(choice_name) if probs is not None else None
            out.append(rec)
        return out

    def to_nested_records(self) -> list[dict[str, Any]]:
        """Serialize results as structured dicts with nested `answers` per item."""
        out: list[dict[str, Any]] = []
        for item in self.items:
            out.append(
                {
                    **item.row,
                    "answers": {alias: ans.to_dict() for alias, ans in item.answers.items()},
                }
            )
        return out


class Runner:
    """Executes a Battery over rows using one or more pluggable Backends and an AnswerCache."""

    def __init__(
        self,
        battery: Battery,
        index: QuestionIndex,
        backend: Backend | None = None,
        cache: AnswerCache | str | Path | None = None,
        annotators: Mapping[str, Backend] | None = None,
    ) -> None:
        self.battery = battery
        self.index = index
        self._override_backend = backend
        self._named_backends: dict[str, Backend] = dict(annotators) if annotators else {}
        self._spec_cache: dict[tuple[str, str | None, str], Backend] = {}

        # Primary/default backend (convenience attribute for single-backend callers).
        if backend is not None:
            self.backend = backend
        elif battery.default_annotator and battery.default_annotator in self._named_backends:
            self.backend = self._named_backends[battery.default_annotator]
        else:
            self.backend = self._instantiate_spec(battery.default_spec())

        if isinstance(cache, AnswerCache):
            self.cache: AnswerCache | None = cache
        elif cache is not None:
            self.cache = AnswerCache(cache)
        else:
            self.cache = None

    def _instantiate_spec(self, spec: AnnotatorSpec) -> Backend:
        key = spec.key()
        if key not in self._spec_cache:
            self._spec_cache[key] = get_backend(
                spec.backend,
                model=spec.model,
                **spec.backend_config,
            )
        return self._spec_cache[key]

    def backend_for(self, node: QuestionNode) -> Backend:
        """Resolve the Backend instance that will execute a given QuestionNode."""
        if self._override_backend is not None:
            return self._override_backend

        # If a named annotator was supplied directly to Runner(..., annotators={...})
        # and the node has no inline backend/model/config overrides, use that instance directly.
        has_inline_override = (
            node.backend is not None or node.model is not None or bool(node.backend_config)
        )
        if not has_inline_override:
            if node.annotator is not None and node.annotator in self._named_backends:
                return self._named_backends[node.annotator]
            if (
                node.annotator is None
                and self.battery.default_annotator is not None
                and self.battery.default_annotator in self._named_backends
            ):
                return self._named_backends[self.battery.default_annotator]

        spec = self.battery.resolve_annotator(node)
        return self._instantiate_spec(spec)

    def resolved_backends(self) -> list[Backend]:
        """Ordered list of distinct Backend instances used across all nodes in the battery."""
        seen: dict[str, Backend] = {}
        for node in self.battery.all_nodes():
            be = self.backend_for(node)
            if be.cache_identity not in seen:
                seen[be.cache_identity] = be
        return list(seen.values())

    def validate(self, rows: Sequence[Mapping[str, Any]] | None = None) -> list[str]:
        """Validate battery against question index, each node's backend, and optional input rows."""
        input_cols: set[str] | None = None
        if rows:
            first_keys = set(rows[0].keys())
            input_cols = set(first_keys)
            for r in rows[1:]:
                input_cols &= set(r.keys())

        def _supports_probs(node: QuestionNode) -> bool:
            try:
                return self.backend_for(node).supports_probabilities
            except BatteryValidationError:
                return True  # already reported by battery.validate's annotator check

        def _backend_name(node: QuestionNode) -> str:
            try:
                return self.backend_for(node).name
            except BatteryValidationError:
                return node.backend or self.battery.backend

        return self.battery.validate(
            self.index,
            input_columns=input_cols,
            supports_probabilities=_supports_probs,
            backend_name=_backend_name,
        )

    def _usd_per_call(self, backend: Backend) -> tuple[float, str]:
        if self.cache is not None:
            obs = self.cache.mean_cost_per_call(backend.cache_identity)
            if obs is not None:
                return obs, "observed"
        return backend.default_usd_per_call, "default"

    def quote(self, rows: Sequence[Mapping[str, Any]]) -> Quote:
        """Estimate uncached work and USD cost across all backends without making API calls."""
        self.validate(rows)

        # Ensure every distinct backend used in this battery appears in the breakdown.
        backends_by_id: dict[str, Backend] = {
            be.cache_identity: be for be in self.resolved_backends()
        }
        cached_q: dict[str, int] = {bid: 0 for bid in backends_by_id}
        uncached_q: dict[str, int] = {bid: 0 for bid in backends_by_id}
        uncached_calls: dict[str, int] = {bid: 0 for bid in backends_by_id}
        cond_calls: dict[str, int] = {bid: 0 for bid in backends_by_id}

        for row in rows:
            state = self.battery.extract_state(row)
            state_sha = canonical_sha(state)

            active: list[QuestionNode] = list(self.battery.roots)
            answered: dict[str, Answer] = {}
            uncached_parents: list[QuestionNode] = []

            while active:
                wave_nodes = _dedupe_wave(active, answered)
                if not wave_nodes:
                    break
                next_active: list[QuestionNode] = []
                wave_missed_backends: set[str] = set()

                for node in wave_nodes:
                    be = self.backend_for(node)
                    bid = be.cache_identity
                    q = self.index[node.question_id]
                    rq = q.render(self.battery.resolve_params(node, q, row))
                    hit = self.cache.get(bid, state_sha, rq.sha) if self.cache else None
                    if hit is not None:
                        cached_q[bid] += 1
                        answered[node.alias] = hit
                        for br in node.branches:
                            if br.trigger.matches(hit.choice, hit.probabilities):
                                next_active.extend(br.children)
                    else:
                        uncached_q[bid] += 1
                        wave_missed_backends.add(bid)
                        uncached_parents.append(node)

                for bid in wave_missed_backends:
                    uncached_calls[bid] += 1
                active = next_active

            if uncached_parents:
                for bid, extra in _max_remaining_calls_by_backend(
                    uncached_parents, self.backend_for
                ).items():
                    cond_calls[bid] = cond_calls.get(bid, 0) + extra

        by_backend: dict[str, BackendQuote] = {}
        for bid, be in backends_by_id.items():
            rate, src = self._usd_per_call(be)
            kc = uncached_calls[bid]
            mc = cond_calls[bid]
            by_backend[bid] = BackendQuote(
                backend_id=bid,
                known_cached_questions=cached_q[bid],
                known_uncached_questions=uncached_q[bid],
                known_uncached_calls=kc,
                max_conditional_calls=mc,
                usd_per_call=rate,
                usd_per_call_source=src,
                est_usd_min=kc * rate,
                est_usd_max=(kc + mc) * rate,
            )

        total_cached_q = sum(bq.known_cached_questions for bq in by_backend.values())
        total_uncached_q = sum(bq.known_uncached_questions for bq in by_backend.values())
        total_known_calls = sum(bq.known_uncached_calls for bq in by_backend.values())
        total_cond_calls = sum(bq.max_conditional_calls for bq in by_backend.values())
        total_min = sum(bq.est_usd_min for bq in by_backend.values())
        total_max = sum(bq.est_usd_max for bq in by_backend.values())

        if len(by_backend) == 1:
            only = next(iter(by_backend.values()))
            top_bid = only.backend_id
            top_rate = only.usd_per_call
            top_src = only.usd_per_call_source
        else:
            top_bid = ", ".join(by_backend.keys())
            top_rate = (total_min / total_known_calls) if total_known_calls else 0.0
            top_src = "mixed"

        return Quote(
            battery_name=self.battery.name,
            backend_id=top_bid,
            n_items=len(rows),
            known_cached_questions=total_cached_q,
            known_uncached_questions=total_uncached_q,
            known_uncached_calls=total_known_calls,
            max_conditional_calls=total_cond_calls,
            usd_per_call=top_rate,
            usd_per_call_source=top_src,
            est_usd_min=total_min,
            est_usd_max=total_max,
            by_backend=by_backend,
        )

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        threads: int = 8,
        max_usd: float | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> RunResult:
        """Execute the battery over all rows in parallel waves."""
        self.validate(rows)
        if max_usd is not None:
            q = self.quote(rows)
            if q.est_usd_min > max_usd:
                raise BudgetExceededError(
                    f"Estimated minimum cost ${q.est_usd_min:.4f} exceeds max_usd=${max_usd:.4f} "
                    f"({q.known_uncached_calls} known uncached calls). Aborting before any API calls."
                )

        # Pre-instantiate all backends before spawning worker threads.
        alias_probs = {
            node.alias: self.backend_for(node).supports_probabilities
            for node in self.battery.all_nodes()
        }

        t0 = time.monotonic()
        total = len(rows)
        spend_lock = threading.Lock()
        spent_usd = 0.0
        completed = 0

        def _check_budget(delta: float = 0.0) -> None:
            nonlocal spent_usd
            with spend_lock:
                spent_usd += delta
                if max_usd is not None and spent_usd > max_usd:
                    raise BudgetExceededError(
                        f"Cumulative spend ${spent_usd:.4f} exceeded max_usd=${max_usd:.4f}. "
                        f"Completed answers have been saved to cache."
                    )

        def _run_one(idx_row: tuple[int, Mapping[str, Any]]) -> ItemResult:
            nonlocal completed
            idx, row = idx_row
            res = self._execute_row(idx, row, check_budget=_check_budget)
            with spend_lock:
                completed += 1
                done = completed
            if on_progress is not None:
                on_progress(done, total)
            return res

        indexed = list(enumerate(rows))
        if threads <= 1 or len(indexed) <= 1:
            items = [_run_one(pair) for pair in indexed]
        else:
            with ThreadPoolExecutor(max_workers=threads) as ex:
                items = list(ex.map(_run_one, indexed))

        elapsed = time.monotonic() - t0
        return RunResult(
            battery=self.battery,
            index=self.index,
            items=items,
            total_api_calls=sum(it.api_calls for it in items),
            total_cache_hits=sum(it.cache_hits for it in items),
            total_cost_usd=sum(it.cost_usd for it in items),
            elapsed_seconds=elapsed,
            alias_supports_probabilities=alias_probs,
        )

    def _execute_row(
        self,
        idx: int,
        row: Mapping[str, Any],
        check_budget: Callable[[float], None],
    ) -> ItemResult:
        state = self.battery.extract_state(row)
        state_sha = canonical_sha(state)

        active: list[QuestionNode] = list(self.battery.roots)
        answered: dict[str, Answer] = {}
        waves = 0
        api_calls = 0
        cache_hits = 0
        cost_usd = 0.0

        while active:
            wave_nodes = _dedupe_wave(active, answered)
            if not wave_nodes:
                break
            waves += 1

            # Group uncached nodes in this wave by their target backend so each
            # annotator receives a single batched call for its sibling questions.
            uncached_by_backend: dict[str, tuple[Backend, list[tuple[QuestionNode, RenderedQuestion]]]] = {}

            for node in wave_nodes:
                be = self.backend_for(node)
                bid = be.cache_identity
                q = self.index[node.question_id]
                rq = q.render(self.battery.resolve_params(node, q, row))
                hit = self.cache.get(bid, state_sha, rq.sha) if self.cache else None
                if hit is not None:
                    answered[node.alias] = hit
                    cache_hits += 1
                else:
                    if bid not in uncached_by_backend:
                        uncached_by_backend[bid] = (be, [])
                    uncached_by_backend[bid][1].append((node, rq))

            for bid, (be, group) in uncached_by_backend.items():
                check_budget(0.0)
                batch_qs = {node.alias: rq for node, rq in group}
                result = be.decide(state, batch_qs)
                api_calls += 1

                call_cost = result.cost_usd
                if call_cost is not None:
                    cost_usd += call_cost

                cache_entries: list[tuple[str, str, Answer]] = []
                for node, rq in group:
                    ans = result.answers.get(node.alias, Answer(choice=None))
                    answered[node.alias] = ans
                    cache_entries.append((node.question_id, rq.sha, ans))

                if self.cache is not None:
                    self.cache.put_batch(
                        backend_id=bid,
                        state_sha=state_sha,
                        entries=cache_entries,
                        call_cost_usd=call_cost,
                        call_id=uuid.uuid4().hex[:12],
                        usage=result.usage,
                    )

                if call_cost is not None:
                    check_budget(call_cost)

            next_active: list[QuestionNode] = []
            for node in wave_nodes:
                ans = answered[node.alias]
                for br in node.branches:
                    if br.trigger.matches(ans.choice, ans.probabilities):
                        next_active.extend(br.children)
            active = next_active

        return ItemResult(
            index=idx,
            row=dict(row),
            state=state,
            answers=answered,
            waves=waves,
            api_calls=api_calls,
            cache_hits=cache_hits,
            cost_usd=cost_usd,
        )


def _dedupe_wave(
    nodes: Sequence[QuestionNode],
    answered: Mapping[str, Answer],
) -> list[QuestionNode]:
    out: list[QuestionNode] = []
    seen: set[str] = set()
    for node in nodes:
        if node.alias in answered or node.alias in seen:
            continue
        seen.add(node.alias)
        out.append(node)
    return out


def _max_remaining_calls_by_backend(
    uncached_parents: Sequence[QuestionNode],
    backend_for: Callable[[QuestionNode], Backend],
) -> dict[str, int]:
    """Upper bound on additional conditional wave calls per backend below uncached parents."""
    # Level-by-level BFS over all possible child nodes under uncached_parents:
    # at each depth >= 1, each distinct backend present in that level takes at most 1 call.
    counts: dict[str, int] = {}
    frontier: list[QuestionNode] = [
        child
        for parent in uncached_parents
        for br in parent.branches
        for child in br.children
    ]
    while frontier:
        seen_bids: set[str] = set()
        next_frontier: list[QuestionNode] = []
        for node in frontier:
            seen_bids.add(backend_for(node).cache_identity)
            for br in node.branches:
                next_frontier.extend(br.children)
        for bid in seen_bids:
            counts[bid] = counts.get(bid, 0) + 1
        frontier = next_frontier
    return counts
