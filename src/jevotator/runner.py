"""Wave-batched parallel battery runner with per-annotator limits, caching, quoting, and budgets."""

from __future__ import annotations

import contextlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import Answer, Backend, DecideResult, get_backend
from .battery import AnnotatorSpec, Battery, QuestionNode
from .cache import AnswerCache
from .errors import BatteryValidationError, BudgetExceededError
from .question import QuestionIndex, RenderedQuestion, canonical_sha


class _CancelledError(Exception):
    """Internal signal used to stop worker threads cleanly when another thread fails."""


class _BackendLimiter:
    """Thread-safe per-backend concurrency semaphore and optional rate limiter (requests/sec)."""

    def __init__(
        self,
        max_concurrency: int | None = None,
        rate_limit: float | None = None,
    ) -> None:
        self.max_concurrency = max_concurrency
        self.rate_limit = rate_limit
        self._sem = threading.Semaphore(max_concurrency) if max_concurrency else None
        self._min_interval = (1.0 / rate_limit) if rate_limit else None
        self._rate_lock = threading.Lock()
        self._next_allowed = 0.0

    @contextlib.contextmanager
    def acquire(self, stop_event: threading.Event | None = None) -> Iterator[None]:
        if self._sem is not None:
            self._sem.acquire()
        try:
            if stop_event is not None and stop_event.is_set():
                raise _CancelledError()
            if self._min_interval is not None:
                sleep_for = 0.0
                with self._rate_lock:
                    now = time.monotonic()
                    if now < self._next_allowed:
                        sleep_for = self._next_allowed - now
                        self._next_allowed += self._min_interval
                    else:
                        self._next_allowed = now + self._min_interval
                if sleep_for > 0:
                    if stop_event is not None:
                        if stop_event.wait(timeout=sleep_for):
                            raise _CancelledError()
                    else:
                        time.sleep(sleep_for)
            yield
        finally:
            if self._sem is not None:
                self._sem.release()


def _ensure_http_pool_size(backend: Backend, target_size: int) -> None:
    """Scale requests.Session adapter pool if threads exceed the backend's initial pool_maxsize."""
    session = getattr(backend, "_session", None)
    if session is None or target_size <= 32:
        return
    try:
        from requests.adapters import HTTPAdapter
    except ImportError:
        return
    adapter = HTTPAdapter(pool_connections=target_size, pool_maxsize=target_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)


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
                q = self.index[qid]
                ans = item.answers.get(alias)
                val = ans.value if ans is not None else None
                if isinstance(val, (dict, list)):
                    rec[alias] = json.dumps(val, ensure_ascii=False)
                else:
                    rec[alias] = val
                emit_probs = (
                    include_probabilities
                    and q.kind == "choice"
                    and self.alias_supports_probabilities.get(alias, True)
                )
                if emit_probs:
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
    """Executes a Battery over rows in parallel using pluggable Backends and an AnswerCache."""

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

    def _build_limiters(self) -> dict[str, _BackendLimiter]:
        """Build per-backend concurrency/rate limiters from battery annotator specs."""
        max_conc: dict[str, int | None] = {}
        rate_lim: dict[str, float | None] = {}

        for node in self.battery.all_nodes():
            be = self.backend_for(node)
            bid = be.cache_identity
            try:
                spec = self.battery.resolve_annotator(node)
            except BatteryValidationError:
                continue
            if spec.max_concurrency is not None:
                prev = max_conc.get(bid)
                max_conc[bid] = spec.max_concurrency if prev is None else min(prev, spec.max_concurrency)
            if spec.rate_limit is not None:
                prev_r = rate_lim.get(bid)
                rate_lim[bid] = spec.rate_limit if prev_r is None else min(prev_r, spec.rate_limit)

        limiters: dict[str, _BackendLimiter] = {}
        for bid in set(max_conc) | set(rate_lim):
            limiters[bid] = _BackendLimiter(
                max_concurrency=max_conc.get(bid),
                rate_limit=rate_lim.get(bid),
            )
        return limiters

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
                return True

        def _backend_name(node: QuestionNode) -> str:
            try:
                return self.backend_for(node).name
            except BatteryValidationError:
                return node.backend or self.battery.backend

        def _supported_types(node: QuestionNode) -> frozenset[str]:
            try:
                return self.backend_for(node).supported_question_types
            except BatteryValidationError:
                return frozenset({"choice", "text", "json"})

        return self.battery.validate(
            self.index,
            input_columns=input_cols,
            supports_probabilities=_supports_probs,
            backend_name=_backend_name,
            supported_question_types=_supported_types,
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
                    rq = q.render(self.battery.resolve_params(node, q, row, answered=answered))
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
        """Execute the battery over all rows in parallel waves.

        Parallelism operates at two levels:
        1. Across rows: up to `threads` rows execute concurrently.
        2. Within a wave: when a wave sends questions to multiple distinct backends,
           those backend calls execute concurrently on a dedicated wave pool.
        Per-annotator `max_concurrency` and `rate_limit` caps are enforced across all threads.
        """
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")

        self.validate(rows)
        if max_usd is not None:
            q = self.quote(rows)
            if q.est_usd_min > max_usd:
                raise BudgetExceededError(
                    f"Estimated minimum cost ${q.est_usd_min:.4f} exceeds max_usd=${max_usd:.4f} "
                    f"({q.known_uncached_calls} known uncached calls). Aborting before any API calls."
                )

        # Pre-instantiate all backends and scale HTTP pools before spawning worker threads.
        backends = self.resolved_backends()
        for be in backends:
            _ensure_http_pool_size(be, threads * max(1, len(backends)))

        alias_probs = {
            node.alias: self.backend_for(node).supports_probabilities
            for node in self.battery.all_nodes()
        }
        limiters = self._build_limiters()

        t0 = time.monotonic()
        total = len(rows)
        spend_lock = threading.Lock()
        stop_event = threading.Event()
        spent_usd = 0.0
        completed = 0

        def _check_budget(delta: float = 0.0) -> None:
            nonlocal spent_usd
            with spend_lock:
                spent_usd += delta
                if max_usd is not None and spent_usd > max_usd:
                    stop_event.set()
                    raise BudgetExceededError(
                        f"Cumulative spend ${spent_usd:.4f} exceeded max_usd=${max_usd:.4f}. "
                        f"Completed answers have been saved to cache."
                    )

        use_wave_pool = threads > 1 and len(backends) > 1
        wave_pool_workers = min(threads * len(backends), 64) if use_wave_pool else 0

        with contextlib.ExitStack() as stack:
            wave_pool: ThreadPoolExecutor | None = (
                stack.enter_context(ThreadPoolExecutor(max_workers=wave_pool_workers))
                if use_wave_pool
                else None
            )

            def _run_one(idx: int, row: Mapping[str, Any]) -> ItemResult:
                nonlocal completed
                if stop_event.is_set():
                    raise _CancelledError()
                res = self._execute_row(
                    idx,
                    row,
                    check_budget=_check_budget,
                    limiters=limiters,
                    stop_event=stop_event,
                    wave_pool=wave_pool,
                )
                with spend_lock:
                    completed += 1
                    done = completed
                if on_progress is not None:
                    on_progress(done, total)
                return res

            ordered_items: list[ItemResult | None] = [None] * total
            if threads == 1 or total <= 1:
                for idx, row in enumerate(rows):
                    ordered_items[idx] = _run_one(idx, row)
            else:
                row_pool = stack.enter_context(ThreadPoolExecutor(max_workers=threads))
                futures: dict[Future[ItemResult], int] = {
                    row_pool.submit(_run_one, idx, row): idx for idx, row in enumerate(rows)
                }
                first_error: BaseException | None = None
                try:
                    for fut in as_completed(futures):
                        idx = futures[fut]
                        try:
                            ordered_items[idx] = fut.result()
                        except _CancelledError:
                            continue
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
                                stop_event.set()
                                for pending in futures:
                                    pending.cancel()
                except BaseException:
                    stop_event.set()
                    for pending in futures:
                        pending.cancel()
                    raise

                if first_error is not None:
                    raise first_error

        items = [it for it in ordered_items if it is not None]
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

    def _call_backend_group(
        self,
        bid: str,
        be: Backend,
        state: Mapping[str, Any],
        state_sha: str,
        group: list[tuple[QuestionNode, RenderedQuestion]],
        check_budget: Callable[[float], None],
        limiter: _BackendLimiter | None,
        stop_event: threading.Event,
    ) -> tuple[dict[str, Answer], float | None]:
        if stop_event.is_set():
            raise _CancelledError()
        check_budget(0.0)
        batch_qs = {node.alias: rq for node, rq in group}

        if limiter is not None:
            with limiter.acquire(stop_event):
                result: DecideResult = be.decide(state, batch_qs)
        else:
            result = be.decide(state, batch_qs)

        call_cost = result.cost_usd
        group_answers: dict[str, Answer] = {}
        cache_entries: list[tuple[str, str, Answer]] = []
        for node, rq in group:
            ans = result.answers.get(node.alias, Answer(choice=None))
            group_answers[node.alias] = ans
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

        return group_answers, call_cost

    def _execute_row(
        self,
        idx: int,
        row: Mapping[str, Any],
        check_budget: Callable[[float], None],
        limiters: Mapping[str, _BackendLimiter],
        stop_event: threading.Event,
        wave_pool: ThreadPoolExecutor | None,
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
            if stop_event.is_set():
                raise _CancelledError()
            wave_nodes = _dedupe_wave(active, answered)
            if not wave_nodes:
                break
            waves += 1

            uncached_by_backend: dict[str, tuple[Backend, list[tuple[QuestionNode, RenderedQuestion]]]] = {}

            for node in wave_nodes:
                be = self.backend_for(node)
                bid = be.cache_identity
                q = self.index[node.question_id]
                rq = q.render(self.battery.resolve_params(node, q, row, answered=answered))
                hit = self.cache.get(bid, state_sha, rq.sha) if self.cache else None
                if hit is not None:
                    answered[node.alias] = hit
                    cache_hits += 1
                else:
                    if bid not in uncached_by_backend:
                        uncached_by_backend[bid] = (be, [])
                    uncached_by_backend[bid][1].append((node, rq))

            if len(uncached_by_backend) == 1 or wave_pool is None:
                for bid, (be, group) in uncached_by_backend.items():
                    group_answers, call_cost = self._call_backend_group(
                        bid,
                        be,
                        state,
                        state_sha,
                        group,
                        check_budget=check_budget,
                        limiter=limiters.get(bid),
                        stop_event=stop_event,
                    )
                    answered.update(group_answers)
                    api_calls += 1
                    if call_cost is not None:
                        cost_usd += call_cost
            elif len(uncached_by_backend) > 1:
                # Dispatch distinct backends within the same wave concurrently.
                sub_futures = [
                    wave_pool.submit(
                        self._call_backend_group,
                        bid,
                        be,
                        state,
                        state_sha,
                        group,
                        check_budget,
                        limiters.get(bid),
                        stop_event,
                    )
                    for bid, (be, group) in uncached_by_backend.items()
                ]
                wave_err: BaseException | None = None
                for fut in sub_futures:
                    try:
                        group_answers, call_cost = fut.result()
                        answered.update(group_answers)
                        api_calls += 1
                        if call_cost is not None:
                            cost_usd += call_cost
                    except BaseException as exc:
                        if wave_err is None:
                            wave_err = exc
                if wave_err is not None:
                    raise wave_err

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
