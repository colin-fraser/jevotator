"""Thread-safe, append-only JSONL content-addressed cache for question answers."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .backends import Answer

CacheKey = tuple[str, str, str]  # (backend_cache_identity, state_sha, question_sha)


class AnswerCache:
    """Per-question content-addressed cache backed by an append-only JSONL file.

    Keyed by (backend.cache_identity, sha(state), sha(rendered_question)), so
    rearranging questions into new batteries or editing unrelated questions
    maximizes cache reuse.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._mem: dict[CacheKey, Answer] = {}
        self._call_costs: dict[str, list[float]] = {}
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        seen_calls: set[tuple[str, str]] = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate a partially written trailing line after a crash.
                continue
            backend_id = rec.get("backend")
            state_sha = rec.get("state_sha")
            question_sha = rec.get("question_sha")
            ans_raw = rec.get("answer")
            if not (backend_id and state_sha and question_sha and isinstance(ans_raw, dict)):
                continue
            self._mem[(backend_id, state_sha, question_sha)] = Answer.from_dict(ans_raw)

            call_cost = rec.get("call_cost_usd")
            call_id = rec.get("call_id")
            if isinstance(call_cost, (int, float)) and call_cost >= 0:
                if call_id is None or (backend_id, call_id) not in seen_calls:
                    if call_id is not None:
                        seen_calls.add((backend_id, call_id))
                    self._call_costs.setdefault(backend_id, []).append(float(call_cost))

    def get(self, backend_id: str, state_sha: str, question_sha: str) -> Answer | None:
        with self._lock:
            return self._mem.get((backend_id, state_sha, question_sha))

    def put_batch(
        self,
        backend_id: str,
        state_sha: str,
        entries: list[tuple[str, str, Answer]],  # (question_id, question_sha, answer)
        call_cost_usd: float | None = None,
        call_id: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        """Persist a wave of newly answered questions atomically under a lock."""
        if not entries:
            return
        with self._lock:
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    for qid, qsha, ans in entries:
                        record: dict[str, Any] = {
                            "backend": backend_id,
                            "state_sha": state_sha,
                            "question_sha": qsha,
                            "question_id": qid,
                            "answer": ans.to_dict(),
                        }
                        if call_cost_usd is not None:
                            record["call_cost_usd"] = call_cost_usd
                        if call_id is not None:
                            record["call_id"] = call_id
                        if usage is not None:
                            record["usage"] = usage
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()

            for _, qsha, ans in entries:
                self._mem[(backend_id, state_sha, qsha)] = ans

            if call_cost_usd is not None and call_cost_usd >= 0:
                self._call_costs.setdefault(backend_id, []).append(float(call_cost_usd))

    def mean_cost_per_call(self, backend_id: str, min_samples: int = 10) -> float | None:
        """Observed average cost per API call for this backend, if enough samples exist."""
        with self._lock:
            costs = self._call_costs.get(backend_id)
            if not costs or len(costs) < min_samples:
                return None
            return sum(costs) / len(costs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._mem)
