"""Generic Decisions API annotator backend (OpenRouter and compatible endpoints)."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

from ..errors import BackendError
from ..question import RenderedQuestion
from . import Answer, Backend, DecideResult


class DecisionsBackend(Backend):
    """Annotator backend for OpenRouter's Decisions API (or compatible endpoints).

    Works with any model supported by the Decisions API (e.g. `typesafe/jev-1.13`
    or other Decisions models). Subclass and override `DEFAULT_MODEL`, `MODEL_ENV`,
    `_build_payload`, or `_parse_response` for model presets or compatible servers.
    """

    name = "decisions"
    DEFAULT_URL = "https://openrouter.ai/api/alpha/decisions"
    DEFAULT_MODEL: str | None = None
    MODEL_ENV: str = "DECISIONS_MODEL"
    DEFAULT_API_KEY_ENV: str = "OPENROUTER_API_KEY"
    DEFAULT_USD_PER_CALL: float = 0.00012

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        url: str | None = None,
        timeout: float = 90.0,
        retries: int = 4,
        pool_maxsize: int = 32,
        usd_per_call: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        resolved_model = model or os.environ.get(self.MODEL_ENV) or self.DEFAULT_MODEL
        if not resolved_model:
            raise BackendError(
                f"Backend {self.name!r} requires a 'model' (set in battery YAML, "
                f"--model, or ${self.MODEL_ENV})."
            )
        self.model = resolved_model
        self._api_key = api_key
        self._api_key_env = api_key_env or self.DEFAULT_API_KEY_ENV
        self.url = url or self.DEFAULT_URL
        self.timeout = timeout
        self.retries = max(1, int(retries))
        self._usd_per_call = (
            float(usd_per_call) if usd_per_call is not None else self.DEFAULT_USD_PER_CALL
        )
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self.extra_body = dict(extra_body) if extra_body else {}

        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def cache_identity(self) -> str:
        # Share cache entries across `backend: jev` and `backend: decisions` when
        # targeting the same model and endpoint.
        if self.url == self.DEFAULT_URL:
            return f"decisions:{self.model}"
        parsed = urlparse(self.url)
        endpoint = f"{parsed.netloc}{parsed.path}".rstrip("/")
        return f"decisions@{endpoint}:{self.model}"

    @property
    def supports_probabilities(self) -> bool:
        return True

    @property
    def default_usd_per_call(self) -> float:
        return self._usd_per_call

    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get(self._api_key_env)
        if not key:
            raise BackendError(
                f"Missing API key for {self.name!r} backend: set environment variable "
                f"{self._api_key_env!r} or pass api_key=...."
            )
        return key

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {api_key}"}
        headers.update(self.extra_headers)
        return headers

    def _build_payload(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> dict[str, Any]:
        payload_questions = {
            alias: {
                "type": "choice",
                "instructions": rq.instructions,
                "criteria": rq.choices,
            }
            for alias, rq in questions.items()
        }
        body: dict[str, Any] = {
            "model": self.model,
            "state": dict(state),
            "questions": payload_questions,
        }
        if self.extra_body:
            body.update(self.extra_body)
        return body

    def _parse_response(
        self,
        data: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        raw_answers = data.get("answers") or {}
        answers: dict[str, Answer] = {}
        for alias in questions:
            entry = raw_answers.get(alias) or {}
            probs_raw = entry.get("probabilities")
            probs = (
                {str(k): float(v) for k, v in probs_raw.items()}
                if isinstance(probs_raw, dict)
                else None
            )
            conf_raw = entry.get("confidence")
            confidence = float(conf_raw) if conf_raw is not None else None
            answers[alias] = Answer(
                choice=entry.get("choice"),
                probabilities=probs,
                confidence=confidence,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        cost_usd: float | None = None
        if usage and "cost" in usage and usage["cost"] is not None:
            try:
                cost_usd = float(usage["cost"])
            except (TypeError, ValueError):
                cost_usd = None

        return DecideResult(answers=answers, cost_usd=cost_usd, usage=usage)

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        key = self._resolve_api_key()
        headers = self._build_headers(key)
        body = self._build_payload(state, questions)

        last_err = ""
        for attempt in range(self.retries):
            try:
                resp = self._session.post(
                    self.url,
                    headers=headers,
                    json=body,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_err = f"network error: {exc}"
                if attempt + 1 < self.retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise BackendError(
                    f"Decisions API request failed after {self.retries} attempts: {last_err}"
                ) from exc

            if resp.status_code == 200:
                return self._parse_response(resp.json(), questions)

            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            # Fail fast on non-retryable client errors (except 408 / 429).
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
                raise BackendError(f"Decisions API error: {last_err}")

            if attempt + 1 < self.retries:
                time.sleep(2 * (attempt + 1))

        raise BackendError(f"Decisions API error after {self.retries} attempts: {last_err}")
