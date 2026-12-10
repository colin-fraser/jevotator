"""OpenAI-compatible Chat Completions API annotator backend."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

from ..errors import BackendError
from ..question import RenderedQuestion, canonical_sha
from . import Answer, Backend, DecideResult

_DEFAULT_SYSTEM_PROMPT = (
    "You are a precise text annotation assistant. For each question, read the "
    "input fields carefully, apply the choice criteria strictly, and respond ONLY "
    "with a valid JSON object matching the requested schema."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class ChatBackend(Backend):
    """Annotator backend using any OpenAI-compatible Chat Completions API.

    Works out of the box with OpenRouter (default), OpenAI, and local OpenAI-compatible
    servers (vLLM, Ollama, LM Studio, etc.) via `url`.
    """

    name = "chat"
    DEFAULT_URL = "https://openrouter.ai/api/v1/chat/completions"
    MODEL_ENV = "CHAT_MODEL"
    URL_ENV = "CHAT_API_URL"
    DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"
    DEFAULT_USD_PER_CALL = 0.0

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
        response_format: str = "auto",
        reasoning: bool = False,
        timeout: float = 90.0,
        retries: int = 4,
        pool_maxsize: int = 32,
        usd_per_call: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        resolved_model = model or os.environ.get(self.MODEL_ENV)
        if not resolved_model:
            raise BackendError(
                f"Backend {self.name!r} requires a 'model' (set in battery YAML, "
                f"--model, or ${self.MODEL_ENV})."
            )
        if response_format not in ("auto", "json_schema", "json_object", "none"):
            raise ValueError(
                f"ChatBackend response_format must be 'auto', 'json_schema', 'json_object', "
                f"or 'none'; got {response_format!r}"
            )

        self.model = resolved_model
        self._api_key = api_key
        self._api_key_env = api_key_env
        self.url = url or os.environ.get(self.URL_ENV) or self.DEFAULT_URL
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.system_prompt = system_prompt if system_prompt is not None else _DEFAULT_SYSTEM_PROMPT
        self._custom_system_prompt = system_prompt is not None
        self.response_format = response_format
        self.reasoning = bool(reasoning)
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
        if self.url == self.DEFAULT_URL:
            base = f"chat:{self.model}"
        else:
            parsed = urlparse(self.url)
            endpoint = f"{parsed.netloc}{parsed.path}".rstrip("/")
            base = f"chat@{endpoint}:{self.model}"

        extras: dict[str, Any] = {}
        if self.temperature != 0.0:
            extras["temperature"] = self.temperature
        if self.reasoning:
            extras["reasoning"] = True
        if self._custom_system_prompt:
            extras["system_prompt"] = self.system_prompt
        if not extras:
            return base
        return f"{base}:{canonical_sha(extras)[:8]}"

    @property
    def supports_probabilities(self) -> bool:
        return False

    @property
    def supported_question_types(self) -> frozenset[str]:
        return frozenset({"choice", "text", "json"})

    @property
    def default_usd_per_call(self) -> float:
        return self._usd_per_call

    def _resolve_api_key(self) -> str | None:
        if self._api_key:
            return self._api_key

        if self._api_key_env:
            key = os.environ.get(self._api_key_env)
            if not key:
                raise BackendError(
                    f"Missing API key for {self.name!r} backend: set environment variable "
                    f"{self._api_key_env!r} or pass api_key=...."
                )
            return key

        host = (urlparse(self.url).hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "::1"):
            # Local OpenAI-compatible servers (Ollama, vLLM, LM Studio) often need no key.
            return os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")

        if host == "api.openai.com" or host.endswith(".openai.com"):
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise BackendError(
                    "Missing API key for OpenAI chat endpoint: set OPENAI_API_KEY or pass api_key=...."
                )
            return key

        key = os.environ.get(self.DEFAULT_API_KEY_ENV) or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise BackendError(
                f"Missing API key for {self.name!r} backend: set {self.DEFAULT_API_KEY_ENV!r} "
                f"(or OPENAI_API_KEY) or pass api_key=...."
            )
        return key

    def _build_headers(self, api_key: str | None) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(self.extra_headers)
        return headers

    def _build_user_prompt(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> str:
        lines: list[str] = [
            "### Input",
            "```json",
            json.dumps(dict(state), ensure_ascii=False, indent=2),
            "```",
            "",
            "### Questions",
        ]
        has_choice = False
        has_text = False
        has_json = False
        for alias, rq in questions.items():
            lines.append("")
            lines.append(f"#### `{alias}`")
            lines.append(rq.instructions)
            if rq.kind == "text":
                has_text = True
                lines.append("(Respond with a free-text string.)")
            elif rq.kind == "json":
                has_json = True
                if rq.schema is not None:
                    lines.append("Respond with a JSON value matching this schema:")
                    lines.append("```json")
                    lines.append(json.dumps(rq.schema, ensure_ascii=False, indent=2))
                    lines.append("```")
                else:
                    lines.append("(Respond with a valid JSON object.)")
            else:
                has_choice = True
                lines.append("Choices:")
                for label, desc in rq.choices.items():
                    lines.append(f"- `{label}`: {desc}")

        keys_str = ", ".join(f"`{k}`" for k in questions)
        lines.append("")
        kind_count = int(has_choice) + int(has_text) + int(has_json)
        if kind_count > 1:
            parts: list[str] = []
            if has_choice:
                if self.reasoning:
                    parts.append('for choice questions, `{"reason": "...", "choice": "<allowed choice>"}`')
                else:
                    parts.append("for choice questions, one of the allowed choice labels")
            if has_text:
                parts.append("for free-text questions, a string")
            if has_json:
                parts.append("for JSON questions, a JSON value matching the requested schema")
            lines.append(
                f"Respond with a single JSON object with keys ({keys_str}): " + "; ".join(parts) + "."
            )
        elif has_json:
            lines.append(
                f"Respond with a single JSON object mapping each question key ({keys_str}) "
                f"to a JSON value matching its requested schema."
            )
        elif has_text:
            lines.append(
                f"Respond with a single JSON object mapping each question key ({keys_str}) "
                f"to a string response."
            )
        elif self.reasoning:
            lines.append(
                f"Respond with a single JSON object mapping each question key ({keys_str}) "
                f'to an object `{{"reason": "<brief justification>", "choice": "<allowed choice>"}}`.'
            )
        else:
            lines.append(
                f"Respond with a single JSON object mapping each question key ({keys_str}) "
                f"to exactly one of its allowed choice labels."
            )
        return "\n".join(lines)

    def _build_json_schema(self, questions: Mapping[str, RenderedQuestion]) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        for alias, rq in questions.items():
            if rq.kind == "text":
                properties[alias] = {"type": "string"}
                continue
            if rq.kind == "json":
                if rq.schema is None:
                    raise BackendError(
                        f"Question {alias!r} has type 'json' without a schema, which cannot be used "
                        f"with response_format='json_schema'. Add 'schema:'/'fields:' or use response_format='auto'/'json_object'."
                    )
                properties[alias] = _strictify_schema(rq.schema)
                continue
            labels = list(rq.choices.keys())
            if self.reasoning:
                properties[alias] = {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string"},
                        "choice": {"type": "string", "enum": labels},
                    },
                    "required": ["reason", "choice"],
                    "additionalProperties": False,
                }
            else:
                properties[alias] = {
                    "type": "string",
                    "enum": labels,
                }

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "jevotator_annotations",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(questions.keys()),
                    "additionalProperties": False,
                },
            },
        }

    def _build_payload(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
        mode: str,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self._build_user_prompt(state, questions)},
            ],
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if mode == "json_schema":
            body["response_format"] = self._build_json_schema(questions)
        elif mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self.extra_body:
            body.update(self.extra_body)
        return body

    def _parse_response(
        self,
        data: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        choices_list = data.get("choices")
        if not isinstance(choices_list, list) or not choices_list:
            raise BackendError(f"Chat API returned no choices: {str(data)[:300]}")

        message = choices_list[0].get("message") if isinstance(choices_list[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise BackendError(f"Chat API returned empty message content: {str(choices_list[0])[:300]}")

        parsed = _extract_json_object(content)
        answers: dict[str, Answer] = {}
        for alias, rq in questions.items():
            if alias not in parsed:
                raise BackendError(
                    f"Chat API response missing key {alias!r}; got keys {sorted(parsed.keys())}"
                )
            val = parsed[alias]
            if rq.kind == "text":
                if isinstance(val, dict) and "text" in val:
                    raw_text = val["text"]
                else:
                    raw_text = val
                if not isinstance(raw_text, str):
                    raise BackendError(
                        f"Chat API returned non-string text {raw_text!r} for free-text question {alias!r}"
                    )
                answers[alias] = Answer(text=raw_text.strip())
                continue

            if rq.kind == "json":
                if rq.schema is not None:
                    _validate_json_value(val, rq.schema, path=alias)
                answers[alias] = Answer(data=val)
                continue

            reason: str | None = None
            if isinstance(val, dict):
                raw_choice = val.get("choice")
                reason = str(val["reason"]) if val.get("reason") is not None else None
            else:
                raw_choice = val

            choice = _match_choice(raw_choice, rq, alias)
            raw = {"reason": reason} if reason is not None else None
            answers[alias] = Answer(choice=choice, probabilities=None, confidence=None, raw=raw)

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        cost_usd: float | None = None
        if usage and "cost" in usage and usage["cost"] is not None:
            try:
                cost_usd = float(usage["cost"])
            except (TypeError, ValueError):
                cost_usd = None

        return DecideResult(answers=answers, cost_usd=cost_usd, usage=usage)

    def _post_with_retries(self, headers: dict[str, str], body: dict[str, Any]) -> requests.Response:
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
                    f"Chat API request failed after {self.retries} attempts: {last_err}"
                ) from exc

            if resp.status_code == 200:
                return resp

            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
                return resp

            if attempt + 1 < self.retries:
                time.sleep(2 * (attempt + 1))

        raise BackendError(f"Chat API error after {self.retries} attempts: {last_err}")

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, RenderedQuestion],
    ) -> DecideResult:
        api_key = self._resolve_api_key()
        headers = self._build_headers(api_key)

        has_unconstrained_json = any(
            rq.kind == "json" and rq.schema is None for rq in questions.values()
        )
        if self.response_format == "auto":
            modes = ["json_object", "none"] if has_unconstrained_json else ["json_schema", "json_object", "none"]
        else:
            modes = [self.response_format]

        last_resp: requests.Response | None = None
        for i, mode in enumerate(modes):
            body = self._build_payload(state, questions, mode=mode)
            resp = self._post_with_retries(headers, body)
            if resp.status_code == 200:
                return self._parse_response(resp.json(), questions)
            last_resp = resp
            # In auto mode, fall back only if the provider rejected response_format / schema.
            if i + 1 < len(modes) and resp.status_code in (400, 422) and _is_format_rejection(resp.text):
                continue
            break

        assert last_resp is not None
        raise BackendError(f"Chat API error: HTTP {last_resp.status_code}: {last_resp.text[:300]}")


def _strictify_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a JSON Schema for OpenAI/OpenRouter strict `json_schema` mode."""
    out = dict(schema)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties")
        if isinstance(props, Mapping):
            out["properties"] = {
                k: _strictify_schema(v) if isinstance(v, Mapping) else v
                for k, v in props.items()
            }
            if "required" not in out:
                out["required"] = list(props.keys())
        if "additionalProperties" not in out:
            out["additionalProperties"] = False
    if "items" in out and isinstance(out["items"], Mapping):
        out["items"] = _strictify_schema(out["items"])
    for comb in ("anyOf", "oneOf", "allOf"):
        if comb in out and isinstance(out[comb], list):
            out[comb] = [
                _strictify_schema(s) if isinstance(s, Mapping) else s for s in out[comb]
            ]
    return out


def _validate_json_value(value: Any, schema: Mapping[str, Any], path: str) -> None:
    """Lightweight validation of parsed JSON answers against a question's JSON Schema."""
    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        if not any(_matches_json_type(value, t) for t in expected_type):
            raise BackendError(
                f"Chat API returned {type(value).__name__} at {path!r}; expected one of {expected_type}"
            )
    elif isinstance(expected_type, str):
        if not _matches_json_type(value, expected_type):
            raise BackendError(
                f"Chat API returned {type(value).__name__} at {path!r}; expected JSON type {expected_type!r}"
            )

    if "enum" in schema and value not in schema["enum"]:
        raise BackendError(
            f"Chat API returned {value!r} at {path!r}; expected one of {schema['enum']}"
        )

    if isinstance(value, dict):
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in value:
                raise BackendError(
                    f"Chat API JSON response at {path!r} is missing required field {req_key!r}"
                )
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props and isinstance(props[k], Mapping):
                _validate_json_value(v, props[k], path=f"{path}.{k}")
    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for i, elem in enumerate(value):
                _validate_json_value(elem, items_schema, path=f"{path}[{i}]")


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return True


def _is_format_rejection(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in ("response_format", "json_schema", "structured", "json_object"))


def _extract_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fence = _FENCE_RE.search(text)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise BackendError(f"Could not parse JSON object from chat response: {text[:300]}")


def _match_choice(raw_choice: Any, rq: RenderedQuestion, alias: str) -> str:
    if not isinstance(raw_choice, str):
        raise BackendError(
            f"Chat API returned non-string choice {raw_choice!r} for question {alias!r}"
        )
    cleaned = raw_choice.strip().strip("`")
    if cleaned in rq.choices:
        return cleaned
    lower_map = {lab.lower(): lab for lab in rq.choices}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]
    raise BackendError(
        f"Chat API returned invalid choice {raw_choice!r} for question {alias!r}; "
        f"expected one of {list(rq.choices.keys())}"
    )
