"""Unit tests for ChatBackend (OpenAI-compatible Chat Completions API)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from jevotator import (
    BackendError,
    Battery,
    BatteryValidationError,
    ChatBackend,
    QuestionIndex,
    Runner,
    get_backend,
    parse_question,
)


def _questions():
    return {
        "has_assertion": parse_question("Makes assertion?\n\n- yes: Yes\n- no: No", "has_assertion").render(),
        "reframe": parse_question("Reframe?\n\n- escalating: Grander\n- none: None", "reframe").render(),
    }


def test_chat_backend_structured_json_schema_and_response():
    qs = _questions()
    be = ChatBackend(model="openai/gpt-4.1-mini", api_key="test-key")
    assert be.cache_identity == "chat:openai/gpt-4.1-mini"
    assert not be.supports_probabilities

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"has_assertion": "yes", "reframe": "escalating"}),
                }
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 12, "cost": 0.00021},
    }

    with patch.object(be._session, "post", return_value=mock_resp) as post:
        res = be.decide({"sentence": "Trust isn't just a feeling; it's architecture."}, qs)

    post.assert_called_once()
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "openai/gpt-4.1-mini"
    assert payload["temperature"] == 0.0
    assert payload["response_format"]["type"] == "json_schema"
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["has_assertion"]["enum"] == ["yes", "no"]
    assert schema["properties"]["reframe"]["enum"] == ["escalating", "none"]
    assert res.answers["has_assertion"].choice == "yes"
    assert res.answers["reframe"].choice == "escalating"
    assert res.answers["has_assertion"].probabilities is None
    assert res.cost_usd == pytest.approx(0.00021)


def test_chat_backend_reasoning_mode_and_cache_identity():
    qs = _questions()
    be_plain = ChatBackend(model="openai/gpt-4.1-mini", api_key="k")
    be_cot = ChatBackend(model="openai/gpt-4.1-mini", api_key="k", reasoning=True)
    assert be_plain.cache_identity != be_cot.cache_identity

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "has_assertion": {"reason": "Declarative claim.", "choice": "yes"},
                            "reframe": {"reason": "Elevates feeling to architecture.", "choice": "escalating"},
                        }
                    )
                }
            }
        ]
    }
    with patch.object(be_cot._session, "post", return_value=mock_resp) as post:
        res = be_cot.decide({"sentence": "Trust is architecture."}, qs)

    schema = post.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["has_assertion"]["required"] == ["reason", "choice"]
    assert res.answers["has_assertion"].choice == "yes"
    assert res.answers["has_assertion"].raw == {"reason": "Declarative claim."}


def test_chat_backend_auto_fallback_and_fenced_json():
    qs = {"q1": _questions()["has_assertion"]}
    be = ChatBackend(model="some/legacy-model", api_key="k", response_format="auto")

    resp_400 = MagicMock(status_code=400, text="Error: response_format json_schema is not supported")
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "Here is the result:\n```json\n{\"q1\": \"Yes\"}\n```"
                }
            }
        ]
    }

    with patch.object(be._session, "post", side_effect=[resp_400, resp_200]) as post:
        res = be.decide({"sentence": "Hello."}, qs)

    assert post.call_count == 2
    assert post.call_args_list[0].kwargs["json"]["response_format"]["type"] == "json_schema"
    assert post.call_args_list[1].kwargs["json"]["response_format"] == {"type": "json_object"}
    # Case-insensitive match normalized back to canonical label "yes"
    assert res.answers["q1"].choice == "yes"


def test_chat_backend_invalid_choice_and_local_server_without_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    qs = {"q1": _questions()["has_assertion"]}
    local = ChatBackend(model="llama3.2", url="http://localhost:11434/v1/chat/completions")
    assert local.cache_identity == "chat@localhost:11434/v1/chat/completions:llama3.2"

    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {"choices": [{"message": {"content": '{"q1": "maybe"}'}}]}
    with patch.object(local._session, "post", return_value=bad_resp):
        with pytest.raises(BackendError, match="invalid choice 'maybe'"):
            local.decide({"sentence": "Test."}, qs)


def test_chat_backend_integration_with_battery_branching_and_validation():
    idx = QuestionIndex(
        {
            "has_assertion": parse_question("Assertion?\n\n- yes: Yes\n- no: No", "has_assertion"),
            "subject": parse_question("Subject?\n\n- particular: Part\n- kind: Kind", "subject"),
        }
    )

    # Probability trigger rejected upfront because chat backend does not return probabilities
    bat_prob = Battery.from_yaml_str(
        """
backend: chat
model: openai/gpt-4.1-mini
questions:
  - has_assertion:
      yes (>= 0.3): subject
"""
    )
    with pytest.raises(BatteryValidationError, match="does not provide probabilities"):
        Runner(bat_prob, idx).validate([{"sentence": "Hi."}])

    # Argmax branching works cleanly end-to-end
    bat = Battery.from_yaml_str(
        """
backend: chat
model: openai/gpt-4.1-mini
questions:
  - has_assertion:
      yes: subject
"""
    )
    be = get_backend("chat", model="openai/gpt-4.1-mini", api_key="k")
    r_wave1 = MagicMock(status_code=200)
    r_wave1.json.return_value = {"choices": [{"message": {"content": '{"has_assertion": "yes"}'}}]}
    r_wave2 = MagicMock(status_code=200)
    r_wave2.json.return_value = {"choices": [{"message": {"content": '{"subject": "particular"}'}}]}

    with patch.object(be._session, "post", side_effect=[r_wave1, r_wave2]):
        res = Runner(bat, idx, backend=be).run([{"sentence": "I trusted my father."}])

    assert res.total_api_calls == 2
    assert res.items[0].answers["has_assertion"].choice == "yes"
    assert res.items[0].answers["subject"].choice == "particular"
    flat = res.to_flat_rows(include_probabilities=False)
    assert flat == [
        {
            "sentence": "I trusted my father.",
            "has_assertion": "yes",
            "subject": "particular",
        }
    ]
