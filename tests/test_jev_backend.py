"""Unit tests for DecisionsBackend and its JevBackend preset with mocked HTTP."""

from unittest.mock import MagicMock, patch

import pytest

from jevotator import BackendError, DecisionsBackend, JevBackend, get_backend, parse_question


def test_decisions_backend_any_model_and_options():
    q = parse_question("Is it sunny?\n\n- yes: Sunny\n- no: Not sunny", "weather").render()
    backend = DecisionsBackend(
        model="other-provider/decisions-v2",
        api_key="test-key",
        extra_headers={"X-Title": "jevotator-test"},
        extra_body={"temperature": 0},
    )
    assert backend.cache_identity == "decisions:other-provider/decisions-v2"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "answers": {
            "weather": {
                "choice": "yes",
                "probabilities": {"yes": 0.92, "no": 0.08},
                "confidence": 0.92,
            }
        },
        "usage": {"cost": 0.00009},
    }

    with patch.object(backend._session, "post", return_value=mock_resp) as post:
        res = backend.decide({"sentence": "Clear blue skies."}, {"weather": q})

    post.assert_called_once()
    call_kw = post.call_args.kwargs
    assert call_kw["headers"] == {
        "Authorization": "Bearer test-key",
        "X-Title": "jevotator-test",
    }
    assert call_kw["json"] == {
        "model": "other-provider/decisions-v2",
        "state": {"sentence": "Clear blue skies."},
        "questions": {
            "weather": {
                "type": "choice",
                "instructions": "Is it sunny?",
                "criteria": {"yes": "Sunny", "no": "Not sunny"},
            }
        },
        "temperature": 0,
    }
    assert res.answers["weather"].choice == "yes"
    assert res.answers["weather"].probabilities == {"yes": 0.92, "no": 0.08}
    assert res.cost_usd == pytest.approx(0.00009)


def test_jev_preset_shares_cache_identity_with_decisions():
    jev = get_backend("jev")
    dec = get_backend("decisions", model="typesafe/jev-1.13")
    assert isinstance(jev, JevBackend)
    assert isinstance(jev, DecisionsBackend)
    assert jev.cache_identity == dec.cache_identity == "decisions:typesafe/jev-1.13"

    # Custom endpoint gets its own cache namespace
    local = DecisionsBackend(model="typesafe/jev-1.13", url="http://localhost:8080/decisions")
    assert local.cache_identity == "decisions@localhost:8080/decisions:typesafe/jev-1.13"
    assert local.cache_identity != dec.cache_identity


def test_decisions_requires_model(monkeypatch):
    monkeypatch.delenv("DECISIONS_MODEL", raising=False)
    with pytest.raises(BackendError, match="requires a 'model'"):
        DecisionsBackend()


def test_decisions_backend_retries_and_client_error():
    q = parse_question("Pick?\n\n- a: A\n- b: B", "q").render()
    backend = JevBackend(api_key="test-key", retries=2)

    resp_429 = MagicMock(status_code=429, text="rate limited")
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {"answers": {"q": {"choice": "a", "probabilities": {"a": 0.8, "b": 0.2}}}}

    with patch.object(backend._session, "post", side_effect=[resp_429, resp_200]) as post, patch(
        "jevotator.backends.decisions.time.sleep"
    ):
        res = backend.decide({"s": "hi"}, {"q": q})
    assert post.call_count == 2
    assert res.answers["q"].choice == "a"

    # 401 fails fast without retrying
    resp_401 = MagicMock(status_code=401, text="unauthorized")
    with patch.object(backend._session, "post", return_value=resp_401) as post_err:
        with pytest.raises(BackendError, match="HTTP 401"):
            backend.decide({"s": "hi"}, {"q": q})
    assert post_err.call_count == 1


def test_decisions_backend_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    q = parse_question("Pick?\n\n- a: A\n- b: B", "q").render()
    backend = JevBackend()
    with pytest.raises(BackendError, match="OPENROUTER_API_KEY"):
        backend.decide({"s": "hi"}, {"q": q})
