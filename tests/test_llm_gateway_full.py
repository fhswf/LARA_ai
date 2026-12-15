"""Coverage for LLM gateway helpers and non-network branches."""

from __future__ import annotations

import pytest

from backend.models.models import ClassificationResult, ClusterSummary
from backend.services import llm_gateway as lg


class _UsageDict(dict):
    pass


class _UsageObject:
    def __init__(self, **values):
        self._values = values

    def model_dump(self):
        return self._values


class _Details:
    def __init__(self, reasoning_tokens: int):
        self.reasoning_tokens = reasoning_tokens


class _Response:
    def __init__(self, parsed, usage=None):
        self.output_parsed = parsed
        self.usage = usage


class _Responses:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _Client:
    def __init__(self, response):
        self.responses = _Responses(response)


def test_first_not_none_and_extract_usage_variants() -> None:
    assert lg._first_not_none(None, 1, 2) == 1
    assert lg._first_not_none(None, None) is None
    assert lg.extract_usage(_Response(ClusterSummary(summary="x"))) is None

    dict_usage = _Response(
        ClusterSummary(summary="x"),
        {
            "input_tokens": 3,
            "output_tokens": 4,
            "total_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 2},
        },
    )
    assert lg.extract_usage(dict_usage) == {
        "input_tokens": 3,
        "output_tokens": 4,
        "total_tokens": 7,
        "reasoning_tokens": 2,
    }

    object_usage = _Response(
        ClusterSummary(summary="x"),
        _UsageObject(
            prompt_tokens=5,
            completion_tokens=6,
            total_tokens=11,
            completion_tokens_details=_Details(1),
        ),
    )
    assert lg.extract_usage(object_usage) == {
        "input_tokens": 5,
        "output_tokens": 6,
        "total_tokens": 11,
        "reasoning_tokens": 1,
    }

    plain_usage = _Response(
        ClusterSummary(summary="x"),
        _UsageObject(input_tokens=2, output_tokens=3, total_tokens=5),
    )
    assert lg.extract_usage(plain_usage) == {
        "input_tokens": 2,
        "output_tokens": 3,
        "total_tokens": 5,
        "reasoning_tokens": None,
    }


def test_is_trivial_spam_rules() -> None:
    assert lg.is_trivial_spam("") is True
    assert lg.is_trivial_spam("   ") is True
    assert lg.is_trivial_spam("???") is True
    assert lg.is_trivial_spam("aaaa") is True
    assert lg.is_trivial_spam("Hallo Welt") is False


async def test_get_client_requires_credentials(monkeypatch) -> None:
    monkeypatch.setattr(lg.settings, "litellm_api_key", "")
    monkeypatch.setattr(lg.settings, "litellm_base_url", "")
    client = lg.LLMClient()

    with pytest.raises(RuntimeError, match="LITELLM_API_KEY"):
        client._get_client()


async def test_get_client_builds_and_reuses_client(monkeypatch) -> None:
    created: list[tuple[str, str]] = []

    class _AsyncOpenAI:
        def __init__(self, api_key, base_url):
            created.append((api_key, base_url))

    monkeypatch.setattr(lg.settings, "litellm_api_key", "key")
    monkeypatch.setattr(lg.settings, "litellm_base_url", "http://proxy")
    monkeypatch.setattr(lg, "AsyncOpenAI", _AsyncOpenAI)
    client = lg.LLMClient()

    first = client._get_client()
    second = client._get_client()

    assert first is second
    assert created == [("key", "http://proxy")]


async def test_classify_message_trivial_and_normal(monkeypatch) -> None:
    client = lg.LLMClient()
    fake = _Client(
        _Response(
            ClassificationResult(is_spam=False, message_type="Frage"),
            {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )
    )
    client._client = fake

    trivial = await client.classify_message("???", include_usage=True)
    assert trivial == {
        "is_spam": True,
        "message_type": "Kommentar",
        "usage": None,
    }

    result = await client.classify_message(
        "Ist das klausurrelevant?",
        include_usage=True,
        reasoning_effort="none",
    )
    assert result["is_spam"] is False
    assert result["message_type"] == "Frage"
    assert result["usage"]["total_tokens"] == 3
    assert fake.responses.calls[0]["reasoning"] == {"effort": "none"}
