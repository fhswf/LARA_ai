"""Offline tests for production LLM gateway defaults."""

from __future__ import annotations

from backend.core.config import Settings
from backend.models.models import ClusterSummary
from backend.services.llm_gateway import LLMClient


def test_llm_defaults_target_luna_with_reasoning_none():
    assert Settings.model_fields["llm_model_name"].default == "openai/gpt-6-luna"
    assert Settings.model_fields["llm_reasoning_effort"].default == "none"


class _FakeResponse:
    def __init__(self, parsed):
        self.output_parsed = parsed


class _FakeResponses:
    def __init__(self):
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(ClusterSummary(summary="Zusammenfassung"))


class _FakeClient:
    def __init__(self):
        self.responses = _FakeResponses()


async def test_summarize_cluster_forwards_reasoning_effort():
    client = LLMClient()
    fake = _FakeClient()
    client._client = fake
    result = await client.summarize_cluster(["A"], reasoning_effort="none")
    assert result == "Zusammenfassung"
    (call,) = fake.responses.calls
    assert call["reasoning"] == {"effort": "none"}
