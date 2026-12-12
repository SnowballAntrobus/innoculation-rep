"""The checks against stand-ins for the two services. Neither has been run against the real thing here."""

from __future__ import annotations

from types import SimpleNamespace

import httpx

from inoculation.check import openrouter_key, tinker_model

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


class FakeService:
    """Answers get_server_capabilities() the way tinker.ServiceClient does."""

    def __init__(self, *models):
        self.models = models

    def get_server_capabilities(self):
        return SimpleNamespace(supported_models=list(self.models))


def model(name, trainable=True, sampleable=True, context=65536):
    return SimpleNamespace(model_name=name, trainable=trainable, sampleable=sampleable, max_context_length=context)


def test_listed_model_reports_what_the_server_says():
    found = tinker_model(FREE, FakeService(model(FREE), model("openai/gpt-oss-120b")))
    assert found["listed"] and found["trainable"] and found["sampleable"]
    assert found["max_context_length"] == 65536
    assert found["similar"] == []


def test_unlisted_model_points_at_other_ids_for_the_same_model():
    found = tinker_model(FREE, FakeService(model("thinkingmachines/Inkling-2-Mini"), model("openai/gpt-oss-120b")))
    assert not found["listed"] and found["trainable"] is None
    assert found["similar"] == ["thinkingmachines/Inkling-2-Mini"]


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openrouter_key_reports_the_budget():
    def handler(request):
        assert request.url == "https://openrouter.ai/api/v1/key"
        assert request.headers["authorization"] == "Bearer sk-test"
        return httpx.Response(200, json={"data": {"usage": 1.5, "limit": 25, "limit_remaining": 23.5}})

    assert openrouter_key("https://openrouter.ai/api/v1/", "sk-test", client(handler)) == {
        "ok": True,
        "usage": 1.5,
        "limit": 25,
        "limit_remaining": 23.5,
    }


def test_openrouter_key_reports_a_rejected_key():
    out = openrouter_key("https://openrouter.ai/api/v1", "bad", client(lambda request: httpx.Response(401, text="No auth")))
    assert not out["ok"] and "401" in out["error"]
