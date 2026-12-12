"""Confirm that the keys work and the model can be fine-tuned, without spending anything.

Both checks only read: Tinker is asked which models it serves, and OpenRouter
is asked how much of the key's budget is left.
"""

from __future__ import annotations

import httpx


def tinker_model(base_model: str, service=None) -> dict:
    """What the Tinker server says about `base_model`.

    `similar` lists other served ids for the same model (same name before the
    first colon), which is what to look at when the configured id is not listed.
    """
    if service is None:
        import tinker  # imported here so the offline commands and the tests do not need the SDK

        service = tinker.ServiceClient()
    served = {m.model_name: m for m in service.get_server_capabilities().supported_models if m.model_name}
    stem = base_model.split(":")[0]
    out = {
        "model": base_model,
        "listed": base_model in served,
        "trainable": None,
        "sampleable": None,
        "max_context_length": None,
        "similar": sorted(name for name in served if name != base_model and name.split(":")[0] == stem),
    }
    if out["listed"]:
        found = served[base_model]
        out.update(trainable=found.trainable, sampleable=found.sampleable, max_context_length=found.max_context_length)
    return out


def openrouter_key(base_url: str, api_key: str, client: httpx.Client | None = None) -> dict:
    """The key's spending so far and its limit, from OpenRouter's key endpoint."""
    owned = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(base_url.rstrip("/") + "/key", headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if owned:
            client.close()
    if resp.status_code != 200:
        return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
    data = resp.json().get("data") or {}
    return {"ok": True, "usage": data.get("usage"), "limit": data.get("limit"), "limit_remaining": data.get("limit_remaining")}
