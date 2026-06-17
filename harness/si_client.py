"""Thin async client for DigitalOcean Serverless Inference (OpenAI-compatible).

We use the official `openai` AsyncOpenAI client pointed at the SI base URL rather
than hand-rolling HTTP: SI is OpenAI-compatible, so this is the idiomatic, lowest-
surprise choice and gives us typed exceptions for the error taxonomy. We disable the
SDK's built-in retries (max_retries=0) and do our own in the runner so that every
attempt -- and its failure class -- is individually observable and recordable.
"""
from __future__ import annotations

from openai import AsyncOpenAI

from .config import DEFAULT_REQUEST_TIMEOUT, get_api_key, get_base_url


def make_client(timeout: float = DEFAULT_REQUEST_TIMEOUT) -> AsyncOpenAI:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "No Serverless Inference API key found. Set SI_API_KEY (or "
            "DIGITALOCEAN_INFERENCE_KEY) in the environment.")
    return AsyncOpenAI(
        base_url=get_base_url(),
        api_key=api_key,
        timeout=timeout,
        max_retries=0,  # retries are handled (and counted) by the runner
    )


async def list_models(client: AsyncOpenAI) -> list[str]:
    """Return model IDs the account can actually call, for validating the registry."""
    resp = await client.models.list()
    return sorted(m.id for m in resp.data)
