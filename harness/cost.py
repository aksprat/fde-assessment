"""Transparent cost computation: token counts x per-token list price -> dollars.

The exercise asks for the dollar figure to be traceable in code -- this is the whole
of it. Prices come from the registry in config.py (a dated snapshot of DO's published
list prices); token counts come straight from the API's usage payload.
"""
from __future__ import annotations

from .config import MODELS


def call_cost_usd(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Cost of a single call. Rates are USD per 1,000,000 tokens."""
    spec = MODELS.get(model_id)
    if spec is None:
        return 0.0  # unknown model -> cannot price; surfaced as $0 rather than a guess
    return (prompt_tokens / 1_000_000) * spec.price_in + \
           (completion_tokens / 1_000_000) * spec.price_out
