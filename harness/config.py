"""Model registry, pricing, and run defaults.

Pricing is a *snapshot* of DigitalOcean Serverless Inference list prices as of the
date below. The SI API does not return prices, so cost is computed from this table
times the token counts the API reports (see harness/cost.py). Verify these against
your own account's Model Catalog before quoting numbers -- the catalog moves fast.

Only DigitalOcean-hosted open-weight models are listed here: the $200 exercise
credits apply to those only, not to third-party hosted frontier models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

try:  # load a local .env (gitignored) so secrets never need to be exported by hand
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Per-million-token list prices, captured from DO's Serverless Inference pricing page.
PRICING_AS_OF = "2026-06-17"

# Default OpenAI-compatible base URL for DO Serverless Inference. Override with the
# SI_BASE_URL env var; the exact host is confirmed against /v1/models at runtime.
DEFAULT_BASE_URL = "https://inference.do-ai.run/v1"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str          # exact slug passed to the API
    label: str             # human-friendly name for the UI
    provider: str
    params: str            # parameter count as advertised (for the tradeoff story)
    reasoning: bool        # emits a chain-of-thought before the answer
    price_in: float        # USD per 1M input tokens
    price_out: float       # USD per 1M output tokens


# Curated candidate slate spanning the tradeoff axes the exercise asks about
# (small vs large, cheap vs capable, reasoning vs not). Not the full 70+ catalog --
# these are the realistic contenders for a cheap, high-volume classification workload.
MODELS: dict[str, ModelSpec] = {
    m.model_id: m for m in [
        # --- small / cheap / fast ---
        ModelSpec("openai-gpt-oss-20b", "gpt-oss-20b", "OpenAI (OW)", "20B", False, 0.05, 0.45),
        ModelSpec("mistral-3-14B", "Ministral 3 14B", "Mistral", "14B", False, 0.20, 0.20),
        ModelSpec("gemma-4-31B-it", "Gemma 4 (31B)", "Google", "31B", False, 0.18, 0.50),
        ModelSpec("deepseek-4-flash", "DeepSeek V4 Flash", "DeepSeek", "284B-MoE", False, 0.14, 0.28),
        # --- mid ---
        ModelSpec("alibaba-qwen3-32b", "Qwen3-32B", "Alibaba", "32.8B", False, 0.25, 0.55),
        ModelSpec("openai-gpt-oss-120b", "gpt-oss-120b", "OpenAI (OW)", "120B", False, 0.10, 0.70),
        # --- large / capable, non-reasoning ---
        ModelSpec("llama3.3-70b-instruct", "Llama 3.3 70B", "Meta", "70B", False, 0.65, 0.65),
        ModelSpec("llama-4-maverick", "Llama 4 Maverick", "Meta", "400B-MoE", False, 0.25, 0.87),
        # --- reasoning (the reasoning-vs-not axis) ---
        ModelSpec("deepseek-r1-distill-llama-70b", "DeepSeek R1 Distill 70B", "DeepSeek", "70B", True, 0.99, 0.99),
    ]
}

# The six-label customer schema. `other` is the catch-all (spam/dupe/off-topic/ambiguous).
LABELS: tuple[str, ...] = ("bug", "enhancement", "question", "documentation", "security", "other")

# Run defaults -- concurrency is overridable via env so it can be tuned WITHOUT
# rebuilding the container (a hard requirement of the exercise).
DEFAULT_CONCURRENCY = int(os.environ.get("CONCURRENCY", "8"))
DEFAULT_MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "4"))
DEFAULT_REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "60"))
# Cap issue text to bound cost/latency; most issues are far under this (p95 ~2.9k chars).
MAX_BODY_CHARS = int(os.environ.get("MAX_BODY_CHARS", "6000"))


def get_base_url() -> str:
    return os.environ.get("SI_BASE_URL", DEFAULT_BASE_URL)


def get_api_key() -> str | None:
    return (os.environ.get("SI_API_KEY")
            or os.environ.get("DIGITALOCEAN_INFERENCE_KEY")
            or os.environ.get("OPENAI_API_KEY"))
