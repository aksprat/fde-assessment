"""Prompt construction and single-issue classification (one inference call).

Per the exercise, each issue is its own inference request -- never batched -- so the
customer gets per-call cost, per-call latency, individually retryable failures, and
the ability to route specific cases to a fallback model. This module does exactly one
call and times it; concurrency and retries live in the runner.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from openai import AsyncOpenAI

from .config import LABELS, MAX_BODY_CHARS
from .labels import parse_label

_LABEL_DEFINITIONS = """\
- bug: something is broken or behaves incorrectly (errors, crashes, wrong output, regressions).
- enhancement: a request for new functionality or an improvement to existing behavior (feature requests, suggestions).
- question: a request for help, clarification, or how-to guidance where nothing is asserted to be broken.
- documentation: the issue is specifically about docs, help text, examples, or man pages being missing/wrong/unclear.
- security: a vulnerability, exposure, or security-hardening concern (CVEs, leaked credentials, unsafe defaults).
- other: genuinely does not fit the five above -- spam, duplicates, off-topic, or too ambiguous to classify."""

SYSTEM_PROMPT = f"""You are a precise issue-triage classifier for a software project's GitHub repository.
Classify the issue into EXACTLY ONE of these six labels:

{_LABEL_DEFINITIONS}

Rules:
- Choose the single best-fitting label. If two seem to fit, prefer the more specific/consequential one (security > bug > documentation > question > enhancement > other).
- Use `other` only when none of the first five genuinely apply.
- Respond with ONLY a JSON object: {{"label": "<one of: {", ".join(LABELS)}>"}}. No prose, no explanation."""


def build_messages(issue: dict) -> list[dict]:
    """Construct the chat messages for one issue. Body is truncated to bound cost."""
    title = (issue.get("title") or "").strip()
    body = (issue.get("body") or "").strip()
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n...[truncated]"
    user = f"Issue title: {title}\n\nIssue body:\n{body if body else '(no body provided)'}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


@dataclass
class CallResult:
    """Outcome of a single (successful) inference call."""
    parsed_label: str | None     # None => parse failure (counted as incorrect)
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str | None


async def classify_once(client: AsyncOpenAI, model_id: str, issue: dict,
                        temperature: float = 0.0, max_tokens: int = 2048) -> CallResult:
    """Make one classification call and return parsed label + usage + latency.

    Raises on API errors so the runner can classify and retry them; returns a
    CallResult (possibly with parsed_label=None) on a successful-but-unparseable call.
    max_tokens is generous so reasoning models can emit a trace before the JSON answer.
    """
    messages = build_messages(issue)
    t0 = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    latency = time.perf_counter() - t0
    choice = resp.choices[0]
    raw = choice.message.content or ""
    usage = resp.usage
    return CallResult(
        parsed_label=parse_label(raw),
        raw_output=raw,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        latency_s=latency,
        finish_reason=choice.finish_reason,
    )
