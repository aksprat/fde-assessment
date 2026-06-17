"""Concurrent execution of per-issue classification with retries + error taxonomy.

Responsibilities:
  * run the corpus through ONE model with a configurable concurrency cap,
  * retry transient failures per call (rate limit / timeout / connection / 5xx) with
    exponential backoff + jitter, leaving deterministic failures (e.g. 400) un-retried,
  * record per-issue results (label, tokens, cost, latency, attempts),
  * aggregate the operational metrics the exercise wants: p50/p95 latency at a known
    concurrency, wall-clock, throughput, total/per-call cost, and an error breakdown.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tqdm import tqdm

from .classify import classify_once
from .config import DEFAULT_CONCURRENCY, DEFAULT_MAX_RETRIES
from .cost import call_cost_usd

# Error classes we retry (transient) vs. surface immediately (deterministic).
_RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)


def classify_error(exc: BaseException) -> str:
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection"
    if isinstance(exc, InternalServerError):
        return "server"
    return "other"


@dataclass
class IssueRecord:
    number: int
    label: str | None            # final parsed label, or None on parse/total failure
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float | None      # None if the issue never succeeded
    attempts: int
    parse_failure: bool
    error_type: str | None       # final error class if the issue ultimately failed


@dataclass
class RunResult:
    model_id: str
    concurrency: int
    n_issues: int
    wall_clock_s: float
    throughput_rps: float
    latency_p50_s: float | None
    latency_p95_s: float | None
    total_cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    n_success: int
    n_failed: int                # issues with no successful call after retries
    n_parse_failures: int        # succeeded but output unparseable
    error_breakdown: dict        # transient-attempt errors by type
    records: list[dict] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((pct / 100) * (len(s) - 1)))))
    return s[k]


async def _classify_with_retry(client, model_id, issue, max_retries, err_counter):
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            r = await classify_once(client, model_id, issue)
            return IssueRecord(
                number=issue["number"],
                label=r.parsed_label,
                raw_output=r.raw_output,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                cost_usd=call_cost_usd(model_id, r.prompt_tokens, r.completion_tokens),
                latency_s=r.latency_s,
                attempts=attempt,
                parse_failure=r.parsed_label is None,
                error_type=None,
            )
        except _RETRYABLE as e:
            last_exc = e
            err_counter[classify_error(e)] += 1
            if attempt < max_retries:
                # exponential backoff with light jitter (jitter derived from issue/attempt,
                # not RNG, so a run is reproducible).
                backoff = min(2 ** (attempt - 1), 30) + (issue["number"] % 5) * 0.1
                await asyncio.sleep(backoff)
        except Exception as e:  # deterministic (e.g. 400/auth): do not retry
            err_counter[classify_error(e)] += 1
            last_exc = e
            break
    return IssueRecord(
        number=issue["number"], label=None, raw_output="",
        prompt_tokens=0, completion_tokens=0, cost_usd=0.0, latency_s=None,
        attempts=max_retries, parse_failure=False,
        error_type=classify_error(last_exc) if last_exc else "other",
    )


async def run_model(client, model_id: str, issues: list[dict],
                    concurrency: int = DEFAULT_CONCURRENCY,
                    max_retries: int = DEFAULT_MAX_RETRIES,
                    show_progress: bool = True) -> RunResult:
    sem = asyncio.Semaphore(concurrency)
    err_counter: Counter = Counter()
    records: list[IssueRecord | None] = [None] * len(issues)
    bar = tqdm(total=len(issues), desc=model_id, disable=not show_progress)

    async def worker(i: int, issue: dict):
        async with sem:
            records[i] = await _classify_with_retry(client, model_id, issue, max_retries, err_counter)
            bar.update(1)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i, iss) for i, iss in enumerate(issues)))
    wall = time.perf_counter() - t0
    bar.close()

    recs: list[IssueRecord] = [r for r in records if r is not None]
    latencies = [r.latency_s for r in recs if r.latency_s is not None]
    n_success = sum(1 for r in recs if r.error_type is None)
    return RunResult(
        model_id=model_id,
        concurrency=concurrency,
        n_issues=len(issues),
        wall_clock_s=wall,
        throughput_rps=(n_success / wall) if wall > 0 else 0.0,
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        total_cost_usd=sum(r.cost_usd for r in recs),
        total_prompt_tokens=sum(r.prompt_tokens for r in recs),
        total_completion_tokens=sum(r.completion_tokens for r in recs),
        n_success=n_success,
        n_failed=sum(1 for r in recs if r.error_type is not None),
        n_parse_failures=sum(1 for r in recs if r.parse_failure),
        error_breakdown=dict(err_counter),
        records=[asdict(r) for r in recs],
    )
