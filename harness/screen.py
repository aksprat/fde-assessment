"""Broad candidate screening: run every registry model over the gold set and rank.

This is the step that turns "I picked two models" into "the data picked two models."
It runs all candidates over the labeled gold subset (cheap -- a few hundred calls each),
scores them, and prints a ranked table across the axes that matter for the
recommendation: accuracy, macro-F1, cost-per-correct, and p95 latency. Per-model
artifacts are persisted so the choice of finalists is auditable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import DEFAULT_CONCURRENCY, MODELS
from .metrics import scored_metrics
from .runner import run_model
from .si_client import make_client

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_gold() -> dict[int, str]:
    return {json.loads(l)["number"]: json.loads(l)["gold_label"]
            for l in (DATA / "gold.jsonl").open()}


async def main_async(args) -> int:
    corpus = {json.loads(l)["number"]: json.loads(l) for l in (DATA / "corpus.jsonl").open()}
    gold = load_gold()
    issues = [corpus[n] for n in gold if n in corpus]
    models = args.models or list(MODELS.keys())
    print(f"Screening {len(models)} models over {len(issues)} gold issues "
          f"(concurrency={args.concurrency})\n")

    client = make_client()
    rows = []
    for mid in models:
        result = await run_model(client, mid, issues, concurrency=args.concurrency)
        rd = asdict(result)
        scored = scored_metrics(rd, gold)
        (DATA / "runs").mkdir(parents=True, exist_ok=True)
        (DATA / "runs" / f"screen_{mid.replace('/', '-')}.json").write_text(
            json.dumps({"ops": {k: v for k, v in rd.items() if k != 'records'},
                        "records": rd["records"], "scored": scored}, indent=2))
        spec = MODELS[mid]
        rows.append({
            "model": mid, "params": spec.params, "reasoning": spec.reasoning,
            "accuracy": scored["accuracy"], "macro_f1": scored["macro_f1"],
            "cost_per_correct": scored["cost_per_correct_usd"],
            "total_cost": rd["total_cost_usd"],
            "p50": rd["latency_p50_s"], "p95": rd["latency_p95_s"],
            "throughput": rd["throughput_rps"],
            "parse_fail": rd["n_parse_failures"], "failed": rd["n_failed"],
            "errors": rd["error_breakdown"],
        })

    rows.sort(key=lambda r: r["macro_f1"], reverse=True)
    summary = {"created_at": datetime.now(timezone.utc).isoformat(),
               "n_gold": len(issues), "concurrency": args.concurrency, "ranking": rows}
    (DATA / "runs" / "screening_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'model':<32}{'acc':>6}{'mF1':>6}{'$/corr':>9}{'$tot':>8}"
          f"{'p50':>7}{'p95':>7}{'pf':>4}{'err':>5}")
    print("-" * 92)
    for r in rows:
        cpc = f"{r['cost_per_correct']*1000:.3f}" if r['cost_per_correct'] else "n/a"
        p50 = f"{r['p50']:.2f}" if r['p50'] else "n/a"
        p95 = f"{r['p95']:.2f}" if r['p95'] else "n/a"
        nerr = sum(r["errors"].values())
        print(f"{r['model']:<32}{r['accuracy']:>6.3f}{r['macro_f1']:>6.3f}"
              f"{cpc:>9}{r['total_cost']:>8.4f}{p50:>7}{p95:>7}{r['parse_fail']:>4}{nerr:>5}")
    print("\n($/corr is per 1000 correct classifications; p50/p95 in seconds at the "
          f"concurrency above. Artifacts in data/runs/.)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", help="Subset of model IDs (default: all in registry).")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
