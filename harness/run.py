"""CLI entrypoint: run one or more models over the corpus and persist a run artifact.

Examples:
  # Screen a single candidate cheaply over just the labeled gold subset:
  python -m harness.run --models llama3.3-70b-instruct --subset gold

  # The app's headline comparison: two models over the full corpus:
  python -m harness.run --models llama3.3-70b-instruct mistral-3-14B --subset full

The persisted artifact (data/runs/*.json) is what the Streamlit UI reads, so a demo
never has to re-spend credits or block on inference.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import DEFAULT_CONCURRENCY, DEFAULT_MAX_RETRIES, MODELS
from .metrics import agreement, label_distribution, scored_metrics
from .runner import run_model
from .si_client import make_client

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_corpus(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def load_gold(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    gold = {}
    for line in path.open():
        row = json.loads(line)
        gold[row["number"]] = row["gold_label"]
    return gold


async def execute_comparison(models: list[str], subset: str = "full",
                             concurrency: int = DEFAULT_CONCURRENCY,
                             max_retries: int = DEFAULT_MAX_RETRIES,
                             limit: int = 0, progress: bool = True,
                             on_model_done=None) -> dict:
    """Run `models` over the corpus and return the run artifact dict.

    Single source of truth shared by the CLI and the Streamlit UI, so the numbers
    shown in the app are produced by exactly the code we run from the command line.
    """
    corpus = load_corpus(DATA / "corpus.jsonl")
    gold = load_gold(DATA / "gold.jsonl")
    if subset == "gold":
        if not gold:
            raise ValueError("No gold set found; cannot run subset='gold'.")
        issues = [i for i in corpus if i["number"] in gold]
    else:
        issues = corpus
    if limit:
        issues = issues[:limit]

    client = make_client()
    per_model = {}
    for model_id in models:
        result = await run_model(client, model_id, issues,
                                 concurrency=concurrency, max_retries=max_retries,
                                 show_progress=progress)
        rdict = asdict(result)
        entry = {
            "ops": {k: v for k, v in rdict.items() if k != "records"},
            "records": rdict["records"],
            "distribution": label_distribution(rdict),
        }
        if gold:
            entry["scored"] = scored_metrics(rdict, gold)
        per_model[model_id] = entry
        if on_model_done:
            on_model_done(model_id, entry)

    artifact = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {"subset": subset, "n_issues": len(issues),
                   "concurrency": concurrency, "max_retries": max_retries},
        "models": per_model,
    }
    if len(models) == 2:
        artifact["agreement"] = agreement(per_model[models[0]], per_model[models[1]])
    return artifact


def artifact_path(models: list[str]) -> Path:
    return DATA / "runs" / ("run_" + "_vs_".join(models).replace("/", "-") + ".json")


async def _main_async(args) -> int:
    if args.subset == "gold" and not load_gold(Path(args.gold)):
        print("No gold set found; cannot run --subset gold.")
        return 1
    for model_id in args.models:
        if model_id not in MODELS:
            print(f"  warning: {model_id} not in registry; cost will be $0/untraceable.")

    def report(model_id, entry):
        ops = entry["ops"]
        print(f"  {model_id}: success={ops['n_success']}/{ops['n_issues']} "
              f"cost=${ops['total_cost_usd']:.4f} p95={ops['latency_p95_s']}s "
              f"throughput={ops['throughput_rps']:.2f} rps errors={ops['error_breakdown']}")
        if "scored" in entry:
            s = entry["scored"]
            print(f"       accuracy={s['accuracy']:.3f} macro_f1={s['macro_f1']:.3f} "
                  f"cost/correct={s['cost_per_correct_usd']}")

    print(f"Running {len(args.models)} model(s) (subset={args.subset}, "
          f"concurrency={args.concurrency})")
    artifact = await execute_comparison(
        args.models, subset=args.subset, concurrency=args.concurrency,
        max_retries=args.max_retries, limit=args.limit, on_model_done=report)

    out = Path(args.out) if args.out else artifact_path(args.models)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, ensure_ascii=False))
    print(f"Wrote artifact -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="One or more model IDs.")
    ap.add_argument("--subset", choices=["full", "gold"], default="full")
    ap.add_argument("--limit", type=int, default=0, help="Cap issue count (smoke tests).")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ap.add_argument("--corpus", default=str(DATA / "corpus.jsonl"))
    ap.add_argument("--gold", default=str(DATA / "gold.jsonl"))
    ap.add_argument("--out", default="")
    return asyncio.run(_main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
