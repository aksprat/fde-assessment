# doctl Issue Classification — Model Evaluation

A runnable eval harness that compares open-weight models on a real classification
workload (GitHub issue triage for [`digitalocean/doctl`](https://github.com/digitalocean/doctl))
on **DigitalOcean Serverless Inference**, and recommends what to run in production.

**Live app:** **https://doctl-model-eval-jxspi.ondigitalocean.app**
&nbsp; · &nbsp; Built for the DigitalOcean FDE exercise.

This README is a companion to the work, weighted toward reasoning and conclusions.
Build/run mechanics are at the bottom.

---
## Overview

This project implements an evaluation harness for classifying GitHub issues from the `digitalocean/doctl` repository using DigitalOcean Serverless Inference.

The system:

* Collects issues from the `doctl` GitHub repository.
* Builds a manually curated ground truth dataset.
* Evaluates multiple candidate models.
* Measures both quality and operational metrics.
* Provides a Streamlit-based interface for analysis and comparison.
* Recommends two models based on observed tradeoffs.

---

# Problem Statement

Classify GitHub issues into exactly one of the following categories:

* bug
* enhancement
* question
* documentation
* security
* other

Each issue is processed independently using one inference request.

---
## TL;DR recommendation

> **Run `gpt-oss-20b` in production. Do not pay for a 70B or a reasoning model for this task.**

On a 530-issue corpus scored against a 135-issue hand-built gold set, `gpt-oss-20b`
matched or beat every larger and every reasoning model while costing **4.3× less**
than Llama 3.3 70B and **~10× less** than a 70B reasoning model — at a fraction of the
latency. The customer's instinct that they are overpaying is correct, and the fix is to
move *down* the model-size curve, not sideways.

| | **gpt-oss-20b (recommended)** | Llama 3.3 70B (comparison) |
|---|---|---|
| Accuracy (135 gold) | **90.4%** | 88.9% |
| Macro-F1 | **0.819** | 0.812 |
| Cost / 1k correct | **$0.095** | $0.459 |
| Projected cost / 1M issues | **~$87** | ~$371 |
| p50 / p95 latency @ concurrency 8 | 1.48s / 3.45s | 1.88s / 2.63s |
| Errors (530 calls) | 2 timeouts (auto-retried) | 0 |

The two models are surfaced side-by-side in the app; the selection of *which* two came
out of a broader screen of 9 candidates (below).

---

## The scenario

A customer classifies GitHub issues at high volume against a frontier model and suspects
they are overpaying. `doctl` is one representative slice used to prove out a methodology
that ports to their other repos and products. The task: classify each issue into exactly
one of six labels — `bug`, `enhancement`, `question`, `documentation`, `security`,
`other` — and recommend what to run in production with the numbers to back it.

# Data Collection

Issues were collected from:

```
digitalocean/doctl
```

using the GitHub API.

Configuration:

* Open issues included
* Closed issues included
* Pull requests excluded


# Ground Truth Construction

Historical GitHub labels are inconsistent and heavily skewed toward bug reports.

Conclusions can only be as strong as the labels they are measured against, so this got
the most attention. Full method in [`labeling_rubric.md`](labeling_rubric.md).

**doctl's maintainer labels are a weak prior, not ground truth.** Of 23 distinct
maintainer labels, only ~7 carry a *type* signal; the rest are topic (`do-api`, `snap`,
`windows`) or process (`hacktoberfest`, `good first issue`, `wip`) tags. Two labels —
`suggestion` and `enhancement` — mean the same thing (applied by different people over
years). 192 of 530 issues have no label at all, and 91 carry several.

Therefore, ground truth was constructed separately from the full corpus.

## Methodology

Started with high-confidence issues having a single maintainer label.

Then manually reviewed and curated issues to better align with the target schema and used keywrods like: 
* suggestions, incomplete, feature -> enhancement
* how, what, why, can, unclear, ? -> question
* failing, error, bug, cannot -> bug
* auth, credentials,security vulnerabilities, login -> security
* docs, update -> documentation
* spam, duplicate, off topic, ambigious -> other

**So I built a gold set instead of trusting the labels:**
I read and adjudicated all **135** sampled issues against a written rubric, recording
   **provenance and a rationale** for every non-obvious call
   ([`ingest/finalize_gold.py`](ingest/finalize_gold.py) → [`data/gold.jsonl`](data/gold.jsonl)).

**What this surfaced:** the rubric agreed with the maintainer prior **90/96 times (94%)**
where a prior existed — validating it as a backbone — and the **6 documented overrides**
show where careful reading corrects it (e.g. issues framed as questions that actually
describe defects → `bug`; an issue about `geth`, not doctl → `other`).


## Models evaluated, and why these two

I screened **9 open-weight candidates** on Serverless Inference over the gold set
([`harness/screen.py`](harness/screen.py) → [`data/runs/screening_summary.json`](data/runs/screening_summary.json)),
spanning the tradeoff axes the customer cares about (small↔large, cheap↔capable,
reasoning↔not). Ranked by macro-F1:

| Model | Params | Acc | Macro-F1 | $/1k correct | p95 |
|---|---|---|---|---|---|
| **gpt-oss-20b** | 20B | 0.904 | 0.829 | **0.099** | 3.5s |
| gemma-4-31B | 31B | 0.904 | 0.829 | 0.145 | 1.4s |
| deepseek-v4-flash | 284B-MoE | 0.896 | 0.827 | 0.099 | 3.5s |
| gpt-oss-120b | 120B | 0.889 | 0.823 | 0.143 | 2.8s |
| llama3.3-70b | 70B | 0.881 | 0.804 | 0.463 | 2.8s |
| mistral-3-14B | 14B | 0.859 | 0.800 | 0.154 | 1.2s |
| llama-4-maverick | 400B-MoE | 0.844 | 0.796 | 0.185 | 0.9s |
| **deepseek-r1-distill-70b** (reasoning) | 70B | 0.867 | 0.783 | **1.048** | **20.1s** |
| qwen3-32b | 32B | 0.844 | 0.777 | 0.434 | 24.1s |

Three findings drive the recommendation:
- **Capability saturates early.** The two best models are 20B and 31B. Bigger models
  (70B, 120B, 400B-MoE) do *not* win — on aggregate or on any single class.
- **Reasoning is the wrong tool here.** `deepseek-r1` ranks 8th while costing ~10× more
  and running ~6× slower at p95 (it spends 200–300 output tokens "thinking" before a
  one-word answer). For a bounded 6-way classification, there is nothing to reason about.
- **~10× cost spread at equal-or-better accuracy** is the "you're overpaying" proof.

I recommend **`gpt-oss-20b`** (cheapest at top accuracy) and feature it against
**`Llama 3.3 70B`** in the app — a deliberate 20B-vs-70B, cheap-vs-expensive contrast
that makes the downsizing case concrete. (`gemma-4-31B` is a near-tie and a fine
latency-optimized alternative; I'd keep it as the documented backup.)

## What the evaluation showed (full 530-issue run)

Both finalists classified the full corpus; scored on the 135 gold issues
([`data/runs/run_openai-gpt-oss-20b_vs_llama3.3-70b-instruct.json`](data/runs/run_openai-gpt-oss-20b_vs_llama3.3-70b-instruct.json)):

- **Accuracy 90.4% vs 88.9%**, macro-F1 0.819 vs 0.812.
- **Per-class:** `security` is a perfect **1.00** for both — the CVE-scanner issues are
  highly templated and trivial. The genuinely hard boundary is **`question` vs
  `enhancement`/`bug`** (F1 ~0.72–0.76), which is the same ambiguity I hit hand-labeling
  ("how do I X" where X doesn't exist is half question, half feature request). Where the
  models fail, they fail on the cases humans find ambiguous too.
- **Agreement: 89.1%** (472/530). Of the 12 disagreements that fall on gold issues,
  gpt-oss-20b is correct 6×, Llama 4× — so even on contested cases the small model edges
  ahead.
- **Honest failure mode:** `gpt-oss-20b` had **2 timeouts** out of 530 (auto-retried,
  recovered); Llama had none. The error taxonomy (rate-limit / timeout / connection /
  server) is tracked per run and shown in the UI.

## Cost, latency, throughput, scaling

All visible in the app's operational panel, computed traceably
([`harness/cost.py`](harness/cost.py): `tokens × per-token list price`, prices dated in
[`harness/config.py`](harness/config.py), token counts from the API usage payload).

- **Cost:** $0.046 vs $0.196 to classify all 530 issues. Projected to volume:
  **~$87 vs ~$371 per 1M issues** (4.3×). Notably `gpt-oss-20b` emits *more* output
  tokens (126 vs 7 avg) yet is far cheaper because its per-token price is ~10× lower —
  the price card matters more than token economy.
- **Latency:** measured per call, reported as p50/p95 **with the concurrency annotated**
  (latency is meaningless without it). Reasoning/large models blow out the tail (p95
  20–24s) — disqualifying for a high-volume pipeline.
- **Throughput / wall-clock:** ~3.7–4.1 rps at concurrency 8; the full 530-issue run
  completes in ~130–145s. Concurrency is set via `$CONCURRENCY` — tunable **without
  rebuilding** the container.

## From one repo to production (the rollout)

This proves a recommendation on one repo. Getting to the customer's broader workload:

1. **Shadow then canary.** Run `gpt-oss-20b` alongside their current frontier model on
   live traffic; compare label distributions and agreement before cutting over. The app's
   agreement view is exactly this instrument.
2. **Re-anchor ground truth per domain.** A new repo/product has a different class mix.
   The gold-set pipeline here ports directly; the customer's SMEs relabel a stratified
   sample to confirm accuracy holds before rollout.
3. **Escalation, not a bigger LLM.** The data shows no larger model rescues the hard
   cases — so route low-confidence and `security`-flagged items to a **human**, not a
   costlier model. Per-issue inference (never batched) is what makes per-item routing,
   per-item retries, and per-item cost attribution possible.
4. **Monitoring.** Watch the parse-failure rate, the per-class distribution for drift,
   and the error taxonomy. Re-screen models quarterly — the catalog moves fast.

**Failure modes to watch:** rare classes (`other`, `documentation`) where evidence is
thin; the `question`/`enhancement` boundary; and templated-issue overfitting (today's
perfect `security` score leans on a CVE-bot format that could change).

## What I chose not to do

Single-prompt zero-shot at temperature 0 (no few-shot, no fine-tuning) — accuracy was
already strong and it keeps the comparison clean and cheap. No batching (the brief
requires per-call isolation). No frontier models benchmarked directly (out of scope for
the credits, and the methodology ports to any provider). `temperature=0` is *not* fully
deterministic on the serving stack, so the **persisted artifacts** — not re-runs — are
the reproducibility guarantee.

---

## Build, run, reproduce

**Environment variables** (`.env`, auto-loaded; see [`.env.example`](.env.example)):

| Var | Purpose |
|---|---|
| `SI_API_KEY` | DigitalOcean Serverless Inference model-access key (required to run inference). |
| `SI_BASE_URL` | Defaults to `https://inference.do-ai.run/v1`. |
| `CONCURRENCY` | Parallel in-flight requests (default 8). Tunable without rebuild. |
| `MAX_RETRIES`, `REQUEST_TIMEOUT` | Per-call retry budget and timeout. |

**Run the UI in Docker:**
```bash
docker build -t doctl-eval .
docker run -p 8080:8080 -e SI_API_KEY=$SI_API_KEY doctl-eval
# open http://localhost:8080  — loads the persisted comparison with no calls needed
```

**Reproduce the pipeline (needs SI_API_KEY):**
```bash
pip install -r requirements.txt
python -m ingest.fetch_issues          # freeze the 530-issue corpus (idempotent)
python -m ingest.build_gold            # select stratified gold candidates
python -m ingest.finalize_gold         # write data/gold.jsonl from adjudicated labels
python -m harness.screen               # screen all 9 candidates over the gold set
python -m harness.run --models openai-gpt-oss-20b llama3.3-70b-instruct --subset full
streamlit run app/streamlit_app.py     # explore results
```

**Layout:** `ingest/` (thin GitHub ingestion + gold-set construction) · `harness/`
(client, prompt/parse, async runner with retries + error taxonomy, cost, metrics, CLI) ·
`app/` (Streamlit UI) · `data/` (frozen corpus, gold set, persisted run artifacts).
