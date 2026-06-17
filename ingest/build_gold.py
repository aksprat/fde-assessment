"""Deterministic, stratified selection of gold-set candidates for hand-labeling.

This does NOT assign final labels. It selects *which* issues to label, so that:
  * all six classes are represented with usable support,
  * rare classes (documentation, security, question, other) are oversampled and
    surfaced by keyword recall across the UNLABELED pool (a random sample would
    miss them entirely),
  * a block of plain unlabeled issues is included so the gold set is not biased
    toward only keyword-findable cases.

Output: data/gold_candidates.jsonl. The engineer then applies labeling_rubric.md to
each candidate (recording label + provenance + rationale) to produce data/gold.jsonl.

Selection is seeded and ordering is by issue number, so the candidate set is
reproducible from the frozen corpus.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.labels import MAINTAINER_LABEL_MAP, map_maintainer_labels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.jsonl"
OUT = ROOT / "data" / "gold_candidates.jsonl"
SEED = 1234

# Targets per class. Common classes are sampled; rare classes take all available
# candidates (capped) because supply is the binding constraint, not budget.
TARGETS = {"bug": 30, "enhancement": 30, "security": 22,
           "question": 20, "documentation": 16, "other": 14}
N_PLAIN_UNLABELED = 16  # extra no-signal issues to hand-label across any class

# Keyword recall patterns to surface rare-class candidates from unlabeled issues.
# These widen recall only; the rubric (not the keyword) decides the final label.
KEYWORDS = {
    "documentation": re.compile(
        r"\b(docs?|documentation|readme|man page|help text|tutorial|typo|"
        r"example|clarif\w*|wiki)\b", re.I),
    "question": re.compile(
        r"(how (do|can|to|would) i|is there a way|is it possible|"
        r"what('?s| is) the (way|recommended)|can i |\?$)", re.I),
    "security": re.compile(
        r"\b(vulnerab\w*|cve-?\d|security|credential|secret|token leak|"
        r"exposure|exfiltrat\w*|insecure|exploit)\b", re.I),
    "other": re.compile(r"\b(spam|duplicate|test issue|off-topic|please ignore)\b", re.I),
}


def _text(issue: dict) -> str:
    return f"{issue.get('title','')}\n{issue.get('body','') or ''}"


def main() -> int:
    corpus = [json.loads(l) for l in CORPUS.open()]
    by_number = {i["number"]: i for i in corpus}
    rng = random.Random(SEED)

    # Annotate each issue with its maintainer prior + conflict flag.
    for i in corpus:
        mapped = {MAINTAINER_LABEL_MAP[l.lower()]
                  for l in i["maintainer_labels"] if l.lower() in MAINTAINER_LABEL_MAP}
        i["_prior"] = map_maintainer_labels(i["maintainer_labels"])
        i["_conflict"] = len(mapped) > 1
        i["_unlabeled"] = len(i["maintainer_labels"]) == 0

    selected: dict[int, dict] = {}

    def add(issue: dict, reason: str):
        n = issue["number"]
        if n not in selected:
            selected[n] = {
                "number": n,
                "title": issue.get("title", ""),
                "body": (issue.get("body") or "")[:1200],
                "maintainer_labels": issue["maintainer_labels"],
                "prior": issue["_prior"],
                "conflict": issue["_conflict"],
                "selection_reason": reason,
            }

    # 1) Per class: maintainer-mapped candidates first, then keyword recall to fill.
    for cls, target in TARGETS.items():
        mapped = sorted([i for i in corpus if i["_prior"] == cls], key=lambda x: x["number"])
        rng.shuffle(mapped)
        for i in mapped[:target]:
            add(i, f"prior:{cls}")
        # Top up rare classes via keyword recall over the UNLABELED pool.
        if cls in KEYWORDS:
            need = target - sum(1 for v in selected.values() if v["selection_reason"] == f"prior:{cls}")
            if need > 0:
                kw = sorted([i for i in corpus
                             if i["_unlabeled"] and KEYWORDS[cls].search(_text(i))],
                            key=lambda x: x["number"])
                rng.shuffle(kw)
                for i in kw:
                    if need <= 0:
                        break
                    if i["number"] not in selected:
                        add(i, f"keyword:{cls}")
                        need -= 1

    # 2) Plain unlabeled block (no keyword filter) for unbiased coverage.
    plain = sorted([i for i in corpus if i["_unlabeled"] and i["number"] not in selected],
                   key=lambda x: x["number"])
    rng.shuffle(plain)
    for i in plain[:N_PLAIN_UNLABELED]:
        add(i, "unlabeled_sample")

    rows = sorted(selected.values(), key=lambda x: x["number"])
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary
    from collections import Counter
    by_reason = Counter(r["selection_reason"] for r in rows)
    by_prior = Counter(r["prior"] for r in rows)
    print(f"Selected {len(rows)} gold candidates -> {OUT}")
    print("By selection reason:", dict(sorted(by_reason.items())))
    print("By maintainer prior:", dict(sorted(by_prior.items(), key=lambda x: str(x[0]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
