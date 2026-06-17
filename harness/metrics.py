"""Scoring against ground truth + cross-model agreement.

Standard classification metrics (precision/recall/F1, confusion matrix) come from
scikit-learn -- well-understood and not worth re-deriving. The two metrics the
exercise leans on, cost-per-correct-classification and inter-model agreement, are
computed here explicitly so the dollar/decision figures stay traceable.

Parse failures (predicted label None) are mapped to a distinct "__unparsed__"
class: they count as incorrect (they can never match a gold label) and never get
silently bucketed into `other`, which would corrupt the `other` class metrics.
"""
from __future__ import annotations

from collections import Counter

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .config import LABELS

UNPARSED = "__unparsed__"


def pred_map(run_result: dict) -> dict[int, str | None]:
    """{issue_number: predicted_label_or_None} from a RunResult dict."""
    return {r["number"]: r["label"] for r in run_result["records"]}


def cost_map(run_result: dict) -> dict[int, float]:
    return {r["number"]: r["cost_usd"] for r in run_result["records"]}


def scored_metrics(run_result: dict, gold: dict[int, str]) -> dict:
    """Accuracy, per-class P/R/F1, confusion matrix, and cost-per-correct on the gold set."""
    preds, costs = pred_map(run_result), cost_map(run_result)
    numbers = [n for n in gold if n in preds]
    y_true = [gold[n] for n in numbers]
    y_pred = [preds[n] or UNPARSED for n in numbers]

    n = len(numbers)
    n_correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = n_correct / n if n else 0.0

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), zero_division=0)
    per_class = {
        cls: {"precision": float(p[i]), "recall": float(r[i]),
              "f1": float(f1[i]), "support": int(support[i])}
        for i, cls in enumerate(LABELS)
    }
    # Macro-F1 weights every class equally -- the honest headline when classes are
    # imbalanced (here `documentation`/`other` are rare), unlike accuracy.
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(LABELS)

    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist()
    scored_cost = sum(costs.get(num, 0.0) for num in numbers)
    return {
        "n_scored": n,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,                 # rows = true, cols = pred, order = LABELS
        "confusion_labels": list(LABELS),
        "n_unparsed": sum(1 for v in y_pred if v == UNPARSED),
        "scored_cost_usd": scored_cost,
        "cost_per_correct_usd": (scored_cost / n_correct) if n_correct else None,
    }


def agreement(run_a: dict, run_b: dict) -> dict:
    """Fraction of issues where both models produced the same (non-None) label."""
    pa, pb = pred_map(run_a), pred_map(run_b)
    common = [n for n in pa if n in pb]
    both_labeled = [n for n in common if pa[n] is not None and pb[n] is not None]
    agree = sum(1 for n in both_labeled if pa[n] == pb[n])
    return {
        "n_compared": len(both_labeled),
        "n_agree": agree,
        "agreement_rate": (agree / len(both_labeled)) if both_labeled else 0.0,
        "disagreements": [n for n in both_labeled if pa[n] != pb[n]],
    }


def label_distribution(run_result: dict) -> dict[str, int]:
    """Count of suggested labels (parse failures bucketed as __unparsed__)."""
    c = Counter((r["label"] or UNPARSED) for r in run_result["records"])
    return dict(c)
