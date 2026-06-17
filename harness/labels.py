"""Label schema, maintainer-label mapping, and model-output parsing.

Two distinct concerns live here:

1. Mapping doctl's *maintainer* labels onto the customer's six-label schema. The
   maintainer vocabulary (23 distinct labels) mixes three kinds of tag:
     - type    -> maps to the schema (bug, suggestion/enhancement, question, docs,
                  security vulnerability, duplicate)
     - topic   -> e.g. do-api, snap, windows, packaging  (no type signal)
     - process -> e.g. hacktoberfest, good first issue, wip  (no type signal)
   Only the *type* tags carry a class signal, and even those are inconsistent
   (two labels -- "suggestion" and "enhancement" -- mean the same thing). So this
   mapping produces a weak PRIOR used to stratify sampling, never trusted as gold.

2. Parsing a model's raw text into exactly one schema label, with parse failures
   surfaced explicitly rather than silently coerced.
"""
from __future__ import annotations

import json
import re

from .config import LABELS

# Maintainer label (lowercased) -> schema label. Absent keys carry no type signal.
MAINTAINER_LABEL_MAP: dict[str, str] = {
    "bug": "bug",
    "suggestion": "enhancement",
    "enhancement": "enhancement",
    "question": "question",
    "docs": "documentation",
    "security vulnerability": "security",
    "duplicate": "other",
}

# When an issue carries several mappable type-labels, resolve by precedence:
# security is most consequential to surface; a confirmed bug outranks a feature ask;
# duplicate/other is the weakest claim.
PRECEDENCE: tuple[str, ...] = ("security", "bug", "documentation", "question", "enhancement", "other")


def map_maintainer_labels(maintainer_labels: list[str]) -> str | None:
    """Return the schema label implied by maintainer tags, or None if none apply."""
    mapped = {MAINTAINER_LABEL_MAP[lbl.lower()]
              for lbl in maintainer_labels if lbl.lower() in MAINTAINER_LABEL_MAP}
    if not mapped:
        return None
    for cls in PRECEDENCE:
        if cls in mapped:
            return cls
    return None  # unreachable given PRECEDENCE covers LABELS


_LABEL_RE = re.compile(r"\b(" + "|".join(LABELS) + r")\b", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def parse_label(raw: str) -> str | None:
    """Extract exactly one schema label from raw model output.

    Strategy, most-to-least structured:
      1. strip any <think>...</think> reasoning trace,
      2. try strict JSON  {"label": "..."},
      3. else regex for a schema word; accept only if a single distinct label appears.
    Returns None on failure (ambiguous/empty/none) -- callers record this as a
    parse error and count it as incorrect, never as a silent `other`.
    """
    if not raw:
        return None
    text = _THINK_RE.sub("", raw).strip()

    # 2. JSON object with a "label" field (the format we ask for).
    try:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            obj = json.loads(text[start:end + 1])
            cand = str(obj.get("label", "")).strip().lower()
            if cand in LABELS:
                return cand
    except (json.JSONDecodeError, AttributeError, ValueError):
        pass

    # 3. Fall back to scanning for schema words; require an unambiguous single label.
    found = {m.group(1).lower() for m in _LABEL_RE.finditer(text)}
    if len(found) == 1:
        return next(iter(found))
    return None
