"""Assemble the final gold set from adjudicated labels.

Each entry below is the result of reading the issue and applying labeling_rubric.md.
`provenance` is:
  * "maintainer" -- a clean maintainer type-label that the rubric confirmed on reading.
  * "hand"       -- assigned by reading (issue was unlabeled, carried only topic/process
                    tags, or the maintainer label was wrong under the rubric).
RATIONALES documents the non-obvious calls and every case where the rubric overrode a
maintainer label, so the disagreements are auditable rather than hidden.

This script joins these decisions with data/gold_candidates.jsonl (for title / maintainer
labels / prior) and writes data/gold.jsonl, then reports the class distribution and how
often the rubric label agreed with the maintainer-label prior.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data" / "gold_candidates.jsonl"
OUT = ROOT / "data" / "gold.jsonl"

# number -> (gold_label, provenance)
LABELS: dict[int, tuple[str, str]] = {
    # ---- batch 1 ----
    24: ("documentation", "hand"), 28: ("documentation", "hand"), 43: ("enhancement", "hand"),
    50: ("enhancement", "hand"), 66: ("enhancement", "hand"), 73: ("bug", "hand"),
    77: ("enhancement", "hand"), 81: ("bug", "hand"), 84: ("bug", "hand"),
    95: ("enhancement", "hand"), 127: ("bug", "hand"), 128: ("bug", "hand"),
    133: ("enhancement", "hand"), 181: ("bug", "hand"), 183: ("question", "hand"),
    184: ("documentation", "hand"), 212: ("bug", "hand"), 226: ("enhancement", "maintainer"),
    227: ("bug", "hand"), 238: ("enhancement", "maintainer"), 244: ("enhancement", "hand"),
    247: ("bug", "hand"), 248: ("bug", "hand"), 271: ("documentation", "hand"),
    289: ("bug", "hand"), 298: ("question", "maintainer"), 308: ("question", "maintainer"),
    309: ("question", "maintainer"), 336: ("question", "maintainer"), 346: ("enhancement", "maintainer"),
    381: ("bug", "hand"), 385: ("bug", "hand"), 409: ("question", "maintainer"),
    417: ("question", "maintainer"), 420: ("enhancement", "maintainer"), 425: ("bug", "hand"),
    441: ("enhancement", "hand"), 452: ("enhancement", "hand"), 476: ("bug", "hand"),
    493: ("question", "maintainer"), 535: ("question", "maintainer"), 543: ("enhancement", "maintainer"),
    546: ("question", "hand"), 556: ("question", "hand"), 567: ("bug", "hand"),
    # ---- batch 2 ----
    640: ("question", "maintainer"), 654: ("other", "hand"), 656: ("bug", "hand"),
    659: ("bug", "hand"), 671: ("bug", "hand"), 699: ("enhancement", "maintainer"),
    710: ("question", "maintainer"), 716: ("documentation", "hand"), 729: ("security", "maintainer"),
    735: ("security", "maintainer"), 773: ("enhancement", "hand"), 784: ("bug", "maintainer"),
    790: ("enhancement", "maintainer"), 811: ("security", "maintainer"), 812: ("security", "maintainer"),
    830: ("security", "maintainer"), 834: ("enhancement", "maintainer"), 843: ("security", "maintainer"),
    846: ("enhancement", "maintainer"), 849: ("security", "maintainer"), 857: ("question", "hand"),
    859: ("security", "maintainer"), 881: ("bug", "maintainer"), 889: ("documentation", "hand"),
    916: ("bug", "maintainer"), 927: ("security", "maintainer"), 930: ("bug", "maintainer"),
    936: ("enhancement", "maintainer"), 958: ("security", "maintainer"), 964: ("enhancement", "maintainer"),
    978: ("enhancement", "maintainer"), 980: ("question", "hand"), 992: ("enhancement", "maintainer"),
    997: ("enhancement", "maintainer"), 999: ("bug", "maintainer"), 1001: ("bug", "maintainer"),
    1003: ("bug", "maintainer"), 1018: ("bug", "maintainer"), 1024: ("bug", "maintainer"),
    1028: ("enhancement", "maintainer"), 1061: ("security", "maintainer"), 1064: ("bug", "maintainer"),
    1066: ("security", "maintainer"), 1074: ("bug", "maintainer"), 1083: ("enhancement", "maintainer"),
    # ---- batch 3 ----
    1088: ("bug", "maintainer"), 1090: ("security", "maintainer"), 1091: ("security", "maintainer"),
    1092: ("security", "maintainer"), 1094: ("security", "maintainer"), 1095: ("security", "maintainer"),
    1096: ("security", "maintainer"), 1130: ("security", "maintainer"), 1131: ("security", "maintainer"),
    1139: ("security", "maintainer"), 1156: ("documentation", "maintainer"), 1171: ("bug", "maintainer"),
    1176: ("bug", "maintainer"), 1190: ("documentation", "maintainer"), 1192: ("bug", "maintainer"),
    1196: ("security", "maintainer"), 1262: ("enhancement", "maintainer"), 1284: ("bug", "maintainer"),
    1322: ("bug", "maintainer"), 1326: ("enhancement", "maintainer"), 1335: ("enhancement", "maintainer"),
    1344: ("bug", "maintainer"), 1359: ("enhancement", "maintainer"), 1361: ("enhancement", "maintainer"),
    1363: ("other", "hand"), 1367: ("enhancement", "maintainer"), 1394: ("bug", "maintainer"),
    1396: ("bug", "maintainer"), 1419: ("enhancement", "maintainer"), 1447: ("bug", "maintainer"),
    1460: ("enhancement", "maintainer"), 1465: ("other", "hand"), 1574: ("enhancement", "maintainer"),
    1610: ("documentation", "hand"), 1624: ("enhancement", "maintainer"), 1656: ("bug", "maintainer"),
    1683: ("bug", "maintainer"), 1689: ("bug", "maintainer"), 1710: ("bug", "maintainer"),
    1719: ("enhancement", "maintainer"), 1722: ("enhancement", "hand"), 1750: ("bug", "maintainer"),
    1782: ("bug", "maintainer"), 1795: ("enhancement", "maintainer"), 1797: ("bug", "maintainer"),
}

# Non-obvious calls and rubric-vs-maintainer overrides, for auditability.
RATIONALES: dict[int, str] = {
    425: "Maintainer labeled 'question'; body describes a hang/'does not work' -> defect. Rubric bug>question.",
    567: "Maintainer labeled 'question'; 'wrong Disk size and VCPUs on creation' is a defect claim -> bug.",
    857: "Maintainer labeled 'suggestion'; text is a pure how-to ('how to create a droplet from an image??') -> question.",
    889: "Maintainer labeled 'bug'; complaint is that the size unit is undocumented in help/docs -> documentation.",
    980: "Maintainer labeled 'bug'; no malfunction, user asks usage questions about the command -> question.",
    1465: "Maintainer labeled 'suggestion'; request is for DO's web-terminal source, off-topic for doctl -> other.",
    654: "About 'geth' (Ethereum), not doctl -- off-topic/wrong repo -> other.",
    1363: "Body is a GitHawk signature link, title 'spam link' -> other (spam).",
    1722: "Keyword-surfaced as docs but is a proposal to add golangci-lint tooling -> enhancement.",
    183: "Asks 'Can you advise how to do this?' for multi-tag create; rubric question>enhancement.",
    773: "'Is there a way to wait for cloud-init?' -- capability absent, so missing-feature -> enhancement.",
    452: "Adding valid options to help text requires code (dynamic listing), not a docs edit -> enhancement.",
}


def main() -> int:
    cand = {json.loads(l)["number"]: json.loads(l) for l in CANDIDATES.open()}
    missing = set(cand) - set(LABELS)
    if missing:
        print(f"WARNING: {len(missing)} candidates have no label: {sorted(missing)}")

    rows = []
    for num, (label, prov) in sorted(LABELS.items()):
        c = cand.get(num, {})
        prior = c.get("prior")
        rows.append({
            "number": num,
            "gold_label": label,
            "provenance": prov,
            "maintainer_labels": c.get("maintainer_labels", []),
            "prior": prior,
            "agrees_with_prior": (prior == label) if prior is not None else None,
            "rationale": RATIONALES.get(num, ""),
            "title": c.get("title", ""),
        })

    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dist = Counter(r["gold_label"] for r in rows)
    prov = Counter(r["provenance"] for r in rows)
    with_prior = [r for r in rows if r["prior"] is not None]
    agree = sum(1 for r in with_prior if r["agrees_with_prior"])
    print(f"Wrote {len(rows)} gold labels -> {OUT}")
    print("Class distribution:", dict(sorted(dist.items(), key=lambda x: -x[1])))
    print("Provenance:", dict(prov))
    print(f"Gold vs maintainer prior: agree {agree}/{len(with_prior)} "
          f"({100*agree/len(with_prior):.0f}%) where a prior existed "
          f"-> {len(with_prior)-agree} rubric overrides.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
