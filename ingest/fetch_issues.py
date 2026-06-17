"""Thin, one-shot ingestion of doctl GitHub issues into a frozen local snapshot.

Design notes (intentionally small -- this is not the interesting part of the exercise):
  * Source: GitHub public REST API, UNAUTHENTICATED by default.
    doctl is a public repo, and the `digitalocean` org enforces SAML SSO, which
    blocks personal OAuth tokens. The public API needs no token; 60 req/hr is
    plenty for ~5-6 pages. A token (GITHUB_TOKEN) is used only if present.
  * Stability: the corpus must be identical across eval runs. We snapshot once to
    data/corpus.jsonl and never touch the network again unless --refresh is passed.
    Every downstream step reads the snapshot, not the live API.
  * Pull requests are excluded: GitHub's issues endpoint returns PRs as "issues";
    we drop any item carrying a `pull_request` key.
  * We store a minimal, stable record per issue and a manifest documenting the pull.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "digitalocean/doctl"
API = f"https://api.github.com/repos/{REPO}/issues"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"
PER_PAGE = 100


def _request(url: str, retries: int = 4) -> tuple[list, dict]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "doctl-eval-harness",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8")), dict(resp.headers)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            # Retry transient gateway errors / timeouts; re-raise client errors (4xx).
            # NB: HTTPError subclasses URLError, so check it first.
            if isinstance(e, urllib.error.HTTPError):
                transient = e.code >= 500
            else:
                transient = True  # network-level URLError / TimeoutError
            if not transient or attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  transient error ({e}); retrying in {wait}s "
                  f"[{attempt + 1}/{retries}]", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _slim(issue: dict) -> dict:
    """Keep only fields the eval needs; preserve raw maintainer labels for analysis."""
    return {
        "number": issue["number"],
        "title": issue.get("title") or "",
        "body": issue.get("body") or "",
        "state": issue.get("state"),
        "created_at": issue.get("created_at"),
        "updated_at": issue.get("updated_at"),
        "closed_at": issue.get("closed_at"),
        "comments": issue.get("comments", 0),
        "author_association": issue.get("author_association"),
        "user": (issue.get("user") or {}).get("login"),
        "html_url": issue.get("html_url"),
        # Raw maintainer labels -- a weak/inconsistent signal we analyze, not trust blindly.
        "maintainer_labels": [lbl["name"] for lbl in issue.get("labels", [])],
    }


def _next_link(link_header: str | None) -> str | None:
    """Parse the GitHub `Link` header and return the rel="next" URL, if any.

    GitHub blocks the `page` param beyond 1000 items and requires cursor-based
    pagination; following the Link header transparently handles both schemes.
    """
    if not link_header:
        return None
    for part in link_header.split(","):
        m = re.search(r'<([^>]+)>;\s*rel="next"', part)
        if m:
            return m.group(1)
    return None


def fetch_all() -> list[dict]:
    issues: list[dict] = []
    # sort=created&direction=asc is both deterministic (stable corpus) and avoids
    # a server-side timeout we hit on doctl's default (updated-desc) ordering.
    url: str | None = (f"{API}?state=all&per_page={PER_PAGE}"
                       f"&sort=created&direction=asc")
    page = 0
    while url:
        page += 1
        batch, headers = _request(url)
        if not batch:
            break
        kept = [_slim(i) for i in batch if "pull_request" not in i]
        issues.extend(kept)
        remaining = headers.get("X-RateLimit-Remaining", "?")
        print(f"  page {page}: {len(batch)} items, {len(kept)} issues (PRs dropped: "
              f"{len(batch) - len(kept)}), rate-limit remaining: {remaining}", file=sys.stderr)
        url = _next_link(headers.get("Link"))
        if url:
            time.sleep(0.5)  # be polite to the public API
    # Deterministic ordering for a stable corpus.
    issues.sort(key=lambda x: x["number"])
    return issues


def main() -> int:
    ap = argparse.ArgumentParser(description="Freeze doctl issues to a local snapshot.")
    ap.add_argument("--refresh", action="store_true",
                    help="Re-pull from the API even if a snapshot already exists.")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CORPUS_PATH.exists() and not args.refresh:
        n = sum(1 for _ in CORPUS_PATH.open())
        print(f"Snapshot already exists: {CORPUS_PATH} ({n} issues). "
              f"Use --refresh to re-pull.", file=sys.stderr)
        return 0

    print(f"Fetching issues from {REPO} (public API)...", file=sys.stderr)
    try:
        issues = fetch_all()
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}", file=sys.stderr)
        return 1

    with CORPUS_PATH.open("w") as f:
        for issue in issues:
            f.write(json.dumps(issue, ensure_ascii=False) + "\n")

    open_n = sum(1 for i in issues if i["state"] == "open")
    closed_n = sum(1 for i in issues if i["state"] == "closed")
    labeled_n = sum(1 for i in issues if i["maintainer_labels"])
    manifest = {
        "repo": REPO,
        "source": "github_public_rest_api",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "total_issues": len(issues),
        "open": open_n,
        "closed": closed_n,
        "with_maintainer_labels": labeled_n,
        "without_maintainer_labels": len(issues) - labeled_n,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nWrote {len(issues)} issues -> {CORPUS_PATH}", file=sys.stderr)
    print(json.dumps(manifest, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
