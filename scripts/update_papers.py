#!/usr/bin/env python3
"""Refresh scholarly metadata and enrich changed papers before building the public archive."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from paper_sources import AcademicClient, collect, merge
from render_papers import validate
from review_papers import review_abstracts, review_articles
from watch_api import Reviewer, write_json

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "work/papers/papers.json"


def refresh(previous, client, api, now):
    today = now[:10]
    records, sources = collect(client, today)
    for site, state in sources.items():
        prior = previous.get("sources", {}).get(site, {})
        state["last_success"] = now if state["completed"] == state["queries"] else prior.get("last_success")
        print(f'{site} completed {state["completed"]}/{state["queries"]} searches ({state["records"]} records).',
              flush=True)
    papers = merge(previous.get("papers", []), records, today)
    if not papers or not any(s["completed"] for s in sources.values()):
        raise ValueError("No usable scholarly results. Existing archive preserved.")
    if previous.get("papers"):
        known = {r["id"] for r in previous["papers"]}
        for row in papers:
            if row["id"] not in known:
                row["added_on"] = today
    reviewed, queued = review_abstracts(papers, api, today)
    if 0 < reviewed < queued and not api.stop and api.calls < 25:
        # Give rejected or truncated batches one retry. Leave room for section reviews.
        retry, _ = review_abstracts(papers, api, today)
        reviewed += retry
    print(f"Reviewed {reviewed} of {queued} uncached abstracts.", flush=True)
    full = review_articles(papers, client, api, today)
    print(f"Added {full} article reviews. {api.summary()}", flush=True)
    if reviewed < queued or api.errors or api.stop:
        print("::warning::Some reading notes may be unavailable. Source records are preserved.")
    # Do not publish full abstracts, manuscripts, prompts or raw API responses.
    return {"schema_version": 1, "generated_at": now, "sources": sources,
            "papers": [{k: v for k, v in row.items() if not k.startswith("_")} for row in papers]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    parser.add_argument("--metadata-only", action="store_true", help="Skip paid reading calls")
    args = parser.parse_args()
    try:
        previous = json.loads(args.output.read_text()) if args.output.exists() else {}
        if previous and (previous.get("schema_version") != 1 or not isinstance(previous.get("papers"), list)):
            raise ValueError("Invalid archive")
        api = Reviewer(budget=0.55, max_calls=28, seconds=420)
        if args.metadata_only:
            api.stop = "metadata only"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snapshot = refresh(previous, AcademicClient(), api, now)
        validate(snapshot)
        write_json(args.output, snapshot)
        print(f"Saved {len(snapshot['papers'])} papers.")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Paper refresh did not replace archive ({type(exc).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
