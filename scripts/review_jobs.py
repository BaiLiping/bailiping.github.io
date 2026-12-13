#!/usr/bin/env python3
"""Add evidence-backed, role-specific public notes to the weekly jobs archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from watch_api import FAST, Reviewer, TEXT, choice, compact, matched_items, record, rows, write_json

ROOT = Path(__file__).resolve().parents[1]
FOCUS = ("Algorithm research", "Algorithm development", "Software engineering",
         "Test and verification", "Systems engineering", "Other")
FORMAT = rows(record(ref=TEXT, focus=choice(*FOCUS), duty=TEXT, qualification=TEXT, evidence=TEXT))
TASK = """For each job, return its unique ref exactly once. Classify the actual main responsibility,
not the employer or team. Distinguish algorithm design, developing production software, system
design, and testing. Describe one specific technical duty in at most 28 words and one stated
technical qualification in at most 22 words. Keep required and preferred distinct. Use 'Unspecified'
for a missing qualification. Include an exact contiguous 4 to 16 word evidence fragment copied
from that job's description supporting the duty. If the role is unclear return empty evidence.
No advice to a candidate. Do not discuss eligibility, nationality, work authorization, visas,
clearance, compensation, hiring status or personal details. Use 'sensing' in place of 'radar' in prose."""
SENSITIVE = re.compile(r"\b(?:citizen\w*|clearance|sponsor\w*|visas?|eligib\w*|salary|compensation|"
                       r"permanent resident|[Hh]-?1[bB]|work (?:permit|authori[sz]ation)|apply now)\b", re.I)


def excerpt(text):
    if len(text) <= 7400:
        return text
    # A late occurrence of "responsibilities" can be legal boilerplate. Keep
    # the opening paragraphs unless a role heading appears near the start.
    start = re.search(r"what you(?: will|['’]ll) do|responsibilities\b|about the role|your impact|"
                      r"your day.to.day", text[:2400], re.I)
    a = max(0, start.start() - 600) if start else 0
    if len(text) - a <= 7400:
        return text[a:]
    qualifications = re.search(r"qualifications|requirements|what you bring|what you need|your skills",
                               text[a + 350:], re.I)
    b = a + 350 + qualifications.start() if qualifications else a + 4600
    if b <= a + 4600:
        return text[a:a + 7400]
    return text[a:a + 4600] + " […] " + text[b:b + 2700]


def validate(item, body):
    if item["focus"] not in FOCUS:
        raise ValueError("Invalid job focus")
    note = {k: compact(item[k], limit) for k, limit in
            (("focus", 40), ("duty", 280), ("qualification", 235), ("evidence", 210))}
    if any(SENSITIVE.search(v) for v in note.values()):
        raise ValueError("Sensitive inference")
    quote = note["evidence"].strip('“”"')
    match = re.search(re.escape(quote), body, re.I)
    if not 4 <= len(quote.split()) <= 18 or not match:
        raise ValueError("Unsupported evidence")
    note["evidence"] = match.group()
    return note


def review(data, spool, api):
    if spool["generated_at"] != data["generated_at"]:
        raise ValueError("Review input does not match the refresh")
    queue = []
    for job in data["jobs"]:
        text = spool["descriptions"].get(job["id"])
        if (not text or job.get("role_review") or job.get("check_status") != "ok"
                or job.get("status") not in {"open", "listed"}
                or job.get("last_verified") != data["generated_at"] or job.get("posting_unavailable")):
            continue
        if hashlib.sha256((job["title"] + "\n" + text).encode()).hexdigest() != job.get("posting_digest"):
            raise ValueError("Posting changed before review")
        queue.append(job)
    queue.sort(key=lambda j: (max(j["first_seen"], j.get("posting_changed", "")), j["score"]), reverse=True)
    total = 0
    for start in range(0, min(len(queue), 80), 4):
        if api.stop:
            break
        batch = {str(i): j for i, j in enumerate(queue[start:start + 4])}
        payload = [{"ref": ref, "title": j["title"],
                    "description": excerpt(spool["descriptions"][j["id"]])} for ref, j in batch.items()]
        result = api.request("posting_review", TASK, payload, FORMAT, output=1550)
        for job, item in matched_items(result, batch):
            try:
                note = validate(item, spool["descriptions"][job["id"]])
            except (KeyError, TypeError, ValueError):
                continue
            job["role_review"] = {**note, "model": FAST, "reviewed_at": data["generated_at"]}
            total += 1
    return total, len(queue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "career/potential-jobs/jobs.json")
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    api = Reviewer(budget=0.16, max_calls=20, seconds=240)
    count, queued = review(data, json.loads(args.input.read_text()), api)
    # One more pass for invalid quotations or incomplete responses, still
    # within the same request, time and spend limits.
    if 0 < count < queued and not api.stop:
        extra, _ = review(data, json.loads(args.input.read_text()), api)
        count += extra
    if count:
        write_json(args.data, data)
    print(f"Reviewed {count} of {queued} uncached roles. {api.summary()}")
    if count < queued:
        print("::warning::Some postings have only the rule-based topic match.")
