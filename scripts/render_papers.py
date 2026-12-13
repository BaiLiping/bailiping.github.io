#!/usr/bin/env python3
"""Render the searchable archive. Source data and generated prose are never treated as HTML."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from html import escape as esc
import json
from pathlib import Path
import re
from urllib.parse import quote
from zoneinfo import ZoneInfo

from paper_sources import DOI, valid_date
from review_papers import FIELDS, SCOPE, recent
from watch_api import compact

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "work/papers"
TOPICS = ("Radio SLAM", "Multipath SLAM", "Signal processing", "RF splatting", "Theory")
REFERENCES = {"arXiv": "https://info.arxiv.org/help/api/user-manual.html",
              "Crossref": "https://www.crossref.org/documentation/retrieve-metadata/rest-api/",
              "OpenAlex": "https://help.openalex.org/api/"}
FIELD_LABELS = {"method": "Method", "assumptions": "Assumptions",
                "limitations": "Limitations", "relevance": "Research relevance"}
METADATA = {"id", "title", "authors", "sources", "arxiv", "doi", "openalex", "version", "kind", "venue",
            "issued", "submitted", "updated", "first_seen", "added_on", "revised_at", "tags", "topic", "match",
            "aliases", "possible_duplicates", "abstract_hash", "review", "deep_review"}
BOOKMARK = '''<svg width="17" height="19" viewBox="0 0 18 20" fill="none" stroke="currentColor"
 stroke-width="1.8" stroke-linejoin="round" aria-hidden="true"><path d="M3 2.8A1.3 1.3 0 0 1 4.3 1.5h9.4A1.3 1.3 0 0 1 15 2.8V18l-6-4-6 4Z"/></svg>'''
CHEVRON = '''<svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor"
 stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m3 6 5 5 5-5"/></svg>'''


def date_label(value):
    if not valid_date(value):
        raise ValueError("Invalid date")
    return datetime.strptime(value, {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}[len(value)]).strftime(
        {4: "%Y", 7: "%b %Y", 10: "%d %b %Y"}[len(value)]).lstrip("0")


def stamp(value):
    d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Missing timezone")
    return d.astimezone(ZoneInfo("Europe/Stockholm"))


def validate(data):
    if data["schema_version"] != 1 or not data["papers"] or set(data["sources"]) != set(REFERENCES):
        raise ValueError("Invalid archive")
    stamp(data["generated_at"])
    for stats in data["sources"].values():
        if not (0 <= stats["completed"] <= stats["queries"] and stats["queries"] > 0):
            raise ValueError("Invalid source counts")
        if stats.get("last_success"):
            stamp(stats["last_success"])
    ids = set()
    for r in data["papers"]:
        if (not re.fullmatch(r"[a-f0-9]{18}", r["id"]) or r["id"] in ids
                or not isinstance(r["title"], str) or not r["title"].strip()
                or r["topic"] not in TOPICS or not r["authors"]
                or not all(isinstance(a, str) and a.strip() for a in r["authors"])
                or not r["sources"] or not set(r["sources"]) <= set(REFERENCES)
                or not valid_date(r["first_seen"]) or not set(r) <= METADATA
                or not all(re.fullmatch(r"[a-f0-9]{18}", x) and x not in ids and x != r["id"]
                           for x in r.get("aliases", []))
                or not any(r.get(k) for k in ("submitted", "issued"))
                or any(not valid_date(r[k]) for k in ("submitted", "issued", "updated", "first_seen",
                                                      "added_on", "revised_at") if k in r)):
            raise ValueError("Invalid paper metadata")
        ids.add(r["id"])
        ids.update(r.get("aliases", []))
        if (not any(r.get(k) for k in ("arxiv", "doi", "openalex"))
                or ("arxiv" in r and not re.fullmatch(r"\d{4}\.\d{4,5}", r["arxiv"]))
                or ("version" in r and (not r.get("arxiv") or type(r["version"]) is not int or not 1 <= r["version"] <= 9999))
                or ("doi" in r and not DOI.fullmatch(r["doi"]))
                or ("openalex" in r and not re.fullmatch(r"W\d{1,18}", r["openalex"]))):
            raise ValueError("Invalid bibliographic identifier")
        if "review" in r:
            review = r["review"]
            if (set(review) != {"priority", "summary", "model", "date", *FIELDS}
                    or not valid_date(review["date"]) or review["priority"] not in SCOPE
                    or not re.fullmatch(r"[a-f0-9]{64}", r.get("abstract_hash", ""))):
                raise ValueError("Invalid abstract notes")
            for key in ("summary", *FIELDS):
                compact(review[key], 420)
        if "deep_review" in r:
            d = r["deep_review"]
            if (not r.get("review") or not r.get("version") or d["version"] != r["version"]
                    or set(d) != {"version", "fields", "date", "model"} or not valid_date(d["date"])
                    or "method" not in d["fields"] or len(d["fields"]) < 2):
                raise ValueError("Article version mismatch")
            for key, field in d["fields"].items():
                if (key not in FIELDS or set(field) != {"note", "section", "heading"}
                        or not field["heading"].strip() or not re.fullmatch(r"S\d+(?:\.SS+\d+)*", field["section"])):
                    raise ValueError("Invalid section reference")
                compact(field["note"], 480)


def links(r):
    result = {}
    if r.get("arxiv"):
        identifier = r["arxiv"] + (f"v{r['version']}" if r.get("version") else "")
        result["arXiv"] = "https://arxiv.org/abs/" + identifier
        result["PDF"] = "https://arxiv.org/pdf/" + identifier
    if r.get("doi"):
        result["DOI"] = "https://doi.org/" + quote(r["doi"], safe="/:.-_()")
    if r.get("openalex"):
        result["OpenAlex"] = "https://openalex.org/" + r["openalex"]
    return result


def bibtex(r):
    # Protect BibTeX syntax from untrusted titles, including literal LaTeX commands.
    def safe(s):
        return re.sub(r"[{}\\\r\n]", " ", s).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    year = (r.get("issued") or r["submitted"])[:4]
    kind = {"journal-article": "article", "proceedings-article": "inproceedings"}.get(r.get("kind"), "misc")
    fields = {"title": "{" + safe(r["title"]) + "}", "author": " and ".join(map(safe, r["authors"])),
              "year": year, "url": links(r).get("DOI") or next(iter(links(r).values()))}
    if r.get("venue"):
        fields[{"article": "journal", "inproceedings": "booktitle"}.get(kind, "howpublished")] = safe(r["venue"])
    if r.get("doi"):
        fields["doi"] = r["doi"]
    if r.get("arxiv"):
        fields.update(archivePrefix="arXiv", eprint=r["arxiv"])
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items())
    return f"@{kind}{{radio{year}_{r['id']},\n{body}\n}}\n"


def review_level(r):
    return "full" if r.get("deep_review") else "abstract" if r.get("review") else "metadata"


def change_label(r, day):
    threshold = (day - timedelta(days=6)).isoformat()
    if r.get("revised_at", "") >= threshold:
        return "Revised"
    if r.get("added_on", "") >= threshold:
        return "New"
    return ""


def ranking(r, day):
    priority = {"Direct": 24, "Supporting": 11, "Adjacent": 0}.get(r.get("review", {}).get("priority"), 0)
    freshness = 20 if recent(r) >= (day - timedelta(days=120)).isoformat() else 0
    change = 15 if change_label(r, day) else 0
    return r["match"] + priority + freshness + change + (20 if r.get("deep_review") else 0)


def notes(r):
    level = review_level(r)
    details = []
    review = r.get("review")
    if review:
        for key in FIELDS:
            article = r.get("deep_review", {}).get("fields", {}).get(key)
            text = esc(review[key])
            if article:
                destination = f"https://arxiv.org/html/{r['arxiv']}v{r['version']}#{article['section']}"
                heading = article["heading"]
                short = heading.split()[0]
                label = "Section " + short if re.fullmatch(r"[IVX0-9]+(?:-[A-Z0-9]+)*", short) else heading
                text = f'{esc(article["note"])} <a href="{destination}" title="{esc(heading)}">{esc(label)}</a>'
            elif level == "full":
                text += " (Abstract)"
            details.append((FIELD_LABELS[key], text))
        basis = "AI review of selected full-text sections" if level == "full" else "AI review of the abstract"
        details.append(("Review basis", f'{basis} · {esc(review["priority"])} match'))
    else:
        details.append(("Review basis", "Bibliographic record only. Follow the source link to read the paper."))
    provenance = []
    if r.get("arxiv"):
        label = "arXiv " + r["arxiv"] + (f"v{r['version']}" if r.get("version") else "")
        if r.get("submitted"):
            label += " · submitted " + date_label(r["submitted"])
        if r.get("updated") and r.get("updated") != r.get("submitted"):
            label += " · revised " + date_label(r["updated"])
        provenance.append(esc(label))
    if r.get("issued"):
        provenance.append(esc((r.get("venue") or "Published record") + " · " + date_label(r["issued"])))
    if r.get("doi"):
        provenance.append(esc(r["doi"]))
    if r.get("possible_duplicates"):
        provenance.append("Possible duplicate indexed with different identifiers or authors.")
    details.append(("Record", "<br>".join(provenance)))
    if r["tags"]:
        details.append(("Topics", esc(" · ".join(r["tags"]))))
    return "".join(f"<dt>{label}</dt><dd>{body}</dd>" for label, body in details)


def paper(r, day, first):
    uid = r["id"]
    when = r.get("submitted") or r["issued"]
    level = review_level(r)
    badge = change_label(r, day)
    urls = links(r)
    source_links = " ".join(f'<a href="{esc(url)}">{label}</a>' for label, url in urls.items())
    if level == "metadata":
        summary = esc((r.get("venue") + " · " if r.get("venue") else "") + "Metadata only")
    else:
        summary = esc(r["review"]["summary"])
    flag = f'<span class="change">{badge}</span>' if badge else ""
    toggle = "Review" if level != "metadata" else "Details"
    topics = "|".join([r["topic"], *r["tags"]])
    aliases = "|".join(r.get("aliases", []))
    priority = r.get("review", {}).get("priority", "")
    citation = quote(bibtex(r), safe="")
    return f'''<article class="paper" data-id="{uid}" data-aliases="{esc(aliases)}" data-date="{when}" data-changed="{recent(r)}" data-change="{badge}" data-level="{level}" data-priority="{priority}" data-topics="{esc(topics)}" aria-labelledby="title-{uid}">
  <div class="date"><time datetime="{when}">{date_label(when)}</time><span>{esc(r["topic"])}</span>{flag}</div>
  <div class="body">
    <h2 id="title-{uid}"><a href="{esc(next(iter(urls.values())))}">{esc(r["title"])}</a></h2>
    <p class="authors">{esc(", ".join(r["authors"]))}</p>
    <p class="summary">{summary}</p>
    <div class="links"><button hidden class="toggle" type="button" aria-controls="review-{uid}" aria-expanded="{'true' if first else 'false'}">{toggle}{CHEVRON}</button>
      {source_links} <a download="paper-{uid}.bib" href="data:application/x-bibtex;charset=utf-8,{citation}">BibTeX</a></div>
    <dl id="review-{uid}">{notes(r)}</dl>
  </div>
  <button hidden class="bookmark" type="button" aria-label="Save {esc(r['title'])}" aria-pressed="false">{BOOKMARK}</button>
</article>'''


def render(data, template):
    validate(data)
    updated = stamp(data["generated_at"])
    day = updated.date()
    papers = sorted(data["papers"], key=lambda r: (ranking(r, day), recent(r), r["id"]), reverse=True)
    filters = sorted({tag for r in papers for tag in r["tags"]}, key=str.lower)
    options = "".join(f"<option>{esc(v)}</option>" for v in (*TOPICS, *filters))
    sources = []
    incomplete = False
    for name in REFERENCES:
        s = data["sources"][name]
        status = f'{s["completed"]} of {s["queries"]} searches completed'
        if s["completed"] < s["queries"]:
            incomplete = True
            status += " · " + ", ".join(s["errors"])
            if s.get("last_success"):
                status += " · last complete " + date_label(stamp(s["last_success"]).date().isoformat())
        sources.append(f'<li><a href="{REFERENCES[name]}">{name}</a> · {esc(status)}</li>')
    fill = {"UPDATED": date_label(day.isoformat()), "UTC": esc(data["generated_at"]),
            "SOURCE_LABEL": "Sources · partial" if incomplete else "Sources",
            "SOURCES": "".join(sources), "TOPICS": options,
            "TOTAL": str(len(papers)), "BOOKMARK": BOOKMARK, "CHEVRON": CHEVRON,
            "PAPERS": "\n".join(paper(r, day, i == 0) for i, r in enumerate(papers))}
    return re.sub(r"<!-- ([A-Z_]+) -->", lambda m: fill[m[1]], template.replace(
        '    <meta name="robots" content="noindex">\n', ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--data", type=Path, default=PAGE / "papers.json")
    parser.add_argument("--output", type=Path, default=PAGE / "index.html")
    args = parser.parse_args()
    page = render(json.loads(args.data.read_text()), (PAGE / "template.html").read_text())
    if args.check:
        if not args.output.is_file() or args.output.read_text() != page:
            parser.exit(1, "Stale paper finder. Run python3 scripts/render_papers.py\n")
    else:
        args.output.write_text(page)
    print(f"Paper finder {'verified' if args.check else 'rendered'}.")


if __name__ == "__main__":
    main()
