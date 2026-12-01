#!/usr/bin/env python3
"""Validate the robot-localization research snapshot and render its static public page."""

import argparse
from datetime import date
from html import escape
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "career" / "industry-analysis"
SCOPES = ("Robot localization", "Radio localization", "Robotics outlook", "Direct ISAC", "6G outlook", "Network economics")
SOURCE_TYPES = (
    "Independent analyst", "Investment bank", "Asset manager", "Consultancy", "Industry research",
    "Research publication", "Vendor", "Standards organization", "Industry alliance",
)
CONTEXT_TYPES = {"Vendor", "Standards organization", "Industry alliance"}
RESEARCH_TYPES = {"Research publication"}


def string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    if any(ord(character) < 32 and character not in "\n\t" for character in value):
        raise ValueError(f"{label} contains control characters")
    return value


def record(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def items(value, label, *, allow_empty=True):
    if not isinstance(value, list) or (not allow_empty and not value):
        raise ValueError(f"{label} must be {'a nonempty' if not allow_empty else 'an'} array")
    return value


def strings(value, label, *, allow_empty=True):
    for index, item in enumerate(items(value, label, allow_empty=allow_empty)):
        string(item, f"{label}[{index}]")
    return value


def full_date(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{label} must be YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid date") from exc


def publication_date(value, label):
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"\d{4}", value):
        return full_date(value + "-01-01", label)
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}", value):
        return full_date(value + "-01", label)
    return full_date(value, label)


def https_url(value, label):
    string(value, label)
    if re.search(r"\s", value):
        raise ValueError(f"{label} must not contain whitespace")
    try:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError()
        if parsed.port not in {None, 443}:
            raise ValueError()
    except ValueError as exc:
        raise ValueError(f"{label} must be an HTTPS source URL without credentials") from exc
    return value


def validate(data):
    record(data, "snapshot")
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported schema_version")
    last_checked = full_date(data.get("last_checked"), "last_checked")
    for name in ("schedule_label", "coverage_note"):
        string(data.get(name), name)

    reports = items(data.get("reports"), "reports", allow_empty=False)
    report_ids = set()
    report_urls = set()
    for index, report in enumerate(reports):
        label = f"reports[{index}]"
        record(report, label)
        report_id = string(report.get("id"), label + ".id")
        if not re.fullmatch(r"[a-z][a-z0-9-]*", report_id) or report_id in report_ids:
            raise ValueError(f"{label}.id must be a unique lowercase slug")
        report_ids.add(report_id)
        for field in ("title", "publisher", "publisher_type", "scope", "access", "relevance", "limitations"):
            string(report.get(field), f"{label}.{field}")
        if report["scope"] not in SCOPES:
            raise ValueError(f"{label}.scope must be one of {SCOPES}")
        if report["publisher_type"] not in SOURCE_TYPES:
            raise ValueError(f"{label}.publisher_type must be one of {SOURCE_TYPES}")
        url = https_url(report.get("url"), label + ".url")
        if url in report_urls:
            raise ValueError(f"{label}.url duplicates another report")
        report_urls.add(url)
        strings(report.get("summary"), label + ".summary", allow_empty=False)
        strings(report.get("tags"), label + ".tags")
        checked = full_date(report.get("checked"), label + ".checked")
        added = full_date(report.get("added"), label + ".added")
        published = publication_date(report.get("published"), label + ".published")
        if added > checked or checked > last_checked:
            raise ValueError(f"{label} requires added <= checked <= last_checked")
        if published and published > checked:
            raise ValueError(f"{label}.published is later than its verification date")

    def references(value, label, *, allow_empty=True):
        strings(value, label, allow_empty=allow_empty)
        if len(set(value)) != len(value) or any(ref not in report_ids for ref in value):
            raise ValueError(f"{label} contains duplicate or unknown report IDs")

    brief = record(data.get("latest_brief"), "latest_brief")
    if full_date(brief.get("date"), "latest_brief.date") > last_checked:
        raise ValueError("latest_brief.date is later than last_checked")
    for field in ("title", "summary"):
        string(brief.get(field), f"latest_brief.{field}")
    for index, takeaway in enumerate(items(brief.get("takeaways"), "latest_brief.takeaways", allow_empty=False)):
        label = f"latest_brief.takeaways[{index}]"
        record(takeaway, label)
        for field in ("title", "text"):
            string(takeaway.get(field), f"{label}.{field}")
        references(takeaway.get("sources"), label + ".sources", allow_empty=False)

    if data.get("robotics_focus") is not None:
        robotics = record(data["robotics_focus"], "robotics_focus")
        for field in ("title", "intro"):
            string(robotics.get(field), f"robotics_focus.{field}")
        strings(robotics.get("questions"), "robotics_focus.questions", allow_empty=False)
        references(robotics.get("source_ids"), "robotics_focus.source_ids", allow_empty=False)

    if data.get("localization_guide") is not None:
        guide = record(data["localization_guide"], "localization_guide")
        for field in ("title", "intro"):
            string(guide.get(field), f"localization_guide.{field}")
        method_ids = set()
        for index, method in enumerate(items(guide.get("methods"), "localization_guide.methods", allow_empty=False)):
            label = f"localization_guide.methods[{index}]"
            record(method, label)
            method_id = string(method.get("id"), label + ".id")
            if not re.fullmatch(r"[a-z][a-z0-9-]*", method_id) or method_id in method_ids:
                raise ValueError(f"{label}.id must be a unique lowercase slug")
            method_ids.add(method_id)
            for field in ("title", "measurement", "contribution", "limitations"):
                string(method.get(field), f"{label}.{field}")
            references(method.get("sources"), label + ".sources", allow_empty=False)
        strings(guide.get("evaluation"), "localization_guide.evaluation", allow_empty=False)
        references(guide.get("source_ids"), "localization_guide.source_ids", allow_empty=False)

    for index, update in enumerate(items(data.get("updates"), "updates", allow_empty=False)):
        label = f"updates[{index}]"
        record(update, label)
        if full_date(update.get("date"), label + ".date") > last_checked:
            raise ValueError(f"{label}.date is later than last_checked")
        for field in ("title", "summary"):
            string(update.get(field), f"{label}.{field}")
        references(update.get("report_ids"), label + ".report_ids")

    for index, source in enumerate(items(data.get("watchlist"), "watchlist", allow_empty=False)):
        label = f"watchlist[{index}]"
        record(source, label)
        string(source.get("name"), label + ".name")
        string(source.get("focus"), label + ".focus")
        https_url(source.get("url"), label + ".url")
    strings(data.get("methodology"), "methodology", allow_empty=False)


def date_text(value):
    if value is None:
        return "Date not stated"
    if len(value) == 4:
        return str(date.fromisoformat(value + "-01-01").year).zfill(4)
    if len(value) == 7:
        return date.fromisoformat(value + "-01").strftime("%B %Y")
    parsed = date.fromisoformat(value)
    return f"{parsed.day} {parsed.strftime('%B %Y')}"


def time_html(value):
    if value is None:
        return "Date not stated"
    if len(value) == 4:
        return escape(date_text(value))
    return f'<time datetime="{escape(value)}">{escape(date_text(value))}</time>'


def source_links(refs, by_id):
    return " · ".join(
        f'<a href="#report-{escape(ref)}">{escape(by_id[ref]["publisher"])} ({escape(date_text(by_id[ref]["published"]))})</a>'
        for ref in refs
    )


def source_category(report):
    if report["publisher_type"] in RESEARCH_TYPES:
        return "research"
    if report["publisher_type"] in CONTEXT_TYPES:
        return "context"
    return "analyst"


def report_card(report):
    e = escape
    category = source_category(report)
    provenance = {
        "context": '<p class="context-label">Context publication</p>',
        "research": '<p class="research-label-note">Research publication · technical evidence</p>',
        "analyst": "",
    }[category]
    findings = "\n".join(f"                <li>{e(item)}</li>" for item in report["summary"])
    robotics = "true" if any(tag.casefold() == "robotics" for tag in report["tags"]) else "false"
    localization = "true" if any(tag.casefold() == "localization" for tag in report["tags"]) else "false"
    return f'''          <article id="report-{e(report['id'])}" class="report-card" data-scope="{e(report['scope'])}" data-source="{e(report['publisher_type'])}" data-category="{category}" data-tags="{e(' '.join(report['tags']))}" data-robotics="{robotics}" data-localization="{localization}" aria-labelledby="title-{e(report['id'])}">
            <div class="report-topline">
              <p class="report-publisher">{e(report['publisher'])} <span>· {e(report['publisher_type'])}</span></p>
              <p class="report-scope">{e(report['scope'])}</p>
            </div>
            <h3 id="title-{e(report['id'])}"><a href="{e(report['url'])}">{e(report['title'])}</a></h3>
            <p class="report-dates"><span>Published: {time_html(report['published'])}</span><span>Checked: {time_html(report['checked'])}</span><span>Added: {time_html(report['added'])}</span></p>
            {provenance}
            <p class="report-access"><strong>Access:</strong> {e(report['access'])}</p>
            <ul class="report-findings">
{findings}
            </ul>
            <p class="report-relevance"><strong>Research relevance · editorial interpretation</strong>{e(report['relevance'])}</p>
            <p class="report-limitations"><strong>Reading limits:</strong> {e(report['limitations'])}</p>
            <a class="report-link" href="{e(report['url'])}">Read original source<span class="visually-hidden">: {e(report['title'])}</span></a>
          </article>'''


def render(data, template):
    validate(data)
    reports = data["reports"]
    by_id = {report["id"]: report for report in reports}
    brief = data["latest_brief"]
    takeaways = []
    for item in brief["takeaways"]:
        takeaways.append(f'''          <div class="brief-takeaway">
            <h3>{escape(item['title'])}</h3>
            <p>{escape(item['text'])}</p>
            <p class="source-links">Sources: {source_links(item['sources'], by_id)}</p>
          </div>''')
    brief_html = f'''<p class="brief-label"><span>Editorial assessment</span>{time_html(brief['date'])}</p>
        <h2 id="brief-heading">{escape(brief['title'])}</h2>
        <p class="brief-summary">{escape(brief['summary'])}</p>
        <div class="brief-takeaways">
{chr(10).join(takeaways)}
        </div>'''
    robotics_html = ""
    if data.get("robotics_focus") is not None:
        robotics = data["robotics_focus"]
        questions = "\n".join(f"          <li>{escape(question)}</li>" for question in robotics["questions"])
        robotics_html = f'''<section id="robotics-focus" class="analysis-section robotics-focus" aria-labelledby="robotics-heading">
        <p class="analysis-eyebrow">Research focus / Robot localization</p>
        <h2 id="robotics-heading">{escape(robotics['title'])}</h2>
        <p class="robotics-focus-intro">{escape(robotics['intro'])}</p>
        <ul class="robotics-questions">
{questions}
        </ul>
        <p class="source-links">Sources informing these research questions: {source_links(robotics['source_ids'], by_id)}</p>
      </section>'''
    localization_html = ""
    if data.get("localization_guide") is not None:
        guide = data["localization_guide"]
        methods = []
        for method in guide["methods"]:
            methods.append(f'''          <article id="method-{escape(method['id'])}" class="localization-method" aria-labelledby="method-heading-{escape(method['id'])}">
            <h3 id="method-heading-{escape(method['id'])}">{escape(method['title'])}</h3>
            <dl>
              <div><dt>Measurements</dt><dd>{escape(method['measurement'])}</dd></div>
              <div><dt>Contribution to localization</dt><dd>{escape(method['contribution'])}</dd></div>
              <div><dt>Limits &amp; assumptions</dt><dd>{escape(method['limitations'])}</dd></div>
            </dl>
            <p class="source-links">Evidence: {source_links(method['sources'], by_id)}</p>
          </article>''')
        evaluation = "\n".join(f"            <li>{escape(item)}</li>" for item in guide["evaluation"])
        localization_html = f'''<section id="localization-guide" class="localization-guide" aria-labelledby="localization-heading">
        <p class="analysis-eyebrow">Technical guide / Robot localization</p>
        <h2 id="localization-heading">{escape(guide['title'])}</h2>
        <p class="localization-guide-intro">{escape(guide['intro'])}</p>
        <div class="localization-methods">
{chr(10).join(methods)}
        </div>
        <details class="localization-evaluation">
          <summary>What to check in localization results</summary>
          <ul>
{evaluation}
          </ul>
          <p class="source-links">Further reading: {source_links(guide['source_ids'], by_id)}</p>
        </details>
      </section>'''
    watchlist = "\n".join(f'''          <div class="watch-source">
            <h3><a href="{escape(source['url'])}">{escape(source['name'])}</a></h3>
            <p>{escape(source['focus'])}</p>
          </div>''' for source in data["watchlist"])
    history = []
    for update in sorted(data["updates"], key=lambda item: item["date"], reverse=True):
        refs = f'<p class="source-links">Sources: {source_links(update["report_ids"], by_id)}</p>' if update["report_ids"] else ""
        history.append(f'''          <article class="history-entry">
            {time_html(update['date'])}
            <div>
              <h3>{escape(update['title'])}</h3>
              <p>{escape(update['summary'])}</p>
              {refs}
            </div>
          </article>''')
    context_count = sum(report["publisher_type"] in CONTEXT_TYPES for report in reports)
    research_count = sum(report["publisher_type"] in RESEARCH_TYPES for report in reports)
    analyst_count = len(reports) - context_count - research_count
    parts = {
        "REVIEW_META": f'<p class="review-meta"><span><strong>Last reviewed:</strong> <time id="review-date" datetime="{data["last_checked"]}">{date_text(data["last_checked"])}</time></span><span>{escape(data["schedule_label"])}</span></p>',
        "LATEST_BRIEF": brief_html,
        "LOCALIZATION_NAV": '<a href="#localization-guide">How radio helps localization</a>' if localization_html else "",
        "LOCALIZATION_GUIDE": localization_html,
        "ROBOTICS_NAV": '<a href="#robotics-focus">Research questions</a>' if robotics_html else "",
        "ROBOTICS_FOCUS": robotics_html,
        "REPORT_TOTAL": f'<p class="report-total"><span>Analyst sources: <strong>{analyst_count}</strong></span><span>Research sources: <strong>{research_count}</strong></span><span>Context sources: <strong>{context_count}</strong></span></p>',
        "COVERAGE_NOTE": f'<p class="coverage-note">{escape(data["coverage_note"])}</p>',
        "SCOPE_OPTIONS": "\n".join(f'<option value="{escape(scope)}">{escape(scope)}</option>' for scope in SCOPES if any(report["scope"] == scope for report in reports)),
        "SOURCE_OPTIONS": "\n".join(f'<option value="{escape(source)}">{escape(source)}</option>' for source in SOURCE_TYPES if any(report["publisher_type"] == source for report in reports)),
        "REPORT_CARDS": "\n".join(map(report_card, reports)),
        "WATCHLIST": watchlist,
        "METHODOLOGY": "<ul>\n" + "\n".join(f"<li>{escape(item)}</li>" for item in data["methodology"]) + "\n</ul>",
        "UPDATE_HISTORY": "\n".join(history),
    }
    output = template
    for name, value in parts.items():
        marker = f"<!-- {name} -->"
        if output.count(marker) != 1:
            raise ValueError(f"Template must contain exactly one {marker}")
        output = output.replace(marker, value)
    noindex = '    <meta name="robots" content="noindex">\n'
    if output.count(noindex) != 1:
        raise ValueError("Template must have exactly one removable noindex meta tag")
    output = output.replace(noindex, "").replace(
        "<!-- Generated content is inserted by scripts/render-industry-analysis.py. -->",
        "<!-- Generated from reports.json by scripts/render-industry-analysis.py. -->",
    )
    return "\n".join(line.rstrip() for line in output.splitlines()) + "\n"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.chmod(temporary, 0o644)
        temporary.replace(path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PAGE / "reports.json")
    parser.add_argument("--template", type=Path, default=PAGE / "template.html")
    parser.add_argument("--output", type=Path, default=PAGE / "index.html")
    parser.add_argument("--check", action="store_true", help="Fail if the generated page is missing or stale")
    args = parser.parse_args()
    try:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        output = render(data, args.template.read_text(encoding="utf-8"))
        if args.check:
            if not args.output.is_file() or args.output.read_text(encoding="utf-8") != output:
                parser.exit(1, "Industry analysis page is stale. Run python3 scripts/render-industry-analysis.py\n")
        else:
            atomic_write(args.output, output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Industry analysis: {exc}\n")
    print(f"Industry analysis: {len(data['reports'])} sources {'verified' if args.check else 'rendered'}")


if __name__ == "__main__":
    main()
