"""Optional, cached reading notes. Metadata and outbound links always come from the indexes."""
from datetime import date
import hashlib
from html.parser import HTMLParser
import http.client
import re

from paper_sources import ARXIV_ID, clean, normalize
from watch_api import DEEP, FAST, TEXT, choice, compact, matched_items, record, rows

SCOPE = ("Direct", "Supporting", "Adjacent")
FIELDS = ("method", "assumptions", "limitations", "relevance")
BRIEF = rows(record(ref=TEXT, priority=choice(*SCOPE), summary=TEXT, method=TEXT, assumptions=TEXT,
                    limitations=TEXT, relevance=TEXT, evidence=TEXT))
FIELD = record(note=TEXT, section=TEXT, evidence=TEXT)
DETAILED = record(**{k: FIELD for k in FIELDS})
CONTEXT = """The research focus is joint pose and environment estimation from multipath delay
and angles, virtual anchors, belief propagation, PMBM, graph optimization and RF Gaussian splatting.
Distinguish these from known-pose field prediction and from visual SLAM over a wireless link.
Describe assumptions about known quantities, clocks, motion priors, radios or validation data
only when stated. State limitations as scope boundaries. Avoid guesses about performance or
datasets. For relevance, propose a concrete comparison with this research focus without claiming
that it was performed. Keep numbers out unless explicitly stated. No author names, citations or
headings in prose. No promotional wording or long quotes. Each note should stand alone."""
ABSTRACT_TASK = CONTEXT + """
Review each abstract independently and use its input ref exactly once. Set priority to Direct for
joint radio localization and mapping, Supporting for related bounds, models or estimation methods,
Adjacent for indirect connections. In summary, explain the contribution in at most 32 words.
Use at most 23 words each for method, assumptions, limitations and relevance. If missing, write
'Not stated in the abstract.' For evidence copy exactly 5 to 12 consecutive words from the
abstract that support the main contribution. Keep each output with its own source."""
FULL_TASK = CONTEXT + """
Use the supplied article sections only. Produce one accurate sentence per field in at most
34 words. Focus on the experiment and the key comparison or caveat omitted from the abstract.
For each field, use one supplied section ID exactly and give a verbatim 5 to 12 word evidence
fragment from that section. For relevance, cite the finding that motivates the comparison.
If a field cannot be supported, use empty strings for note, section and evidence."""


def recent(row):
    return max(row.get("updated", ""), row.get("submitted", ""), row.get("issued", ""))


def evidence_matches(quote, text):
    if not isinstance(quote, str):
        return False
    quote = " ".join(quote.split()).strip('"“”')
    return 4 <= len(quote.split()) <= 18 and quote.casefold() in " ".join(text.split()).casefold()


def review_abstracts(papers, api, today):
    queue = []
    for row in papers:
        abstract = row.get("_abstract")
        if not abstract:
            continue
        digest = hashlib.sha256(abstract.encode()).hexdigest()
        if row.get("review") and row.get("abstract_hash") == digest:
            continue
        if row.get("review") and row.get("version") and not row.get("_from_arxiv"):
            # Never replace an arXiv reading with a lower-priority source after an outage.
            continue
        row["abstract_hash"] = digest
        row.pop("review", None)
        row.pop("deep_review", None)
        queue.append(row)
    queue.sort(key=lambda r: (r.get("revised_at", ""), r["first_seen"], recent(r), r["match"]), reverse=True)
    total = 0
    for start in range(0, min(len(queue), 100), 4):
        if api.stop or api.calls >= 25:
            break
        batch = {str(n): r for n, r in enumerate(queue[start:start + 4])}
        data = [{"ref": key, "title": r["title"], "abstract": r["_abstract"]} for key, r in batch.items()]
        result = api.request("paper_reviews", ABSTRACT_TASK, data, BRIEF, output=2450)
        for row, item in matched_items(result, batch):
            if (item.get("priority") not in SCOPE
                    or not evidence_matches(item.get("evidence"), row["_abstract"])):
                continue
            try:
                notes = {k: compact(item[k], 420) for k in ("summary", *FIELDS)}
            except (ValueError, KeyError, TypeError):
                continue
            row["review"] = {**notes, "priority": item["priority"], "model": FAST, "date": today}
            total += 1
    return total, len(queue)


class Article(HTMLParser):
    """Read prose and section headings from arXiv HTML. Discard scripts, figures and math."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.sections = {}
        self.block = None
        self.skip = 0
        self.buffer = []
        self.title = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "math", "svg", "figure", "nav", "table", "footer", "aside"):
            self.skip += 1
        if self.skip:
            return
        if tag == "section":
            key = dict(attrs).get("id") or ""
            self.stack.append(key)
            if re.fullmatch(r"S\d+(?:\.SS+\d+)*", key):
                self.sections[key] = {"heading": "", "text": []}
        if tag == "h1" or (tag in ("h2", "h3", "h4", "h5", "p") and self.stack and self.stack[-1] in self.sections):
            self.block = tag
            self.buffer = []

    def handle_data(self, data):
        if self.block and not self.skip:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "math", "svg", "figure", "nav", "table", "footer", "aside"):
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "section" and self.stack:
            self.stack.pop()
        if tag == self.block:
            text = clean("".join(self.buffer), 8000)
            if tag == "h1":
                self.title = text
            elif self.stack and self.stack[-1] in self.sections:
                if tag == "p":
                    self.sections[self.stack[-1]]["text"].append(text)
                else:
                    self.sections[self.stack[-1]]["heading"] = text[:165]
            self.block = None

    def extract(self):
        sections = {}
        for key, item in self.sections.items():
            text = " ".join(item["text"])
            if len(text) > 160 and item["heading"] and not re.search(
                    r"references|bibliography|acknowledg|biograph", item["heading"], re.I):
                sections[key] = {"heading": item["heading"], "text": text}
        # Bound long articles, preserving evidence from both the method and experiments.
        keys = list(sections)
        if len(keys) > 32:
            sections = {k: sections[k] for k in keys[:16] + keys[-16:]}
        space = 52000 // max(len(sections), 1)
        for item in sections.values():
            if len(item["text"]) > space:
                item["text"] = item["text"][:space * 2 // 3] + " […] " + item["text"][-space // 3:]
        return sections


def review_article(row, client, api, today):
    arxiv = row["arxiv"]
    if not ARXIV_ID.fullmatch(arxiv) or not (1 <= row["version"] <= 9999):
        return False
    parser = Article()
    path = f"/html/{arxiv}v{row['version']}"
    parser.feed(client.fetch("HTML", path).decode("utf-8", "replace"))
    # HTML titles can include trailing thanks or affiliations.
    if not normalize(parser.title).startswith(normalize(row["title"])):
        return False
    sections = parser.extract()
    if len(sections) < 2:
        return False
    result = api.request("article_review", FULL_TASK, {"title": row["title"], "sections": sections},
                         DETAILED, model=DEEP, output=2800)
    if not result:
        return False
    checked = {}
    for key in FIELDS:
        item = result.get(key)
        if not isinstance(item, dict) or not isinstance(item.get("section"), str):
            continue
        source = sections.get(item["section"])
        if source and evidence_matches(item.get("evidence"), source["text"]):
            try:
                checked[key] = {"note": compact(item.get("note"), 480), "section": item["section"],
                                "heading": source["heading"]}
            except ValueError:
                continue
    if len(checked) < 2 or "method" not in checked:
        return False
    row["deep_review"] = {"fields": checked, "model": DEEP, "version": row["version"], "date": today}
    return True


def review_articles(papers, client, api, today):
    # Three new readings at most, with at most six attempts to find accessible HTML.
    week = date.fromisoformat(today).isocalendar()[:2]
    available = 3 - sum(date.fromisoformat(r["deep_review"]["date"]).isocalendar()[:2] == week
                        for r in papers if r.get("deep_review"))
    if available <= 0:
        return 0
    queue = [r for r in papers if r.get("version") and not r.get("deep_review")
             and r.get("_from_arxiv") and r.get("review", {}).get("priority") in ("Direct", "Supporting")]
    queue.sort(key=lambda r: (r.get("revised_at", ""), r["first_seen"], r["review"]["priority"] == "Direct",
                              recent(r), r["match"]), reverse=True)
    start = api.calls
    completed = 0
    for row in queue[:6]:
        if api.stop or api.calls - start >= available:
            break
        try:
            completed += int(review_article(row, client, api, today))
        except (OSError, ValueError, http.client.HTTPException):
            continue
    return completed
