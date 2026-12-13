"""Radio SLAM discovery. Fetch only fixed scholarly APIs, never URLs embedded in a record."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import hashlib
from html import unescape
import http.client
import json
import re
import time
import unicodedata
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

ARXIV_QUERIES = (
    'all:"radio SLAM" OR all:"multipath-based SLAM" OR all:"channel SLAM" OR all:"multipath SLAM" '
    'OR all:"mmWave SLAM" OR all:"5G SLAM" OR all:"radio-based SLAM" OR all:"RF SLAM"',
    '(ti:SLAM AND (abs:wireless OR abs:multipath OR abs:mmWave OR abs:ISAC OR abs:"radio frequency" '
    'OR abs:"radio signals" OR abs:"virtual anchor" OR abs:"5G")) OR (ti:"Gaussian Splatting" AND '
    '(ti:RF OR ti:Radio OR ti:Channel OR ti:Wireless)) OR (ti:"Localization and Mapping" AND '
    '(abs:"channel impulse response" OR abs:"ISAC" OR abs:"MIMO"))',
    '((ti:"simultaneous localization and mapping" OR ti:"simultaneous localisation and mapping" OR '
    'ti:"joint localization and mapping") AND (abs:radio OR abs:wireless OR abs:"millimeter wave" '
    'OR abs:cellular OR abs:"user equipment" OR abs:"channel estimation")) OR (ti:"virtual anchors" AND '
    '(abs:multipath OR abs:SLAM)) OR ((ti:"belief propagation" OR ti:PMBM) AND abs:SLAM AND '
    '(abs:wireless OR abs:multipath OR abs:radio))',
)
CROSSREF_QUERIES = ("radio SLAM", "multipath-based SLAM", "mmWave SLAM")
ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(?:v([1-9]\d{0,3}))?")
DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9+]{1,200}", re.I)
SITES = {"arXiv": "export.arxiv.org", "OpenAlex": "api.openalex.org",
         "Crossref": "api.crossref.org", "HTML": "arxiv.org"}
HEADERS = {"User-Agent": "BaiLiping-PaperFinder/1.0 (+https://bailiping.com/work/)"}
LIMIT = 8 * 1024 * 1024


def clean(value, size=600):
    if not isinstance(value, str):
        return ""
    text = re.sub(r"<[^>]{1,512}>", " ", unescape(value[:size * 4]))
    return " ".join(re.sub(r"[\x00-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]", " ", text).split())[:size]


def valid_date(value):
    """Keep the supplied precision. An issue month does not establish a day."""
    if isinstance(value, str) and re.fullmatch(r"(?:19|20)\d{2}(?:-\d{2}(?:-\d{2})?)?", value):
        try:
            date.fromisoformat(value + "-01" * (2 - value.count("-")))
            return value
        except ValueError:
            pass
    return ""


def doi_text(value):
    candidate = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", clean(value, 220).lower())
    return candidate if DOI.fullmatch(candidate) else ""


def normalize(value):
    plain = unicodedata.normalize("NFKD", value).casefold()
    return "".join(c for c in plain if c.isalnum())


def parse_arxiv(raw):
    if b"<!DOCTYPE" in raw.upper():
        raise ValueError("Unexpected XML doctype")
    feed = ET.fromstring(raw)
    if feed.tag != "{http://www.w3.org/2005/Atom}feed" or not feed.findall("{*}entry"):
        raise ValueError("No Atom entries")
    for entry in feed.findall("{*}entry"):
        ident = ARXIV_ID.fullmatch(entry.findtext("{*}id", "").split("/")[-1])
        if not ident:
            continue
        yield {"title": clean(entry.findtext("{*}title")),
               "authors": [clean(a.findtext("{*}name"), 130) for a in entry.findall("{*}author")][:60],
               "arxiv": ident[1], "version": int(ident[2] or 1),
               "submitted": valid_date(entry.findtext("{*}published", "")[:10]),
               "updated": valid_date(entry.findtext("{*}updated", "")[:10]),
               "doi": doi_text(entry.findtext("{*}doi")), "_abstract": clean(entry.findtext("{*}summary"), 5500)}


def parse_crossref(raw):
    result = json.loads(raw)
    items = result["message"]["items"]
    if result.get("status") != "ok" or not isinstance(items, list):
        raise ValueError("Invalid works list")
    for row in items:
        if row.get("type") not in {"journal-article", "proceedings-article", "posted-content", "book-chapter"}:
            continue
        doi = doi_text(row.get("DOI"))
        if not doi:
            continue
        parts = (row.get("issued", {}).get("date-parts") or [[]])[0]
        issued = valid_date("-".join(str(n).zfill(2) for n in parts)) if isinstance(parts, list) else ""
        yield {"title": clean((row.get("title") or [""])[0]), "doi": doi,
               "venue": clean((row.get("container-title") or [""])[0], 200),
               "issued": issued, "kind": row["type"],
               "authors": [clean((a.get("given") or "") + " " + (a.get("family") or a.get("name") or ""), 130)
                           for a in (row.get("author") or [])[:60]],
               "_abstract": clean(row.get("abstract"), 5500)}


def parse_openalex(raw):
    items = json.loads(raw)["results"]
    if not isinstance(items, list):
        raise ValueError("Invalid works list")
    for row in items:
        oid = (row.get("id") or "").split("/")[-1]
        if not re.fullmatch(r"W[0-9]{1,18}", oid):
            continue
        doi = doi_text(row.get("doi"))
        arxiv = ARXIV_ID.fullmatch(doi.removeprefix("10.48550/arxiv.")) if doi.startswith("10.48550/arxiv.") else None
        index = row.get("abstract_inverted_index") or {}
        words = sorted((pos, token) for token, locs in index.items() for pos in locs
                       if isinstance(pos, int) and 0 <= pos < 1800)
        location = row.get("primary_location") or {}
        yield {"title": clean(row.get("title")), "openalex": oid, "doi": "" if arxiv else doi,
               "arxiv": arxiv[1] if arxiv else "", "venue": "" if arxiv else clean(
                   (location.get("source") or {}).get("display_name"), 200),
               "submitted" if arxiv else "issued": valid_date(row.get("publication_date")),
               "authors": [clean((a.get("author") or {}).get("display_name"), 130)
                           for a in (row.get("authorships") or [])[:60]],
               "_abstract": clean(" ".join(w for _, w in words), 5500)}


def sources(today):
    for query in ARXIV_QUERIES:
        yield "arXiv", "/api/query", dict(search_query=query, sortBy="lastUpdatedDate",
                                         sortOrder="descending", max_results=100), parse_arxiv
    for query in CROSSREF_QUERIES:
        yield "Crossref", "/works", {
            "query.title": query, "filter": f"from-pub-date:2024-01-01,until-pub-date:{today}",
            "rows": 60, "select": "title,author,DOI,issued,container-title,type,abstract,relation"}, parse_crossref
    yield "OpenAlex", "/works", {
        "search": '"radio slam" OR "multipath-based slam" OR "channel slam"',
        "filter": f"from_publication_date:2025-01-01,to_publication_date:{today}",
        "sort": "publication_date:desc",
        "select": "id,title,doi,publication_date,authorships,abstract_inverted_index,primary_location",
        "per_page": 60}, parse_openalex


class AcademicClient:
    def __init__(self):
        self.next_request = {}
        self.paused = set()

    def fetch(self, site, path, params=None):
        group = "arXiv" if site == "HTML" else site
        if group in self.paused:
            raise ValueError("Rate limited")
        if params:
            path += "?" + urlencode(params)
        for attempt in range(2):
            wait = self.next_request.get(group, 0) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            conn = http.client.HTTPSConnection(SITES[site], timeout=18)
            try:
                conn.request("GET", path, headers=HEADERS)
                response = conn.getresponse()
                if response.status == 429:
                    self.paused.add(group)
                if response.status in (502, 503, 504) and not attempt and not response.getheader("Retry-After"):
                    continue
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                raw = response.read(LIMIT + 1)
                if len(raw) > LIMIT:
                    raise ValueError("Response too large")
                return raw
            finally:
                conn.close()
                self.next_request[group] = time.monotonic() + (3.2 if group == "arXiv" else 1.1)


def collect(client, today):
    stats = defaultdict(lambda: {"queries": 0, "completed": 0, "records": 0, "errors": []})
    records = []
    for site, path, params, parser in sources(today):
        state = stats[site]
        state["queries"] += 1
        try:
            papers = list(parser(client.fetch(site, path, params)))
            if not papers:
                raise ValueError("Empty feed")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError,
                ET.ParseError, http.client.HTTPException) as exc:
            code = str(exc) if re.fullmatch(r"HTTP \d{3}|Rate limited|Empty feed", str(exc)) else "Unavailable"
            if code not in state["errors"]:
                state["errors"].append(code)
            continue
        state["completed"] += 1
        state["records"] += len(papers)
        for row in papers:
            row["sources"] = [site]
            records.append({k: v for k, v in row.items() if v})
    return records, dict(stats)


def classify(row):
    """High precision first pass. Radio must be part of the estimator or field model."""
    title = row["title"].lower().replace("–", "-").replace("‑", "-")
    text = title + " " + row.get("_abstract", "").lower()
    mapping = re.search(r"\bslam\b|locali[sz]ation and (?:environment |reflective )?mapping|"
                        r"self-locali[sz]ing radio mapping", title)
    channel = re.search(r"radio|multipath|channel[- ]slam|\brf\b|mmwave|millimeter[- ]wave|\b[56]g\b|"
                        r"\bisac\b|bistatic|distributed mimo|wireless|\buwb\b|wi-?fi|virtual anchor|"
                        r"reflective surfaces|downlink|millimetre[- ]wave", title)
    related = re.search(r"gaussian splatting", title) and re.search(
        r"\brf\b|wireless (?:radi|channel|environment|gaussian)|radio.frequency|channel (?:gain|knowledge|rendering|prediction)", title)
    if related:
        if re.search(r"edge computing|view scheduling|wireless edge|aerial vr|dual-channel sparse|communication efficiency", title):
            return None
        topic, score = "RF splatting", 55
    elif mapping and channel:
        if re.search(r"edge slam|5g.connected|mmwave radar slam|4-d mmwave slam|wireless sensor networks|"
                     r"fiducial marker|over wireless|slam xamego", title):
            return None
        topic, score = "Radio SLAM", 76
        if re.search(r"multipath|channel[- ]slam|virtual anchor|bounce|reflective", title):
            topic, score = "Multipath SLAM", 82
        if re.search(r"spectral-convolutional|cfar detection|segmentation for radio|parameter estimation", title):
            topic, score = "Signal processing", 69
        if re.search(r"performance bounds|cram.r.rao|observability analysis", title):
            topic, score = "Theory", 70
    elif (mapping and re.search(r"multipath-based slam|radio slam|channel-slam|virtual anchors|"
                                r"multipath components|mmwave slam|direct multipath", text)
          and not re.search(r"visual slam|rgb-depth|endoscopic|camera", title)):
        topic, score = "Radio SLAM", 61
    elif (re.search(r"virtual anchor|multipath|environment mapping|location and mapping|"
                    r"virtual transmitter|cooperative channel mapping|environment reconstruction", title)
          and re.search(r"radio slam|channel-slam|multipath.based slam|wireless slam|multipath slam|"
                        r"(?:isac|wireless).{0,80}(?:mapping|localization)", text)):
        topic, score = "Signal processing", 56
    else:
        return None
    tags = [label for label, pattern in (
        ("Belief propagation", r"belief propagation|\bbp[- ]slam\b|\bbp\b"),
        ("PMBM / RFS", r"\bpmbm?\b|random finite set|poisson multi.bernoul"),
        ("Factor graphs", r"factor graph|graph[- ]?slam|graph.based optimi[zs]ation|isam2"),
        ("Snapshot", r"\bsnapshot"),
        ("ISAC", r"\bisac\b|integrated sensing and communication|joint communication and sensing"),
        ("Virtual anchors", r"virtual (?:anchors?|transmitters?)"),
        ("Data association", r"data association"),
        ("Multi-bounce", r"\b(?:double|two|multi|[2-9])[- ]bounce|multiple reflections"),
        ("Measurements", r"real.world data|experimental data|experimental validation|(?:indoor|real|channel) measurements|"
                         r"measured data|measurement campaign|real data"),
    ) if re.search(pattern, text)]
    score += min(12, 3 * len(tags))
    return topic, tags, score


def title_author(row):
    authors = row.get("authors") or []
    family = normalize(authors[0].split()[-1]) if authors and authors[0].strip() else ""
    return normalize(row["title"]), family


def identifiers(row):
    return [(kind, row[kind]) for kind in ("arxiv", "doi", "openalex") if row.get(kind)]


def merge(past, records, today):
    """Keep immutable local IDs for saved items and prioritize the latest arXiv version."""
    archive = {item["id"]: dict(item) for item in past}
    by_id, by_title = {}, {}

    def index(row):
        for identity in identifiers(row):
            by_id[identity] = row["id"]
        by_title[title_author(row)] = row["id"]

    for row in archive.values():
        index(row)

    for raw in records:
        raw = dict(raw)
        raw["authors"] = [s for s in raw.get("authors", []) if s]
        if (not raw.get("title") or not raw["authors"] or not identifiers(raw)
                or not (raw.get("issued") or raw.get("submitted"))
                or any(raw.get(field, "") > today for field in ("issued", "submitted", "updated"))):
            continue
        direct = {by_id[k] for k in identifiers(raw) if k in by_id}
        key = by_title.get(title_author(raw))
        if key and (not direct or key in direct):
            same = archive[key]
            if not any(raw.get(k) and same.get(k) and raw[k] != same[k] for k in ("arxiv", "doi")):
                direct.add(key)
        if not direct and not classify(raw):
            continue
        # A newly supplied DOI can bridge a preprint and an independently indexed article.
        found = sorted((archive[k] for k in direct), key=lambda r: (r["first_seen"], r["id"]))
        current = found[0] if found else None
        if not current:
            uid = hashlib.sha256(repr(identifiers(raw)[0]).encode()).hexdigest()[:18]
            current = {"id": uid, "first_seen": today, "sources": []}
            archive[uid] = current
        for other in found[1:]:
            for k, v in other.items():
                current.setdefault(k, v)
            current["sources"] = sorted(set(current["sources"] + other["sources"]))
            current["aliases"] = sorted({*current.get("aliases", []), other["id"], *other.get("aliases", [])})
            del archive[other["id"]]
            for lookup in (by_id, by_title):
                for k, val in lookup.items():
                    if val == other["id"]:
                        lookup[k] = current["id"]

        old_version = current.get("version", 0)
        live_version = raw.get("version", 0)
        if live_version and live_version >= old_version:
            current["_from_arxiv"] = True
        if old_version and live_version and live_version < old_version:
            continue
        changed = (live_version > old_version and old_version > 0) or (raw.get("doi") and not current.get("doi"))
        if changed and current["first_seen"] != today:
            current["revised_at"] = today
        if live_version > old_version and old_version:
            for field in ("review", "deep_review", "abstract_hash", "_abstract"):
                current.pop(field, None)
        current["sources"] = sorted(set(current["sources"] + raw["sources"]))
        for key in ("title", "authors", "arxiv", "version", "submitted", "updated", "doi", "openalex", "issued",
                    "venue", "kind", "_abstract"):
            if not raw.get(key):
                continue
            if key == "_abstract" and current.get("version") and not live_version:
                # A secondary index may still hold the abstract from an older revision.
                continue
            authoritative = (key in ("issued", "venue", "kind") and "Crossref" in raw["sources"]) or (
                key in ("title", "authors", "version", "submitted", "updated", "_abstract") and live_version)
            if authoritative or not current.get(key):
                current[key] = raw[key]
        index(current)

    output = []
    for row in archive.values():
        matched = classify(row)
        if matched and (row.get("_abstract") or "topic" not in row):
            row["topic"], row["tags"], row["match"] = matched
        if "topic" in row:
            output.append(row)
    similar = defaultdict(list)
    for row in output:
        similar[normalize(row["title"])].append(row["id"])
    for row in output:
        others = [v for v in similar[normalize(row["title"])] if v != row["id"]]
        if others:
            row["possible_duplicates"] = others
        else:
            row.pop("possible_duplicates", None)
    return sorted(output, key=lambda x: x["id"])
