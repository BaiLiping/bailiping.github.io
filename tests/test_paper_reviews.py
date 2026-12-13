"""Offline publication tests for review provenance, fallbacks and static markup."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import date
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_paper_sources import ATOM, TITLE, SUMMARY, BEFORE, TODAY, article, preprint, src

import render_papers as html
import review_papers as review
import update_papers as update

STAMP = TODAY + "T08:17:00Z"
QUOTE = "estimate positions with radio measurements"
BRIEF = dict(ref="0", priority="Direct", summary="A radio SLAM method.", method="Belief propagation.",
             assumptions="Not stated in the abstract.", limitations="Not stated in the abstract.",
             relevance="Compare virtual anchor estimation.", evidence=QUOTE)
PARAGRAPHS = (SUMMARY + " ") * 4
HTML = f'''<html><h1>{TITLE}<span>Thanks to the reviewers</span></h1>
<section id="S1"><h2>I Method</h2><p>{PARAGRAPHS}<math>x+y</math></p>
<script>bad()</script><figure><p>Caption</p></figure></section>
<section id="S2"><h2>II Results</h2><p>{PARAGRAPHS}</p></section>
<section id="S3"><h2>III References</h2><p>{PARAGRAPHS}</p></section></html>'''.encode()


class Service:
    def __init__(self, *, stop="", brief=BRIEF, fields=None):
        self.calls = self.errors = 0
        self.stop, self.brief, self.fields = stop, brief, fields

    def request(self, name, task, data, schema, **options):
        self.calls += 1
        if name == "article_review":
            return self.fields or {k: {"note": "The method uses radio measurements.", "section": "S1",
                                       "evidence": QUOTE} for k in review.FIELDS}
        return {"items": [dict(self.brief, ref=row["ref"]) for row in data]}

    def summary(self):
        return "test"


def archive(api=None, *, html_available=True):
    client = Mock()
    def fetch(site, path, *args):
        if site == "arXiv":
            return ATOM
        if site == "HTML" and html_available:
            return HTML
        raise ValueError("HTTP 429")
    client.fetch.side_effect = fetch
    with redirect_stdout(io.StringIO()):
        return update.refresh({}, client, api or Service(), STAMP)


class ReviewTests(unittest.TestCase):
    def test_hash_reuses_notes_and_rejects_spurious_replacements(self):
        papers = src.merge([], [preprint()], BEFORE)
        api = Service()
        self.assertEqual(review.review_abstracts(papers, api, TODAY), (1, 1))
        self.assertEqual(review.review_abstracts(papers, api, TODAY), (0, 0))
        self.assertEqual(api.calls, 1)
        row = papers[0]
        row.pop("_from_arxiv")
        row["_abstract"] = "Out of date secondary metadata."
        self.assertEqual(review.review_abstracts(papers, api, TODAY), (0, 0))
        row["_from_arxiv"] = True
        row["deep_review"] = {"version": 2}
        api.stop = "no key"
        self.assertEqual(review.review_abstracts(papers, api, TODAY), (0, 1))
        self.assertNotIn("review", row)
        self.assertNotIn("deep_review", row)

    def test_wrong_quotation_and_unsafe_output_are_never_published(self):
        for result in (dict(BRIEF, evidence="We have no data to support this claim."),
                       dict(BRIEF, summary="https://invalid.example"), dict(BRIEF, priority="Unknown"),
                       dict(BRIEF, method="<script>injected</script>")):
            papers = src.merge([], [preprint()], TODAY)
            self.assertEqual(review.review_abstracts(papers, Service(brief=result), TODAY), (0, 1))
            self.assertNotIn("review", papers[0])

    def test_extract_real_sections_only(self):
        parser = review.Article()
        parser.feed(HTML.decode())
        blocks = parser.extract()
        self.assertEqual(list(blocks), ["S1", "S2"])
        self.assertIn(SUMMARY, blocks["S1"]["text"])
        for unwanted in ("x+y", "bad()", "Caption"):
            self.assertNotIn(unwanted, blocks["S1"]["text"])

    def test_article_requires_matching_title_and_section_evidence(self):
        row = preprint()
        client = Mock()
        client.fetch.return_value = HTML.replace(TITLE.encode(), b'New title')
        api = Service()
        self.assertFalse(review.review_article(row, client, api, TODAY))
        self.assertEqual(api.calls, 0)
        client.fetch.return_value = HTML
        good = {"note": "Radio measurements.", "section": "S1", "evidence": QUOTE}
        api.fields = {"method": good, "limitations": dict(good, section="S9999"),
                      "assumptions": dict(good, evidence="Some invented unsupported text here")}
        self.assertFalse(review.review_article(row, client, api, TODAY))
        api.fields["relevance"] = good
        self.assertTrue(review.review_article(row, client, api, TODAY))
        self.assertEqual(set(row["deep_review"]["fields"]), {"method", "relevance"})
        client.fetch.assert_called_with("HTML", "/html/2501.12345v2")

    def test_weekly_deep_limit_survives_reruns(self):
        records = [preprint(arxiv=f"2501.{i:05d}", title=f"Radio SLAM experiment {i}") for i in range(7)]
        papers = src.merge([], records, TODAY)
        api = Service()
        review.review_abstracts(papers, api, TODAY)
        def html_for(site, path):
            idx = int(path.split(".")[-1].split("v")[0])
            return HTML.replace(TITLE.encode(), records[idx]["title"].encode())
        client = Mock()
        client.fetch.side_effect = html_for
        self.assertEqual(review.review_articles(papers, client, api, TODAY), 3)
        self.assertEqual(review.review_articles(papers, client, api, "2026-03-19"), 0)
        self.assertEqual(review.review_articles(papers, client, api, "2026-03-23"), 3)
        self.assertEqual(client.fetch.call_count, 6)

    def test_missing_key_missing_html_and_service_failure_preserve_metadata(self):
        service = Service(stop="no key")
        data = archive(service)
        self.assertEqual(service.calls, 0)
        self.assertEqual(html.review_level(data["papers"][0]), "metadata")
        self.assertEqual(html.review_level(archive(html_available=False)["papers"][0]), "abstract")
        self.assertEqual(html.review_level(archive()["papers"][0]), "full")
        self.assertEqual(data["sources"]["OpenAlex"]["completed"], 0)
        self.assertEqual(data["sources"]["arXiv"]["completed"], 3)
        self.assertNotIn(SUMMARY, json.dumps(data))

    def test_partial_outage_restores_source_date_and_keeps_old_papers(self):
        before = archive()
        before["sources"]["Crossref"]["last_success"] = STAMP
        client = Mock()
        client.fetch.side_effect = [OSError()] * 3 + [ValueError("HTTP 429")] * 3 + [
            json.dumps({"results": [{"id": "https://openalex.org/W123", "title": "Multipath SLAM",
                                      "publication_date": TODAY, "authorships": [{"author": {"display_name": "A B"}}]}]})]
        with redirect_stdout(io.StringIO()):
            data = update.refresh(before, client, Service(), "2026-03-17T08:17:00Z")
        self.assertEqual(len(data["papers"]), 2)
        self.assertIn(before["papers"][0], data["papers"])
        new = next(r for r in data["papers"] if r.get("openalex"))
        self.assertEqual(new["added_on"], "2026-03-17")
        self.assertEqual(data["sources"]["Crossref"]["last_success"], STAMP)

    def test_all_searches_fail_with_no_file_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.json"
            original = json.dumps(archive())
            path.write_text(original)
            with patch.object(update, "AcademicClient") as factory, patch.object(
                    sys, "argv", ["update_papers.py", "--output", str(path), "--metadata-only"]), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                factory.return_value.fetch.side_effect = TimeoutError()
                self.assertEqual(update.main(), 1)
            self.assertEqual(path.read_text(), original)


class RenderTests(unittest.TestCase):
    def test_no_javascript_escaped_metadata_no_untrusted_destinations(self):
        data = archive()
        paper = data["papers"][0]
        paper["title"] = 'Radio SLAM <script>bad()</script> "unsafe" & data'
        paper["authors"] = ["<img src=x onerror=bad>"]
        markup = html.render(data, (html.PAGE / "template.html").read_text())
        self.assertIn("&lt;script&gt;", markup)
        self.assertNotIn("<script>bad()", markup)
        self.assertNotIn("<img src=x", markup)
        self.assertNotIn('content="noindex"', markup)
        self.assertIn('href="https://arxiv.org/html/2501.12345v2#S1"', markup)
        self.assertIn("Sources · partial", markup)
        self.assertIn("AI review of selected full-text sections", markup)
        self.assertNotIn(SUMMARY, markup)
        self.assertNotIn("<!-- PAPERS -->", markup)
        self.assertIn("<dl id=", markup)

    def test_reject_stale_deep_notes_raw_fields_and_malicious_ids(self):
        state = archive()
        for change in (dict(arxiv="../foo"), dict(version=3), dict(doi='javascript:void(0)'),
                       dict(openalex='W1"><script>'), dict(_abstract="not publishable"),
                       dict(abstract="not publishable"), dict(id='"><script>')):
            data = deepcopy(state)
            data["papers"][0].update(change)
            with self.assertRaises(ValueError):
                html.validate(data)
        state["papers"][0]["deep_review"]["fields"]["method"]["section"] = 'S1" onclick="bad'
        with self.assertRaises(ValueError):
            html.validate(state)

    def test_date_precision_weekly_labels_and_ranking(self):
        self.assertEqual(html.date_label("2026-02"), "Feb 2026")
        self.assertEqual(html.date_label("2026"), "2026")
        now = date.fromisoformat(TODAY)
        self.assertEqual(html.change_label({"added_on": BEFORE}, now), "")
        self.assertEqual(html.change_label({"added_on": "2026-03-10"}, now), "New")
        self.assertEqual(html.change_label({"revised_at": TODAY}, now), "Revised")
        self.assertGreater(html.ranking({"match": 70, "updated": TODAY}, now),
                           html.ranking({"match": 70, "updated": "2022-01-15"}, now))

    def test_bibtex_uses_published_year_and_strips_control_sequences(self):
        citation = html.bibtex(dict(article(), id="123", submitted="2025-01-19", kind="journal-article",
                                    title=r"Radio SLAM {Title} \input{data} & more"))
        self.assertIn("@article", citation)
        self.assertIn("year = {2026}", citation)
        self.assertIn("journal = {A Journal}", citation)
        self.assertNotIn(r"\input", citation)
        self.assertIn(r"\&", citation)
