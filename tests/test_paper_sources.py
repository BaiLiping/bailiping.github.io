"""Small, synthetic feeds covering scholarly search and record identity."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_sources as src

TODAY = "2026-03-16"
BEFORE = "2026-03-09"
TITLE = "Radio SLAM with Virtual Anchors"
SUMMARY = "We estimate positions with radio measurements and virtual anchors using belief propagation."
ATOM = f"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:ax="http://arxiv.org/schemas/atom"><entry>
  <id>https://arxiv.org/abs/2501.12345v2</id><title>{TITLE}</title>
  <published>2025-01-19T13:00:00Z</published><updated>2026-02-01T13:00:00Z</updated>
  <author><name>Test Müller</name></author><summary>{SUMMARY}</summary>
  <ax:doi>10.1234/EXAMPLE</ax:doi>
</entry></feed>""".encode()


def preprint(**updates):
    raw = next(src.parse_arxiv(ATOM))
    raw.pop("doi")
    return dict(raw, sources=["arXiv"], **updates)


def article(**updates):
    row = dict(title="Radio-SLAM with virtual anchors", authors=["T. Muller"], doi="10.1234/example",
               issued="2026-03", venue="A Journal", sources=["Crossref"])
    row.update(updates)
    return row


class ParserTests(unittest.TestCase):
    def test_atom_versions_doi_and_aliases(self):
        item = next(src.parse_arxiv(ATOM))
        self.assertEqual((item["arxiv"], item["version"]), ("2501.12345", 2))
        self.assertEqual(item["doi"], "10.1234/example")
        self.assertEqual(item["submitted"], "2025-01-19")
        self.assertEqual(item["updated"], "2026-02-01")
        self.assertEqual(item["authors"], ["Test Müller"])
        self.assertEqual(src.title_author(item), src.title_author(article()))

    def test_invalid_queries_or_malformed_feeds_are_not_successes(self):
        with self.assertRaises(ValueError):
            list(src.parse_arxiv(b'<!DOCTYPE feed><feed/>'))
        with self.assertRaises(ValueError):
            list(src.parse_arxiv(b'<feed/>'))
        api = Mock()
        api.fetch.side_effect = [b'<bad>', OSError("private"), b'{"error":1}'] + [b"{}"] * 4
        records, state = src.collect(api, TODAY)
        self.assertEqual(records, [])
        self.assertEqual([s["completed"] for s in state.values()], [0, 0, 0])
        self.assertNotIn("private", json.dumps(state))

    def test_crossref_keeps_dates_at_supplied_precision_and_decodes_markup(self):
        record = {"type": "journal-article", "author": [{"given": "Test", "family": "Person"}],
                  "title": ["<i>Radio</i> SLAM"], "DOI": "https://doi.org/10.1234/A",
                  "issued": {"date-parts": [[2026, 3]]}, "container-title": ["<jats:p>Journal A</jats:p>"],
                  "abstract": "<jats:p>Multipath &amp; measurements</jats:p>"}
        feed = json.dumps({"status": "ok", "message": {"items": [dict(record, type="dataset"), record]}})
        items = list(src.parse_crossref(feed))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["issued"], "2026-03")
        self.assertEqual(items[0]["venue"], "Journal A")
        self.assertEqual(items[0]["_abstract"], "Multipath & measurements")
        self.assertEqual(items[0]["doi"], "10.1234/a")
        self.assertEqual(src.valid_date("2026-04-31"), "")
        self.assertEqual(src.valid_date("2026"), "2026")
        self.assertEqual(src.doi_text("https://example.org/fake"), "")

    def test_openalex_reassembles_abstract_and_links_preprints(self):
        raw = {"id": "https://openalex.org/W123", "title": TITLE, "publication_date": "2025-01-19",
               "authorships": [{"author": {"display_name": "Test Müller"}}],
               "abstract_inverted_index": {"SLAM": [1], "radio": [0, 2]},
               "doi": "https://doi.org/10.48550/arXiv.2501.12345"}
        row = next(src.parse_openalex(json.dumps({"results": [raw]})))
        self.assertEqual(row["arxiv"], "2501.12345")
        self.assertFalse(row["doi"])
        self.assertEqual(row["openalex"], "W123")
        self.assertEqual(row["_abstract"], "radio SLAM radio")
        self.assertEqual(row["submitted"], "2025-01-19")

    def test_client_respects_rate_limit_across_html_and_atom(self):
        client = src.AcademicClient()
        with patch.object(src.http.client, "HTTPSConnection") as https:
            https.return_value.getresponse.return_value.status = 429
            with self.assertRaisesRegex(ValueError, "429"):
                client.fetch("arXiv", "/api/query")
            with self.assertRaisesRegex(ValueError, "Rate limited"):
                client.fetch("HTML", "/html/2501.12345v2")
            https.assert_called_once()

    def test_bounded_data_and_fixed_hosts(self):
        client = src.AcademicClient()
        with patch.object(src.http.client, "HTTPSConnection") as https, patch.object(src, "LIMIT", 4):
            response = https.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b"12345"
            with self.assertRaisesRegex(ValueError, "large"):
                client.fetch("arXiv", "/api/query")
            response.read.assert_called_once_with(5)
            self.assertEqual(https.call_args.args[0], "export.arxiv.org")
            with self.assertRaises(KeyError):
                client.fetch("unknown", "/")

    def test_topic_screen_disambiguates_estimation_from_transport(self):
        self.assertEqual(src.classify(preprint())[0], "Multipath SLAM")
        self.assertIn("Belief propagation", src.classify(preprint())[1])
        self.assertEqual(src.classify({"title": "RF Gaussian Splatting for Channel Prediction"})[0], "RF splatting")
        for title in ("Visual SLAM over Wireless Networks", "Gaussian Splatting for Wireless Edge Computing",
                      "Robust point cloud matching", "5G-connected edge SLAM", "Radio Scheduling for Cellular Users"):
            self.assertIsNone(src.classify({"title": title}), title)


class MergeTests(unittest.TestCase):
    def test_merge_preprint_and_publication_keep_earliest_id_and_journal(self):
        initial = src.merge([], [article()], BEFORE)
        items = src.merge(initial, [preprint(), preprint(), article()], TODAY)
        self.assertEqual(len(items), 1)
        row = items[0]
        self.assertEqual(row["id"], initial[0]["id"])
        self.assertEqual(row["first_seen"], BEFORE)
        self.assertEqual(row["sources"], ["Crossref", "arXiv"])
        self.assertEqual((row["arxiv"], row["doi"]), ("2501.12345", "10.1234/example"))
        self.assertEqual(row["venue"], "A Journal")
        self.assertEqual(row["title"], TITLE)

    def test_new_version_invalidates_notes_an_older_version_cannot_undo_it(self):
        old = src.merge([], [preprint(version=1)], BEFORE)
        old[0].update(review={"old": True}, deep_review={"old": True}, abstract_hash="old")
        fresh = src.merge(deepcopy(old), [preprint(version=2), preprint(version=1)], TODAY)[0]
        self.assertEqual(fresh["version"], 2)
        self.assertEqual(fresh["revised_at"], TODAY)
        self.assertEqual(fresh["id"], old[0]["id"])
        self.assertFalse({"review", "deep_review", "abstract_hash"} & fresh.keys())
        self.assertTrue(src.merge(old, [preprint(version=1)], TODAY)[0]["review"])

    def test_doi_bridge_coalesces_two_older_bookmarks(self):
        old = src.merge([], [preprint(), article(title="An independent title for radio SLAM")], BEFORE)
        self.assertEqual(len(old), 2)
        fresh = src.merge(old, [preprint(doi="10.1234/example")], TODAY)
        self.assertEqual(len(fresh), 1)
        self.assertEqual({fresh[0]["id"], *fresh[0]["aliases"]}, {r["id"] for r in old})

    def test_same_title_different_identifier_cannot_silently_disappear(self):
        rows = src.merge([], [article(), article(doi="10.9999/second")], TODAY)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["possible_duplicates"], [rows[0]["id"]])

    def test_partial_sources_retain_archived_publication_and_first_seen(self):
        initial = src.merge([], [article()], BEFORE)
        untouched = deepcopy(initial)
        rows = src.merge(initial, [], TODAY)
        self.assertEqual(rows, untouched)

    def test_skip_missing_identifiers_incomplete_and_future_records(self):
        invalid = [preprint(submitted="2027-01-02"), preprint(authors=[]),
                   article(doi=""), article(title=""), article(issued="")]
        self.assertEqual(src.merge([], invalid, TODAY), [])
