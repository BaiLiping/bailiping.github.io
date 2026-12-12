import unittest

from test_job_crawler import crawler


class ManualClosureTests(unittest.TestCase):
    def test_deadline_closes_reference_from_the_next_stockholm_day(self):
        seed = {"deadline": "2026-12-09"}
        # 22:30 UTC on 9 Dec is already 10 Dec in Stockholm.
        self.assertEqual(crawler.manual_closure(seed, "2026-12-09T12:00:00Z"), "")
        self.assertIn("2026-12-09", crawler.manual_closure(seed, "2026-12-09T23:30:00Z"))

    def test_reviewed_closure_wins_and_bad_values_are_ignored(self):
        self.assertEqual(crawler.manual_closure({"closed_reason": "Posting says closed."}, "2026-01-01T00:00:00Z"),
                         "Posting says closed.")
        self.assertEqual(crawler.manual_closure({"deadline": "next week"}, "2027-01-01T00:00:00Z"), "")
        self.assertEqual(crawler.manual_closure(None, "2027-01-01T00:00:00Z"), "")

    def test_merge_marks_expired_saved_reference_closed(self):
        url = "https://jobs.example.edu/postdoc-1"
        config = {"sources": [], "manual_jobs": [{
            "id": "example-postdoc", "company": "Example University", "title": "Postdoc in ISAC",
            "url": url, "location": "Lund, Sweden", "region": "Europe", "employment_type": "Postdoc",
            "category": "wireless-isac", "deadline": "2026-11-15"}]}
        merged = crawler.merge_results({"jobs": []}, [], config, "2026-12-12T09:00:00Z")
        job = next(j for j in merged["jobs"] if j["source_id"] == "manual")
        self.assertEqual(job["status"], "closed")
        self.assertIn("deadline", job["summary"])


if __name__ == "__main__":
    unittest.main()
