"""Public employer backoff must not consume an entire refresh."""
from datetime import datetime, timezone, timedelta
from email.utils import format_datetime
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import test_job_crawler as fixtures
from test_job_crawler import crawler


URL = 'https://careers.example.org/jobs'


def unavailable(status=429, delay="5"):
    return HTTPError(URL, status, 'not available', {'Retry-After': delay}, None)


class PacingTest(TestCase):
    def setUp(self):
        self.budget = crawler.RunBudget()
        self.client = crawler.HttpClient(['careers.example.org'], budget=self.budget)

    def test_one_retry_for_read_only_post_obeys_server_and_budget(self):
        with patch.object(self.client, '_send', side_effect=[unavailable(), '{}']) as send, \
                patch.object(crawler.time, 'sleep') as pause:
            self.assertEqual(self.client.post_json(URL, {'searchText': 'SLAM'}), {})
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args_list[0], send.call_args_list[1])
            self.assertEqual(self.budget.remaining, 238)
            self.assertGreater(pause.call_args.args[0], 4.9)

    def test_datetime_retry_after(self):
        future = datetime.now(timezone.utc) + timedelta(seconds=12)
        self.assertTrue(10 < crawler.retry_delay(format_datetime(future, usegmt=True)) <= 12)
        self.assertEqual(crawler.retry_delay("invalid"), 3)
        self.assertGreater(crawler.retry_delay("9"*10000), 20)

    def test_stop_after_two_errors_and_skip_same_host(self):
        other = crawler.HttpClient(['careers.example.org', 'jobs.example.org'], budget=self.budget)
        with patch.object(self.client, '_send', side_effect=[unavailable(), unavailable(503)]), \
                patch.object(crawler.time, 'sleep'):
            with self.assertRaises(HTTPError):
                self.client.get_json(URL)
            with self.assertRaisesRegex(crawler.FetchError, 'paused'):
                other.get_json(URL)
            with patch.object(other, '_send', return_value='{}'):
                self.assertEqual(other.get_json("https://jobs.example.org/"), {})
        self.assertEqual(self.budget.remaining, 237)

    def test_long_delay_or_forbidden_never_retried(self):
        for status in (403, 404, 429):
            with patch.object(self.client, '_send', side_effect=unavailable(status, '3600')) as send, \
                    patch.object(crawler.time, 'sleep'):
                with self.assertRaises(HTTPError):
                    self.client.get_json(URL)
                self.assertEqual(send.call_count, 1)
        self.assertEqual(self.budget.paused, {'careers.example.org'})

    def test_retry_respects_request_and_time_limits(self):
        for max_requests, seconds in [(1, 600), (4, 10)]:
            client = crawler.HttpClient(['careers.example.org'], budget=crawler.RunBudget(seconds=seconds),
                                        max_requests=max_requests)
            with patch.object(client, '_send', side_effect=unavailable(429, '15')) as send:
                with self.assertRaises(HTTPError):
                    client.get_text(URL)
                self.assertEqual(send.call_count, 1)


class WorkdayPaginationTest(TestCase):
    def test_followup_page_with_zero_total_still_has_valid_rows(self):
        source = fixtures.FeedFailureTests.workday_source()
        client = fixtures.WorkdayFixtureClient(True)
        first = client.post_json(source["search_url"])
        second = {"total": 0, "jobPostings": [dict(first["jobPostings"][0], externalPath="/job/US/Intern_R2")]}
        client.post_json = Mock(side_effect=[first, second])
        client.get_json = Mock(wraps=client.get_json)
        result = crawler.fetch_source(source, client)
        self.assertEqual(result.status, "ok")
        self.assertEqual(client.get_json.call_count, 2)
        self.assertFalse(result.complete)  # keyword query, not an inventory

    def test_repeated_page_or_changed_positive_total_remains_partial(self):
        for total in (0, 3):
            source = fixtures.FeedFailureTests.workday_source()
            client = fixtures.WorkdayFixtureClient(True)
            first = client.post_json(source["search_url"])
            client.post_json = Mock(side_effect=[first, dict(first, total=total)])
            result = crawler.fetch_source(source, client)
            self.assertEqual(result.status, "partial")
            self.assertEqual(len(result.records), 1)

    def test_known_paths_migrate_only_from_allowed_hosts(self):
        source = fixtures.FeedFailureTests.workday_source()
        source["allowed_hosts"].append("example.myworkdayjobs.com")
        source["_known_jobs"] = [{"url": "https://example.myworkdayjobs.com/External/job/Old_R2"},
                                 {"url": "https://other.invalid/job/Invalid_R3"}]
        client = fixtures.WorkdayFixtureClient(False)
        client.get_json = Mock(wraps=client.get_json)
        crawler.fetch_source(source, client)
        urls = [x.args[0] for x in client.get_json.call_args_list]
        self.assertIn(source["base_url"] + "/wday/cxs/example/External/job/Old_R2", urls)
        self.assertEqual(len(urls), 2)
