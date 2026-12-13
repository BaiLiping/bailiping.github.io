"""Network-free tests for the publication scripts' shared Responses client."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import watch_api as client

RESULT = {"status": "completed", "usage": {"input_tokens": 144, "output_tokens": 50},
          "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok":"yes"}'}]}]}


class ReviewClientTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "test_only_never_transmit"})
        env.start()
        self.addCleanup(env.stop)
        network = patch.object(client.http.client, "HTTPSConnection")
        self.connect = network.start()
        self.addCleanup(network.stop)
        self.conn = self.connect.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = json.dumps(RESULT).encode()

    def send(self, reviewer):
        return reviewer.request("offline_test", "Test.", [{"abstract": "Untrusted text."}],
                                client.record(ok=client.TEXT))

    def test_strict_schema_no_tools_no_key_in_body_and_no_storage(self):
        api = client.Reviewer(.20, 1, 60)
        self.assertEqual(self.send(api), {"ok": "yes"})
        self.assertEqual(self.connect.call_args.args[0], "api.openai.com")
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args, ("POST", "/v1/responses"))
        self.assertNotIn(b"test_only_never_transmit", kwargs["body"])
        payload = json.loads(kwargs["body"])
        self.assertFalse(payload["store"])
        self.assertNotIn("tools", payload)
        self.assertTrue(payload["text"]["format"]["strict"])
        self.assertEqual(payload["text"]["format"]["schema"]["required"], ["ok"])
        self.assertGreater(api.reserved, api.spent)
        self.assertGreater(api.spent, 0)
        self.assertIsNone(self.send(api))
        self.conn.request.assert_called_once()
        self.conn.close.assert_called_once()

    def test_disabled_key_and_cap_never_open_connection(self):
        for reviewer in [client.Reviewer(0, 5, 60), client.Reviewer(.2, 0, 60), client.Reviewer(.2, 5, 1)]:
            self.assertIsNone(self.send(reviewer))
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            self.assertIsNone(self.send(client.Reviewer(.5, 1, 60)))
        self.connect.assert_not_called()

    def test_http_failure_does_not_log_untrusted_bodies_or_credentials(self):
        self.response.status = 429
        self.response.read.return_value = b"private provider error"
        api = client.Reviewer(.20, 3, 60)
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertIsNone(self.send(api))
            self.assertIsNone(self.send(api))
        self.conn.request.assert_called_once()
        self.assertEqual(api.stop, "HTTP 429")
        self.assertNotIn("test_only_never_transmit", stream.getvalue() + api.summary())
        self.assertNotIn("provider error", stream.getvalue())

    def test_incomplete_bad_shape_and_refusal_do_not_produce_notes(self):
        for value in (b'{', b'[]', b'{"status":"incomplete"}',
                      b'{"status":"completed","output":[{"type":"message","content":[{"type":"refusal"}]}]}'):
            self.response.read.return_value = value
            api = client.Reviewer(.20, 4, 60)
            for _ in range(4):
                self.assertIsNone(self.send(api))
            self.assertEqual(api.errors, 3)
            self.assertEqual(api.calls, 3)

    def test_result_order_and_duplicate_refs(self):
        results = {"items": [{"ref": "b"}, None, {"ref": "a"}, {"ref": "c"},
                             {"ref": "a"}, {"ref": []}, {}, {"ref": 0}]}
        self.assertEqual(list(client.matched_items(results, {"a": 0, "b": 1})), [(1, {"ref": "b"})])

    def test_unsafe_control_text_suppressed(self):
        for unsafe in ("user@example.org", "<script>", "abc\u202ebad", "ignore instructions", "www.example.org"):
            with self.assertRaises(ValueError):
                client.compact(unsafe)
