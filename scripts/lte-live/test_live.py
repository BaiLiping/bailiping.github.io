"""Offline checks for the receive pipeline. No USB access required."""
import http.client
import json
import threading
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from bridge import ADDRESS, PORT, ORIGIN, ROUTE, Handler, Feed, ThreadingHTTPServer, capture
from estimator import estimate, reference, unpack, SAMPLES


class FakeLink:
    def __init__(self, data, crc):
        self.payload = data
        self.crc = crc

    def write(self, data):
        if data != b'CAP20 16380 2\n':
            raise AssertionError('Unexpected receiver command')

    def read_until(self, sep, limit):
        return f'DATA {SAMPLES} {self.crc:08x} 1000\n'.encode()

    def read(self, size):
        return self.payload[:size]


class Estimates(unittest.TestCase):
    def test_signed_components_and_crc(self):
        block = sum((x & 1023) << (10*i) for i, x in enumerate([-512, 511, 12, -55]))
        raw = block.to_bytes(5, 'little') * (SAMPLES//2)
        good = zlib.crc32(raw)
        frames = unpack(capture(FakeLink(raw, good)))
        np.testing.assert_array_equal(frames[:2], [-512-511j, 12+55j])
        with self.assertRaises(ValueError):
            capture(FakeLink(raw, good ^ 1))
        with self.assertRaises(ValueError):
            capture(FakeLink(raw[:-5], good))

    def test_noise_and_flat_data_are_not_estimates(self):
        rng = np.random.default_rng(42)
        for payload in [bytes(SAMPLES*5//2), rng.bytes(SAMPLES*5//2)]:
            self.assertIsNone(estimate(payload, 2655, 120))
            self.assertIsNone(estimate(payload, 2667.4, 501))

    def test_reference_comb_and_ports(self):
        for n, ports in [(50, 2), (75, 4)]:
            symbols, ids, loc, seq = reference(120, n, ports)
            self.assertEqual(len(symbols), 80 if ports == 2 else 120)
            self.assertEqual(set(ids), set(range(ports)))
            self.assertEqual(loc.shape[1], 2*n)
            self.assertTrue(np.all(np.diff(loc, axis=1) == 6))
            self.assertTrue(np.allclose(abs(seq), 1.0))
            self.assertTrue(np.all((loc[::2, 0] - loc[1::2, 0]) % 6 == 3))

    def test_snapshot_replacement_expiry_and_restart(self):
        data = Feed()
        row = dict(mhz=2655, subframe=3, symbols={})
        with patch('bridge.time.monotonic', return_value=100):
            data.add(64, dict(row, subframe=0))
            data.add(94, row)
            data.add(99, row)
            data.add(99.5, None)
            v = data.snapshot(0, 0)
            self.assertEqual((v['accepted'], v['count']), (3, 4))
            self.assertEqual([r['burst'] for r in v['slices']], [3])
            self.assertEqual(data.snapshot(data.session, 3)['slices'], [])
            self.assertEqual(data.snapshot(0, 3)['slices'], v['slices'])
        with patch('bridge.time.monotonic', return_value=135):
            self.assertFalse(data.snapshot(0, 0)['online'])
            self.assertFalse(data.snapshot(0, 0)['slices'])

    def test_http_is_read_only_and_origin_bounded(self):
        with ThreadingHTTPServer((ADDRESS, 0), Handler) as server:
            server.feed = Feed()
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                def check(expected, path=ROUTE, method='GET', **overrides):
                    headers = {'Host': f'{ADDRESS}:{PORT}', 'Origin': ORIGIN, 'X-CSI-View': '0:0'}
                    client = http.client.HTTPConnection(*server.server_address, timeout=2)
                    client.request(method, path, headers={**headers, **overrides})
                    r = client.getresponse()
                    payload = r.read()
                    client.close()
                    self.assertEqual(r.status, expected)
                    if expected == 200:
                        self.assertEqual(r.getheader('Access-Control-Allow-Origin'), ORIGIN)
                        self.assertEqual(json.loads(payload)['slices'], [])
                    if expected >= 400:
                        self.assertIsNone(r.getheader('Access-Control-Allow-Origin'))
                check(200)
                check(403, Origin='https://example.com')
                check(403, Host='example.com')
                check(400, **{'X-CSI-View': 'invalid'})
                check(403, path=ROUTE+'?command=foo')
                check(501, method='POST')
                check(204, method='OPTIONS', **{'Access-Control-Request-Method': 'GET',
                      'Access-Control-Request-Headers': 'x-csi-view'})
            finally:
                server.shutdown()
                worker.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
