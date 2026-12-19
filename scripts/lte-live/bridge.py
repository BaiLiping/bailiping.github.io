"""Loopback-only LTE pilot stream. No browser controls and no sample recording."""
import argparse
import itertools
import json
import re
import secrets
import signal
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import serial

from estimator import CARRIERS, SAMPLES, estimate

ORIGIN = "https://bailiping.com"
ADDRESS = "127.0.0.1"
PORT = 8767
TTL = 30.0
ROUTE = "/api/web-live"


def command(link, text, expect=None):
    link.write(text.encode("ascii") + b"\n")
    line = link.read_until(b"\n", 512).strip().decode("ascii", "replace")
    if not line or line.startswith("ERR") or (expect is not None and line != expect):
        raise ValueError("Unexpected ESP-SDR response")
    return line


def synchronize(link):
    link.timeout = .35
    link.reset_input_buffer()
    for _ in range(10):
        challenge = "SYNC " + str(secrets.randbelow(900000000) + 100000000)
        link.write(b"\n" + challenge.encode("ascii") + b"\n")
        # A partial preceding command can produce a separate line first.
        for _ in range(4):
            line = link.read_until(b"\n", 256).strip()
            if line == challenge.encode("ascii"):
                link.timeout = 1.5
                command(link, "INFO", "C5SDR 6 burst 16380")
                command(link, "BANDWIDTH 18", "OK")
                command(link, "GAIN HARDWARE", "OK")
                return
            if not line:
                break
    raise ValueError("Expected ESP-SDR C5 burst firmware")


def capture(link):
    fields = command(link, "CAP20 %d 2" % SAMPLES).split()
    if len(fields) != 4 or fields[:2] != ["DATA", str(SAMPLES)]:
        raise ValueError("Invalid sample header")
    size = SAMPLES * 5 // 2
    payload = link.read(size)
    if len(payload) != size or zlib.crc32(payload) != int(fields[2], 16):
        raise ValueError("Invalid sample length or CRC")
    return payload


class Feed:
    def __init__(self):
        self.lock = threading.Lock()
        self.session = secrets.randbits(42) + 1
        self.seen = self.accepted = self.errors = 0
        self.last = None
        self.latest = {}

    def add(self, when, row):
        with self.lock:
            self.seen += 1
            self.last = when
            if row is not None:
                self.accepted += 1
                self.latest[(row["mhz"], row["subframe"])] = (when, dict(row, burst=self.seen))

    def error(self):
        with self.lock:
            self.errors += 1

    def snapshot(self, session, after):
        with self.lock:
            now = time.monotonic()
            if session != self.session or after > self.seen:
                after = 0
            self.latest = {k: v for k, v in self.latest.items() if now - v[0] < TTL}
            rows = [dict(r, ageMs=round((now - stamp)*1000))
                    for stamp, r in self.latest.values() if r['burst'] > after]
            return dict(session=self.session, count=self.seen, accepted=self.accepted,
                        errors=self.errors, online=self.last is not None and now-self.last < 3,
                        slices=sorted(rows, key=lambda x: x['burst']))


def receive(device, cells, coarse, feed, stop):
    # The serial interface and downlink carriers are fixed on the host. A web
    # request cannot retune the receiver, write firmware or request raw samples.
    link = serial.Serial(baudrate=2_000_000, timeout=.35, write_timeout=2, exclusive=True)
    link.port, link.dtr, link.rts = device, False, False
    while not stop.is_set():
        try:
            with link:
                synchronize(link)
                print("Connected to ESP-SDR. Listening for LTE pilots.", flush=True)
                previous = None
                try:
                    for mhz, pci in itertools.cycle(cells):
                        if stop.is_set():
                            break
                        if mhz != previous:
                            command(link, "FREQ " + str(CARRIERS[mhz][0]), "OK")
                            previous = mhz
                            if stop.wait(.025):
                                break
                        # Vary the sampling instant to avoid locking to one frame phase.
                        if stop.wait(.001 + secrets.randbelow(11000)/1e6):
                            break
                        stamp = time.monotonic()
                        raw = capture(link)
                        feed.add(stamp, estimate(raw, mhz, pci, coarse))
                finally:
                    if link.is_open:
                        command(link, "RELEASE", "OK")
        except (ValueError, OSError, serial.SerialException):
            feed.error()
            stop.wait(2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def permitted(self):
        return (self.path == ROUTE and self.client_address[0] == ADDRESS and
                self.headers.get_all("Host") == [f"{ADDRESS}:{PORT}"] and
                self.headers.get_all("Origin") == [ORIGIN])

    def reply(self, status, body=b""):
        self.send_response(status)
        if status in (200, 204):
            self.send_header("Access-Control-Allow-Origin", ORIGIN)
            self.send_header("Vary", "Origin")
        if status == 204:
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.send_header("Access-Control-Allow-Headers", "X-CSI-View")
            self.send_header("Access-Control-Max-Age", "300")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Type", "application/json")
        if status != 204:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_OPTIONS(self):
        ok = (self.permitted() and self.headers.get("Access-Control-Request-Method") == "GET"
              and self.headers.get("Access-Control-Request-Headers", "").strip().lower() == "x-csi-view")
        self.reply(204 if ok else 403)

    def do_GET(self):
        values = self.headers.get_all("X-CSI-View") or []
        if not self.permitted() or len(values) != 1:
            return self.reply(403)
        if not re.fullmatch(r"[0-9]{1,15}:[0-9]{1,12}", values[0]):
            return self.reply(400)
        dto = self.server.feed.snapshot(*map(int, values[0].split(":")))
        self.reply(200, json.dumps(dto, allow_nan=False, separators=(",", ":")).encode())


def cell(value):
    try:
        mhz, pci = value.split(":")
        mhz, pci = float(mhz), int(pci)
        if mhz in CARRIERS and 0 <= pci <= 503:
            return mhz, pci
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use 2655:PCI or 2667.4:PCI, with an LTE physical cell ID from 0 to 503")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="Paired ESP-SDR UART (prefer /dev/serial/by-id)")
    parser.add_argument("--cell", type=cell, required=True, action="append", help="Center in MHz:PCI")
    parser.add_argument("--offset-hz", type=int, default=8400, help="Approximate measured receiver offset")
    args = parser.parse_args()
    if len(set(f for f, _ in args.cell)) != len(args.cell) or abs(args.offset_hz) > 50000:
        parser.error("Use a single PCI per carrier and an offset within ±50 kHz")
    with ThreadingHTTPServer((ADDRESS, PORT), Handler) as server:
        server.feed = Feed()
        stop = threading.Event()
        worker = threading.Thread(target=receive, args=(args.device, args.cell, args.offset_hz, server.feed, stop),
                                  daemon=True)
        def shutdown(*_):
            stop.set()
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, shutdown)
        signal.signal(signal.SIGINT, shutdown)
        worker.start()
        try:
            server.serve_forever()
        finally:
            stop.set()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
