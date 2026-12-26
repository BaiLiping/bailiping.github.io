#!/usr/bin/env python3
"""Xiaomi 15 four-receiver LTE pilot monitor. No RF or network controls.

ADB reports the USB connection and phone-level LTE signal metrics. It cannot
read baseband I/Q. A producer with authorized modem access must supply complete
per-tone symbols on stdin. The bridge never saves or synthesizes measurements.
"""
import argparse
import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import time

HOST, PORT = '127.0.0.1', 8768
LOCAL = f'http://{HOST}:{PORT}'
SITE = 'https://bailiping.com'
ROUTE = '/api/pilots'
SIGNAL_ROUTE = '/api/signal'
FILES = {'/signal.js': 'signal.js', '/example.csv': 'example.csv', '/': 'index.html', '/viewer.css': 'viewer.css', '/viewer.js': 'viewer.js',
         '/bridge.py': 'bridge.py', '/README.md': 'README.md'}
MIME = {'.csv': 'text/csv', '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
        '.md': 'text/plain', '.py': 'text/plain'}
LIMIT = 96 * 1024
MAX_AGE = 2.0
PROBE = 'getprop ro.product.marketname; getprop ro.product.device; getprop sys.usb.config'


def identify():
    """Only return enumerated link states. Keep all identifiers out of the API."""
    try:
        p = subprocess.run(['adb', '-d', 'shell', PROBE], text=True, timeout=2,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        return 'no-adb'
    except (OSError, subprocess.TimeoutExpired):
        return 'offline'
    if p.returncode:
        return 'authorize' if 'unauthorized' in p.stderr else 'offline'
    fields = p.stdout.splitlines()
    if len(fields) < 3 or (fields[0] != 'Xiaomi 15' and fields[1] != 'dada'):
        return 'other-device'
    return 'adb-only' if fields[2].strip() == 'adb' else 'connected'


# Keep only LTE measurements and their age. The handset removes subscriber,
# cell and location identifiers before anything crosses the USB connection.
SIGNAL_QUERY = r"""dumpsys telephony.registry |
grep -E '^[[:space:]]*(mServiceState=|mSignalStrength=|mCellInfo=)' |
grep -Eo 'mChannelNumber=-?[0-9]+|mCellBandwidths=\[[0-9, ]*\]|mCellInfo=|CellInfo[A-Z][A-Za-z]+|mRegistered=[A-Z]+|mTimeStamp=[0-9]+ns|mBandwidth=[0-9]+|CellSignalStrengthLte:[^{},]*' |
grep -Eo 'mChannelNumber=-?[0-9]+|mCellBandwidths=\[[0-9, ]*\]|mCellInfo=|CellInfo[A-Z][A-Za-z]+|mRegistered=[A-Z]+|mTimeStamp=[0-9]+ns|mBandwidth=[0-9]+|CellSignalStrengthLte:| (rsrp|rsrq|rssi|rssnr)=-?[0-9]+' || true
printf 'uptime='
cut -d' ' -f1 /proc/uptime
"""
BOUNDS = {'rsrp': (-140, -43), 'rsrq': (-34, 3), 'rssi': (-113, -51), 'rssnr': (-20, 30)}


def metrics(part):
    found = dict(re.findall(r'(rsrp|rsrq|rssi|rssnr)=(-?\d+)', part))
    values = {}
    for key, (low, high) in BOUNDS.items():
        v = int(found.get(key, 999))
        values[key] = v if low <= v <= high else None
    return values if any(v is not None for v in values.values()) else None


def signal_fields(text):
    """Use one registered LTE record. Do not mix it with the older summary."""
    clock = re.search(r'uptime=([0-9]+(?:\.[0-9]+)?)', text)
    newest = None
    summary = None
    for block in re.split(r'(?=mChannelNumber=)', text):
        data, _, cells = block.partition('mCellInfo=')
        if not summary and 'mRegistered=' not in data and 'CellSignalStrengthLte:' in data:
            values = metrics(data.split('CellSignalStrengthLte:')[1])
            ch = re.search(r'mChannelNumber=(\d+)', data)
            bw = re.search(r'mCellBandwidths=\[(\d+)\]', data)
            if values:
                summary = dict(status='signal', source='summary', values=values,
                               channel=int(ch[1]) if ch and int(ch[1]) <= 262143 else None,
                               bandwidth=bandwidth(bw), ageMs=None)
        for cell in re.split(r'(?=CellInfo[A-Z])', cells):
            if not cell.startswith('CellInfoLte') or 'mRegistered=YES' not in cell:
                continue
            stamp = re.search(r'mTimeStamp=(\d+)ns', cell)
            if not stamp or not clock or 'CellSignalStrengthLte:' not in cell:
                continue
            when = int(stamp[1])
            age = round(float(clock[1]) * 1000 - when / 1e6)
            values = metrics(cell.split('CellSignalStrengthLte:')[1])
            if not values or when <= 0 or age < -100:
                continue
            if newest is None or when > newest['_stamp']:
                newest = dict(status='signal', source='registered', values=values,
                              bandwidth=bandwidth(re.search(r'mBandwidth=(\d+)', cell)),
                              ageMs=max(age, 0), _stamp=when)
    return newest or summary or dict(status='no-lte')


def bandwidth(match):
    if match and int(match[1]) in (1400, 3000, 5000, 10000, 15000, 20000):
        return int(match[1]) / 1000


class SignalReader:
    """Poll only in response to a viewer. Cache a single result across tabs."""
    def __init__(self):
        self.lock = threading.Lock()
        self.until = 0
        self.previous = None
        self.sequence = 0

    def snapshot(self):
        with self.lock:
            if time.monotonic() < self.until:
                return self.result
            state = identify()
            result = dict(usb=state, status='disconnected')
            if state in ('connected', 'adb-only'):
                try:
                    output = subprocess.run(['adb', '-d', 'shell', SIGNAL_QUERY],
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                            timeout=2, check=True, text=True)
                    result.update(signal_fields(output.stdout))
                except (OSError, subprocess.SubprocessError):
                    result['status'] = 'unavailable'
            # Sequence numbers are local. Never send absolute device times.
            stamp = result.pop('_stamp', None)
            marker = (result.get('source'), stamp if stamp is not None else result.get('values'))
            if marker != self.previous:
                self.sequence += 1
                self.previous = marker
            result['seq'] = self.sequence
            self.result = result
            self.until = time.monotonic() + 0.8
            return result


def number(x, low, high):
    return type(x) in (float, int) and low <= x <= high and math.isfinite(x)


def valid(frame):
    """One unit is one symbol for a single TX port on exactly four RX chains."""
    keys = {'seq', 'kind', 'mhz', 'port', 'subframe', 'symbol', 'tones', 'rx'}
    if not isinstance(frame, dict) or set(frame) != keys:
        return False
    if frame['kind'] not in ('csi', 'pilot-iq') or not number(frame['mhz'], 300, 7500):
        return False
    for field, top in (('seq', 2**53-1), ('port', 3), ('subframe', 9), ('symbol', 13)):
        if type(frame[field]) is not int or not 0 <= frame[field] <= top:
            return False
    tones = frame['tones']
    if not isinstance(tones, list) or not 1 <= len(tones) <= 200:
        return False
    if not all(type(k) is int and k and -600 <= k <= 600 for k in tones):
        return False
    if any(a >= b for a, b in zip(tones, tones[1:])):
        return False
    rx = frame['rx']
    if not isinstance(rx, list) or len(rx) != 4:
        return False
    for row in rx:
        if not isinstance(row, list) or len(row) != len(tones):
            return False
        for pair in row:
            if (not isinstance(pair, list) or len(pair) != 2 or
                    not all(number(v, -1e12, 1e12) for v in pair)):
                return False
        if not any(i or q for i, q in row):
            return False
    return True


class Monitor:
    def __init__(self, pipe=False, probe=identify):
        self.pipe = pipe
        self.probe = probe
        self.data_lock = threading.Lock()
        self.probe_lock = threading.Lock()
        self.state = 'offline'
        self.next_check = 0
        self.ended = False
        self.last = None
        self.seq = -1
        self.rejected = 0
        self.received = 0

    def clear(self):
        self.last = None
        self.seq = -1
        self.received = self.rejected = 0

    def accept(self, line):
        try:
            frame = json.loads(line) if len(line) <= LIMIT else None
        except (ValueError, RecursionError):
            frame = None
        with self.data_lock:
            if not valid(frame) or frame['seq'] <= self.seq:
                self.rejected += 1
                return
            self.seq = frame['seq']
            self.received += 1
            self.last = time.monotonic(), frame

    def consume(self, source):
        try:
            while line := source.readline(LIMIT + 1):
                if len(line) > LIMIT:
                    self.accept(b'')
                    while line and not line.endswith(b'\n'):
                        line = source.readline(LIMIT + 1)
                else:
                    self.accept(line)
        finally:
            with self.data_lock:
                self.ended = True
                self.last = None

    def snapshot(self):
        with self.probe_lock:
            if time.monotonic() >= self.next_check:
                state = self.probe()
                with self.data_lock:
                    if state != self.state:
                        self.clear()
                    self.state = state
                    self.next_check = time.monotonic() + 1
        with self.data_lock:
            result = dict(usb=self.state, status='disconnected')
            if self.state not in ('adb-only', 'connected'):
                return result
            if not self.pipe:
                return dict(result, status='no-source')
            if self.ended:
                return dict(result, status='ended')
            result.update(received=self.received, rejected=self.rejected)
            if self.last is not None:
                stamp, frame = self.last
                age = time.monotonic() - stamp
                if age < MAX_AGE:
                    return dict(result, status='streaming', frame=frame, ageMs=int(age * 1000))
                self.last = None
            return dict(result, status='stale' if self.received else 'waiting')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body=b'', mime='application/json', origin=None):
        self.send_response(code)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', mime)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Length', str(len(body)))
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Access-Control-Allow-Methods', 'GET')
            self.send_header('Access-Control-Allow-Headers', 'X-Pilot-View')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Access-Control-Max-Age', '300')
            self.send_header('Vary', 'Origin')
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        if self.headers.get_all('Host') != [f'{HOST}:{PORT}']:
            return self.send(403)
        asset = self.path.partition('?')[0]
        if self.command == 'GET' and asset in FILES:
            path = Path(__file__).with_name(FILES[asset])
            if not path.is_file():
                return self.send(404)
            return self.send(200, path.read_bytes(), MIME[path.suffix] + '; charset=utf-8')
        local = self.headers.get('Sec-Fetch-Site') == 'same-origin'
        origin = self.headers.get('Origin')
        public = self.server.public and origin == SITE
        if self.path not in (ROUTE, SIGNAL_ROUTE) or not (public or (local and origin in (None, LOCAL))):
            return self.send(403)
        if self.command == 'OPTIONS':
            return self.send(204, origin=origin)
        if self.headers.get_all('X-Pilot-View') != ['1']:
            return self.send(403)
        source = self.server.signal if self.path == SIGNAL_ROUTE else self.server.monitor
        data = json.dumps(source.snapshot(), allow_nan=False, separators=(',', ':'))
        return self.send(200, data.encode(), origin=origin)

    do_OPTIONS = do_GET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stdin', action='store_true', help='accept live pilot symbols from a trusted exporter')
    parser.add_argument('--public-page', action='store_true', help='also allow the viewer on bailiping.com to read loopback')
    parser.add_argument('--check', action='store_true', help='check Xiaomi USB presence and exit')
    args = parser.parse_args()
    if args.check:
        print(identify())
        return
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.public = args.public_page
        server.monitor = Monitor(args.stdin)
        server.signal = SignalReader()
        if args.stdin:
            server.monitor.snapshot()
            threading.Thread(target=server.monitor.consume, args=(sys.stdin.buffer,), daemon=True).start()
        print('Viewer at', SITE + '/lte-antennas/#live' if args.public_page else LOCAL + '/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
