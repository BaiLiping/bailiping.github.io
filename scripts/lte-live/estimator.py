"""Receive-only LTE downlink reference signal estimator for short ESP-SDR bursts.

Band 7 FDD, normal cyclic prefix, 20 Msamples/s. Use cell and bandwidth
parameters confirmed separately. No traffic decoder or raw sample archive.
"""
import functools
import numpy as np
from scipy.signal import resample_poly, firwin, fftconvolve

SAMPLES = 16380
# Center frequency in MHz, integer tuner frequency, resource blocks, TX ports.
CARRIERS = {2655: (2655, 50, 2), 2667.4: (2667, 75, 4)}
TICKS = 30720  # ticks per millisecond at the resampled rate
PERIOD = TICKS / 14
TIMING_FILTER = {2655: firwin(77, 4.675, fs=30.72), 2667.4: firwin(77, 6.9, fs=30.72)}


def unpack(payload):
    """Two signed 10-bit complex samples per five bytes, receiver Q convention."""
    if len(payload) != SAMPLES * 5 // 2:
        raise ValueError("Unexpected CAP20 length")
    a, b, c, d, e = np.frombuffer(payload, np.uint8).reshape(-1, 5).astype(np.int32).T
    values = np.empty((SAMPLES, 2), np.int32)
    values[::2, 0] = a | ((b & 3) << 8)
    values[::2, 1] = (b >> 2) | ((c & 15) << 6)
    values[1::2, 0] = (c >> 4) | ((d & 63) << 4)
    values[1::2, 1] = (d >> 6) | (e << 2)
    values = (values ^ 512) - 512
    return values[:, 0] - 1j * values[:, 1]


def crs_sequence(pci, slot, symbol, nrb):
    """Known LTE cell-specific pilots per 3GPP TS 36.211 §§6.10.1 and 7.2."""
    seed = 1024 * (7 * (slot + 1) + symbol + 1) * (2 * pci + 1) + 2 * pci + 1
    a = [1] + [0] * 30
    b = [(seed >> i) & 1 for i in range(31)]
    for i in range(2040):
        a.append(a[i+3] ^ a[i])
        b.append(b[i+3] ^ b[i+2] ^ b[i+1] ^ b[i])
    c = 1 - 2 * (np.asarray(a[1600:2040]) ^ np.asarray(b[1600:2040]))
    return ((c[0::2] + 1j * c[1::2]) / np.sqrt(2))[110-nrb:110+nrb]


@functools.lru_cache(maxsize=8)
def reference(pci, nrb, ports):
    """Reference tone indices, port pairs and symbol numbers in a 10 ms period."""
    rows = []
    for slot in range(20):
        for l in ([0, 1, 4] if ports == 4 else [0, 4]):
            seq = crs_sequence(pci, slot, l, nrb)
            for pair in range(2):
                port = pair + (2 if l == 1 else 0)
                offset = 3 * (pair ^ (slot % 2 if l == 1 else int(l == 4)))
                indices = np.arange((offset + pci) % 6, 12*nrb, 6)
                rows.append((slot*7+l, port, indices, seq))
    return tuple(np.asarray(x) for x in zip(*rows))


def useful(symbol):
    return (symbol // 7)*15360 + (symbol % 7)*2192 + 160


def timing(y):
    # Correlate cyclic prefixes at an FFT-length lag. The residual frequency
    # estimate wraps every 15 kHz, so apply the known coarse offset first.
    product = y[2048:] * y[:-2048].conj()
    energy = abs(y[2048:])**2 + abs(y[:-2048])**2
    def sums(x):
        c = np.cumsum(np.r_[0, x])
        return c[144:] - c[:-144]
    cp = sums(product) * 2 / np.maximum(sums(energy), 1e-8)
    starts = np.arange(2194)[:, None] + np.rint(PERIOD * np.arange(10)).astype(int)
    scores = np.mean(cp[starts], axis=1)
    best = int(abs(scores).argmax())
    return best + 144, np.angle(scores[best]) * 15000 / (2*np.pi), abs(scores[best])


def correlation(h):
    left, right = h[..., :-1], h[..., 1:]
    cross = np.abs(np.sum(left * right.conj(), axis=-1))
    norm = np.sqrt(np.sum(abs(left)**2, axis=-1)*np.sum(abs(right)**2, axis=-1))
    return cross / np.maximum(norm, 1e-10)


def score_offsets(bins, grid):
    syms, _, indices, seq = grid
    power = correlation(bins[:, indices] * seq.conj())
    starts = (syms[None, :] - np.arange(len(bins))[:, None]) % 140
    return np.bincount(starts.ravel(), weights=power.ravel(), minlength=140) / np.maximum(
        1, np.bincount(starts.ravel(), minlength=140))


def estimate(payload, mhz, pci, coarse=8400):
    """Return one verified subframe slice, or None if the evidence is weak."""
    lo, nrb, ports = CARRIERS[mhz]
    x = unpack(payload)
    if np.ptp(x.real) == 0 and np.ptp(x.imag) == 0:
        return None
    mix = (mhz - lo) * 1e6 + coarse
    x = (x - x.mean()) * np.exp(-2j*np.pi*mix*np.arange(len(x))/20e6)
    y = resample_poly(x, 192, 125, window=('kaiser', 8.0))
    # Isolate the target carrier for timing, retaining full-band samples for pilots.
    origin, fine, confidence = timing(fftconvolve(y, TIMING_FILTER[mhz], mode="same"))
    if confidence < .055:
        return None
    y *= np.exp(-2j*np.pi*fine*np.arange(len(y))/30.72e6)
    starts = np.rint(origin + np.arange(-1, 13)*PERIOD - 48).astype(int)
    starts = starts[(starts >= 45) & (starts + 2048 + 45 <= len(y))]
    k = np.r_[-6*nrb:0, 1:6*nrb+1]
    bins = np.fft.fft(y[starts[:, None] + np.arange(2048)], axis=1)[:, k]/2048
    ref = reference(pci, nrb, ports)
    control = reference((pci + 6) % 504, nrb, ports)
    scores = score_offsets(bins, ref)
    best = int(np.argmax(scores))
    rival = max(np.partition(scores, -2)[-2], score_offsets(bins, control).max())
    if scores[best] < .42 or scores[best] - rival < .18:
        return None
    # Index the subframe nearest the middle of the burst. Use an unwrapped
    # anchor so a burst spanning the last/first subframe has consistent timing.
    sf = (best + 4) // 14
    offset = np.median(starts + 48 - useful(best + np.arange(len(starts)))) + sf*TICKS
    yfft = {}
    for symbol in ([0, 1, 4, 7, 8, 11] if ports == 4 else [0, 4, 7, 11]):
        t = offset + useful(symbol)
        start = round(t - 48)
        if start < 50 or start + 2048 + 50 > len(y):
            continue
        yfft[symbol] = np.fft.fft(y[start:start+2048])[k]/2048 * np.exp(-2j*np.pi*k*(start-t)/2048)
    if not yfft:
        return None
    # The reference tone locations repeat across subframes and the control
    # uses the same comb. Compare all candidate sequences at those locations.
    syms, ids, indices, seq = ref
    loc = np.flatnonzero((syms < 14) & np.isin(syms, list(yfft)))
    samples = np.stack([yfft[syms[i]][indices[i]] for i in loc])
    def matched(grid):
        return samples[None, :, :] * grid[3].reshape(10, -1, 2*nrb)[:, loc].conj()
    h = matched(ref)
    quality = np.mean(correlation(h), axis=1)
    sf %= 10
    other = max(np.delete(quality, sf).max(), np.mean(correlation(matched(control)), axis=1).max())
    if quality[sf] < .40 or quality[sf] - other < .20 or not np.isfinite(h[sf]).all():
        return None
    symbols = {}
    for i, vector in zip(loc, h[sf]):
        if not np.any(abs(vector) > 0):
            return None
        points = np.column_stack((k[indices[i]], vector.real, vector.imag)).round(8).tolist()
        symbols.setdefault(int(syms[i]), {})[int(ids[i])] = points
    return dict(mhz=mhz, subframe=sf, quality=round(float(quality[sf]), 3), symbols=symbols)
