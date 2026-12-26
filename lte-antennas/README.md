# Xiaomi 15 four-path LTE pilot viewer

[Open the LTE Pilot Viewer](https://bailiping.com/lte-antennas/)

## Current capability

USB status works on the connected retail phone. No supported source of simultaneous complex RX0, RX1, RX2 and RX3 pilots has been verified. This is a viewer and input validator. It cannot turn ADB power reports into I/Q or extract baseband data by itself.

The viewer checks the model and USB functions while a page is visible. “No pilot source” means the reader is checking USB only. “Waiting for Xiaomi pilots” means its input pipe is open and it has yet to receive a complete symbol. The input option alone cannot acquire samples from the phone. It never writes samples to disk, enables the phone logger or changes the radio. Keep USB debugging limited to a trusted laptop.

## Launch

Download [bridge.py](https://bailiping.com/lte-antennas/bridge.py) and install Python 3 and Android Platform Tools. Attach one Xiaomi 15 by USB and authorize USB debugging on a trusted computer. Run `python3 bridge.py --public-page` and select **Connect live** in the [viewer](https://bailiping.com/lte-antennas/). Allow local network access if asked.

The reader listens on 127.0.0.1 port 8768. The flag `--public-page` allows scripts from https://bailiping.com to read the local status and any supplied symbols. Use that option only if you trust the site. No samples are uploaded. For a fully local view, download the whole viewer folder, run `python3 bridge.py` and visit [the local page](http://127.0.0.1:8768/). Use `python3 bridge.py --check` for one USB check. Stop the foreground process with Ctrl+C.

## Pilot input

A trusted external program with authorized access to this modem must extract the samples and provide their timing and antenna assignment. This program is not bundled. Stop the status reader before running `python3 bridge.py --public-page --stdin` with that program's output piped to standard input. The reader accepts UTF-8 JSON Lines from a pipe on this computer. It does not accept uploads. The input format is local to this viewer. It is not a Qualcomm protocol or a QXDM log format.

Each line represents a single simultaneous observation and contains exactly these fields.

| Field | Required contents |
| --- | --- |
| `kind` | `pilot-iq` for complex received reference tones or `csi` for complex pilot channel estimates |
| `seq` | Strictly increasing nonnegative integer for the observation |
| `mhz` | Carrier center frequency in MHz |
| `port` | Single LTE transmit reference port from 0 to 3 |
| `subframe` | LTE subframe from 0 to 9 |
| `symbol` | OFDM symbol within the subframe from 0 to 13 |
| `tones` | Sorted unique nonzero subcarrier offsets from the carrier center, in units of 15 kHz |
| `rx` | Four rows in RX0, RX1, RX2, RX3 order. Each row has one finite pair [I,Q] per tone |

The source must supply the **same cell, carrier, transmit port, symbol, tones and sampling reference** for all four rows. Four different transmitter ports or four consecutive snapshots cannot be used. The viewer checks the structure but cannot independently attest the origin, synchronization or calibration. Do not feed recordings, identifiers or payload traffic.

The display takes the most recent complete symbol, with a two-second timeout. Missing chains, malformed rows, zero-only chains, extra fields and non-increasing sequence numbers are rejected. This is a live display, so it can skip intermediate symbols when the source runs faster than the browser. The chart shows linear magnitude and wrapped phase in radians. Relative phase uses the wrapped difference against RX0 at the same pilot tone. Zero amplitude has undefined phase.
