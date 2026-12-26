# Xiaomi 15 four-path LTE pilot viewer

[Open the LTE Pilot Viewer](https://bailiping.com/lte-antennas/)

## Source code and tools

- [Viewer and local reader](https://github.com/BaiLiping/bailiping.github.io/tree/main/lte-antennas) includes the [Python bridge](https://github.com/BaiLiping/bailiping.github.io/blob/main/lte-antennas/bridge.py) that reads the phone’s LTE summary over ADB and accepts externally supplied pilot symbols.
- [Qualcomm QMI Band Control](https://github.com/Fronsipswu/qcom-band-menu) provided the decoder for RSRP, RSRQ and SINR from the 36 saved four-path reports. The [0xB193 subpacket 0x19 version 66 layout](https://github.com/Fronsipswu/qcom-band-menu/blob/4da72ab90912a54b1384f7009f526884af5e9397/app/binary/qbm_layouts.h#L415-L416) defines the receiver fields.
- [DiagNG](https://github.com/P1sec/DiagNG) and [QCSuper](https://github.com/P1sec/QCSuper) verified the saved measurement records using their [DiagNG DLF reader](https://github.com/P1sec/DiagNG/blob/4598531ee151f1a454ab474225e8c7fcab1e13b7/src/diagng/protocol/qualcomm/struct/dlf_file.py) and [QCSuper DLF reader](https://github.com/P1sec/QCSuper/blob/57fadc25dd9cc41352eb9688eca28ccaee1fe439/src/qcsuper/inputs/dlf_read.py).

The saved records contain no complex pilot samples. None of these projects has provided a verified live four-receiver I/Q or CSI feed on this phone.

## Measurements

- [Phone signal](https://bailiping.com/lte-antennas/#live) checks Android roughly once a second and plots each new registered LTE cell report once. Keep the Xiaomi’s Phone information screen open with the cell info refresh rate set to **Min 5s** during the experiment. Return it to **Disabled** when finished. The page shows the age of the last report and labels it as cached after 15 seconds. An untimed Android summary is shown as cached without plotting it. Zero is valid. Missing metrics, including RSSNR on some phones, stay blank. The reader never fills a missing value with an older one or takes readings from neighboring cells.
- [Saved RX0–RX3](https://bailiping.com/lte-antennas/#saved) opens 36 anonymized Band 38 reports. Each carrier has 18 four-chain reports over 192.5 ms. The [example CSV](example.csv) contains elapsed time, carrier frequency and measurements. It contains no absolute timestamps, device or cell identifiers, location or traffic.
- [Pilot I/Q](https://bailiping.com/lte-antennas/#pilots) requires a separate authorized source of simultaneous complex samples. There is no verified pilot exporter for this stock phone. “No pilot source” means the reader has no pilot input. “Waiting for Xiaomi pilots” means its input pipe is open but a complete symbol has yet to arrive.

The reader checks the phone only in response to local requests. Live data remains on the laptop. The browser clears its history when you disconnect, leave the view or hide the tab. The reader never writes samples to disk, enables the phone logger or changes the radio. Keep USB debugging limited to a trusted laptop.

## Launch

Download [bridge.py](https://bailiping.com/lte-antennas/bridge.py) and install Python 3 and Android Platform Tools. Attach one Xiaomi 15 by USB and authorize USB debugging on a trusted computer. Run `python3 bridge.py --public-page` and select **Connect live** in the [viewer](https://bailiping.com/lte-antennas/). Allow local network access if asked.

The reader listens on 127.0.0.1 port 8768. The flag `--public-page` allows scripts from https://bailiping.com to read the local status, phone-level LTE measurements and any supplied symbols. Use that option only if you trust the site. No samples are uploaded. For a fully local view, download the whole viewer folder, run `python3 bridge.py` and visit [the local page](http://127.0.0.1:8768/). Use `python3 bridge.py --check` for one USB check. Stop the foreground process with Ctrl+C.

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
