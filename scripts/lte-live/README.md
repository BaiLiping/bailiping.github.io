# Live LTE CSI from a local ESP32-C5

[Open LTE CSI Viewer](https://bailiping.com/lte-csi/), choose **Connect live** and allow local network access in the browser if asked. Use Chrome on the computer connected to the receiver. The initial page shows the archived measurements. The website has no remote connection to anyone else's radio.

## Local setup

- Use a paired ESP32-C5 running a receive-only [ESP-SDR](https://github.com/ESPARGOS/esp-sdr) build with the `C5SDR 6 burst 16380` protocol, CAP20 and 2,000,000-baud UART. The Wi-Fi CSI application uses a different firmware image. This service cannot switch or flash the board.
- On Linux use Python 3.10+ with NumPy, SciPy and pySerial. From this directory run `python3 -m unittest -v` for offline checks.
- Identify the receiver's persistent serial path. Use the physical cell ID from a separate confirmed LTE scan for each carrier. The supported profiles are 2655 MHz with 50 resource blocks and two ports, and 2667.4 MHz with 75 resource blocks and four ports. Both assume Band 7 FDD, normal cyclic prefix. The default 8400 Hz coarse offset was measured on the development receiver. Adjust it for your oscillator if needed.

Set the shell variables below to the appropriate device path and cell IDs before starting. Omit a carrier if you only have one confirmed cell.

```sh
python3 bridge.py --device "$C5_SERIAL" --cell "2667.4:$PCI_15MHZ" --cell "2655:$PCI_10MHZ"
```

The service alternates the configured downlinks. It only listens on 127.0.0.1 port 8767 and accepts the viewer's read requests from https://bailiping.com. While running, the service makes pilot estimates available to code on that origin. Start it only if you trust the site. Browser-origin checks do not isolate other processes on your own computer. The endpoint exposes pilot estimates and stream counters. It has no commands to tune the receiver, change firmware or read files.

**Pause** holds the current view. Selecting a time column, symbol or the pilot table also pauses updates. **Resume** follows the latest accepted burst at the chosen carrier and port. **Disconnect** returns to the saved measurements. The local service runs until you stop it with Ctrl+C or its service manager. It keeps recent estimates in memory and does not save raw bursts.

## Reading the display

Each burst contains 16,380 samples at 20 Msamples/s, or 0.819 ms. Serial transfer and processing take much longer than the sampled interval. The 10 ms display is a composite of separate bursts. Each subframe column expires after 30 seconds. Gray denotes no estimate. An old estimate can remain visible with a **Waiting** label if the receiver is running but recent bursts fail the quality checks. A disconnected receiver returns to the labeled archive.

The host checks the sample CRC, estimates timing and residual frequency error using the cyclic prefix, and searches the 140 possible symbol offsets against the cell's reference grid. It rejects weak or ambiguous matches using a second cell ID with the same pilot locations and alternative subframe sequences. The receiver uses only known downlink reference signals. See [3GPP TS 36.211 sections 6.10.1 and 7.2](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/17.01.00_60/ts_136211v170100p.pdf). Pilot quality thresholds are empirical. The viewer reports relative magnitude and wrapped phase, with no phase coherence between bursts.
