# ESP-WebSDR · Live Spectrum and CSI

[Open the viewer](https://bailiping.com/esp-web-sdr/) in a browser with Web Serial such as desktop Chrome or Edge. Connect a supported board running [ESP-SDR](https://github.com/ESPARGOS/esp-sdr) using a USB data cable. Close any other program using that port. Choose **Connect ESP-SDR** and select the board. The spectrum and waterfall start automatically. The connection menu also supports WebUSB with compatible native Espressif USB ports.

## Local measurements

Each tab reads its own USB device. The page has no radio backend, shared feed, analytics or recording service. It loads its programs from this site and processes the samples and channel estimates in memory. Selecting **Disconnect** releases the port and clears the display. If a board is unplugged, the same tab can reconnect to a single matching device already authorized by the browser. A manual disconnect stops that behavior.

The spectrum can use on-board FFTs or raw I/Q bursts. The ESP32-C5 receiver takes short snapshots with gaps between them. The sample rate applies during a burst. The preview on the [Random thoughts](https://bailiping.com/random-thoughts/) page uses simulated signals.

### Wi-Fi CSI on the C5

[Wi-Fi CSI mode](https://bailiping.com/esp-web-sdr/#wifi-csi) estimates the complex response of 52 active subcarriers in a 20 MHz channel. Select the primary channel center. Each 20 MS/s burst covers 0.819 ms. The estimator checks the two repeated long training symbols, corrects the frequency offset and divides the received tones by their known reference. A burst can miss the preamble. The strongest matching preamble can come from any transmitter. The viewer does not read addresses or decode Wi-Fi payloads.

### 5G NR on the C5

[5G NR mode](https://bailiping.com/esp-web-sdr/#5g-nr) searches for a synchronization block at 2680.85 MHz with a 2680 MHz receiver setting, an 11 MHz filter and 10 MS/s I/Q. This preset requires a signal at that frequency and reception beyond the nominal Wi-Fi band can vary by board. A successful broadcast checksum enables the PBCH channel estimate. Select symbols 1, 2 or 3 to inspect 60, 24 or 60 measured reference tones. These are broadcast pilots only. This view does not measure full-band CSI-RS or MIMO feedback.

Hover, tap or use the arrow keys to inspect normalized I/Q, relative magnitude and phase. The reference is the RMS magnitude of the measured tones in the selected estimate. Receiver timing and oscillator offsets affect phase across snapshots.

## Sources and licenses

This adaptation of [ESPARGOS ESP-WebSDR](https://github.com/ESPARGOS/esp-web-sdr/tree/6995ed78915a034be54be68abf986d608d7624c4) by Florian Euchner and Zoltan Doczi is distributed under [GPL-3.0-or-later](LICENSE). Changes made on 22 December 2026 include the C5 CSI and NR modes, direct browser streaming controls, in-memory connection handling and site integration. The WCH 1a86:55d3 connection skips explicit reset signals. The firmware installer is separate. The bundled Carlito font retains the SIL Open Font License in [fonts.css](fonts.css).

The receive-only WebAssembly module uses [HeroesLament’s nrwave](https://github.com/HeroesLament/newmodem/tree/68d3b533c653906fca58b8353e505f27dad5e092) under the [MIT license](decoder/LICENSE-newmodem.txt), with [OCUDU table notices](decoder/OCUDU-BSD-3-Clause-Open-MPI.txt). The C5 adapter and broadcast pilot estimator are in [decoder/src](decoder/src). They do not register with cellular networks. For signal formats see [IEEE 802.11a, clause 17.3.3](https://labs.ece.uw.edu/funlab/802/802.11a-1999.pdf#page=21) and [3GPP TS 38.211, section 7.4.3.1](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.05.00_60/ts_138211v180500p.pdf#page=148).

## Build and test

The static site includes the compiled receiver. Rebuild with Rust 1.100.1, the wasm32-unknown-unknown target, Git, Bash, Python 3 and tar. The script fetches the pinned nrwave source or accepts the path to an existing Git checkout containing that revision.

```sh
rustup target add wasm32-unknown-unknown
./decoder/build.sh
```

From the site root run `node --test tests/esp-web-sdr/*.test.mjs`. Serve the site on localhost port 8000, then run `python3 tests/esp-web-sdr/stream.py` with Playwright and Chrome installed. The browser test uses a simulated serial device, checks the stream and reconnection behavior, and verifies that another tab receives no measurements.
