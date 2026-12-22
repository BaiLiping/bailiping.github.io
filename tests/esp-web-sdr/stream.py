"""Test the complete serial path with generated input. No hardware is opened."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys, time

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/esp-web-sdr/"
tests = Path(__file__).resolve().parent
stim = (tests / "wifi-csi.test.mjs").read_text()
stim = stim[stim.index("const pilots") : stim.index("test('52")]
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", headless=True)
    ctx = b.new_context(viewport={"width": 1440, "height": 1000})
    ctx.add_init_script(path=tests / "serial-test.js")
    ctx.add_init_script(
        script="(()=>{" + stim + "; window.testTraining=()=>waveform(-24000,0.37)})()"
    )
    errs = []
    requests = []
    ctx.on("request", lambda r: requests.append((r.method, r.url)))
    ctx.on("response", lambda r: errs.append(r.url) if r.status >= 400 else None)
    p = ctx.new_page()
    p.on(
        "console",
        lambda m: errs.append(m.text) if m.type in ("error", "warning") else None,
    )
    p.on("pageerror", lambda e: errs.append(str(e)))
    p.set_default_timeout(6000)

    def wait(test):
        try:
            until = time.monotonic() + 7
            while not p.evaluate("!!(" + test + ")"):
                if time.monotonic() > until:
                    raise RuntimeError("timeout")
                p.wait_for_timeout(40)
        except Exception:
            print(
                "Failure",
                test,
                p.evaluate(
                    "[mockUSB.commands.slice(-15),$('status').innerText,$('errorText').textContent,connected,paused,radio.failed?.message]"
                ),
                errs,
            )
            raise

    p.goto(url)
    assert p.evaluate(
        "!mockUSB.open && !mockUSB.approvals && !latest && $('status').innerText==='Disconnected'"
    )
    p.locator("#connect").click()
    wait(
        "specLast?.frame>9 && waterHist.length>=8 && connected && !paused && $('empty').hidden"
    )
    start = p.evaluate("specLast.frame")
    wait("specLast.frame>" + str(start + 7))
    assert p.evaluate(
        "mockUSB.approvals===1 && radio.spectrumCrcErrors===0 && latest.fft==2048 && $('status').textContent==='Receiving' && $('choosePort').disabled"
    )
    print(
        "PASS: C5 negotiation, on-chip spectra, updating waterfall, CRC, one approval",
        flush=True,
    )
    second = ctx.new_page()
    second.goto(url)
    assert second.evaluate(
        "!mockUSB.open && !mockUSB.approvals && !latest && !connected && !waterHist.length"
    )
    second.close()
    assert p.evaluate("connected && mockUSB.open")
    p.locator("#pause").click()
    wait("paused && !running")
    frame = p.evaluate("specLast.frame")
    p.wait_for_timeout(175)
    assert p.evaluate("specLast.frame") == frame
    p.locator("#pause").click()
    wait(
        "!paused && running && mockUSB.commands.filter(c=>c.startsWith('SPEC ')).length===2"
    )
    p.locator("#wifiPreset").click()
    wait(
        "!$('csiChart').hidden && !$('csiPanel').hidden && $('csiChart').ariaValueMax==='52' && latest.crc_ok"
    )
    assert p.evaluate(
        "$('csiReadout').innerText.includes('kHz') && !spectrumMode && latest.rate===20000000"
    )
    print(
        "PASS: second tab isolated, pause/resume, 52 Wi-Fi CSI estimates via real serial decoder",
        flush=True,
    )
    p.locator("#nrPreset").click()
    wait(
        "!$('nrPanel').hidden && $('nrBursts').textContent.includes('verified') && latest.rate===10000000"
    )
    assert p.evaluate(
        "$('nrBursts').textContent.startsWith('0 verified') && $('csiChart').hidden"
    )
    p.locator("#pause").click()
    wait("paused && !running")
    p.evaluate("mockUSB.unplug()")
    wait("!mockUSB.open && !connected && !radio.port && !connectionBusy")
    assert p.evaluate(
        "!latest && !waterHist.length && !radio.last && $('csiPanel').hidden && $('nrPanel').hidden && !$('empty').hidden"
    )
    p.evaluate("mockUSB.plug()")
    wait("connected && mockUSB.open && waterHist.length>4")
    assert p.evaluate("mockUSB.approvals===1 && !paused")
    p.locator("#connect").click()
    wait("!mockUSB.open && !connected && !radio.port && !connectionBusy")
    assert p.evaluate(
        "!latest && !waterHist.length && !radio.last && mockUSB.commands.at(-1)==='RELEASE'"
    )
    p.evaluate("mockUSB.plug()")
    p.wait_for_timeout(750)
    assert p.evaluate(
        "!mockUSB.open && !connected && !$('empty').hidden && $('status').textContent==='Disconnected'"
    )
    assert p.evaluate(
        "!localStorage.length && !sessionStorage.length && !radio.queued && !radio.last"
    )
    assert all(
        method == "GET" and addr.startswith(url) for method, addr in requests
    ), requests
    assert not errs, errs
    print(
        "PASS: 5G decoder, no false PBCH on silence, removal while paused, replug, manual release, no uploads or storage",
        flush=True,
    )
    b.close()
