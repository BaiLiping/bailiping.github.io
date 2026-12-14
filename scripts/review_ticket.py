#!/usr/bin/env python3
"""Check a live public listing against the fixed trip before publishing a price."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from watch_api import Reviewer, choice, record

MONITOR = Path(__file__).resolve().parents[1] / "tools/ticket-price-monitor"
# Google displays the operating numbers on the two Lufthansa codeshares.
CODESHARES = {"UA 9446": "LH 2433", "UA 9530": "LH 818"}
US = "Local price subject to United States regulations"
FEES = "Prices include required taxes + fees for 1 adult."
FARE = re.compile(r"Continue to book with United, ([A-Za-z ]{1,60}) for ([1-9][0-9,]*) US dollars")
TASK = """Choose the one offer for a single adult's entire round trip sold directly by United
under United States regulations in USD, Basic Economy, required taxes and fees included.
Use the actual booking option label. Ignore other markets even when their price is shown in USD.
Exclude separate tickets, other cabins, upgrades, extras and bag charges. Return its ref only.
Choose none if the evidence is missing, ambiguous or inconsistent."""


def operating_trip(itinerary):
    return {direction: [dict(leg, operating_flight=CODESHARES.get(leg["flight"], leg["flight"]))
                        for leg in itinerary[direction]] for direction in ("outbound", "return")}


def matches_trip(summary, trip):
    """Match the displayed directions, dates, airport pairs and operating numbers in order."""
    text = summary.replace("\xa0", " ").replace("\u202f", " ")
    if not re.search(r"Round trip\s*Economy\s+1 passenger\b", text):
        return False
    parts = re.split(r"\n(?:Departing|Returning) flight\n", text)
    if len(parts) != 3:
        return False
    for part, direction in zip(parts[1:], ("outbound", "return")):
        legs = trip[direction]
        start = datetime.fromisoformat(legs[0]["departure"]).date()
        if part.splitlines()[0].strip() != f"{start:%a, %b} {start.day}":
            return False
        stops = re.findall(r"^\d{1,2}:\d{2} [AP]M(?:\+(\d+))?[^\n]*?\(([A-Z]{3})\)$", part, re.M)
        codes = re.findall(r"(LH|UA)\s*(\d{1,4})$", part, re.M)
        if len(stops) != len(legs) * 2 or len(codes) != len(legs) or part.count("\nEconomy\n") != len(legs):
            return False
        for i, leg in enumerate(legs):
            (day_offset, origin), (_, destination) = stops[i * 2:i * 2 + 2]
            if ((origin, destination) != (leg["from"], leg["to"]) or
                    (start + timedelta(days=int(day_offset or 0))).isoformat() != leg["departure"][:10] or
                    " ".join(codes[i]) != leg["operating_flight"]):
                return False
    return True


def offers_from(groups):
    """Only pass short public market/brand labels, never page text or session data."""
    offers = {}
    for group in groups:
        text = group["text"].replace("\xa0", " ")
        markets = re.findall(r"^Local price subject to [A-Za-z ]{1,40} regulations$", text, re.M)
        if (len(markets) != 1 or text.count("Book with ") != 1 or
                not text.startswith("Book with UnitedAirline\n") or
                re.search(r"separate tickets|split tickets|self.transfer", text, re.I)):
            continue
        for label in group["labels"]:
            match = FARE.fullmatch(label)
            if not match:
                continue
            brand, amount = match.groups()
            price = int(amount.replace(",", ""))
            # The accessible booking label and the visible fare must agree.
            if not 0 < price < 100000 or not re.search(
                    rf"^{re.escape(brand)}(?: or similar)?\n\$(?:{price}|{price:,})$", text, re.M):
                continue
            offers[f"offer{len(offers) + 1}"] = {"market": markets[0], "label": label, "price": price}
    return offers


def select_fare(listing, trip, api):
    if not matches_trip(listing["summary"], trip) or not listing["fees"].startswith(FEES):
        return "error", None, False
    offers = offers_from(listing["groups"])
    if not offers or len(offers) > 20:
        return "error", None, False
    eligible = [ref for ref, offer in offers.items() if offer["market"] == US
                and FARE.fullmatch(offer["label"])[1] == "Basic Economy"]
    if len(eligible) != 1:
        return "no_match", None, False
    result = api.request("united_ticket", TASK, {"trip": "Round trip", "terms": FEES, "offers": offers},
                         record(ref=choice(*offers, "none")), output=120)
    # The model can only select a source row. Never accept a generated number.
    if result is not None and result != {"ref": eligible[0]}:
        return "error", None, False
    return "listed", offers[eligible[0]]["price"], result is not None


def collect(trip):
    # The browser runs as a separate process with no API keys.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "RUNNER_TEMP", "LD_LIBRARY_PATH") if k in os.environ}
    raw = subprocess.run([sys.executable, MONITOR / "google-flights-lookup.py"],
                         input=json.dumps(trip), stdout=subprocess.PIPE, text=True,
                         check=True, timeout=115, env=env)
    return json.loads(raw.stdout)


def main():
    data = json.loads((MONITOR / "data.json").read_text())
    trip = operating_trip(data["itinerary"])
    if datetime.now(timezone.utc) >= datetime.fromisoformat(data["itinerary"]["departure_at"]):
        raise SystemExit("Monitoring has ended.")
    result = dict(status="error", price=None, searches=1, reviewed=False)
    try:
        listing = collect(trip)
        api = Reviewer(budget=0.005, max_calls=1, seconds=45)
        status, price, reviewed = select_fare(listing, trip, api)
        print(f"Ticket review: {api.summary()}", file=sys.stderr)
        if status == "listed" and not reviewed:
            print("::warning::Using the independently matched listing without API review.", file=sys.stderr)
        result.update(status=status, price=price, reviewed=reviewed)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        print(f"The live listing could not be verified ({type(error).__name__}).", file=sys.stderr)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
