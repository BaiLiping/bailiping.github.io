#!/usr/bin/env python3
"""Read the public Google Flights listing. No login, checkout or API credentials."""
from __future__ import annotations

import json
import re
import sys
from urllib.parse import parse_qs, urlsplit

from fli.search._proto import LegSpec, encode_tfs_payload, encode_tfs_segment
from playwright.sync_api import sync_playwright


def booking_url(itinerary):
    # The route search often inlines zero options. Link directly to the six
    # operating flights, using just the public itinerary (no session token).
    segments = b""
    for direction in ("outbound", "return"):
        legs = itinerary[direction]
        selection = []
        for leg in legs:
            carrier, number = leg["operating_flight"].split()
            selection.append(LegSpec(origin=leg["from"], dep_date=leg["departure"][:10],
                                     dest=leg["to"], airline=carrier, flight_number=number))
        segments += encode_tfs_segment([legs[0]["from"]], [legs[-1]["to"]],
                                       legs[0]["departure"][:10], legs=selection)
    tfs = encode_tfs_payload(segments, is_one_way=False, passengers=[1], seat=1)
    return f"https://www.google.com/travel/flights/booking?tfs={tfs}&hl=en&gl=US&curr=USD"


def read_listing(page, url):
    page.set_default_timeout(20000)
    # The fare cards can load well before the document finishes loading.
    # Wait for the booking controls themselves on slow hosted connections.
    response = page.goto(url, wait_until="commit", timeout=30000)
    if not response or not response.ok:
        raise ValueError("Booking page request failed")
    if urlsplit(page.url).hostname == "consent.google.com":
        page.get_by_role("button", name="Reject all", exact=True).click()
    page.get_by_text("Booking options", exact=True).first.wait_for(timeout=60000)
    print("Booking options loaded.", file=sys.stderr)
    details = page.get_by_role("button", name=re.compile(r"^Flight details\."))
    details.nth(1).wait_for()
    if details.count() != 2:
        raise ValueError("Unexpected number of directions")
    for button in details.all():
        if button.get_attribute("aria-expanded") == "false":
            button.click()
    page.get_by_text(re.compile(r"Prices include required taxes")).first.wait_for()

    # Expand only United fare lists, never the buttons that leave for checkout.
    for button in page.get_by_role("button", name=re.compile(r"^View fare options.* on United$")).all():
        button.click()
    page.get_by_role("button", name=re.compile("^Continue to book with United,")).first.wait_for()
    current = urlsplit(page.url)
    if (current.scheme, current.netloc, current.path) != ("https", "www.google.com", "/travel/flights/booking"):
        raise ValueError("Unexpected source")
    if parse_qs(current.query).get("tfs") != parse_qs(urlsplit(url).query)["tfs"]:
        raise ValueError("Selection changed")
    # Keep each button label with its own sales market, even when a cheaper
    # foreign offer in converted USD appears above the US one.
    groups = page.get_by_role("button", name=re.compile("^Continue to book with United,")).evaluate_all("""
        buttons => [...new Set(buttons.map(button => {
          let node = button.parentElement;
          while (node && !node.innerText.includes('Book with United')) node = node.parentElement;
          return node;
        }).filter(Boolean))].map(group => ({
          text: group.innerText,
          labels: [...group.querySelectorAll('button[aria-label]')]
            .filter(b => b.getClientRects().length && b.ariaLabel.startsWith('Continue to book with United,'))
            .map(b => b.ariaLabel)
        }))
    """)
    body = page.locator("body").inner_text()
    summary = body.split("Itinerary summary", 1)[-1].split("Booking options", 1)[0]
    fees = next((line for line in body.splitlines() if line.startswith("Prices include required taxes")), "")
    return {"summary": summary, "fees": fees, "groups": groups}


if __name__ == "__main__":
    try:
        url = booking_url(json.load(sys.stdin))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                page = browser.new_page(locale="en-US", viewport={"width": 1440, "height": 1000})
                listing = read_listing(page, url)
            finally:
                browser.close()
        print(json.dumps(listing))
    except Exception as error:
        # Never log a provider response or the URL of a browser session.
        print(f"Google Flights did not return a usable booking page ({type(error).__name__}).", file=sys.stderr)
        sys.exit(1)
