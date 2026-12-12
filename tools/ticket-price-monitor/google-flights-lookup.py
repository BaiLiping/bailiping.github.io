#!/usr/bin/env python3
"""Look up the round-trip price of the monitored itinerary on Google Flights.

Uses the open-source `fli` reader (PyPI package `flights`, pinned in the workflow),
which reads Google Flights' public search results without an account or key.
It is unofficial, so a change on Google's side can break it; every failure is
reported as an `error` result rather than a price.

Prints one JSON object: {"status": "listed"|"no_match"|"error", "price": number|null,
"searches": int, "note": str}. Never prints response bodies.
"""
from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

TIME_TOLERANCE = timedelta(minutes=90)


def flight_code(text: str) -> tuple[str, str]:
    compact = text.replace(" ", "").upper()
    return compact[:2], compact[2:].lstrip("0")


def leg_matches(leg, expected: dict) -> bool:
    """Same airports and local date; same flight number or (codeshare) same departure time."""
    if leg.departure_airport.name != expected["from"] or leg.arrival_airport.name != expected["to"]:
        return False
    want = datetime.fromisoformat(expected["departure"]).replace(tzinfo=None)
    got = leg.departure_datetime.replace(tzinfo=None)
    if got.date() != want.date():
        return False
    carrier, number = flight_code(expected["flight"])
    same_number = leg.airline.name.lstrip("_") == carrier and str(leg.flight_number).lstrip("0") == number
    return same_number or abs(got - want) <= TIME_TOLERANCE


def find(rows, expected: list[dict]):
    for row in rows or []:
        if len(row.legs) == len(expected) and all(leg_matches(l, e) for l, e in zip(row.legs, expected)):
            return row
    return None


def describe(rows, limit: int = 8) -> None:
    """Log the listed itineraries (flight numbers and local times only) to help diagnose a miss."""
    rows = list(rows or [])
    print(f"Google Flights listed {len(rows)} itineraries.", file=sys.stderr)
    for row in rows[:limit]:
        legs = ", ".join(
            f"{leg.airline.name.lstrip('_')}{leg.flight_number} {leg.departure_airport.name}-{leg.arrival_airport.name} "
            f"{leg.departure_datetime:%m-%d %H:%M}" for leg in row.legs)
        print(f"  {legs} | {row.price}", file=sys.stderr)


def hours(expected: dict) -> tuple[int, int]:
    """A two-hour departure window around the monitored local departure time."""
    hour = datetime.fromisoformat(expected["departure"]).hour
    return max(hour - 1, 0), min(hour + 2, 23)


def lookup(itinerary: dict, search=None) -> dict:
    from fli.models import (Airline, Airport, FlightSearchFilters, FlightSegment, LayoverRestrictions, MaxStops,
                            PassengerInfo, SeatType, SortBy, TimeRestrictions)
    from fli.models.google_flights.base import TripType
    from fli.search import SearchFlights

    out, back = itinerary["outbound"], itinerary["return"]
    filters = FlightSearchFilters(
        trip_type=TripType.ROUND_TRIP,
        passenger_info=PassengerInfo(adults=1),
        flight_segments=[
            FlightSegment(departure_airport=[[Airport[out[0]["from"]], 0]], arrival_airport=[[Airport[out[-1]["to"]], 0]],
                          travel_date=out[0]["departure"][:10],
                          time_restrictions=TimeRestrictions(earliest_departure=hours(out[0])[0], latest_departure=hours(out[0])[1])),
            FlightSegment(departure_airport=[[Airport[back[0]["from"]], 0]], arrival_airport=[[Airport[back[-1]["to"]], 0]],
                          travel_date=back[0]["departure"][:10],
                          time_restrictions=TimeRestrictions(earliest_departure=hours(back[0])[0], latest_departure=hours(back[0])[1])),
        ],
        seat_type=SeatType.ECONOMY,
        stops=MaxStops.TWO_OR_FEWER_STOPS,
        sort_by=SortBy.CHEAPEST,
        airlines=sorted({Airline[flight_code(leg["flight"])[0]] for leg in out + back} | {Airline.LH}, key=lambda a: a.name),
        layover_restrictions=LayoverRestrictions(airports=sorted(
            {Airport[leg["to"]] for leg in out[:-1] + back[:-1]}, key=lambda a: a.name)),
    )
    search = search or SearchFlights()
    locale = dict(currency="USD", language="en", country="US")
    try:
        rows = search._fetch_flights(filters, capture_session=True, **locale)
    except Exception as error:
        print(f"Narrowed search failed: {type(error).__name__}", file=sys.stderr)
        rows = None
    if not rows:  # the narrowed search can come back empty; try the plain route search
        print("The narrowed search listed nothing; trying the plain route search.", file=sys.stderr)
        broad = deepcopy(filters)
        broad.airlines = None
        broad.layover_restrictions = None
        for segment in broad.flight_segments:
            segment.time_restrictions = None
        rows = search._fetch_flights(broad, capture_session=True, **locale)
        filters = broad
        if not rows:  # diagnose: does a one-way search on the same route list anything?
            one_way = deepcopy(broad)
            one_way.trip_type = TripType.ONE_WAY
            one_way.flight_segments = one_way.flight_segments[:1]
            probes = [("same route, one way", None, None, None)]
            week = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
            probes += [("same route, any stops", None, None, MaxStops.ANY), ("same route next week", None, week, None),
                       ("GOT-SFO same day", Airport.SFO, None, None), ("GOT-MUC next week", Airport.MUC, week, None)]
            for label, to, when, stops in probes:
                probe_filters = deepcopy(one_way)
                if to is not None:
                    probe_filters.flight_segments[0].arrival_airport = [[to, 0]]
                if when is not None:
                    probe_filters.flight_segments[0].travel_date = when
                if stops is not None:
                    probe_filters.stops = stops
                try:
                    probe = search._fetch_flights(probe_filters, capture_session=False, **locale)
                    print(f"Probe ({label}) listed {len(probe or [])} itineraries.", file=sys.stderr)
                except Exception as error:
                    print(f"Probe ({label}) failed: {type(error).__name__}", file=sys.stderr)
    outbound = find(rows, out)
    if outbound is None:
        describe(rows)
        return {"status": "no_match", "price": None, "searches": 1, "note": "The outbound flights were not listed."}
    pinned = deepcopy(filters)
    pinned.flight_segments[0].selected_flight = outbound
    rows = search._fetch_flights(pinned, capture_session=False, **locale)
    inbound = find(rows, back)
    if inbound is None:
        describe(rows)
        return {"status": "no_match", "price": None, "searches": 2, "note": "The return flights were not listed with this outbound."}
    price = inbound.price
    currency = (inbound.currency or "USD").upper()
    if currency != "USD" or not isinstance(price, (int, float)) or not 0 < price < 100000:
        return {"status": "no_match", "price": None, "searches": 2, "note": "No USD round-trip price was listed."}
    return {"status": "listed", "price": round(float(price), 2), "searches": 2, "note": "Round-trip price listed for all six flights."}


def main() -> int:
    import logging
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="reader: %(message)s")
    data = json.loads((Path(__file__).parent / "data.json").read_text())
    try:
        result = lookup(data["itinerary"])
    except Exception as error:  # report, never crash without a result
        print(f"reader error: {type(error).__name__}: {str(error)[:300]}", file=sys.stderr)
        result = {"status": "error", "price": None, "searches": 0, "note": f"Google Flights lookup failed ({type(error).__name__})."}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
