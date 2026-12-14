"""Offline checks for the public booking page and API review."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_ticket as ticket

SUMMARY = """Round tripEconomy
1 passenger
$400
Lowest total price
Departing flight
Fri, Feb 19
6:00 AMGothenburg (GOT)
7:50 AMMunich (MUC)
Economy
AircraftLH 2433
11:50 AMMunich (MUC)
2:50 PMSan Francisco (SFO)
Economy
AircraftUA 195
4:25 PMSan Francisco (SFO)
5:33 PMReno (RNO)
Economy
AircraftUA 1639
Returning flight
Fri, Mar 5
2:11 PMReno (RNO)
3:35 PMSan Francisco (SFO)
Economy
AircraftUA 2279
6:45 PMSan Francisco (SFO)
2:55 PM+1Frankfurt (FRA)
Economy
AircraftUA 926
4:15 PM+1Frankfurt (FRA)
5:55 PM+1Gothenburg (GOT)
Economy
AircraftLH 818
Change flight"""


def group(market, amount, brand="Basic Economy"):
    return {"text": f"Book with UnitedAirline\nLocal price subject to {market} regulations\n"
                    f"{brand} or similar\n${amount:,}\n1st checked bag: $150\nContinue",
            "labels": [f"Continue to book with United, {brand} for {amount} US dollars"]}


class FareTest(unittest.TestCase):
    def setUp(self):
        data = json.loads((ticket.MONITOR / "data.json").read_text())
        self.trip = ticket.operating_trip(data["itinerary"])
        self.api = Mock()
        self.api.request.return_value = {"ref": "offer2"}
        self.listing = {"summary": SUMMARY, "fees": ticket.FEES,
                        "groups": [group("Sweden", 710), group("United States", 1050),
                                   group("United States", 1200, "Economy")]}

    def select(self):
        return ticket.select_fare(self.listing, self.trip, self.api)

    def test_only_the_agreed_source_price_is_returned(self):
        self.assertEqual(self.select(), ("listed", 1050, True))
        self.api.request.assert_called_once()
        args = self.api.request.call_args.args
        self.assertEqual(args[3]["properties"]["ref"]["enum"], ["offer1", "offer2", "offer3", "none"])
        self.assertNotIn("checked bag", str(args[2]))
        self.assertNotIn("Lowest total price", str(args[2]))

    def test_disagreement_and_unsolicited_model_prices_never_become_a_quote(self):
        for result in ({"ref": "offer1"}, {"ref": "offer3"}, {"ref": "none"}, {"ref": "bogus"},
                       {"ref": "offer2", "price": 3}):
            self.api.request.return_value = result
            self.assertEqual(self.select(), ("error", None, False))

    def test_api_unavailable_keeps_unambiguous_source_and_marks_it_unreviewed(self):
        self.api.request.return_value = None
        self.assertEqual(self.select(), ("listed", 1050, False))

    def test_no_model_call_or_amount_for_the_wrong_itinerary(self):
        for previous, wrong in [("1 passenger", "2 passengers"), ("Fri, Mar 5", "Sat, Mar 6"),
                                ("4:15 PM+1", "4:15 PM"), ("MUC", "FRA"), ("LH 818", "LH 820"),
                                ("UA 926", "UA 927"), ("UA 195", "AA 195"), ("Economy", "Business"),
                                ("Round trip", "One way"), ("LH 2433", "LH 2431")]:
            self.listing["summary"] = SUMMARY.replace(previous, wrong)
            self.assertEqual(self.select(), ("error", None, False))
        self.api.request.assert_not_called()

    def test_wrong_point_of_sale_seller_brand_or_amount_cannot_win(self):
        original = deepcopy(self.listing["groups"])
        for previous, wrong in [("United States", "Sweden"), ("Basic Economy", "Premium Economy"),
                                ("Book with United", "Book with Delta"), ("$1,050", "$550"),
                                ("US dollars", "euros"), ("Continue", "Separate tickets")]:
            self.listing["groups"] = deepcopy(original)
            offer = self.listing["groups"][1]
            offer["text"] = offer["text"].replace(previous, wrong)
            offer["labels"][0] = offer["labels"][0].replace(previous, wrong)
            self.assertIsNone(self.select()[1])
        self.listing["groups"] = original + [group("United States", 985)]
        self.assertIsNone(self.select()[1])
        self.listing["groups"] = original
        self.listing["fees"] = "Optional taxes"
        self.assertIsNone(self.select()[1])
        self.api.request.assert_not_called()

    @patch.dict("os.environ", {"OPENAI_API_KEY": "fixture", "SERPAPI_KEY": "fixture"})
    @patch("review_ticket.subprocess.run")
    def test_browser_receives_neither_api_key(self, run):
        run.return_value.stdout = "{}"
        ticket.collect(self.trip)
        env = run.call_args.kwargs["env"]
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("SERPAPI_KEY", env)


if __name__ == "__main__":
    unittest.main()
