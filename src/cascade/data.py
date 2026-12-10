"""Synthetic bank lines for three made-up businesses over 2025. Every business, merchant and person is invented."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial

YEAR = date(2025, 1, 1)
BOOKKEEPER_ERROR = 0.03  # share of lines the bookkeeper puts in the wrong account
FUEL_SWITCH = date(2025, 8, 1)  # the café stops delivering, and its fuel card becomes the owner's


@dataclass(frozen=True)
class Line:
    business: str
    day: date
    text: str  # what the bank feed shows
    amount: int  # cents, negative for money out
    merchant: str  # the clean merchant name, used only to split by merchant
    account: str | None  # the right answer; None means a person has to decide
    label: str  # what the bookkeeper picked, wrong about 3% of the time


Pick = str | Callable[[int, date, random.Random], str]


@dataclass(frozen=True)
class Merchant:
    name: str
    per_year: int  # 12 means once a month on about the same day
    low: int  # dollars
    high: int
    account: Pick
    money_in: bool = False


def by_amount(cut: int, small: str, big: str) -> Pick:
    """Same store, different account depending on the size of the bill."""
    return lambda cents, _day, _rng: big if abs(cents) >= cut * 100 else small


def coin(*accounts: str) -> Pick:
    """A coin toss: no rule or model can get these right every time."""
    return lambda _cents, _day, rng: rng.choice(accounts)


SHARED = [
    Merchant("BRIGHTLINE MOBILE", 12, 85, 95, "Phone and internet"),
    Merchant("HARBOUR HYDRO", 12, 120, 420, "Utilities"),
    Merchant("PIXELDESK", 12, 29, 29, "Software"),
    Merchant("BLUE SPRUCE INSURANCE", 12, 210, 210, "Insurance"),
    Merchant("MONTHLY SERVICE FEE", 12, 12, 12, "Bank fees"),
]

BUSINESSES: dict[str, list[Merchant]] = {
    "landscaping": SHARED
    + [
        Merchant("QUIKFUEL", 80, 40, 140, "Fuel"),
        Merchant("BIGBOX HOME CENTRE", 50, 15, 900, by_amount(150, "Small tools", "Materials")),
        Merchant("MEGAMART", 15, 20, 300, coin("Meals", "Office supplies")),
        Merchant("GREENROOTS NURSERY", 50, 80, 2500, "Materials"),
        Merchant("STONEWORKS SUPPLY", 30, 200, 4000, "Materials"),
        Merchant("RENTALL EQUIPMENT", 30, 90, 600, "Equipment rental"),
        Merchant("TORQUE AUTO", 6, 150, 1800, "Vehicle repairs"),
        Merchant("MOBILE DEPOSIT", 40, 300, 6000, "Sales", money_in=True),
    ],
    "cafe": SHARED
    + [
        Merchant("QUIKFUEL", 60, 40, 90, lambda _c, day, _r: "Delivery" if day < FUEL_SWITCH else "Owner draws"),
        Merchant("BIGBOX HOME CENTRE", 12, 15, 400, "Repairs"),
        Merchant("MEGAMART", 30, 20, 300, "Food and supplies"),
        Merchant("HILLTOP COFFEE ROASTERS", 50, 300, 1400, "Food and supplies"),
        Merchant("DAIRYFRESH DISTRIBUTION", 50, 150, 700, "Food and supplies"),
        Merchant("GOLDCREST BAKERY", 40, 100, 600, "Food and supplies"),
        Merchant("PAPERCUP PACKAGING", 12, 200, 900, "Packaging"),
        Merchant("COOLAIR REFRIGERATION", 4, 250, 2200, "Repairs"),
        Merchant("TAPPAY PAYOUT", 250, 400, 3500, "Sales", money_in=True),
        Merchant("FOODHOP PAYOUT", 50, 200, 1500, "Sales", money_in=True),
    ],
    "physio": SHARED
    + [
        Merchant("QUIKFUEL", 20, 40, 120, "Travel"),
        Merchant("BIGBOX HOME CENTRE", 8, 15, 300, "Office supplies"),
        Merchant("MEGAMART", 12, 20, 200, "Office supplies"),
        Merchant("PHYSIOSOURCE", 25, 60, 1200, "Clinic supplies"),
        Merchant("CLINICBOOK", 12, 149, 149, "Software"),
        Merchant("LINENWORKS", 26, 90, 160, "Laundry"),
        Merchant("MOVEWELL SEMINARS", 3, 300, 1500, "Training"),
        Merchant("INSUREPAY CLAIMS", 150, 80, 900, "Sales", money_in=True),
        Merchant("TAPPAY PAYOUT", 200, 100, 1800, "Sales", money_in=True),
    ],
}

# One-off shops. The name is new every time, but its last word says what it sells.
SHOP_NAMES = "ALDER ANVIL ASPEN BIRCH BRAMBLE CEDAR CLOVER CORAL DUNE EMBER FABLE FINCH GROVE HARBOR HAVEN HOLLY"
SHOP_NAMES += " IVY JUNO KESTREL LARK LINDEN MAPLE MEADOW MOSS NOVA OAK ORCHID PINE QUILL RAVEN SAGE TULIP WREN"
SHOPS = {
    "landscaping": {"HARDWARE": "Small tools", "DINER": "Meals", "PRINT": "Office supplies"},
    "cafe": {"PRODUCE": "Food and supplies", "HARDWARE": "Repairs", "DINER": "Meals"},
    "physio": {"PRINT": "Office supplies", "MEDICAL": "Clinic supplies", "DINER": "Meals"},
}
CLIENTS = "R ADEYEMI|J BOUCHARD|L CHEN|M DUBOIS|K EVANS|S FARAH|T GILL|P HANSEN|N IBRAHIM|O JOHANSSON".split("|")
CLIENTS += "Q KOWALSKI|V LAM|W MBEKI|X NOVAK|Y ORTIZ|Z PARK|A QUINN|B ROSSI|C SATO|D TANAKA".split("|")
PEOPLE = "A PATEL|B NGUYEN|C OKAFOR|D MORALES|E COHEN|F SINGH|G TREMBLAY|H KIM".split("|")
UNSURE = ("Owner draws", "Subcontractors", "Meals")  # what the bookkeeper picks for lines with no clear answer
CLIENT_PAYMENTS = {"landscaping": 90, "cafe": 0, "physio": 40}
FEED_NOISE = ("POS PURCHASE {} #{}", "{} PREAUTH", "VISA DEBIT {} ****{}", "{} {}")


def _feed_text(name: str, rng: random.Random) -> str:
    return rng.choice(FEED_NOISE).format(name, rng.randint(1000, 9999)).strip()


def _days(per_year: int, rng: random.Random) -> list[date]:
    if per_year == 12:
        day = rng.randint(1, 26)
        # A bill due on the 1st can land a day early; keep it in the year instead of sliding into 2024.
        return [max(YEAR, date(2025, m, day) + timedelta(days=rng.randint(-1, 2))) for m in range(1, 13)]
    return [_any_day(rng) for _ in range(per_year)]


def _any_day(rng: random.Random) -> date:
    return YEAR + timedelta(days=rng.randrange(365))


def _line(rng, business, accounts, day, text, cents, merchant, truth) -> Line:
    """One line with the bookkeeper's label: the truth, a guess when there is none, and a slip now and then."""
    label = truth if truth is not None else rng.choice(UNSURE)
    if rng.random() < BOOKKEEPER_ERROR:
        label = rng.choice([a for a in accounts if a != label])
    return Line(business, day, text, cents, merchant, truth, label)


def chart(business: str) -> list[str]:
    """Every account a business's lines can be put in: its merchants' accounts, its shops', and the guesses."""
    fixed = {m.account for m in BUSINESSES[business] if isinstance(m.account, str)}
    switched = {"Delivery", "Owner draws"} if business == "cafe" else set()  # the café's fuel card, before and after
    return sorted(fixed | set(SHOPS[business].values()) | set(UNSURE) | switched)


def generate(seed: int = 2025) -> list[Line]:
    """Every line of the year for all three businesses, oldest first. Same seed, same lines."""
    rng = random.Random(seed)
    lines: list[Line] = []

    for business, merchants in BUSINESSES.items():
        add = partial(_line, rng, business, chart(business))

        for m in merchants:
            for day in _days(m.per_year, rng):
                cents = rng.randint(m.low * 100, m.high * 100) * (1 if m.money_in else -1)
                truth = m.account if isinstance(m.account, str) else m.account(cents, day, rng)
                lines.append(add(day, m.name if m.money_in else _feed_text(m.name, rng), cents, m.name, truth))

        for _ in range(80):
            kind, account = rng.choice(sorted(SHOPS[business].items()))
            shop = f"{rng.choice(SHOP_NAMES.split())} {kind}"
            lines.append(add(_any_day(rng), f"TAP *{shop}", -rng.randint(800, 25000), shop, account))

        for _ in range(CLIENT_PAYMENTS[business]):
            client = rng.choice(CLIENTS)
            lines.append(add(_any_day(rng), f"E-TFR FROM {client}", rng.randint(15000, 300000), client, "Sales"))

        for _ in range(45):
            text = rng.choice((f"E-TFR TO {rng.choice(PEOPLE)}", f"CHQ {rng.randint(100, 999)}", "ATM WITHDRAWAL"))
            lines.append(add(_any_day(rng), text, -rng.randint(2000, 150000), text.split(" ")[0], None))

    lines.sort(key=lambda line: (line.day, line.business, line.text, line.amount))
    return lines
