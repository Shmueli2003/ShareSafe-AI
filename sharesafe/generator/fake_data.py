"""Fake personal details for synthetic screenshots (task #2).

Everything here is invented (no real personal data): names are random combinations
of common first names and surnames, IDs are random digits completed with a
valid check digit, phones are random numbers in real Israeli mobile prefixes,
emails use the reserved domain example.com, and addresses combine public
street and city names with a random house number.

All randomness comes from one random.Random(seed), so the same seed always
gives the same order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

# (Hebrew, English spelling). The English spelling builds emails and usernames.
FIRST_NAMES = (
    ("דנה", "dana"), ("נועה", "noa"), ("מיכל", "michal"), ("יעל", "yael"),
    ("תמר", "tamar"), ("שירה", "shira"), ("מאיה", "maya"), ("רותם", "rotem"),
    ("אורי", "ori"), ("יוסי", "yossi"), ("דניאל", "daniel"), ("איתי", "itay"),
    ("עומר", "omer"), ("רון", "ron"), ("נועם", "noam"), ("עידו", "ido"),
)
SURNAMES = (
    ("כהן", "cohen"), ("לוי", "levi"), ("מזרחי", "mizrahi"), ("פרץ", "peretz"),
    ("ביטון", "biton"), ("דהן", "dahan"), ("אברהם", "avraham"), ("פרידמן", "friedman"),
    ("אזולאי", "azulay"), ("שפירא", "shapira"), ("גבאי", "gabay"), ("אוחיון", "ohayon"),
)
# Public street and city names; the house number is random, so no real address is used.
STREETS = ("הרצל", "רוטשילד", "בן גוריון", "ויצמן", "הנביאים", "אלנבי", "ביאליק", "סוקולוב")
CITIES = ("באר שבע", "תל אביב-יפו", "חיפה", "ירושלים", "נתניה", "אשדוד", "ראשון לציון", "פתח תקווה")
MOBILE_PREFIXES = ("050", "052", "053", "054", "055", "058")
ORDER_STATUSES = ("נשלחה", "בהכנה", "נמסרה", "ממתינה לאיסוף")
# Usernames for orders without a name clue: words, not names, so they reveal nothing.
NEUTRAL_HANDLES = ("sunflower", "bluebird", "coffeelover", "nightowl", "greenleaf", "starlight")


def id_check_digit(first8: str) -> str:
    """The 9th digit that makes an Israeli ID valid (check-digit algorithm).

    Weights alternate 1, 2, 1, 2, ... ; a product above 9 has 9 subtracted
    (the same as summing its digits). The full 9 digits must sum to 0 mod 10.
    """
    if len(first8) != 8 or not first8.isdigit():
        raise ValueError(f"need exactly 8 digits: {first8!r}")
    total = 0
    for i, ch in enumerate(first8):
        p = int(ch) * (1 if i % 2 == 0 else 2)
        total += p - 9 if p > 9 else p
    # The 9th digit has weight 1, so it must bring the total to a multiple of 10.
    return str((10 - total % 10) % 10)


def fake_national_id(rng: random.Random) -> str:
    first8 = "".join(rng.choice("0123456789") for _ in range(8))
    return first8 + id_check_digit(first8)


def fake_phone(rng: random.Random) -> str:
    """Mobile number in the format the routes output: 05X-XXXXXXX."""
    return f"{rng.choice(MOBILE_PREFIXES)}-{rng.randrange(10**7):07d}"


@dataclass(frozen=True)
class FakeOrder:
    """All the details shown on one order confirmation."""
    first_name: str        # Hebrew
    surname: str           # Hebrew
    first_name_en: str
    surname_en: str
    national_id: str       # 9 digits, valid check digit
    customer_number: str
    username: str          # starts with "@"
    phone: str
    email: str
    address: str
    order_number: str
    order_date: str        # dd.mm.yyyy
    order_status: str
    # Shown only on the delivery update (task #17); without a clue they reveal nothing.
    link: str = "example.com/track"
    link_label: str = "קישור"
    link_title: str = "מעקב אחרי המשלוח"
    status_detail: str = "תוך 3 ימי עסקים"

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.surname}"

    @property
    def greeting(self) -> str:
        return f"שלום {self.first_name}"


def fake_order(seed: int) -> FakeOrder:
    """A "clean" order: no visible detail can rebuild a hidden one.

    The customer number has 6 digits (not 8, so it cannot be the start of the ID)
    and the username is a neutral word (no surname). Task #4 plants real clues
    and control cases on top of this.
    """
    rng = random.Random(seed)
    first_he, first_en = rng.choice(FIRST_NAMES)
    last_he, last_en = rng.choice(SURNAMES)
    number = rng.randrange(10, 100)
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
    return FakeOrder(
        first_name=first_he,
        surname=last_he,
        first_name_en=first_en,
        surname_en=last_en,
        national_id=fake_national_id(rng),
        customer_number=f"{rng.randrange(10**5, 10**6)}",
        username=f"@{rng.choice(NEUTRAL_HANDLES)}{number}",
        phone=fake_phone(rng),
        email=f"{first_en}.{last_en}{number}@example.com",
        address=f"{rng.choice(STREETS)} {rng.randrange(1, 151)}, {rng.choice(CITIES)}",
        order_number=f"{rng.randrange(10**5, 10**6)}",
        order_date=day.strftime("%d.%m.%Y"),
        order_status=rng.choice(ORDER_STATUSES),
        link=f"example.com/track/{rng.randrange(10**4, 10**5)}",
    )
