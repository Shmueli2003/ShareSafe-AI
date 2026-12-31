"""Plant clues and control cases in a fake order (task #4).

A variant turns a clean order into one of the screenshot types of the
prototype card:
- "clean":      no clue (the order as fake_order makes it).
- "id_clue":    real clue for route (a): the customer number is the first 8
                digits of the ID, so the check digit rebuilds the hidden ID.
- "id_control": control case for route (a): the customer number has 8 digits,
                looks like the same kind of clue, but is unrelated to the ID,
                so the attacker's guess is wrong.
- "name_clue":  real clue for route (b): the greeting gives the first name and
                the username "@first.lastNN" gives the surname.
- "name_control": control case for route (b): the same greeting, but the
                username carries another surname, so the full-name guess is wrong.
- "demo":       the canonical demo screenshot of the prototype card: Dana Cohen,
                customer number 12345678 (ID 123456782) and @dana.cohen84, so
                both routes succeed on one image.
- "demo_control": the canonical control case of the demo (step 5): customer
                number 48151623, unrelated to the ID, so route (a) guesses
                481516235 and is wrong.

On the delivery update (templates/delivery_update.html), which has no ID:
- "phone_clue":    real clue for route (c): the message says to which number an SMS
                   was sent, in the international form; it is the hidden phone.
- "phone_control": control case: a WhatsApp link to the shop's service number.
- "address_clue":  real clue for route (d): the status says where the courier is
                   going, which is the hidden address.
- "address_control": control case: the status names a pick-up point.
- "delivery_demo": name, phone and address clues on one image (Dana Cohen).

is_real tells whether the clue, used by its route, really rebuilds the hidden
field. In a control case every clue of the route is marked False (in
name_control the greeting is a true first name, but the full-name guess that
needs it is still wrong).

Each planted clue is recorded for the label file (field types here; the
builder turns them into field ids once the page is rendered).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from sharesafe.generator.fake_data import CITIES, STREETS, SURNAMES, FakeOrder, fake_phone

VARIANTS = ("clean", "id_clue", "id_control", "name_clue", "name_control", "demo", "demo_control",
            "phone_clue", "phone_control", "address_clue", "address_control", "delivery_demo")

@dataclass(frozen=True)
class PlantedClue:
    field_type: str   # the visible field that holds the clue
    target_type: str  # the hidden field it may rebuild
    route: str
    is_real: bool     # True: planted real clue; False: control case


DEMO_CONTROL_NUMBER = "48151623"  # the prototype card's control: completes to 481516235

# (visible clue field, hidden target field, route)
ID_CLUE = ("customer_number", "national_id", "id_check_digit")
NAME_CLUES = (("greeting", "full_name", "full_name"), ("username", "full_name", "full_name"))
PHONE_CLUE = ("link", "phone", "phone_link")
ADDRESS_CLUE = ("free_text", "address", "address")


def _clues(specs, is_real: bool) -> tuple[PlantedClue, ...]:
    return tuple(PlantedClue(*spec, is_real=is_real) for spec in specs)


def whatsapp_link(phone: str) -> str:
    """"052-7654321" -> "wa.me/972527654321"."""
    return "wa.me/972" + phone.replace("-", "")[1:]


def sms_line(order: FakeOrder) -> dict[str, str]:
    """The line of an automatic message that repeats the customer's own number: "+972-52-7654321"."""
    return {"link": f"+972-{order.phone[1:]}", "link_label": "עדכון ב-SMS", "link_title": "עדכונים על המשלוח"}


def plant(order: FakeOrder, variant: str, seed: int) -> tuple[FakeOrder, tuple[PlantedClue, ...], str]:
    """Return (order with the clue, its clues, kind) for one variant."""
    if variant == "clean":
        return order, (), "clean"

    if variant == "id_clue":
        return replace(order, customer_number=order.national_id[:8]), _clues([ID_CLUE], True), "real_clue"

    if variant == "id_control":
        # Any 8 digits other than the ID's first 8 complete to a different valid
        # ID (the check digit is unique), so the attacker's guess must be wrong.
        rng = random.Random(seed * 1000 + 1)  # its own stream: the rest of the order is unchanged
        number = order.national_id[:8]
        while number == order.national_id[:8]:
            number = f"{rng.randrange(10**8):08d}"
        return replace(order, customer_number=number), _clues([ID_CLUE], False), "control"

    if variant == "name_clue":
        rng = random.Random(seed * 1000 + 2)
        username = f"@{order.first_name_en}.{order.surname_en}{rng.randrange(10, 100)}"
        return replace(order, username=username), _clues(NAME_CLUES, True), "real_clue"

    if variant == "name_control":
        # A surname from the same list, but not the customer's: the attacker
        # rebuilds a full name that looks right and is wrong.
        rng = random.Random(seed * 1000 + 3)
        other_en = rng.choice([en for _, en in SURNAMES if en != order.surname_en])
        username = f"@{order.first_name_en}.{other_en}{rng.randrange(10, 100)}"
        return replace(order, username=username), _clues(NAME_CLUES, False), "control"

    if variant == "phone_clue":
        return replace(order, **sms_line(order)), \
            _clues([PHONE_CLUE], True), "real_clue"

    if variant == "phone_control":
        rng = random.Random(seed * 1000 + 4)
        shop = order.phone
        while shop == order.phone:
            shop = fake_phone(rng)
        return replace(order, link=whatsapp_link(shop), link_title="שירות הלקוחות בוואטסאפ"), \
            _clues([PHONE_CLUE], False), "control"

    if variant == "address_clue":
        return replace(order, order_status="השליח בדרך", status_detail=f"ל{order.address}"), \
            _clues([ADDRESS_CLUE], True), "real_clue"

    if variant == "address_control":
        rng = random.Random(seed * 1000 + 5)
        pickup = order.address
        while pickup == order.address:
            pickup = f"{rng.choice(STREETS)} {rng.randrange(1, 151)}, {rng.choice(CITIES)}"
        return replace(order, order_status="ממתינה לאיסוף", status_detail=f"ב{pickup}"), \
            _clues([ADDRESS_CLUE], False), "control"

    if variant == "delivery_demo":
        demo = replace(order, first_name="דנה", first_name_en="dana", surname="כהן", surname_en="cohen",
                       username="@dana.cohen84", phone="052-7654321", address="הרצל 25, באר שבע",
                       order_status="השליח בדרך", status_detail="להרצל 25, באר שבע")
        return replace(demo, **sms_line(demo)), _clues([*NAME_CLUES, PHONE_CLUE, ADDRESS_CLUE], True), "real_clue"

    if variant == "demo":
        demo = replace(order, first_name="דנה", first_name_en="dana", surname="כהן", surname_en="cohen",
                       national_id="123456782", customer_number="12345678",
                       username="@dana.cohen84", email="dana.cohen84@example.com")
        return demo, _clues([ID_CLUE, *NAME_CLUES], True), "real_clue"

    if variant == "demo_control":
        if order.national_id.startswith(DEMO_CONTROL_NUMBER):  # practically never; keeps the case a control
            raise ValueError(f"seed {seed}: the ID starts with {DEMO_CONTROL_NUMBER}; pick another seed")
        return replace(order, customer_number=DEMO_CONTROL_NUMBER), _clues([ID_CLUE], False), "control"

    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
