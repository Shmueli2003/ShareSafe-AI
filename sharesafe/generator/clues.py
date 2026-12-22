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

from sharesafe.generator.fake_data import SURNAMES, FakeOrder

VARIANTS = ("clean", "id_clue", "id_control", "name_clue", "name_control", "demo", "demo_control")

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


def _clues(specs, is_real: bool) -> tuple[PlantedClue, ...]:
    return tuple(PlantedClue(*spec, is_real=is_real) for spec in specs)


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
