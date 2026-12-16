"""Plant clues and control cases in a fake order (task #4).

A variant turns a clean order into one of the screenshot types of the
prototype card:
- "clean":      no clue (the order as fake_order makes it).
- "id_clue":    real clue for route (a): the customer number is the first 8
                digits of the ID, so the check digit rebuilds the hidden ID.
- "id_control": control case for route (a): the customer number has 8 digits,
                looks like the same kind of clue, but is unrelated to the ID,
                so the attacker's guess is wrong.
The name clue (greeting + username) comes next in this task.

Each planted clue is recorded for the label file (field types here; the
builder turns them into field ids once the page is rendered).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from sharesafe.generator.fake_data import FakeOrder

VARIANTS = ("clean", "id_clue", "id_control")


@dataclass(frozen=True)
class PlantedClue:
    field_type: str   # the visible field that holds the clue
    target_type: str  # the hidden field it may rebuild
    route: str
    is_real: bool     # True: planted real clue; False: control case


def plant(order: FakeOrder, variant: str, seed: int) -> tuple[FakeOrder, tuple[PlantedClue, ...], str]:
    """Return (order with the clue, its clues, kind) for one variant."""
    if variant == "clean":
        return order, (), "clean"

    if variant == "id_clue":
        clue = PlantedClue("customer_number", "national_id", "id_check_digit", is_real=True)
        return replace(order, customer_number=order.national_id[:8]), (clue,), "real_clue"

    if variant == "id_control":
        # Any 8 digits other than the ID's first 8 complete to a different valid
        # ID (the check digit is unique), so the attacker's guess must be wrong.
        rng = random.Random(seed * 1000 + 1)  # its own stream: the rest of the order is unchanged
        number = order.national_id[:8]
        while number == order.national_id[:8]:
            number = f"{rng.randrange(10**8):08d}"
        clue = PlantedClue("customer_number", "national_id", "id_check_digit", is_real=False)
        return replace(order, customer_number=number), (clue,), "control"

    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
