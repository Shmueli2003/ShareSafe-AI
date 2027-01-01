"""Run every reconstruction route on what the attacker sees.

Routes run in the fixed order of contracts.ROUTE_ORDER and each returns its
guesses best first, so the first Guess for a mask is the attacker's first guess.
Never reads ground truth (rule 1).
"""

from __future__ import annotations

from collections.abc import Sequence

from sharesafe.attack.routes.address import AddressRoute
from sharesafe.attack.routes.full_name import FullNameRoute
from sharesafe.attack.routes.id_check_digit import IdCheckDigitRoute
from sharesafe.attack.routes.phone_link import PhoneLinkRoute
from sharesafe.contracts import AttackerView, Guess, Route

ROUTES: tuple[Route, ...] = (IdCheckDigitRoute(), FullNameRoute(), PhoneLinkRoute(), AddressRoute())


def run_attack(view: AttackerView, routes: Sequence[Route] = ROUTES) -> list[Guess]:
    guesses: list[Guess] = []
    for route in routes:
        guesses.extend(route.run(view))
    return guesses
