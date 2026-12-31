"""Route (d): a hidden address that is written again in free text (task #19).

The address row is hidden, but a delivery line still says "השליח בדרך להרצל 25,
באר שבע". The attacker reads the line word by word: a house number with a real
street before it and a real city after it is an address. The names come from the
official Israeli list (data/, public knowledge; see data/README.md).

In thin fonts OCR reads ב as כ ("תל אכיב"). A name that is not in the list, but is
in it once the two letters are treated as one, gets the official spelling.

The route cannot know whose address it is. A pick-up point is written the same
way, and then the guess is simply wrong (a control case).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sharesafe.contracts import AttackerView, Guess

DATA = Path(__file__).parent / "data"
MAX_WORDS = 4  # the longest street or city name we look for

HOUSE_NUMBER = re.compile(r"[0-9]{1,3}[א-ת]?,?")   # "25", "25,", "25א"
STREET_WORD = re.compile(r"[בלמכ]?(רחוב|רח)['׳]?")   # "רחוב", "לרח'": says a street follows, not part of its name
JOINED = "בלמכ"                                      # letters written joined to the street: "להרצל" (כ: a misread ב)


@dataclass(frozen=True)
class Address:
    value: str   # "הרצל 25, באר שבע"
    start: int   # its place in the line, with a letter or a word joined to the street
    end: int


def plain(name: str) -> str:
    """The form names are compared in: no quote marks or hyphens, "שדרות" as in the official list ("שד")."""
    words = re.sub(r"[-–־]", " ", re.sub(r"[\"'׳״.,]", "", name)).split()
    return " ".join("שד" if w == "שדרות" else w for w in words)


def misread(name: str) -> str:
    """The compared form with ב and כ as one letter."""
    return plain(name).replace("ב", "כ")


@lru_cache(maxsize=None)
def official(kind: str) -> tuple[frozenset[str], dict[str, str]]:
    """The official "streets" or "cities": (compared forms, misread form -> official name)."""
    lines = (DATA / f"{kind}.txt").read_text(encoding="utf-8").splitlines()
    if kind == "cities":
        lines.append("תל אביב")  # the official name is "תל אביב - יפו"; people also write only its first part
    by_misread: dict[str, str] = {}
    for line in lines:
        by_misread.setdefault(misread(line), re.sub(r"\s*-\s*", "-", line))
    return frozenset(plain(line) for line in lines), by_misread


def known(kind: str, name: str) -> str | None:
    """The name as it was written if it is in the list; the official name if OCR misread it; else None."""
    exact, by_misread = official(kind)
    return name if plain(name) in exact else by_misread.get(misread(name))


def street_before(words: list[str]) -> tuple[int, str] | None:
    """(number of words, street) for the longest street name that ends the list of words."""
    for n in range(min(MAX_WORDS, len(words)), 0, -1):
        name = " ".join(words[-n:])
        street = known("streets", name)
        if not street and name[0] in JOINED:  # "להרצל" -> "הרצל"
            street = known("streets", name[1:])
        if street:
            return n, street
    return None


def city_after(words: list[str]) -> tuple[int, str] | None:
    """(number of words, city) for the longest city name that starts the list of words."""
    for n in range(min(MAX_WORDS, len(words)), 0, -1):
        name = " ".join(words[:n]).strip(" .,;:!")
        if name and (city := known("cities", name)):
            return n, city
    return None


def addresses_in(text: str) -> list[Address]:
    """Every "street number, city" in a line of text, in reading order."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    words = [text[a:b] for a, b in spans]
    found = []
    for i, word in enumerate(words):
        if not HOUSE_NUMBER.fullmatch(word):
            continue
        after = i + 1
        if after < len(words) and words[after] == ",":  # "25 , באר שבע"
            after += 1
        street, city = street_before(words[:i]), city_after(words[after:])
        if not street or not city:
            continue
        first = i - street[0]
        if first and STREET_WORD.fullmatch(words[first - 1]):
            first -= 1
        last = after + city[0] - 1
        found.append(Address(f"{street[1]} {word.rstrip(',')}, {city[1]}", spans[first][0], spans[last][1]))
    return found


class AddressRoute:
    """For every mask that may hide an address, guess it from every visible line that contains one."""

    name = "address"

    def run(self, view: AttackerView) -> list[Guess]:
        # Masks whose field is the address, or unknown (no label: every route tries it).
        targets = [m for m in view.masks if m.field_type in (None, "address")]
        candidates = [(t.id, a.value) for t in view.texts for a in addresses_in(t.text)]
        return [Guess(target_mask_id=mask.id, target_type="address", value=value,
                      clue_ids=(clue_id,),  # hiding this one text defeats the guess
                      route=self.name)
                for mask in targets for clue_id, value in candidates]
