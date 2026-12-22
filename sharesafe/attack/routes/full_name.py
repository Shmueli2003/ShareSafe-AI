"""Route (b): full name from a greeting and a username (task #5).

The attacker takes the first name from a visible greeting ("שלום דנה" -> "דנה")
and the surname from a visible username or email ("@dana.cohen84" -> "cohen"),
then writes the surname in Hebrew with its most common spelling ("כהן").
In the prototype both clues are needed together (greeting + username), so each
guess relies on two clue regions: hiding either one defeats it.

The route cannot know whether the two clues belong to the same person; the
guess is a hypothesis, checked only in evaluation against the true value.
"""

from __future__ import annotations

import re

from sharesafe.attack.routes.name_tables import SURNAME_SPELLINGS  # MOCK: small hand-written table
from sharesafe.contracts import AttackerView, Guess

# Hebrew greeting words that are followed by the first name.
GREETINGS = ("שלום", "היי", "הי")

HEBREW_WORD = re.compile(r"[א-ת]+")  # Hebrew letters only; drops punctuation
LATIN_WORD = re.compile(r"[A-Za-z]+")
EMAIL = re.compile(r"([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")  # group 1: the part before @
HANDLE = re.compile(r"@([A-Za-z0-9._-]+)")                              # group 1: the handle


def first_name_from_greeting(text: str) -> str | None:
    """The Hebrew word right after a greeting word, or None if there is none."""
    words = HEBREW_WORD.findall(text)
    for greeting, next_word in zip(words, words[1:]):
        if greeting in GREETINGS:
            return next_word
    return None


def name_tokens(text: str) -> list[str]:
    """Latin name parts of a username or email, lower case, in order.

    "@dana.cohen84" and "dana.cohen84@example.com" both give ["dana", "cohen"].
    The text may hold more than the handle (e.g. a whole line): an email gives
    its part before @, otherwise an @handle gives the handle, otherwise the
    whole text is taken as a bare username. The source is split on anything
    that is not a letter (dots, underscores, digits). Single letters (initials)
    are dropped: they cannot be matched to a name.
    """
    match = EMAIL.search(text) or HANDLE.search(text)
    source = match.group(1) if match else text
    return [w.lower() for w in LATIN_WORD.findall(source) if len(w) >= 2]


def most_common_spelling(latin_surname: str) -> str | None:
    """The most common Hebrew spelling of a known Latin surname, or None."""
    spellings = SURNAME_SPELLINGS.get(latin_surname.lower())
    return spellings[0] if spellings else None


def surname_from_tokens(tokens: list[str]) -> str | None:
    """The Hebrew surname of the first name part that is a known surname, or None."""
    for token in tokens:
        hebrew = most_common_spelling(token)
        if hebrew is not None:
            return hebrew
    return None


class FullNameRoute:
    """For every mask that may hide a full name: first name from a greeting + surname from a username."""

    name = "full_name"

    def run(self, view: AttackerView) -> list[Guess]:
        # Masks whose field is the full name, or unknown (no label: every route tries it).
        targets = [m for m in view.masks if m.field_type in (None, "full_name")]

        # Visible clues, in view (reading) order.
        first_names = [(t.id, name) for t in view.texts
                       if (name := first_name_from_greeting(t.text)) is not None]
        surnames = [(t.id, name) for t in view.texts
                    if (name := surname_from_tokens(name_tokens(t.text))) is not None]

        guesses = []
        for mask in targets:
            for greeting_id, first_name in first_names:
                for username_id, surname in surnames:
                    # Both parts are needed, so hiding either region defeats the guess.
                    # If one region holds both parts, hiding that region is enough.
                    clue_ids = (greeting_id,) if greeting_id == username_id else (greeting_id, username_id)
                    guesses.append(Guess(
                        target_mask_id=mask.id,
                        target_type="full_name",
                        value=f"{first_name} {surname}",
                        clue_ids=clue_ids,
                        route=self.name,
                        n_candidates=None,  # spellings differ in likelihood: not an exact count
                    ))
        return guesses
