"""Route (b): full name from a greeting and a username (task #5).

The attacker takes the first name from a visible greeting ("שלום דנה" -> "דנה")
and the surname from a visible username or email ("@dana.cohen84" -> "cohen"),
then writes the surname in Hebrew with its most common spelling ("כהן").
In the prototype both clues are needed together (greeting + username), so each
guess relies on two clue regions: hiding either one defeats it.

When no greeting is visible (another tool hid the name in it), a username that
reads first.last is enough by itself: "@dana.cohen84" -> "דנה כהן".

The route cannot know whether the two clues belong to the same person; the
guess is a hypothesis, checked only in evaluation against the true value.
"""

from __future__ import annotations

import re
import unicodedata

from sharesafe import config
from sharesafe.attack.routes.name_tables import FIRST_NAME_SPELLINGS, SURNAME_SPELLINGS  # MOCK: small hand-written tables
from sharesafe.contracts import AttackerView, Guess

# Hebrew greeting words that are followed by the first name.
GREETINGS = ("שלום", "היי", "הי")
# Words that come after a greeting and are not a name ("שלום רב", "שלום לקוח יקר", "שלום, תודה שקנית").
NOT_NAMES = ("רב", "לך", "לכם", "לכולם", "לקוח", "לקוחה", "לקוחות", "תודה")

HEBREW_WORD = re.compile(r"[א-ת]+")  # Hebrew letters only; drops punctuation
LATIN_WORD = re.compile(r"[A-Za-z]+")
EMAIL = re.compile(r"([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")  # group 1: the part before @
# OCR sometimes reads a digit as a capital letter that looks like it ("@ron.azulay90"
# read as "@ron.azulayS0"). Such a capital right after a small letter and right
# before a digit is taken as the digit. A small l is left alone: names end with it
# ("@michal84"); so is a name in capitals ("@LEVI84"), where no small letter precedes.
DIGIT_LOOKALIKES = re.compile(r"(?<=[a-z])[SOIBZ]+(?=\d)")
LOOKALIKE_TO_DIGIT = str.maketrans("SOIBZ", "50182")


def strip_niqqud(text: str) -> str:
    """Drop vowel points and other combining marks ("שָׁלוֹם" -> "שלום")."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn"))


def first_name_from_greeting(text: str) -> str | None:
    """The Hebrew word right after a greeting word, or None if there is none or it is not a name."""
    words = HEBREW_WORD.findall(strip_niqqud(text))
    for greeting, next_word in zip(words, words[1:]):
        if greeting in GREETINGS and next_word not in NOT_NAMES:
            return next_word
    return None


def name_tokens(text: str) -> list[str]:
    """Latin name parts of a username or email, lower case, in reading order.

    "@dana.cohen84" and "dana.cohen84@example.com" both give ["dana", "cohen"].
    Each email is first replaced by its part before @, so its domain is never
    read as a name ("support@cohen.co.il" gives only "support"). Then every
    Latin word in the text counts, so a handle that OCR split ("@dana cohen84")
    still gives both parts. Words are split on anything that is not a letter
    (dots, underscores, digits, spaces). Single letters (initials) are dropped:
    they cannot be matched to a name. A digit that OCR read as a look-alike
    capital ("@ron.azulayS0") is turned back into a digit first.
    """
    without_domains = EMAIL.sub(r"\1", text)
    digits_fixed = DIGIT_LOOKALIKES.sub(lambda m: m.group().translate(LOOKALIKE_TO_DIGIT), without_domains)
    return [w.lower() for w in LATIN_WORD.findall(digits_fixed) if len(w) >= 2]


def most_common_spelling(latin_surname: str) -> str | None:
    """The most common Hebrew spelling of a known Latin surname, or None."""
    if not config.USE_SMALL_NAME_TABLES:
        raise NotImplementedError(
            "only the small hand-written surname table exists (MOCK); "
            "a real name-frequency list is not available yet")
    spellings = SURNAME_SPELLINGS.get(latin_surname.lower())
    return spellings[0] if spellings else None


def surname_from_tokens(tokens: list[str]) -> str | None:
    """The Hebrew surname of the last name part that is a known surname, or None.

    The last one, because usernames usually read first.last: in "avraham.cohen"
    both parts are known surnames, and "cohen" is the surname.
    """
    for token in reversed(tokens):
        hebrew = most_common_spelling(token)
        if hebrew is not None:
            return hebrew
    return None


def full_name_in(tokens: list[str]) -> str | None:
    """The Hebrew full name of a username that reads first name, then surname; else None."""
    for i, token in enumerate(tokens):
        if token in FIRST_NAME_SPELLINGS and (surname := surname_from_tokens(tokens[i + 1:])):
            return f"{FIRST_NAME_SPELLINGS[token]} {surname}"
    return None


class FullNameRoute:
    """For every mask that may hide a full name: first name from a greeting + surname from a username,
    or both from the username when there is no greeting."""

    name = "full_name"

    def run(self, view: AttackerView) -> list[Guess]:
        # Masks whose field is the full name, or unknown (no label: every route tries it).
        targets = [m for m in view.masks if m.field_type in (None, "full_name")]

        # Visible clues, in view (reading) order.
        first_names = [(t.id, name) for t in view.texts
                       if (name := first_name_from_greeting(t.text)) is not None]
        surnames = [(t.id, name) for t in view.texts
                    if (name := surname_from_tokens(name_tokens(t.text))) is not None]

        if not first_names:
            alone = [(t.id, name) for t in view.texts if (name := full_name_in(name_tokens(t.text))) is not None]
            return [Guess(target_mask_id=mask.id, target_type="full_name", value=name, clue_ids=(username_id,),
                          route=self.name) for mask in targets for username_id, name in alone]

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
