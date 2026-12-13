"""Route (a): complete a hidden Israeli ID from a visible 8-digit number (CLAUDE.md 5.1).

Israeli ID check digit: 9 digits d1..d9 (shorter IDs are left-padded with zeros).
Weights alternate 1, 2, 1, 2, ..., 1. For each digit p = d * w; if p > 9, p = p - 9
(the same as summing its two digits). The ID is valid iff the sum is 0 mod 10.

If a visible number has 8 digits, it may be the first 8 digits of the hidden ID
(e.g. a customer number built from the ID). Exactly one of the 10 possible 9th
digits makes a valid ID, so the attacker's first guess is that completion.
The route cannot know whether the number is really related to the ID: for an
unrelated number (a control case) the guess is simply wrong.
"""

from __future__ import annotations

import re

from sharesafe.contracts import AttackerView, Guess

ID_LENGTH = 9

# Exactly 8 ASCII digits, not part of a longer run of digits. ([0-9], not \d:
# \d also matches other scripts' digits, which OCR normalization handles.)
EIGHT_DIGITS = re.compile(r"(?<![0-9])[0-9]{8}(?![0-9])")


def is_valid_israeli_id(number: str) -> bool:
    """Check digit test. Accepts 1-9 digits; shorter numbers are left-padded with zeros."""
    if not (1 <= len(number) <= ID_LENGTH and number.isascii() and number.isdigit()):
        return False
    padded = number.zfill(ID_LENGTH)
    total = 0
    for i, ch in enumerate(padded):
        weight = 1 if i % 2 == 0 else 2   # positions 1, 3, 5, ... have weight 1
        p = int(ch) * weight
        if p > 9:
            p -= 9                        # same as adding the two digits of p
        total += p
    return total % 10 == 0


def complete_check_digit(prefix: str) -> tuple[str, int]:
    """Try all 10 possible 9th digits. Return (first valid completion, number of valid ones).

    The count is always 1: the check digit is uniquely determined. It is returned
    so the caller can report it (an exactly countable number of candidates).
    """
    if not (len(prefix) == 8 and prefix.isascii() and prefix.isdigit()):
        raise ValueError(f"prefix must be exactly 8 digits: {prefix!r}")
    valid = [prefix + str(d) for d in range(10) if is_valid_israeli_id(prefix + str(d))]
    return valid[0], len(valid)


class IdCheckDigitRoute:
    """For every mask that may hide an ID, guess it from every visible 8-digit number."""

    name = "id_check_digit"

    def run(self, view: AttackerView) -> list[Guess]:
        # Masks whose field is the ID, or unknown (no label: every route tries it).
        targets = [m for m in view.masks if m.field_type in (None, "national_id")]

        # Visible 8-digit numbers, in view (reading) order.
        candidates = [(t.id, number) for t in view.texts for number in EIGHT_DIGITS.findall(t.text)]

        guesses = []
        for mask in targets:
            for clue_id, number in candidates:
                value, n_valid = complete_check_digit(number)
                guesses.append(Guess(
                    target_mask_id=mask.id,
                    target_type="national_id",
                    value=value,
                    clue_ids=(clue_id,),   # hiding this one number defeats the guess
                    route=self.name,
                    n_candidates=n_valid,  # 10 completions, exactly 1 valid
                ))
        return guesses
