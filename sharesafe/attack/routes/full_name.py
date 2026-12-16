"""Route (b): full name from a greeting and a username (task #5, first step).

The attacker takes the first name from a visible greeting ("שלום דנה" -> "דנה")
and the surname from a visible username or email ("@dana.cohen84" -> "cohen"),
then maps the surname to Hebrew with a transliteration table. In the prototype
both clues are needed together (greeting + username).

This first step only extracts the name parts from the two clues. Still to come
in task #5: the transliteration table, choosing the most common spelling, and
the route itself (run(view) -> list[Guess]).
"""

from __future__ import annotations

import re

# Hebrew greeting words that are followed by the first name.
GREETINGS = ("שלום", "היי", "הי")

HEBREW_WORD = re.compile(r"[א-ת]+")  # Hebrew letters only; drops punctuation
LATIN_WORD = re.compile(r"[A-Za-z]+")


def first_name_from_greeting(text: str) -> str | None:
    """The Hebrew word right after a greeting word, or None if there is none."""
    words = HEBREW_WORD.findall(text)
    for greeting, next_word in zip(words, words[1:]):
        if greeting in GREETINGS:
            return next_word
    return None


def name_tokens(text: str) -> list[str]:
    """Latin name parts of a username or email, lower case, in order.

    "@dana.cohen84" and "dana.cohen84@example.com" both give ["dana", "cohen"]:
    a leading @ is dropped, an email keeps only the part before @, and the text
    is split on anything that is not a letter (dots, underscores, digits).
    Single letters (initials) are dropped: they cannot be matched to a name.
    """
    local_part = text.strip().lstrip("@").split("@")[0]
    return [w.lower() for w in LATIN_WORD.findall(local_part) if len(w) >= 2]
