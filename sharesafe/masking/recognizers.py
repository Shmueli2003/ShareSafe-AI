"""Our recognizers for Israeli details that default Presidio misses (task #6).

Each recognizer is a regular expression plus, where it helps, a validation
step. They are plain functions here, so they can be read and tested without
Presidio; masking/detect.py registers the same patterns in Presidio.

- National ID: exactly 9 digits that pass the check digit (the same check the
  attacker uses, imported from route (a) so both sides use one tested version).
- Phone: Israeli mobile (05X) and landline (0X) numbers, with or without a
  hyphen, and the international form with +972 / 972.
- Email: the usual local@domain.tld form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sharesafe.attack.routes.id_check_digit import is_valid_israeli_id

# Not part of a longer run of digits (so 8 digits inside a 10-digit number do not count).
NATIONAL_ID = re.compile(r"(?<!\d)\d{9}(?!\d)")
PHONE = re.compile(
    r"(?<![\d+])"
    r"(?:\+?972[-\s]?|0)"          # international prefix, or the local leading 0
    r"(?:5\d|[2-489]|7\d)"         # mobile 5X, landline 2/3/4/8/9, or 7X
    r"[-\s]?\d{3}[-\s]?\d{4}"      # the subscriber number, 7 digits
    r"(?!\d)"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# The contract field type each recognizer finds.
FIELD_TYPE = {"national_id": "national_id", "phone": "phone", "email": "email"}


@dataclass(frozen=True)
class Detection:
    field_type: str  # a contracts.FIELD_TYPES value
    start: int       # character span in the text
    end: int


def find_national_ids(text: str) -> list[Detection]:
    return [Detection("national_id", m.start(), m.end())
            for m in NATIONAL_ID.finditer(text) if is_valid_israeli_id(m.group())]


def find_phones(text: str) -> list[Detection]:
    return [Detection("phone", m.start(), m.end()) for m in PHONE.finditer(text)]


def find_emails(text: str) -> list[Detection]:
    return [Detection("email", m.start(), m.end()) for m in EMAIL.finditer(text)]


def find_all(text: str) -> list[Detection]:
    """Every detail our recognizers find in one piece of visible text."""
    return find_national_ids(text) + find_phones(text) + find_emails(text)
