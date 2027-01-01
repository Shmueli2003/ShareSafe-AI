"""Infer which field a region holds from its visible label (task #6).

Input is only the label text visible next to a region, e.g. "ת.ז." next to a
black box, exactly as an attacker reads it. Never the label file's
ground-truth field type (rule 1).

The same label is written in many ways ("ת.ז.", "ת"ז", "ת״ז", "תעודת זהות",
"מספר זהות:"), so labels are compared after normalization (normalize_label):
- niqqud and cantillation marks are removed;
- final letters become regular letters (ם -> מ, ן -> נ, ...);
- punctuation that varies between writers is removed: dots, colons, all kinds
  of quote marks (״ " ” ׳ ' ’), hyphens and slashes;
- spaces are collapsed and Latin letters are lower-cased.
After that, the match is exact against a fixed list of known labels. An
unknown label gives None, which means "unknown field: every route tries it".
One OCR mistake is forgiven: in thin fonts ב is read as כ ("כתוכת").
"""

from __future__ import annotations

import re
import unicodedata

from sharesafe.contracts import FIELD_TYPES

# Known labels per field type, written naturally; they are normalized once below.
LABELS: dict[str, tuple[str, ...]] = {
    "national_id": ("ת.ז.", "ת\"ז", "תעודת זהות", "מספר זהות", "מס' זהות", "מספר ת.ז.", "מס' ת.ז.",
                    "ID", "ID number"),
    "full_name": ("שם מלא", "שם", "שם הלקוח", "שם לקוח", "שם הלקוחה", "Full name", "Name"),
    "first_name": ("שם פרטי", "First name"),
    "username": ("שם משתמש", "Username", "User name"),
    "phone": ("טלפון", "טל'", "נייד", "טלפון נייד", "מספר טלפון", "מס' טלפון", "Phone", "Mobile",
              "Phone number"),
    "email": ("דוא\"ל", "אימייל", "מייל", "דואר אלקטרוני", "Email", "E-mail"),
    "address": ("כתובת", "כתובת למשלוח", "כתובת משלוח", "Address", "Shipping address"),
    "customer_number": ("מספר לקוח", "מס' לקוח", "Customer number", "Customer ID"),
    "order_number": ("מספר הזמנה", "מס' הזמנה", "Order number", "Order"),
    "date": ("תאריך", "תאריך הזמנה", "Date", "Order date"),
    "link": ("קישור", "Link"),
    "order_status": ("סטטוס", "סטטוס הזמנה", "מצב הזמנה", "Status", "Order status"),
}

FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")
NIQQUD = re.compile(r"[֑-ׇ]")  # Hebrew points and cantillation marks
# Punctuation removed before comparing: dots, colons, quote marks of every kind
# (ASCII, Hebrew geresh/gershayim, typographic), hyphens and slashes.
NOISE = re.compile(r"[.:\"'׳״‘’“”–—/-]")


def normalize_label(text: str) -> str:
    """The comparison form of a label: see the module docstring."""
    text = unicodedata.normalize("NFC", text)
    text = NIQQUD.sub("", text)
    text = text.translate(FINAL_LETTERS)
    text = NOISE.sub("", text)
    return " ".join(text.lower().split())


BET_AS_KAF = str.maketrans("ב", "כ")  # both letters look the same after this (final kaf is already כ)

# Normalized label -> field type. Built once; each normalized label maps to one type.
_BY_LABEL: dict[str, str] = {}
for _field_type, _labels in LABELS.items():
    assert _field_type in FIELD_TYPES, _field_type
    for _label in _labels:
        _key = normalize_label(_label)
        assert _BY_LABEL.get(_key, _field_type) == _field_type, f"label {_label!r} maps to two types"
        _BY_LABEL[_key] = _field_type
_BY_MISREAD_LABEL = {_key.translate(BET_AS_KAF): _type for _key, _type in _BY_LABEL.items()}


def infer_field_type(label_text: str | None) -> str | None:
    """Return a field type from contracts.FIELD_TYPES, or None if the label is missing or unknown."""
    if not label_text:
        return None
    key = normalize_label(label_text)
    return _BY_LABEL.get(key) or _BY_MISREAD_LABEL.get(key.translate(BET_AS_KAF))
