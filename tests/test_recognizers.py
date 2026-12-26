"""Task #6: our recognizers for Israeli IDs, phones and emails (plain functions, no Presidio)."""

import pytest

from sharesafe.masking.recognizers import find_all, find_emails, find_national_ids, find_phones


def texts(found, text):
    return [text[d.start:d.end] for d in found]


@pytest.mark.parametrize("text, expected", [
    ("123456782", ["123456782"]),                  # canonical valid ID
    ("ת.ז.: 481516235", ["481516235"]),            # the control's completion is also a valid ID
    ("123456789", []),                             # 9 digits, wrong check digit
    ("12345678", []),                              # 8 digits: a customer number, not an ID
    ("1234567820", []),                            # part of a longer number
    ("מספר הזמנה 425213", []),
])
def test_national_ids(text, expected):
    assert texts(find_national_ids(text), text) == expected


@pytest.mark.parametrize("text, expected", [
    ("052-7654321", ["052-7654321"]),
    ("0527654321", ["0527654321"]),
    ("טלפון: 054-6602368", ["054-6602368"]),
    ("03-6123456", ["03-6123456"]),                # landline
    ("+972-52-7654321", ["+972-52-7654321"]),
    ("972527654321", ["972527654321"]),            # as inside wa.me/972527654321
    ("425213", []),                                # order number
    ("13.05.2026", []),                            # date
    ("12345678", []),                              # customer number
    ("123456782", []),                             # an ID is not a phone
])
def test_phones(text, expected):
    assert texts(find_phones(text), text) == expected


@pytest.mark.parametrize("text, expected", [
    ("dana.cohen84@example.com", ["dana.cohen84@example.com"]),
    ('דוא"ל: noa.levi20@example.com', ["noa.levi20@example.com"]),
    ("@dana.cohen84", []),                         # a username is not an email
])
def test_emails(text, expected):
    assert texts(find_emails(text), text) == expected


def test_find_all_types():
    text = "123456782 052-7654321 dana.cohen84@example.com"
    assert sorted(d.field_type for d in find_all(text)) == ["email", "national_id", "phone"]
