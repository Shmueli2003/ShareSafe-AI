"""Task #6: which field a mask or text hides, from its visible label only."""

import pytest

from sharesafe.contracts import FIELD_TYPES
from sharesafe.masking import infer_field_type
from sharesafe.masking.field_inference import LABELS, normalize_label


@pytest.mark.parametrize("label, expected", [
    # The ID label in every form we expect to see.
    ("ת.ז.", "national_id"), ("ת.ז", "national_id"), ("ת\"ז", "national_id"),
    ("ת״ז", "national_id"), ("ת''ז", "national_id"), ("תז", "national_id"),
    ("ת.ז.:", "national_id"), ("תעודת זהות", "national_id"), ("מספר זהות:", "national_id"),
    ("מס' זהות", "national_id"), ("מס׳ זהות", "national_id"), ("ID", "national_id"),
    # Every label the order-confirmation template draws.
    ("שם מלא", "full_name"), ("מספר לקוח", "customer_number"), ("טלפון", "phone"),
    ("דוא״ל", "email"), ("כתובת", "address"), ("מספר הזמנה", "order_number"),
    ("תאריך", "date"), ("סטטוס", "order_status"),
    # Other common forms.
    ("נייד", "phone"), ("טל'", "phone"), ("אימייל", "email"), ("E-mail", "email"),
    ("דוא\"ל", "email"), ("שם משתמש", "username"), ("שם פרטי", "first_name"),
    ("מס' לקוח", "customer_number"), ("Order number", "order_number"),
])
def test_known_labels(label, expected):
    assert infer_field_type(label) == expected


@pytest.mark.parametrize("label", [
    "  ת.ז.  ",        # extra spaces
    "ת.ז. :",          # space before the colon
    "תְּעוּדַת זֶהוּת",  # niqqud
    "ת”ז",             # typographic quote
])
def test_writing_differences_do_not_matter(label):
    assert infer_field_type(label) == "national_id"


def test_final_letters_do_not_matter():
    # A final letter and its regular form compare equal (ם and מ).
    assert normalize_label("שם") == normalize_label("שמ")
    assert infer_field_type("שמ מלא") == "full_name"


@pytest.mark.parametrize("label", [None, "", "   ", ":", "הערות", "מספר משלוח", "סכום לתשלום", "passport"])
def test_missing_or_unknown_label_gives_none(label):
    # None means "unknown field: every route tries it".
    assert infer_field_type(label) is None


def test_customer_number_and_order_number_are_told_apart():
    # The label is what separates a possible ID clue from a needed field.
    assert infer_field_type("מספר לקוח") != infer_field_type("מספר הזמנה")


def test_every_mapped_type_is_a_contract_field_type():
    assert set(LABELS) <= FIELD_TYPES
    for labels in LABELS.values():
        for label in labels:
            assert infer_field_type(label) in FIELD_TYPES


def test_a_label_that_ocr_misread_bet_as_kaf_is_still_known():
    assert infer_field_type("כתוכת") == "address"
    assert infer_field_type("מספר כתוב") is None
