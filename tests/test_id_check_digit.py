"""Route (a): Israeli ID check digit (CLAUDE.md sections 5.1 and 9, task #3)."""

import random

import pytest

from sharesafe.attack.routes.id_check_digit import (
    IdCheckDigitRoute,
    complete_check_digit,
    is_valid_israeli_id,
)
from sharesafe.contracts import AttackerView, Guess, MaskRegion, TextRegion


# --- independent reference, written differently from the code under test -----
# Digit sum of each product (instead of "subtract 9"), as on the prototype card:
#   sum(digitsum(w_i * d_i)) = 0 (mod 10), w = 1, 2, 1, 2, ...

def reference_is_valid(id9: str) -> bool:
    total = 0
    for i, ch in enumerate(id9):
        product = int(ch) * (1 if i % 2 == 0 else 2)
        total += sum(int(c) for c in str(product))
    return total % 10 == 0


def reference_check_digit(prefix8: str) -> str:
    total = 0
    for i, ch in enumerate(prefix8):
        product = int(ch) * (1 if i % 2 == 0 else 2)
        total += sum(int(c) for c in str(product))
    return str((10 - total % 10) % 10)  # the 9th digit has weight 1


# --- canonical examples (section 9) -------------------------------------------

def test_canonical_customer_number_completes_to_the_id():
    # 1 of the 10 possible 9th digits is valid
    assert complete_check_digit("12345678") == ("123456782", 1)


def test_control_number_completes_to_its_own_check_digit():
    # 48151623 is unrelated to the ID; the route still returns its one valid completion
    assert complete_check_digit("48151623") == ("481516235", 1)


@pytest.mark.parametrize("number, valid", [
    ("123456782", True),
    ("481516235", True),
    ("000000018", True),
    ("18", True),            # shorter IDs are left-padded with zeros
    ("123456789", False),
    ("481516236", False),
    ("", False),
    ("12345678a", False),
    ("1234567890", False),   # more than 9 digits
    (" 23456782", False),
])
def test_is_valid_israeli_id(number, valid):
    assert is_valid_israeli_id(number) is valid


@pytest.mark.parametrize("prefix", ["1234567", "123456789", "1234567a", ""])
def test_completion_needs_exactly_8_digits(prefix):
    with pytest.raises(ValueError, match="8 digits"):
        complete_check_digit(prefix)


# --- many random IDs (HebSafeHarbor rejected 41% of valid IDs in our test) ------

def test_100000_random_valid_ids_are_all_accepted():
    rng = random.Random(2026)
    rejected = []
    for _ in range(100_000):
        prefix = f"{rng.randrange(10**8):08d}"
        valid_id = prefix + reference_check_digit(prefix)
        if not is_valid_israeli_id(valid_id):
            rejected.append(valid_id)
    assert rejected == []


def test_completion_is_the_one_valid_9th_digit_for_10000_random_prefixes():
    rng = random.Random(13)
    for _ in range(10_000):
        prefix = f"{rng.randrange(10**8):08d}"
        valid = [prefix + str(d) for d in range(10) if reference_is_valid(prefix + str(d))]
        assert len(valid) == 1
        assert complete_check_digit(prefix) == (valid[0], 1)


def test_changing_any_single_digit_of_a_valid_id_makes_it_invalid():
    rng = random.Random(7)
    for _ in range(2_000):
        prefix = f"{rng.randrange(10**8):08d}"
        valid_id = prefix + reference_check_digit(prefix)
        for pos in range(9):
            for d in "0123456789":
                if d != valid_id[pos]:
                    changed = valid_id[:pos] + d + valid_id[pos + 1:]
                    assert not is_valid_israeli_id(changed), changed


# --- the route on an attacker view --------------------------------------------

def text(region_id, value, y=0):
    return TextRegion(id=region_id, text=value, bbox=(400, y, 160, 28),
                      label_text=None, field_type=None)


def mask(region_id, field_type=None, y=0):
    return MaskRegion(id=region_id, bbox=(370, y, 200, 28), style="opaque",
                      label_text=None, field_type=field_type)


def view(texts, masks):
    return AttackerView(image_id="test.png", texts=tuple(texts), masks=tuple(masks))


def guess(mask_id, value, clue_id):
    return Guess(target_mask_id=mask_id, target_type="national_id", value=value,
                 clue_ids=(clue_id,), route="id_check_digit", n_candidates=1)


ROUTE = IdCheckDigitRoute()


def test_route_name():
    assert ROUTE.name == "id_check_digit"


def test_guesses_the_masked_id_from_a_visible_8_digit_number():
    v = view([text("t1", "12345678", y=260)], [mask("m1", "national_id", y=220)])
    assert ROUTE.run(v) == [guess("m1", "123456782", "t1")]


def test_a_mask_with_no_inferred_type_is_tried():
    v = view([text("t1", "12345678")], [mask("m1", None, y=40)])
    assert ROUTE.run(v) == [guess("m1", "123456782", "t1")]


def test_a_mask_of_another_type_is_skipped():
    v = view([text("t1", "12345678")], [mask("m1", "phone", y=40)])
    assert ROUTE.run(v) == []


@pytest.mark.parametrize("value", [
    "100245",        # order number, 6 digits
    "13.12.2026",    # date
    "052-7654321",   # phone
    "1234567",       # 7 digits
    "123456789",     # 9 digits: not "the first 8 digits of an ID"
    "@dana.cohen84",
])
def test_no_guess_without_an_8_digit_number(value):
    v = view([text("t1", value)], [mask("m1", "national_id", y=40)])
    assert ROUTE.run(v) == []


def test_non_ascii_digits_are_ignored_without_crashing():
    # Arabic-Indic digits match Python's \d; OCR normalization is not this route's job
    v = view([text("t1", "١٢٣٤٥٦٧٨")], [mask("m1", "national_id", y=40)])
    assert ROUTE.run(v) == []


def test_an_8_digit_number_inside_longer_text_is_a_clue():
    v = view([text("t1", "מספר לקוח 12345678")], [mask("m1", "national_id", y=40)])
    assert ROUTE.run(v) == [guess("m1", "123456782", "t1")]


def test_one_guess_per_mask_and_candidate_in_view_order():
    v = view(
        [text("t1", "12345678", y=0), text("t2", "48151623", y=40)],
        [mask("m1", "national_id", y=80), mask("m2", None, y=120), mask("m3", "full_name", y=160)],
    )
    assert ROUTE.run(v) == [
        guess("m1", "123456782", "t1"),
        guess("m1", "481516235", "t2"),
        guess("m2", "123456782", "t1"),
        guess("m2", "481516235", "t2"),
    ]


def test_no_masks_no_guesses():
    assert ROUTE.run(view([text("t1", "12345678")], [])) == []
