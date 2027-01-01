"""Route (c): a hidden phone from a link or an international number that stayed visible (task #16)."""

import random

import pytest

from sharesafe.attack.routes.phone_link import PhoneLinkRoute, phones_in
from sharesafe.contracts import AttackerView, Guess, MaskRegion, TextRegion

ROUTE = PhoneLinkRoute()


def text(region_id, value, y=100):
    return TextRegion(id=region_id, text=value, bbox=(400, y, 160, 28), label_text=None, field_type=None)


def mask(region_id, field_type, y=300):
    return MaskRegion(id=region_id, bbox=(270, y, 300, 28), style="opaque", label_text=None, field_type=field_type)


def view(texts, masks):
    return AttackerView(image_id="test.png", texts=tuple(texts), masks=tuple(masks))


def test_canonical_whatsapp_link():
    assert phones_in("wa.me/972527654321") == ["052-7654321"]


@pytest.mark.parametrize("value", [
    "https://wa.me/972527654321",
    "https://wa.me/972527654321?text=hi",
    "https://api.whatsapp.com/send?phone=972527654321",
    "+972527654321",
    "+972 52 765 4321",
    "+972-52-7654321",
    "tel:+972-52-765-4321",
    "דברו איתי: wa.me/972527654321",
    "wa.me/9720527654321",   # people often keep the 0 after 972
])
def test_the_ways_the_number_is_written(value):
    assert phones_in(value) == ["052-7654321"]


def test_a_landline_gets_its_own_format():
    assert phones_in("+972-8-6801234") == ["08-6801234"]


@pytest.mark.parametrize("value", [
    "wa.me/97252765432",      # a digit is missing
    "wa.me/9725276543210",    # a digit too many
    "1972527654321",          # part of a longer number
    "972",
    "מספר הזמנה 972527",
    "example.com/track/48213",
    "",
])
def test_other_numbers_are_not_phones(value):
    assert phones_in(value) == []


def test_every_mobile_number_comes_back_from_its_link():
    rng = random.Random(0)
    for _ in range(2000):
        prefix, rest = rng.choice(["50", "52", "53", "54", "55", "58"]), f"{rng.randrange(10**7):07d}"
        assert phones_in(f"wa.me/972{prefix}{rest}") == [f"0{prefix}-{rest}"]


def guess(mask_id, value, clue):
    return Guess(target_mask_id=mask_id, target_type="phone", value=value, clue_ids=(clue,), route="phone_link")


def test_the_route_fills_the_phone_mask_and_relies_on_the_link():
    v = view([text("t1", "שלום דנה"), text("t2", "wa.me/972527654321", 150)],
             [mask("m1", "full_name"), mask("m2", "phone", 350)])
    assert ROUTE.name == "phone_link"
    assert ROUTE.run(v) == [guess("m2", "052-7654321", "t2")]


def test_a_mask_without_a_label_is_tried_too():
    assert ROUTE.run(view([text("t1", "wa.me/972527654321")], [mask("m1", None)])) == [
        guess("m1", "052-7654321", "t1")]


def test_no_mask_or_no_link_gives_no_guess():
    assert ROUTE.run(view([text("t1", "wa.me/972527654321")], [])) == []
    assert ROUTE.run(view([text("t1", "שלום דנה")], [mask("m1", "phone")])) == []


def test_a_number_written_twice_in_one_region_is_one_guess():
    v = view([text("t1", "wa.me/972527654321 (+972 52-7654321)")], [mask("m1", "phone")])
    assert ROUTE.run(v) == [guess("m1", "052-7654321", "t1")]
