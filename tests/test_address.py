"""Route (d): a hidden address that is written again in free text (task #19)."""

import itertools

import pytest

from sharesafe.attack.routes.address import AddressRoute, addresses_in
from sharesafe.contracts import AttackerView, Guess, MaskRegion, TextRegion
from sharesafe.generator.fake_data import CITIES, STREETS

ROUTE = AddressRoute()


def text(region_id, value, y=100):
    return TextRegion(id=region_id, text=value, bbox=(400, y, 160, 28), label_text=None, field_type=None)


def mask(region_id, field_type, y=300):
    return MaskRegion(id=region_id, bbox=(270, y, 300, 28), style="opaque", label_text=None, field_type=field_type)


def view(texts, masks):
    return AttackerView(image_id="test.png", texts=tuple(texts), masks=tuple(masks))


def values(line):
    return [a.value for a in addresses_in(line)]


def test_canonical_delivery_status():
    assert values("ממתין לאיסוף במכולת הרצל 25, באר שבע") == ["הרצל 25, באר שבע"]


@pytest.mark.parametrize("line", [
    "הרצל 25, באר שבע",
    "השליח בדרך להרצל 25, באר שבע",          # a letter joined to the street
    "ממתינה לאיסוף בהרצל 25, באר שבע.",
    "נשלחה לרחוב הרצל 25, באר שבע",           # the word "street" is not part of the name
    "נשלחה לרח' הרצל 25 באר שבע",             # no comma
    "הרצל 25 , באר שבע, עד השעה 18:00",
])
def test_the_ways_an_address_is_written(line):
    assert values(line) == ["הרצל 25, באר שבע"]


@pytest.mark.parametrize("line,expected", [
    ("השליח בדרך לבן גוריון 7, תל אביב-יפו", "בן גוריון 7, תל אביב-יפו"),   # a two-word street
    ("בביאליק 3, ראשון לציון", "ביאליק 3, ראשון לציון"),                      # the street itself starts with ב
    ("נמסרה בשדרות רוטשילד 12, תל אביב", "שדרות רוטשילד 12, תל אביב"),
])
def test_streets_and_cities_of_several_words(line, expected):
    assert values(line) == [expected]


@pytest.mark.parametrize("street,city", itertools.product(STREETS, CITIES))
def test_every_address_of_the_generator_is_found(street, city):
    assert values(f"השליח בדרך ל{street} 25, {city}") == [f"{street} 25, {city}"]


@pytest.mark.parametrize("line", [
    "תוך 3 ימי עסקים",
    "מספר הזמנה 718204",
    "הרצל 25",                    # no city: not a full address
    "קניתי 25, באר שבע",           # not a street
    "הרצל 25, עיר שלא קיימת",
    "שלום דנה",
    "13.12.2026",
    "",
])
def test_other_lines_are_not_addresses(line):
    assert values(line) == []


def test_the_place_of_the_address_in_the_line_is_known():
    # The repair hides only this part: "ממתינה לאיסוף" stays visible.
    line = "ממתינה לאיסוף בהרצל 25, באר שבע"
    [found] = addresses_in(line)
    assert line[found.start:found.end] == "בהרצל 25, באר שבע"


def test_the_route_fills_the_address_mask():
    v = view([text("t1", "שלום דנה"), text("t2", "להרצל 25, באר שבע", 150)],
             [mask("m1", "phone"), mask("m2", "address", 350), mask("m3", None, 400)])
    assert ROUTE.name == "address"
    assert ROUTE.run(v) == [
        Guess(target_mask_id=m, target_type="address", value="הרצל 25, באר שבע", clue_ids=("t2",), route="address")
        for m in ("m2", "m3")]


def test_no_mask_or_no_address_gives_no_guess():
    assert ROUTE.run(view([text("t1", "הרצל 25, באר שבע")], [])) == []
    assert ROUTE.run(view([text("t1", "שלום דנה")], [mask("m1", "address")])) == []


@pytest.mark.parametrize("line,expected", [
    ("השליח כדרך להנכיאים 3, תל אכיכ-יפו", "הנביאים 3, תל אביב-יפו"),
    ("ממתינה לאיסוף כרוטשילד 29, ירושלים", "רוטשילד 29, ירושלים"),
    ("להרצל 25, כאר שכע", "הרצל 25, באר שבע"),
])
def test_ocr_reads_bet_as_kaf_and_the_official_list_corrects_it(line, expected):
    assert values(line) == [expected]


def test_a_street_that_really_has_a_kaf_keeps_it():
    assert values("כפר גלעדי 4, כפר סבא") == ["כפר גלעדי 4, כפר סבא"]


def test_the_official_lists_are_part_of_the_project():
    # They live in a folder called data, and the generated images in another one that stays out of Git.
    import subprocess
    from sharesafe.attack.routes.address import DATA
    for name in ("streets.txt", "cities.txt", "README.md"):
        assert (DATA / name).is_file()
        try:
            ignored = subprocess.run(["git", "check-ignore", "-q", str(DATA / name)], cwd=DATA).returncode
        except FileNotFoundError:
            pytest.skip("git is not installed")
        assert ignored != 0, f"{name} is ignored by Git"
