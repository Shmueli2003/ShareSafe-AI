"""Route (b): full name from a greeting and a username (task #5)."""

import pytest

from sharesafe import config
from sharesafe.attack.routes.full_name import (
    FullNameRoute,
    first_name_from_greeting,
    most_common_spelling,
    name_tokens,
    surname_from_tokens,
)
from sharesafe.attack.routes.name_tables import SURNAME_SPELLINGS
from sharesafe.contracts import AttackerView, Guess, MaskRegion, TextRegion


# --- first name from a Hebrew greeting ----------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("שלום דנה", "דנה"),            # canonical example
    ("שלום, דנה!", "דנה"),          # punctuation around the name
    ("היי דנה", "דנה"),
    ("  שלום   דנה  ", "דנה"),
    ("שלום דנה כהן", "דנה"),        # only the word right after the greeting
    ("שָׁלוֹם דָּנָה", "דנה"),          # niqqud is ignored
])
def test_first_name_from_greeting(text, expected):
    assert first_name_from_greeting(text) == expected


@pytest.mark.parametrize("text", [
    "תודה שקנית אצלנו!",            # no greeting word
    "דנה",                           # a name without a greeting
    "שלום",                          # a greeting without a name
    "שלום!",
    "",
    "שלום רב",                       # a greeting to nobody in particular
    "שלום לקוח יקר",
    "שלום, תודה שקנית אצלנו",
])
def test_no_first_name_without_a_greeting_followed_by_a_word(text):
    assert first_name_from_greeting(text) is None


# --- Latin name parts from a username or an email address ---------------------

@pytest.mark.parametrize("text, expected", [
    ("@dana.cohen84", ["dana", "cohen"]),             # canonical example
    ("dana.cohen84@example.com", ["dana", "cohen"]),  # email: only the part before @
    ("noa_levi", ["noa", "levi"]),
    ("Dana-Cohen", ["dana", "cohen"]),                # lower case
    ("@d.cohen", ["cohen"]),                          # a single letter is not a name part
    ("@sunflower", ["sunflower"]),
    ("@84", []),
    ("support@example.com @dana.cohen84", ["support", "dana", "cohen"]),  # email and handle on one line
    ("@dana cohen84", ["dana", "cohen"]),         # OCR read the dot as a space
    ("support@cohen.co.il", ["support"]),         # an email's domain is not a name
    ("@ron.azulayS0", ["ron", "azulay"]),         # OCR read the digit 9 as S: a capital look-alike before a digit is a digit
    ("@ron.azulayO7", ["ron", "azulay"]),         # ... and 0 as O
    ("ron.azulayS0@example.com", ["ron", "azulay"]),
    ("@michal84", ["michal"]),                    # a small l is a real letter of a name: kept
    ("@LEVI84", ["levi"]),                        # all capitals: the I is part of the name, kept
    ("@DanaCohen", ["danacohen"]),                # capitals not before a digit: kept
    ("", []),
])
def test_name_tokens(text, expected):
    assert name_tokens(text) == expected


# --- surname: transliteration table and most common spelling (MOCK tables) ----

@pytest.mark.parametrize("latin, hebrew", [
    ("cohen", "כהן"),          # canonical: cohen -> כהן / כוהן / קוהן, most common first
    ("Cohen", "כהן"),          # case does not matter
    ("levi", "לוי"),
    ("shapiro", "שפירו"),
])
def test_most_common_spelling(latin, hebrew):
    assert most_common_spelling(latin) == hebrew


def test_unknown_word_has_no_spelling():
    assert most_common_spelling("sunflower") is None


@pytest.mark.parametrize("tokens, surname", [
    (["dana", "cohen"], "כהן"),
    (["cohen", "dana"], "כהן"),     # the surname need not be last
    (["avraham", "cohen"], "כהן"),  # first.last: the last known surname wins over a name that is also a surname
    (["sunflower"], None),          # neutral username: no surname
    ([], None),
])
def test_surname_from_tokens(tokens, surname):
    assert surname_from_tokens(tokens) == surname


def test_surname_from_a_username_split_by_ocr():
    assert surname_from_tokens(name_tokens("@avraham cohen84")) == "כהן"


def test_surname_from_a_username_with_a_digit_read_as_a_letter():
    assert surname_from_tokens(name_tokens("@ron.azulayS0")) == "אזולאי"


def test_name_table_is_well_formed():
    # MOCK data, written by hand: keys are lower-case Latin, values Hebrew spellings
    for latin, spellings in SURNAME_SPELLINGS.items():
        assert latin.isascii() and latin.isalpha() and latin == latin.lower(), latin
        assert spellings and all(s and all("\u05d0" <= ch <= "\u05ea" for ch in s) for s in spellings), latin


# --- the route on an attacker view ----------------------------------------------

def text(region_id, value, y=0):
    return TextRegion(id=region_id, text=value, bbox=(400, y, 160, 28), label_text=None, field_type=None)


def mask(region_id, field_type=None, y=0):
    return MaskRegion(id=region_id, bbox=(370, y, 300, 28), style="opaque",
                      label_text=None, field_type=field_type)


def view(texts, masks):
    return AttackerView(image_id="test.png", texts=tuple(texts), masks=tuple(masks))


def name_guess(mask_id, value, clue_ids):
    return Guess(target_mask_id=mask_id, target_type="full_name", value=value,
                 clue_ids=clue_ids, route="full_name", n_candidates=None)


ROUTE = FullNameRoute()
GREETING = text("t1", "שלום דנה", y=100)
CUSTOMER = text("t2", "12345678", y=260)
USERNAME = text("t3", "@dana.cohen84", y=150)


def test_route_name():
    assert ROUTE.name == "full_name"


def test_canonical_full_name_from_greeting_and_username():
    v = view([GREETING, CUSTOMER, USERNAME], [mask("m1", "national_id", 220), mask("m2", "full_name", 300)])
    # both clues are needed together: hiding either one defeats the guess
    assert ROUTE.run(v) == [name_guess("m2", "דנה כהן", ("t1", "t3"))]


def test_a_mask_with_no_inferred_type_is_tried():
    v = view([GREETING, USERNAME], [mask("m1", None, 300)])
    assert ROUTE.run(v) == [name_guess("m1", "דנה כהן", ("t1", "t3"))]


def test_a_mask_of_another_type_is_skipped():
    v = view([GREETING, USERNAME], [mask("m1", "phone", 300)])
    assert ROUTE.run(v) == []


def test_a_visible_email_gives_the_surname_too():
    v = view([GREETING, text("t3", "dana.cohen84@example.com")], [mask("m1", "full_name", 300)])
    assert ROUTE.run(v) == [name_guess("m1", "דנה כהן", ("t1", "t3"))]


@pytest.mark.parametrize("texts", [
    [text("t3", "@cohen84")],                     # no greeting, and no first name in the username
    [GREETING],                                   # no username
    [GREETING, text("t3", "@sunflower18")],       # neutral username: no known surname
    [GREETING, CUSTOMER],                         # digits are not a name
])
def test_no_guess_without_both_clues(texts):
    assert ROUTE.run(view(texts, [mask("m1", "full_name", 300)])) == []


def test_no_masks_no_guesses():
    assert ROUTE.run(view([GREETING, USERNAME], [])) == []


def test_one_guess_per_target_mask_in_view_order():
    v = view([GREETING, USERNAME], [mask("m1", None, 300), mask("m2", "full_name", 340)])
    assert ROUTE.run(v) == [
        name_guess("m1", "דנה כהן", ("t1", "t3")),
        name_guess("m2", "דנה כהן", ("t1", "t3")),
    ]


def test_greeting_and_username_in_one_region_give_a_guess_on_that_region():
    # e.g. "שלום דנה (@dana.cohen84)" read as one line: hiding that one region defeats the guess
    v = view([text("t1", "שלום דנה (@dana.cohen84)")], [mask("m1", "full_name", 300)])
    assert ROUTE.run(v) == [name_guess("m1", "דנה כהן", ("t1",))]


def test_the_small_name_table_is_used_only_while_its_mock_flag_is_on(monkeypatch):
    monkeypatch.setattr(config, "USE_SMALL_NAME_TABLES", False)
    with pytest.raises(NotImplementedError, match="name-frequency list"):
        most_common_spelling("cohen")


# --- a username alone (the greeting is hidden, or there is none) ----------------

def test_without_a_greeting_the_username_alone_gives_the_full_name():
    # An existing tool hid "דנה" in the greeting and left "@dana.cohen84".
    v = view([text("t1", "שלום", 100), USERNAME], [mask("m1", "full_name", 300)])
    assert ROUTE.run(v) == [name_guess("m1", "דנה כהן", (USERNAME.id,))]


def test_with_a_greeting_the_guess_still_relies_on_both():
    v = view([GREETING, USERNAME], [mask("m1", "full_name", 300)])
    assert [g.clue_ids for g in ROUTE.run(v)] == [(GREETING.id, USERNAME.id)]


@pytest.mark.parametrize("handle", ["@sunflower27", "@cohen84", "@dana84", "@cohen.dana", "@blue.cohen"])
def test_a_username_without_a_first_name_and_a_surname_after_it_gives_nothing(handle):
    assert ROUTE.run(view([text("t1", handle, 100)], [mask("m1", "full_name", 300)])) == []


def test_every_first_name_of_the_generator_is_known_to_the_attacker():
    from sharesafe.attack.routes.name_tables import FIRST_NAME_SPELLINGS
    from sharesafe.generator.fake_data import FIRST_NAMES
    assert all(FIRST_NAME_SPELLINGS[latin] == hebrew for hebrew, latin in FIRST_NAMES)
