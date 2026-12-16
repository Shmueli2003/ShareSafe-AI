"""Route (b) full name, first step: name parts from a greeting and a username (task #5)."""

import pytest

from sharesafe.attack.routes.full_name import first_name_from_greeting, name_tokens


# --- first name from a Hebrew greeting ----------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("שלום דנה", "דנה"),            # canonical example
    ("שלום, דנה!", "דנה"),          # punctuation around the name
    ("היי דנה", "דנה"),
    ("  שלום   דנה  ", "דנה"),
    ("שלום דנה כהן", "דנה"),        # only the word right after the greeting
])
def test_first_name_from_greeting(text, expected):
    assert first_name_from_greeting(text) == expected


@pytest.mark.parametrize("text", [
    "תודה שקנית אצלנו!",            # no greeting word
    "דנה",                           # a name without a greeting
    "שלום",                          # a greeting without a name
    "שלום!",
    "",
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
    ("", []),
])
def test_name_tokens(text, expected):
    assert name_tokens(text) == expected
