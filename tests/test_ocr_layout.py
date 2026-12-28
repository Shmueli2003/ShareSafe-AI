"""Task #6: turning OCR words into label/value regions (pure logic, no Tesseract)."""

from sharesafe.ocr.tesseract import MIXED_WORD, Word, clean, group_rows, split_label, wide_gap_split


def w(text, x, y=100, width=40, height=14):
    return Word(text, (x, y, width, height))


def test_clean_removes_direction_marks_and_extra_spaces():
    assert clean("\u200e@dana.cohen84\u200f") == "@dana.cohen84"
    assert clean("  שלום   דנה ") == "שלום דנה"


def test_words_on_one_row_are_grouped_right_to_left():
    words = [w("054-6602368", 497, y=510, height=25), w("טלפון:", 711, y=514, height=17),
             w("שלום", 707, y=123), w("דנה", 667, y=127, height=12)]
    rows = group_rows(words)
    assert [[x.text for x in r] for r in rows] == [["שלום", "דנה"], ["טלפון:", "054-6602368"]]


def test_label_ends_at_the_colon():
    row = [w("מספר", 712), w("לקוח:", 670), w("12345678", 524)]
    label, value = split_label(row)
    assert [x.text for x in label] == ["מספר", "לקוח:"]
    assert [x.text for x in value] == ["12345678"]


def test_known_label_without_colon_still_splits():
    row = [w("סטטוס", 707), w("נשלחה", 555)]
    label, value = split_label(row)
    assert [x.text for x in label] == ["סטטוס"] and [x.text for x in value] == ["נשלחה"]


def test_row_without_a_label_stays_whole():
    for row in ([w("שלום", 707), w("דנה", 667)], [w("@dana.cohen84", 643)]):
        assert split_label(row) == ([], row)


def test_a_colon_word_alone_is_not_a_label():
    row = [w("שעה:", 700)]
    assert split_label(row) == ([], row)


def test_wide_gap_marks_a_possible_label():
    # "סטטוס" misread as "01000": no colon and no known label, but a wide gap.
    row = [w("01000", 707, width=44, height=10), w("נשלחה", 555, width=46, height=13)]
    assert wide_gap_split(row) == 1
    assert wide_gap_split([w("שלום", 707, width=44), w("דנה", 667, width=33)]) is None


def test_mixed_hebrew_and_latin_in_one_word_is_a_misread():
    assert MIXED_WORD.search("וחסס.6וקחו4א606(6וח4זקורח.")
    assert not MIXED_WORD.search("רוטשילד 65, חיפה")  # digits apart from the Hebrew words
    assert not MIXED_WORD.search("דנה כהן")


def test_a_too_tall_word_box_does_not_set_the_row_height():
    # Layout pass on a small username: one word box also took in the greeting above.
    from sharesafe.ocr.tesseract import text_band
    words = [Word("shapirad9", (686, 152, 66, 14)), Word("(@omer", (630, 144, 47, 26))]
    assert text_band(words) == (630, 152, 122, 14)
    # A 2-pixel speck read as a word does not shrink the band to a sliver.
    speck = [Word("7", (557, 514, 44, 13)), Word("₪", (529, 522, 3, 2)), Word("=", (497, 514, 27, 13))]
    assert text_band(speck) == (497, 514, 104, 13)
    # Normal Hebrew words of slightly different heights keep the full band.
    assert text_band([w("דנה", 577, y=409, height=10), w("כהן", 548, y=409, height=14)]) == (548, 409, 69, 14)
