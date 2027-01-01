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


# --- reading small text (task #17) ---------------------------------------------

def test_the_page_is_enlarged_before_reading_and_the_boxes_come_back_in_image_pixels(monkeypatch):
    from PIL import Image
    from sharesafe.ocr import tesseract
    seen = []

    def words_of(image, lang, config=""):
        seen.append(image.size)
        return [Word("שלום", (300, 150, 60, 21))]

    monkeypatch.setattr(tesseract, "words_of", words_of)
    [word] = tesseract.layout_words(Image.new("L", (400, 200), 255))
    assert seen == [(600, 300)]                   # 1.5 times larger
    assert word.bbox == (200, 100, 40, 14)        # where the word is in the original image


def test_a_label_misread_with_latin_letters_is_read_again_in_hebrew(monkeypatch):
    # "שם משתמש" in a thin font came back as "DY משתמש".
    from PIL import Image
    from sharesafe.ocr import tesseract
    monkeypatch.setattr(tesseract, "layout_words", lambda image: [
        w("DY", 720), w("משתמש:", 660, width=55), w("דנה", 540), w("כהן", 495)])
    reads = {"heb+eng": "DY משתמש:", "heb": "שם משתמש:"}
    monkeypatch.setattr(tesseract, "read_again", lambda image, box, lang: (reads[lang], 90.0))
    monkeypatch.setattr(Image, "open", lambda path: Image.new("L", (800, 200), 255))
    [region] = tesseract.read_regions("x.png")
    assert (region.label_text, region.text) == ("שם משתמש", "דנה כהן")


def test_a_label_we_do_not_know_keeps_its_first_reading(monkeypatch):
    from PIL import Image
    from sharesafe.ocr import tesseract
    monkeypatch.setattr(tesseract, "layout_words", lambda image: [w("קופון:", 700), w("דנה", 540), w("כהן", 495)])
    monkeypatch.setattr(tesseract, "read_again", lambda image, box, lang: ("קופוז", 40.0))
    monkeypatch.setattr(Image, "open", lambda path: Image.new("L", (800, 200), 255))
    [region] = tesseract.read_regions("x.png")
    assert region.label_text == "קופון"


def test_a_row_that_is_only_a_label_is_not_cut():
    # Beside a mask only the label is left: "שם מלא:" is not the label "שם" with the value "מלא".
    for row in ([w("שם", 720), w("מלא:", 680)], [w("כתובת", 710), w("למשלוח", 650)]):
        assert split_label(row) == ([], row)


def test_a_short_latin_row_that_is_really_a_hebrew_label_is_read_again(monkeypatch):
    # "נייד:" beside a mask, in a thin font, came back as "Tm".
    from PIL import Image
    from sharesafe.ocr import tesseract
    monkeypatch.setattr(tesseract, "layout_words", lambda image: [w("Tm", 710), w("@dana.cohen84", 600, y=200)])

    def read_again(image, box, lang):
        if box[1] > 150:
            return "@dana.cohen84", 90.0
        return {"eng": "Tm", "heb+eng": "Tm", "heb": "נייד:"}[lang], 60.0

    monkeypatch.setattr(tesseract, "read_again", read_again)
    monkeypatch.setattr(Image, "open", lambda path: Image.new("L", (800, 300), 255))
    assert [r.text for r in tesseract.read_regions("x.png")] == ["נייד", "@dana.cohen84"]


def test_a_label_read_well_the_first_time_is_not_replaced_by_a_second_reading(monkeypatch):
    # "נייד:" was read with low confidence, and the English model was surer of "Tm".
    from PIL import Image
    from sharesafe.ocr import tesseract
    monkeypatch.setattr(tesseract, "layout_words", lambda image: [Word("נייד:", (724, 433, 27, 11), 52.0)])
    monkeypatch.setattr(tesseract, "read_again", lambda image, box, lang: ("Tm", 65.0))
    monkeypatch.setattr(Image, "open", lambda path: Image.new("L", (800, 500), 255))
    assert [r.text for r in tesseract.read_regions("x.png")] == ["נייד:"]
