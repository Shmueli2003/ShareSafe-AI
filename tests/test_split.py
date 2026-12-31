"""Splitting a line where a detail starts, so only the detail is hidden (task #19)."""

from sharesafe.masking.split import split_details
from sharesafe.ocr.tesseract import OcrRegion, Word


def line(text, label=None, right=600, y=100):
    """A right-to-left row: every word 10px per letter, 6px apart, from the right edge."""
    words, x = [], right
    for t in text.split():
        x -= 10 * len(t)
        words.append(Word(t, (x, y, 10 * len(t), 14)))
        x -= 6
    left = words[-1].bbox[0]
    label_bbox = (right + 20, y, 60, 14) if label else None
    return OcrRegion(text, (left, y, right - left, 14), label, label_bbox, tuple(words))


def test_a_status_with_an_address_becomes_two_regions():
    status = line("ממתינה לאיסוף בהרצל 25, באר שבע", label="סטטוס")
    before, address = split_details([status])
    assert (before.text, before.label_text) == ("ממתינה לאיסוף", "סטטוס")
    # The label names the status, not the address, so the address part has none.
    assert (address.text, address.label_text, address.label_bbox) == ("בהרצל 25, באר שבע", None, None)
    assert before.bbox[0] > address.bbox[0] + address.bbox[2]      # side by side, not overlapping
    assert before.bbox[0] + before.bbox[2] == 600 and address.bbox[0] == status.bbox[0]
    assert (address.bbox[1], address.bbox[3]) == (100, 14)


def test_what_comes_after_the_address_stays_with_it():
    # A uniform mask grows to the left, so it would cover the rest of the line anyway.
    _, address = split_details([line("השליח בדרך להרצל 25, באר שבע, עד השעה 18:00")])
    assert address.text == "להרצל 25, באר שבע, עד השעה 18:00"


def test_the_address_row_itself_is_not_split():
    row = line("הרצל 25, באר שבע, קומה 3", label="כתובת")
    assert split_details([row]) == [row]
    noted = line("בית פרטי הרצל 25, באר שבע", label="כתובת")
    assert split_details([noted]) == [noted]  # all of it is the address


def test_other_lines_stay_whole():
    rows = [line("שלום דנה"), line("להרצל 25, באר שבע"), line("718204", label="מספר הזמנה")]
    assert split_details(rows) == rows


def test_a_line_without_word_boxes_stays_whole():
    # Text that was read a second time has no boxes for its words.
    row = OcrRegion("ממתינה לאיסוף בהרצל 25, באר שבע", (300, 100, 300, 14), None, None)
    assert split_details([row]) == [row]


def test_other_finders_can_mark_a_start_too():
    row = line("החבילה תימסר לדנה כהן")
    before, name = split_details([row], [lambda text: [text.index("לדנה")]])
    assert (before.text, name.text) == ("החבילה תימסר", "לדנה כהן")


def test_a_phone_after_words_is_a_region_of_its_own():
    # "עדכון ב-SMS:" was read as "עדכון :SMS-2", so the line has no label; only the number is hidden.
    before, phone = split_details([line("עדכון :SMS-2 +972-52-7654321")])
    assert (before.text, phone.text) == ("עדכון :SMS-2", "+972-52-7654321")
