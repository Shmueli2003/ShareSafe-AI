"""Read the visible text of a screenshot with Tesseract, as label/value regions (task #6).

How a page is read (measured on the 22-image prototype set: 241 of 242 field
values read exactly; sharesafe/evaluation/baseline_check.py):
1. Layout: one Tesseract pass over the page, enlarged 1.5x (Hebrew + English),
   gives the box, the text and the confidence of every word. Screenshot text is
   small for Tesseract; 1.5x read more values than 1x, 2x or 3x on our layouts.
2. Rows: words whose vertical centres are close form one row. A row is not
   Tesseract's own "line": a label and its value can be far apart and Tesseract
   may put them in different columns.
3. Label and value: in a right-to-left row the label comes first, on the right,
   and ends with ":". The words up to that colon are the label; everything to
   their left is the value. When OCR missed the colon, the first one to three
   words still count as a label if they are a known label. If they are not
   (the layout pass read "סטטוס" as "01000"), but a wide gap separates them from
   the rest of the row, that right part is read again with the Hebrew model;
   if it is then a known label, the row is split there. A label that ended with a
   colon but is not a known one ("DY משתמש") is read again in the same way.
   A row with no label is one region (a greeting, a username, a heading).
4. Reading each value: Hebrew text is read well in the layout pass, so a value
   with Hebrew letters keeps that text. A value with no Hebrew (digits, an
   email, a username), or with a word that mixes Hebrew letters and Latin
   letters or digits (an email the layout pass misread as "6וקחו4א606"), is read
   again: its crop is enlarged 2x and read as one line (psm 7) with the English
   model, and that read is used. Any other value with low confidence is read
   again the same way, and the read with the higher confidence wins. The Hebrew
   model garbles Latin digits next to Hebrew (a phone "054-6602368" became "18").
5. Cleaning: invisible direction marks (U+200E, U+200F, ...) are removed, the
   text is NFC-normalized and spaces are collapsed.

Settings: SHARESAFE_TESSERACT (path of tesseract.exe; default: on PATH, else the
usual Windows install folder) and TESSDATA_PREFIX (folder with heb.traineddata
and eng.traineddata from tessdata_best).
"""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sharesafe.contracts import BBox

LAYOUT_LANG = "heb+eng"
LAYOUT_SCALE = 1.5  # enlargement of the page before the layout pass
SCALE = 2          # enlargement before reading a region
PAD = 4            # pixels added around a region crop
WINDOWS_DEFAULT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

BIDI_MARKS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
HEBREW_LETTER = re.compile("[\u05d0-\u05ea]")
# One word with both Hebrew letters and Latin letters or digits: Latin text the
# Hebrew model misread ("6וקחו4א606"). Real Hebrew values keep digits apart ("הרצל 25").
MIXED_WORD = re.compile(r"(?=\S*[\u05d0-\u05ea])(?=\S*[0-9A-Za-z@])\S+")
LABEL_END = re.compile(r"[:׃]\s*$")  # a colon (or Hebrew sof pasuq) ends a label
LOW_CONFIDENCE = 75  # mean word confidence (0-100) below which a value is read again
WIDE_GAP = 3         # a label gap is wider than this many word heights
MIN_WORD_HEIGHT = 6  # pixels; smaller "words" are specks, ignored for a row's height


@dataclass(frozen=True)
class Word:
    text: str
    bbox: BBox
    conf: float = 100.0  # Tesseract's confidence, 0-100


@dataclass(frozen=True)
class OcrRegion:
    """One visible value (or a row with no label) and the label next to it."""
    text: str
    bbox: BBox
    label_text: str | None
    label_bbox: BBox | None
    words: tuple[Word, ...] = ()  # the words of the value in reading order; empty if it was read again


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", BIDI_MARKS.sub("", text))
    return " ".join(text.split())


def union(boxes: list[BBox]) -> BBox:
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def text_band(words: list[Word]) -> BBox:
    """The box of a run of words on one row, without a word box that is too tall.

    Tesseract sometimes gives a word a box much taller than the line (it also
    takes in the bottom of the line above, e.g. the greeting over a small
    username). Reading again inside such a box fails ("@orershapiat?" instead of
    "@omer.shapira99"), and a mask would reach into the next row. So the top and
    bottom come only from words no taller than 1.5 times the shortest one; the
    left and right edges come from all the words. Specks under MIN_WORD_HEIGHT
    (a dot read as "₪") do not count as the shortest word, or they would shrink
    the band to a sliver.
    """
    real = [w for w in words if w.bbox[3] >= MIN_WORD_HEIGHT] or words
    shortest = min(w.bbox[3] for w in real)
    normal = [w for w in real if w.bbox[3] <= 1.5 * shortest]
    x0 = min(w.bbox[0] for w in words); x1 = max(w.bbox[0] + w.bbox[2] for w in words)
    y0 = min(w.bbox[1] for w in normal); y1 = max(w.bbox[1] + w.bbox[3] for w in normal)
    return (x0, y0, x1 - x0, y1 - y0)


def group_rows(words: list[Word]) -> list[list[Word]]:
    """Words on the same visual row, rows top to bottom, words right to left."""
    rows: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.bbox[1] + w.bbox[3] / 2):
        cy = w.bbox[1] + w.bbox[3] / 2
        if rows:
            last = union([x.bbox for x in rows[-1]])
            if abs(cy - (last[1] + last[3] / 2)) <= max(last[3], w.bbox[3]) / 2:
                rows[-1].append(w)
                continue
        rows.append([w])
    return [sorted(r, key=lambda w: -(w.bbox[0] + w.bbox[2])) for r in rows]


def split_label(row: list[Word], is_label=None) -> tuple[list[Word], list[Word]]:
    """(label words, value words) of a right-to-left row; no label -> ([], row).

    is_label(text) tells whether a text is a known label (default:
    masking.infer_field_type); it is only used when OCR missed the colon.
    """
    for i, w in enumerate(row):
        if LABEL_END.search(w.text) and i + 1 < len(row):
            return row[: i + 1], row[i + 1:]
    if is_label is None:
        from sharesafe.masking.field_inference import infer_field_type
        is_label = lambda text: infer_field_type(text) is not None  # noqa: E731
    if is_label(row_text(row)):  # the whole row is a label ("שם מלא:" beside a mask): no value to cut off
        return [], row
    for n in (3, 2, 1):  # the longest known label first ("מספר הזמנה" before "מספר")
        if n < len(row) and is_label(" ".join(w.text for w in row[:n])):
            return row[:n], row[n:]
    return [], row


def wide_gap_split(row: list[Word]) -> int | None:
    """The number of right-hand words before the widest gap, if it is wide enough."""
    height = max(w.bbox[3] for w in row)
    best, best_gap = None, WIDE_GAP * height
    for i in range(1, min(4, len(row))):
        right, left = row[i - 1], row[i]  # right-to-left order
        gap = right.bbox[0] - (left.bbox[0] + left.bbox[2])
        if gap > best_gap:
            best, best_gap = i, gap
    return best


REQUIRED_LANGS = {"heb", "eng"}


def tesseract():
    """pytesseract, pointed at the Tesseract program, with the Hebrew and English models checked."""
    import pytesseract
    cmd = os.environ.get("SHARESAFE_TESSERACT") or shutil.which("tesseract")
    if not cmd and WINDOWS_DEFAULT.exists():
        cmd = str(WINDOWS_DEFAULT)
    if not cmd:
        raise RuntimeError("Tesseract not found: install it or set SHARESAFE_TESSERACT")
    pytesseract.pytesseract.tesseract_cmd = cmd
    check_languages(cmd, os.environ.get("TESSDATA_PREFIX", ""))
    return pytesseract


@lru_cache(maxsize=None)
def check_languages(cmd: str, tessdata: str) -> None:
    """Stop with a clear error if a model is missing.

    Without heb.traineddata Tesseract does not fail: it reads with what it has,
    and every Hebrew label and name is lost without a word. Checked once per
    Tesseract program and model folder.
    """
    import pytesseract
    missing = REQUIRED_LANGS - set(pytesseract.get_languages(config=""))
    if missing:
        raise RuntimeError(
            f"Tesseract has no {sorted(missing)} model: put heb.traineddata and eng.traineddata "
            f"from tessdata_best in a folder and set TESSDATA_PREFIX to it (now: {tessdata or 'not set'})")


def words_of(image, lang: str, config: str = "") -> list[Word]:
    pt = tesseract()
    data = pt.image_to_data(image, lang=lang, config=config, output_type=pt.Output.DICT)
    return [Word(clean(t), (data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
                 float(data["conf"][i]))
            for i, t in enumerate(data["text"]) if clean(t)]


def layout_words(image) -> list[Word]:
    """Every word of the page, read on an enlarged copy; boxes in the pixels of the image itself."""
    from PIL import Image
    large = image.resize((round(image.width * LAYOUT_SCALE), round(image.height * LAYOUT_SCALE)), Image.LANCZOS)
    words = []
    for word in words_of(large, LAYOUT_LANG):
        x, y, w, h = (round(v / LAYOUT_SCALE) for v in word.bbox)
        words.append(Word(word.text, (x, y, max(w, 1), max(h, 1)), word.conf))
    return words


def mean_conf(words: list[Word]) -> float:
    return sum(w.conf for w in words) / len(words) if words else 0.0


def read_again(image, box: BBox, lang: str) -> tuple[str, float]:
    """Read one box again, enlarged, as one line: (text, mean confidence)."""
    from PIL import Image
    x, y, w, h = box
    # Stay inside the image: PIL fills a crop outside it with black, which confuses Tesseract.
    crop = image.crop((max(0, x - PAD), max(0, y - PAD),
                       min(image.width, x + w + PAD), min(image.height, y + h + PAD)))
    crop = crop.resize((crop.width * SCALE, crop.height * SCALE), Image.LANCZOS)
    words = words_of(crop, lang, "--psm 7")
    return " ".join(w.text for w in words), mean_conf(words)


def read_label_again(image, box: BBox) -> str | None:
    """A known label read in this box on a second try (also with the Hebrew model alone), or None."""
    from sharesafe.masking.field_inference import infer_field_type
    for lang in (LAYOUT_LANG, "heb"):
        text = LABEL_END.sub("", read_again(image, box, lang)[0]).strip()
        if infer_field_type(text) is not None:
            return text
    return None


def row_text(words: list[Word]) -> str:
    """The words of a right-to-left row in reading order (right to left)."""
    return " ".join(w.text for w in words)


def read_regions(image_path: str | Path) -> list[OcrRegion]:
    """Every visible label/value region of a screenshot, top to bottom."""
    from PIL import Image
    with Image.open(image_path) as img:
        image = img.convert("L")
    from sharesafe.masking.field_inference import infer_field_type
    regions = []
    for row in group_rows(layout_words(image)):
        label_words, value_words = split_label(row)
        label = LABEL_END.sub("", row_text(label_words)).strip() if label_words else None
        if not label_words and (n := wide_gap_split(row)):
            # The label may have been misread: read the right part again in Hebrew.
            known = read_label_again(image, union([w.bbox for w in row[:n]]))
            if known:
                label_words, value_words, label = row[:n], row[n:], known
        elif label and infer_field_type(label) is None:
            label = read_label_again(image, union([w.bbox for w in label_words])) or label

        value_box = text_band(value_words)
        text, conf, words = row_text(value_words), mean_conf(value_words), tuple(value_words)
        if not label_words and len(row) <= 3 and not HEBREW_LETTER.search(text):
            # Beside a mask a label is alone on its row; a short Latin row may be one that was misread.
            known = read_label_again(image, value_box)
            if known:
                regions.append(OcrRegion(text=known, bbox=value_box, label_text=None, label_bbox=None))
                continue
        latin_value = not HEBREW_LETTER.search(text) or MIXED_WORD.search(text)
        is_known_label = infer_field_type(text) is not None  # the first reading was right, however unsure
        if not is_known_label and (latin_value or conf < LOW_CONFIDENCE):
            # Latin (written left to right) or unsure: read again with the English model.
            latin, latin_conf = read_again(image, value_box, "eng")
            if latin and (latin_value or latin_conf > conf):  # an empty re-read keeps the layout text
                text, words = latin, ()
        regions.append(OcrRegion(text=text, bbox=value_box, label_text=label or None,
                                 label_bbox=text_band(label_words) if label_words else None, words=words))
    return regions
