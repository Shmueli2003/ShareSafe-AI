"""Split a line of text where a personal detail starts, so only the detail is hidden (task #19).

The repair hides a region as one unit. In "סטטוס: ממתינה לאיסוף בהרצל 25, באר שבע"
the status is needed and the address is a leak, so they have to be two regions:
"ממתינה לאיסוף" with the label "סטטוס", and "בהרצל 25, באר שבע" with no label. The same for a full name
or a phone number in a sentence ("נמסרה לדנה כהן").
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from sharesafe.attack.routes.address import addresses_in
from sharesafe.masking.field_inference import infer_field_type
from sharesafe.masking.names import name_starts
from sharesafe.masking.recognizers import find_phones
from sharesafe.ocr.tesseract import OcrRegion, text_band

# A finder gives the places in a text where a detail starts (character offsets).
Finder = Callable[[str], Iterable[int]]


def address_starts(text: str) -> list[int]:
    return [a.start for a in addresses_in(text)]


def phone_starts(text: str) -> list[int]:
    return [d.start for d in find_phones(text)]


def split_details(regions: Sequence[OcrRegion], finders: Sequence[Finder] = (address_starts, name_starts, phone_starts)) -> list[OcrRegion]:
    """The same regions, with every line that has a detail in its middle cut in two where it starts.

    The rest of the line stays with the detail: a uniform mask grows to the left,
    over it, in any case.
    """
    result = []
    for region in regions:
        # The row of an address or a name is all detail; without word boxes there is no place to cut.
        starts = [] if infer_field_type(region.label_text) in ("address", "full_name") or not region.words else [
            s for find in finders for s in find(region.text) if s > 0]
        result.extend(_cut(region, min(starts)) if starts else [region])
    return result


def _cut(region: OcrRegion, start: int) -> list[OcrRegion]:
    n = len(region.text[:start].split())  # words before the detail
    if not region.text[start - 1].isspace():
        n -= 1  # it starts inside a word ("(+972...", "wa.me/972...", "לדנה"): the whole word goes with it
    if not 0 < n < len(region.words):
        return [region]
    before, detail = region.words[:n], region.words[n:]
    return [
        OcrRegion(" ".join(w.text for w in before), text_band(list(before)), region.label_text, region.label_bbox, before),
        OcrRegion(" ".join(w.text for w in detail), text_band(list(detail)), None, None, detail),
    ]
