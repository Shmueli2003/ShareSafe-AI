"""Task #6: baseline masking (which regions to hide, the view, and the real pipeline).

The decision and view tests are pure and run everywhere. The pipeline tests
need Tesseract with the tessdata_best heb/eng models, Presidio with
en_core_web_sm, and Chromium; they are skipped without them.
"""

import pytest

from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.masking.baseline import MaskDecision, build_view, decide, mask_box, same_height
from sharesafe.masking.recognizers import find_all
from sharesafe.ocr.tesseract import OcrRegion

SCENARIO = SCENARIOS["customer_service"]


def region(text, x, y, label=None, w=90):
    label_bbox = (x + w + 60, y, 50, 14) if label else None
    return OcrRegion(text=text, bbox=(x, y, w, 14), label_text=label, label_bbox=label_bbox)


REGIONS = [
    region("שלום דנה", 660, 120),
    region("@dana.cohen84", 640, 150),
    region("425213", 540, 250, "מספר הזמנה"),
    region("נשלחה", 550, 320, "סטטוס"),
    region("דנה כהן", 540, 400, "שם מלא"),
    region("123456782", 510, 440, "ת.ז."),
    region("12345678", 520, 480, "מספר לקוח"),
    region("052-7654321", 500, 510, "טלפון"),
    region("dana.cohen84@example.com", 360, 550, "דוא״ל", w=240),
    region("הרצל 25, באר שבע", 470, 590, "כתובת"),
    region("לשאלות: dana.cohen84@example.com", 300, 640),  # an email with no field label
]


def chosen(regions):
    return {(r.text, field_type, reason) for r, field_type, reason in decide(regions, SCENARIO, find_all)}


def test_protected_fields_are_chosen_by_label():
    by_label = {(t, f) for t, f, reason in chosen(REGIONS) if reason == "label"}
    assert by_label == {("דנה כהן", "full_name"), ("123456782", "national_id"), ("052-7654321", "phone"),
                        ("dana.cohen84@example.com", "email"), ("הרצל 25, באר שבע", "address")}


def test_a_detail_without_a_label_is_chosen_by_the_recognizer():
    assert ("לשאלות: dana.cohen84@example.com", "email", "recognizer") in chosen(REGIONS)


def test_needed_and_clue_fields_are_not_masked():
    masked = {t for t, _, _ in chosen(REGIONS)}
    for kept in ("425213", "נשלחה", "12345678", "@dana.cohen84", "שלום דנה"):
        assert kept not in masked


def test_a_needed_field_is_never_masked_even_if_a_recognizer_fires():
    # A 9-digit order number that happens to pass the check digit stays visible.
    odd = [region("123456782", 540, 250, "מספר הזמנה")]
    assert chosen(odd) == set()


def test_masks_have_the_uniform_width_anchored_right_and_span_the_row():
    warnings = []
    r = OcrRegion("052-7654321", (500, 510, 90, 20), "טלפון", (650, 514, 40, 14))
    # Right edge kept (590), width uniform, height = the row (510..530) plus 3px above and below.
    assert mask_box(r, UNIFORM_MASK_WIDTH_PX, warnings) == (290, 507, UNIFORM_MASK_WIDTH_PX, 26)
    assert warnings == []


def test_a_region_too_wide_is_covered_whole_with_a_warning():
    warnings = []
    wide = region("x" * 80, 10, 10, w=UNIFORM_MASK_WIDTH_PX + 20)
    assert mask_box(wide, UNIFORM_MASK_WIDTH_PX, warnings) == (10, 7, UNIFORM_MASK_WIDTH_PX + 20, 20)
    assert len(warnings) == 1


def test_masks_get_the_same_height_unless_it_would_touch_another_region():
    a = OcrRegion("123456782", (510, 440, 90, 13), "ת.ז.", (700, 440, 30, 13))
    b = OcrRegion("052-7654321", (500, 510, 100, 25), "טלפון", (700, 512, 40, 17))
    # The taller ID box would span y 431..462; this region starts at 458.
    close = OcrRegion("12345678", (520, 458, 80, 13), "מספר לקוח", (650, 458, 80, 13))
    masks = [MaskDecision(a, "national_id", "label", (300, 437, 300, 19)),
             MaskDecision(b, "phone", "label", (300, 507, 300, 31))]
    tall = same_height(masks, [a, b])
    assert {m.bbox[3] for m in tall} == {31}
    # With a region just below the ID, a taller ID mask would cover it: it keeps its height.
    kept = same_height(masks, [a, b, close])
    assert kept[0].bbox == (300, 437, 300, 19)


def test_view_holds_visible_texts_and_typed_masks():
    masks = [MaskDecision(r, f, why, mask_box(r, UNIFORM_MASK_WIDTH_PX, []))
             for r, f, why in decide(REGIONS, SCENARIO, find_all)]
    view = build_view("demo.png", REGIONS, masks)
    assert {m.field_type for m in view.masks} == {"full_name", "national_id", "phone", "email", "address", None}
    visible = {t.text: t.field_type for t in view.texts}
    assert visible["12345678"] == "customer_number" and visible["425213"] == "order_number"
    assert "123456782" not in visible and "דנה כהן" not in visible
    assert [t.id for t in view.texts] == [f"t{i}" for i in range(1, len(view.texts) + 1)]


# --- the real pipeline: Tesseract + Presidio on rendered screenshots -----------------

def tools_or_skip():
    pytest.importorskip("pytesseract")
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("playwright")
    from sharesafe.ocr.tesseract import tesseract
    try:
        pt = tesseract()
        langs = set(pt.get_languages(config=""))
    except Exception as e:  # Tesseract not installed
        pytest.skip(f"Tesseract not available: {e}")
    if not {"heb", "eng"} <= langs:
        pytest.skip("Tesseract heb/eng models not found (set TESSDATA_PREFIX to tessdata_best)")
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy model missing: python -m spacy download en_core_web_sm")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    tools_or_skip()
    from sharesafe.generator.build import generate_many
    from sharesafe.masking.baseline import baseline_mask
    out = tmp_path_factory.mktemp("baseline")
    try:
        labels = generate_many([0], out, "demo") + generate_many([21], out, "demo_control")
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    results = {lab["image"]: baseline_mask(out / lab["image"], out / f"masked_{lab['image']}")
               for lab in labels}
    return out, labels, results


def test_presidio_finds_our_israeli_details():
    tools_or_skip()
    from sharesafe.masking.detect import detect
    text = "ת.ז. 123456782 טלפון 052-7654321 מייל dana.cohen84@example.com"
    assert sorted(d.field_type for d in detect(text)) == ["email", "national_id", "phone"]
    assert detect("ת.ז. 123456789") == []  # wrong check digit


def test_demo_masks_exactly_the_five_protected_fields(demo):
    from sharesafe.contracts import boxes_overlap
    out, labels, results = demo
    for lab in labels:
        boxes = [m.bbox for m in results[lab["image"]].masks]
        covered = {f["type"] for f in lab["fields"] if any(boxes_overlap(tuple(f["bbox"]), b) for b in boxes)}
        assert covered == set(SCENARIO.protected)


def test_demo_username_is_read_exactly(demo):
    _, labels, results = demo
    texts = {t.text for t in results[labels[0]["image"]].view.texts}
    assert "@dana.cohen84" in texts and "12345678" in texts and "שלום דנה" in texts


def test_attack_on_the_ocr_view_matches_the_prototype_card(demo):
    # Demo: ID 123456782 and דנה כהן are the first guesses for their masks.
    # Demo control: the ID guess is 481516235 (wrong).
    from sharesafe.attack.engine import run_attack
    _, labels, results = demo
    firsts = []
    for lab in labels:
        view = results[lab["image"]].view
        guesses = run_attack(view)
        first = {}
        for m in view.masks:
            g = next((g for g in guesses if g.target_mask_id == m.id), None)
            if g:
                first[m.field_type] = g.value
        firsts.append(first)
    assert firsts[0] == {"national_id": "123456782", "full_name": "דנה כהן"}
    assert firsts[1] == {"national_id": "481516235"}


def test_a_missing_hebrew_model_stops_with_a_clear_error(monkeypatch):
    # Without heb.traineddata Tesseract would read on silently and lose every Hebrew label.
    pytesseract = pytest.importorskip("pytesseract")
    from sharesafe.ocr import tesseract as ocr
    monkeypatch.setattr(pytesseract, "get_languages", lambda config="": ["eng", "osd"])
    ocr.check_languages.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="heb"):
            ocr.check_languages("tesseract", "")
    finally:
        ocr.check_languages.cache_clear()
