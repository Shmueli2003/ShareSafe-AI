"""MOCK attacker view built from a label file (evaluation/mock_view.py, task #1).

The mock stands in for OCR + mask detection in the prototype. It must give the
attacker only what is visible in the masked image.
"""

import json
from pathlib import Path

import pytest

from sharesafe.evaluation import mock_view
from sharesafe.labels import parse_label_file

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"
MASKED_FIELD_IDS = ["f2", "f4", "f6", "f7", "f8"]
MASKED_VALUES = ["123456782", "דנה כהן", "052-7654321", "dana.cohen84@example.com",
                 "הרצל 25, באר שבע"]


def canonical() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def build(data: dict):
    return mock_view.build_view(parse_label_file(data), "baseline_opaque")


def test_texts_are_the_unmasked_fields_with_local_ids():
    view, _ = build(canonical())
    assert [(t.id, t.text) for t in view.texts] == [
        ("t1", "שלום דנה"),
        ("t2", "12345678"),
        ("t3", "@dana.cohen84"),
        ("t4", "100245"),
        ("t5", "13.12.2026"),
        ("t6", "נשלחה"),
    ]
    assert view.texts[1].bbox == (430, 260, 140, 28)
    assert view.texts[1].label_text == "מספר לקוח"


def test_masks_come_from_the_version_with_their_visible_labels():
    view, _ = build(canonical())
    assert [(m.id, m.bbox, m.style, m.label_text) for m in view.masks] == [
        ("m1", (270, 220, 300, 28), "opaque", "ת.ז."),
        ("m2", (270, 300, 300, 28), "opaque", "שם מלא"),
        ("m3", (270, 380, 300, 28), "opaque", "טלפון"),
        ("m4", (270, 420, 300, 28), "opaque", "דוא\"ל"),
        ("m5", (270, 460, 300, 28), "opaque", "כתובת"),
    ]


def test_image_id_is_the_masked_version_image():
    view, _ = build(canonical())
    assert view.image_id == "order_canonical.baseline_opaque.png"


def test_no_masked_value_reaches_the_view():
    view, _ = build(canonical())
    dumped = repr(view)
    for value in MASKED_VALUES:
        assert value not in dumped


def test_region_to_field_map_is_returned_separately_for_evaluation():
    _, region_to_field = build(canonical())
    assert region_to_field == {
        "t1": "f1", "t2": "f3", "t3": "f5", "t4": "f9", "t5": "f10", "t6": "f11",
        "m1": "f2", "m2": "f4", "m3": "f6", "m4": "f7", "m5": "f8",
    }


def test_a_label_under_a_mask_is_not_visible():
    data = canonical()
    # an extra mask over the label of the customer number and the label of the ID
    data["versions"][0]["masks"].append(
        {"field_id": None, "bbox": [575, 215, 100, 70], "style": "opaque"}
    )
    view, region_to_field = build(data)
    assert view.texts[1].text == "12345678"
    assert view.texts[1].label_text is None
    assert view.masks[0].label_text is None
    assert region_to_field["m6"] is None


def test_a_field_partly_under_a_mask_is_not_visible():
    data = canonical()
    # covers only the left part of the customer number (430..570)
    data["versions"][0]["masks"].append(
        {"field_id": None, "bbox": [400, 260, 50, 28], "style": "blur"}
    )
    view, _ = build(data)
    assert "12345678" not in [t.text for t in view.texts]


def test_field_type_is_inferred_from_the_visible_label_only(monkeypatch):
    seen = []

    def fake_infer(label_text):
        seen.append(label_text)
        return {"ת.ז.": "national_id", "מספר הזמנה": "order_number"}.get(label_text)

    monkeypatch.setattr(mock_view, "infer_field_type", fake_infer)
    view, _ = build(canonical())

    assert view.masks[0].field_type == "national_id"
    assert view.texts[3].field_type == "order_number"
    assert view.texts[1].field_type is None  # "מספר לקוח" is not mapped by the fake
    assert set(seen) <= {t.label_text for t in view.texts} | {m.label_text for m in view.masks}


def test_view_does_not_change_when_ground_truth_changes():
    """Rule 1: hidden values, field types under masks, is_real and kind never reach the view."""
    original, original_map = build(canonical())

    data = canonical()
    for f in data["fields"]:
        if f["id"] in MASKED_FIELD_IDS:
            f["value"] = "000000000"
            f["type"] = "free_text"
    data["kind"] = "control"
    for clue in data["clues"]:
        clue["is_real"] = False
    changed, changed_map = build(data)

    assert changed == original
    assert changed_map == original_map


def test_unknown_version_raises():
    with pytest.raises(Exception, match="presidio"):
        mock_view.build_view(parse_label_file(canonical()), "presidio")
