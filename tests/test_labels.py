"""Label-file loading and validation (contract v0.2, task #1)."""

import copy
import json
from pathlib import Path

import pytest

from sharesafe.labels import LabelError, load_label_file, parse_label_file

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"


def canonical() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def field(data: dict, field_id: str) -> dict:
    return next(f for f in data["fields"] if f["id"] == field_id)


def test_loads_canonical_fixture():
    labels = load_label_file(FIXTURE)

    assert labels.image == "order_canonical.png"
    assert labels.image_size == (1080, 1920)
    assert labels.scenario == "customer_service"
    assert labels.kind == "real_clue"
    assert labels.field("f2").value == "123456782"
    assert labels.field("f2").bbox == (410, 220, 160, 28)
    assert labels.field("f2").label_bbox == (580, 220, 40, 28)
    assert labels.field("f1").label_text is None
    assert labels.field("f1").label_bbox is None
    assert [c.target_field for c in labels.clues] == ["f2", "f4", "f4"]

    version = labels.version("baseline_opaque")
    assert [m.field_id for m in version.masks] == ["f2", "f4", "f6", "f7", "f8"]
    assert version.masks[0].bbox == (370, 220, 200, 28)
    assert version.masks[0].style == "opaque"


def test_unknown_version_name_raises():
    labels = load_label_file(FIXTURE)
    with pytest.raises(LabelError, match="presidio"):
        labels.version("presidio")


def test_mask_without_field_is_allowed():
    # e.g. a Presidio false positive that covers no field
    data = canonical()
    data["versions"][0]["masks"].append(
        {"field_id": None, "bbox": [100, 900, 200, 28], "style": "opaque"}
    )
    labels = parse_label_file(data)
    assert labels.version("baseline_opaque").masks[-1].field_id is None


@pytest.mark.parametrize("kind, is_real_flags", [
    ("control", [False, False, False]),
    ("real_clue", [False, True, False]),
])
def test_kind_consistent_with_clues_is_accepted(kind, is_real_flags):
    data = canonical()
    data["kind"] = kind
    for clue, flag in zip(data["clues"], is_real_flags):
        clue["is_real"] = flag
    assert parse_label_file(data).kind == kind


def test_clean_image_without_clues_is_accepted():
    data = canonical()
    data["kind"] = "clean"
    data["clues"] = []
    assert parse_label_file(data).kind == "clean"


def _set(path, value):
    """Return a mutation that sets data[path...] = value."""
    def mutate(data):
        target = data
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


INVALID = {
    "schema_version": (_set(["schema_version"], 2), "schema_version"),
    "image_size_three_numbers": (_set(["image_size"], [1080, 1920, 3]), "image_size"),
    "unknown_scenario": (_set(["scenario"], "public_chat"), "scenario"),
    "unknown_kind": (_set(["kind"], "maybe"), "kind"),
    "unknown_field_type": (_set(["fields", 1, "type"], "passport"), "passport"),
    "field_type_null": (_set(["fields", 1, "type"], None), "type"),
    "duplicate_field_id": (_set(["fields", 2, "id"], "f2"), "duplicate"),
    "bbox_three_numbers": (_set(["fields", 1, "bbox"], [410, 220, 160]), "bbox"),
    "bbox_negative": (_set(["fields", 1, "bbox"], [-1, 220, 160, 28]), "bbox"),
    "bbox_zero_width": (_set(["fields", 1, "bbox"], [410, 220, 0, 28]), "bbox"),
    "bbox_float": (_set(["fields", 1, "bbox"], [410.5, 220, 160, 28]), "bbox"),
    "label_bbox_without_text": (_set(["fields", 1, "label_text"], None), "label"),
    "value_not_nfc": (_set(["fields", 6, "value"], "café@example.com"), "NFC"),
    "label_not_nfc": (_set(["fields", 1, "label_text"], "é"), "NFC"),
    "clue_missing_field": (_set(["clues", 0, "field_id"], "f99"), "f99"),
    "clue_missing_target": (_set(["clues", 0, "target_field"], "f98"), "f98"),
    "clue_unknown_route": (_set(["clues", 0, "route"], "mask_width"), "mask_width"),
    "clue_is_real_not_bool": (_set(["clues", 0, "is_real"], "yes"), "is_real"),
    "kind_clean_but_has_clues": (_set(["kind"], "clean"), "kind"),
    "kind_control_but_clue_is_real": (_set(["kind"], "control"), "kind"),
    "mask_unknown_field": (_set(["versions", 0, "masks", 0, "field_id"], "f42"), "f42"),
    "mask_style_presidio": (_set(["versions", 0, "masks", 0, "style"], "presidio"), "style"),
    # image is 1080 x 1920
    "field_outside_image": (_set(["fields", 2, "bbox"], [1000, 260, 140, 28]), "outside"),
    "label_outside_image": (_set(["fields", 1, "label_bbox"], [580, 1900, 40, 28]), "outside"),
    "mask_outside_image": (
        lambda d: d["versions"][0]["masks"].append(
            {"field_id": None, "bbox": [1000, 900, 200, 28], "style": "opaque"}), "outside"),
    "same_field_masked_twice_in_a_version": (
        lambda d: d["versions"][0]["masks"].append(
            {"field_id": "f2", "bbox": [370, 220, 200, 28], "style": "blur"}), "f2"),
    # the mask says it hides f2 but sits elsewhere: f2 would be both visible and "masked"
    "mask_does_not_overlap_its_field": (
        _set(["versions", 0, "masks", 0, "bbox"], [370, 900, 200, 28]), "overlap"),
    "duplicate_version_name": (
        lambda d: d["versions"].append(copy.deepcopy(d["versions"][0])), "duplicate"),
    "missing_fields_key": (lambda d: d.pop("fields"), "fields"),
}


@pytest.mark.parametrize("name", INVALID)
def test_invalid_label_file_is_rejected(name):
    mutate, message = INVALID[name]
    data = canonical()
    mutate(data)
    with pytest.raises(LabelError, match=message):
        parse_label_file(data)


def test_canonical_baseline_masks_fully_cover_their_fields():
    labels = load_label_file(FIXTURE)
    for mask in labels.version("baseline_opaque").masks:
        fx, fy, fw, fh = labels.field(mask.field_id).bbox
        mx, my, mw, mh = mask.bbox
        assert mx <= fx and my <= fy and fx + fw <= mx + mw and fy + fh <= my + mh, mask


def test_kind_real_clue_without_real_clue_is_rejected():
    data = canonical()
    for clue in data["clues"]:
        clue["is_real"] = False
    with pytest.raises(LabelError, match="kind"):
        parse_label_file(data)
