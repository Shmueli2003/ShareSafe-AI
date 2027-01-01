"""Repair, first step: hide visible clue regions, then attack again (task #7).

The end-to-end tests play the evaluator: they may read ground truth to check
the attacker's guesses. hide() and the attack only get the view.
"""

import json
from pathlib import Path

import pytest

from sharesafe.attack.engine import run_attack
from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import AttackerView, MaskRegion, TextRegion
from sharesafe.evaluation.mock_view import build_view
from sharesafe.labels import parse_label_file
from sharesafe.repair.hide import hide

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"


# --- hide() on a small view ----------------------------------------------------

def text(region_id, bbox, label=None):
    return TextRegion(id=region_id, text="12345678", bbox=bbox, label_text=label, field_type=None)


def view(texts, masks=()):
    return AttackerView(image_id="test.png", texts=tuple(texts), masks=tuple(masks))


EXISTING_MASK = MaskRegion(id="m1", bbox=(270, 220, 300, 28), style="opaque", label_text="ת.ז.", field_type=None)


def test_a_hidden_text_becomes_an_opaque_mask_of_uniform_width():
    v = view([text("t1", (430, 260, 140, 28), label="מספר לקוח")], [EXISTING_MASK])

    hidden = hide(v, ["t1"], width=300)

    assert hidden.texts == ()
    assert hidden.masks == (
        EXISTING_MASK,
        # right edge kept (570), uniform width to the left; the label next to it stays visible
        MaskRegion(id="t1", bbox=(270, 260, 300, 28), style="opaque", label_text="מספר לקוח", field_type=None),
    )


def test_the_default_width_is_the_shared_uniform_mask_width():
    hidden = hide(view([text("t1", (430, 260, 140, 28))]), ["t1"])
    assert hidden.masks[0].bbox[2] == UNIFORM_MASK_WIDTH_PX


def test_regions_that_are_not_hidden_stay_as_they_were():
    keep = text("t2", (430, 300, 140, 28))
    hidden = hide(view([text("t1", (430, 260, 140, 28)), keep], [EXISTING_MASK]), ["t1"], width=300)
    assert hidden.texts == (keep,)
    assert hidden.masks[0] == EXISTING_MASK


def test_hiding_nothing_returns_the_same_view():
    v = view([text("t1", (430, 260, 140, 28))], [EXISTING_MASK])
    assert hide(v, [], width=300) == v


def test_a_region_named_twice_is_hidden_once():
    hidden = hide(view([text("t1", (430, 260, 140, 28))]), ["t1", "t1"], width=300)
    assert [m.id for m in hidden.masks] == ["t1"]


@pytest.mark.parametrize("region_id", ["t9", "m1"])  # unknown, or already hidden
def test_only_visible_text_regions_can_be_hidden(region_id):
    v = view([text("t1", (430, 260, 140, 28))], [EXISTING_MASK])
    with pytest.raises(ValueError, match=region_id):
        hide(v, [region_id], width=300)


def test_a_mask_that_would_cover_other_visible_text_covers_only_its_own():
    # t2 sits left of t1 on the same line: t1's 300px mask (270..570) would cover it.
    # Hiding the clue matters more than a uniform width, so t1 gets a box of its own size.
    v = view([text("t1", (430, 260, 140, 28)), text("t2", (300, 260, 60, 28))])
    hidden = hide(v, ["t1"], width=300)
    assert [m.bbox for m in hidden.masks] == [(430, 260, 140, 28)] and [t.id for t in hidden.texts] == ["t2"]


@pytest.mark.parametrize("bbox", [(100, 260, 400, 28), (60, 260, 140, 28)])  # wider than the mask; no room on its left
def test_a_text_the_uniform_mask_does_not_fit_is_covered_as_it_is(bbox):
    assert [m.bbox for m in hide(view([text("t1", bbox)]), ["t1"], width=300).masks] == [bbox]


# --- end to end on the canonical order screenshot ------------------------------

def canonical():
    labels = parse_label_file(json.loads(FIXTURE.read_text(encoding="utf-8")))
    v, region_to_field = build_view(labels, "baseline_opaque")
    return labels, v, region_to_field


def region_of(region_to_field, field_id):
    return next(r for r, f in region_to_field.items() if f == field_id)


def correct_reconstructions(labels, region_to_field, guesses):
    """Guesses that hit the true value of a protected field (evaluation side)."""
    protected = SCENARIOS[labels.scenario].protected
    hits = []
    for g in guesses:
        field_id = region_to_field.get(g.target_mask_id)
        if field_id is None:
            continue
        field = labels.field(field_id)
        if field.type in protected and g.value == field.value:
            hits.append((field.type, g.value))
    return sorted(set(hits))


def test_before_repair_the_id_and_the_full_name_are_reconstructed():
    labels, v, region_to_field = canonical()
    assert correct_reconstructions(labels, region_to_field, run_attack(v)) == [
        ("full_name", "דנה כהן"), ("national_id", "123456782"),
    ]


def test_hiding_the_customer_number_stops_the_id_reconstruction():
    labels, v, region_to_field = canonical()
    customer_number = region_of(region_to_field, "f3")

    after = run_attack(hide(v, [customer_number]))

    assert [h for h in correct_reconstructions(labels, region_to_field, after) if h[0] == "national_id"] == []
    assert [g for g in after if g.route == "id_check_digit"] == []  # no 8-digit clue is left


def test_hiding_customer_number_and_username_leaves_no_correct_reconstruction():
    # canonical repair test: 2 regions hidden, 0 correct reconstructions, order number still visible
    labels, v, region_to_field = canonical()
    to_hide = [region_of(region_to_field, "f3"), region_of(region_to_field, "f5")]

    repaired = hide(v, to_hide)

    assert len(repaired.masks) - len(v.masks) == 2
    assert correct_reconstructions(labels, region_to_field, run_attack(repaired)) == []
    assert run_attack(repaired) == []  # no guess at all: the repair -> re-attack loop can stop here
    assert region_of(region_to_field, "f9") in [t.id for t in repaired.texts]  # order number
