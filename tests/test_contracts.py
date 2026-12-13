"""Shared contract types (contract v0.2, task #1)."""

import pytest

from sharesafe.contracts import (
    AttackerView,
    Guess,
    MaskRegion,
    Scenario,
    TextRegion,
    uniform_mask_bbox,
)


# --- uniform mask width, anchored right (Hebrew labels sit to the right of the value) ---

def test_uniform_mask_is_anchored_to_the_right_edge():
    # field 410..570, W=200 -> mask 370..570, so the label at 580 stays visible
    assert uniform_mask_bbox((410, 220, 160, 28), 200) == (370, 220, 200, 28)


def test_uniform_mask_of_field_exactly_w_wide_is_the_field_box():
    assert uniform_mask_bbox((370, 220, 200, 28), 200) == (370, 220, 200, 28)


def test_no_room_to_the_left_of_the_field_raises():
    # field 10..100, W=200 -> the box would start at x=-100, off the image
    with pytest.raises(ValueError, match="left"):
        uniform_mask_bbox((10, 20, 90, 28), 200)


def test_box_that_starts_exactly_at_the_image_edge_is_allowed():
    assert uniform_mask_bbox((110, 20, 90, 28), 200) == (0, 20, 200, 28)


def test_field_wider_than_uniform_width_raises():
    # prototype rule: stop with a clear error; general handling in task #24
    with pytest.raises(ValueError, match="wider"):
        uniform_mask_bbox((300, 220, 201, 28), 200)


# --- view regions ---

def test_mask_style_must_be_opaque_or_blur():
    with pytest.raises(ValueError, match="style"):
        MaskRegion(id="m1", bbox=(0, 0, 10, 10), style="presidio",
                   label_text=None, field_type=None)


def test_unknown_field_type_is_rejected():
    with pytest.raises(ValueError, match="passport"):
        TextRegion(id="t1", text="x", bbox=(0, 0, 10, 10),
                   label_text=None, field_type="passport")


def test_bbox_must_have_positive_size():
    with pytest.raises(ValueError, match="bbox"):
        TextRegion(id="t1", text="x", bbox=(0, 0, 0, 10),
                   label_text=None, field_type=None)


def test_region_ids_must_be_unique_across_texts_and_masks():
    text = TextRegion(id="r1", text="x", bbox=(0, 0, 10, 10), label_text=None, field_type=None)
    mask = MaskRegion(id="r1", bbox=(0, 20, 10, 10), style="opaque", label_text=None, field_type=None)
    with pytest.raises(ValueError, match="r1"):
        AttackerView(image_id="img.png", texts=(text,), masks=(mask,))


# --- Guess ---

def test_guess_clue_ids_given_as_list_become_a_tuple_so_guesses_are_hashable():
    guess = Guess(target_mask_id="m1", target_type="national_id", value="123456782",
                  clue_ids=["t2"], route="id_check_digit", n_candidates=1)
    assert guess.clue_ids == ("t2",)
    assert len({guess, guess}) == 1


def test_guess_candidate_count_must_be_positive_when_given():
    with pytest.raises(ValueError, match="n_candidates"):
        Guess(target_mask_id="m1", target_type="national_id", value="123456782",
              clue_ids=("t2",), route="id_check_digit", n_candidates=0)


# --- Scenario ---

def test_a_field_type_cannot_be_both_protected_and_needed():
    with pytest.raises(ValueError, match="order_number"):
        Scenario(name="bad", protected=frozenset({"order_number"}),
                 needed=frozenset({"order_number"}))
