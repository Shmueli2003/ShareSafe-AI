"""Repair, first step: hide visible clue regions (task #7).

hide() returns what the attacker would see after the given text regions are
covered: each one becomes an opaque mask of uniform width, drawn with the same
formula as the baseline masks (contracts.uniform_mask_bbox), so a later mask
looks exactly like an earlier one and its width does not reveal the length of
what it hides. The attack then runs again on the result.

Never reads ground truth (rule 1): it works only on the attacker's view.
"""

from __future__ import annotations

from collections.abc import Iterable

from sharesafe.config import UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import AttackerView, MaskRegion, boxes_overlap, uniform_mask_bbox


def hide(view: AttackerView, region_ids: Iterable[str],
         width: int = UNIFORM_MASK_WIDTH_PX) -> AttackerView:
    """The view after covering the given visible text regions with opaque masks.

    A new mask keeps the region's id, so evaluation can still tell which field
    it covers, and keeps the visible label next to it (the label is not hidden).
    """
    ids = list(dict.fromkeys(region_ids))  # drop repeats, keep order
    visible = {t.id: t for t in view.texts}
    not_visible = [i for i in ids if i not in visible]
    if not_visible:
        raise ValueError(f"only visible text regions can be hidden: {not_visible}")

    new_masks = tuple(
        MaskRegion(id=i, bbox=uniform_mask_bbox(visible[i].bbox, width), style="opaque",
                   label_text=visible[i].label_text, field_type=visible[i].field_type)
        for i in ids
    )
    kept = tuple(t for t in view.texts if t.id not in ids)

    # A uniform mask is wider than most fields. If it would also cover another
    # visible text, the view would no longer match the image: stop clearly.
    for mask in new_masks:
        for t in kept:
            if boxes_overlap(mask.bbox, t.bbox):
                raise ValueError(f"the mask for {mask.id} would cover the visible text {t.id}")

    return AttackerView(image_id=view.image_id, texts=kept, masks=view.masks + new_masks)
