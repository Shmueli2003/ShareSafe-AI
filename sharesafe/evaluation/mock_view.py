"""MOCK: build the attacker's view from a label file instead of OCR + mask detection.

Used in the prototype when config.USE_LABEL_VIEW is True (CLAUDE.md section 11:
"screen structure from the label file", the fallback for OCR errors). It lives
in evaluation/ because only evaluation may read label files (rule 1).

It gives the attacker only what is visible in the masked image:
- a field is visible text only if no mask overlaps it, even partly;
- a label is visible only if no mask overlaps it;
- field types come from infer_field_type(visible label), never from the label file's type;
- hidden values, field types, clues, is_real and kind are never read.

Region ids are local (t1, t2, ... for texts; m1, m2, ... for masks), as on the
OCR path. The map from region id to field id is returned separately and stays
inside evaluation/ (used to check guesses against the true values).
"""

from __future__ import annotations

from sharesafe.contracts import AttackerView, BBox, MaskRegion, TextRegion, boxes_overlap
from sharesafe.labels import LabelField, LabelFile
from sharesafe.masking import infer_field_type


def build_view(labels: LabelFile, version_name: str) -> tuple[AttackerView, dict[str, str | None]]:
    """Return (view, region_id -> field_id). Masks that cover no field map to None."""
    version = labels.version(version_name)
    mask_boxes = [m.bbox for m in version.masks]
    region_to_field: dict[str, str | None] = {}

    texts = []
    for f in labels.fields:
        if _under_a_mask(f.bbox, mask_boxes):
            continue
        region_id = f"t{len(texts) + 1}"
        label = _visible_label(f, mask_boxes)
        texts.append(TextRegion(id=region_id, text=f.value, bbox=f.bbox,
                                label_text=label, field_type=infer_field_type(label)))
        region_to_field[region_id] = f.id

    masks = []
    for m in version.masks:
        region_id = f"m{len(masks) + 1}"
        # The label next to a mask is visible text in the image. On the real
        # path it is found by position; here we take it from the field the mask covers.
        label = _visible_label(labels.field(m.field_id), mask_boxes) if m.field_id else None
        masks.append(MaskRegion(id=region_id, bbox=m.bbox, style=m.style,
                                label_text=label, field_type=infer_field_type(label)))
        region_to_field[region_id] = m.field_id

    view = AttackerView(image_id=version.image, texts=tuple(texts), masks=tuple(masks))
    return view, region_to_field


def _under_a_mask(bbox: BBox, mask_boxes: list[BBox]) -> bool:
    return any(boxes_overlap(bbox, m) for m in mask_boxes)


def _visible_label(f: LabelField, mask_boxes: list[BBox]) -> str | None:
    if f.label_bbox is None or _under_a_mask(f.label_bbox, mask_boxes):
        return None
    return f.label_text
