"""The repaired image: draw the masks the repair added, and read the image again (task #11).

The repair works on what the attacker sees (an AttackerView): hide() turns
text regions into masks there. To share the result, those masks have to be
drawn on the masked image; to check it the way an attacker would, the drawn
image can be read again with OCR and attacked.

- draw_repair() draws every mask the repair added, opaque and in the colour of
  the baseline masks. A mask the repair added is as wide as the others
  (uniform width) but only as tall as the text it hides; it is drawn as tall
  as the baseline masks, so the image does not show which masks came later.
- reread() is what an attacker reads in the repaired image: OCR again, minus
  everything under a mask. The masks are the ones the system drew (finding
  masks in an image someone else masked is task #20).

Never reads ground truth (rule 1).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from sharesafe.contracts import AttackerView, BBox, MaskRegion, TextRegion, boxes_overlap
from sharesafe.masking.field_inference import infer_field_type
from sharesafe.masking.split import split_details
from sharesafe.ocr.tesseract import read_regions

MASK_COLOR = (0, 0, 0)  # the colour of the baseline masks (masking/baseline.py)


def added_masks(before: AttackerView, after: AttackerView) -> list[MaskRegion]:
    """The masks in after that were not in before (the ones the repair added), in order."""
    old = {m.id for m in before.masks}
    return [m for m in after.masks if m.id not in old]


def drawn_box(bbox: BBox, height: int, visible: Iterable[BBox]) -> BBox:
    """The box drawn for an added mask: `height` tall, centred on the mask.

    The taller box always contains the mask's own box. If it would touch text
    that stays visible, or the mask is already that tall, the mask's own box is drawn.
    """
    x, y, w, h = bbox
    if height <= h:
        return bbox
    top = max(0, y + h // 2 - height // 2)
    taller = (x, top, w, height)
    if any(boxes_overlap(taller, v) for v in visible):
        return bbox
    return taller


def draw_repair(masked_image: str | Path, out_path: str | Path,
                before: AttackerView, after: AttackerView) -> list[MaskRegion]:
    """Draw the masks the repair added on a copy of the masked image.

    before: the view of the masked image (its masks are drawn there already);
    after:  the view after the repair. Returns the added masks with the boxes drawn.
    """
    from PIL import Image, ImageDraw

    height = max((m.bbox[3] for m in before.masks), default=0)
    visible = [t.bbox for t in after.texts]
    drawn = [replace(m, bbox=drawn_box(m.bbox, height, visible)) for m in added_masks(before, after)]
    with Image.open(masked_image) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        for m in drawn:
            x, y, w, h = m.bbox
            draw.rectangle([x, y, x + w - 1, y + h - 1], fill=MASK_COLOR)
        img.save(out_path)
    return drawn


def reread(image_path: str | Path, masks: Sequence[MaskRegion]) -> AttackerView:
    """What an attacker reads in the repaired image: OCR it again, with the masks drawn on it.

    Text under a mask is not visible (OCR may read noise on a black box), nor is a
    label under a mask. Text ids are r1, r2, ... so they never clash with mask ids.
    """
    boxes = [m.bbox for m in masks]
    texts = []
    for region in split_details(read_regions(image_path)):
        if any(boxes_overlap(region.bbox, b) for b in boxes):
            continue
        label = region.label_text
        if region.label_bbox and any(boxes_overlap(region.label_bbox, b) for b in boxes):
            label = None
        texts.append(TextRegion(id=f"r{len(texts) + 1}", text=region.text, bbox=region.bbox,
                                label_text=label, field_type=infer_field_type(label)))
    return AttackerView(image_id=Path(image_path).name, texts=tuple(texts), masks=tuple(masks))
