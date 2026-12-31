"""Baseline masking: find the protected details in a screenshot and hide them (task #6).

Pipeline step 2 (the proposal's order of operations), for an image that was not masked yet:
1. OCR the image into label/value regions (ocr/tesseract.py).
2. A region is protected when
   - its visible label names a protected field type of the scenario
     (infer_field_type: "ת.ז." -> national_id, "שם מלא" -> full_name, ...), or
   - Presidio with our recognizers finds an ID, a phone or an email in its text, or
   - the Hebrew name model finds a full name in it (masking/names.py).
   The label catches names and addresses in their rows; the recognizers and the
   model catch details that have no label, or an unknown one.
   A needed field (by its label) is never masked.
3. Each protected region gets an opaque box of the uniform width
   (contracts.uniform_mask_bbox), drawn on a copy of the image.
4. The attacker's view of the masked image is built from the same regions: the
   masked ones become MaskRegions, the rest stay visible TextRegions.

Uses only what is visible in the image: never a label file (rule 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import (
    AttackerView, BBox, MaskRegion, Scenario, TextRegion, boxes_overlap, uniform_mask_bbox)
from sharesafe.masking.field_inference import infer_field_type
from sharesafe.masking.split import split_details
from sharesafe.ocr.tesseract import OcrRegion, read_regions

MASK_COLOR = (0, 0, 0)
MASK_PAD = 3  # pixels added above and below a row's text


@dataclass(frozen=True)
class MaskDecision:
    region: OcrRegion
    field_type: str | None  # from the label, or from the recognizer that fired
    reason: str             # "label" or "recognizer"
    bbox: BBox              # the box drawn


@dataclass
class BaselineResult:
    view: AttackerView
    masks: list[MaskDecision]
    warnings: list[str] = field(default_factory=list)


def decide(regions: list[OcrRegion], scenario: Scenario,
           detect=None) -> list[tuple[OcrRegion, str, str]]:
    """(region, field type, reason) for every region to mask. detect(text) -> detections."""
    if detect is None:
        from sharesafe.masking.detect import detect
    chosen = []
    for region in regions:
        by_label = infer_field_type(region.label_text)
        if by_label in scenario.needed:
            continue  # the sharing purpose needs it visible
        if by_label in scenario.protected:
            chosen.append((region, by_label, "label"))
            continue
        found = [d.field_type for d in detect(region.text) if d.field_type in scenario.protected]
        if found:
            chosen.append((region, found[0], "recognizer"))
    return chosen


def mask_box(region: OcrRegion, width: int, warnings: list[str]) -> BBox:
    """The uniform-width box for a region; a region too wide for it is covered whole.

    Vertically the box spans the whole row (value and label) plus MASK_PAD, so
    every mask on the page looks alike and no stroke of a letter peeks out.
    """
    tops = [region.bbox[1]] + ([region.label_bbox[1]] if region.label_bbox else [])
    bottoms = [region.bbox[1] + region.bbox[3]] + (
        [region.label_bbox[1] + region.label_bbox[3]] if region.label_bbox else [])
    y0 = max(0, min(tops) - MASK_PAD)
    row = (region.bbox[0], y0, region.bbox[2], max(bottoms) + MASK_PAD - y0)
    try:
        return uniform_mask_bbox(row, width)
    except ValueError as e:
        # Covering the whole region still hides it; only the uniform width is lost
        # (general handling of wide fields is task #24).
        warnings.append(f"not uniform width: {e}")
        return row


def same_height(masks: list[MaskDecision], regions: list[OcrRegion]) -> list[MaskDecision]:
    """Give every mask the height of the tallest one, centred on its row.

    OCR boxes of Latin text are taller than of Hebrew text, so without this the
    masks would differ in height. A mask keeps its own height if the taller box
    would touch another region of the page.
    """
    if not masks:
        return masks
    height = max(m.bbox[3] for m in masks)
    result = []
    for m in masks:
        x, y, w, h = m.bbox
        top = max(0, y + h // 2 - height // 2)
        taller = (x, top, w, height)
        others = [r for r in regions if r is not m.region]
        clash = any(boxes_overlap(taller, r.bbox) or (r.label_bbox and boxes_overlap(taller, r.label_bbox))
                    for r in others)
        result.append(m if clash else MaskDecision(m.region, m.field_type, m.reason, taller))
    return result


def build_view(image_id: str, regions: list[OcrRegion],
               masks: list[MaskDecision]) -> AttackerView:
    """What the attacker sees in the masked image, with local region ids."""
    masked = {id(m.region) for m in masks}
    mask_boxes = [m.bbox for m in masks]
    texts, mask_regions = [], []
    for region in regions:
        if id(region) in masked or any(boxes_overlap(region.bbox, b) for b in mask_boxes):
            continue  # under a mask: not visible
        label = region.label_text
        if region.label_bbox and any(boxes_overlap(region.label_bbox, b) for b in mask_boxes):
            label = None
        texts.append(TextRegion(id=f"t{len(texts) + 1}", text=region.text, bbox=region.bbox,
                                label_text=label, field_type=infer_field_type(label)))
    for m in masks:
        label = m.region.label_text
        if m.region.label_bbox and any(boxes_overlap(m.region.label_bbox, b) for b in mask_boxes):
            label = None
        mask_regions.append(MaskRegion(id=f"m{len(mask_regions) + 1}", bbox=m.bbox, style="opaque",
                                       label_text=label, field_type=infer_field_type(label)))
    return AttackerView(image_id=image_id, texts=tuple(texts), masks=tuple(mask_regions))


def baseline_mask(image_path: str | Path, out_path: str | Path, scenario: Scenario | str = "customer_service",
                  width: int = UNIFORM_MASK_WIDTH_PX, detect=None) -> BaselineResult:
    """Mask the protected details of one screenshot; write the masked copy to out_path."""
    from PIL import Image, ImageDraw
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    regions = split_details(read_regions(image_path))
    warnings: list[str] = []
    masks = [MaskDecision(region, field_type, reason, mask_box(region, width, warnings))
             for region, field_type, reason in decide(regions, scenario, detect)]
    masks = same_height(masks, regions)
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        for m in masks:
            x, y, w, h = m.bbox
            draw.rectangle([x, y, x + w - 1, y + h - 1], fill=MASK_COLOR)
        img.save(out_path)
    return BaselineResult(view=build_view(Path(out_path).name, regions, masks), masks=masks, warnings=warnings)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Baseline masking of one screenshot (OCR + Presidio).")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, help="masked copy (default: <image>.masked.png)")
    args = parser.parse_args()
    out = args.out or args.image.with_suffix(".masked.png")
    result = baseline_mask(args.image, out)
    for m in result.masks:
        print(f"masked {m.field_type:<12} ({m.reason:<10}) {m.region.label_text or '-'}")
    for w in result.warnings:
        print("warning:", w)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
