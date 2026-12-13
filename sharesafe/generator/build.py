"""Build one synthetic screenshot: fake order -> PNG -> label file + masked version (task #2).

Output for image name N, in out_dir:
- N.png                   the original screenshot
- N.baseline_opaque.png   the protected fields under opaque uniform-width boxes
- N.json                  the label file (contract v0.2)

The generator writes ground truth, so it never imports sharesafe.labels: the
label files it writes are checked against the contract by
tests/test_generator.py through parse_label_file (agreed in the channel).
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw

from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import BBox, boxes_overlap, uniform_mask_bbox
from sharesafe.generator.fake_data import FakeOrder, fake_order
from sharesafe.generator.render import Renderer, RenderedField, fill_template

TEMPLATE = "order_confirmation"
SCENARIO = "customer_service"
MASK_COLOR = (0, 0, 0)


class GeneratorError(RuntimeError):
    """The generated image breaks a rule the rest of the pipeline relies on."""


def template_values(order: FakeOrder) -> dict[str, str]:
    return {
        "username": order.username, "greeting": order.greeting,
        "order_number": order.order_number, "order_date": order.order_date,
        "order_status": order.order_status, "full_name": order.full_name,
        "national_id": order.national_id, "customer_number": order.customer_number,
        "phone": order.phone, "email": order.email, "address": order.address,
    }


def check_mask_widths(fields: list[RenderedField], needed: frozenset[str], width: int) -> None:
    """Every field that may ever be hidden must fit under one uniform-width mask.

    Protected fields are hidden by the baseline; any other field except the
    needed ones may be hidden by the repair (customer number, username, greeting).
    Failing here, at generation time, keeps repair.hide from failing later.
    """
    for f in fields:
        if f.type not in needed and f.bbox[2] > width:
            raise GeneratorError(
                f"{f.type} is {f.bbox[2]}px wide, more than the uniform mask width {width}px")


def check_masks_cover_only_their_field(fields: list[RenderedField],
                                       masks: list[tuple[int, BBox]]) -> None:
    """A mask may cover its own field only: never another field and never any label."""
    for own_index, mask in masks:
        for i, f in enumerate(fields):
            if i != own_index and boxes_overlap(mask, f.bbox):
                raise GeneratorError(f"mask for field f{own_index + 1} covers field {f.type}")
            if f.label_bbox and boxes_overlap(mask, f.label_bbox):
                raise GeneratorError(f"mask for field f{own_index + 1} covers the label of {f.type}")


def draw_masks(src: Path, dst: Path, boxes: list[BBox]) -> None:
    with Image.open(src) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        for x, y, w, h in boxes:
            # PIL's rectangle includes its end corner, so the last pixel is x + w - 1.
            draw.rectangle([x, y, x + w - 1, y + h - 1], fill=MASK_COLOR)
        img.save(dst)


def generate_order(seed: int, out_dir: Path, renderer: Renderer) -> dict:
    """Render one clean order confirmation; write its PNGs and label file; return the label dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"order_{seed:04d}"
    original = out_dir / f"{name}.png"
    scenario = SCENARIOS[SCENARIO]

    order = fake_order(seed)
    fields = renderer.render(fill_template(TEMPLATE, template_values(order)), original)
    with Image.open(original) as img:
        image_size = list(img.size)  # [w, h]

    check_mask_widths(fields, scenario.needed, UNIFORM_MASK_WIDTH_PX)

    # MOCK (label-file fallback, CLAUDE.md section 11): this version hides the
    # protected fields using the generator's own knowledge of where they are.
    # The real baseline masking (OCR + detectors) is task #6. The prototype
    # reads this version only through evaluation/mock_view.py, behind
    # config.USE_LABEL_VIEW.
    masks = [(i, uniform_mask_bbox(f.bbox, UNIFORM_MASK_WIDTH_PX))
             for i, f in enumerate(fields) if f.type in scenario.protected]
    check_masks_cover_only_their_field(fields, masks)
    masked_name = f"{name}.baseline_opaque.png"
    draw_masks(original, out_dir / masked_name, [box for _, box in masks])

    labels = {
        "schema_version": 1,
        "image": original.name,
        "image_size": image_size,
        "template": TEMPLATE,
        "scenario": SCENARIO,
        "kind": "clean",  # task #4 adds real_clue and control
        "fields": [
            {
                "id": f"f{i + 1}",
                "type": f.type,
                "value": unicodedata.normalize("NFC", f.text),
                "bbox": list(f.bbox),
                "label_text": None if f.label_text is None else unicodedata.normalize("NFC", f.label_text),
                "label_bbox": None if f.label_bbox is None else list(f.label_bbox),
            }
            for i, f in enumerate(fields)
        ],
        "clues": [],
        "versions": [{
            "name": "baseline_opaque",
            "image": masked_name,
            "masks": [{"field_id": f"f{i + 1}", "bbox": list(box), "style": "opaque"}
                      for i, box in masks],
        }],
    }
    (out_dir / f"{name}.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return labels


def generate_many(seeds: list[int], out_dir: Path) -> list[dict]:
    with Renderer() as renderer:
        return [generate_order(seed, out_dir, renderer) for seed in seeds]
