"""Build one synthetic screenshot: fake order -> PNG -> label file + masked version (task #2).

Output for image name N, in out_dir:
- N.png                   the original screenshot
- N.baseline_opaque.png   the protected fields under opaque uniform-width boxes
- N.json                  the label file (contract v0.2)

The generator writes ground truth, so it never imports sharesafe.labels: the
label files it writes are checked against the contract by
tests/test_generator.py through parse_label_file.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import BBox, boxes_overlap, uniform_mask_bbox
from sharesafe.generator.clues import plant
from sharesafe.generator.fake_data import FakeOrder, fake_order
from sharesafe.generator.render import Renderer, RenderedField, fill_template

# Pillow is imported inside the functions that draw, so the fake-data and
# check functions work without the generator extras installed.

TEMPLATE = "order_confirmation"
# Layouts of the same order confirmation (task #17): B and C change the order of
# the blocks, the label wordings, the fonts and the geometry; the fields stay the same.
LAYOUTS = {"a": TEMPLATE, "b": "order_confirmation_b", "c": "order_confirmation_c"}
# Another document (task #17): a delivery update, with no ID and no customer number.
DELIVERY = "delivery_update"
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
        "link": order.link, "link_label": order.link_label, "link_title": order.link_title, "status_detail": order.status_detail,
    }


def check_masks_cover_only_their_field(fields: list[RenderedField],
                                       masks: list[tuple[int, BBox]]) -> None:
    """A mask may cover its own field only: never another field and never any label."""
    for own_index, mask in masks:
        for i, f in enumerate(fields):
            if i != own_index and boxes_overlap(mask, f.bbox):
                raise GeneratorError(f"mask for {fields[own_index].type} covers field {f.type}")
            if f.label_bbox and boxes_overlap(mask, f.label_bbox):
                raise GeneratorError(f"mask for {fields[own_index].type} covers the label of {f.type}")


def hideable_masks(fields: list[RenderedField], needed: frozenset[str],
                   width: int) -> list[tuple[int, BBox]]:
    """The uniform-width mask of every field that may ever be hidden, checked.

    Protected fields are hidden by the baseline; every other field except the
    needed ones (customer number, username, greeting) may be hidden by the
    repair. Each must fit under one uniform mask, have room for it on its left,
    and its mask must not touch another field or any label. Checking all of
    them here, at generation time, keeps repair.hide from failing later.
    """
    masks = []
    for i, f in enumerate(fields):
        if f.type in needed:
            continue
        try:
            masks.append((i, uniform_mask_bbox(f.bbox, width)))
        except ValueError as e:  # wider than the mask, or no room on the left
            raise GeneratorError(f"{f.type}: {e}") from None
    check_masks_cover_only_their_field(fields, masks)
    return masks


def draw_masks(src: Path, dst: Path, boxes: list[BBox]) -> None:
    from PIL import Image, ImageDraw
    with Image.open(src) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        for x, y, w, h in boxes:
            # PIL's rectangle includes its end corner, so the last pixel is x + w - 1.
            draw.rectangle([x, y, x + w - 1, y + h - 1], fill=MASK_COLOR)
        img.save(dst)


def generate_order(seed: int, out_dir: Path, renderer: Renderer, variant: str = "clean",
                   template: str = TEMPLATE) -> dict:
    """Render one order confirmation of the given variant (see clues.VARIANTS) in
    the given layout (see LAYOUTS); write its PNGs and label file; return the label dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"order_{seed:04d}" if variant == "clean" else f"order_{seed:04d}_{variant}"
    if template not in (*LAYOUTS.values(), DELIVERY):
        raise ValueError(f"unknown layout {template!r}; known: {sorted([*LAYOUTS.values(), DELIVERY])}")
    if template == DELIVERY:
        name += "_delivery"
    elif template != TEMPLATE:
        name += "_" + next(k for k, v in LAYOUTS.items() if v == template)
    original = out_dir / f"{name}.png"
    scenario = SCENARIOS[SCENARIO]

    from PIL import Image

    order, clues, kind = plant(fake_order(seed), variant, seed)
    fields = renderer.render(fill_template(template, template_values(order)), original)
    field_ids = {f.type: f"f{i + 1}" for i, f in enumerate(fields)}  # one field per type in this template
    missing = {t for c in clues for t in (c.field_type, c.target_type)} - set(field_ids)
    if missing:
        raise ValueError(f"{template} has no {sorted(missing)}, which the variant {variant!r} needs")
    with Image.open(original) as img:
        image_size = list(img.size)  # [w, h]

    # Checked for every field that may be hidden, not only the ones drawn now.
    possible = hideable_masks(fields, scenario.needed, UNIFORM_MASK_WIDTH_PX)

    # MOCK (label-file fallback, prototype card): this version hides the
    # protected fields using the generator's own knowledge of where they are.
    # The real baseline masking (OCR + detectors) is task #6. The prototype
    # reads this version only through evaluation/mock_view.py, behind
    # config.USE_LABEL_VIEW.
    masks = [(i, box) for i, box in possible if fields[i].type in scenario.protected]
    masked_name = f"{name}.baseline_opaque.png"
    draw_masks(original, out_dir / masked_name, [box for _, box in masks])

    labels = {
        "schema_version": 1,
        "image": original.name,
        "image_size": image_size,
        "template": template,
        "scenario": SCENARIO,
        "kind": kind,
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
        "clues": [
            {"field_id": field_ids[c.field_type], "route": c.route,
             "target_field": field_ids[c.target_type], "is_real": c.is_real}
            for c in clues
        ],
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


def generate_many(seeds: list[int], out_dir: Path, variant: str = "clean",
                  template: str = TEMPLATE) -> list[dict]:
    with Renderer() as renderer:
        return [generate_order(seed, out_dir, renderer, variant, template) for seed in seeds]


# The prototype set (prototype card, "Data"): 20 screenshots, 5 of each type,
# plus the canonical demo screenshot and its canonical control (48151623).
# Controls mix both routes.
PROTOTYPE_SET = (
    [(seed, "id_clue") for seed in range(1, 6)]
    + [(seed, "name_clue") for seed in range(6, 11)]
    + [(seed, "id_control") for seed in range(11, 14)]
    + [(seed, "name_control") for seed in range(14, 16)]
    + [(seed, "clean") for seed in range(16, 21)]
    + [(0, "demo")]
    + [(21, "demo_control")]
)


def generate_prototype_set(out_dir: Path) -> list[dict]:
    with Renderer() as renderer:
        return [generate_order(seed, out_dir, renderer, variant) for seed, variant in PROTOTYPE_SET]


# A set of one layout (task #17): the 20 prototype types of PROTOTYPE_SET (no demo
# images), on new seeds, so the same mix can be measured on another layout.
def layout_set(first_seed: int) -> list[tuple[int, str]]:
    kinds = (["id_clue"] * 5 + ["name_clue"] * 5 + ["id_control"] * 3
             + ["name_control"] * 2 + ["clean"] * 5)
    return [(first_seed + i, kind) for i, kind in enumerate(kinds)]


def generate_layout_set(out_dir: Path, template: str, first_seed: int) -> list[dict]:
    with Renderer() as renderer:
        return [generate_order(seed, out_dir, renderer, variant, template)
                for seed, variant in layout_set(first_seed)]


# The delivery updates (task #17): every type of clue this document can hold.
def delivery_set(first_seed: int) -> list[tuple[int, str]]:
    kinds = (["name_clue"] * 5 + ["phone_clue"] * 5 + ["address_clue"] * 5 + ["delivery_demo"]
             + ["name_control"] * 2 + ["phone_control"] * 3 + ["address_control"] * 3 + ["clean"] * 5)
    return [(first_seed + i, kind) for i, kind in enumerate(kinds)]


def generate_delivery_set(out_dir: Path, first_seed: int) -> list[dict]:
    with Renderer() as renderer:
        return [generate_order(seed, out_dir, renderer, variant, DELIVERY)
                for seed, variant in delivery_set(first_seed)]
