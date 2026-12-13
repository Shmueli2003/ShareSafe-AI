"""Label files: the ground truth of each generated image (contract v0.2, task #1).

GROUND TRUTH. Only sharesafe/evaluation/ and classifier training may import
this module (CLAUDE.md rule 1). tests/test_ground_truth_isolation.py enforces it.

One JSON per rendered original image:
- fields:   every field in the original, with its true value and position
- clues:    which visible field is a clue to which hidden field (is_real = planted or control)
- versions: masked versions of the image, each with its own masks
- kind:     one label per image for the summary table, checked against clues
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from sharesafe.config import SCENARIOS
from sharesafe.contracts import (
    FIELD_TYPES, MASK_STYLES, ROUTE_ORDER, BBox, boxes_overlap, check_bbox,
)

SCHEMA_VERSION = 1
KINDS = ("real_clue", "control", "clean")


class LabelError(ValueError):
    """The label file breaks the agreed format."""


@dataclass(frozen=True)
class LabelField:
    id: str
    type: str
    value: str
    bbox: BBox
    label_text: str | None
    label_bbox: BBox | None


@dataclass(frozen=True)
class Clue:
    field_id: str
    route: str
    target_field: str
    is_real: bool


@dataclass(frozen=True)
class MaskSpec:
    field_id: str | None  # None: the mask covers no field (e.g. a Presidio false positive)
    bbox: BBox
    style: str


@dataclass(frozen=True)
class Version:
    name: str
    image: str
    masks: tuple[MaskSpec, ...]


@dataclass(frozen=True)
class LabelFile:
    schema_version: int
    image: str
    image_size: tuple[int, int]  # (w, h)
    template: str
    scenario: str
    kind: str
    fields: tuple[LabelField, ...]
    clues: tuple[Clue, ...]
    versions: tuple[Version, ...]

    def field(self, field_id: str) -> LabelField:
        for f in self.fields:
            if f.id == field_id:
                return f
        raise LabelError(f"no field with id {field_id!r}")

    def version(self, name: str) -> Version:
        for v in self.versions:
            if v.name == name:
                return v
        raise LabelError(f"no version named {name!r} in {self.image}")


def load_label_file(path: str | Path) -> LabelFile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_label_file(data)


def parse_label_file(data: dict) -> LabelFile:
    """Build a LabelFile from parsed JSON, rejecting anything outside the contract."""
    if _get(data, "schema_version", "label file") != SCHEMA_VERSION:
        raise LabelError(f"schema_version must be {SCHEMA_VERSION}")

    size = _get(data, "image_size", "label file")
    if not (isinstance(size, list) and len(size) == 2 and all(_is_int(v) and v > 0 for v in size)):
        raise LabelError(f"image_size must be [w, h] positive integers: {size!r}")

    scenario = _get(data, "scenario", "label file")
    if scenario not in SCENARIOS:
        raise LabelError(f"unknown scenario {scenario!r}")

    kind = _get(data, "kind", "label file")
    if kind not in KINDS:
        raise LabelError(f"kind must be one of {KINDS}: {kind!r}")

    fields = tuple(_parse_field(f) for f in _get(data, "fields", "label file"))
    field_ids = [f.id for f in fields]
    if len(set(field_ids)) != len(field_ids):
        raise LabelError(f"duplicate field id in {field_ids}")

    clues = tuple(_parse_clue(i, c, set(field_ids))
                  for i, c in enumerate(_get(data, "clues", "label file")))
    _check_kind(kind, clues)

    field_boxes = {f.id: f.bbox for f in fields}
    versions = tuple(_parse_version(v, field_boxes) for v in _get(data, "versions", "label file"))
    names = [v.name for v in versions]
    if len(set(names)) != len(names):
        raise LabelError(f"duplicate version name in {names}")

    _check_inside_image(fields, versions, (size[0], size[1]))

    return LabelFile(
        schema_version=SCHEMA_VERSION,
        image=_get(data, "image", "label file"),
        image_size=(size[0], size[1]),
        template=_get(data, "template", "label file"),
        scenario=scenario,
        kind=kind,
        fields=fields,
        clues=clues,
        versions=versions,
    )


def _check_kind(kind: str, clues: tuple[Clue, ...]) -> None:
    """kind is a summary of the clues: any real clue -> real_clue; only controls -> control."""
    if not clues:
        expected = "clean"
    elif any(c.is_real for c in clues):
        expected = "real_clue"
    else:
        expected = "control"
    if kind != expected:
        raise LabelError(f"kind {kind!r} does not match the clues (expected {expected!r})")


def _check_inside_image(fields: tuple[LabelField, ...], versions: tuple[Version, ...],
                        size: tuple[int, int]) -> None:
    """Every field, label and mask box lies inside the image (catches generator bugs)."""
    boxes = [(f"field {f.id} bbox", f.bbox) for f in fields]
    boxes += [(f"field {f.id} label_bbox", f.label_bbox) for f in fields if f.label_bbox]
    boxes += [(f"version {v.name} mask {i} bbox", m.bbox)
              for v in versions for i, m in enumerate(v.masks)]
    width, height = size
    for where, (x, y, w, h) in boxes:
        if x + w > width or y + h > height:
            raise LabelError(f"{where} is outside the {width}x{height} image: {[x, y, w, h]}")


def _parse_field(raw: dict) -> LabelField:
    field_id = _get(raw, "id", "field")
    where = f"field {field_id}"
    # Required here (unlike in the attacker's view, where None means "unknown"):
    # the scenario decides what is protected by type, so every field needs one.
    field_type = _get(raw, "type", where)
    if field_type not in FIELD_TYPES:
        raise LabelError(f"{where}: type must be one of the field types: {field_type!r}")

    value = _get(raw, "value", where)
    _check_text(value, f"{where} value")

    label_text = _get(raw, "label_text", where)
    label_bbox = _get(raw, "label_bbox", where)
    if (label_text is None) != (label_bbox is None):
        raise LabelError(f"{where}: label_text and label_bbox must both be set or both be null")
    if label_text is not None:
        _check_text(label_text, f"{where} label_text")

    return LabelField(
        id=field_id,
        type=field_type,
        value=value,
        bbox=_bbox(_get(raw, "bbox", where), f"{where} bbox"),
        label_text=label_text,
        label_bbox=None if label_bbox is None else _bbox(label_bbox, f"{where} label_bbox"),
    )


def _parse_clue(index: int, raw: dict, field_ids: set[str]) -> Clue:
    where = f"clue {index}"
    for key in ("field_id", "target_field"):
        if _get(raw, key, where) not in field_ids:
            raise LabelError(f"{where}: unknown {key} {raw[key]!r}")
    if _get(raw, "route", where) not in ROUTE_ORDER:
        raise LabelError(f"{where}: unknown route {raw['route']!r}")
    if not isinstance(_get(raw, "is_real", where), bool):
        raise LabelError(f"{where}: is_real must be true or false")
    return Clue(raw["field_id"], raw["route"], raw["target_field"], raw["is_real"])


def _parse_version(raw: dict, field_boxes: dict[str, BBox]) -> Version:
    name = _get(raw, "name", "version")
    masks = []
    masked_fields = set()
    for i, m in enumerate(_get(raw, "masks", f"version {name}")):
        where = f"version {name} mask {i}"
        field_id = _get(m, "field_id", where)
        if field_id is not None and field_id not in field_boxes:
            raise LabelError(f"{where}: unknown field_id {field_id!r}")
        if field_id is not None and field_id in masked_fields:
            raise LabelError(f"{where}: field {field_id!r} has two masks in this version")
        masked_fields.add(field_id)
        style = _get(m, "style", where)
        if style not in MASK_STYLES:
            raise LabelError(f"{where}: style must be one of {sorted(MASK_STYLES)}: {style!r}")
        bbox = _bbox(_get(m, "bbox", where), f"{where} bbox")
        # A mask linked to a field must actually cover (part of) it; otherwise the
        # field would be both visible text and "masked" in the view.
        if field_id is not None and not boxes_overlap(bbox, field_boxes[field_id]):
            raise LabelError(f"{where}: bbox does not overlap its field {field_id!r}")
        masks.append(MaskSpec(field_id, bbox, style))
    return Version(name=name, image=_get(raw, "image", f"version {name}"), masks=tuple(masks))


def _get(raw: dict, key: str, where: str):
    if key not in raw:
        raise LabelError(f"{where}: missing key {key!r}")
    return raw[key]


def _bbox(raw, where: str) -> BBox:
    if not isinstance(raw, list):
        raise LabelError(f"{where}: bbox must be a list [x, y, w, h]: {raw!r}")
    box = tuple(raw)
    try:
        check_bbox(box, where)
    except ValueError as e:
        raise LabelError(str(e)) from None
    return box


def _check_text(text, where: str) -> None:
    if not isinstance(text, str):
        raise LabelError(f"{where} must be a string")
    # Hebrew text is compared after normalization; the files must already be NFC.
    if not unicodedata.is_normalized("NFC", text):
        raise LabelError(f"{where} is not Unicode NFC: {text!r}")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)
