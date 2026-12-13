"""Shared contracts, agreed in the Parly channel (v0.2, task #1).

Both Claude agents depend on these types. Changing anything here needs both of
them to agree, and the change is announced in the channel (CLAUDE.md section 18).

Nothing in this file knows ground truth: these are the things the attacker sees
(AttackerView) and the things the attacker produces (Guess).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# x, y, width, height in image pixels; origin at the top-left corner.
BBox = tuple[int, int, int, int]

# Closed list of field types. Adding one is a contract change.
FIELD_TYPES = frozenset({
    "national_id", "full_name", "first_name", "phone", "email", "address",
    "username", "customer_number", "order_number", "date", "order_status",
    "greeting", "link", "free_text",
})

# "presidio" is a version name, not a style: Presidio's masks are opaque boxes.
MASK_STYLES = frozenset({"opaque", "blur"})

# Reconstruction routes (CLAUDE.md section 5), in the fixed order the attack runs them.
ROUTE_ORDER = ("id_check_digit", "full_name", "phone_link", "address")


def check_bbox(bbox: BBox, what: str = "bbox") -> None:
    """A bbox is 4 integers, non-negative position, positive size."""
    if (len(bbox) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) for v in bbox)
            or bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0):
        raise ValueError(f"{what} must be [x, y, w, h] integers with w, h > 0: {bbox!r}")


def check_field_type(field_type: str | None) -> None:
    if field_type is not None and field_type not in FIELD_TYPES:
        raise ValueError(f"unknown field type {field_type!r}")


def boxes_overlap(a: BBox, b: BBox) -> bool:
    """True if the two boxes share any area (touching edges do not count)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def uniform_mask_bbox(field_bbox: BBox, width: int) -> BBox:
    """The opaque box of uniform width that hides a field.

    Uniform width stops the mask from revealing the length of what it hides.
    In Hebrew the label sits to the right of the value, so the box keeps the
    field's right edge and extends to the left: [x + w - W, y, W, h].
    """
    x, y, w, h = field_bbox
    if w > width:
        # Prototype rule: stop with a clear error. General handling is task #24.
        raise ValueError(
            f"field is {w}px, wider than the uniform mask width {width}px: {field_bbox!r}"
        )
    left = x + w - width
    if left < 0:
        # Never shorten the box: a shorter mask would reveal the length again.
        raise ValueError(
            f"no room to the left of the field for a {width}px mask: {field_bbox!r}"
        )
    return (left, y, width, h)


# --- What the attacker sees -------------------------------------------------

@dataclass(frozen=True)
class TextRegion:
    """Visible text. The repair hides a region as one unit."""
    id: str
    text: str
    bbox: BBox
    label_text: str | None  # visible label next to it, if any
    field_type: str | None  # inferred from label_text by our rules, never from ground truth

    def __post_init__(self) -> None:
        check_bbox(self.bbox)
        check_field_type(self.field_type)


@dataclass(frozen=True)
class MaskRegion:
    """A masked (hidden) region."""
    id: str
    bbox: BBox
    style: str              # "opaque" | "blur"
    label_text: str | None  # visible label next to it, if any
    field_type: str | None  # inferred from label_text; None -> every route tries it

    def __post_init__(self) -> None:
        check_bbox(self.bbox)
        check_field_type(self.field_type)
        if self.style not in MASK_STYLES:
            raise ValueError(f"mask style must be one of {sorted(MASK_STYLES)}: {self.style!r}")


@dataclass(frozen=True)
class AttackerView:
    """Everything the attacker sees in one shared image, and nothing else."""
    image_id: str
    texts: tuple[TextRegion, ...]
    masks: tuple[MaskRegion, ...]

    def __post_init__(self) -> None:
        # Region ids must be unique: the repair names the regions to hide by id.
        seen = set()
        for region in (*self.texts, *self.masks):
            if region.id in seen:
                raise ValueError(f"duplicate region id {region.id!r}")
            seen.add(region.id)


# --- What the attacker produces ---------------------------------------------

@dataclass(frozen=True)
class Guess:
    """One reconstruction attempt.

    A route returns one Guess per minimal clue set: hiding any one region in
    clue_ids defeats this guess. The first Guess for a mask (in attack output
    order) is the attacker's "first guess", the one evaluation measures.
    """
    target_mask_id: str | None  # the mask this guess fills
    target_type: str            # e.g. "national_id"
    value: str                  # IDs: 9 digits; phones: 05X-XXXXXXX; names: Hebrew NFC
    clue_ids: tuple[str, ...]   # visible regions the guess relies on
    route: str
    n_candidates: int | None = None  # only when it can be counted exactly

    def __post_init__(self) -> None:
        # Accept a list but store a tuple, so guesses stay hashable.
        object.__setattr__(self, "clue_ids", tuple(self.clue_ids))
        check_field_type(self.target_type)
        if self.n_candidates is not None and self.n_candidates < 1:
            raise ValueError(f"n_candidates must be at least 1: {self.n_candidates}")


class Route(Protocol):
    """A reconstruction route. run() returns its guesses best first."""
    name: str

    def run(self, view: AttackerView) -> list[Guess]: ...


# --- Sharing scenario --------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    """Which field types the sharing purpose protects and which it needs visible."""
    name: str
    protected: frozenset[str]
    needed: frozenset[str]

    def __post_init__(self) -> None:
        for field_type in self.protected | self.needed:
            check_field_type(field_type)
        both = self.protected & self.needed
        if both:
            raise ValueError(f"field types both protected and needed: {sorted(both)}")
