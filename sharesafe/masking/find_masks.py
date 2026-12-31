"""Find the boxes someone else drew on an image, and what each one hides (task #20).

The input here is only the shared image: a screenshot whose owner already hid
details, by hand (Paint, a phone editor) or with another tool.

find_masks(): a mask is a solid dark rectangle. Every pixel row is cut into runs
of dark pixels; a run that repeats at the same place in the next rows grows into
a rectangle. Letters are too narrow, lines and frames too thin, and dark parts of
the page itself (dark mode, a header bar) have more dark around them or cross the
whole page.

name_masks(): the label that stayed visible beside a mask ("שם מלא:") says which
field it hides. Without a known label the field is unknown and every route tries it.

Only solid dark boxes are found. Blur, light boxes and hand scribbles are later
tasks (#24). Uses only the pixels and the visible text: never a label file (rule 1).
"""

from __future__ import annotations

from dataclasses import replace

from sharesafe.contracts import AttackerView, BBox, MaskRegion, TextRegion
from sharesafe.masking.field_inference import infer_field_type

DARK = 60         # a pixel is dark when its brightest colour channel is below this (0-255)
MIN_WIDTH = 24    # pixels; a letter or an icon is narrower
MIN_HEIGHT = 9    # pixels; a line or a frame is thinner
DRIFT = 3         # pixels a rectangle's side may move from row to row (JPEG noise)
RING = 3          # how far outside a rectangle its surroundings are checked
MAX_DARK_AROUND = 0.6
MAX_PAGE_WIDTH = 0.9


def dark_runs(row) -> list[tuple[int, int]]:
    """(start, end) of every run of at least MIN_WIDTH dark pixels in one row of booleans."""
    import numpy as np
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_WIDTH]


def rectangles(dark) -> list[BBox]:
    """Runs that repeat at the same place in at least MIN_HEIGHT rows one after the other."""
    growing: list[list[int]] = []  # [start, end, first row, last row]
    done = []
    for y in range(dark.shape[0] + 1):
        runs = dark_runs(dark[y]) if y < dark.shape[0] else []
        still = []
        for r in growing:
            same = next((run for run in runs if abs(run[0] - r[0]) <= DRIFT and abs(run[1] - r[1]) <= DRIFT), None)
            if same:
                runs.remove(same)
                r[3] = y
                still.append(r)
            elif r[3] - r[2] + 1 >= MIN_HEIGHT:
                done.append(r)
        growing = still + [[a, b, y, y] for a, b in runs]
    return [(a, top, b - a, bottom - top + 1) for a, b, top, bottom in done]


def dark_around(dark, box: BBox) -> float:
    """The share of dark pixels on a frame drawn RING pixels outside the box."""
    import numpy as np
    x, y, w, h = box
    height, width = dark.shape
    left, right, top, bottom = x - RING, x + w - 1 + RING, y - RING, y + h - 1 + RING
    sides = [dark[row, max(left, 0):right + 1] for row in (top, bottom) if 0 <= row < height]
    sides += [dark[max(top, 0):bottom + 1, column] for column in (left, right) if 0 <= column < width]
    return float(np.concatenate(sides).mean()) if sides else 1.0


def join_neighbours(boxes: list[BBox]) -> list[BBox]:
    """Boxes side by side on one row, closer than their height, are one mask (a tool that masks word by word)."""
    joined: list[BBox] = []
    for box in sorted(boxes, key=lambda b: b[0]):
        x, y, w, h = box
        for i, (jx, jy, jw, jh) in enumerate(joined):
            same_row = abs((y + h / 2) - (jy + jh / 2)) <= min(h, jh) / 3
            if same_row and 0 <= x - (jx + jw) < min(h, jh) / 2:
                top, bottom = min(y, jy), max(y + h, jy + jh)
                joined[i] = (jx, top, x + w - jx, bottom - top)
                break
        else:
            joined.append(box)
    return sorted(joined, key=lambda b: (b[1], b[0]))


def find_boxes(image) -> list[BBox]:
    """Every mask someone drew on a PIL image, from top to bottom."""
    import numpy as np
    dark = np.asarray(image.convert("RGB")).max(axis=2) < DARK
    boxes = [b for b in rectangles(dark)
             if b[2] < MAX_PAGE_WIDTH * dark.shape[1] and dark_around(dark, b) <= MAX_DARK_AROUND]
    return join_neighbours(boxes)


def find_masks(image) -> tuple[MaskRegion, ...]:
    """The masks of an image, before anything was read in it: no labels and no field types yet."""
    return tuple(MaskRegion(id=f"m{i}", bbox=box, style="opaque", label_text=None, field_type=None)
                 for i, box in enumerate(find_boxes(image), 1))


def label_beside(mask: MaskRegion, texts: tuple[TextRegion, ...]) -> str | None:
    """The known label on the row of a mask: on its right (Hebrew), or on its left (English).

    A tall mask can cover several rows with different labels; then no single label fits.
    """
    x, y, w, h = mask.bbox
    on_row = [t for t in texts if t.label_text is None and infer_field_type(t.text)
              and min(y + h, t.bbox[1] + t.bbox[3]) - max(y, t.bbox[1]) >= t.bbox[3] / 2]
    right = [t for t in on_row if t.bbox[0] >= x + w - DRIFT]
    left = [t for t in on_row if t.bbox[0] + t.bbox[2] <= x + DRIFT]
    for side in (right, left):
        if len({infer_field_type(t.text) for t in side}) == 1:
            return side[0].text
        if side:
            return None
    return None


def name_masks(view: AttackerView) -> AttackerView:
    """The same view, with the label and the field type of every mask that has a known label beside it."""
    masks = []
    for m in view.masks:
        label = m.label_text or label_beside(m, view.texts)
        masks.append(replace(m, label_text=label, field_type=infer_field_type(label)))
    return replace(view, masks=tuple(masks))
