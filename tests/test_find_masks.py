"""Finding the boxes someone else drew on an image, and what each one hides (task #20)."""

import io
import random

import pytest

np = pytest.importorskip("numpy")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sharesafe.contracts import AttackerView, TextRegion  # noqa: E402
from sharesafe.masking.find_masks import find_boxes, find_masks, name_masks  # noqa: E402


def page(size=(808, 600), back="white"):
    img = Image.new("RGB", size, back)
    return img, ImageDraw.Draw(img)


def box(draw, x, y, w, h, fill="black"):
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=fill)
    return (x, y, w, h)


def close(a, b, tolerance=2):
    return all(abs(p - q) <= tolerance for p, q in zip(a, b))


def test_a_black_box_is_found_where_it_is():
    img, draw = page()
    expected = box(draw, 400, 200, 150, 28)
    assert find_boxes(img) == [expected]


def test_uneven_boxes_drawn_by_hand_are_all_found_from_top_to_bottom():
    rng = random.Random(3)
    img, draw = page()
    expected = [box(draw, rng.randint(200, 300), 80 * i + rng.randint(0, 20), rng.randint(60, 220), rng.randint(16, 34),
                    fill=rng.choice(["black", (12, 12, 14), (30, 30, 30)])) for i in range(6)]
    assert find_boxes(img) == expected


def test_a_jpeg_copy_gives_the_same_boxes():
    img, draw = page()
    expected = [box(draw, 400, 100, 150, 28), box(draw, 350, 300, 200, 24)]
    out = io.BytesIO()
    img.save(out, "JPEG", quality=70)
    found = find_boxes(Image.open(out))
    assert len(found) == 2 and all(close(a, b) for a, b in zip(found, expected))


def test_text_lines_and_small_marks_are_not_masks():
    img, draw = page()
    font = ImageFont.load_default(28)
    draw.text((100, 50), "ORDER 718204 | dana.cohen84", fill="black", font=font)
    draw.line([40, 120, 760, 120], fill="black", width=2)      # a line between rows
    draw.rectangle([600, 200, 614, 214], fill="black")          # an icon
    draw.rectangle([300, 300, 500, 340], outline="black", width=3)  # an empty frame
    assert find_boxes(img) == []


def test_a_dark_page_is_not_one_large_mask():
    img, draw = page(back=(18, 18, 20))
    font = ImageFont.load_default(22)
    for y in range(40, 560, 60):
        draw.text((80, y), "Hello dana, your order is here", fill="white", font=font)
    assert find_boxes(img) == []


def test_a_dark_bar_across_the_page_is_design_not_a_mask():
    img, draw = page()
    box(draw, 0, 0, 808, 60, fill=(20, 24, 40))
    assert find_boxes(img) == []


def test_two_words_hidden_one_by_one_are_one_mask():
    # Tools that mask word by word leave a small gap between the boxes of one name.
    img, draw = page()
    box(draw, 400, 200, 60, 24)
    box(draw, 468, 201, 50, 24)
    assert find_boxes(img) == [(400, 200, 118, 25)]


# --- what a mask hides -----------------------------------------------------------

def text(region_id, value, bbox):
    return TextRegion(id=region_id, text=value, bbox=bbox, label_text=None, field_type=None)


def test_the_label_beside_a_mask_says_what_it_hides():
    img, draw = page()
    box(draw, 400, 200, 150, 28), box(draw, 380, 300, 170, 28), box(draw, 390, 400, 160, 28)
    view = AttackerView("x.png", (
        text("r1", "שם מלא:", (680, 205, 70, 16)),
        text("r2", "טלפון", (700, 304, 50, 16)),
        text("r3", "פרטי הלקוח", (640, 160, 110, 18)),   # a title above, not beside
    ), find_masks(img))
    named = name_masks(view)
    assert [(m.label_text, m.field_type) for m in named.masks] == [
        ("שם מלא:", "full_name"), ("טלפון", "phone"), (None, None)]
    assert [m.bbox for m in named.masks] == [m.bbox for m in view.masks]
    assert named.texts == view.texts


def test_an_english_label_is_on_the_left():
    img, draw = page()
    box(draw, 200, 200, 150, 28)
    view = AttackerView("x.png", (text("r1", "Phone:", (60, 204, 80, 16)),), find_masks(img))
    assert name_masks(view).masks[0].field_type == "phone"


def test_text_beside_a_mask_that_is_not_a_label_names_nothing():
    img, draw = page()
    box(draw, 400, 200, 150, 28)
    view = AttackerView("x.png", (text("r1", "שלום", (680, 205, 70, 16)),), find_masks(img))
    assert name_masks(view).masks[0].field_type is None


def test_masks_get_ids_and_are_opaque():
    img, draw = page()
    box(draw, 400, 200, 150, 28), box(draw, 380, 300, 170, 28)
    assert [(m.id, m.style) for m in find_masks(img)] == [("m1", "opaque"), ("m2", "opaque")]
