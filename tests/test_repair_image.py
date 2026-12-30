"""The repaired image: drawing the masks the repair added, and reading it again (repair/image.py, task #11)."""

from PIL import Image

from sharesafe.contracts import AttackerView, MaskRegion, TextRegion
from sharesafe.ocr.tesseract import OcrRegion
from sharesafe.repair import image
from sharesafe.repair.image import added_masks, draw_repair, drawn_box, reread

WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def text(region_id, bbox, label=None):
    return TextRegion(id=region_id, text="x", bbox=bbox, label_text=label, field_type=None)


def mask(region_id, bbox, label=None):
    return MaskRegion(id=region_id, bbox=bbox, style="opaque", label_text=label, field_type=None)


def test_added_masks_are_the_ones_the_repair_added_in_their_order():
    before = AttackerView("a.png", (text("t1", (10, 100, 50, 20)), text("t2", (10, 200, 50, 20))),
                          (mask("m1", (0, 0, 300, 34)),))
    after = AttackerView("a.png", (), (mask("m1", (0, 0, 300, 34)),
                                       mask("t2", (0, 200, 300, 20)), mask("t1", (0, 100, 300, 20))))
    assert [m.id for m in added_masks(before, after)] == ["t2", "t1"]


def test_an_added_mask_gets_the_height_of_the_baseline_masks_centred_on_it():
    # Without this a mask the repair added would be thinner than the others,
    # and the image would show which masks were added later.
    assert drawn_box((100, 200, 300, 20), 34, []) == (100, 193, 300, 34)


def test_the_taller_box_still_covers_the_whole_mask():
    for y, h in [(200, 20), (200, 21), (5, 20)]:
        x0, y0, w0, h0 = drawn_box((100, y, 300, h), 33, [])
        assert y0 <= y and y0 + h0 >= y + h


def test_an_added_mask_keeps_its_own_box_if_the_taller_one_would_touch_visible_text():
    assert drawn_box((100, 200, 300, 20), 34, [(150, 221, 40, 20)]) == (100, 200, 300, 20)


def test_an_added_mask_is_never_made_smaller():
    assert drawn_box((100, 200, 300, 40), 34, []) == (100, 200, 300, 40)


def test_draw_repair_draws_only_the_added_masks(tmp_path):
    masked = tmp_path / "masked.png"
    Image.new("RGB", (600, 400), WHITE).save(masked)
    before = AttackerView("masked.png", (text("t1", (200, 100, 100, 20)), text("t2", (200, 300, 100, 20))),
                          (mask("m1", (100, 10, 300, 34)),))
    after = AttackerView("masked.png", (text("t2", (200, 300, 100, 20)),),
                         (mask("m1", (100, 10, 300, 34)), mask("t1", (0, 100, 300, 20), label="מספר לקוח:")))
    out = tmp_path / "repaired.png"

    drawn = draw_repair(masked, out, before, after)

    assert drawn == [mask("t1", (0, 93, 300, 34), label="מספר לקוח:")]  # id and label kept
    with Image.open(out) as img:
        assert img.getpixel((150, 110)) == BLACK   # inside the new mask
        assert img.getpixel((150, 95)) == BLACK    # its extra height is drawn too
        assert img.getpixel((350, 110)) == WHITE   # beside it
        assert img.getpixel((150, 20)) == WHITE    # a baseline mask is already in the image: not drawn again
        assert img.getpixel((250, 310)) == WHITE   # visible text stays visible


def test_reread_keeps_only_the_text_outside_every_mask(tmp_path, monkeypatch):
    regions = [
        OcrRegion("שלום דנה", (500, 50, 120, 20), None, None),
        OcrRegion("|", (150, 105, 30, 10), None, None),                                # noise on a black box
        OcrRegion("100245", (300, 200, 80, 20), "מספר הזמנה:", (400, 200, 90, 20)),
        OcrRegion("abc", (320, 400, 60, 20), "ת.ז.:", (250, 400, 60, 20)),              # its label is under a mask
    ]
    monkeypatch.setattr(image, "read_regions", lambda path: regions)
    masks = [mask("m1", (0, 93, 300, 34)), mask("t3", (0, 395, 300, 30))]

    view = reread(tmp_path / "repaired.png", masks)

    assert [(t.id, t.text, t.label_text, t.field_type) for t in view.texts] == [
        ("r1", "שלום דנה", None, None),
        ("r2", "100245", "מספר הזמנה:", "order_number"),
        ("r3", "abc", None, None),
    ]
    assert view.masks == tuple(masks)
    assert view.image_id == "repaired.png"
