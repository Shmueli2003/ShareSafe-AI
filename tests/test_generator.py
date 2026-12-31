"""Task #2: fake details, rendering, label files and the MOCK baseline version.

Setup for the rendering tests: `pip install -e .[dev,generator]`, then once
`python -m playwright install chromium`. Without Playwright or Chromium they are
skipped; the fake-data and check tests still run (the generator imports
Playwright and Pillow only when it renders or draws). The generator never imports
sharesafe.labels; this test is where its output is checked against the
contract, through parse_label_file.
"""

import random
import re
import unicodedata

import pytest

from sharesafe.config import SCENARIOS, UNIFORM_MASK_WIDTH_PX
from sharesafe.contracts import uniform_mask_bbox
from sharesafe.generator.build import (
    GeneratorError, check_masks_cover_only_their_field, hideable_masks)
from sharesafe.generator.fake_data import fake_national_id, fake_order, id_check_digit
from sharesafe.generator.render import RenderedField

SCENARIO = SCENARIOS["customer_service"]


def is_valid_id(id9: str) -> bool:
    """Independent check of the full 9 digits (check-digit algorithm), for testing the generator."""
    total = 0
    for i, ch in enumerate(id9):
        p = int(ch) * (1 if i % 2 == 0 else 2)
        total += sum(int(d) for d in str(p))  # digit sum, written differently from the generator
    return len(id9) == 9 and total % 10 == 0


# --- fake details -------------------------------------------------------------

def test_check_digit_canonical_examples():
    assert id_check_digit("12345678") == "2"
    assert id_check_digit("48151623") == "5"


def test_check_digit_exactly_one_valid_completion():
    rng = random.Random(7)
    for _ in range(2000):
        first8 = "".join(rng.choice("0123456789") for _ in range(8))
        valid = [d for d in "0123456789" if is_valid_id(first8 + d)]
        assert valid == [id_check_digit(first8)]


def test_fake_ids_are_valid():
    rng = random.Random(3)
    assert all(is_valid_id(fake_national_id(rng)) for _ in range(10_000))


def test_check_digit_rejects_bad_input():
    for bad in ("1234567", "123456789", "1234567a"):
        with pytest.raises(ValueError):
            id_check_digit(bad)


def test_fake_order_formats():
    for seed in range(200):
        o = fake_order(seed)
        assert is_valid_id(o.national_id)
        assert re.fullmatch(r"05[0-9]-\d{7}", o.phone)
        assert o.email.endswith("@example.com")  # reserved domain: never a real mailbox
        assert re.fullmatch(r"\d{6}", o.customer_number)  # 6 digits: cannot be the ID's first 8
        assert re.fullmatch(r"\d{6}", o.order_number)
        assert re.fullmatch(r"\d\d\.\d\d\.2026", o.order_date)
        assert o.greeting == f"שלום {o.first_name}"
        for text in (o.full_name, o.address, o.order_status, o.greeting):
            assert unicodedata.is_normalized("NFC", text)


def test_clean_order_username_has_no_name():
    for seed in range(200):
        o = fake_order(seed)
        assert o.first_name_en not in o.username and o.surname_en not in o.username


def test_same_seed_same_order():
    assert fake_order(42) == fake_order(42)
    assert fake_order(42) != fake_order(43)


# --- generation-time checks ---------------------------------------------------

def field(type_, bbox, label_bbox=None):
    return RenderedField(type=type_, text="x", bbox=bbox,
                         label_text="ל" if label_bbox else None, label_bbox=label_bbox)


def test_hideable_field_wider_than_mask_is_refused():
    wide = field("username", (500, 0, UNIFORM_MASK_WIDTH_PX + 1, 20))
    with pytest.raises(GeneratorError, match="username"):
        hideable_masks([wide], SCENARIO.needed, UNIFORM_MASK_WIDTH_PX)


def test_hideable_field_without_room_on_its_left_is_refused():
    # The username box measured in the first template version: the mask
    # would have to start at x = 104 + 111 - 300 < 0.
    near_left_edge = field("username", (104, 59, 111, 17))
    with pytest.raises(GeneratorError, match="username"):
        hideable_masks([near_left_edge], SCENARIO.needed, UNIFORM_MASK_WIDTH_PX)


def test_wide_needed_field_is_allowed():
    # A needed field is never hidden, so its width and position do not matter.
    wide = field("order_status", (0, 0, UNIFORM_MASK_WIDTH_PX + 50, 20))
    assert hideable_masks([wide], SCENARIO.needed, UNIFORM_MASK_WIDTH_PX) == []


def test_mask_over_a_label_is_refused():
    fields = [field("national_id", (400, 0, 100, 20), label_bbox=(520, 0, 40, 20))]
    with pytest.raises(GeneratorError, match="label"):
        check_masks_cover_only_their_field(fields, [(0, (300, 0, 230, 20))])


def test_mask_over_another_field_is_refused():
    fields = [field("national_id", (400, 0, 100, 20)), field("customer_number", (200, 0, 100, 20))]
    with pytest.raises(GeneratorError, match="customer_number"):
        check_masks_cover_only_their_field(fields, [(0, (250, 0, 250, 20))])


# --- rendering (needs Chromium) -----------------------------------------------

@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    pytest.importorskip("playwright")
    from sharesafe.generator.build import generate_many
    out = tmp_path_factory.mktemp("generated")
    try:
        labels = generate_many([1, 2, 3], out)
    except Exception as e:  # Chromium not installed
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out, labels


def test_label_files_follow_the_contract(generated):
    from sharesafe.labels import load_label_file
    out, _ = generated
    for path in sorted(out.glob("*.json")):
        lf = load_label_file(path)  # raises LabelError on anything outside contract v0.2
        assert lf.kind == "clean" and lf.clues == ()
        assert [v.name for v in lf.versions] == ["baseline_opaque"]


def test_png_sizes_match_image_size(generated):
    from PIL import Image
    out, labels = generated
    for lab in labels:
        for name in (lab["image"], lab["versions"][0]["image"]):
            with Image.open(out / name) as img:
                assert list(img.size) == lab["image_size"]


def test_all_template_fields_and_labels(generated):
    _, labels = generated
    expected_labels = {
        "username": None, "greeting": None, "order_number": "מספר הזמנה", "date": "תאריך",
        "order_status": "סטטוס", "full_name": "שם מלא", "national_id": "ת.ז.",
        "customer_number": "מספר לקוח", "phone": "טלפון", "email": "דוא״ל", "address": "כתובת",
    }
    for lab in labels:
        assert {f["type"]: f["label_text"] for f in lab["fields"]} == expected_labels


def test_values_match_the_fake_order(generated):
    _, labels = generated
    for seed, lab in zip([1, 2, 3], labels):
        o = fake_order(seed)
        values = {f["type"]: f["value"] for f in lab["fields"]}
        assert values["national_id"] == o.national_id
        assert values["full_name"] == o.full_name
        assert values["email"] == o.email
        assert values["greeting"] == o.greeting


def test_baseline_masks_exactly_the_protected_fields(generated):
    _, labels = generated
    for lab in labels:
        types = {f["id"]: f["type"] for f in lab["fields"]}
        masked = {types[m["field_id"]] for m in lab["versions"][0]["masks"]}
        assert masked == set(SCENARIO.protected)
        assert not masked & SCENARIO.needed


def test_masks_are_uniform_right_anchored_and_cover_their_field(generated):
    _, labels = generated
    for lab in labels:
        boxes = {f["id"]: f["bbox"] for f in lab["fields"]}
        for m in lab["versions"][0]["masks"]:
            fx, fy, fw, fh = boxes[m["field_id"]]
            assert m["bbox"] == [fx + fw - UNIFORM_MASK_WIDTH_PX, fy, UNIFORM_MASK_WIDTH_PX, fh]


def test_masked_pixels_are_opaque(generated):
    from PIL import Image
    out, labels = generated
    for lab in labels:
        version = lab["versions"][0]
        with Image.open(out / version["image"]) as img:
            img = img.convert("RGB")
            for m in version["masks"]:
                x, y, w, h = m["bbox"]
                assert img.crop((x, y, x + w, y + h)).getcolors() == [(w * h, (0, 0, 0))]


def test_every_hideable_field_has_room_for_a_mask(generated):
    _, labels = generated
    for lab in labels:
        for f in lab["fields"]:
            if f["type"] not in SCENARIO.needed:
                x, _, _, _ = uniform_mask_bbox(tuple(f["bbox"]), UNIFORM_MASK_WIDTH_PX)
                assert x >= 0, f["type"]


def test_card_clues_have_room_for_a_mask(tmp_path):
    # The repair in the demo hides the customer number and the username of the
    # prototype card (12345678, @dana.cohen84). Render them in the template and
    # check that every hideable field, these two included, can take a mask
    # without touching another field or a label.
    pytest.importorskip("playwright")
    from dataclasses import replace
    from sharesafe.generator.build import TEMPLATE, template_values
    from sharesafe.generator.render import Renderer, fill_template
    order = replace(fake_order(1), first_name="דנה", surname="כהן",
                    username="@dana.cohen84", customer_number="12345678")
    try:
        with Renderer() as r:
            fields = r.render(fill_template(TEMPLATE, template_values(order)), tmp_path / "card.png")
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    masks = dict(hideable_masks(fields, SCENARIO.needed, UNIFORM_MASK_WIDTH_PX))
    types = [f.type for f in fields]
    for t in ("username", "customer_number", "greeting", *SCENARIO.protected):
        assert types.index(t) in masks, t


def test_attacker_view_never_shows_a_protected_value(generated):
    # End to end with the MOCK view: what the attacker sees of a generated image
    # holds none of the masked values.
    from sharesafe.evaluation.mock_view import build_view
    from sharesafe.labels import load_label_file
    out, labels = generated
    for lab in labels:
        lf = load_label_file(out / lab["image"].replace(".png", ".json"))
        view, _ = build_view(lf, "baseline_opaque")
        visible = " ".join(t.text for t in view.texts)
        for f in lf.fields:
            if f.type in SCENARIO.protected:
                assert f.value not in visible
        assert len(view.masks) == len(SCENARIO.protected)


# --- Layouts of the same order confirmation (task #17) ---

@pytest.fixture(scope="module")
def layouts(tmp_path_factory):
    # One image of three types in every layout. generate_order itself refuses an
    # image where a uniform mask would not fit or would touch another field.
    pytest.importorskip("playwright")
    from sharesafe.generator.build import LAYOUTS, generate_order
    from sharesafe.generator.render import Renderer
    out = tmp_path_factory.mktemp("layouts")
    labels = {}
    try:
        with Renderer() as r:
            for key, template in LAYOUTS.items():
                labels[key] = [generate_order(seed, out, r, variant, template)
                               for seed, variant in ((41, "id_clue"), (42, "name_clue"), (43, "clean"))]
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out, labels


def test_every_layout_has_the_same_fields(layouts):
    _, labels = layouts
    first = sorted(f["type"] for f in labels["a"][0]["fields"])
    for key, labs in labels.items():
        for lab in labs:
            assert sorted(f["type"] for f in lab["fields"]) == first, key


def test_every_layout_label_names_its_field(layouts):
    # The baseline infers a field from the label next to it, so every wording
    # a layout uses must map to that field's type.
    from sharesafe.masking.field_inference import infer_field_type
    _, labels = layouts
    for key, labs in labels.items():
        for lab in labs:
            for f in lab["fields"]:
                if f["label_text"] is not None:
                    assert infer_field_type(f["label_text"]) == f["type"], (key, f["label_text"])


def test_every_layout_is_recorded_and_follows_the_contract(layouts):
    from sharesafe.generator.build import LAYOUTS
    from sharesafe.labels import load_label_file
    out, labels = layouts
    names = set()
    for key, labs in labels.items():
        for lab in labs:
            assert lab["template"] == LAYOUTS[key]
            load_label_file(out / lab["image"].replace(".png", ".json"))  # raises outside the contract
            names.add(lab["image"])
    assert len(names) == sum(len(labs) for labs in labels.values())  # no layout overwrites another


def test_layout_set_has_every_type():
    from sharesafe.generator.build import layout_set
    images = layout_set(300)
    assert [seed for seed, _ in images] == list(range(300, 320))
    assert {kind for _, kind in images} == {"id_clue", "name_clue", "id_control", "name_control", "clean"}


def test_unknown_layout_is_refused(tmp_path):
    from sharesafe.generator.build import generate_order
    with pytest.raises(ValueError, match="unknown layout"):
        generate_order(1, tmp_path, renderer=None, template="no_such_layout")


# --- The delivery update (task #17) ---

def test_delivery_set_has_every_type():
    from sharesafe.generator.build import delivery_set
    images = delivery_set(500)
    assert [seed for seed, _ in images] == list(range(500, 500 + len(images)))
    assert {kind for _, kind in images} == {"name_clue", "phone_clue", "address_clue", "delivery_demo",
                                            "name_control", "phone_control", "address_control", "clean"}


@pytest.fixture(scope="module")
def deliveries(tmp_path_factory):
    pytest.importorskip("playwright")
    from sharesafe.generator.build import DELIVERY, generate_order
    from sharesafe.generator.render import Renderer
    out = tmp_path_factory.mktemp("deliveries")
    try:
        with Renderer() as r:
            labels = {v: generate_order(seed, out, r, v, DELIVERY) for seed, v in enumerate(
                ("delivery_demo", "phone_control", "address_control", "name_clue", "clean"), 1)}
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out, labels


def test_a_delivery_update_follows_the_contract(deliveries):
    from sharesafe.labels import load_label_file
    from sharesafe.masking.field_inference import infer_field_type
    out, labels = deliveries
    for lab in labels.values():
        lf = load_label_file(out / lab["image"].replace(".png", ".json"))
        assert lf.template == "delivery_update"
        assert "national_id" not in {f.type for f in lf.fields}
        assert all(infer_field_type(f.label_text) in (f.type, None) for f in lf.fields)


def test_the_attack_and_the_repair_on_a_delivery_update(deliveries):
    # The evaluator's view (label file): what leaks, what is hidden, what stays.
    from sharesafe.evaluation.end_to_end import evaluate, label_view
    from sharesafe.labels import load_label_file
    out, labels = deliveries
    got = {v: evaluate(load_label_file(out / lab["image"].replace(".png", ".json")), label_view)
           for v, lab in labels.items()}
    assert {v: (r.correct_before, r.correct_after, r.hidden, r.unnecessary) for v, r in got.items()} == {
        "delivery_demo": (3, 0, 3, 0), "phone_control": (0, 0, 1, 1), "address_control": (0, 0, 1, 1),
        "name_clue": (1, 0, 1, 0), "clean": (0, 0, 0, 0)}
    assert all(r.needed_visible == r.needed_total == 3 for r in got.values())
