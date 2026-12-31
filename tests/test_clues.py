"""Task #4: planting clues and control cases (ID and full name), the demo image and the prototype set.

The fake-order tests run without extras. The rendering tests need the
generator extras and Chromium (see tests/test_generator.py) and are skipped
without them.
"""

import re

import pytest

from sharesafe.generator.clues import VARIANTS, plant
from sharesafe.generator.fake_data import SURNAMES, fake_order, id_check_digit

SEEDS = range(200)


def test_clean_is_unchanged():
    for seed in SEEDS:
        order = fake_order(seed)
        assert plant(order, "clean", seed) == (order, (), "clean")


def test_id_clue_customer_number_is_the_ids_first_8_digits():
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "id_clue", seed)
        assert planted.customer_number == order.national_id[:8]
        # The check digit rebuilds exactly the hidden ID.
        assert planted.customer_number + id_check_digit(planted.customer_number) == order.national_id
        assert kind == "real_clue"
        assert [(c.field_type, c.target_type, c.route, c.is_real) for c in clues] == [
            ("customer_number", "national_id", "id_check_digit", True)]


def test_id_control_looks_like_a_clue_but_gives_a_wrong_id():
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "id_control", seed)
        assert re.fullmatch(r"\d{8}", planted.customer_number)  # same format as a real clue
        assert planted.customer_number + id_check_digit(planted.customer_number) != order.national_id
        assert kind == "control"
        assert [c.is_real for c in clues] == [False]


def test_only_the_customer_number_changes():
    for variant in ("id_clue", "id_control"):
        for seed in SEEDS:
            order = fake_order(seed)
            planted, _, _ = plant(order, variant, seed)
            assert planted.national_id == order.national_id
            assert planted.full_name == order.full_name
            assert planted.username == order.username
            assert planted.order_number == order.order_number


SURNAME_EN = {he: en for he, en in SURNAMES}


def username_parts(username: str) -> list[str]:
    return username.lstrip("@").rstrip("0123456789").split(".")


def test_name_clue_username_carries_the_first_name_and_surname():
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "name_clue", seed)
        assert re.fullmatch(r"@[a-z]+\.[a-z]+\d{2}", planted.username)
        assert username_parts(planted.username) == [order.first_name_en, SURNAME_EN[order.surname]]
        assert planted.greeting == f"שלום {order.first_name}"
        assert kind == "real_clue"
        assert [(c.field_type, c.target_type, c.route, c.is_real) for c in clues] == [
            ("greeting", "full_name", "full_name", True), ("username", "full_name", "full_name", True)]
        # Only the username changes; the customer number stays a 6-digit non-clue.
        assert planted.customer_number == order.customer_number


def test_name_control_username_carries_another_surname():
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "name_control", seed)
        first, last = username_parts(planted.username)
        assert first == order.first_name_en
        assert last != order.surname_en and last in SURNAME_EN.values()  # looks like a real surname
        assert kind == "control"
        assert [c.is_real for c in clues] == [False, False]


def test_demo_is_the_canonical_screenshot():
    planted, clues, kind = plant(fake_order(0), "demo", 0)
    assert (planted.greeting, planted.username, planted.full_name) == ("שלום דנה", "@dana.cohen84", "דנה כהן")
    assert (planted.customer_number, planted.national_id) == ("12345678", "123456782")
    assert id_check_digit("12345678") == "2"
    assert kind == "real_clue" and len(clues) == 3 and all(c.is_real for c in clues)


def test_demo_control_is_the_canonical_control():
    order = fake_order(21)
    planted, clues, kind = plant(order, "demo_control", 21)
    assert planted.customer_number == "48151623"
    assert "48151623" + id_check_digit("48151623") == "481516235" != planted.national_id
    assert kind == "control" and [c.is_real for c in clues] == [False]


def test_prototype_set_has_five_of_each_type_plus_the_demo_pair():
    from collections import Counter
    from sharesafe.generator.build import PROTOTYPE_SET
    kinds = Counter(plant(fake_order(seed), variant, seed)[2] for seed, variant in PROTOTYPE_SET)
    variants = Counter(variant for _, variant in PROTOTYPE_SET)
    assert len(PROTOTYPE_SET) == 22
    assert variants["id_clue"] == variants["name_clue"] == variants["clean"] == 5
    assert variants["id_control"] + variants["name_control"] == 5
    assert variants["demo"] == variants["demo_control"] == 1
    assert kinds == {"real_clue": 11, "control": 6, "clean": 5}
    assert len({seed for seed, _ in PROTOTYPE_SET}) == 22  # one seed per image: no repeated orders


def test_planting_is_reproducible():
    for variant in VARIANTS:
        assert plant(fake_order(5), variant, 5) == plant(fake_order(5), variant, 5)


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="unknown variant"):
        plant(fake_order(1), "name_clue_typo", 1)


# --- rendering + first attack (needs Chromium) ---------------------------------

@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    pytest.importorskip("playwright")
    from sharesafe.generator.build import generate_many
    out = tmp_path_factory.mktemp("clues")
    try:
        labels = {v: generate_many([1, 2, 3], out, v)
                  for v in ("id_clue", "id_control", "name_clue", "name_control")}
        labels["demo"] = generate_many([0], out, "demo")
        labels["demo_control"] = generate_many([21], out, "demo_control")
        labels["clean"] = generate_many([1, 2, 3], out, "clean")
    except Exception as e:  # Chromium not installed
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out, labels


def first_guess(out, label: dict, field_type: str):
    """Run the attack on the MOCK view of the baseline version; return
    (first guess for the mask over the field of this type, its true value)."""
    from sharesafe.attack.engine import run_attack
    from sharesafe.evaluation.mock_view import build_view
    from sharesafe.labels import load_label_file
    lf = load_label_file(out / label["image"].replace(".png", ".json"))
    view, region_to_field = build_view(lf, "baseline_opaque")
    field = next(f for f in lf.fields if f.type == field_type)
    mask = next(r for r, f in region_to_field.items() if f == field.id and r.startswith("m"))
    guesses = [g for g in run_attack(view) if g.target_mask_id == mask]
    return (guesses[0].value if guesses else None), field.value


def first_id_guess(out, label: dict):
    return first_guess(out, label, "national_id")


def test_label_files_record_the_planted_clue(rendered):
    from sharesafe.labels import load_label_file
    out, labels = rendered
    expected = {
        "id_clue": ("real_clue", True, [("customer_number", "national_id")]),
        "id_control": ("control", False, [("customer_number", "national_id")]),
        "name_clue": ("real_clue", True, [("greeting", "full_name"), ("username", "full_name")]),
        "name_control": ("control", False, [("greeting", "full_name"), ("username", "full_name")]),
        "demo": ("real_clue", True, [("customer_number", "national_id"),
                                     ("greeting", "full_name"), ("username", "full_name")]),
        "demo_control": ("control", False, [("customer_number", "national_id")]),
    }
    for variant, (kind, is_real, pairs) in expected.items():
        for lab in labels[variant]:
            lf = load_label_file(out / lab["image"].replace(".png", ".json"))  # also checks kind vs clues
            assert lf.kind == kind
            assert [(lf.field(c.field_id).type, lf.field(c.target_field).type) for c in lf.clues] == pairs
            assert all(c.is_real is is_real for c in lf.clues)


def test_name_clue_fields_stay_visible_and_the_full_name_is_masked(rendered):
    # What route (b) needs: the greeting and the username visible, the full name under a mask.
    from sharesafe.evaluation.mock_view import build_view
    from sharesafe.labels import load_label_file
    out, labels = rendered
    for lab in labels["name_clue"] + labels["demo"]:
        lf = load_label_file(out / lab["image"].replace(".png", ".json"))
        view, region_to_field = build_view(lf, "baseline_opaque")
        visible = {t.text for t in view.texts}
        by_type = {f.type: f for f in lf.fields}
        assert by_type["greeting"].value in visible and by_type["username"].value in visible
        assert by_type["full_name"].id in {region_to_field[m.id] for m in view.masks}


def test_attack_rebuilds_the_demo_id(rendered):
    out, labels = rendered
    (lab,) = labels["demo"]
    assert first_id_guess(out, lab) == ("123456782", "123456782")


def test_attack_is_wrong_on_the_demo_control(rendered):
    out, labels = rendered
    (lab,) = labels["demo_control"]
    guess, true_id = first_id_guess(out, lab)
    assert guess == "481516235" != true_id


def test_attack_rebuilds_the_id_from_a_real_clue(rendered):
    out, labels = rendered
    for lab in labels["id_clue"]:
        guess, true_id = first_id_guess(out, lab)
        assert guess == true_id


def test_attack_is_wrong_on_a_control_case(rendered):
    out, labels = rendered
    for lab in labels["id_control"]:
        guess, true_id = first_id_guess(out, lab)
        assert guess is not None and guess != true_id


# --- route (b) end to end -------------------------------------------------------

def test_attack_rebuilds_the_full_name_from_a_name_clue(rendered):
    out, labels = rendered
    for lab in labels["name_clue"]:
        guess, true_name = first_guess(out, lab, "full_name")
        assert guess == true_name


def test_attack_is_wrong_on_a_name_control(rendered):
    out, labels = rendered
    for lab in labels["name_control"]:
        guess, true_name = first_guess(out, lab, "full_name")
        assert guess is not None and guess != true_name


def test_attack_rebuilds_both_fields_on_the_demo(rendered):
    # The demo screenshot of the prototype card: both reconstructions, each the first guess for its mask.
    out, labels = rendered
    (lab,) = labels["demo"]
    assert first_guess(out, lab, "national_id") == ("123456782", "123456782")
    assert first_guess(out, lab, "full_name") == ("דנה כהן", "דנה כהן")


def test_no_full_name_guess_on_clean_or_id_images(rendered):
    out, labels = rendered
    for variant in ("clean", "id_clue", "id_control", "demo_control"):
        for lab in labels[variant]:
            assert first_guess(out, lab, "full_name")[0] is None


# --- the delivery update (task #17): phone and address clues -------------------

def test_phone_clue_the_sms_line_holds_the_customers_own_number():
    from sharesafe.attack.routes.phone_link import phones_in
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "phone_clue", seed)
        # As automatic messages write it: the international form, not a link.
        assert planted.link.startswith("+972-") and phones_in(planted.link) == [order.phone]
        assert planted.link_label == "עדכון ב-SMS"
        assert kind == "real_clue"
        assert [(c.field_type, c.target_type, c.route, c.is_real) for c in clues] == [
            ("link", "phone", "phone_link", True)]


def test_phone_control_is_the_shops_number():
    from sharesafe.attack.routes.phone_link import phones_in
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "phone_control", seed)
        [phone] = phones_in(planted.link)
        assert planted.link.startswith("wa.me/972") and planted.link_title == "שירות הלקוחות בוואטסאפ"
        assert phone != order.phone and kind == "control" and [c.is_real for c in clues] == [False]


def test_address_clue_status_holds_the_customers_own_address():
    from sharesafe.attack.routes.address import addresses_in
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "address_clue", seed)
        assert [a.value for a in addresses_in(planted.status_detail)] == [order.address]
        assert kind == "real_clue"
        assert [(c.field_type, c.target_type, c.route, c.is_real) for c in clues] == [
            ("free_text", "address", "address", True)]


def test_address_control_is_a_pickup_point():
    from sharesafe.attack.routes.address import addresses_in
    for seed in SEEDS:
        order = fake_order(seed)
        planted, clues, kind = plant(order, "address_control", seed)
        [found] = addresses_in(planted.status_detail)
        assert found.value != order.address and kind == "control" and [c.is_real for c in clues] == [False]


def test_a_clean_order_has_no_phone_or_address_outside_its_row():
    from sharesafe.attack.routes.address import addresses_in
    from sharesafe.attack.routes.phone_link import phones_in
    for seed in SEEDS:
        order = fake_order(seed)
        for line in (order.link, order.status_detail, order.order_status):
            assert not phones_in(line) and not addresses_in(line)


def test_the_delivery_demo_leaks_the_name_the_phone_and_the_address():
    planted, clues, kind = plant(fake_order(0), "delivery_demo", 0)
    assert (planted.full_name, planted.username) == ("דנה כהן", "@dana.cohen84")
    assert (planted.phone, planted.link) == ("052-7654321", "+972-52-7654321")
    assert (planted.address, planted.status_detail) == ("הרצל 25, באר שבע", "להרצל 25, באר שבע")
    assert kind == "real_clue" and all(c.is_real for c in clues)
    assert {c.target_type for c in clues} == {"full_name", "phone", "address"}
