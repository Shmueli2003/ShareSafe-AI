"""Task #4: planting the ID clue and its control case.

The fake-order tests run without extras. The rendering tests need the
generator extras and Chromium (see tests/test_generator.py) and are skipped
without them.
"""

import re

import pytest

from sharesafe.generator.clues import VARIANTS, plant
from sharesafe.generator.fake_data import fake_order, id_check_digit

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
        labels = {v: generate_many([1, 2, 3], out, v) for v in ("id_clue", "id_control")}
    except Exception as e:  # Chromium not installed
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out, labels


def first_id_guess(out, label: dict):
    """Run the attack on the MOCK view of the baseline version; return
    (first guess for the mask over the ID, true ID)."""
    from sharesafe.attack.engine import run_attack
    from sharesafe.evaluation.mock_view import build_view
    from sharesafe.labels import load_label_file
    lf = load_label_file(out / label["image"].replace(".png", ".json"))
    view, region_to_field = build_view(lf, "baseline_opaque")
    id_field = next(f for f in lf.fields if f.type == "national_id")
    id_mask = next(r for r, f in region_to_field.items() if f == id_field.id and r.startswith("m"))
    guesses = [g for g in run_attack(view) if g.target_mask_id == id_mask]
    return (guesses[0].value if guesses else None), id_field.value


def test_label_files_record_the_planted_clue(rendered):
    from sharesafe.labels import load_label_file
    out, labels = rendered
    for variant, expected_kind, is_real in (("id_clue", "real_clue", True), ("id_control", "control", False)):
        for lab in labels[variant]:
            lf = load_label_file(out / lab["image"].replace(".png", ".json"))  # also checks kind vs clues
            assert lf.kind == expected_kind
            (clue,) = lf.clues
            assert lf.field(clue.field_id).type == "customer_number"
            assert lf.field(clue.target_field).type == "national_id"
            assert clue.is_real is is_real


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
