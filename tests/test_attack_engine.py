"""First attack end to end on a hand-written label file (milestone "first attack runs", task #3).

The test plays the evaluator: it may read ground truth to check the attacker's
first guess. The attack itself only gets the view.
"""

import json
from pathlib import Path

from sharesafe.attack.engine import run_attack
from sharesafe.evaluation.mock_view import build_view
from sharesafe.labels import parse_label_file

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"


def attack_fixture(customer_number: str, is_real: bool):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    next(f for f in data["fields"] if f["id"] == "f3")["value"] = customer_number
    # keep the label file honest: is the customer number really a clue to the ID?
    next(c for c in data["clues"] if c["field_id"] == "f3")["is_real"] = is_real
    labels = parse_label_file(data)
    view, region_to_field = build_view(labels, "baseline_opaque")
    return labels, view, region_to_field, run_attack(view)


def first_guess_for(guesses, mask_id):
    return next(g for g in guesses if g.target_mask_id == mask_id)


def test_id_is_reconstructed_from_the_customer_number():
    labels, view, region_to_field, guesses = attack_fixture("12345678", is_real=True)

    id_mask = next(m for m in view.masks if region_to_field[m.id] == "f2")
    first = first_guess_for(guesses, id_mask.id)

    assert first.value == "123456782"
    assert first.route == "id_check_digit"
    assert first.n_candidates == 1
    assert [region_to_field[c] for c in first.clue_ids] == ["f3"]  # the customer number
    assert first.value == labels.field("f2").value                 # correct reconstruction


def test_control_customer_number_gives_a_wrong_guess():
    labels, view, region_to_field, guesses = attack_fixture("48151623", is_real=False)

    id_mask = next(m for m in view.masks if region_to_field[m.id] == "f2")
    first = first_guess_for(guesses, id_mask.id)

    assert first.value == "481516235"
    assert first.value != labels.field("f2").value                 # wrong guess
