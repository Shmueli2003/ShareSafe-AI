"""Repair loop: attack -> hide -> attack again until no guess is left (task #7).

The end-to-end tests play the evaluator: they may read ground truth to check
the result. repair() itself only gets the attacker's view and the scenario.
"""

import json
from pathlib import Path

import pytest

from sharesafe import config
from sharesafe.attack.engine import run_attack
from sharesafe.config import SCENARIOS
from sharesafe.contracts import AttackerView, MaskRegion, Scenario, TextRegion
from sharesafe.evaluation.mock_view import build_view
from sharesafe.labels import parse_label_file
from sharesafe.repair.explain import CONFLICT_EXPLANATION, EXPLANATIONS, conflict_explanation, explanation_for
from sharesafe.repair.loop import repair

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"
SCENARIO = SCENARIOS["customer_service"]


def canonical(customer_number="12345678", id_clue_is_real=True):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    next(f for f in data["fields"] if f["id"] == "f3")["value"] = customer_number
    next(c for c in data["clues"] if c["field_id"] == "f3")["is_real"] = id_clue_is_real
    labels = parse_label_file(data)
    view, region_to_field = build_view(labels, "baseline_opaque")
    return labels, view, region_to_field


def region_of(region_to_field, field_id):
    return next(r for r, f in region_to_field.items() if f == field_id)


def correct_reconstructions(labels, region_to_field, view):
    hits = set()
    for g in run_attack(view):
        field_id = region_to_field.get(g.target_mask_id)
        if field_id is None:
            continue
        field = labels.field(field_id)
        if field.type in SCENARIO.protected and g.value == field.value:
            hits.add(field.type)
    return sorted(hits)


# --- the canonical screenshot (prototype card, steps 1-4) -----------------------

def test_canonical_repair_hides_customer_number_and_username_only():
    labels, view, region_to_field = canonical()
    assert correct_reconstructions(labels, region_to_field, view) == ["full_name", "national_id"]

    result = repair(view, SCENARIO)

    # 2 regions: the customer number and the username; the greeting stays visible
    assert [region_to_field[h.region_id] for h in result.hidden] == ["f3", "f5"]
    assert correct_reconstructions(labels, region_to_field, result.view) == []
    assert run_attack(result.view) == []
    assert region_of(region_to_field, "f9") in [t.id for t in result.view.texts]  # order number visible
    assert region_of(region_to_field, "f1") in [t.id for t in result.view.texts]  # greeting visible
    assert result.conflicts == ()
    assert result.rounds == 1  # one round hides both clues; the next attack finds nothing


def test_each_hidden_region_gets_the_fixed_sentence_of_its_route():
    labels, view, region_to_field = canonical()
    result = repair(view, SCENARIO)
    assert [(h.route, h.explanation) for h in result.hidden] == [
        ("id_check_digit", EXPLANATIONS["id_check_digit"]),
        ("full_name", EXPLANATIONS["full_name"]),
    ]


def test_control_case_is_hidden_anyway_and_counts_as_one_unnecessary_region():
    # 48151623 is unrelated to the ID: the guess is wrong, but the system cannot know that
    labels, view, region_to_field = canonical("48151623", id_clue_is_real=False)
    result = repair(view, SCENARIO)

    real_clue_fields = {c.field_id for c in labels.clues if c.is_real}
    unnecessary = [h.region_id for h in result.hidden if region_to_field[h.region_id] not in real_clue_fields]
    assert [region_to_field[r] for r in unnecessary] == ["f3"]  # the customer number
    assert correct_reconstructions(labels, region_to_field, result.view) == []


# --- loop behavior on small views ----------------------------------------------

def text(region_id, value, y, label=None, field_type=None):
    return TextRegion(id=region_id, text=value, bbox=(400, y, 160, 28), label_text=label, field_type=field_type)


def mask(region_id, field_type, y, label=None):
    return MaskRegion(id=region_id, bbox=(270, y, 300, 28), style="opaque", label_text=label, field_type=field_type)


def test_a_clean_view_is_left_as_it_is():
    v = AttackerView("clean.png", (text("t1", "שלום דנה", 100, field_type=None),), (mask("m1", "national_id", 200),))
    result = repair(v, SCENARIO)
    assert result.view == v and result.hidden == () and result.conflicts == () and result.rounds == 0


def test_masks_the_repair_added_are_not_attacked_again():
    # After the username (no label, so no field type) is hidden, route (a) would treat its new
    # mask as an unknown field and guess an ID into it from the unrelated 8-digit number.
    # The system knows what it hid there, so that guess is ignored and nothing more is hidden.
    v = AttackerView("x.png", (
        text("t1", "שלום דנה", 100),
        text("t2", "@dana.cohen84", 150),
        text("t3", "48151623", 200, label="מספר לקוח", field_type="customer_number"),
    ), (mask("m1", "full_name", 300, label="שם מלא"),))
    result = repair(v, SCENARIO)
    assert [h.region_id for h in result.hidden] == ["t2"]
    assert "t3" in [t.id for t in result.view.texts]


def test_a_guess_only_a_needed_field_could_defeat_is_warned_about_not_hidden():
    # a date without separators looks like an 8-digit clue; the date is needed, so it stays
    v = AttackerView("d.png", (text("t1", "13122026", 100, label="תאריך", field_type="date"),),
                     (mask("m1", "national_id", 200, label="ת.ז."),))
    result = repair(v, SCENARIO)
    assert result.hidden == ()
    assert result.view == v
    assert [(c.guess.clue_ids, c.explanation) for c in result.conflicts] == [(("t1",), CONFLICT_EXPLANATION)]


def test_a_phone_link_is_hidden_and_the_phone_cannot_be_rebuilt_again():
    v = AttackerView("p.png", (text("t1", "wa.me/972527654321", 100), text("t2", "718204", 150, label="מספר הזמנה",
                                                                          field_type="order_number")),
                     (mask("m1", "phone", 300, label="טלפון"),))
    result = repair(v, SCENARIO)
    assert [(h.region_id, h.route) for h in result.hidden] == [("t1", "phone_link")]
    assert run_attack(result.view) == [] and [t.id for t in result.view.texts] == ["t2"]


def test_only_the_address_part_of_a_status_is_hidden():
    v = AttackerView("a.png", (text("t1", "ממתינה לאיסוף", 100, label="סטטוס", field_type="order_status"),
                               text("t2", "בהרצל 25, באר שבע", 150)), (mask("m1", "address", 300, label="כתובת"),))
    result = repair(v, SCENARIO)
    assert [(h.region_id, h.route) for h in result.hidden] == [("t2", "address")]
    assert run_attack(result.view) == [] and [t.id for t in result.view.texts] == ["t1"]


def test_every_route_has_a_sentence():
    from sharesafe.attack.engine import ROUTES
    assert all(explanation_for(r.name).startswith("הוסתר כי") for r in ROUTES)


def test_when_the_first_name_is_protected_the_greeting_is_not_kept_on_a_tie():
    # e.g. a public post that protects the first name too (semester B): no reason to keep the greeting
    protects_first_name = Scenario(name="first_name_protected",
                                   protected=SCENARIO.protected | {"first_name"}, needed=SCENARIO.needed)
    v = AttackerView("p.png", (text("t1", "שלום דנה", 100), text("t2", "@dana.cohen84", 150)),
                     (mask("m1", "full_name", 300, label="שם מלא"),))
    assert [h.region_id for h in repair(v, SCENARIO).hidden] == ["t2"]               # greeting kept
    # The greeting goes first; then the username alone still gives the name (first.last), so it goes too.
    result = repair(v, protects_first_name)
    assert [h.region_id for h in result.hidden] == ["t1", "t2"] and run_attack(result.view) == []


@pytest.mark.parametrize("call", [lambda: explanation_for("id_check_digit"), conflict_explanation])
def test_the_fixed_sentences_are_used_only_while_their_mock_flag_is_on(monkeypatch, call):
    monkeypatch.setattr(config, "USE_FIXED_EXPLANATIONS", False)
    with pytest.raises(NotImplementedError, match="explanation"):
        call()
