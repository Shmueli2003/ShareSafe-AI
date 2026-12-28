"""Task #10: control and edge cases, end to end on the real path (image -> OCR + Presidio -> attack -> repair).

Each case is one rendered order with one detail changed on purpose:
- an ID that starts with 0, planted as an 8-digit customer number "0xxxxxxx";
- the ID's first 8 digits shown as the order number, a needed field: the repair
  must not hide it, it must leave it visible with a conflict warning;
- an unrelated 8-digit customer number (the card's control, 48151623): wrong guess,
  still hidden, one unnecessary region;
- a name control: the greeting stays visible, only the username is hidden.

Needs Tesseract (heb/eng), Presidio with en_core_web_sm and Chromium; skipped otherwise.
"""

from dataclasses import replace

import pytest

from sharesafe.config import SCENARIOS
from sharesafe.generator.fake_data import fake_order, id_check_digit
from tests.test_baseline_masking import tools_or_skip

SCENARIO = SCENARIOS["customer_service"]


def render(order, tmp_path, name):
    """Render one order; return (png path, {field type: (value, bbox)}) from the page itself."""
    from sharesafe.generator.build import TEMPLATE, template_values
    from sharesafe.generator.render import Renderer, fill_template
    png = tmp_path / f"{name}.png"
    try:
        with Renderer() as r:
            fields = r.render(fill_template(TEMPLATE, template_values(order)), png)
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return png, {f.type: (f.text, f.bbox) for f in fields}


def run(png, tmp_path):
    """Baseline masking, then the repair loop; returns (baseline result, repair result)."""
    from sharesafe.masking.baseline import baseline_mask
    from sharesafe.repair.loop import repair
    base = baseline_mask(png, tmp_path / f"masked_{png.name}", SCENARIO)
    return base, repair(base.view, SCENARIO)


def first_guess_for(view, field_bbox):
    from sharesafe.attack.engine import run_attack
    from sharesafe.contracts import boxes_overlap
    guesses = run_attack(view)
    for m in view.masks:
        if boxes_overlap(m.bbox, field_bbox):
            return next((g.value for g in guesses if g.target_mask_id == m.id), None)
    return None


def visible(view, value):
    return any(t.text == value for t in view.texts)


@pytest.fixture(autouse=True)
def _tools():
    tools_or_skip()


def test_id_starting_with_zero_is_rebuilt_and_then_hidden(tmp_path):
    first8 = "01234567"
    order = replace(fake_order(300), national_id=first8 + id_check_digit(first8), customer_number=first8)
    png, fields = render(order, tmp_path, "leading_zero")
    base, fixed = run(png, tmp_path)
    assert visible(base.view, first8)  # OCR keeps the leading zero
    assert first_guess_for(base.view, fields["national_id"][1]) == order.national_id
    assert first_guess_for(fixed.view, fields["national_id"][1]) is None
    assert not visible(fixed.view, first8)


def test_a_clue_in_a_needed_field_gives_a_warning_not_a_mask(tmp_path):
    # The order number (needed) is the ID's first 8 digits: the only way to stop
    # the guess would be hiding a needed field, so it stays visible with a warning.
    order = fake_order(301)
    order = replace(order, order_number=order.national_id[:8])
    png, fields = render(order, tmp_path, "needed_clue")
    base, fixed = run(png, tmp_path)
    assert visible(fixed.view, order.order_number)
    assert len(fixed.conflicts) == 1
    assert fixed.conflicts[0].explanation
    assert fixed.hidden == ()


def test_the_cards_control_is_hidden_as_one_unnecessary_region(tmp_path):
    order = replace(fake_order(302), customer_number="48151623")
    png, fields = render(order, tmp_path, "card_control")
    base, fixed = run(png, tmp_path)
    assert first_guess_for(base.view, fields["national_id"][1]) == "481516235" != order.national_id
    assert len(fixed.hidden) == 1 and not visible(fixed.view, "48151623")
    assert visible(fixed.view, order.order_number)


def test_name_control_hides_only_the_username_and_keeps_the_greeting(tmp_path):
    from sharesafe.generator.clues import plant
    order, _, _ = plant(fake_order(303), "name_control", 303)
    png, fields = render(order, tmp_path, "name_control")
    base, fixed = run(png, tmp_path)
    guess = first_guess_for(base.view, fields["full_name"][1])
    assert guess is not None and guess != order.full_name  # a wrong full name
    assert visible(fixed.view, order.greeting)
    assert len(fixed.hidden) == 1
    assert not any(order.username.lstrip("@").split(".")[0] in t.text and "@" in t.text
                   for t in fixed.view.texts)
