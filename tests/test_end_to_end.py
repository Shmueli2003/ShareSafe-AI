"""End-to-end run and the results table (evaluation/end_to_end.py, task #9).

The label-view tests use the canonical order (tests/fixtures/order_canonical.json)
and two variants of it; they need no browser and no OCR. The last tests run the
real path (OCR + Presidio) on rendered screenshots and are skipped without the tools.
"""

import copy
import json
from pathlib import Path

import pytest

from sharesafe.evaluation import end_to_end
from sharesafe.labels import parse_label_file

FIXTURE = Path(__file__).parent / "fixtures" / "order_canonical.json"


def canonical() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def field(data: dict, field_id: str) -> dict:
    return next(f for f in data["fields"] if f["id"] == field_id)


def control() -> dict:
    """The canonical order with unrelated clues: customer number 48151623 and a
    username with another surname. Both guesses are wrong."""
    data = canonical()
    field(data, "f3")["value"] = "48151623"
    field(data, "f5")["value"] = "@dana.levi84"
    for clue in data["clues"]:
        clue["is_real"] = False
    data["kind"] = "control"
    return data


def clean() -> dict:
    """No clue at all: a customer number that is not 8 digits and a shop username."""
    data = canonical()
    field(data, "f3")["value"] = "C-1042"
    field(data, "f5")["value"] = "@shop.support"
    data["clues"] = []
    data["kind"] = "clean"
    return data


def evaluate(data: dict) -> end_to_end.ImageResult:
    return end_to_end.evaluate(parse_label_file(data), end_to_end.label_view)


# --- one screenshot -------------------------------------------------------------------

def test_canonical_order_two_reconstructions_before_and_none_after():
    # The canonical repair: hiding the customer number and the username (2 regions)
    # leaves 0 correct reconstructions, and the order number stays visible.
    r = evaluate(canonical())
    assert r.correct_before == 2
    assert r.correct_after == 0
    assert r.hidden == 2
    assert r.unnecessary == 0
    assert (r.needed_visible, r.needed_total) == (3, 3)
    assert r.conflicts == 0
    assert r.clue_targets_found is True


def test_a_clue_the_first_masking_already_hid_is_not_a_missed_clue():
    # Our recognizers also find a phone inside a WhatsApp link, so the link is hidden from the start.
    data = canonical()
    x, y, w, h = field(data, "f3")["bbox"]  # here: the customer number, under a mask of its own
    data["versions"][0]["masks"].append({"field_id": "f3", "bbox": [x + w - 300, y, 300, h], "style": "opaque"})
    r = evaluate(data)
    assert r.correct_before == 1  # only the full name
    assert r.clue_targets_found is True


def test_baseline_masking_left_no_protected_field_visible():
    assert evaluate(canonical()).not_masked == 0


def test_a_protected_field_left_visible_by_the_masking_is_counted():
    data = canonical()
    masks = data["versions"][0]["masks"]
    masks[:] = [m for m in masks if m["field_id"] != "f6"]  # the phone stays visible
    assert evaluate(data).not_masked == 1


def test_control_wrong_guesses_and_every_hidden_region_unnecessary():
    # The canonical control: 48151623 -> wrong guess; the prototype still hides it.
    r = evaluate(control())
    assert r.correct_before == 0
    assert r.correct_after == 0
    assert r.hidden == 2           # the customer number and the username
    assert r.unnecessary == 2
    assert r.clue_targets_found is True  # no real clue to find


def test_clean_screenshot_nothing_to_do():
    r = evaluate(clean())
    assert (r.correct_before, r.correct_after, r.hidden, r.unnecessary) == (0, 0, 0, 0)
    assert (r.needed_visible, r.needed_total) == (3, 3)


def test_real_clue_whose_target_is_not_reconstructed_is_reported():
    # The ID clue is marked real, but the customer number no longer starts the ID.
    data = canonical()
    field(data, "f3")["value"] = "48151623"
    r = evaluate(data)
    assert r.correct_before == 1  # only the full name
    assert r.clue_targets_found is False


def test_only_the_first_guess_for_a_mask_counts_and_a_conflict_is_reported():
    # Two 8-digit numbers: the attacker's first guess for the ID comes from the
    # customer number (wrong), so the ID is not reconstructed before the repair,
    # although a later guess, from the order number, is right. The repair hides
    # the customer number (unnecessary: only a wrong guess used it) but cannot
    # hide the order number, which the scenario needs: that is a conflict, the
    # user is warned, and the right guess becomes the first one after the repair.
    data = canonical()
    field(data, "f3")["value"] = "48151623"
    field(data, "f9")["value"] = "12345678"  # the order number
    r = evaluate(data)
    assert r.correct_before == 1  # the full name only
    assert r.conflicts == 1
    assert r.correct_after == 1   # the ID, left visible on purpose with a warning
    assert r.hidden == 2          # the customer number and the username
    assert r.unnecessary == 1     # the customer number
    assert (r.needed_visible, r.needed_total) == (3, 3)


def test_success_criterion_reports_a_reconstruction_left_after_the_repair():
    data = canonical()
    field(data, "f3")["value"] = "48151623"
    field(data, "f9")["value"] = "12345678"
    data["clues"] = [c for c in data["clues"] if c["route"] == "full_name"]
    problems = end_to_end.success_problems([evaluate(data)])
    assert problems == ["order_canonical.png: 1 correct reconstruction(s) after the repair "
                        "(1 conflict warning(s) shown)"]


# --- screenshot types -----------------------------------------------------------------

@pytest.mark.parametrize("make, expected", [
    (canonical, "clues: id_check_digit+full_name"),
    (control, "control"),
    (clean, "clean"),
])
def test_screenshot_type_from_kind_and_real_clue_routes(make, expected):
    assert end_to_end.screenshot_type(parse_label_file(make())) == expected


def test_screenshot_type_with_one_real_route():
    data = canonical()
    data["clues"] = [c for c in data["clues"] if c["route"] == "id_check_digit"]
    assert end_to_end.screenshot_type(parse_label_file(data)) == "clues: id_check_digit"


# --- a folder and the table -----------------------------------------------------------

def write_set(folder: Path, items: dict[str, dict]) -> None:
    for name, data in items.items():
        data = copy.deepcopy(data)
        data["image"] = f"{name}.png"
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_run_folder_reads_every_label_file_in_order(tmp_path):
    write_set(tmp_path, {"b_control": control(), "a_demo": canonical(), "c_clean": clean()})
    results = end_to_end.run_folder(tmp_path, use_label_view=True)
    assert [r.image for r in results] == ["a_demo.png", "b_control.png", "c_clean.png"]


def test_rows_group_by_type_in_a_fixed_order_with_a_total():
    results = [evaluate(clean()), evaluate(control()), evaluate(canonical()), evaluate(control())]
    rows = end_to_end.summarize(results)
    assert [(r.screenshot_type, r.images, r.correct_before, r.correct_after, r.hidden, r.unnecessary)
            for r in rows] == [
        ("clues: id_check_digit+full_name", 1, 2, 0, 2, 0),
        ("control", 2, 0, 0, 4, 4),
        ("clean", 1, 0, 0, 0, 0),
        ("total", 4, 2, 0, 6, 4),
    ]


def test_success_criterion_met_on_the_canonical_set():
    results = [evaluate(canonical()), evaluate(control()), evaluate(clean())]
    assert end_to_end.success_problems(results) == []


def test_success_criterion_names_what_failed():
    data = canonical()
    field(data, "f3")["value"] = "48151623"  # the real ID clue is not reconstructed
    problems = end_to_end.success_problems([evaluate(data)])
    assert problems == ["order_canonical.png: a real clue's target was not reconstructed before the repair"]


def test_success_criterion_reports_a_protected_field_left_unmasked():
    data = canonical()
    masks = data["versions"][0]["masks"]
    masks[:] = [m for m in masks if m["field_id"] != "f6"]  # the phone stays visible
    problems = end_to_end.success_problems([evaluate(data)])
    assert problems == ["order_canonical.png: 1 protected field(s) left visible by the baseline masking"]


def test_ocr_report_gives_the_first_image_apart_because_it_loads_the_models(capsys):
    from dataclasses import replace
    r = evaluate(canonical())
    results = [replace(r, seconds=12.0), replace(r, seconds=2.0), replace(r, seconds=3.0)]
    end_to_end.print_report(results, use_label_view=False)
    out = capsys.readouterr().out
    assert "seconds per image: mean 2.5, max 3.0, without the first image" in out
    assert "first image: 12.0 (also loads Presidio and spaCy)" in out


def test_label_view_report_gives_one_timing_line(capsys):
    from dataclasses import replace
    r = evaluate(canonical())
    end_to_end.print_report([replace(r, seconds=0.2), replace(r, seconds=0.4)], use_label_view=True)
    out = capsys.readouterr().out
    assert "seconds per image: mean 0.3, max 0.4\n" in out
    assert "first image" not in out


def test_report_prints_the_table_and_the_path(tmp_path, capsys):
    write_set(tmp_path, {"a_demo": canonical(), "b_control": control()})
    end_to_end.print_report(end_to_end.run_folder(tmp_path, use_label_view=True), use_label_view=True)
    out = capsys.readouterr().out
    assert "label file (MOCK" in out
    assert "clues: id_check_digit+full_name" in out
    assert "success criterion: met" in out


def test_empty_folder(tmp_path, capsys):
    end_to_end.print_report(end_to_end.run_folder(tmp_path, use_label_view=True), use_label_view=True)
    assert "no labelled screenshots found" in capsys.readouterr().out


def test_cli_path_options_override_the_config(tmp_path, capsys, monkeypatch):
    write_set(tmp_path, {"a_demo": canonical()})
    monkeypatch.setattr(end_to_end.config, "USE_LABEL_VIEW", False)
    end_to_end.main([str(tmp_path), "--label-view"])
    assert "label file (MOCK" in capsys.readouterr().out


def test_cli_ocr_path_without_the_ocr_tools_says_what_to_install(tmp_path, capsys, monkeypatch):
    write_set(tmp_path, {"a_demo": canonical()})

    def missing(folder, out_dir):
        raise ModuleNotFoundError("No module named 'pytesseract'", name="pytesseract")
    monkeypatch.setattr(end_to_end, "ocr_view", missing)
    with pytest.raises(SystemExit) as exit_info:
        end_to_end.main([str(tmp_path), "--ocr"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "pytesseract" in err and 'pip install -e ".[masking]"' in err


def test_cli_folder_that_does_not_exist(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        end_to_end.main([str(tmp_path / "missing"), "--label-view"])
    assert exit_info.value.code == 2
    assert "not a folder" in capsys.readouterr().err


# --- a saved run (the demo shows the whole-set table from it) --------------------------

def test_a_saved_run_loads_back_the_same_results(tmp_path):
    results = [evaluate(canonical()), evaluate(control()), evaluate(clean())]
    path = tmp_path / "table.json"
    end_to_end.save_results(results, path, use_label_view=False, folder=tmp_path)
    saved = end_to_end.load_results(path)
    assert saved.results == results
    assert saved.use_label_view is False
    assert saved.folder == str(tmp_path)
    assert saved.saved_at  # when the run was saved, shown with the table


def test_cli_save_writes_the_run_it_printed(tmp_path, capsys):
    folder = tmp_path / "set"
    folder.mkdir()
    write_set(folder, {"a_demo": canonical(), "b_control": control()})
    out = tmp_path / "table.json"
    end_to_end.main([str(folder), "--label-view", "--save", str(out)])
    saved = end_to_end.load_results(out)
    assert [r.image for r in saved.results] == ["a_demo.png", "b_control.png"]
    assert saved.use_label_view is True
    assert f"saved: {out}" in capsys.readouterr().out


def test_cli_save_refuses_a_file_inside_the_screenshot_folder(tmp_path, capsys):
    # Every *.json there is read as a label file, so a saved run would break the next run.
    write_set(tmp_path, {"a_demo": canonical()})
    with pytest.raises(SystemExit) as exit_info:
        end_to_end.main([str(tmp_path), "--label-view", "--save", str(tmp_path / "table.json")])
    assert exit_info.value.code == 2
    assert "outside the screenshot folder" in capsys.readouterr().err
    assert not (tmp_path / "table.json").exists()


def test_save_creates_the_folder_it_writes_to(tmp_path):
    path = tmp_path / "runs" / "table.json"
    end_to_end.save_results([evaluate(canonical())], path, use_label_view=True, folder=tmp_path)
    assert end_to_end.load_results(path).results[0].correct_before == 2


def test_report_after_the_models_were_loaded_gives_one_timing_line(capsys):
    # In the demo Presidio and spaCy are loaded before the set runs, so the
    # first image is not slower than the others and is not reported apart.
    from dataclasses import replace
    r = evaluate(canonical())
    end_to_end.print_report([replace(r, seconds=1.0), replace(r, seconds=2.0)],
                            use_label_view=False, preloaded=True)
    out = capsys.readouterr().out
    assert "seconds per image: mean 1.5, max 2.0\n" in out
    assert "first image" not in out


# --- the real path: OCR + Presidio on rendered screenshots ----------------------------

@pytest.fixture(scope="module")
def rendered_demo(tmp_path_factory):
    from tests.test_baseline_masking import tools_or_skip
    tools_or_skip()
    from sharesafe.generator.build import generate_many
    out = tmp_path_factory.mktemp("end_to_end")
    try:
        generate_many([0], out, "demo")
        generate_many([21], out, "demo_control")
    except Exception as e:
        if "Executable doesn't exist" in str(e):
            pytest.skip("Chromium not installed: python -m playwright install chromium")
        raise
    return out


def test_ocr_path_on_the_demo_and_its_control(rendered_demo):
    results = {r.image: r for r in end_to_end.run_folder(rendered_demo, use_label_view=False)}
    demo = results["order_0000_demo.png"]
    assert (demo.correct_before, demo.correct_after, demo.hidden, demo.unnecessary) == (2, 0, 2, 0)
    ctrl = results["order_0021_demo_control.png"]
    assert (ctrl.correct_before, ctrl.correct_after, ctrl.hidden, ctrl.unnecessary) == (0, 0, 1, 1)
    assert demo.not_masked == 0 and ctrl.not_masked == 0
    assert end_to_end.success_problems(list(results.values())) == []
