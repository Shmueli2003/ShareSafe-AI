"""The prototype demo (sharesafe/demo.py, task #11).

The label-view tests (MOCK path) use the canonical order and its canonical
control, with blank images; they need no browser and no OCR. The last test runs
the real path on rendered screenshots and is skipped without the tools.
"""

import json
from pathlib import Path

import pytest
from PIL import Image

from sharesafe import demo
from sharesafe.evaluation import end_to_end
from sharesafe.labels import load_label_file
from tests.test_end_to_end import canonical, field, rendered_demo  # noqa: F401 (rendered_demo is a fixture)


def canonical_control() -> dict:
    """The canonical control: customer number 48151623 is not related to the ID,
    and the username is a neutral word, so only one (wrong) guess is made."""
    data = canonical()
    field(data, "f3")["value"] = "48151623"
    field(data, "f5")["value"] = "@sunflower"
    data["clues"] = [{"field_id": "f3", "route": "id_check_digit", "target_field": "f2", "is_real": False}]
    data["kind"] = "control"
    data["image"] = "ctrl.png"
    data["versions"][0]["image"] = "ctrl.baseline_opaque.png"
    return data


def write_demo_set(folder: Path) -> Path:
    """The demo screenshot and its control as label files, with blank masked images."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in [("order_0000_demo", canonical()), ("order_0021_demo_control", canonical_control())]:
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        Image.new("RGB", tuple(data["image_size"]), "white").save(folder / data["versions"][0]["image"])
    return folder


def printed(capsys) -> str:
    """What the demo printed, without the invisible left-to-right marks."""
    return capsys.readouterr().out.replace(demo.LRM, "")


def options(tmp_path: Path, **kw) -> demo.Options:
    return demo.Options(use_label_view=kw.pop("use_label_view", True), out_dir=tmp_path / "out",
                        pause=False, open_images=False, **kw)


# --- Hebrew in a terminal --------------------------------------------------------------

@pytest.mark.parametrize("line, shown", [
    ("שלום דנה", "הנד םולש"),
    ('ת"ז 123456782', '123456782 ז"ת'),
    ("@dana.cohen84", "@dana.cohen84"),                   # no Hebrew: unchanged
    ('  ניחוש 1 (ת"ז)', '  (ז"ת) 1 שוחינ'),               # indentation stays on the left; brackets mirrored
    ("מתוך '@dana.cohen84'", "'@dana.cohen84' ךותמ"),      # a Latin word stays whole, with its @ and quotes
    ("order.png: שלום דנה", "order.png: הנד םולש"),        # a line that starts in Latin keeps its order
    ("נטענו ו-spaCy: 1.2 שניות", "תוינש spaCy: 1.2-ו ונעטנ"),  # a Hebrew prefix and a colon stay Hebrew
    ("הכלים נטענו ב-2.0 שניות: Tesseract, Presidio ו-spaCy.",   # the demo's loading line
     ".spaCy-ו Tesseract, Presidio :תוינש 2.0-ב ונעטנ םילכה"),
    ("ניחוש 1: 123456782", "123456782 :1 שוחינ"),          # two numbers in a row keep the Hebrew order
    ("ב-2026-12-30 23:15 · OCR", "OCR · 23:15 2026-12-30-ב"),  # and so does a Latin word after a number
])
def test_visual_order_for_a_terminal_without_right_to_left_support(line, shown):
    assert demo.visual_order(line) == shown


@pytest.mark.parametrize("line, shown", [
    ("שלום דנה", "    הנד םולש"),                          # starts at the right edge
    ("  שלום דנה", "  הנד םולש  "),                         # indentation is on the right, where the line starts
    ("   • '@ab'", "  '@ab' •   "),                         # an item of a Hebrew list, even if it has no Hebrew itself
    ("", ""),
    ("אחת שתיים שלוש ארבע", "   םייתש תחא\n   עברא שולש"),  # a long line continues on the next one, in reading order
])
def test_lines_start_at_the_right_edge(line, shown):
    assert demo.right_aligned(line, width=12) == shown


def test_a_hebrew_line_that_starts_with_a_number_still_reads_right_to_left():
    # The repair's list: the hidden value comes first, then the label next to it.
    line = "• '12345678' ליד 'מספר לקוח'"
    assert demo.right_aligned(line, width=30) == "  'חוקל רפסמ' דיל '12345678' •"


def test_latin_words_in_a_hebrew_line_are_marked_left_to_right():
    # In a terminal that does lay out Hebrew, "@" would otherwise move to the
    # other end of the username.
    assert demo.mark_ltr_words("מתוך '@dana.cohen84'") == "מתוך \u200e'@dana.cohen84'\u200e"
    assert demo.mark_ltr_words("seconds 1.2") == "seconds 1.2"
    # A Hebrew prefix ("ו-") and the colon after the word are not marked.
    assert demo.mark_ltr_words("ו-spaCy: 1.2") == "ו-\u200espaCy\u200e: \u200e1.2\u200e"


# --- the demo on the label view (MOCK) -------------------------------------------------

def test_demo_screenshot_two_reconstructions_then_none(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    shown, control = demo.run_demo(folder, options(tmp_path))
    assert (shown.right_before, shown.hidden, shown.unnecessary, shown.right_after) == (2, 2, 0, 0)
    out = printed(capsys)
    assert "123456782" in out and "12345678" in out
    assert "דנה כהן" in out and "@dana.cohen84" in out
    assert "הוסתר כי מהמספר הזה אפשר להשלים את מספר הזהות המוסתר בעזרת ספרת הביקורת." in out
    assert "MOCK" in out


def test_control_wrong_guess_hidden_anyway_one_unnecessary_region(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    _, control = demo.run_demo(folder, options(tmp_path))
    assert (control.right_before, control.hidden, control.unnecessary, control.right_after) == (0, 1, 1, 0)
    out = printed(capsys)
    assert "481516235" in out and "שגוי" in out
    assert "הסתרה מיותרת: 1" in out


def test_the_second_attack_ignores_the_masks_the_repair_drew(tmp_path, capsys):
    # The order number (needed) is also the start of the ID: it stays visible, with
    # a conflict warning. Its 8 digits must not be "guessed" into the unlabelled mask
    # the repair drew over the username; the system knows what it hid there.
    data = canonical()
    field(data, "f9")["value"] = "12345678"
    folder = tmp_path / "set"
    write_demo_set(folder)
    (folder / "order_0000_demo.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    shown, _ = demo.run_demo(folder, options(tmp_path))
    out = printed(capsys)
    assert "אזהרה" in out                      # the conflict is shown
    assert shown.right_after == 1               # the ID can still be completed from the order number
    assert "למסכה בלי תווית" not in out


def test_the_repaired_images_are_written(tmp_path):
    folder = write_demo_set(tmp_path / "set")
    shown, _ = demo.run_demo(folder, options(tmp_path))
    with Image.open(shown.repaired_png) as img:
        x, y, w, h = shown.after_view.masks[-1].bbox
        assert img.getpixel((x + w // 2, y + h // 2)) == (0, 0, 0)  # an added mask is drawn
    with Image.open(shown.compare_png) as img:
        assert img.width > 2 * 1080  # after and before, side by side


def test_the_whole_set_table_runs_at_the_end(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    demo.run_demo(folder, options(tmp_path))
    out = printed(capsys)
    assert "clues: id_check_digit+full_name" in out
    assert "success criterion: met" in out


def test_the_whole_set_table_from_a_saved_run(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    results = [end_to_end.evaluate(load_label_file(p), end_to_end.label_view) for p in sorted(folder.glob("*.json"))]
    table = tmp_path / "table.json"
    end_to_end.save_results(results, table, use_label_view=True, folder=folder)
    saved_at = end_to_end.load_results(table).saved_at
    demo.run_demo(folder, options(tmp_path, table=table))
    out = printed(capsys)
    assert saved_at in out
    assert "success criterion: met" in out


def test_visual_hebrew_reverses_the_hebrew_lines(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    demo.run_demo(folder, options(tmp_path, visual_hebrew=True))
    out = printed(capsys)
    assert "ןהכ הנד" in out
    assert "דנה כהן" not in out


def test_visual_hebrew_fills_the_terminal_from_the_right(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "101")
    folder = write_demo_set(tmp_path / "set")
    demo.run_demo(folder, options(tmp_path, visual_hebrew=True))
    hebrew = [line for line in printed(capsys).splitlines() if demo.HEBREW.search(line)]
    # One column is left free, so the terminal does not wrap a full line.
    assert hebrew and {len(line) for line in hebrew} == {100}


def test_cli_without_the_demo_screenshot_says_how_to_make_it(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        demo.main([str(tmp_path), "--label-view", "--no-pause", "--no-open"])
    assert exit_info.value.code == 2
    assert "--prototype-set" in capsys.readouterr().err


def test_cli_runs_the_demo(tmp_path, capsys):
    folder = write_demo_set(tmp_path / "set")
    demo.main([str(folder), "--label-view", "--no-pause", "--no-open", "--out", str(tmp_path / "out")])
    out = printed(capsys)
    assert "שלב 6" in out and "success criterion: met" in out


# --- the real path: OCR + Presidio, and the repaired image read again ------------------

def test_demo_on_rendered_screenshots(rendered_demo, tmp_path, capsys):  # noqa: F811
    shown, control = demo.run_demo(rendered_demo, options(tmp_path, use_label_view=False))
    assert (shown.right_before, shown.hidden, shown.unnecessary, shown.right_after) == (2, 2, 0, 0)
    assert (control.right_before, control.hidden, control.unnecessary, control.right_after) == (0, 1, 1, 0)
    # The repaired image, read again with OCR, no longer shows the clues,
    # and the order number is still there.
    lf = load_label_file(rendered_demo / "order_0000_demo.json")
    value = {f.type: f.value for f in lf.fields}
    seen = " ".join(t.text for t in shown.after_view.texts)
    assert value["customer_number"] not in seen and value["username"] not in seen
    assert value["order_number"] in seen
    out = printed(capsys)
    assert "123456782" in out and "דנה כהן" in out and "481516235" in out
