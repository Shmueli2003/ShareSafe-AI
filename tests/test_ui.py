"""The local demo window (sharesafe/ui): one uploaded screenshot through the real engine.

Most tests replace OCR with the canonical order's view, so they need no Tesseract
and no browser. The last test uploads a rendered screenshot to the real path and is
skipped without the tools.
"""

import http.client
import io
import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from sharesafe.contracts import AttackerView, MaskRegion, TextRegion, boxes_overlap
from sharesafe.evaluation import end_to_end
from sharesafe.labels import parse_label_file
from sharesafe.masking.baseline import BaselineResult
from sharesafe.ui import server as server_module
from sharesafe.ui.checker import Checker, UploadError
from sharesafe.ui.server import make_server
from tests.test_end_to_end import canonical, field, rendered_demo  # noqa: F401 (rendered_demo is a fixture)


def png(size=(1080, 1400), **save) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, "PNG", **save)
    return out.getvalue()


def checker(tmp_path, data=None, view=None, found=()) -> Checker:
    """A checker that "reads" the canonical order (or data, or view) in every image, instead of OCR.

    found: the masks someone else already drew on the image.
    """
    view = view or end_to_end.label_view(parse_label_file(data or canonical()))

    def mask(image_path, out_path, scenario):
        Image.open(image_path).save(out_path)
        return BaselineResult(view=view, masks=[])

    def read(image_path, masks):
        """What is left to read under the masks, with new ids as every OCR run gives."""
        texts = [t for t in view.texts if not any(boxes_overlap(t.bbox, m.bbox) for m in masks)]
        return AttackerView("read", tuple(replace(t, id=f"r{i}") for i, t in enumerate(texts, 1)), tuple(masks))

    return Checker(tmp_path, mask=mask, read=read, find=lambda image_path: tuple(found), detect=lambda text: [])


def attacked(c: Checker) -> tuple[str, dict]:
    upload_id = c.scan(png())["id"]
    return upload_id, c.attack(upload_id)


def test_the_scan_lists_what_was_hidden(tmp_path):
    result = checker(tmp_path).scan(png())
    assert [m["name"] for m in result["masks"]] == ["תעודת זהות", "שם מלא", "טלפון", "מייל", "כתובת"]


def test_the_attack_shows_the_guesses_and_the_clues_they_came_from(tmp_path):
    _, result = attacked(checker(tmp_path))
    guesses = {g["target"]: g for g in result["guesses"]}
    assert guesses["national_id"]["value"] == "123456782"
    assert [(c["text"], c["source"]) for c in guesses["national_id"]["clues"]] == [("12345678", "מספר לקוח")]
    assert guesses["full_name"]["value"] == "דנה כהן"
    assert [(c["text"], c["source"]) for c in guesses["full_name"]["clues"]] == [
        ("שלום דנה", "ברכה"), ("@dana.cohen84", "שם משתמש")]


def test_every_guess_can_be_explained(tmp_path):
    # For the technical details: the steps of each route on these clues.
    _, result = attacked(checker(tmp_path))
    how = {g["target"]: g["how"] for g in result["guesses"]}
    assert how["national_id"] == {"prefix": "12345678", "tried": 10, "valid": ["2"]}
    assert how["full_name"] == {"greeting": True, "first_name": "דנה", "latin": "cohen", "surname": "כהן"}


def test_the_repair_hides_the_clues_and_a_new_attack_finds_nothing(tmp_path):
    c = checker(tmp_path)
    upload_id, _ = attacked(c)
    result = c.repair(upload_id)
    assert [h["text"] for h in result["hidden"]] == ["12345678", "@dana.cohen84"]
    assert all(h["why"].startswith("הוסתר כי") for h in result["hidden"])
    assert result["guesses"] == []
    assert [n["name"] for n in result["needed"]] == ["מספר הזמנה", "תאריך", "סטטוס הזמנה"]


def test_a_name_from_the_username_alone_is_explained_and_hidden(tmp_path):
    view = AttackerView("x", (region("u", "@dana.cohen84", 420, "שם משתמש", "username"), region("l", "שם:", 300)), ())
    c = checker(tmp_path, view=view, found=[drawn("m1", 300)])
    upload_id, result = attacked(c)
    [guess] = result["guesses"]
    assert (guess["value"], guess["how"]) == ("דנה כהן", {"greeting": False, "first_name": "דנה", "latin": "cohen", "surname": "כהן"})
    assert [h["text"] for h in c.repair(upload_id)["hidden"]] == ["@dana.cohen84"]


def test_there_is_no_repair_before_an_attack(tmp_path):
    c = checker(tmp_path)
    with pytest.raises(KeyError):
        c.repair(c.scan(png())["id"])


def test_one_leak_is_shown_once_even_if_it_fits_several_masks(tmp_path):
    # When OCR misses the labels, every route tries every mask and the same guess comes back for each.
    view = end_to_end.label_view(parse_label_file(canonical()))
    unlabelled = replace(view, masks=tuple(replace(m, label_text=None, field_type=None) for m in view.masks))
    _, result = attacked(checker(tmp_path, view=unlabelled))
    assert sorted(g["value"] for g in result["guesses"]) == ["123456782", "דנה כהן"]


def test_an_image_without_clues_has_no_guesses(tmp_path):
    data = canonical()
    field(data, "f3")["value"] = "110620"
    field(data, "f5")["value"] = "@coffeelover71"
    data["clues"], data["kind"] = [], "clean"
    _, result = attacked(checker(tmp_path, data))
    assert result["guesses"] == []


def test_a_clue_without_room_for_a_uniform_mask_is_hidden_anyway(tmp_path):
    # In a layout we do not know, the uniform mask can have no room, or would cover other text.
    view = end_to_end.label_view(parse_label_file(canonical()))
    clue = next(t for t in view.texts if t.text == "12345678")
    x, y, w, h = clue.bbox
    crowded = replace(view, texts=(*view.texts, replace(clue, id="t99", text="סניף", bbox=(x - w, y, w - 9, h))))
    c = checker(tmp_path, view=crowded)
    upload_id, _ = attacked(c)
    result = c.repair(upload_id)
    assert "12345678" in [h["text"] for h in result["hidden"]] and result["guesses"] == []


# --- an image that someone else already masked ------------------------------------------

def region(region_id, value, y, label=None, field_type=None, w=160):
    return TextRegion(id=region_id, text=value, bbox=(560 - w, y, w, 16), label_text=label, field_type=field_type)


def drawn(mask_id, y):
    return MaskRegion(id=mask_id, bbox=(400, y - 4, 165, 26), style="opaque", label_text=None, field_type=None)


def delivery(*extra, hidden=("full_name", "phone", "address")) -> tuple[AttackerView, tuple[MaskRegion, ...]]:
    """A delivery message as its owner sent it: what is still written, and the boxes they drew."""
    rows = {"full_name": ("שם:", 300), "phone": ("נייד:", 340), "address": ("כתובת:", 380)}
    labels = [TextRegion(id=f"l-{t}", text=rows[t][0], bbox=(680, rows[t][1], 60, 16), label_text=None, field_type=None)
              for t in hidden]
    texts = [region("a", "שלום דנה", 100), region("b", "718204", 140, "מספר הזמנה", "order_number"),
             region("c", "@dana.cohen84", 420, "שם משתמש", "username"), region("d", "wa.me/972527654321", 460, "קישור", "link")]
    return (AttackerView("x", (*texts, *labels, *extra), ()),
            tuple(drawn(f"m{i}", rows[t][1]) for i, t in enumerate(hidden, 1)))


def test_masks_someone_else_drew_are_found_and_named(tmp_path):
    view, found = delivery()
    result = checker(tmp_path, view=view, found=found).scan(png())
    assert result["found"] is True
    assert [m["name"] for m in result["masks"]] == ["שם מלא", "טלפון", "כתובת"]


def test_no_dark_edge_of_a_box_is_left_to_read(tmp_path, monkeypatch):
    # In an enlarged screenshot (150% display) the sides of a box are blurred, and OCR read them as "|".
    from sharesafe.ui import checker as ui
    img = Image.new("RGB", (400, 120), "white")
    img.paste("black", (100, 40, 300, 60))
    path = tmp_path / "x.png"
    img.resize((600, 180), Image.LANCZOS).save(path)
    seen = {}
    monkeypatch.setattr(ui, "reread", lambda copy, masks: seen.update(low=Image.open(copy).convert("L").getextrema()[0]))
    ui.read_masked(path, [MaskRegion(id="m1", bbox=(151, 61, 298, 28), style="opaque", label_text=None, field_type=None)])
    assert seen["low"] > 230


@pytest.mark.parametrize("x", [0, 1, 2, 4, 250])
def test_a_box_at_the_edge_of_the_image_is_erased_too(tmp_path, monkeypatch, x):
    # There is no pixel to the left of it, so the colour is taken from its right side.
    from sharesafe.ui import checker as ui
    path = tmp_path / "x.png"
    img = Image.new("RGB", (400, 120), "white")
    img.paste("black", (x, 40, x + 150, 66))
    img.save(path)
    seen = {}
    monkeypatch.setattr(ui, "reread", lambda copy, masks: seen.update(low=Image.open(copy).convert("L").getextrema()[0]))
    ui.read_masked(path, [MaskRegion(id="m1", bbox=(x, 40, 150, 26), style="opaque", label_text=None, field_type=None)])
    assert seen["low"] == 255


def test_a_greeting_to_nobody_does_not_hide_the_name_in_the_username(tmp_path):
    view = AttackerView("x", (region("g", "שלום רב", 100), region("u", "@dana.cohen84", 420, "שם משתמש", "username"), region("l", "שם:", 300)), ())
    c = checker(tmp_path, view=view, found=[drawn("m1", 300)])
    upload_id, result = attacked(c)
    assert [g["value"] for g in result["guesses"]] == ["דנה כהן"]
    assert [h["text"] for h in c.repair(upload_id)["hidden"]] == ["@dana.cohen84"]


def test_every_guess_has_a_row_in_the_list():
    # Two guesses on one box nobody could name, and one on a box that was added later.
    sync_api = pytest.importorskip("playwright.sync_api")
    page_html = (Path(server_module.__file__).parent / "page.html").read_text(encoding="utf-8")
    guess = lambda name, value, mask: {"name": name, "value": value, "mask": mask, "clues": [{"source": "קישור"}]}  # noqa: E731
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except sync_api.Error as e:
            pytest.skip(f"no Chromium: {e}")
        page = browser.new_page()
        page.set_content(page_html)
        rows = page.evaluate("([masks, guesses]) => { scan = { masks }; return rows(guesses, 'ok'); }", [
            [{"name": "פרט שהוסתר", "bbox": [1, 1, 9, 9]}],
            [guess("טלפון", "052-7654321", [1, 1, 9, 9]), guess("שם מלא", "דנה כהן", [1, 1, 9, 9]), guess("כתובת", "הרצל 25", [1, 50, 9, 9])]])
        browser.close()
    assert [(r["name"], r["status"]) for r in rows] == [("טלפון", "יש ניחוש"), ("שם מלא", "יש ניחוש"), ("כתובת", "יש ניחוש")]


def test_an_image_nobody_masked_goes_through_the_first_masking(tmp_path):
    assert checker(tmp_path).scan(png())["found"] is False


def test_what_someone_else_hid_is_attacked_and_repaired(tmp_path):
    view, found = delivery()
    c = checker(tmp_path, view=view, found=found)
    upload_id, result = attacked(c)
    assert {g["name"]: g["value"] for g in result["guesses"]} == {"שם מלא": "דנה כהן", "טלפון": "052-7654321"}
    assert result["visible"] == []  # the link is a clue of a guess, not a detail that was forgotten
    repaired = c.repair(upload_id)
    assert [h["text"] for h in repaired["hidden"]] == ["@dana.cohen84", "wa.me/972527654321"]
    assert repaired["guesses"] == [] and repaired["covered"] == []


def test_a_detail_that_was_forgotten_is_shown_and_hidden_too(tmp_path):
    phone = region("p", "052-7654321", 340, "נייד", "phone")
    view, found = delivery(phone, hidden=("full_name",))
    c = checker(tmp_path, view=view, found=found)
    upload_id, result = attacked(c)
    assert [v["name"] for v in result["visible"]] == ["טלפון"]
    repaired = c.repair(upload_id)
    assert [v["name"] for v in repaired["covered"]] == ["טלפון"]
    # Once the phone is hidden, the link gives it away, so the link goes too.
    assert [h["text"] for h in repaired["hidden"]] == ["@dana.cohen84", "wa.me/972527654321"]
    assert repaired["guesses"] == []


def test_a_name_the_model_found_in_a_sentence_is_marked_as_its_find(tmp_path):
    from sharesafe.masking.recognizers import Detection
    sentence, row = region("s", "לדנה כהן", 200), region("p", "052-7654321", 340, "נייד", "phone")
    view = AttackerView("x", (sentence, row, region("l", "שם:", 300)), ())
    c = checker(tmp_path, view=view, found=[drawn("m1", 300)])
    c._detect = lambda text: [Detection("full_name", 0, len(text))] if text == "לדנה כהן" else []
    _, result = attacked(c)
    assert [(v["name"], v["model"]) for v in result["visible"]] == [("שם מלא", True), ("טלפון", False)]


def test_a_detail_visible_in_its_own_row_is_not_a_guess(tmp_path):
    # What an existing tool left: the name and the address in their rows, the username, and boxes nobody can name.
    view = AttackerView("x", (region("n", "דנה כהן", 300, "שם מלא", "full_name"), region("u", "@dana.cohen84", 140),
                              region("a", "ויצמן 12, נתניה", 420, "כתובת", "address")), ())
    c = checker(tmp_path, view=view, found=[drawn("m1", 200), drawn("m2", 240)])
    upload_id, result = attacked(c)
    assert result["guesses"] == []
    assert [(v["name"], v["text"]) for v in result["visible"]] == [("שם מלא", "דנה כהן"), ("כתובת", "ויצמן 12, נתניה")]
    # The username is a clue already now: it is shown before it is hidden, with what it gives away.
    assert [(x["text"], x["target"]) for x in result["clues_left"]] == [("@dana.cohen84", "שם מלא")]
    repaired = c.repair(upload_id)
    # Once the name is hidden the username still gives it away: the attack finds it, and it goes too.
    assert [h["text"] for h in repaired["hidden"]] == ["@dana.cohen84"]
    assert [v["name"] for v in repaired["covered"]] == ["שם מלא", "כתובת"] and repaired["guesses"] == []


@pytest.mark.parametrize("hidden", [("full_name",), ("full_name", "phone"), ("full_name", "phone", "address")])
def test_everything_the_repair_hides_was_shown_by_the_attack(tmp_path, hidden):
    rows = {"phone": region("p", "052-7654321", 340, "נייד", "phone"), "address": region("h", "הרצל 25, באר שבע", 380, "כתובת", "address")}
    view, found = delivery(*(r for kind, r in rows.items() if kind not in hidden), hidden=hidden)
    c = checker(tmp_path, view=view, found=found)
    upload_id, result = attacked(c)
    shown = {x["text"] for g in result["guesses"] for x in g["clues"]} | {v["text"] for v in result["visible"] + result["clues_left"]}
    repaired = c.repair(upload_id)
    assert {h["text"] for h in repaired["hidden"] + repaired["covered"]} <= shown


def test_an_order_we_mask_ourselves_has_no_clue_that_was_not_shown(tmp_path):
    assert attacked(checker(tmp_path))[1]["clues_left"] == []


def test_a_forgotten_detail_is_hidden_even_when_nothing_can_be_rebuilt(tmp_path):
    view = AttackerView("x", (region("p", "052-7654321", 340, "נייד", "phone"), region("l", "שם:", 300)), ())
    c = checker(tmp_path, view=view, found=[drawn("m1", 300)])
    upload_id, result = attacked(c)
    assert result["guesses"] == [] and [v["name"] for v in result["visible"]] == ["טלפון"]
    assert [v["name"] for v in c.repair(upload_id)["covered"]] == ["טלפון"]


@pytest.mark.parametrize("text,expected", [
    ("wa.me/972527654321", "קישור"), ("+972-52-7654321", "מספר בהודעה"), ("להרצל 25, באר שבע", "שורה בהודעה")])
def test_a_clue_without_a_label_is_called_by_its_kind(tmp_path, text, expected):
    view = AttackerView("x", (region("t", text, 100, w=200),), ())
    _, result = attacked(checker(tmp_path, view=view, found=[drawn("m1", 300)]))
    assert [c["source"] for g in result["guesses"] for c in g["clues"]] == [expected]


def test_an_image_with_nothing_to_protect_is_not_called_clean(tmp_path):
    # A holiday photo, or a screenshot someone already masked: no guess does not mean no leak.
    result = checker(tmp_path, view=AttackerView("x", (), ())).scan(png())
    assert result["masks"] == []


def test_the_saved_copy_has_no_metadata(tmp_path):
    exif = Image.Exif()
    exif[0x010E] = "taken at home"
    c = checker(tmp_path)
    result = c.scan(png(exif=exif))
    with Image.open(c.image_path(result["id"], "original")) as saved:
        assert not saved.getexif() and "exif" not in saved.info


@pytest.mark.parametrize("data", [b"", b"not an image", png()[:200]])
def test_a_file_that_is_not_an_image_is_refused(tmp_path, data):
    with pytest.raises(UploadError):
        checker(tmp_path).scan(data)


# --- the local server ------------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    httpd = make_server(checker(tmp_path), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def call(httpd, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=30)
    conn.request(method, path, body, {"X-ShareSafe": "1"} if headers is None else headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def test_the_server_listens_only_on_this_computer(server):
    assert server.server_address[0] == "127.0.0.1"


def test_scan_attack_and_repair_over_http(server):
    status, data = call(server, "POST", "/scan", png())
    upload_id = json.loads(data)["id"]
    assert status == 200
    status, data = call(server, "GET", f"/image/{upload_id}/masked")
    assert status == 200 and data.startswith(b"\x89PNG")
    status, data = call(server, "POST", f"/attack/{upload_id}")
    assert status == 200 and len(json.loads(data)["guesses"]) == 2
    status, data = call(server, "POST", f"/repair/{upload_id}")
    assert status == 200 and json.loads(data)["guesses"] == []


def test_a_bad_file_gives_a_hebrew_message_not_a_crash(server):
    status, data = call(server, "POST", "/scan", b"not an image")
    assert status == 400 and "תמונה" in json.loads(data)["error"]


@pytest.mark.parametrize("headers", [{}, {"X-ShareSafe": "1", "Host": "evil.example"}])
def test_another_site_cannot_use_the_server(server, headers):
    # Without our header a page on another site could post to localhost; with a
    # foreign Host the request came through a name that points here (DNS rebinding).
    assert call(server, "POST", "/scan", png(), headers)[0] == 403


@pytest.mark.parametrize("path", ["/image/nope/masked", "/image/../../x/masked", "/nothing"])
def test_unknown_addresses_are_not_found(server, path):
    assert call(server, "GET", path)[0] == 404


def test_the_page_loads_nothing_from_the_internet(server):
    status, data = call(server, "GET", "/")
    page = data.decode("utf-8")
    assert status == 200 and "ShareSafe AI" in page
    assert "https://" not in page and "http://" not in page.replace("http://www.w3.org/2000/svg", "")


# --- the real path: OCR + Presidio -----------------------------------------------------

def test_a_rendered_screenshot_through_the_real_engine(rendered_demo, tmp_path):  # noqa: F811
    c = Checker(tmp_path)
    upload_id = c.scan((rendered_demo / "order_0000_demo.png").read_bytes())["id"]
    guesses = {g["value"]: g["clues"] for g in c.attack(upload_id)["guesses"]}
    assert sorted(guesses) == ["123456782", "דנה כהן"]
    # The black boxes must not disturb the reading of what is next to them.
    assert [(clue["source"], clue["text"]) for clue in guesses["123456782"]] == [("מספר לקוח", "12345678")]
    assert [clue["text"] for clue in guesses["דנה כהן"]] == ["שלום דנה", "@dana.cohen84"]
    result = c.repair(upload_id)
    assert len(result["hidden"]) == 2 and result["guesses"] == []


def test_a_screenshot_hidden_by_hand_through_the_real_engine(rendered_demo, tmp_path):  # noqa: F811
    # The whole point: black boxes drawn by a person, and only the picture reaches the system.
    from PIL import ImageDraw
    lab = json.loads((rendered_demo / "order_0000_demo.json").read_text(encoding="utf-8"))
    img = Image.open(rendered_demo / "order_0000_demo.png").convert("RGB")
    draw = ImageDraw.Draw(img)
    for i, f in enumerate(f for f in lab["fields"] if f["type"] in ("full_name", "national_id")):
        x, y, w, h = f["bbox"]
        draw.rectangle([x - 5 - 9 * i, y - 3, x + w + 4, y + h + 2], fill="black")
    out = io.BytesIO()
    img.save(out, "PNG")
    c = Checker(tmp_path)
    result = c.scan(out.getvalue())
    assert result["found"] is True and sorted(m["name"] for m in result["masks"]) == ["שם מלא", "תעודת זהות"]
    attack = c.attack(result["id"])
    assert sorted(g["value"] for g in attack["guesses"]) == ["123456782", "דנה כהן"]
    assert sorted(v["name"] for v in attack["visible"]) == ["טלפון", "כתובת", "מייל"]
    repaired = c.repair(result["id"])
    assert len(repaired["hidden"]) == 2 and len(repaired["covered"]) == 3 and repaired["guesses"] == []
    assert [n["name"] for n in repaired["needed"]] == ["מספר הזמנה", "תאריך", "סטטוס הזמנה"]
