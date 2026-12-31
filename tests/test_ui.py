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

import pytest
from PIL import Image

from sharesafe.contracts import AttackerView, boxes_overlap
from sharesafe.evaluation import end_to_end
from sharesafe.labels import parse_label_file
from sharesafe.masking.baseline import BaselineResult
from sharesafe.ui.checker import Checker, UploadError
from sharesafe.ui.server import make_server
from tests.test_end_to_end import canonical, field, rendered_demo  # noqa: F401 (rendered_demo is a fixture)


def png(size=(1080, 1400), **save) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, "PNG", **save)
    return out.getvalue()


def checker(tmp_path, data=None, view=None) -> Checker:
    """A checker that "reads" the canonical order (or data, or view) in every image, instead of OCR."""
    view = view or end_to_end.label_view(parse_label_file(data or canonical()))

    def mask(image_path, out_path, scenario):
        Image.open(image_path).save(out_path)
        return BaselineResult(view=view, masks=[])

    def read(image_path, masks):
        """What is left to read under the masks, with new ids as every OCR run gives."""
        texts = [t for t in view.texts if not any(boxes_overlap(t.bbox, m.bbox) for m in masks)]
        return AttackerView("read", tuple(replace(t, id=f"r{i}") for i, t in enumerate(texts, 1)), tuple(masks))

    return Checker(tmp_path, mask=mask, read=read)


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
    assert how["full_name"] == {"first_name": "דנה", "latin": "cohen", "surname": "כהן"}


def test_the_repair_hides_the_clues_and_a_new_attack_finds_nothing(tmp_path):
    c = checker(tmp_path)
    upload_id, _ = attacked(c)
    result = c.repair(upload_id)
    assert [h["text"] for h in result["hidden"]] == ["12345678", "@dana.cohen84"]
    assert all(h["why"].startswith("הוסתר כי") for h in result["hidden"])
    assert result["guesses"] == []
    assert [n["name"] for n in result["needed"]] == ["מספר הזמנה", "תאריך", "סטטוס הזמנה"]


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


def test_a_repair_that_does_not_fit_the_image_is_explained(tmp_path):
    # In a layout we do not know, the uniform mask can have no room, or would cover other text.
    view = end_to_end.label_view(parse_label_file(canonical()))
    clue = next(t for t in view.texts if t.text == "12345678")
    x, y, w, h = clue.bbox
    crowded = replace(view, texts=(*view.texts, replace(clue, id="t99", text="סניף", bbox=(x - w, y, w - 9, h))))
    c = checker(tmp_path, view=crowded)
    upload_id, _ = attacked(c)
    with pytest.raises(UploadError, match="מבנה"):
        c.repair(upload_id)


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
