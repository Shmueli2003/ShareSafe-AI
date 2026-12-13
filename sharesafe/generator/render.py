"""Render an HTML template to a PNG with Playwright and read every field's box from the DOM (task #2).

device_scale_factor is 1, so a DOM pixel is an image pixel and the boxes can
be written to the label file as they are.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING

from sharesafe.contracts import BBox

if TYPE_CHECKING:  # Playwright is imported only when rendering (the generator extra)
    from playwright.sync_api import Browser

TEMPLATES = Path(__file__).parent / "templates"
VIEWPORT_WIDTH = 808  # body width 760 + 2 * 24 padding

# Runs in the page: the box and text of every value span and every label span.
_READ_BOXES_JS = """
() => {
  const box = el => { const r = el.getBoundingClientRect();
                      return [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY]; };
  const fields = [...document.querySelectorAll('[data-field]')].map(el => (
      {type: el.dataset.field, text: el.textContent, box: box(el)}));
  const labels = [...document.querySelectorAll('[data-label-for]')].map(el => (
      {type: el.dataset.labelFor, text: el.textContent, box: box(el)}));
  return {fields, labels};
}
"""


@dataclass(frozen=True)
class RenderedField:
    type: str
    text: str                # the value as drawn
    bbox: BBox
    label_text: str | None   # None when the field has no label (greeting, username)
    label_bbox: BBox | None


def fill_template(name: str, values: dict[str, str]) -> str:
    """The template's HTML with every ${placeholder} replaced by an HTML-escaped value."""
    text = (TEMPLATES / f"{name}.html").read_text(encoding="utf-8")
    return Template(text).substitute({k: html.escape(v) for k, v in values.items()})


def to_bbox(left: float, top: float, right: float, bottom: float) -> BBox:
    """Whole-pixel [x, y, w, h] that contains the DOM box (rounded outward)."""
    x, y = math.floor(left), math.floor(top)
    return (x, y, math.ceil(right) - x, math.ceil(bottom) - y)


def render_page(browser: Browser, page_html: str, png_path: Path) -> list[RenderedField]:
    """Screenshot the whole page to png_path; return the fields in page order."""
    page = browser.new_page(viewport={"width": VIEWPORT_WIDTH, "height": 600}, device_scale_factor=1)
    try:
        page.set_content(page_html, wait_until="load")
        found = page.evaluate(_READ_BOXES_JS)
        page.screenshot(path=str(png_path), full_page=True)
    finally:
        page.close()

    labels = {lab["type"]: lab for lab in found["labels"]}
    fields = []
    for f in found["fields"]:
        lab = labels.get(f["type"])
        fields.append(RenderedField(
            type=f["type"],
            text=f["text"],
            bbox=to_bbox(*f["box"]),
            label_text=lab["text"] if lab else None,
            label_bbox=to_bbox(*lab["box"]) if lab else None,
        ))
    return fields


class Renderer:
    """One Chromium for many pages: `with Renderer() as r: r.render(...)`."""

    def __enter__(self) -> "Renderer":
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch()
        except Exception:
            # __exit__ is not called when __enter__ fails, so stop Playwright here;
            # otherwise the next Renderer fails with "Sync API inside the asyncio loop".
            self._pw.stop()
            raise
        return self

    def render(self, page_html: str, png_path: Path) -> list[RenderedField]:
        return render_page(self._browser, page_html, png_path)

    def __exit__(self, *exc) -> None:
        self._browser.close()
        self._pw.stop()
