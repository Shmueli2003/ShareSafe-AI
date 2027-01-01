"""One uploaded screenshot through the engine, as plain data for the page.

scan():   save a clean copy (no metadata). If someone already hid details in it, find their
          boxes and keep the image as it is; otherwise hide the details ourselves (baseline masking).
attack(): read the masked image with OCR, as someone who received it would, and attack it.
          In an image someone else hid, also list the details they left visible, and the
          clues that would give those details away once they are hidden.
repair(): hide the clues and the forgotten details, draw them on the image, and attack it the same way.

The window shows what the system itself knows: guesses, never whether they are
right. It has no label file and no true values (rule 1), so any order screenshot
can be dropped on it, not only ones we generated.
"""

from __future__ import annotations

import io
import secrets
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from sharesafe.attack.engine import run_attack
from sharesafe.attack.routes.full_name import first_name_from_greeting, most_common_spelling, name_tokens
from sharesafe.attack.routes.id_check_digit import is_valid_israeli_id
from sharesafe.config import SCENARIOS
from sharesafe.contracts import AttackerView, Guess, MaskRegion, TextRegion
from sharesafe.masking.baseline import decide
from sharesafe.masking.find_masks import name_masks
from sharesafe.repair.hide import hide
from sharesafe.repair.image import draw_repair, reread
from sharesafe.repair.loop import repair

NAMES = {
    "national_id": "תעודת זהות", "full_name": "שם מלא", "first_name": "שם פרטי", "phone": "טלפון",
    "email": "מייל", "address": "כתובת", "username": "שם משתמש", "customer_number": "מספר לקוח",
    "order_number": "מספר הזמנה", "date": "תאריך", "order_status": "סטטוס הזמנה",
    "greeting": "ברכה", "link": "קישור", "free_text": "טקסט חופשי",
}
EDGE = 3  # pixels around a box that may still be dark
MAX_PIXELS = 25_000_000  # a very large picture would only make the demo wait


class UploadError(ValueError):
    """A file the window cannot check; the message is shown to the user."""


@dataclass
class Upload:
    folder: Path
    masks: tuple[MaskRegion, ...]     # drawn by the baseline masking, or found in the image
    found: bool                       # True: someone else drew the masks
    view: AttackerView | None = None  # what the attacker reads in the masked image
    visible: tuple[tuple[TextRegion, str, bool], ...] = ()  # (text, field type, found by the name model): details left visible
    attacked: bool = False


def _baseline_mask(image_path: Path, out_path: Path, scenario):
    from sharesafe.masking.baseline import baseline_mask  # needs Tesseract and Presidio
    return baseline_mask(image_path, out_path, scenario)


def _find_masks(image_path: Path) -> tuple[MaskRegion, ...]:
    from PIL import Image
    from sharesafe.masking.find_masks import find_masks  # needs numpy
    with Image.open(image_path) as img:
        return find_masks(img)


def read_masked(image_path: Path, masks: list[MaskRegion]) -> AttackerView:
    """What someone who received the masked image reads in it.

    OCR misreads the lines next to a black box, so every box is first painted in the
    colour beside it, on a copy that is only read, with EDGE pixels around it: the blurred
    side of a box is read as "|". Nothing under a mask is brought back.
    """
    from PIL import Image, ImageDraw
    copy = image_path.with_suffix(".read.png")
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        for m in masks:
            x, y, w, h = m.bbox
            beside = x - EDGE - 2 if x >= EDGE + 2 else min(x + w + EDGE + 1, img.width - 1)  # no room on the left: from the right
            draw.rectangle([x - EDGE, y - EDGE, x + w - 1 + EDGE, y + h - 1 + EDGE],
                           fill=img.getpixel((beside, y + h // 2)))
        img.save(copy)
    return reread(copy, masks)


class Checker:
    """Keeps the images of this session in work_dir (the server deletes the folder when it stops)."""

    def __init__(self, work_dir: Path, scenario: str = "customer_service",
                 mask: Callable = _baseline_mask, read: Callable = read_masked,
                 find: Callable = _find_masks, detect: Callable | None = None):
        self.work_dir = Path(work_dir)
        self.scenario = SCENARIOS[scenario]  # MOCK: one fixed scenario (config.SCENARIOS)
        self._mask = mask
        self._read = read
        self._find = find
        self._detect = detect  # finds IDs, phones and emails in a text; None: Presidio with our recognizers
        self._uploads: dict[str, Upload] = {}

    def scan(self, data: bytes) -> dict:
        start = time.perf_counter()
        upload_id = secrets.token_hex(8)
        folder = self.work_dir / upload_id
        folder.mkdir(parents=True)
        width, height = save_clean_copy(data, folder / "original.png")
        found = self._find(folder / "original.png")
        if found:
            shutil.copyfile(folder / "original.png", folder / "masked.png")
            view = name_masks(self._read(folder / "masked.png", list(found)))
            self._uploads[upload_id] = Upload(folder, view.masks, found=True, view=first_reading(view))
            return {"id": upload_id, "width": width, "height": height, "found": True,
                    "masks": [{"name": NAMES.get(m.field_type, "פרט שהוסתר"), "bbox": m.bbox} for m in view.masks],
                    "texts": len(view.texts), "seconds": time.perf_counter() - start}
        result = self._mask(folder / "original.png", folder / "masked.png", self.scenario)
        self._uploads[upload_id] = Upload(folder, result.view.masks, found=False)
        # A detail found by its form (a phone in a chat) has no label; its type is known to the masking.
        types = [m.field_type for m in result.masks] or [m.field_type for m in result.view.masks]
        return {
            "id": upload_id, "width": width, "height": height, "found": False,
            "masks": [{"name": NAMES.get(t, "פרט אישי"), "bbox": m.bbox}
                      for m, t in zip(result.view.masks, types, strict=True)],
            "texts": len(result.view.texts),
            "seconds": time.perf_counter() - start,
        }

    def attack(self, upload_id: str) -> dict:
        start = time.perf_counter()
        upload = self._uploads[upload_id]
        if upload.view is None:
            upload.view = first_reading(self._read(upload.folder / "masked.png", list(upload.masks)))
        view = upload.view
        # A detail that is visible in its own row is not under a box nobody can name: no guess for it there.
        in_a_row = {t.field_type for t in view.texts} & self.scenario.protected
        named = {m.id for m in view.masks if m.field_type}
        guesses = leaks((g for g in run_attack(view)
                         if g.target_mask_id in named or g.target_type not in in_a_row), view)
        if upload.found:
            # A text that already serves a guess is a clue; the repair deals with it.
            clues = {c for g in guesses for c in g.clue_ids}
            upload.visible = tuple((t, kind, kind == "full_name" and by != "label") for t, kind, by in decide(view.texts, self.scenario, self._detect)
                                   if t.id not in clues)
        upload.attacked = True
        shown = {c for g in guesses for c in g.clue_ids}
        return {"guesses": [describe(g, view) for g in guesses],
                "clues_left": self._clues_left(upload, shown),
                "visible": [{"name": NAMES[kind], "text": t.text, "bbox": t.bbox, "model": by_model}
                            for t, kind, by_model in upload.visible],
                "texts": len(view.texts), "seconds": time.perf_counter() - start}

    def _clues_left(self, upload: Upload, shown: set[str]) -> list[dict]:
        """The clues the repair will hide that no guess shows yet.

        While a name is visible nobody has to guess it. Once it is hidden, a username can
        give it away. So the repair is tried here on the view alone, and nothing it is
        going to hide comes as a surprise.
        """
        after = hide(upload.view, [t.id for t, _, _ in upload.visible])
        guesses = run_attack(after)
        texts = {t.id: t for t in upload.view.texts}
        left = []
        for h in repair(after, self.scenario).hidden:
            if h.region_id not in shown:
                target = next((NAMES[g.target_type] for g in guesses if h.region_id in g.clue_ids), "פרט מוסתר")
                left.append({"text": texts[h.region_id].text, "bbox": texts[h.region_id].bbox, "target": target})
        return left

    def repair(self, upload_id: str) -> dict:
        start = time.perf_counter()
        upload = self._uploads[upload_id]
        if not upload.attacked:
            raise KeyError(upload_id)
        before = upload.view
        # The forgotten details first: hiding one can turn another text into a clue to it.
        result = repair(hide(before, [t.id for t, _, _ in upload.visible]), self.scenario)
        drawn = draw_repair(upload.folder / "masked.png", upload.folder / "repaired.png", before, result.view)
        after = self._read(upload.folder / "repaired.png", list(upload.masks) + drawn)
        # As in the repair loop: the system knows what is under the masks it added itself.
        added = {h.region_id for h in result.hidden}
        guesses = leaks((g for g in run_attack(after) if g.target_mask_id not in added), after)

        texts = {t.id: t for t in before.texts}
        boxes = {m.id: m.bbox for m in drawn}
        return {
            "hidden": [{"text": texts[h.region_id].text, "why": h.explanation, "bbox": boxes[h.region_id]}
                       for h in result.hidden],
            "covered": [{"name": NAMES[kind], "text": t.text, "bbox": boxes[t.id]} for t, kind, _ in upload.visible],
            "warnings": [c.explanation for c in result.conflicts],
            "guesses": [describe(g, after) for g in guesses],
            "needed": [{"name": NAMES[t.field_type], "text": t.text, "bbox": t.bbox}
                       for t in result.view.texts if t.field_type in self.scenario.needed],
            "seconds": time.perf_counter() - start,
        }

    def image_path(self, upload_id: str, version: str) -> Path:
        """The file of one version of an uploaded image; KeyError if there is no such image."""
        if version not in ("original", "masked", "repaired"):
            raise KeyError(version)
        path = self._uploads[upload_id].folder / f"{version}.png"
        if not path.is_file():
            raise KeyError(version)
        return path


def save_clean_copy(data: bytes, path: Path) -> tuple[int, int]:
    """Save an uploaded image as PNG without its metadata (EXIF, location); return its size."""
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise UploadError("התמונה גדולה מדי. נסו צילום מסך רגיל.")
            upright = ImageOps.exif_transpose(img).convert("RGB")
    except UploadError:
        raise
    except Exception as e:  # Pillow raises many types for a broken file
        raise UploadError("זה לא קובץ תמונה שאפשר לקרוא. נסו PNG או JPG.") from e
    # A new image from the pixels alone: nothing else from the file is carried over.
    clean = Image.new("RGB", upright.size)
    clean.paste(upright)
    clean.save(path, "PNG")
    return clean.size


def first_reading(view: AttackerView) -> AttackerView:
    """The same view with ids of its own: every OCR run names its texts r1, r2, ..., and the
    repaired image is read once more later."""
    return replace(view, texts=tuple(replace(t, id=f"first-{t.id}") for t in view.texts))


def leaks(guesses: Iterable[Guess], view: AttackerView) -> list[Guess]:
    """The attacker's best guess of each kind for each mask, each value once.

    A mask without a readable label is tried by every route, so one leak can come
    back for several masks. It is shown on the mask whose label fits, if there is one.
    """
    types = {m.id: m.field_type for m in view.masks}
    best: dict[tuple[str | None, str], Guess] = {}
    for g in guesses:  # the attack lists guesses best first
        best.setdefault((g.target_mask_id, g.target_type), g)
    shown: dict[tuple[str, str], Guess] = {}
    for g in best.values():
        key = (g.target_type, g.value)
        if key not in shown or (types[g.target_mask_id] == g.target_type != types[shown[key].target_mask_id]):
            shown[key] = g
    return list(shown.values())


def describe(guess: Guess, view: AttackerView) -> dict:
    """A guess as the page shows it: what it fills, and the visible clues it came from."""
    texts = {t.id: t for t in view.texts}
    mask = next(m for m in view.masks if m.id == guess.target_mask_id)
    return {
        "target": guess.target_type, "name": NAMES[guess.target_type], "value": guess.value, "mask": mask.bbox,
        "clues": [{"text": texts[c].text, "bbox": texts[c].bbox, "source": source(texts[c], guess.route)} for c in guess.clue_ids],
        "how": how(guess, [texts[c].text for c in guess.clue_ids]),
    }


def how(guess: Guess, clues: list[str]) -> dict:
    """The steps of a route on these clues, with the route's own functions (for the technical details)."""
    if guess.route == "id_check_digit":
        prefix = guess.value[:-1]
        digits = [str(d) for d in range(10)]
        return {"prefix": prefix, "tried": len(digits),
                "valid": [d for d in digits if is_valid_israeli_id(prefix + d)]}
    if guess.route != "full_name":
        return {}  # the hidden value is simply written in the clue
    first_name = next((name for t in clues if (name := first_name_from_greeting(t))), None)
    greeting = first_name is not None
    if not greeting:  # both parts came from the username
        first_name = guess.value.split()[0]
    # The same choice as the route: the last part of the username that is a known surname.
    latin, surname = next((w, s) for t in clues for w in reversed(name_tokens(t)) if (s := most_common_spelling(w)))
    return {"greeting": greeting, "first_name": first_name, "latin": latin, "surname": surname}


# What to call a clue that has no label, by the route that used it.
KINDS = {"id_check_digit": "מספר", "full_name": "שם משתמש", "phone_link": "קישור", "address": "שורה בהודעה"}


def source(text: TextRegion, route: str) -> str:
    """What to call a clue: the label next to it, or what kind of text it is."""
    label = (text.label_text or "").strip().rstrip(":").strip()
    if label:
        return label
    if route == "full_name" and first_name_from_greeting(text.text):
        return "ברכה"
    if route == "phone_link" and "/" not in text.text:
        return "מספר בהודעה"  # the number itself, not a link
    return KINDS[route]
