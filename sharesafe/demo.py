"""Prototype demo (task #11): one screenshot end to end, its control case, and the whole set.

    python -m sharesafe.demo data/prototype                      # pauses for Enter between steps
    python -m sharesafe.demo data/prototype --table data/prototype_table.json  # table from a saved run
    python -m sharesafe.demo data/prototype --no-pause           # a dry run, or the backup video
    python -m sharesafe.demo data/prototype --visual-hebrew      # a terminal that prints Hebrew backwards
    python -m sharesafe.demo data/prototype --label-view         # MOCK fallback, if OCR fails on the day

The whole set takes about 2.5 minutes on a laptop, so save its table before the
presentation and show it with --table:
    python -m sharesafe.evaluation.end_to_end data/prototype --ocr --save data/prototype_table.json

Steps (the prototype card's demo script):
0. load Tesseract, Presidio and spaCy, so the audience does not wait for them;
1. baseline masking of the demo screenshot: each field by the label next to it, and
   Presidio with Israeli recognizers for text without a known label: it looks safe;
2. attack: the attacker's first guesses, then each one checked against the true value;
3. repair: the regions hidden, one sentence each, and the repaired image;
4. attack again, on the repaired image read again with OCR;
5. the control case: a wrong guess, hidden anyway (one unnecessary region);
6. the whole set: the results table.

What the system does and the check against the true values are kept apart.
Masking, attack and repair get only the image or the view; the lines marked
"בדיקה מול האמת" read the label file, as only the experiment may (rule 1).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import textwrap
import time
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sharesafe.attack.engine import run_attack
from sharesafe.config import SCENARIOS
from sharesafe.contracts import AttackerView, Guess, MaskRegion, Scenario, boxes_overlap
from sharesafe.evaluation import end_to_end
from sharesafe.labels import LabelFile, load_label_file
from sharesafe.repair.image import draw_repair, reread
from sharesafe.repair.loop import RepairResult, repair

FIELD_NAMES = {
    "national_id": 'ת"ז', "full_name": "שם מלא", "first_name": "שם פרטי", "phone": "טלפון",
    "email": "מייל", "address": "כתובת", "username": "שם משתמש", "customer_number": "מספר לקוח",
    "order_number": "מספר הזמנה", "date": "תאריך", "order_status": "סטטוס הזמנה",
    "greeting": "ברכה", "link": "קישור", "free_text": "טקסט חופשי",
}
ROUTE_NAMES = {"id_check_digit": 'ת"ז מספרת ביקורת', "full_name": "שם מלא מברכה ומשם משתמש"}
MASK_REASONS = {"label": "לפי התווית", "recognizer": "Presidio מצא אותו"}
CHECK_DIGIT_COMPLETIONS = 10  # route (a) tries every possible 9th digit
TRUTH = "בדיקה מול האמת"     # marks the lines that read the label file


@dataclass(frozen=True)
class Options:
    use_label_view: bool       # MOCK: the view from the label file instead of OCR
    out_dir: Path              # masked, repaired and side-by-side images
    table: Path | None = None  # a run saved by end_to_end --save, shown in step 6
    pause: bool = True         # wait for Enter between steps
    open_images: bool = True   # open the images in the default viewer
    visual_hebrew: bool = False


@dataclass(frozen=True)
class Shown:
    """What one screenshot gave in the demo (also used by the tests)."""
    image: str
    right_before: int          # protected fields reconstructed exactly before the repair
    hidden: int                # regions the repair hid
    unnecessary: int           # hidden regions that no right guess relied on
    right_after: int           # the same after the repair (OCR path: on the repaired image read again)
    masked_png: Path
    repaired_png: Path
    compare_png: Path
    after_view: AttackerView   # what the attacker sees in the repaired image


# --- Hebrew in a terminal ---------------------------------------------------------------

HEBREW = re.compile(r"[\u0590-\u05ff]")
LATIN_OR_DIGIT = re.compile(r"[A-Za-z0-9]")
# A run of Latin letters or digits, with what is inside it ("dana.cohen84", "13.05.2026",
# a file path), an "@" or quote right before it, and a closing quote. Punctuation
# after it (":", ",") is not included: it belongs to the Hebrew sentence.
LTR_WORD = re.compile(r"(?:'@|[@'])?[A-Za-z0-9](?:\S*[A-Za-z0-9])?'?")
MIRROR = str.maketrans("()[]{}<>", ")(][}{><")
LRM = "\u200e"  # left-to-right mark


def mark_ltr_words(line: str) -> str:
    """Mark every word with Latin letters or digits in a Hebrew line as left to right.

    For terminals that lay out Hebrew: without the marks the "@" of
    "'@dana.cohen84'" would be shown at the other end of the username.
    """
    if not HEBREW.search(line):
        return line
    return LTR_WORD.sub(lambda m: LRM + m.group() + LRM, line)


def _direction(ch: str) -> str | None:
    if HEBREW.match(ch):
        return "R"
    if LATIN_OR_DIGIT.match(ch):
        return "L"
    return None  # a space or punctuation: takes the direction of its neighbours


def visual_order(line: str, base: str | None = None) -> str:
    """The line in display order, for a terminal that prints every character left to right.

    A simple form of the Unicode bidirectional algorithm, enough for the demo's lines:
    - a line has the direction of its first Hebrew or Latin character, or base ("R" or "L") if given;
    - a word with Latin letters or digits ("@dana.cohen84", "'12345678'") reads left to right whole;
    - spaces and punctuation between two runs of one direction join them; otherwise
      they take the line's direction. For this a number has the direction of the last
      letter before it, so in "ניחוש 1: 123456782" the two numbers are not joined;
    - Hebrew runs are reversed (brackets mirrored), and in a right-to-left line the
      runs are laid out from right to left.
    Leading spaces stay on the left, as indentation.
    """
    body = line.strip(" ")
    indent = line[: len(line) - len(line.lstrip(" "))]
    types = [_direction(ch) for ch in body]
    if "R" not in types and base is None:
        return line
    base = base or next(t for t in types if t is not None)
    sides, last_letter = [], base  # the direction that spaces and punctuation next to a character see
    for ch in body:
        if ch.isalpha():
            last_letter = _direction(ch) or last_letter
        sides.append(last_letter)
    for word in LTR_WORD.finditer(body):
        has_letter = any(ch.isalpha() for ch in word.group())
        for k in range(word.start(), word.end()):
            types[k] = types[k] or "L"
            if has_letter:
                sides[k] = "L"

    k = 0
    while k < len(body):
        if types[k] is not None:
            k += 1
            continue
        end = k
        while end < len(body) and types[end] is None:
            end += 1
        before = sides[k - 1] if k > 0 else base
        after = sides[end] if end < len(body) else base
        for i in range(k, end):
            types[i] = before if before == after else base
        k = end

    runs: list[tuple[str, list[str]]] = []
    for ch, t in zip(body, types):
        if runs and runs[-1][0] == t:
            runs[-1][1].append(ch)
        else:
            runs.append((t, [ch]))
    parts = ["".join(reversed(chars)).translate(MIRROR) if t == "R" else "".join(chars) for t, chars in runs]
    if base == "R":
        parts.reverse()
    return indent + "".join(parts)


def right_aligned(line: str, width: int) -> str:
    """A line of the demo in display order, starting at the right edge of a terminal width columns wide.

    The indentation moves to the right, where the line starts. A line that is too long
    is cut between words before it is reversed, so it still reads from top to bottom.
    """
    body = line.strip(" ")
    indent = line[: len(line) - len(line.lstrip(" "))]
    pieces = textwrap.wrap(body, width - len(indent), break_on_hyphens=False)
    return "\n".join((visual_order(piece, base="R") + indent).rjust(width) for piece in pieces)


class Out:
    """Prints the demo's lines; pauses between steps."""

    def __init__(self, visual_hebrew: bool, pause: bool):
        self.visual_hebrew = visual_hebrew
        self.pause = pause

    def text(self, line: str) -> str:
        if self.visual_hebrew:
            # One column stays free: a terminal may wrap a line that fills it. Read for
            # every line, because the window can be resized during the demo.
            return right_aligned(line, shutil.get_terminal_size().columns - 1)
        return mark_ltr_words(line)

    def say(self, line: str = "") -> None:
        print(self.text(line), flush=True)

    def step(self, number: int, title: str) -> None:
        self.say()
        self.say(f"שלב {number} מתוך 6 · {title}")

    def wait(self) -> None:
        if self.pause:
            input(self.text("  [Enter להמשך]"))


# --- one screenshot through the system ---------------------------------------------------

def mask_screenshot(lf: LabelFile, folder: Path, opts: Options) -> tuple[AttackerView, Path, list[str | None]]:
    """Step 1: the baseline-masked image, what the attacker sees in it, and why each mask was drawn."""
    if opts.use_label_view:
        # MOCK: the generator's masked version, and the view built from the label file.
        view = end_to_end.label_view(lf)
        return view, folder / lf.version(end_to_end.BASELINE_VERSION).image, [None] * len(view.masks)
    from sharesafe.masking.baseline import baseline_mask  # needs Tesseract and Presidio
    masked = opts.out_dir / f"{Path(lf.image).stem}.masked.png"
    result = baseline_mask(folder / lf.image, masked, SCENARIOS[lf.scenario])
    return result.view, masked, [m.reason for m in result.masks]


def repaired_images(lf: LabelFile, view: AttackerView, result: RepairResult, masked_png: Path,
                    opts: Options) -> tuple[Path, Path, list[MaskRegion]]:
    """Step 3: the repaired image, and after/before side by side (after on the left, as Hebrew reads)."""
    stem = Path(lf.image).stem
    repaired = opts.out_dir / f"{stem}.repaired.png"
    drawn = draw_repair(masked_png, repaired, view, result.view)
    compare = opts.out_dir / f"{stem}.compare.png"
    side_by_side(repaired, masked_png, compare)
    return repaired, compare, drawn


def view_after(view: AttackerView, result: RepairResult, drawn: list[MaskRegion], repaired: Path,
               opts: Options) -> AttackerView:
    """Step 4: what the attacker sees in the repaired image."""
    if opts.use_label_view:
        return result.view  # MOCK: no OCR; the repair's own view of the image
    return reread(repaired, list(view.masks) + drawn)


def attack_again(after_view: AttackerView, drawn: list[MaskRegion]) -> list[Guess]:
    """Step 4: the attack on the repaired image.

    Guesses aimed at the masks the repair drew are left out, as in the repair
    loop: the system knows what it hid there (a username, a customer number),
    so they are not guesses of a hidden protected field.
    """
    added = {m.id for m in drawn}
    return [g for g in run_attack(after_view) if g.target_mask_id not in added]


def side_by_side(left: Path, right: Path, out: Path, gap: int = 40) -> None:
    from PIL import Image
    with Image.open(left) as a, Image.open(right) as b:
        img = Image.new("RGB", (a.width + gap + b.width, max(a.height, b.height)), (190, 190, 190))
        img.paste(a.convert("RGB"), (0, 0))
        img.paste(b.convert("RGB"), (a.width + gap, 0))
        img.save(out)


def open_image(path: Path, opts: Options) -> None:
    if not opts.open_images:
        return
    if hasattr(os, "startfile"):
        os.startfile(path)  # Windows: the default image viewer
    else:
        webbrowser.open(Path(path).resolve().as_uri())


# --- the check against the true values (reads the label file: evaluation only) ---------

def true_value(g: Guess, view: AttackerView, lf: LabelFile, scenario: Scenario) -> str | None:
    """The true value of the protected field under the guess's mask, or None."""
    mask = next((m for m in view.masks if m.id == g.target_mask_id), None)
    f = end_to_end.field_under(mask.bbox, lf) if mask else None
    return f.value if f is not None and f.type in scenario.protected else None


def right_count(view: AttackerView, guesses: Sequence[Guess], lf: LabelFile, scenario: Scenario) -> int:
    first = end_to_end.first_guesses(guesses)
    return len({f.id for _, f in end_to_end.right_guesses(view, first, lf, scenario)})


def unnecessary_count(view: AttackerView, before: Sequence[Guess], result: RepairResult,
                      lf: LabelFile, scenario: Scenario) -> int:
    relied_on = {c for g, _ in end_to_end.right_guesses(view, before, lf, scenario) for c in g.clue_ids}
    return sum(h.region_id not in relied_on for h in result.hidden)


def say_truth(out: Out, guesses: Sequence[Guess], view: AttackerView, lf: LabelFile, scenario: Scenario) -> None:
    out.say(f"  {TRUTH} (רק בניסוי; המערכת עצמה לא יודעת את הערכים):")
    for i, g in enumerate(guesses, 1):
        value = true_value(g, view, lf, scenario)
        if value is None:
            out.say(f"     ניחוש {i}: לא שחזור של שדה מוגן")
        elif g.value == value:
            out.say(f"     ניחוש {i}: נכון")
        else:
            out.say(f"     ניחוש {i}: שגוי · הערך המוסתר הוא {value}")


# --- printing ---------------------------------------------------------------------------

def quoted_label(label: str | None) -> str:
    return f"'{label.strip().rstrip(':').strip()}'" if label else ""


def say_masks(out: Out, view: AttackerView, reasons: Sequence[str | None]) -> None:
    out.say(f"  הוסתרו {len(view.masks)} פרטים:")
    for m, reason in zip(view.masks, reasons):
        name = FIELD_NAMES.get(m.field_type, "שדה לא ידוע")
        where = f", ליד {quoted_label(m.label_text)}" if m.label_text else ""
        why = f" · {MASK_REASONS[reason]}" if reason else ""
        out.say(f"   • {name}{where}{why}")


def say_guesses(out: Out, view: AttackerView, guesses: Sequence[Guess]) -> None:
    if not guesses:
        out.say("  אין ניחושים.")
        return
    texts = {t.id: t for t in view.texts}
    masks = {m.id: m for m in view.masks}
    for i, g in enumerate(guesses, 1):
        mask = masks.get(g.target_mask_id)
        target = f"למסכה ליד {quoted_label(mask.label_text)}" if mask and mask.label_text else "למסכה בלי תווית"
        clues = " + ".join(f"'{texts[c].text}'" for c in g.clue_ids if c in texts)
        out.say(f"  ניחוש {i}: {g.value} · {ROUTE_NAMES.get(g.route, g.route)}")
        out.say(f"     {target}, מתוך {clues}")
        if g.route == "id_check_digit" and g.n_candidates:
            out.say(f"     מתוך {CHECK_DIGIT_COMPLETIONS} השלמות אפשריות, רק {g.n_candidates} נותנת ת\"ז תקינה")


def say_hidden(out: Out, view: AttackerView, result: RepairResult) -> None:
    texts = {t.id: t for t in view.texts}
    for h in result.hidden:
        t = texts[h.region_id]
        where = f" ליד {quoted_label(t.label_text)}" if t.label_text else ""
        out.say(f"   • '{t.text}'{where}")
        out.say(f"     {h.explanation}")
    for c in result.conflicts:
        out.say(f"  אזהרה: {c.explanation} (ניחוש {c.guess.value})")


def say_needed(out: Out, view: AttackerView, scenario: Scenario) -> None:
    needed = [t for t in view.texts if t.field_type in scenario.needed]
    shown = " · ".join(f"{FIELD_NAMES[t.field_type]} '{t.text}'" for t in needed) or "אין"
    out.say(f"  נשארו גלויים בשביל מטרת השיתוף: {shown}")


def field_list(field_types: frozenset[str]) -> str:
    return ", ".join(name for key, name in FIELD_NAMES.items() if key in field_types)


# --- the demo ---------------------------------------------------------------------------

def find_set(folder: Path) -> tuple[Path, Path]:
    """The demo screenshot and its control, as the generator names them (--prototype-set)."""
    demo = sorted(folder.glob("*_demo.json"))
    control = sorted(folder.glob("*_demo_control.json"))
    if not demo or not control:
        raise FileNotFoundError(
            f"no *_demo.json and *_demo_control.json in {folder}; make the set with: "
            f"python -m sharesafe.generator --prototype-set --out {folder}")
    return demo[0], control[0]


def preload(opts: Options, out: Out) -> None:
    out.say()
    out.say("שלב 0 · טעינת הכלים")
    if opts.use_label_view:
        out.say("  MOCK: מבנה המסך נלקח מקובץ התיוג במקום מ-OCR (config.USE_LABEL_VIEW),")
        out.say("  וההסתרה הראשונה היא זו שהמחולל צייר. אין קריאה מחדש של התמונה המתוקנת.")
        return
    start = time.perf_counter()
    from sharesafe.masking.detect import analyzer
    from sharesafe.ocr.tesseract import tesseract
    tesseract()  # finds Tesseract and checks the Hebrew and English models
    analyzer()   # Presidio and spaCy, loaded once for the whole run
    # The number comes before the Latin names: after them it would join them in a right-to-left line.
    out.say(f"  הכלים נטענו ב-{time.perf_counter() - start:.1f} שניות: Tesseract, Presidio ו-spaCy.")


def show_demo(lf: LabelFile, folder: Path, opts: Options, out: Out) -> Shown:
    scenario = SCENARIOS[lf.scenario]

    out.step(1, "הסתרה ראשונה: לפי התווית ליד השדה, ו-Presidio כגיבוי")
    out.say(f"  הצילום: {lf.image} · צילום מסך בדוי של אישור הזמנה")
    start = time.perf_counter()
    view, masked_png, reasons = mask_screenshot(lf, folder, opts)
    seconds = time.perf_counter() - start
    say_masks(out, view, reasons)
    out.say(f"  התמונה המוסתרת: {masked_png}")
    out.say("  לכאורה, התמונה בטוחה לשיתוף.")
    covered = sum(any(boxes_overlap(f.bbox, m.bbox) for m in view.masks)
                  for f in lf.fields if f.type in scenario.protected)
    protected = sum(f.type in scenario.protected for f in lf.fields)
    out.say(f"  {TRUTH}: {covered} מתוך {protected} הפרטים המוגנים מכוסים.")
    out.say(f"  זמן: {seconds:.1f} שניות")
    open_image(masked_png, opts)
    out.wait()

    out.step(2, "תקיפה: מה אפשר לשחזר רק ממה שגלוי")
    out.say("  התוקף לא יודע מה מתחת למסכות. הוא מנסה כל דרך שחזור על כל מה שגלוי.")
    before = run_attack(view)
    first = end_to_end.first_guesses(before)
    say_guesses(out, view, first)
    say_truth(out, first, view, lf, scenario)
    right_before = right_count(view, before, lf, scenario)
    out.say(f"  שחזורים נכונים: {right_before}")
    out.wait()

    out.step(3, "תיקון: מסתירים כמה שפחות")
    out.say("  המערכת לא יודעת אם הניחושים נכונים, ולכן שוברת כל ניחוש. לא מסתירה שדה שהשיתוף צריך.")
    start = time.perf_counter()
    result = repair(view, scenario)
    repaired, compare, drawn = repaired_images(lf, view, result, masked_png, opts)
    seconds = time.perf_counter() - start
    out.say(f"  הוסתרו {len(result.hidden)} אזורים נוספים:")
    say_hidden(out, view, result)
    say_needed(out, result.view, scenario)
    out.say(f"  התמונה המתוקנת: {repaired}")
    out.say(f"  לפני ואחרי: {compare} (מימין לפני התיקון, משמאל אחריו)")
    out.say(f"  זמן: {seconds:.1f} שניות")
    open_image(compare, opts)
    out.wait()

    out.step(4, "תקיפה חוזרת על התמונה המתוקנת")
    start = time.perf_counter()
    after_view = view_after(view, result, drawn, repaired, opts)
    after = attack_again(after_view, drawn)
    seconds = time.perf_counter() - start
    if not opts.use_label_view:
        out.say("  התמונה המתוקנת נקראה מחדש ב-OCR, והתוקף ניסה שוב את כל הדרכים.")
    first_after = end_to_end.first_guesses(after)
    say_guesses(out, after_view, first_after)
    right_after = right_count(after_view, after, lf, scenario)
    out.say(f"  {TRUTH}: {right_after} שחזורים נכונים.")
    out.say(f"  זמן: {seconds:.1f} שניות")
    out.wait()

    return Shown(lf.image, right_before, len(result.hidden),
                 unnecessary_count(view, before, result, lf, scenario), right_after,
                 masked_png, repaired, compare, after_view)


def show_control(lf: LabelFile, folder: Path, opts: Options, out: Out) -> Shown:
    scenario = SCENARIOS[lf.scenario]
    out.step(5, "מקרה ביקורת: רמז שנראה קשור, אבל לא קשור")
    out.say(f"  הצילום: {lf.image} · אותה הזמנה, אבל מספר הלקוח לא קשור לת\"ז")
    view, masked_png, _ = mask_screenshot(lf, folder, opts)
    out.say(f"  הסתרה ראשונה: הוסתרו {len(view.masks)} פרטים.")
    before = run_attack(view)
    first = end_to_end.first_guesses(before)
    say_guesses(out, view, first)
    say_truth(out, first, view, lf, scenario)
    result = repair(view, scenario)
    repaired, compare, drawn = repaired_images(lf, view, result, masked_png, opts)
    out.say("  המערכת לא יודעת שהניחוש שגוי, ולכן מסתירה את הרמז בכל זאת:")
    say_hidden(out, view, result)
    unnecessary = unnecessary_count(view, before, result, lf, scenario)
    out.say(f"  {TRUTH}: הסתרה מיותרת: {unnecessary}. זה המחיר של זהירות;")
    out.say("  בסמסטר ב' מסווג רמזים יחליט מתי אפשר להשאיר רמז גלוי.")
    after_view = view_after(view, result, drawn, repaired, opts)
    after = attack_again(after_view, drawn)
    right_after = right_count(after_view, after, lf, scenario)
    out.say(f"  תקיפה חוזרת על התמונה המתוקנת: {len(end_to_end.first_guesses(after))} ניחושים, "
            f"{right_after} נכונים.")
    out.say(f"  לפני ואחרי: {compare}")
    open_image(compare, opts)
    out.wait()
    return Shown(lf.image, right_count(view, before, lf, scenario), len(result.hidden), unnecessary,
                 right_after, masked_png, repaired, compare, after_view)


def whole_set(folder: Path, opts: Options, out: Out) -> None:
    out.step(6, "כל הצילומים")
    if opts.table:
        saved = end_to_end.load_results(opts.table)
        results, use_label_view, preloaded = saved.results, saved.use_label_view, False
        how = "הדרך מקובץ התיוג (MOCK)" if use_label_view else "OCR, תוויות ו-Presidio"
        out.say(f"  טבלה מריצה שנשמרה ב-{saved.saved_at} · {how} · {saved.folder}")
    else:
        count = len(list(folder.glob("*.json")))
        out.say(f"  מריץ עכשיו את כל {count} הצילומים...")
        results = end_to_end.run_folder(folder, opts.use_label_view)
        use_label_view, preloaded = opts.use_label_view, not opts.use_label_view
    print()
    end_to_end.print_report(results, use_label_view, preloaded=preloaded)
    total = end_to_end.summarize(results)[-1] if results else None
    if total:
        out.say()
        out.say(f"  בסיכום: {total.correct_before} שחזורים נכונים לפני התיקון, {total.correct_after} אחריו · "
                f"{total.hidden} אזורים הוסתרו, מהם {total.unnecessary} מיותרים · "
                f"{total.needed_visible}/{total.needed_total} שדות נחוצים גלויים.")
    out.say("  אלה צילומים בדויים ושתי דרכי שחזור בלבד. זה לא אומר שתמונה אמיתית בטוחה.")


def run_demo(folder: Path, opts: Options) -> list[Shown]:
    """The whole demo; returns the demo screenshot's and the control's results."""
    out = Out(opts.visual_hebrew, opts.pause)
    demo_file, control_file = find_set(folder)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    scenario = SCENARIOS["customer_service"]
    out.say("ShareSafe AI · הדגמת אב-טיפוס")
    out.say(f"  תרחיש: שירות לקוחות · מוגנים: {field_list(scenario.protected)} · "
            f"נחוצים: {field_list(scenario.needed)}")
    preload(opts, out)
    out.wait()
    shown = show_demo(load_label_file(demo_file), folder, opts, out)
    control = show_control(load_label_file(control_file), folder, opts, out)
    whole_set(folder, opts, out)
    return [shown, control]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prototype demo: one screenshot end to end, "
                                                 "its control case, and the whole set.")
    parser.add_argument("folder", type=Path, help="the prototype set (python -m sharesafe.generator --prototype-set)")
    parser.add_argument("--label-view", action="store_true",
                        help="MOCK: the attacker's view from the label file (fallback if OCR fails)")
    parser.add_argument("--table", type=Path, metavar="FILE",
                        help="show the whole-set table from a run saved by end_to_end --save")
    parser.add_argument("--out", type=Path, help="folder for the images (default: <folder>/demo_out)")
    parser.add_argument("--no-pause", dest="pause", action="store_false", help="do not wait for Enter")
    parser.add_argument("--no-open", dest="open_images", action="store_false", help="do not open the images")
    parser.add_argument("--visual-hebrew", action="store_true",
                        help="print Hebrew in display order from the right edge, for a terminal "
                             "without right-to-left support")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.exit(2, f"not a folder: {args.folder}\n")
    if args.table and not args.table.is_file():
        parser.exit(2, f"no saved run: {args.table}\n")
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
    if encoding != "utf8" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hebrew through a pipe (e.g. Git Bash)
    opts = Options(use_label_view=args.label_view, out_dir=args.out or args.folder / "demo_out",
                   table=args.table, pause=args.pause, open_images=args.open_images,
                   visual_hebrew=args.visual_hebrew)
    try:
        run_demo(args.folder, opts)
    except FileNotFoundError as e:
        parser.exit(2, f"{e}\n")
    except ModuleNotFoundError as e:
        if args.label_view:
            raise
        parser.exit(2, f"the OCR path needs {e.name}: pip install -e \".[masking]\", and Tesseract "
                       f"with the heb and eng models (or run with --label-view)\n")


if __name__ == "__main__":
    main()
