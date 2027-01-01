"""End-to-end run on a set of generated screenshots, and the results table (task #9).

For every labelled screenshot in a folder:
1. What the attacker sees in the baseline-masked image:
   - MOCK (config.USE_LABEL_VIEW, the prototype card's fallback for OCR errors):
     the label file's "baseline_opaque" version, through mock_view.build_view;
   - otherwise the real path: baseline masking of the original image
     (OCR; each field masked by its label, Presidio for text without one: masking/baseline.py).
2. Attack, repair (greedy hiding, then attack again until nothing is left to
   hide: repair/loop.py), and attack the repaired view once more.
3. Compare with the ground truth. A protected field is reconstructed when the
   attacker's first guess for the mask over it is exactly its true value
   (the agreed definition of a successful reconstruction); other guesses do not count.

The attack and the repair get only the view. The label file is read here, in
evaluation/, to score the result (rule 1).

    python -m sharesafe.evaluation.end_to_end data/prototype              # path from config
    python -m sharesafe.evaluation.end_to_end data/prototype --ocr        # real path
    python -m sharesafe.evaluation.end_to_end data/prototype --label-view # MOCK path
    python -m sharesafe.evaluation.end_to_end data/prototype --ocr --save data/prototype_table.json
                                       # also save the run (the demo can show its table);
                                       # not inside the folder: every *.json there is a label file

The numbers describe synthetic screenshots and the routes defined so far; they do not mean that an image is safe.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from sharesafe import config
from sharesafe.attack.engine import run_attack
from sharesafe.config import SCENARIOS
from sharesafe.contracts import ROUTE_ORDER, AttackerView, BBox, Guess, Scenario, boxes_overlap
from sharesafe.evaluation.mock_view import build_view
from sharesafe.labels import LabelField, LabelFile, load_label_file
from sharesafe.repair.loop import repair

BASELINE_VERSION = "baseline_opaque"


@dataclass(frozen=True)
class ImageResult:
    image: str
    screenshot_type: str
    correct_before: int       # protected fields whose first guess is exactly the true value
    correct_after: int        # the same, after the repair
    clue_targets_found: bool  # the target of every real clue still visible was reconstructed before the repair
    not_masked: int           # protected fields the baseline masking left visible
    hidden: int               # regions the repair hid
    unnecessary: int          # hidden regions that no right guess relied on
    needed_visible: int       # needed fields still visible after the repair
    needed_total: int
    conflicts: int            # guesses left possible on purpose, with a warning
    seconds: float            # building the view, attack and repair


@dataclass(frozen=True)
class Row:
    screenshot_type: str
    images: int
    correct_before: int
    correct_after: int
    hidden: int
    unnecessary: int
    not_masked: int
    needed_visible: int
    needed_total: int
    conflicts: int


# --- building the view ----------------------------------------------------------------

def label_view(lf: LabelFile) -> AttackerView:
    """MOCK: the view of the baseline-masked version, built from the label file."""
    return build_view(lf, BASELINE_VERSION)[0]


def ocr_view(folder: Path, out_dir: Path) -> Callable[[LabelFile], AttackerView]:
    """The real path: baseline masking of the original image; masked copies go to out_dir."""
    from sharesafe.masking.baseline import baseline_mask  # needs Tesseract and Presidio

    def make(lf: LabelFile) -> AttackerView:
        masked = out_dir / f"{Path(lf.image).stem}.ocr_masked.png"
        return baseline_mask(folder / lf.image, masked, SCENARIOS[lf.scenario]).view
    return make


# --- scoring one screenshot -----------------------------------------------------------

def screenshot_type(lf: LabelFile) -> str:
    """The table row of a screenshot: clean, control, or the routes of its real clues."""
    if lf.kind != "real_clue":
        return lf.kind
    routes = {c.route for c in lf.clues if c.is_real}
    return "clues: " + "+".join(r for r in ROUTE_ORDER if r in routes)


def field_under(bbox: BBox, lf: LabelFile) -> LabelField | None:
    """The field a mask covers: the one it overlaps most (None if it covers none)."""
    best, best_area = None, 0
    for f in lf.fields:
        area = _overlap_area(bbox, f.bbox)
        if area > best_area:
            best, best_area = f, area
    return best


def first_guesses(guesses: Sequence[Guess]) -> list[Guess]:
    """The attacker's first guess for each mask (the attack lists guesses best first)."""
    seen: set[str | None] = set()
    first = []
    for g in guesses:
        if g.target_mask_id not in seen:
            seen.add(g.target_mask_id)
            first.append(g)
    return first


def right_guesses(view: AttackerView, guesses: Sequence[Guess], lf: LabelFile,
                  scenario: Scenario) -> list[tuple[Guess, LabelField]]:
    """(guess, field) for every guess that is exactly the true value of the protected field under its mask."""
    masks = {m.id: m for m in view.masks}
    right = []
    for g in guesses:
        mask = masks.get(g.target_mask_id)
        f = field_under(mask.bbox, lf) if mask else None
        if f is not None and f.type in scenario.protected and g.value == f.value:
            right.append((g, f))
    return right


def evaluate(lf: LabelFile, make_view: Callable[[LabelFile], AttackerView]) -> ImageResult:
    scenario = SCENARIOS[lf.scenario]
    start = time.perf_counter()
    view = make_view(lf)
    before = run_attack(view)
    result = repair(view, scenario)
    after = run_attack(result.view)
    seconds = time.perf_counter() - start

    found_before = {f.id for _, f in right_guesses(view, first_guesses(before), lf, scenario)}
    found_after = {f.id for _, f in right_guesses(result.view, first_guesses(after), lf, scenario)}
    # A hidden region was necessary if a right guess (first or not) relied on it;
    # a region hidden only because of wrong guesses (a control case) was unnecessary.
    relied_on = {c for g, _ in right_guesses(view, before, lf, scenario) for c in g.clue_ids}
    masks_before = [m.bbox for m in view.masks]
    masks_after = [m.bbox for m in result.view.masks]
    # A clue the first masking already hid (a WhatsApp link is also a phone number,
    # so our recognizer finds it) cannot be used: its target is not expected.
    hidden_clues = {c.field_id for c in lf.clues if _covered(lf.field(c.field_id).bbox, masks_before)}
    broken = {(c.route, c.target_field) for c in lf.clues if c.field_id in hidden_clues}
    expected = {c.target_field for c in lf.clues if c.is_real and (c.route, c.target_field) not in broken}
    needed = [f for f in lf.fields if f.type in scenario.needed]

    return ImageResult(
        image=lf.image,
        screenshot_type=screenshot_type(lf),
        correct_before=len(found_before),
        correct_after=len(found_after),
        clue_targets_found=expected <= found_before,
        not_masked=sum(not _covered(f.bbox, masks_before) for f in lf.fields if f.type in scenario.protected),
        hidden=len(result.hidden),
        unnecessary=sum(h.region_id not in relied_on for h in result.hidden),
        needed_visible=sum(not _covered(f.bbox, masks_after) for f in needed),
        needed_total=len(needed),
        conflicts=len(result.conflicts),
        seconds=seconds,
    )


def _overlap_area(a: BBox, b: BBox) -> int:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def _covered(bbox: BBox, mask_boxes: list[BBox]) -> bool:
    return any(boxes_overlap(bbox, m) for m in mask_boxes)


# --- a folder and the table -----------------------------------------------------------

def run_folder(folder: Path, use_label_view: bool | None = None) -> list[ImageResult]:
    """Every labelled screenshot in folder (one JSON per image), in file-name order."""
    if use_label_view is None:
        use_label_view = config.USE_LABEL_VIEW
    paths = sorted(Path(folder).glob("*.json"))
    if use_label_view:
        return [evaluate(load_label_file(p), label_view) for p in paths]
    with tempfile.TemporaryDirectory() as tmp:
        make_view = ocr_view(Path(folder), Path(tmp))
        return [evaluate(load_label_file(p), make_view) for p in paths]


def summarize(results: Sequence[ImageResult]) -> list[Row]:
    """One row per screenshot type (real clues, then control, then clean), then the total."""
    if not results:
        return []
    types = sorted({r.screenshot_type for r in results}, key=_type_order)
    rows = [_row(t, [r for r in results if r.screenshot_type == t]) for t in types]
    return rows + [_row("total", results)]


def _type_order(screenshot_type: str) -> tuple:
    if screenshot_type.startswith("clues: "):
        routes = screenshot_type.removeprefix("clues: ").split("+")
        return (0, len(routes), [ROUTE_ORDER.index(r) for r in routes])
    return (1,) if screenshot_type == "control" else (2,)


def _row(screenshot_type: str, results: Sequence[ImageResult]) -> Row:
    return Row(
        screenshot_type=screenshot_type,
        images=len(results),
        correct_before=sum(r.correct_before for r in results),
        correct_after=sum(r.correct_after for r in results),
        hidden=sum(r.hidden for r in results),
        unnecessary=sum(r.unnecessary for r in results),
        not_masked=sum(r.not_masked for r in results),
        needed_visible=sum(r.needed_visible for r in results),
        needed_total=sum(r.needed_total for r in results),
        conflicts=sum(r.conflicts for r in results),
    )


def success_problems(results: Sequence[ImageResult]) -> list[str]:
    """The prototype card's success criterion; an empty list means it is met.

    Every real clue's target is reconstructed before the repair, nothing is
    reconstructed after it, and the needed fields (the order number) stay visible.
    Also checked: no protected field was left visible by the baseline masking.
    """
    problems = []
    for r in results:
        if r.not_masked:
            problems.append(f"{r.image}: {r.not_masked} protected field(s) left visible by the baseline masking")
        if not r.clue_targets_found:
            problems.append(f"{r.image}: a real clue's target was not reconstructed before the repair")
        if r.correct_after:
            problems.append(f"{r.image}: {r.correct_after} correct reconstruction(s) after the repair "
                            f"({r.conflicts} conflict warning(s) shown)")
        if r.needed_visible < r.needed_total:
            problems.append(f"{r.image}: {r.needed_total - r.needed_visible} needed field(s) hidden")
    return problems


def print_report(results: Sequence[ImageResult], use_label_view: bool, preloaded: bool = False) -> None:
    """The table, the time per image and the success criterion.

    preloaded: Presidio and spaCy were loaded before the run (the demo does), so
    the first image is not slower than the others and is not reported apart.
    """
    if not results:
        print("no labelled screenshots found")
        return
    if use_label_view:
        print("view: label file (MOCK, config.USE_LABEL_VIEW): the baseline_opaque version")
    else:
        print("view: baseline masking of the image (OCR; by label, Presidio for text without one)")
    print("right = the first guess is exactly the true value of a protected field")
    header = ("type", "images", "right before", "right after", "hidden", "unnecessary",
              "not masked", "needed visible", "conflicts")
    print(f"{header[0]:<34}" + "".join(f"{h:>15}" for h in header[1:]))
    for row in summarize(results):
        cells = (row.images, row.correct_before, row.correct_after, row.hidden, row.unnecessary,
                 row.not_masked, f"{row.needed_visible}/{row.needed_total}", row.conflicts)
        print(f"{row.screenshot_type:<34}" + "".join(f"{c:>15}" for c in cells))
    seconds = [r.seconds for r in results]
    if use_label_view or preloaded or len(seconds) == 1:
        print(f"seconds per image: mean {sum(seconds) / len(seconds):.1f}, max {max(seconds):.1f}")
    else:
        # On the real path the first image also loads Presidio and spaCy, once per
        # run; a single-image run pays that too, so it is reported, not dropped.
        rest = seconds[1:]
        print(f"seconds per image: mean {sum(rest) / len(rest):.1f}, max {max(rest):.1f}, without the first image")
        print(f"first image: {seconds[0]:.1f} (also loads Presidio and spaCy)")
    problems = success_problems(results)
    print("success criterion: met" if not problems else "success criterion: NOT met")
    for p in problems:
        print("  " + p)


# --- a saved run ------------------------------------------------------------------------

@dataclass(frozen=True)
class SavedRun:
    results: list[ImageResult]
    use_label_view: bool
    folder: str
    saved_at: str  # local time, to the minute


def save_results(results: Sequence[ImageResult], path: str | Path, use_label_view: bool,
                 folder: str | Path) -> None:
    """Write a run to a JSON file, so its table can be shown later without running it again."""
    data = {"saved_at": datetime.now().isoformat(sep=" ", timespec="minutes"),
            "use_label_view": use_label_view, "folder": str(folder),
            "results": [asdict(r) for r in results]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_results(path: str | Path) -> SavedRun:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SavedRun(results=[ImageResult(**r) for r in data["results"]],
                    use_label_view=data["use_label_view"], folder=data["folder"], saved_at=data["saved_at"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end run on labelled screenshots: masking, attack, repair, attack again.")
    parser.add_argument("folder", type=Path, help="generated screenshots with their label files")
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--label-view", dest="use_label_view", action="store_true", default=None,
                      help="MOCK: the attacker's view from the label file")
    path.add_argument("--ocr", dest="use_label_view", action="store_false", default=None,
                      help="the real path: baseline masking of the image (OCR, labels, Presidio)")
    parser.add_argument("--save", type=Path, metavar="FILE",
                        help="also save the run to a JSON file (the demo can show its table)")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.exit(2, f"not a folder: {args.folder}\n")
    if args.save and args.save.resolve().parent == args.folder.resolve():
        # Every *.json in the folder is read as a label file, so the next run would fail on it.
        parser.exit(2, f"save the run outside the screenshot folder, e.g. "
                       f"{args.folder.resolve().parent / (args.folder.resolve().name + '_table.json')}\n")
    use_label_view = config.USE_LABEL_VIEW if args.use_label_view is None else args.use_label_view
    try:
        results = run_folder(args.folder, use_label_view)
    except ModuleNotFoundError as e:
        if use_label_view:
            raise
        parser.exit(2, f"the OCR path needs {e.name}: pip install -e \".[masking]\", and Tesseract "
                       f"with the heb and eng models (or run with --label-view)\n")
    print_report(results, use_label_view)
    if args.save:
        save_results(results, args.save, use_label_view, args.folder)
        print(f"saved: {args.save}")


if __name__ == "__main__":
    main()
