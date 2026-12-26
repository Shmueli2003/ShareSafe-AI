"""Measure the baseline masking against the label files (task #6).

For each generated screenshot: run baseline masking on the original image, then
compare with the ground truth (only evaluation may read it, rule 1):
- recall per protected field type: the field is covered by a mask (overlap);
- needed fields that stayed visible (no mask overlaps them);
- OCR: whether the visible field value was read exactly (by the region over it);
- seconds per image.

    python -m sharesafe.evaluation.baseline_check data/prototype
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from sharesafe.config import SCENARIOS
from sharesafe.contracts import boxes_overlap
from sharesafe.labels import load_label_file
from sharesafe.masking.baseline import baseline_mask


@dataclass
class Report:
    masked: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))   # protected type -> [masked, total]
    visible: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))  # needed type -> [visible, total]
    read: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))     # type -> [read exactly, total]
    extra_masks: int = 0      # masks that cover no protected field
    seconds: list = field(default_factory=list)
    views: dict = field(default_factory=dict)  # image name -> (label file, BaselineResult)


def check(folder: Path, out_dir: Path | None = None) -> Report:
    """Measure every labelled screenshot in folder; masked copies go to out_dir (default: a temporary folder)."""
    if out_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return check(folder, Path(tmp))
    report = Report()
    for path in sorted(folder.glob("*.json")):
        lf = load_label_file(path)
        scenario = SCENARIOS[lf.scenario]
        start = time.perf_counter()
        result = baseline_mask(folder / lf.image, out_dir / f"{Path(lf.image).stem}.ocr_masked.png", scenario)
        report.seconds.append(time.perf_counter() - start)
        report.views[lf.image] = (lf, result)

        boxes = [m.bbox for m in result.masks]
        for f in lf.fields:
            covered = any(boxes_overlap(f.bbox, b) for b in boxes)
            if f.type in scenario.protected:
                report.masked[f.type][0] += covered
                report.masked[f.type][1] += 1
            if f.type in scenario.needed:
                report.visible[f.type][0] += not covered
                report.visible[f.type][1] += 1
            # The OCR region over this field (masked or not) read its exact value?
            texts = [m.region.text for m in result.masks if boxes_overlap(m.region.bbox, f.bbox)]
            texts += [t.text for t in result.view.texts if boxes_overlap(t.bbox, f.bbox)]
            report.read[f.type][0] += f.value in texts
            report.read[f.type][1] += 1
        protected_boxes = [f.bbox for f in lf.fields if f.type in scenario.protected]
        report.extra_masks += sum(not any(boxes_overlap(b, p) for p in protected_boxes) for b in boxes)
    return report


def print_report(r: Report) -> None:
    if not r.seconds:
        print("no labelled screenshots found")
        return

    def row(name, counts):
        done, total = counts
        print(f"  {name:<16} {done:>3}/{total:<3} ({100 * done / total:.0f}%)")
    print("masked (recall of protected fields):")
    for t, c in sorted(r.masked.items()):
        row(t, c)
    print("needed fields left visible:")
    for t, c in sorted(r.visible.items()):
        row(t, c)
    print("OCR read the exact value:")
    for t, c in sorted(r.read.items()):
        row(t, c)
    print(f"masks over no protected field: {r.extra_masks}")
    print(f"seconds per image: mean {sum(r.seconds) / len(r.seconds):.1f}, max {max(r.seconds):.1f}")


if __name__ == "__main__":
    print_report(check(Path(sys.argv[1])))
