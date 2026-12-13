"""Rule 1 invariant: the system side never reads ground truth (CLAUDE.md sections 1 and 9).

Only evaluation/ (and classifier training) may load label files. The system
side (attack, repair, masking, ocr, ui, classifier inference, and the shared
contracts/config) must not import `sharesafe.labels` or `sharesafe.evaluation`,
and must not mention `is_real`.
"""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / "sharesafe"

FORBIDDEN_MODULES = ("sharesafe.labels", "sharesafe.evaluation")
GUARDED_PACKAGES = ("attack", "repair", "masking", "ocr", "ui", "classifier")
GUARDED_FILES = ("contracts.py", "config.py")


def is_classifier_training(path: Path) -> bool:
    return path.parent.name == "classifier" and path.name.startswith("train")


def guarded_files(package: Path) -> list[Path]:
    files = [package / name for name in GUARDED_FILES if (package / name).exists()]
    for sub in GUARDED_PACKAGES:
        files += [p for p in (package / sub).rglob("*.py") if not is_classifier_training(p)]
    return files


def module_name(path: Path, package: Path) -> str:
    parts = list(path.relative_to(package.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imported_modules(path: Path, package: Path) -> set[str]:
    """Every module a file imports, with relative imports resolved."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    this = module_name(path, package).split(".")
    if path.name != "__init__.py":
        this = this[:-1]  # a module's relative imports start from its package
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = this[: len(this) - (node.level - 1)]
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module
            found.add(prefix)
            found.update(f"{prefix}.{alias.name}" for alias in node.names)
    return found


def violations(package: Path) -> list[str]:
    problems = set()
    for path in guarded_files(package):
        where = path.relative_to(package.parent).as_posix()
        for name in imported_modules(path, package):
            for bad in FORBIDDEN_MODULES:
                if name == bad or name.startswith(bad + "."):
                    problems.add(f"{where} imports {bad}")
        if "is_real" in path.read_text(encoding="utf-8"):
            problems.add(f"{where} mentions is_real")
    return sorted(problems)


def test_system_side_never_imports_ground_truth():
    assert violations(PACKAGE) == []


def test_the_scan_catches_every_import_form(tmp_path):
    """Plant one violation of each form in a fake package and check each is found."""
    pkg = tmp_path / "sharesafe"
    for sub in ("attack", "repair", "masking", "classifier", "evaluation"):
        (pkg / sub).mkdir(parents=True)
        (pkg / sub / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "labels.py").write_text("", encoding="utf-8")
    (pkg / "attack" / "a1.py").write_text("import sharesafe.labels\n", encoding="utf-8")
    (pkg / "attack" / "a2.py").write_text("from sharesafe import labels\n", encoding="utf-8")
    (pkg / "attack" / "a3.py").write_text("from ..evaluation import mock_view\n", encoding="utf-8")
    (pkg / "repair" / "r1.py").write_text("from .. import labels\n", encoding="utf-8")
    (pkg / "masking" / "m1.py").write_text("from sharesafe.evaluation.mock_view import build_view\n",
                                           encoding="utf-8")
    (pkg / "classifier" / "predict.py").write_text("ok = clue['is_real']\n", encoding="utf-8")
    (pkg / "classifier" / "train_model.py").write_text("import sharesafe.labels\n", encoding="utf-8")
    (pkg / "contracts.py").write_text("from .labels import LabelFile\n", encoding="utf-8")

    found = violations(pkg)

    assert found == sorted([
        "sharesafe/attack/a1.py imports sharesafe.labels",
        "sharesafe/attack/a2.py imports sharesafe.labels",
        "sharesafe/attack/a3.py imports sharesafe.evaluation",
        "sharesafe/repair/r1.py imports sharesafe.labels",
        "sharesafe/masking/m1.py imports sharesafe.evaluation",
        "sharesafe/classifier/predict.py mentions is_real",
        "sharesafe/contracts.py imports sharesafe.labels",
    ])
