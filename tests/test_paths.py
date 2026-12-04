"""Annotation filenames live in one place."""
from pathlib import Path

from midog_thesis.paths import (
    COCO_JSON_NAME,
    SQLITE_NAME,
    canonical_annotation_name,
    coco_json,
    sqlite_db,
)

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_names():
    assert COCO_JSON_NAME == "MIDOG++.json"
    assert SQLITE_NAME == "MIDOG++.sqlite"
    assert canonical_annotation_name("MIDOGpp.json") == COCO_JSON_NAME
    assert canonical_annotation_name("MIDOGpp.sqlite") == SQLITE_NAME
    assert canonical_annotation_name("other.txt") == "other.txt"
    assert coco_json().name == COCO_JSON_NAME
    assert sqlite_db().name == SQLITE_NAME
    assert coco_json().parts[-3:] == ("raw", "annotations", COCO_JSON_NAME)


def test_python_sources_do_not_build_the_annotation_path_by_hand():
    """The filename string may appear in paths.py and in comments/docs. Code that
    opens the file goes through coco_json()."""
    needles = ('"annotations" / "MIDOG', "'annotations' / 'MIDOG", "annotations/MIDOG++.json", "annotations/MIDOGpp.json")
    bad = []
    for folder in ("src", "scripts", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name == "test_paths.py":
                continue
            text = path.read_text()
            if any(n in text for n in needles):
                bad.append(str(path.relative_to(ROOT)))
    assert bad == []


def test_detection_and_det_eval_import():
    import midog_thesis.det_eval as ev
    import midog_thesis.detection as det
    assert ev.RADIUS == 25.0
    assert callable(det.load_annotations)
    assert (ROOT / "src/midog_thesis/detection.py").is_file()
    assert (ROOT / "src/midog_thesis/det_eval.py").is_file()
