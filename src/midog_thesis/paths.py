"""Project path helpers rooted at the repository root.

The annotation filenames live here and nowhere else. Download, manifest, and
split code should call these helpers instead of spelling the filename.
"""

from __future__ import annotations

from pathlib import Path

# Canonical names under data/raw/annotations/. The figshare / MIDOGpp notebook
# ships MIDOGpp.json and MIDOGpp.sqlite; setup_data.py renames them to these.
COCO_JSON_NAME = "MIDOG++.json"
SQLITE_NAME = "MIDOG++.sqlite"
UPSTREAM_ANNOTATION_NAMES = {
    "MIDOGpp.json": COCO_JSON_NAME,
    "MIDOGpp.sqlite": SQLITE_NAME,
}


def repo_root() -> Path:
    """Return the thesis-midog repository root (parent of src/)."""
    return Path(__file__).resolve().parents[2]


def data_raw() -> Path:
    return repo_root() / "data" / "raw"


def annotations_dir() -> Path:
    return data_raw() / "annotations"


def coco_json() -> Path:
    return annotations_dir() / COCO_JSON_NAME


def sqlite_db() -> Path:
    return annotations_dir() / SQLITE_NAME


def canonical_annotation_name(upstream_name: str) -> str:
    """Map an upstream annotation filename onto the name this repo stores."""
    return UPSTREAM_ANNOTATION_NAMES.get(upstream_name, upstream_name)


def data_caches() -> Path:
    return repo_root() / "data" / "caches"


def data_processed() -> Path:
    return repo_root() / "data" / "processed"


def outputs_dir() -> Path:
    return repo_root() / "outputs"


def configs_dir() -> Path:
    return repo_root() / "configs"


def ensure_layout() -> dict[str, Path]:
    """Create standard directories if missing; return their paths."""
    paths = {
        "root": repo_root(),
        "data_raw": data_raw(),
        "annotations": annotations_dir(),
        "data_caches": data_caches(),
        "data_processed": data_processed(),
        "outputs": outputs_dir(),
        "checkpoints": outputs_dir() / "checkpoints",
        "figures": outputs_dir() / "figures",
        "logs": outputs_dir() / "logs",
        "configs": configs_dir(),
    }
    for key, path in paths.items():
        if key != "root":
            path.mkdir(parents=True, exist_ok=True)
    return paths
