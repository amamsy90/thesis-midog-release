#!/usr/bin/env python3
"""One script for MIDOG++: check the environment, download the dataset, verify it.

Run from the project root:
    python scripts/setup_data.py                 # check env, download (~65 GB), verify
    python scripts/setup_data.py --no-download   # only check env and verify what is on disk
    python scripts/setup_data.py --limit 5       # test run: download annotations + first 5 images

Annotation files are stored under data/raw/annotations/ using the names
COCO_JSON_NAME and SQLITE_NAME from src/midog_thesis/paths.py. The upstream
figshare names (MIDOGpp.json, MIDOGpp.sqlite) are renamed on the way in.
Existing files are skipped, so the script can be stopped and started
again. The file list is read from the authors' Setup.ipynb
(github.com/DeepMicroscopy/MIDOGpp); each file comes from figshare
(https://ndownloader.figshare.com/files/<id>).

PyTorch is reported if it is installed. The download itself uses the standard
library plus the path constants.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis.paths import (  # noqa: E402
    annotations_dir,
    canonical_annotation_name,
    coco_json,
    data_raw,
    sqlite_db,
)

NOTEBOOK_URL = "https://raw.githubusercontent.com/DeepMicroscopy/MIDOGpp/main/Setup.ipynb"
FIGSHARE = "https://ndownloader.figshare.com/files/{}"
EXPECTED = {  # tumour type in the annotation file -> number of cases (503 in total)
    "human breast cancer": 150,
    "canine soft tissue sarcoma": 100,
    "canine lymphosarcoma": 55,
    "human neuroendocrine tumor": 55,
    "canine cutaneous mast cell tumor": 50,
    "human melanoma": 49,
    "canine lung cancer": 44,
}
EXPECTED_MITOSES, EXPECTED_IMPOSTERS = 11937, 14349


def step(title: str) -> None:
    print(f"\n=== {title} ===")


def check_env(min_free_gb: float) -> bool:
    step("1. Environment")
    ok = True
    print(f"python: {sys.version.split()[0]}")
    try:
        import torch

        print(f"torch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"gpu: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
        else:
            print("gpu: none found (downloading and verifying still work)")
    except ImportError:
        print("torch: not installed (only needed for training)")
    raw = data_raw()
    raw.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(raw).free / 1024**3
    print(f"free disk at {raw}: {free:.1f} GiB (need about {min_free_gb:.0f})")
    if free < min_free_gb:
        print("WARNING: not enough free disk for the full download")
        ok = False
    return ok


def get_file_list() -> dict[str, str]:
    """figshare file id -> file name, taken from the authors' Setup.ipynb."""
    with urllib.request.urlopen(NOTEBOOK_URL, timeout=60) as r:
        nb = json.load(r)
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "code" and text.lstrip().startswith("filename"):
            return ast.literal_eval(text.split("=", 1)[1].strip())
    raise RuntimeError("file list not found in Setup.ipynb")


def fetch(url: str, dest: Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dest)


def destination(name: str) -> Path:
    """Image files stay under images/. Annotation files use the canonical names."""
    if name.endswith(".tiff"):
        return data_raw() / "images" / name
    return annotations_dir() / canonical_annotation_name(name)


def adopt_upstream_names() -> None:
    """Rename a previously downloaded MIDOGpp.json/.sqlite onto the canonical path."""
    ann = annotations_dir()
    if not ann.exists():
        return
    for src in sorted(ann.iterdir()):
        canon = canonical_annotation_name(src.name)
        if canon == src.name:
            continue
        dest = ann / canon
        if not dest.exists():
            src.rename(dest)
            print(f"renamed {src.name} -> {dest.name}")
        else:
            print(f"WARNING: both {src.name} and {dest.name} exist; using {dest.name}")


def download(limit: int | None) -> None:
    step("2. Download")
    files = get_file_list()
    ann = {i: n for i, n in files.items() if not n.endswith(".tiff")}
    tif = {i: n for i, n in files.items() if n.endswith(".tiff")}
    print(f"file list: {len(tif)} images + {len(ann)} annotation files")
    print(f"annotation destination: {coco_json().name}, {sqlite_db().name}")
    (data_raw() / "images").mkdir(parents=True, exist_ok=True)
    annotations_dir().mkdir(parents=True, exist_ok=True)
    adopt_upstream_names()
    todo = [(i, n, destination(n)) for i, n in ann.items()]
    images = sorted(tif.items(), key=lambda kv: kv[1])
    if limit:
        images = images[:limit]
    todo += [(i, n, destination(n)) for i, n in images]
    for k, (fid, name, dest) in enumerate(todo, 1):
        if dest.exists() and dest.stat().st_size > 0:
            continue
        print(f"[{k}/{len(todo)}] {name} -> {dest.relative_to(data_raw())}", flush=True)
        try:
            fetch(FIGSHARE.format(fid), dest)
        except Exception as e:  # keep going, report at the end
            print(f"  FAILED: {e}")
    print("download step finished (run again to retry any failed file)")


def verify(partial: bool) -> bool:
    step("3. Verify")
    ok = True
    adopt_upstream_names()
    tiffs = sorted((data_raw() / "images").glob("*.tiff"))
    empty = [p.name for p in tiffs if p.stat().st_size == 0]
    print(f"images on disk: {len(tiffs)} (expected 503), empty files: {len(empty)}")
    if not partial and len(tiffs) != 503:
        ok = False
    if empty:
        ok = False
    js, db = coco_json(), sqlite_db()
    print(f"sqlite {db.name} present: {db.exists()} ({db})")
    if not db.exists() and not partial:
        ok = False
    if not js.exists():
        print(f"{js.name}: MISSING ({js})")
        return False
    data = json.load(open(js))
    anns = collections.Counter(a["category_id"] for a in data["annotations"])
    print(f"annotations: {anns[1]} mitoses (expected {EXPECTED_MITOSES}), {anns[2]} imposters (expected {EXPECTED_IMPOSTERS})")
    if (anns[1], anns[2]) != (EXPECTED_MITOSES, EXPECTED_IMPOSTERS):
        ok = False
    ids_with_ann = {a["image_id"] for a in data["annotations"]}
    annotated = {i["file_name"]: i for i in data["images"] if i["id"] in ids_with_ann}
    per_domain = collections.Counter(i["tumor_type"] for i in annotated.values())
    print("cases per domain (annotation file vs expected):")
    for dom, n in EXPECTED.items():
        flag = "ok" if per_domain.get(dom) == n else "MISMATCH"
        print(f"  {dom}: {per_domain.get(dom, 0)} / {n} [{flag}]")
        if flag != "ok":
            ok = False
    missing = sorted(set(annotated) - {p.name for p in tiffs})
    print(f"annotated images missing on disk: {len(missing)}")
    if missing and not partial:
        ok = False
    if partial:
        print("\nRESULT: test run only (annotation checks above, images not complete)")
    else:
        print("\nRESULT:", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true", help="skip the download step")
    ap.add_argument("--limit", type=int, default=None, help="download only the first N images (test run)")
    ap.add_argument("--min-free-gb", type=float, default=80.0)
    a = ap.parse_args()
    print(f"project root: {ROOT}")
    env_ok = check_env(a.min_free_gb)
    if not a.no_download:
        if not env_ok and not a.limit:
            print("Stopping: free disk is too low for the full download (use --limit for a test).")
            return 2
        download(a.limit)
    ok = verify(partial=bool(a.limit))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
