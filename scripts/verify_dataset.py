#!/usr/bin/env python3
"""Skeleton verifier for MIDOG++ under data/raw.

Safe to run before any download: reports missing layout.
With --strict, exits non-zero if expected files/counts are absent.
Does not invent metrics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from midog_thesis.domains import EXPECTED_TOTAL_CASES, MIDOGPP_DOMAINS  # noqa: E402
from midog_thesis.paths import coco_json, data_raw, ensure_layout, sqlite_db  # noqa: E402

IMAGE_SUFFIXES = {".tif", ".tiff", ".TIF", ".TIFF"}


def iter_images(root: Path) -> list[Path]:
    files: list[Path] = []
    if not root.exists():
        return files
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in IMAGE_SUFFIXES:
            files.append(p)
    return files


def find_annotations(root: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {"json": [], "sqlite": [], "other": []}
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".json":
            found["json"].append(p)
        elif suf in {".sqlite", ".db"}:
            found["sqlite"].append(p)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MIDOG++ raw data layout (skeleton).")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if images/annotations look missing (use after download).",
    )
    parser.add_argument(
        "--expect-images",
        type=int,
        default=EXPECTED_TOTAL_CASES,
        help="Expected ROI image count (default: 503 cases).",
    )
    args = parser.parse_args()

    ensure_layout()
    raw = data_raw()
    print("=== verify_dataset (skeleton) ===")
    print(f"data_raw: {raw}")
    print(f"coco_json: {coco_json()}")
    print(f"sqlite_db: {sqlite_db()}")
    print(f"expected_domains: {len(MIDOGPP_DOMAINS)}, expected_cases: {EXPECTED_TOTAL_CASES}")

    images = iter_images(raw)
    ann = find_annotations(raw)
    print(f"tiff_count: {len(images)}")
    print(f"annotation_json_count: {len(ann['json'])}")
    print(f"annotation_sqlite_count: {len(ann['sqlite'])}")

    if images:
        sample = images[:5]
        print("sample_images:")
        for p in sample:
            print(f"  {p.relative_to(raw)}")
    else:
        print("sample_images: (none - download not present yet)")

    # Placeholder: domain-level file mapping is filled once filenames are known
    print(
        "NOTE: Domain ID <-> filename mapping is TODO after inspecting the official "
        "annotation JSON/SQLite. Do not invent per-domain metrics here."
    )

    ok = True
    if args.strict:
        if len(images) < args.expect_images:
            print(
                f"STRICT FAIL: found {len(images)} TIFFs, expected >= {args.expect_images}"
            )
            ok = False
        if not ann["json"] and not ann["sqlite"]:
            print("STRICT FAIL: no annotation JSON/SQLite under data/raw")
            ok = False
        if ok:
            print("STRICT: basic presence checks passed (not a full schema audit).")
    else:
        print("Non-strict mode: presence summary only (exit 0).")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
