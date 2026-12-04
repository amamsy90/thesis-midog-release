"""Build data/manifest.csv: one row per MIDOG++ image on disk with domain, size and label counts.
Uses the official COCO JSON (category 1 = mitotic figure, 2 = hard negative / imposter)."""
from __future__ import annotations
import csv, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis.paths import coco_json, data_raw  # noqa: E402

RAW = data_raw()
TUMOR_TO_DOMAIN = {
    "human breast cancer": "breast_carcinoma",
    "canine lung cancer": "lung_carcinoma",
    "canine lymphosarcoma": "lymphosarcoma",
    "canine cutaneous mast cell tumor": "cutaneous_mast_cell_tumor",
    "human neuroendocrine tumor": "neuroendocrine_tumor",
    "canine soft tissue sarcoma": "soft_tissue_sarcoma",
    "human melanoma": "melanoma",
}

def main() -> None:
    d = json.load(open(coco_json()))
    on_disk = {p.name for p in (RAW / "images").glob("*.tiff")}
    n = {i: Counter() for i in (im["id"] for im in d["images"])}
    for a in d["annotations"]:
        n[a["image_id"]][a["category_id"]] += 1
    rows = []
    for im in d["images"]:
        if im["file_name"] not in on_disk:
            continue
        rows.append(dict(file_name=im["file_name"], image_id=im["id"], domain=TUMOR_TO_DOMAIN[im["tumor_type"]],
                         tumor_type=im["tumor_type"], width=im["width"], height=im["height"],
                         n_mitotic=n[im["id"]][1], n_hard_negative=n[im["id"]][2]))
    out = ROOT / "data" / "manifest.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}: {len(rows)} images, {sum(r['n_mitotic'] for r in rows)} mitotic figures")
    for dom in sorted({r['domain'] for r in rows}):
        rs = [r for r in rows if r['domain'] == dom]
        print(f"  {dom}: {len(rs)} cases, {sum(r['n_mitotic'] for r in rs)} mitotic, {sum(r['n_hard_negative'] for r in rs)} hard neg")

if __name__ == "__main__":
    main()
