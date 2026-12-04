# MIDOG++ download notes (do NOT auto-start ~65 GB on the AMD Windows PC)

The command to use is `python scripts/setup_data.py`. It downloads images into `data/raw/images/` and stores annotations as `data/raw/annotations/MIDOG++.json` and `MIDOG++.sqlite`. Those filenames are `COCO_JSON_NAME` and `SQLITE_NAME` in `src/midog_thesis/paths.py`. The upstream figshare names are `MIDOGpp.json` and `MIDOGpp.sqlite`; the script renames them. This page is the manual fallback.

## What you need
- **~65 GB** ROI TIFF images + annotation databases (COCO JSON and/or SlideRunner SQLite)
- **503** cases across **7** tumor-type domains (MIDOG++)
- Destination for this project: `data/raw/` (gitignored; keep out of cloud-sync folders)

## Official sources
| Source | URL | Notes |
|--------|-----|-------|
| Scientific Data / Figshare collection | https://doi.org/10.6084/m9.figshare.c.6615571.v1 | Canonical collection for images + annotation DBs |
| DeepMicroscopy/MIDOGpp (GitHub) | https://github.com/DeepMicroscopy/MIDOGpp | Annotations in-repo; `Setup.ipynb` downloads ~65 GB images into `images/` |
| MIDOG 2025 datasets page | https://midog2025.deepmicroscopy.org/datasets/ | Links to deepmicroscopy.org, Google Drive, Zenodo mirrors |
| Paper | https://www.nature.com/articles/s41597-023-02327-4 | Domain table and methods |

Recommended workflow (Ubuntu NVIDIA laptop or any machine with disk + bandwidth):

```bash
# 1) Optional: clone official tooling for Setup.ipynb
mkdir -p third_party && cd third_party
git clone https://github.com/DeepMicroscopy/MIDOGpp.git
cd MIDOGpp
# 2) Open Setup.ipynb and run the download cells (pulls into images/)
# 3) Copy or symlink into this project's data/raw
#    e.g. rsync -a images/ /path/to/thesis-midog/data/raw/images/
#    and place annotation JSON/SQLite under data/raw/annotations/
```

Mirrors listed on the MIDOG 2025 page (images / labels / Drive / Zenodo) are fine if Figshare is slow; verify checksums when the authors provide them.

## Check disk only (this repo)
```bash
# From project root: checks what is on disk, does NOT download
python scripts/setup_data.py --no-download
```

## After download
```bash
python scripts/verify_dataset.py
python scripts/verify_dataset.py --strict   # once files exist
```

## Do not
- Commit TIFFs or put `data/raw` under a cloud-sync folder or DVC
- Start the full download on a machine you will abandon before training
- Invent F1 / AP numbers before evaluation code exists
