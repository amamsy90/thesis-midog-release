#!/usr/bin/env python
"""Decode every MIDOG++ ROI TIFF once to an RGB uint8 .npy (memory-mappable) in data/processed/rois/.
Also stores a coarse tissue mask (1/16 scale) in data/processed/rois/<case>_mask.npy. Not committed."""
import multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/rois"

def f(p):
    p = Path(p); stem = p.stem
    if (OUT / f"{stem}_mask.npy").exists(): return stem
    a = np.asarray(Image.open(p))[:, :, :3]
    np.save(OUT / f"{stem}.npy", np.ascontiguousarray(a))
    s = a[::16, ::16].astype(np.int16); mx, mn = s.max(-1), s.min(-1)
    np.save(OUT / f"{stem}_mask.npy", (mx < 215) | ((mx - mn) > 25))
    return stem

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "data/raw/images").glob("*.tiff")); t0 = time.time()
    with mp.Pool(8) as pool:
        for i, _ in enumerate(pool.imap_unordered(f, files)):
            if (i + 1) % 50 == 0: print(i + 1, len(files), f"{time.time()-t0:.0f}s", flush=True)
    print("done", time.time() - t0)
