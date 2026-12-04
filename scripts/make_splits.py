#!/usr/bin/env python
"""Source-only leave-one-domain-out (LODO) splits for the MIDOG++ baseline.

Outputs
  data/splits/lodo_<domain>.json   {train, val, test} case (file_name) lists

Rules
  * test  = all cases of the held-out domain
  * val   = seeded ~10% (round, min 1) of cases of every *remaining* domain
  * train = the rest of the remaining domains
  * no target-domain labels are used. This is the source-only baseline split.

Adaptation does not use this file's test cases as a label source. The
case-level adaptation split is scripts/make_target_split.py.

The old annotation-level few-shot sampler (Weeks 4 to 6) took labelled
mitoses from cases that stayed in the test set. It was removed from this
script and from the repository; it remains only in git history (commit 2d025d7
and earlier). See docs/PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPLIT_SEED = 42
VAL_FRAC = 0.10


def make_lodo(manifest: pd.DataFrame, seed: int = SPLIT_SEED, val_frac: float = VAL_FRAC) -> dict[str, dict]:
    domains = sorted(manifest.domain.unique())
    out = {}
    for held in domains:
        rng = random.Random(f"{seed}-{held}")
        train, val = [], []
        for d in domains:
            if d == held:
                continue
            cases = sorted(manifest.loc[manifest.domain == d, "file_name"])
            n_val = max(1, round(val_frac * len(cases)))
            v = set(rng.sample(cases, n_val))
            val += sorted(v)
            train += [c for c in cases if c not in v]
        test = sorted(manifest.loc[manifest.domain == held, "file_name"])
        out[held] = {"held_out_domain": held, "seed": seed, "val_frac": val_frac,
                     "train": sorted(train), "val": sorted(val), "test": test}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data/manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/splits"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.manifest)
    splits = make_lodo(m)
    rows = []
    for d, s in splits.items():
        json.dump(s, open(out / f"lodo_{d}.json", "w"), indent=1)
        mm = m.set_index("file_name")
        rows.append((d, len(s["train"]), len(s["val"]), len(s["test"]),
                     int(mm.loc[s["train"], "n_mitotic"].sum()), int(mm.loc[s["val"], "n_mitotic"].sum()),
                     int(mm.loc[s["test"], "n_mitotic"].sum())))
    print(f"{'held-out domain':28s} {'tr':>4s} {'val':>4s} {'test':>4s} | {'MF tr':>6s} {'MF val':>6s} {'MF test':>7s}")
    for r in rows:
        print(f"{r[0]:28s} {r[1]:4d} {r[2]:4d} {r[3]:4d} | {r[4]:6d} {r[5]:6d} {r[6]:7d}")


if __name__ == "__main__":
    main()
