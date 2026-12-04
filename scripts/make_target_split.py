#!/usr/bin/env python
"""Case-level target-domain split: fixed test set + adaptation pool + nested K-case budgets.

Outputs
  data/splits/target_<domain>_case_split.json
  data/splits/target_<domain>_case_split_summary.csv   (one row per case)

Rules (also written into the JSON as "rules")
  * Unit = case (whole-slide ROI, manifest file_name). Every patch/annotation of a case stays
    with that case. The manifest has no patient ID, so patient-level grouping is not possible;
    each case is treated as one patient (assumption, see "assumptions").
  * Cases are stratified by per-case mitosis count into bins (default 0 | 1-3 | 4-7 | 8-15 | 16+).
    The number of test cases per bin is allocated proportionally (largest remainder) so that
    the test set has n_test cases in total.
  * Within a bin, cases are ordered by (mitosis count, seeded random tie-break) and test cases
    are taken by systematic sampling with a seeded random offset, so test and pool both get
    cases from the low and high end of every bin (protects against the heavy tail landing
    on one side).
  * Pool = remaining cases. For each draw r, the pool is shuffled once with a seeded RNG and
    the budget-K subset is the first K cases of that ordering, so subsets are nested
    (K=1 in K=2 in K=5 in K=10) within a draw.
  * Every label used for adaptation, threshold selection or validation must come from the
    K budget cases of that draw. Test cases are never used for any choice.
  * --min-mitoses-first N (default 0 = off) optionally rejects orderings whose first case has
    fewer than N mitoses. Off by default: pure random draws are the unbiased protocol.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
DEFAULT_BINS = (0, 1, 4, 8, 16)  # lower edges: 0 | 1-3 | 4-7 | 8-15 | 16+


def bin_label(n: int, edges=DEFAULT_BINS) -> str:
    for i, lo in enumerate(edges):
        hi = edges[i + 1] - 1 if i + 1 < len(edges) else None
        if hi is None or n <= hi:
            if n >= lo:
                return str(lo) if hi == lo else (f"{lo}+" if hi is None else f"{lo}-{hi}")
    raise ValueError(n)


def allocate(sizes: dict[str, int], n_test: int) -> dict[str, int]:
    total = sum(sizes.values())
    raw = {b: n_test * s / total for b, s in sizes.items()}
    alloc = {b: int(r) for b, r in raw.items()}
    rest = n_test - sum(alloc.values())
    for b in sorted(raw, key=lambda b: (-(raw[b] - alloc[b]), b))[:rest]:
        alloc[b] += 1
    return alloc


def make_target_split(manifest: pd.DataFrame, domain: str, n_test: int = 30, ks=(1, 2, 5, 10),
                      draws: int = 5, seed: int = SPLIT_SEED, edges=DEFAULT_BINS,
                      min_mitoses_first: int = 0) -> dict:
    d = manifest[manifest.domain == domain].sort_values("file_name")
    if d.empty:
        raise ValueError(f"no cases for domain {domain}")
    if not 0 < n_test < len(d):
        raise ValueError("n_test must be between 1 and n_cases-1")
    mit = dict(zip(d.file_name, d.n_mitotic.astype(int)))
    imp = dict(zip(d.file_name, d.n_hard_negative.astype(int)))
    bins: dict[str, list[str]] = {}
    for c in d.file_name:
        bins.setdefault(bin_label(mit[c], edges), []).append(c)
    order = [bin_label(lo, edges) for lo in edges]
    bins = {b: bins[b] for b in order if b in bins}
    alloc = allocate({b: len(v) for b, v in bins.items()}, n_test)

    test: list[str] = []
    for b, cases in bins.items():
        rng = random.Random(f"{seed}-{domain}-bin-{b}")
        tie = {c: rng.random() for c in cases}
        srt = sorted(cases, key=lambda c: (mit[c], tie[c]))
        k, n = alloc[b], len(srt)
        if k:
            off = rng.random()
            idx = sorted({min(n - 1, int((i + off) * n / k)) for i in range(k)})
            test += [srt[i] for i in idx]
    test = sorted(test)
    pool = sorted(set(d.file_name) - set(test))
    if max(ks) > len(pool):
        raise ValueError("largest K exceeds pool size")

    draw_list = []
    for r in range(draws):
        rng = random.Random(f"{seed}-{domain}-draw-{r}")
        for _ in range(10000):
            o = pool[:]
            rng.shuffle(o)
            if mit[o[0]] >= min_mitoses_first:
                break
        else:
            raise RuntimeError("could not satisfy min_mitoses_first")
        draw_list.append({"draw": r, "ordering": o,
                          "budgets": {str(k): sorted(o[:k]) for k in ks},
                          "mitoses": {str(k): int(sum(mit[c] for c in o[:k])) for k in ks},
                          "imposters": {str(k): int(sum(imp[c] for c in o[:k])) for k in ks}})

    def tot(cs, m):
        return int(sum(m[c] for c in cs))

    return {
        "target_domain": domain, "unit": "case", "seed": seed, "n_cases": len(d),
        "n_test": len(test), "n_pool": len(pool), "ks": list(ks), "draws": draws,
        "bin_edges": list(edges), "bins": {b: len(v) for b, v in bins.items()},
        "test_per_bin": alloc, "min_mitoses_first": min_mitoses_first,
        "rules": __doc__.split("Rules (also written into the JSON as \"rules\")")[1].strip(),
        "assumptions": ["manifest has no patient ID; each case treated as a separate patient",
                        "budget counts labelled cases; all mitosis and imposter labels inside a "
                        "budget case are available"],
        "test": test, "pool": pool,
        "totals": {"test_mitoses": tot(test, mit), "pool_mitoses": tot(pool, mit),
                   "test_imposters": tot(test, imp), "pool_imposters": tot(pool, imp)},
        "cases": {c: {"split": "test" if c in test else "pool", "n_mitotic": mit[c],
                      "n_imposter": imp[c], "bin": bin_label(mit[c], edges)} for c in d.file_name},
        "draw_subsets": draw_list,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/splits"))
    ap.add_argument("--target-domain", default="neuroendocrine_tumor")
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--ks", default="1,2,5,10")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--min-mitoses-first", type=int, default=0)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    ks = tuple(int(k) for k in a.ks.split(","))
    s = make_target_split(m, a.target_domain, a.n_test, ks, a.draws, a.seed,
                          min_mitoses_first=a.min_mitoses_first)
    out = Path(a.out)
    short = a.target_domain.replace("_tumor", "")
    jp = out / f"target_{short}_case_split.json"
    json.dump(s, open(jp, "w"), indent=1)
    rows = []
    for c, v in s["cases"].items():
        row = {"case": c, **v}
        for dr in s["draw_subsets"]:
            ks_in = [int(k) for k, cs in dr["budgets"].items() if c in cs]
            row[f"draw{dr['draw']}_min_K"] = min(ks_in) if ks_in else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / f"target_{short}_case_split_summary.csv", index=False)
    t = s["totals"]
    print(f"{a.target_domain}: {s['n_test']} test / {s['n_pool']} pool | mitoses {t['test_mitoses']}/{t['pool_mitoses']} "
          f"| imposters {t['test_imposters']}/{t['pool_imposters']}")
    print("bins", s["bins"], "test_per_bin", s["test_per_bin"])
    for dr in s["draw_subsets"]:
        print(f"draw {dr['draw']}: mitoses per K {dr['mitoses']}")
    print("wrote", jp)


if __name__ == "__main__":
    main()
