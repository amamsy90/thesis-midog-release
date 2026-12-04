#!/usr/bin/env python
"""List M0 runs separately, or summarise an explicit run directory.

The Week 3 table is one file per domain under docs/results/m0_<domain>.json.
This script does not rebuild that table by globbing every m0_*.json and
keying on the domain (that overwrites one run with another when two files
share a domain).

  python scripts/summarize_m0.py
      List the seven historical files and any outputs/m0/<domain>/*/metrics.json.
      Writes nothing.

  python scripts/summarize_m0.py --run-dir outputs/m0/<domain>/<run>_seed<S>
      Print that run and write <run-dir>/summary.md. Does not touch docs/results.

  python scripts/summarize_m0.py --write-historical
      Regenerate docs/results/m0_summary.{md,json} from the seven canonical
      filenames only, in filename order. Extra m0_*.json files are ignored.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "docs/results"
CANONICAL = (
    "m0_breast_carcinoma.json",
    "m0_cutaneous_mast_cell_tumor.json",
    "m0_lung_carcinoma.json",
    "m0_lymphosarcoma.json",
    "m0_melanoma.json",
    "m0_neuroendocrine_tumor.json",
    "m0_soft_tissue_sarcoma.json",
)


def load_result(path: Path) -> dict:
    r = json.load(open(path))
    r["_path"] = str(path)
    return r


def historical_paths() -> list[Path]:
    missing = [name for name in CANONICAL if not (R / name).is_file()]
    if missing:
        sys.exit("missing historical M0 result files: " + ", ".join(missing))
    return [R / name for name in CANONICAL]


def discover_run_metrics() -> list[Path]:
    root = ROOT / "outputs" / "m0"
    if not root.exists():
        return []
    return sorted(root.glob("*/*/metrics.json"))


def render_historical(rows: list[dict]) -> tuple[str, dict]:
    """Same table as the Week 3 summary. One row per file, in the given order."""
    domains = [r["domain"] for r in rows]
    if len(domains) != len(set(domains)):
        dup = sorted({d for d in domains if domains.count(d) > 1})
        sys.exit(f"refusing to collapse multiple runs for domain(s): {', '.join(dup)}")
    L = ["| held-out domain | test ROIs | GT MF | F1 | precision | recall | AP | val thr | val F1 (source) | oracle-thr F1 (test, diagnostic) | time (min) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t, v = r["test"], r["val_source"]
        L.append(f"| {r['domain']} | {t['n_cases']} | {t['n_gt']} | {t['f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['ap']:.3f} | {t['threshold']:.3f} | {v['f1']:.3f} | {t['oracle_f1_on_test']['f1']:.3f} | {r['timing_s']['total_s']/60:.0f} |")
    ks = ("f1", "precision", "recall", "ap")
    mac = {k: float(np.mean([r["test"][k] for r in rows])) for k in ks}
    tp = sum(r["test"]["tp"] for r in rows); fp = sum(r["test"]["fp"] for r in rows); fn = sum(r["test"]["fn"] for r in rows)
    mp, mr = tp / (tp + fp), tp / (tp + fn)
    L.append(f"| **macro mean (domains)** | | | {mac['f1']:.3f} | {mac['precision']:.3f} | {mac['recall']:.3f} | {mac['ap']:.3f} | | | | |")
    L.append(f"| **micro (pooled counts)** | | {tp+fn} | {2*mp*mr/(mp+mr):.3f} | {mp:.3f} | {mr:.3f} | | | | | |")
    text = "\n".join(L) + "\n"
    payload = {"per_domain": {r["domain"]: {"test": r["test"], "val_source": r["val_source"], "timing_s": r["timing_s"]} for r in rows},
               "macro": mac, "micro": {"precision": mp, "recall": mr, "f1": 2 * mp * mr / (mp + mr)}}
    return text, payload


def render_runs(rows: list[dict]) -> str:
    """One row per run file. Same domain may appear more than once."""
    L = ["| run | domain | seed | radius px | test ROIs | GT MF | F1 | precision | recall | AP |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["test"]
        seed = r.get("seed", r.get("config", {}).get("seed", ""))
        radius = r.get("match_radius_px", t.get("match_radius_px", ""))
        label = r.get("run_dir") or Path(r["_path"]).parent.name
        L.append(f"| {label} | {r['domain']} | {seed} | {radius} | {t['n_cases']} | {t['n_gt']} | {t['f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['ap']:.3f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", action="append", default=[], help="a run directory that contains metrics.json. Repeatable.")
    ap.add_argument("--write-historical", action="store_true",
                    help="rewrite docs/results/m0_summary.{md,json} from the seven canonical Week 3 files only")
    a = ap.parse_args()
    if a.write_historical and a.run_dir:
        sys.exit("pass either --write-historical or --run-dir, not both")
    if a.write_historical:
        rows = [load_result(p) for p in historical_paths()]
        text, payload = render_historical(rows)
        (R / "m0_summary.md").write_text(text)
        json.dump(payload, open(R / "m0_summary.json", "w"), indent=1)
        print(text)
        return
    if a.run_dir:
        rows = []
        for raw in a.run_dir:
            p = Path(raw)
            metrics = p / "metrics.json" if p.is_dir() else p
            if not metrics.is_file():
                sys.exit(f"no metrics.json in {raw}")
            rows.append(load_result(metrics))
        domains = [r["domain"] for r in rows]
        if len(domains) != len(set(domains)):
            print("NOTE: more than one run shares a domain. They are listed separately and are not averaged together.")
        text = render_runs(rows)
        if len(rows) == 1:
            dest = Path(rows[0]["_path"]).parent / "summary.md"
            dest.write_text(text)
            print(f"wrote {dest}")
        print(text)
        return
    print("Historical Week 3 files (not modified):")
    for p in historical_paths():
        r = load_result(p)
        radius = r.get("match_radius_px", "not recorded (these runs used 25 px)")
        print(f"  {p.relative_to(ROOT)}  domain={r['domain']}  radius={radius}")
    found = discover_run_metrics()
    print(f"Per-run metrics under outputs/m0: {len(found)}")
    for p in found:
        r = load_result(p)
        print(f"  {p.relative_to(ROOT)}  domain={r['domain']}  seed={r.get('seed')}  radius={r.get('match_radius_px')}")
    print("Nothing written. Pass --run-dir to summarise one run, or --write-historical to rebuild the Week 3 table from the seven canonical files.")


if __name__ == "__main__":
    main()
