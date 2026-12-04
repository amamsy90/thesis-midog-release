"""Build official_style_results.md from official_style_results.json."""
import json, numpy as np
from pathlib import Path
R = json.load(open(Path(__file__).parent / "official_style_results.json"))
L = []
for s, info in R["settings"].items():
    L.append(f"## Setting {s}: {info['um_per_px']} um/px, radius {info['radius_px']:.2f} px, AP box half side {info['box_half_px']:.2f} px\n")
    L.append("| Domain | test cases | Official P | Official R | Official F1 | Official AP | Official thr | Hers P | Hers R | Hers F1 | Hers AP | Hers thr | dF1 (hers-off) | dAP (hers-off) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d, v in R["domains"].items():
        o, h = v[s]["official"], v[s]["hers"]
        L.append(f"| {d} | {v['n_test_cases']} | {o['precision']:.3f} | {o['recall']:.3f} | {o['f1']:.3f} | {o['ap']:.3f} | {o['threshold']:.2f} | "
                 f"{h['precision']:.3f} | {h['recall']:.3f} | {h['f1']:.3f} | {h['ap']:.3f} | {h['threshold']:.3f} | {h['f1']-o['f1']:+.3f} | {h['ap']-o['ap']:+.3f} |")
    m = info["macro"]
    L.append(f"| **macro mean** | | {m['official']['precision']:.3f} | {m['official']['recall']:.3f} | {m['official']['f1']:.3f} | {m['official']['ap']:.3f} | | "
             f"{m['hers']['precision']:.3f} | {m['hers']['recall']:.3f} | {m['hers']['f1']:.3f} | {m['hers']['ap']:.3f} | | "
             f"{m['hers']['f1']-m['official']['f1']:+.3f} | {m['hers']['ap']-m['official']['ap']:+.3f} |\n")
    L.append("Same threshold, different matching (F1 on test): official matching at her threshold / her matching at the official threshold\n")
    L.append("| Domain | official matching, her thr | her matching, official thr | official F1 (own thr) | her F1 (own thr) |")
    L.append("|---|---|---|---|---|")
    for d, v in R["domains"].items():
        x = v[s]
        L.append(f"| {d} | {x['official_matching_at_her_threshold']['f1']:.3f} | {x['her_matching_at_official_threshold']['f1']:.3f} | {x['official']['f1']:.3f} | {x['hers']['f1']:.3f} |")
    L.append("")
L.append(f"Versions used: {R['versions']}\n")
open(Path(__file__).parent / "official_style_results.md", "w").write("\n".join(L))
print("\n".join(L))
