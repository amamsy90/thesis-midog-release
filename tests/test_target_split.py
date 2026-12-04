import json, sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_target_split import make_target_split, bin_label  # noqa: E402

M = pd.read_csv(ROOT / "data/manifest.csv")
DOM = "neuroendocrine_tumor"
S = make_target_split(M, DOM)
CASES = set(M.loc[M.domain == DOM, "file_name"])
SAVED = ROOT / "data/splits/target_neuroendocrine_case_split.json"


def test_sizes_and_coverage():
    te, po = set(S["test"]), set(S["pool"])
    assert len(te) == 30 and len(po) == 25
    assert not (te & po)
    assert te | po == CASES and len(CASES) == 55


def test_case_level_only():
    # every entry is a manifest case name of the target domain (no patches / annotation ids)
    for c in S["test"] + S["pool"]:
        assert c in CASES
    for d in S["draw_subsets"]:
        for cs in d["budgets"].values():
            assert set(cs) <= set(S["pool"])
            assert len(cs) == len(set(cs))


def test_nested_budgets():
    ks = S["ks"]
    assert ks == [1, 2, 5, 10] and len(S["draw_subsets"]) == 5
    for d in S["draw_subsets"]:
        for a, b in zip(ks, ks[1:]):
            assert set(d["budgets"][str(a)]) < set(d["budgets"][str(b)])
        for k in ks:
            assert len(d["budgets"][str(k)]) == k
            assert set(d["budgets"][str(k)]) == set(d["ordering"][:k])


def test_stratification_per_bin():
    for b, n in S["bins"].items():
        n_t = sum(1 for c in S["test"] if S["cases"][c]["bin"] == b)
        assert n_t == S["test_per_bin"][b]
        assert abs(n_t - 30 * n / 55) < 1  # proportional allocation


def test_counts_match_manifest():
    mm = M.set_index("file_name")
    for c, v in S["cases"].items():
        assert v["n_mitotic"] == mm.loc[c, "n_mitotic"]
        assert v["n_imposter"] == mm.loc[c, "n_hard_negative"]
        assert v["bin"] == bin_label(v["n_mitotic"])


def test_deterministic_and_seed_sensitive():
    assert make_target_split(M, DOM) == S
    other = make_target_split(M, DOM, seed=7)
    assert other["test"] != S["test"] or other["draw_subsets"] != S["draw_subsets"]


def test_min_mitoses_first_option():
    s = make_target_split(M, DOM, min_mitoses_first=1)
    assert s["test"] == S["test"]
    for d in s["draw_subsets"]:
        assert s["cases"][d["ordering"][0]]["n_mitotic"] >= 1


@pytest.mark.skipif(not SAVED.exists(), reason="split file not written yet")
def test_saved_file_matches():
    assert json.load(open(SAVED)) == json.loads(json.dumps(S))


def test_default_min_mitoses_first_is_off():
    assert S["min_mitoses_first"] == 0
    fresh = make_target_split(M, DOM)
    assert fresh["min_mitoses_first"] == 0


def test_every_case_in_exactly_one_split():
    te, po = S["test"], S["pool"]
    assert len(te) == len(set(te)) == 30
    assert len(po) == len(set(po)) == 25
    assert set(te).isdisjoint(set(po))
    assert set(te) | set(po) == CASES


def test_no_test_case_in_any_budget():
    te = set(S["test"])
    for d in S["draw_subsets"]:
        for cs in d["budgets"].values():
            assert te.isdisjoint(cs)
            assert set(cs) <= set(S["pool"])


def render_check_report(s: dict) -> str:
    """Counts per draw for the real neuroendocrine split. Does not change the split."""
    lines = [
        "# Target-domain case split check",
        "",
        "Domain: neuroendocrine_tumor. Seed: 42. Produced by `scripts/make_target_split.py` with its default arguments (not edited).",
        "",
        f"min_mitoses_first default: {s['min_mitoses_first']} (0 means the option is off).",
        "",
        f"Test cases: {s['n_test']}. Pool cases: {s['n_pool']}. "
        f"Test mitoses: {s['totals']['test_mitoses']}. Pool mitoses: {s['totals']['pool_mitoses']}.",
        "",
        "Test and pool are disjoint. Every neuroendocrine case is in exactly one of them. "
        "Budgets K = 1, 2, 5, 10 are nested inside each draw. No test case is in a budget subset.",
        "",
        "| draw | K | cases | mitoses | imposters |",
        "|---|---|---|---|---|",
    ]
    zero = {1: [], 2: []}
    for d in s["draw_subsets"]:
        for k in s["ks"]:
            n_cases = len(d["budgets"][str(k)])
            n_mit = d["mitoses"][str(k)]
            n_imp = d["imposters"][str(k)]
            lines.append(f"| {d['draw']} | {k} | {n_cases} | {n_mit} | {n_imp} |")
            if k in zero and n_mit == 0:
                zero[k].append(d["draw"])
    lines += [
        "",
        "Draws where K=1 contains zero mitoses: " + (", ".join(str(i) for i in zero[1]) if zero[1] else "none") + ".",
        "Draws where K=2 contains zero mitoses: " + (", ".join(str(i) for i in zero[2]) if zero[2] else "none") + ".",
        "",
    ]
    return "\n".join(lines)


def test_report_matches_split_and_is_saved(capsys):
    text = render_check_report(S)
    assert "Test cases: 30" in text and "Pool cases: 25" in text
    assert "min_mitoses_first default: 0" in text
    # draw 3 of seed 42 has a zero-mitosis first case, so K=1 and K=2 are empty of mitoses
    assert "Draws where K=1 contains zero mitoses: 3." in text
    assert "Draws where K=2 contains zero mitoses: 3." in text
    out = ROOT / "docs/results/target_split_check.md"
    out.write_text(text)
    print(text)
    assert out.read_text() == text
    captured = capsys.readouterr()
    assert "K=1 contains zero mitoses: 3" in captured.out
