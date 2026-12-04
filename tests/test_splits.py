import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from make_splits import make_lodo  # noqa: E402

M = pd.read_csv(ROOT / "data/manifest.csv")
SPLITS = make_lodo(M)


def test_seven_domains_503_cases():
    assert len(SPLITS) == 7 and len(M) == 503


@pytest.mark.parametrize("d", sorted(SPLITS))
def test_no_leakage_and_counts(d):
    s = SPLITS[d]
    tr, va, te = map(set, (s["train"], s["val"], s["test"]))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) + len(va) + len(te) == 503
    assert tr | va | te == set(M.file_name)
    assert te == set(M[M.domain == d].file_name)
    dom = M.set_index("file_name").domain
    assert all(dom[c] != d for c in tr | va)
    for other in set(M.domain) - {d}:
        n = (M.domain == other).sum()
        n_val = sum(dom[c] == other for c in va)
        assert n_val == max(1, round(0.1 * n))


def test_deterministic():
    assert make_lodo(M) == make_lodo(M)


def test_no_fewshot_option():
    """The leaky annotation-level sampler is gone."""
    import make_splits
    assert not hasattr(make_splits, "sample_support")
    src = (ROOT / "scripts/make_splits.py").read_text()
    assert "--write-annotation-fewshot" not in src
