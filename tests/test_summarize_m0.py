"""summarize_m0 lists runs separately and does not collapse two runs of one domain."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import summarize_m0  # noqa: E402


def _row(domain, f1, path):
    return {
        "domain": domain,
        "_path": str(path),
        "seed": 0,
        "match_radius_px": 25,
        "test": {"n_cases": 1, "n_gt": 2, "f1": f1, "precision": 0.5, "recall": 0.5, "ap": 0.5,
                 "tp": 1, "fp": 1, "fn": 1, "threshold": 0.5, "oracle_f1_on_test": {"f1": 0.5}},
        "val_source": {"f1": 0.5},
        "timing_s": {"total_s": 60},
    }


def test_two_runs_for_one_domain_stay_separate(tmp_path):
    rows = [_row("melanoma", 0.1, tmp_path / "a" / "metrics.json"),
            _row("melanoma", 0.9, tmp_path / "b" / "metrics.json")]
    text = summarize_m0.render_runs(rows)
    assert text.count("melanoma") == 2
    assert "0.100" in text and "0.900" in text
    with pytest_raises_domain():
        summarize_m0.render_historical(rows)


def pytest_raises_domain():
    import pytest
    return pytest.raises(SystemExit)


def test_historical_table_matches_checked_in_summary():
    rows = [summarize_m0.load_result(p) for p in summarize_m0.historical_paths()]
    text, _ = summarize_m0.render_historical(rows)
    assert text == (ROOT / "docs/results/m0_summary.md").read_text()


def test_default_cli_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["summarize_m0.py"])
    summarize_m0.main()
    err = capsys.readouterr().out
    assert "Nothing written" in err
    assert (ROOT / "docs/results/m0_summary.md").read_text().startswith("| held-out domain |")
