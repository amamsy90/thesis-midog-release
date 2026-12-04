"""Run directories must change with settings and must not silently reuse a mismatch."""
import json
from pathlib import Path

import pytest

from midog_thesis.runs import RunMismatch, fingerprint, prepare_run, run_directory


def test_seed_and_radius_change_the_directory(tmp_path):
    base = {"iters": 8000, "match_radius_px": 25, "split_sha256": "abc"}
    a = run_directory(tmp_path, "m0", "melanoma", fingerprint(base)[:12], 0)
    b = run_directory(tmp_path, "m0", "melanoma", fingerprint(base)[:12], 1)
    c = run_directory(tmp_path, "m0", "melanoma", fingerprint({**base, "match_radius_px": 30})[:12], 0)
    assert a != b and a != c and b != c
    assert a.name.endswith("_seed0") and b.name.endswith("_seed1")


def test_mismatch_refuses_and_match_resumes(tmp_path):
    d = tmp_path / "run"
    first = {"fingerprint": "aaa", "git_commit": "c1", "config": {"seed": 0}}
    assert prepare_run(d, first) == "created"
    assert prepare_run(d, first) == "resume"
    (d / "model.pt").write_bytes(b"weights")
    other = {"fingerprint": "bbb", "git_commit": "c1", "config": {"seed": 1}}
    with pytest.raises(RunMismatch):
        prepare_run(d, other)
    assert (d / "model.pt").read_bytes() == b"weights"
    changed_commit = {"fingerprint": "aaa", "git_commit": "c2", "config": {"seed": 0}}
    with pytest.raises(RunMismatch):
        prepare_run(d, changed_commit)
    assert prepare_run(d, changed_commit, allow_commit_mismatch=True) == "resume"
    stored = json.loads((d / "run_manifest.json").read_text())
    assert stored["git_commit"] == "c2"


def test_files_without_manifest_are_not_reused(tmp_path):
    d = tmp_path / "orphan"
    d.mkdir()
    (d / "model.pt").write_bytes(b"x")
    with pytest.raises(RunMismatch):
        prepare_run(d, {"fingerprint": "aaa", "git_commit": "c1"})
    assert prepare_run(d, {"fingerprint": "aaa", "git_commit": "c1"}, fresh=False, adopt_existing=True) == "adopted"


def test_fresh_refuses_a_nonempty_directory(tmp_path):
    d = tmp_path / "fresh"
    prepare_run(d, {"fingerprint": "aaa", "git_commit": "c1"})
    with pytest.raises(RunMismatch):
        prepare_run(d, {"fingerprint": "aaa", "git_commit": "c1"}, fresh=True)


def test_fingerprint_changes_when_split_hash_changes():
    assert fingerprint({"split_sha256": "a", "seed": 0}) != fingerprint({"split_sha256": "b", "seed": 0})
