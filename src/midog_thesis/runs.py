"""Per-configuration run directories and manifests.

A run is stored at::

    outputs/<experiment>/<domain>/<run_name>_seed<seed>/

`run_name` is a short label or the first 12 hex characters of the config
fingerprint. The fingerprint is a hash of every setting the caller puts in
the manifest (config, seed, split-file hash, matching radius, and anything
else that changes the numbers). A directory is resumed only when the stored
fingerprint matches. A different fingerprint, a missing manifest next to
existing files, or a different git commit raises RunMismatch. Nothing is
deleted and nothing is silently reused.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


class RunMismatch(RuntimeError):
    """The on-disk run does not match the settings that would be reused."""


def fingerprint(settings: dict[str, Any]) -> str:
    """Stable SHA-256 of a JSON-serialisable settings dict."""
    blob = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def portable_path(path: Path, root: Path) -> str:
    """Repo-relative posix path when `path` is inside `root`, else the absolute path."""
    path = path.resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> str:
    """HEAD commit, or 'unknown' when git is not available."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or "unknown"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def run_directory(outputs_root: Path, experiment: str, domain: str, run_name: str, seed: int) -> Path:
    """Return outputs/<experiment>/<domain>/<run_name>_seed<seed>/."""
    for part in (experiment, domain, run_name):
        if not part or part in {".", ".."} or "/" in part or "\\" in part:
            raise ValueError(f"invalid path segment: {part!r}")
    return outputs_root / experiment / domain / f"{run_name}_seed{int(seed)}"


def _same_commit(stored: str | None, current: str, allow_commit_mismatch: bool) -> bool:
    if stored == current or allow_commit_mismatch:
        return True
    return False


def prepare_run(
    directory: Path,
    manifest: dict[str, Any],
    *,
    fresh: bool = False,
    allow_commit_mismatch: bool = False,
    adopt_existing: bool = False,
) -> str:
    """Create `directory` and write run_manifest.json.

    Returns 'created', 'resume', or 'adopted'.

    * created: the directory was empty.
    * resume: a manifest with the same fingerprint (and, unless allowed, the
      same git commit) is already there.
    * adopted: `adopt_existing` and the directory had files but no manifest.
      The manifest is written from the caller's settings. This is only for
      an explicit historical-cache opt-in.

    Raises RunMismatch when the stored fingerprint or git commit disagrees,
    when files exist without a manifest and `adopt_existing` is false, or
    when `fresh` is set and the directory is not empty.
    """
    if "fingerprint" not in manifest:
        raise ValueError("manifest needs a fingerprint")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    existing = [p for p in directory.iterdir() if p.name != "run_manifest.json"]
    if fresh and (path.exists() or existing):
        raise RunMismatch(
            f"{directory} already exists. --fresh will not reuse or delete it. "
            "Pass a new --run-name."
        )
    if path.exists():
        stored = json.loads(path.read_text())
        if stored.get("fingerprint") != manifest["fingerprint"]:
            raise RunMismatch(
                f"{directory} was produced with fingerprint {stored.get('fingerprint')}, "
                f"not {manifest['fingerprint']}. Refusing to reuse these outputs. "
                "Use a new --run-name (a new directory) or restore the original settings."
            )
        if not _same_commit(stored.get("git_commit"), manifest.get("git_commit", "unknown"), allow_commit_mismatch):
            raise RunMismatch(
                f"{directory} was produced at git commit {stored.get('git_commit')}, "
                f"current HEAD is {manifest.get('git_commit')}. Refusing to reuse these outputs. "
                "Pass a new --run-name, or pass --allow-commit-mismatch to resume and record the new commit."
            )
        if allow_commit_mismatch and stored.get("git_commit") != manifest.get("git_commit"):
            stored["git_commit"] = manifest.get("git_commit")
            stored["commit_mismatch_allowed"] = True
            path.write_text(json.dumps(stored, indent=1) + "\n")
            print(f"WARNING: resumed {directory} after a git commit change; manifest commit updated.")
        return "resume"
    if existing and not adopt_existing:
        names = ", ".join(sorted(p.name for p in existing)[:8])
        raise RunMismatch(
            f"{directory} has files ({names}) but no run_manifest.json. "
            "Refusing to reuse them. Move them aside or pass a new --run-name."
        )
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    return "adopted" if existing else "created"
