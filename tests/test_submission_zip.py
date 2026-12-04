"""The submission zip contains code and splits and not raw images or checkpoints."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_submission_zip  # noqa: E402


def test_zip_membership(tmp_path):
    dest = tmp_path / "code.zip"
    names = make_submission_zip.build_zip(dest)
    assert "src/midog_thesis/detection.py" in names
    assert "src/midog_thesis/det_eval.py" in names
    assert "README.md" in names
    assert "pyproject.toml" in names
    assert "requirements.in" in names
    assert "data/manifest.csv" in names
    assert "scripts/setup_data.py" in names
    assert "scripts/make_target_split.py" in names
    assert "data/splits/target_neuroendocrine_case_split.json" in names
    assert "data/splits/lodo_melanoma.json" in names
    joined = "\n".join(names)
    assert "data/raw/images" not in joined
    assert not any(n.endswith(".tiff") or n.endswith(".pt") or n.endswith(".pth") for n in names)
    assert not any(n.startswith("third_party/") for n in names)
    assert not any(n.startswith("outputs/m0/") for n in names)
    assert not any(n.startswith("docs/week8/") for n in names)
    for required in ("docs/PROTOCOL.md", "docs/results/BASELINE_TABLE.md", "docs/results/retinanet/SUMMARY.md",
                     "scripts/run_retinanet_all.sh", "CHECKPOINTS.md"):
        assert required in names
    # removed pilots, leaky splits, debug runs, generated output and marker files stay out
    assert not any(n.startswith("data/splits/fewshot/") for n in names)
    assert not any(n.startswith("docs/week9/official_eval/gc_neuroendocrine_tumor/") for n in names)
    for prefix in ("run_logs/outputs/retinanet_smoke/", "run_logs/outputs/ft/", "run_logs/outputs/w6/",
                   "run_logs/outputs/fewshot", "run_logs/outputs/ft_", "run_logs/outputs/w6_"):
        assert not any(n.startswith(prefix) for n in names), prefix
    for name in ("run_logs/outputs/frozen_baseline.log", "run_logs/outputs/week2_frozen_baseline.json",
                 "run_logs/outputs/week2_frozen_baseline.md", "run_logs/outputs/m0_detector_code.txt"):
        assert name not in names
    assert not any(n.endswith("_done.txt") for n in names)
    for gone in ("src/midog_thesis/fewshot.py", "src/midog_thesis/ft.py", "src/midog_thesis/legacy_splits.py",
                 "src/midog_thesis/w6.py", "scripts/extract_features.py", "docs/WEEK4_RESULTS.md"):
        assert gone not in names
    with zipfile.ZipFile(dest) as zf:
        assert "src/midog_thesis/detection.py" in zf.namelist()
        assert not any(i.file_size == 0 for i in zf.infolist() if i.filename.startswith("run_logs/"))
        ckpt = zf.read("CHECKPOINTS.md").decode()
        assert "retinanet_smoke" not in ckpt.split("left out.")[-1]
        assert "/home/" not in ckpt
        assert "C:\\Users" not in ckpt and "C:/Users" not in ckpt
