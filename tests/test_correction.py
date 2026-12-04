import importlib.util
import pathlib

import numpy as np
import torch

from midog_thesis import b2 as B2, correction as C, runs as R

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("rcm", ROOT / "scripts/run_correction_model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def test_zero_init_reproduces_m0_scores_exactly():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.uniform(0.05, 1, 500), [0.05, 0.735, 0.999, 1.0]]).astype(np.float32)
    f = rng.normal(size=(len(s), C.FEAT_DIM)).astype(np.float16)
    stats = C.standardiser(f, C.logit(s))
    g = C.Correction()
    r = C.residual(g, C.inputs(f, C.logit(s), stats))
    assert np.all(r == 0)
    out = C.apply_scores(s, r)
    assert out.dtype == np.float32 and np.array_equal(out, s)


def test_apply_scores_is_sigmoid_of_shifted_logit():
    s = np.array([0.2, 0.5, 0.9], np.float32)
    out = C.apply_scores(s, np.array([1.0, -1.0, 0.5]))
    exp = 1 / (1 + np.exp(-(np.log(s / (1 - s)) + [1.0, -1.0, 0.5])))
    assert np.allclose(out, exp, atol=1e-6)


def test_k1_and_zero_mitoses_get_no_update():
    assert B2.skip_reason(1, 4) == "k1_threshold_only"
    assert B2.skip_reason(2, 0) == "no_mitoses"
    assert B2.skip_reason(2, 3) is None


def test_anchor_uses_source_inputs_only():
    torch.manual_seed(0)
    g = C.Correction(5, 4); torch.nn.init.normal_(g.fc2.weight)
    x_s = torch.randn(7, 5)
    y = torch.tensor([1.0, 0.0, 1.0]); z = torch.zeros(3)
    b1, a1 = C.losses(g, torch.randn(3, 5), z, y, x_s, 2.0)
    b2, a2 = C.losses(g, torch.randn(3, 5) * 10, z, y, x_s, 2.0)
    assert torch.equal(a1, a2) and not torch.equal(b1, b2)
    assert torch.allclose(a1, 2.0 * g(x_s).pow(2).mean())


def test_training_moves_scores_and_anchor_limits_source_change():
    rng = np.random.default_rng(1)
    d = 6; n = 200
    x_t = torch.from_numpy(rng.normal(size=(n, d))).float(); y = (x_t[:, 0] > 0).float().numpy()
    z = np.zeros(n); x_s = torch.from_numpy(rng.normal(size=(500, d))).float()
    cfg = {"hidden": 8, "lr": 1e-2, "weight_decay": 0.0, "steps": 200, "lam": 0.0, "src_batch": 100}
    g0, _ = C.train(x_t, z, y, x_s, cfg, 0)
    g1, _ = C.train(x_t, z, y, x_s, {**cfg, "lam": 10.0}, 0)
    with torch.no_grad():
        acc = ((g0(x_t) > 0).float().numpy() == y).mean()
        assert acc > 0.9
        assert g1(x_s).pow(2).mean() < g0(x_s).pow(2).mean()


def test_candidate_labels_follow_evaluator_matching():
    xy = np.array([[0.0, 0], [5.0, 0], [100.0, 0]]); s = np.array([0.3, 0.9, 0.8])
    gt = np.array([[0.0, 0]])
    y = C.candidate_labels(xy, s, gt, 30)
    assert y.tolist() == [0.0, 1.0, 0.0]  # higher-score candidate takes the GT, the other is a duplicate


def test_output_folders_unique_and_config_fixed(tmp_path):
    mod = _script()
    dirs = {R.run_directory(tmp_path, "correction", "neuroendocrine_tumor", f"m0_corr_K{k}_d{d}", mod.SEED)
            for k in (2, 5, 10) for d in range(5)}
    assert len(dirs) == 15
    assert R.run_directory(tmp_path, "correction", "neuroendocrine_tumor", "m0_candidates", 0) not in dirs
    c = mod.CONFIG
    assert (c["hidden"], c["lr"], c["weight_decay"], c["steps"], c["lam"], c["src_batch"]) == (64, 1e-3, 1e-4, 300, 1.0, 4096)
