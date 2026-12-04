import torch
from midog_thesis import b3 as B3


def test_schedule_warmup_then_cosine_to_zero():
    f = B3.lr_lambda(500, 50)
    assert abs(f(0) - 1 / 50) < 1e-9
    assert f(49) <= 1.0 and f(49) > 0.97  # end of warmup, cosine already slightly below 1
    assert f(250) < f(100) < f(50)
    assert abs(f(500)) < 1e-12


def test_full_ft_makes_every_parameter_trainable():
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Linear(4, 2))
    for p in m.parameters():
        p.requires_grad = False
    ps = B3.prepare_full_ft(m)
    assert len(ps) == len(list(m.parameters())) and all(p.requires_grad for p in m.parameters())
    m.train()
    assert all(x.training for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d))


def test_schedule_constants_fixed():
    import importlib.util, pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts/run_b3_finetune.py"
    spec = importlib.util.spec_from_file_location("rb3", p); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    s = mod.SCHEDULE
    assert (s["iters"], s["bs"], s["lr"], s["warmup"]) == (500, 8, 1e-3, 50)
