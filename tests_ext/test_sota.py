"""Published schedulers of sota.py and the trigger-only controls."""
import numpy as np
import pytest
import torch

from gosc_ext import schemes as S, sota, train_schednet as T
from gosc_ext.learned import ROOT  # noqa: F401
from gosc_ext.run import SETTINGS
from gosc_ext.sim import ExtSimulation, run_ext

Q, R = SETTINGS["search-W100"], SETTINGS["rescue-W100"]


def net(path, seed=0):
    r = np.random.default_rng(seed)
    f = lambda *s: r.normal(size=s).astype(np.float32) * .3
    np.savez(path, w0=f(sota.N_SCH, 64), w1=f(64), w2=f(64, 64), w3=f(64), w4=f(64, 1), w5=f(1))
    return str(path)


def test_kl():
    p, q = np.array([.5, .5, 0.]), np.array([.25, .5, .25])
    assert sota.kl(p, p) == 0 and abs(sota.kl(p, q) - .5 * np.log(2)) < 1e-12


@pytest.mark.parametrize("c", (Q, R))
def test_tom2c_threshold(c):
    lo, hi = (run_ext(c.with_(energy_price=e), "tom2c", 9300) for e in (0.0, 1e9))
    assert hi["symbols"] < lo["symbols"]                       # tau = inf: confirmations only


def test_schednet_schedules_at_most_k(tmp_path):
    p = net(tmp_path / "a.npz")
    S.EXT_SCHEMES["_ts"] = lambda c, ch: sota.SchedNet(c, ch, p)
    sim, on = ExtSimulation(Q.with_(sem_interval=202), "_ts", 9300), []
    f = sim.scheme.schedule
    sim.scheme.schedule = lambda t, s: on.append((t, f(t, s))) or on[-1][1]
    sim.run()
    assert max(len(s) for _, s in on) == 2 and all(not s for t, s in on if t % 2)
    assert len({t for t, _ in on}) == len(on)                  # one schedule per slot


def test_training_logp_matches_rollout(tmp_path):
    p = net(tmp_path / "a.npz")
    e = T.rollout(("search-K10", (2, 1), 20001, p, True))      # asserts reward = metric inside
    z = np.load(p)
    a = torch.nn.Sequential(torch.nn.Linear(sota.N_SCH, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    with torch.no_grad():
        for i, k in enumerate((0, 2, 4)):
            a[k].weight.copy_(torch.as_tensor(z[f"w{2 * i}"].T))
            a[k].bias.copy_(torch.as_tensor(z[f"w{2 * i + 1}"]))
        lp, _ = T.logp_ent(a, torch.as_tensor(e["obs"]), torch.as_tensor(e["pick"]))
    assert np.abs(lp.numpy() - e["logp"]).max() < 1e-3


def test_trigger_only_uses_goodput_rate():
    sim = ExtSimulation(Q.with_(sem_interval=4, energy_price=0.0), "periodic_good_v", 9300)
    sim.scheme.log = []
    sim.run()
    assert all(len({o.rate for o in g.options}) == 1 for gs, _, _, _ in sim.scheme.log for g in gs)
    ref = ExtSimulation(Q, "gosc_goodrate", 9300).scheme
    for snr in (.5, 2., 20.):
        assert sim.scheme._fixed_rates(40, snr) == ref._fixed_rates(40, snr)
