"""The sequential comparators change only the decision they are meant to change."""
import json, os
import numpy as np
import pytest
from gosc import Config, run_episode
from gosc_ext import ExtConfig, run_ext
from gosc_ext import decouple  # noqa: F401
from gosc_ext.run import SETTINGS
from gosc_ext.sim import ExtSimulation

NAMES = ("gosc_convrate", "gosc_goodrate", "periodic_uep", "aoi_uep")


def logged(name, seed=0, st="search-W100", **kw):
    sim = ExtSimulation(SETTINGS[st].with_(**kw), name, seed)
    sim.scheme.log = []
    return sim, sim.run()


def test_convrate_is_the_journal_ablation():
    a, b = run_episode(Config(), "gosc_nouep", 2), run_ext(ExtConfig(), "gosc_convrate", 2)
    assert all(a[k] == b[k] for k in ("completion_time", "symbols", "bits"))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("st", ("search-W100", "rescue-W50"))
def test_budget_and_completion(name, st):
    sim, out = logged(name, 1, st, sem_interval=4, energy_price=1e-4)
    assert all(sum(o.symbols for _, o in ch) <= W for _, ch, _, W in sim.scheme.log)
    assert out["symbols"] == sum(o.symbols for _, ch, _, _ in sim.scheme.log for _, o in ch) > 0


def test_fixed_rate_schemes_offer_one_rate():
    for n in NAMES[:2]:
        sim, _ = logged(n)
        assert all(len({o.rate for o in g.options}) == 1 for gs, *_ in sim.scheme.log for g in gs)


def test_triggered_schemes_send_every_released_message_when_it_fits():
    sim, _ = logged("periodic_uep", sem_interval=4, energy_price=1e-3)
    full = [len(ch) == len(gs) for gs, ch, _, _ in sim.scheme.log if gs]
    assert np.mean(full) > 0.95


def test_trigger_and_price_matter():
    f = lambda **k: run_ext(ExtConfig(**k), "periodic_uep", 0)["symbols"]
    assert f(sem_interval=1, energy_price=1e-4) > f(sem_interval=16, energy_price=1e-4)
    assert f(sem_interval=4, energy_price=1e-5) != f(sem_interval=4, energy_price=1e-3)


@pytest.mark.parametrize("st", ("search-W100", "rescue-W100", "rescue-snr-5"))
def test_reused_gosc_rows_match_the_simulator(st):
    path = os.path.join(os.path.dirname(__file__), "..", "results_r2", "decouple.jsonl")
    rows = [r for r in map(json.loads, open(path)) if r.get("reused") and r["setting"] == st and r["seed"] == 7]
    if not rows:
        pytest.skip("nothing reused yet")
    for r in rows[:2]:
        o = run_ext(SETTINGS[st].with_(energy_price=float(r["point"][3:])), "gosc", 7)
        assert (o["completion_time"], o["symbols"]) == (r["completion_time"], r["symbols"])
