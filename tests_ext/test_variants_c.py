"""The one-decision variants of the confirmation-pricing GOSC: only the named decision differs."""
import numpy as np
import pytest

from gosc_ext import confirm, nr, run_c_side, variants_c  # noqa: F401
from gosc_ext.run import SETTINGS
from gosc_ext.sim import ExtSimulation

SEED = 20_000_101


def run(s, st="rescue-W100", watch=None, **kw):
    sim = ExtSimulation(SETTINGS[st].with_(**kw), s, SEED)
    if watch:
        old = sim.scheme.apply

        def apply(agent, chosen, t, snr, view):
            watch(sim, agent, chosen, t)
            return old(agent, chosen, t, snr, view)
        sim.scheme.apply = apply
    return sim, sim.run()


@pytest.mark.parametrize("s,kw", [("c_conv", dict(energy_price=.003)), ("c_joint", dict(energy_price=.0055)),
                                  ("c_per3.9", dict(sem_interval=8)), ("c_age3.9", dict(sem_interval=8)), ("gosc_wnow", dict(energy_price=.0077))])
def test_same_accounting_as_gosc(s, kw):
    sim, out = run(s, **kw)
    assert sim.scheme.strict and sim.scheme.claim_mode == "tom"
    assert (sim.settled > 0) == (sim.n_open > 0) and out["symbols"] >= sim.settled


def test_rate_variants_price_confirmations_like_gosc():
    """The value of a confirmation is GOSC's, whatever the rate rule; its rates are the variant's."""
    for s, eta in (("c_conv", .003), ("c_joint", .0055)):
        n = []

        def watch(sim, agent, chosen, t):
            for g, o in chosen:
                if g.kind == "CONF":
                    v = sim.scheme.conf_value(agent, g.cell, sim)
                    p = float(sim.channel.success_prob(o.rate, sim.channel.mean_snr(agent.pos), n=o.symbols))
                    assert o.value == pytest.approx(v * p)
                    assert v * p > eta * o.symbols
                    n.append(len(g.options))
        run(s, watch=watch, energy_price=eta)
        assert n and (max(n) > 1) == (s == "c_joint")


def test_trigger_variants_keep_confirmation_rule():
    kappa, n = 3.9, []

    def watch(sim, agent, chosen, t):
        for g, o in chosen:
            if g.kind == "CONF":
                snr = sim.channel.mean_snr(agent.pos)
                cost, r, _, _ = confirm.delivery_cost(sim.channel, 18, snr, 100)
                urgent = agent.target != g.cell
                assert o.rate == r and (urgent or cost < kappa * (sim.t - agent._conf_t[g.cell]))
                n.append(1)
    run("c_per3.9", watch=watch, sem_interval=8)
    assert n


def test_nr_uses_whole_blocks_also_for_open_reports():
    sim, out = run("nr_gosc_c", energy_price=.0145, symbols_per_slot=nr.RB, overhead_bits=32)
    assert (out["symbols"] - sim.settled) % nr.RB == 0
    assert sim.scheme.settle_cost(sim.channel.snr_ref) >= nr.RB


def test_search_task_is_unaffected():
    """No confirmation waits in the search task: the variants equal the earlier ones."""
    for new, old, kw in (("c_joint", "gosc", dict(energy_price=1.7e-5)), ("c_conv", "gosc_convrate", dict(energy_price=1e-5))):
        a, b = run(new, "search-W100", **kw)[1], run(old, "search-W100", **kw)[1]
        assert a["symbols"] == b["symbols"] and a["completion_time"] == b["completion_time"]


def test_grid_contains_frozen_point():
    assert 7.692e-3 in run_c_side.GRID and np.all(np.diff(run_c_side.GRID) > 0)
