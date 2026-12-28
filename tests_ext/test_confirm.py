"""Value-priced confirmations: every confirmed survivor is paid for, nothing is announced for free."""
import json
import os

import numpy as np
import pytest

from gosc_ext import adaptive, confirm, run_c  # noqa: F401
from gosc_ext.run import OUT, SETTINGS
from gosc_ext.sim import ExtSimulation


@pytest.mark.parametrize("st,eta", [("rescue-W100", .01), ("rescue-snr-5", .0035)])
@pytest.mark.parametrize("seed", range(20_000_100, 20_000_103))
def test_every_report_is_paid(st, eta, seed):
    sim = ExtSimulation(SETTINGS[st].with_(energy_price=eta), "gosc_w0.03", seed)
    free, paid, old = [], set(), sim.scheme.apply
    declare = sim.declare
    fused = lambda c: sim.Lc.reshape(-1)[c] >= sim.thr

    def apply(agent, chosen, t, snr, view):
        r = old(agent, chosen, t, snr, view)
        paid.update(q.confirm for q in r.delivered if q.kind == "CONF")
        return r
    sim.scheme.apply = apply
    out = sim.run()
    seen = {c for a in sim.agents for c in a.confirmed_pending} | set(np.flatnonzero(sim.declared))
    for c in np.flatnonzero(sim.declared):
        assert c in paid or fused(c)                                  # reported, or proven by paid evidence
    assert sim.n_open == len({c for c in seen if not sim.declared[c]})
    assert (sim.settled > 0) == (sim.n_open > 0) and out["symbols"] >= sim.settled


def test_delivery_cost_is_minimal():
    sim = ExtSimulation(SETTINGS["rescue-W100"], "gosc_w0.03", 20_000_100)
    ch = sim.channel
    for snr in (0.05, 0.5, 3.0, 40.0, 1e3):
        c, r, s, p = confirm.delivery_cost(ch, 18, snr, 100)
        assert s == np.ceil(18 / r) and s <= 100
        for q in ch.rates:
            assert c <= np.ceil(18 / q) / float(ch.success_prob(float(q), snr)) + 1e-9


def test_at_once_when_a_teammate_is_needed_and_waiting_raises_the_value():
    sim = ExtSimulation(SETTINGS["rescue-W100"], "gosc_w0.03", 20_000_100)
    a, sch = sim.agents[0], sim.scheme
    a.confirmed_pending.add(5)
    a.target, sim.t = 7, 3
    sim.world.deadline[5] = 300
    assert sch.conf_value(a, 5, sim) == sim.cfg.confirm_value
    a.target = 5
    assert sch.conf_value(a, 5, sim) == 0
    sim.t = 13
    assert sch.conf_value(a, 5, sim) == pytest.approx(0.3)


def test_older_schemes_are_unchanged():
    """Stored missions of the third comparison are reproduced exactly."""
    n = 0
    for x in open(os.path.join(OUT, "s_final.jsonl")):
        r = json.loads(x)
        if r["seed"] == 16000 and r["setting"].startswith("rescue-W100") and r["family"] in ("gosc_goodrate_v", "learned", "tom2c", "aoii"):
            o = run_c.job((r["setting"], r["scheme"], r["point"], r["seed"]))
            assert (o["symbols"], o["saved_fraction"]) == (r["symbols"], r["saved_fraction"])
            n += 1
    assert n == 4
