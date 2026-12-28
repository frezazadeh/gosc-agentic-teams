"""One value function for every intention, and the no-claims message sets of the competitors."""
import pytest

from gosc_ext import adaptive  # noqa: F401
from gosc_ext import schemes as S
from gosc_ext.run import SETTINGS
from gosc_ext.sim import ExtSimulation, run_ext

R, Q = SETTINGS["rescue-W100"], SETTINGS["search-W100"]


@pytest.mark.parametrize("s,kw", [("gosc_goodrate", dict(energy_price=3e-6)), ("periodic_uep", dict(sem_interval=8, energy_price=1e-3))])
def test_search_task_is_unchanged(s, kw):
    a, b = (run_ext(Q.with_(**kw), x, 9200) for x in (s, s + "_v"))
    assert (a["symbols"], a["completion_time"]) == (b["symbols"], b["completion_time"])


def test_default_rule_is_unchanged():
    assert S.ExtGOSC.claim_mode == "fixed"
    sim = ExtSimulation(R, "gosc_goodrate", 9200)
    assert sim.scheme.claim_mode == "fixed"


def test_claims_get_the_teammate_model_value():
    seen = []
    sim = ExtSimulation(R.with_(energy_price=1e-3), "gosc_goodrate_v", 9200)
    build = sim.scheme.build_groups

    def spy(agent, snr, view):
        gs = build(agent, snr, view)
        if agent.target in S.sim_tasks(view, agent):
            for g in gs:
                if g.kind == "INTENT":
                    o = g.options[0]
                    v = o.value / float(sim.channel.success_prob(o.rate, snr, n=o.symbols))
                    t = S.TeamModel(view, agent, R.tom_temperature).intent_voi(agent.target)
                    seen.append(abs(v - max(t, 0.0)))
        return gs
    sim.scheme.build_groups = spy
    sim.run()
    assert seen and max(seen) < 1e-9


@pytest.mark.parametrize("s,kw", [("whittle", dict(energy_price=0.1)), ("aoii", dict(energy_price=0.03)),
                                  ("sem_ra", dict(sem_interval=4)), ("sem_raf", dict(sem_interval=4)),
                                  ("sem_ras", dict(sem_interval=2, filter_eps=1.0))])
def test_no_claims_message_sets(s, kw):
    sim = ExtSimulation(R.with_(**kw), s + "_nc", 9200)
    deliver, bad, n = sim.deliver, [], [0]

    def spy(agent, pkt, t):
        n[0] += 1
        # an intention may be delivered later than it was formed; it must never be the current claim
        if pkt.kind == "INTENT" and pkt.intent in sim.known_tasks(agent) and pkt.created == t:
            bad.append(pkt)
        return deliver(agent, pkt, t)
    sim.deliver = spy
    sim.run()
    assert n[0] > 0 and not bad
    a, b = (run_ext(Q.with_(**kw), x, 9200) for x in (s, s + "_nc"))
    assert a["symbols"] == b["symbols"]                       # search task unchanged
