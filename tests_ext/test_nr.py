import numpy as np
import pytest
from gosc_ext import nr
from gosc_ext.run import SETTINGS
from gosc_ext.sim import ExtSimulation, run_ext


@pytest.mark.parametrize("scheme", ("nr_gosc", "nr_gosc_b0.9", "nr_sem_ra", "nr_sem_raf", "nr_sem_ras"))
@pytest.mark.parametrize("st", ("search-W100", "rescue-snr-5"))
def test_whole_resource_blocks_and_one_block_per_slot(scheme, st):
    cfg = SETTINGS[st].with_(symbols_per_slot=2 * nr.RB, overhead_bits=32, sem_interval=2, energy_price=1e-5,
                             **({"filter_eps": 0.1} if scheme == "nr_sem_ras" else {}))
    o = run_ext(cfg, scheme, 1)
    assert o["symbols"] % nr.RB == 0 and nr.RB * o["ul_tx"] <= o["symbols"] <= 2 * nr.RB * o["ul_tx"]
    assert o["ul_overhead_bits"] == 32 * o["ul_tx"] and o["found"] > 0


def test_price_reduces_use():
    c = SETTINGS["search-W100"].with_(symbols_per_slot=nr.RB, overhead_bits=32)
    u = [np.mean([run_ext(c.with_(energy_price=e), "nr_gosc", s)["symbols"] for s in range(2)]) for e in (1e-6, 1e-4)]
    assert u[0] > u[1] > 0


def test_queue_is_conserved():
    """Records leave the queue only when their block is decoded."""
    sim = ExtSimulation(SETTINGS["search-W100"].with_(symbols_per_slot=nr.RB, overhead_bits=32), "nr_gosc", 0)
    orig, bad = sim.scheme.transmit, []

    def tx(agent, t, *a):
        n = len(agent.pending_records)
        r = orig(agent, t, *a)
        d = sum(len(p.records) for p in r.delivered if p.kind == "EVID") if r.delivered else 0
        bad.append(n - len(agent.pending_records) != d)
        return r
    sim.scheme.transmit = tx
    sim.run()
    assert not any(bad)
