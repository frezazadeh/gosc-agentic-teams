import numpy as np
import pytest
from gosc.schemes import Option, lagrangian_select, Group
from gosc_ext import delay
from gosc_ext.run import SETTINGS
from gosc_ext.schemes import EXT_SCHEMES
from gosc_ext.sim import ExtSimulation, run_ext

R = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6)


def opts(V, snr, bits=18):
    return [Option(r, bits, int(np.ceil(bits / r)), V * np.exp(-(2 ** r - 1) / snr)) for r in R]


def best(o, eta):
    b = max(o, key=lambda q: q.value - eta * q.symbols)
    return b if b.value > eta * b.symbols else None


def test_threshold_unchanged_rates_between_and_monotone():
    rng, eta = np.random.default_rng(0), 1e-3
    for _ in range(500):
        snr = 10 ** rng.uniform(-1, 2)
        dens = max(o.value / o.symbols for o in opts(1.0, snr))
        gp = [o.rate for o in opts(1.0, snr) if o.value / o.symbols >= dens * (1 - 1e-12)]
        last = {b: 99 for b in (0.5, 0.9, 0.99, 0.999999)}
        for V in np.geomspace(1e-4, 10, 25):
            o0 = best(opts(V, snr), eta)
            prev = o0.rate if o0 else None
            for b in last:
                o = best(delay.rescale(opts(V, snr), V, eta, b), eta)
                assert (o is None) == (o0 is None)
                if o:
                    assert o.rate >= prev - 1e-12          # less protection as beta grows
                    assert o.rate <= last[b] + 1e-12       # Theorem 1(ii) still holds in V
                    prev = last[b] = o.rate
            if o0 and V > 2 * eta / dens:
                assert best(delay.rescale(opts(V, snr), V, eta, 0.999999), eta).rate in gp


def test_J_is_the_value_of_persisting():
    """Monte Carlo of 'send this option until delivered' reproduces J."""
    V, eta, b, snr = 0.05, 1e-3, 0.9, 3.0
    o = opts(V, snr)
    vals = [(q.value - eta * q.symbols) / (1 - b * (1 - q.value / V)) for q in o]
    q = o[int(np.argmax(vals))]
    k = np.random.default_rng(1).geometric(q.value / V, 400000)
    sim = np.mean(b ** (k - 1) * V - eta * q.symbols * (1 - b ** k) / (1 - b))
    assert abs(sim - max(vals)) < 2e-4


def test_beta_zero_is_gosc(monkeypatch):
    monkeypatch.setitem(EXT_SCHEMES, "b0", lambda c, ch: delay.DelayGOSC(c, ch, 0.0, name="b0"))
    o = run_ext(SETTINGS["search-W100"], "b0", 0)
    assert (o["completion_time"], o["symbols"], o["bits"]) == (122, 13304, 17186)


@pytest.mark.parametrize("scheme", ("gosc_b0.9", "whittle", "aoii"))
def test_budget_and_price(scheme):
    use = []
    for e in (1e-5, 3e-2):
        sim = ExtSimulation(SETTINGS["rescue-W50"].with_(energy_price=e), scheme, 1001)
        orig, n = sim.scheme.transmit, []

        def tx(a, *r):
            res = orig(a, *r)
            n.append(res.symbols)
            return res
        sim.scheme.transmit = tx
        sim.run()
        assert max(n) <= 50
        use.append(sum(n))
    assert use[0] > use[1] > 0
