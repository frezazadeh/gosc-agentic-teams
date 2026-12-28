"""Value-priced confirmations (development started 27 Dec 2026, seeds 20000000+ only).

Finding (diag_gap.py): in the rescue task about 90% of GOSC's channel uses are confirmations, which
every scheme sends at once, whatever the link.  Here they follow the rule of all other messages,
send iff V P > eta s, with
    V = v_C                 if the finder does not serve the survivor itself (a teammate is needed)
    V = w * (slots waited)  otherwise: teammates only waste some search effort until they know
so that the report goes out when the link has become cheap enough for the time it has waited.

STRICT ACCOUNTING.  The simulator announces a finished rescue to everybody for free.  Waiting would
exploit that, so for schemes with `strict = True` ExtSimulation (i) makes no such announcement and
(ii) charges every report that is still open when the mission ends, at the expected cost from
the final position or, if cheaper, from 100 m (a drone that must report flies back into coverage; charging the
final position alone gave corners at -5 dB thousands of uses per report).  Competitors keep
the free announcement, which can only favour them.
"""
import math

import numpy as np

from . import adaptive  # noqa: F401
from . import schemes as _S
from .decouple import GoodputRateGOSC
from .schemes import Option


def delivery_cost(ch, bits, snr, W):
    """(expected channel uses until delivery, rate, symbols, P) of the efficient rate of Theorem 1."""
    best = None
    for r in ch.rates:
        s = math.ceil(bits / r)
        if s <= W:
            p = max(float(ch.success_prob(float(r), snr, n=s)), 1e-300)
            if best is None or s / p < best[0]:
                best = (s / p, float(r), s, p)
    return best


class ConfirmGOSC(GoodputRateGOSC):
    strict, claim_mode = True, "tom"

    def __init__(self, cfg, channel, w=0.01, urgent=True, base=None):
        super().__init__(cfg, channel)
        self.w, self.urgent = w, urgent

    def conf_value(self, agent, cell, sim):
        born = agent.__dict__.setdefault("_conf_t", {})
        age = sim.t - born.setdefault(cell, sim.t)
        if self.cfg.task != "rescue":
            return self.cfg.confirm_value
        if self.urgent and cell in _S.sim_tasks(sim, agent) and agent.target != cell:
            return self.cfg.confirm_value
        return min(self.w * age, self.cfg.confirm_value)

    def build_groups(self, agent, snr_mean, sim):
        out = []
        for g in super().build_groups(agent, snr_mean, sim):
            if g.kind == "CONF":
                V = self.conf_value(agent, g.cell, sim)
                _, r, s, p = delivery_cost(self.channel, g.options[0].bits, snr_mean, self.cfg.symbols_per_slot)
                g.options = [Option(r, g.options[0].bits, s, V * p, 0)]
            out.append(g)
        return out


for _w in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
    _S.EXT_SCHEMES[f"gosc_w{_w}"] = lambda c, ch, w=_w: ConfirmGOSC(c, ch, w)
_S.EXT_SCHEMES["gosc_wnow"] = lambda c, ch: ConfirmGOSC(c, ch, 1e9)      # at once, but strict accounting and exact rate


class ExactRateGOSC(ConfirmGOSC):
    """Also intents and evidence at the efficient rate for their integer packet size (Theorem 1)."""

    def _fixed_rates(self, bits, snr_mean):
        c = delivery_cost(self.channel, bits + self.H, snr_mean, self.cfg.symbols_per_slot)
        return (c[1],) if c else super()._fixed_rates(bits, snr_mean)


for _w in (0.003, 0.01, 0.03, 0.1, 0.3):
    _S.EXT_SCHEMES[f"gosc_x{_w}"] = lambda c, ch, w=_w: ExactRateGOSC(c, ch, w)
    _S.EXT_SCHEMES.setdefault(f"gosc_w{_w}", lambda c, ch, w=_w: ConfirmGOSC(c, ch, w))


# The same confirmation rule and accounting for the learned scheduler, so that a difference to it cannot
# come from an option it was not given.  kappa = w / eta: channel uses accepted per slot of waiting.
from .learned import ROOT, LearnedGate  # noqa: E402
import os  # noqa: E402


class ConfirmLearned(LearnedGate):
    strict = True

    def __init__(self, cfg, channel, path, kappa):
        super().__init__(cfg, channel, path)
        self.kappa = kappa

    def build_groups(self, agent, snr_mean, sim):
        out, born = [], agent.__dict__.setdefault("_conf_t", {})
        for g in super().build_groups(agent, snr_mean, sim):
            if g.kind == "CONF":
                age = sim.t - born.setdefault(g.cell, sim.t)
                cost, r, s, p = delivery_cost(self.channel, g.options[0].bits, snr_mean, self.cfg.symbols_per_slot)
                wait = self.cfg.task == "rescue" and not (g.cell in _S.sim_tasks(sim, agent) and agent.target != g.cell)
                if wait and cost >= self.kappa * age:
                    continue
                g.options = [Option(r, g.options[0].bits, s, self.cfg.confirm_value * p, 0)]
            out.append(g)
        return out


for _r in range(5):
    for _k in (0.5, 1.0, 2.0, 5.0):
        _S.EXT_SCHEMES[f"learnedc{_k}_s{_r}"] = lambda c, ch, r=_r, k=_k: ConfirmLearned(c, ch, os.path.join(ROOT, f"{c.task}_s{r}_best.npz"), k)
