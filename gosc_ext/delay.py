"""Delay-aware GOSC and published triggers (added after the joint-versus-sequential result).

Why: the per-slot surrogate credits a failed message with nothing, although HARQ keeps it
queued.  If a pending message keeps a fraction beta of its worth per slot, its worth J under
the policy "send option o until delivered" satisfies, with v_o = V_o P_o the expected value,
q_o = v_o / V_max the expected delivered fraction of the queue and s_o the channel uses,

    J = v_o - eta s_o + beta (1 - q_o) J   =>   J = max_o (v_o - eta s_o) / (1 - beta (1 - q_o)),

and the gain of sending o now over waiting one slot is psi v_o - eta s_o with
psi = 1 - beta J / V_max.  The scheduler is unchanged; only the values are scaled by psi.
  * J > 0 iff some v_o > eta s_o: the send threshold of Theorem 1 does not depend on beta.
  * beta = 0 is the original GOSC; beta -> 1 minimises s_o / v_o, i.e. for a single message
    the goodput-optimal rate (the sequential comparator D2) is the limit of the rule.
beta is chosen on calibration seeds only (run_delay.py).

Published triggers, same messages / filter / goodput rate / retransmission as D2:
  whittle   send when the Whittle index of the age of information, (p/2) h (h + 2/p - 1)
            (Kadota et al., 2018), exceeds price x channel uses
  aoii      send when p x (slots since the mismatch began) x (size of the mismatch)
            (Maatouk et al., 2020) exceeds price x channel uses
"""
import numpy as np

from gosc.belief import sigmoid
from gosc.schemes import Option

from . import schemes as _S
from .decouple import GoodputRateGOSC
from .schemes import ExtGOSC

BETAS = (0.5, 0.9, 0.99)


def rescale(options, value_max, price, beta):
    """Options with values psi v_o (see module docstring); unchanged if nothing is worth sending."""
    if value_max <= 0 or beta <= 0:
        return options
    J = max((o.value - price * o.symbols) / (1 - beta * (1 - min(1.0, o.value / value_max))) for o in options)
    if J <= 0:
        return options
    psi = 1 - beta * J / value_max
    return [Option(o.rate, o.bits, o.symbols, psi * o.value, o.n_records) for o in options]


class DelayGOSC(ExtGOSC):
    def __init__(self, cfg, channel, beta, **kw):
        super().__init__(cfg, channel, **kw)
        self.beta = beta

    def build_groups(self, agent, snr_mean, sim):
        groups = super().build_groups(agent, snr_mean, sim)
        for g in groups:
            vmax = max(o.value / max(float(self.channel.success_prob(o.rate, snr_mean, n=o.symbols)), 1e-300)
                       for o in g.options)
            g.options = rescale(g.options, vmax, self.price, self.beta)
        return groups


class PublishedTrigger(GoodputRateGOSC):
    """Everything pending is released when the index pays for its channel uses."""

    def __init__(self, cfg, channel, kind):
        super().__init__(cfg, channel)
        self.kind = self.name = kind

    def _index(self, agent, t, p, sim):
        h = t - getattr(agent, "_last_rx", -1)
        if self.kind == "whittle":
            return 0.5 * p * h * (h + 2.0 / p - 1.0)
        live = ~sim.declared.reshape(sim.Lc.shape)
        g = float(np.abs(sigmoid(sim.Lc + agent.queued_llr) - sigmoid(sim.Lc))[live].sum())
        if agent.target is not None and agent.target != getattr(agent, "acked_intent", agent.shared_intent):
            g += self.cfg.intent_value
        if g <= 0:
            agent._mm = None
            return 0.0
        if getattr(agent, "_mm", None) is None:
            agent._mm = t
        return p * (t - agent._mm + 1) * g

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        W = self.cfg.symbols_per_slot
        groups = self.build_groups(agent, snr_mean, sim)
        conf = [g for g in groups if g.kind == "CONF"]
        rest = [g for g in groups if g.kind != "CONF"]
        chosen, left = [], W
        for g in conf:                                   # strict priority, as in all schemes
            if g.options[0].symbols <= left:
                chosen.append((g, g.options[0]))
                left -= g.options[0].symbols
        if rest:
            s = sum(g.options[0].symbols for g in rest)
            p = max(float(self.channel.success_prob(rest[0].options[0].rate, snr_mean, n=rest[0].options[0].symbols)), 1e-9)
            if self._index(agent, t, p, sim) > self.price * s:
                for g in rest:
                    if g.options[0].symbols <= left:
                        chosen.append((g, g.options[0]))
                        left -= g.options[0].symbols
        res = self.apply(agent, chosen, t, snr_inst, sim)
        if any(q.kind != "CONF" for q in res.delivered):
            agent._last_rx, agent._mm = t, None
        return res


for _b in BETAS:
    _S.EXT_SCHEMES[f"gosc_b{_b}"] = lambda c, ch, b=_b: DelayGOSC(c, ch, b, name=f"gosc_b{b}")
for _k in ("whittle", "aoii"):
    _S.EXT_SCHEMES[_k] = lambda c, ch, k=_k: PublishedTrigger(c, ch, k)
