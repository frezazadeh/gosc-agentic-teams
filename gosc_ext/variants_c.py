"""One decision of GOSC (gosc_w0.03, confirm.py) replaced at a time, and GOSC with NR resource blocks.

  c_conv          rate: highest rate with at most 10% block errors, for every message
  c_joint         rate: the joint rule (beta = 0) over all rates, for every message
  c_per<kappa>    trigger of intentions and evidence: periodic release every k slots, goodput rate
  c_age<kappa>    trigger of intentions and evidence: release by age, goodput rate
  gosc_wnow       trigger of confirmations: at once (GOSC's rate and accounting)
  nr_gosc_c       GOSC with whole resource blocks (nr.py)
All use GOSC's confirmation values and strict accounting; the triggers have no price, so their confirmations are
sent when their cost falls below kappa channel uses per slot of waiting, kappa = w / eta of GOSC's frozen point.
"""
import math

from . import confirm, nr, sota  # noqa: F401
from . import schemes as _S
from .confirm import ConfirmGOSC, ConfirmLearned
from .schemes import ExtGOSC, Option

W = 0.03


class Priced:
    """Rescales the confirmation options of the base scheme to GOSC's confirmation value; rates stay the base's."""
    strict, claim_mode, w, urgent = True, "tom", W, True
    conf_value = ConfirmGOSC.conf_value

    def build_groups(self, agent, snr_mean, sim):
        out = super().build_groups(agent, snr_mean, sim)
        for g in out:
            if g.kind == "CONF":
                q = self.conf_value(agent, g.cell, sim) / self.cfg.confirm_value
                g.options = [Option(o.rate, o.bits, o.symbols, o.value * q, o.n_records) for o in g.options]
        return out


class Conv(Priced, ExtGOSC):
    pass


class NR(Priced, nr.NRGosc):
    def settle_cost(self, snr):
        """Expected channel uses of an open report: whole blocks, as every other transmission."""
        from gosc.messages import confirm_bits
        b, c = confirm_bits(self.cfg) + self.H, []
        for r in self.cfg.rates:
            n = math.ceil(b / (nr.RB * r))
            if nr.RB * n <= self.cfg.symbols_per_slot:
                c.append(nr.RB * n / max(float(self.channel.success_prob(float(r), snr, n=nr.RB * n)), 1e-300))
        return min(c)


class Trigger(sota.TriggerOnly):
    strict = True
    claim_mode = "tom"

    def __init__(self, cfg, channel, trigger, name, kappa):
        super().__init__(cfg, channel, trigger, name)
        self.kappa = kappa

    def build_groups(self, agent, snr_mean, sim):
        out, born = [], agent.__dict__.setdefault("_conf_t", {})
        for g in super().build_groups(agent, snr_mean, sim):
            if g.kind == "CONF":
                age = sim.t - born.setdefault(g.cell, sim.t)
                cost, r, s, p = confirm.delivery_cost(self.channel, g.options[0].bits, snr_mean, self.cfg.symbols_per_slot)
                wait = self.cfg.task == "rescue" and not (g.cell in _S.sim_tasks(sim, agent) and agent.target != g.cell)
                if wait and cost >= self.kappa * age:
                    continue
                g.options = [Option(r, g.options[0].bits, s, self.cfg.confirm_value * p, 0)]
            out.append(g)
        return out


_S.EXT_SCHEMES["c_conv"] = lambda c, ch: Conv(c, ch, use_uep=False, name="c_conv")
_S.EXT_SCHEMES["c_joint"] = lambda c, ch: Conv(c, ch, name="c_joint")
_S.EXT_SCHEMES["nr_gosc_c"] = NR
for _k in ("3.9", "6.59"):
    _S.EXT_SCHEMES[f"c_per{_k}"] = lambda c, ch, k=float(_k): Trigger(c, ch, "periodic", "c_per", k)
    _S.EXT_SCHEMES[f"c_age{_k}"] = lambda c, ch, k=float(_k): Trigger(c, ch, "aoi", "c_age", k)
