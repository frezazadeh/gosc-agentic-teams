"""Deadline-aware message values for the rescue task (training-free; development of 25 Dec 2026).

The main method values a claim at 5 or 0.05 and evidence by the search utility, whatever the
deadlines.  Here both are estimates of  E[survivors saved | deliver] - E[saved | withhold]:

  claim     A claim matters only through teammates j whose next action it changes, from a_j to b_j
            (both predicted with the rescue policy on common knowledge, before / after the message).
              b_j a task  + 1 if b_j would otherwise be lost: nobody else is on it and j, released
                          only when a_j is finished, would reach it too late
              b_j search  + rho * (slots j would have wasted on a_j)
              a_j a task nobody else serves: - 1 (the claim wrongly calls j off)
            rho: survivors found in time per agent-slot of search, from the common belief.
  evidence  search utility times P(an undiscovered survivor can still be saved), i.e. the
            probability that a deadline drawn from the mission's window exceeds t + travel + service.

Confirmations keep strict priority as in every other scheme (the simulator announces a finished
rescue for free, so suppressing confirmations would exploit an artefact).

Seeds: development 9000-9099; final test 10000-10399 (untouched until the method is frozen).
"""
import numpy as np

from gosc.belief import sigmoid
from gosc.rescue import rescue_choice

from . import schemes as _S
from .decouple import GoodputRateGOSC
from .schemes import Option

TRAVEL = 10                                   # typical travel to a new survivor (slots)


def _man(a, s, n):
    x, y = divmod(s, n)
    return abs(a[0] - x) + abs(a[1] - y)


def in_time(cfg, t):
    """P(deadline > t + travel + service | deadline > t) for a survivor not yet discovered."""
    lo, hi, need = cfg.deadline_min, cfg.deadline_max, TRAVEL + cfg.rescue_service
    tail = lambda x: min(1.0, max(0.0, (hi - x) / (hi - lo)))
    return tail(t + need)


def search_rate(cfg, sim, t):
    """Survivors found in time per agent-slot of search, under the common belief."""
    live = ~np.asarray(sim.declared).reshape(sim.Lc.shape)
    dens = float((sigmoid(sim.Lc) * live).sum()) / max(int(live.sum()), 1)
    return (2 * cfg.sense_radius + 1) * dens * cfg.p_detect * in_time(cfg, t)


def claim_gain(sim, agent, tasks):
    c, n, S, t, k, s = sim.cfg, sim.cfg.grid, sim.cfg.rescue_service, sim.t, agent.idx, agent.target
    old, prog, pos = dict(sim.team_intent), sim.rescue_progress, sim.team_pos
    new = {**old, k: s}
    left = lambda q: S - prog.get(q, 0)
    rho, gain = search_rate(c, sim, t), 0.0
    mates = [j for j in range(c.n_agents) if j != k and j in pos]
    a = {j: rescue_choice(c, j, pos[j], t, tasks, {i: g for i, g in old.items() if i != j}, old.get(j), prog, pos) for j in mates}
    b = {j: rescue_choice(c, j, pos[j], t, tasks, {i: g for i, g in new.items() if i != j}, old.get(j), prog, pos) for j in mates}
    busy = lambda q, acts, j: any(acts[i] == q for i in mates if i != j) or q == s      # k serves s in both cases
    for j in mates:
        if a[j] == b[j]:
            continue
        if a[j] is not None:
            helper = min([_man(agent.pos, a[j], n)] if a[j] == s else [_man(pos[j], a[j], n)])
            free = t + helper + left(a[j])                                             # j is released
            if not busy(a[j], b, j):
                gain -= 1.0
        else:
            free = t
        if b[j] is not None:
            late = a[j] is not None and tasks[b[j]] - free - _man(divmod(a[j], n), b[j], n) - left(b[j]) < 0
            if not busy(b[j], a, j) and (late or a[j] is None):
                gain += 1.0
        elif a[j] is not None:
            gain += rho * (free - t)
    return max(gain, 0.0)


class DeadlineGOSC(GoodputRateGOSC):
    claims, decay = "gain", True

    def __init__(self, cfg, channel, claims="gain", decay=True):
        super().__init__(cfg, channel)
        self.claims, self.decay, self.use = claims, decay, {}

    def build_groups(self, agent, snr_mean, sim):
        gs = super().build_groups(agent, snr_mean, sim)
        if self.cfg.task != "rescue":
            return gs
        tasks, out = _S.sim_tasks(sim, agent), []
        for g in gs:
            f = 1.0
            if g.kind == "INTENT" and agent.target in tasks:
                g.claim = True
                if self.claims == "none":
                    continue
                if self.claims == "tom":                       # one value function for every intention
                    from gosc.rescue import claim_value
                    from gosc.voi import TeamModel
                    known = {**sim.open_tasks(), agent.target: tasks[agent.target]}
                    f = max(TeamModel(sim, agent, self.cfg.tom_temperature).intent_voi(agent.target), 0.0) / claim_value(sim, agent, known)
                if self.claims == "gain":
                    from gosc.rescue import claim_value
                    known = {**sim.open_tasks(), agent.target: tasks[agent.target]}
                    f = claim_gain(sim, agent, known) / claim_value(sim, agent, known)
            elif g.kind != "CONF" and self.decay:
                f = in_time(self.cfg, sim.t)
            if f != 1.0:
                g.options = [Option(o.rate, o.bits, o.symbols, o.value * f, o.n_records) for o in g.options]
            out.append(g)
        return out

    def apply(self, agent, chosen, t, snr_inst, sim):
        for g, o in chosen:
            k = "CLAIM" if getattr(g, "claim", False) else g.kind
            self.use[k] = self.use.get(k, 0) + o.symbols
        return super().apply(agent, chosen, t, snr_inst, sim)


for name, kw in {"ad_base": dict(claims="old", decay=False), "ad_noclaim": dict(claims="none", decay=False),
                 "ad_claim": dict(decay=False), "ad_dl": dict(),
                 "ad_tom": dict(claims="tom", decay=False), "ad_tomdl": dict(claims="tom"), "ad_nodl": dict(claims="none")}.items():
    _S.EXT_SCHEMES[name] = lambda c, ch, kw=kw: DeadlineGOSC(c, ch, **kw)


# --------------------------------------------------------------------------
# The same change of message set for the competitors: no rescue claims
# --------------------------------------------------------------------------
from .delay import PublishedTrigger  # noqa: E402
from .schemes import XSemRA, XSemRAF, XSemRAS  # noqa: E402
from gosc.messages import cell_bits  # noqa: E402


class NoClaimTrigger(PublishedTrigger):
    """Whittle / AoII trigger that never announces claims."""

    def build_groups(self, agent, snr_mean, sim):
        claim = self.cfg.task == "rescue" and agent.target in _S.sim_tasks(sim, agent)
        return [g for g in super().build_groups(agent, snr_mean, sim) if not (claim and g.kind == "INTENT")]

    def _index(self, agent, t, p, sim):
        if self.cfg.task != "rescue" or agent.target not in _S.sim_tasks(sim, agent):
            return super()._index(agent, t, p, sim)
        had, old = hasattr(agent, "acked_intent"), getattr(agent, "acked_intent", None)
        agent.acked_intent = agent.target                 # a claim is no staleness
        try:
            return super()._index(agent, t, p, sim)
        finally:
            if had:
                agent.acked_intent = old
            else:
                del agent.acked_intent


def _noclaim(base):
    class NC(base):
        def on_step(self, agent, rec, t, sim):
            n = len(agent.queue)
            super().on_step(agent, rec, t, sim)
            if self.cfg.task != "rescue" or agent.target not in _S.sim_tasks(sim, agent):
                return
            new = [agent.queue.pop() for _ in range(len(agent.queue) - n)][::-1]
            for p in new:
                if p.records:                             # keep the evidence, drop the claimed cell
                    p.intent, p.bits = None, p.bits - cell_bits(self.cfg)
                    agent.queue.append(p)
    return NC


for _k in ("whittle", "aoii"):
    _S.EXT_SCHEMES[_k + "_nc"] = lambda c, ch, k=_k: NoClaimTrigger(c, ch, k)
for _k, _b in (("sem_ra", XSemRA), ("sem_raf", XSemRAF), ("sem_ras", XSemRAS)):
    _S.EXT_SCHEMES[_k + "_nc"] = _noclaim(_b)


# --------------------------------------------------------------------------
# DECISION (25 Dec 2026, on development seeds only): neither the deadline-aware claim value nor the
# deadline discount of evidence helped.  Valuing a claim like every other intention, by the
# teammate model, did, and it removes a hand-set constant.  "<scheme>_v" applies it to GOSC and to
# the four schedulers that replace one of its decisions.
# --------------------------------------------------------------------------
def _uniform(factory):
    def make(c, ch):
        s = factory(c, ch)
        s.claim_mode = "tom"
        return s
    return make


for _k in ("gosc_goodrate", "gosc", "gosc_convrate", "periodic_uep", "aoi_uep"):
    _S.EXT_SCHEMES[_k + "_v"] = _uniform(_S.EXT_SCHEMES[_k])
