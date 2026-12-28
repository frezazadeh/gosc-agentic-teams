"""Further published schedulers and trigger-only controls (26 Dec 2026).

All use GOSC's messages, relevance filter, goodput rate, priority of confirmations and
retransmissions, so that only the decision what/when to send differs.

tom2c     Communication reduction of ToM2C (Wang et al., ICLR 2022, Sec. 3.3, Eq. 6): a link is kept
          iff chi = KL(decision without the message || decision with it) exceeds a threshold tau.
          ToM2C learns this rule from pseudo-labels computed with a learned theory-of-mind network.
          Here chi is computed directly with the teammate model that GOSC uses, i.e. without
          approximation error of a trained gate.  Our uplink reaches the team through a broadcast,
          so a message is sent iff some teammate retains it.  tau is swept.
schednet  SchedNet (Kim et al., ICLR 2019): a shared weight generator maps local observations to a
          weight, and the k agents with the largest weights send everything pending; the reward
          contains no cost of communication.  Agents with nothing to send do not compete.  The
          original schedules in every step; here also every m-th slot.  (k, m) is swept.  Trained by
          train_schednet.py with PPO on the Softmax(k) policy instead of the original DDPG update.
periodic_good_v, aoi_good_v
          like periodic_uep_v and aoi_uep_v, but with GOSC's goodput rate, so that ONLY the trigger
          is replaced.
"""
import os

import numpy as np

from gosc.voi import TeamModel

from . import adaptive  # noqa: F401
from . import schemes as _S
from .decouple import GoodputRateGOSC, TriggeredValueRate
from .learned import ROOT, LearnedGate, mlp

KM = tuple((k, m) for k in (1, 2, 3) for m in (1, 2, 4, 8))
N_SCH = 22


def policy(u, temp):
    m = u.max()
    if m <= 0:
        return np.full(u.size, 1.0 / u.size)
    w = np.exp((u.ravel() - m) / (temp * m))
    return w / w.sum()


def kl(p, q):
    i = p > 0
    return float((p[i] * np.log(p[i] / np.maximum(q[i], 1e-300))).sum())


class ToM2CGate(GoodputRateGOSC):
    claim_mode = "tom"

    def chi(self, agent, group, sim, team):
        """Largest change of a teammate's decision, KL(without || with)."""
        out = 0.0
        if group.kind == "INTENT":
            tgt = divmod(agent.target, self.cfg.grid)
            for j in team.mates:
                if j > agent.idx:                      # only these deconflict against the intention
                    b = team.mass_shared * team.dist[j]
                    out = max(out, kl(policy(b * team.rep_known[j], team.temp),
                                      policy(b * team.others[j] * team._rep_point(tgt), team.temp)))
            return out
        recs = agent.pending_records[:group.options[0].n_records]
        d = np.zeros_like(sim.Lc)
        for r in recs:
            sim.sensor.apply(d, r)
        mass = team.mass_of(sim.Lc + d)
        for j in team.mates:
            rep = team.rep_known[j] if team._uses_intent_of_sender(j) else team.others[j] * team._rep_point(recs[-1].pos)
            out = max(out, kl(policy(team.mass_shared * team.dist[j] * team.rep_known[j], team.temp),
                              policy(mass * team.dist[j] * rep, team.temp)))
        return out

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        groups = self.build_groups(agent, snr_mean, sim)
        order = [g for g in groups if g.kind == "CONF"]
        rest = [g for g in groups if g.kind != "CONF"]
        if rest:
            team = TeamModel(sim, agent, self.cfg.tom_temperature)
            order += [g for g in rest if self.chi(agent, g, sim, team) > self.price]
        return self.apply(agent, fit(order, self.cfg.symbols_per_slot), t, snr_inst, sim)


def fit(groups, left):
    out = []
    for g in groups:
        if g.options[0].symbols <= left:
            out.append((g, g.options[0]))
            left -= g.options[0].symbols
    return out


class SchedNet(LearnedGate):
    """cfg.energy_price is unused; k = cfg.sem_interval % 100, m = cfg.sem_interval // 100."""

    def __init__(self, cfg, channel, path=None, explore=False):
        super().__init__(cfg, channel, path or os.path.join(ROOT, f"schednet_{cfg.task}.npz"), explore)
        self.k, self.m = cfg.sem_interval % 100, max(1, cfg.sem_interval // 100)
        self._t, self._on = None, set()

    def schedule(self, t, sim):
        """Top(k), or Softmax(k) while exploring, over the agents that have something to send."""
        if t % self.m:
            return set()
        X, who = [], []
        for a in sim.agents:
            snr = self.channel.mean_snr(a.pos)
            gs = self.build_groups(a, snr, sim)
            if any(g.kind != "CONF" for g in gs):
                X.append(np.r_[self.features(a, t, gs, snr, sim)[:-1], self.k / 3.0, np.log2(self.m) / 3.0, 1.0].astype(np.float32))
                who.append(a.idx)
        if len(who) <= self.k:
            return set(who)
        X = np.stack(X)
        w = np.array([mlp(self.w, x)[0] for x in X], float)
        if not self.explore:
            return {who[i] for i in np.argsort(-w, kind="stable")[:self.k]}
        pick, lp, free = [], 0.0, np.ones(len(w), bool)
        for _ in range(self.k):
            p = np.where(free, np.exp(w - w[free].max()), 0.0)
            p /= p.sum()
            i = int(self.rng.choice(len(w), p=p))
            lp += float(np.log(p[i]))
            free[i] = False
            pick.append(i)
        self.dec.append((len(self.slots) - 1, X, pick, lp))
        return {who[i] for i in pick}

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        if t != self._t:
            if self.explore:
                self.slots.append([t, 0, len(sim.located_time), len(getattr(sim, "rescue_done", ()))])
            self._t = t
            self._on = self.schedule(t, sim)
        groups = self.build_groups(agent, snr_mean, sim)
        order = [g for g in groups if g.kind == "CONF"]
        if agent.idx in self._on:
            order += [g for k in ("INTENT", "EVID") for g in groups if g.kind == k]
        res = self.apply(agent, fit(order, self.cfg.symbols_per_slot), t, snr_inst, sim)
        if any(q.kind != "CONF" for q in res.delivered):
            agent._last_rx = t
        if self.explore:
            self.slots[-1][1] += res.symbols
        return res


class TriggerOnly(TriggeredValueRate):
    claim_mode = "tom"
    _fixed_rates = GoodputRateGOSC._fixed_rates

    def __init__(self, cfg, channel, trigger, name):
        super().__init__(cfg, channel, trigger, name)
        self.use_uep = False


_S.EXT_SCHEMES.update({
    "tom2c": ToM2CGate, "schednet": SchedNet,
    "periodic_good_v": lambda c, ch: TriggerOnly(c, ch, "periodic", "periodic_good_v"),
    "aoi_good_v": lambda c, ch: TriggerOnly(c, ch, "aoi", "aoi_good_v")})
