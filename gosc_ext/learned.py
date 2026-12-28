"""Learned scheduler: MAPPO (Yu et al., NeurIPS 2022) trained on the mission objective (3).

Represents learned communication gates (SchedNet, IC3Net, ToM2C's gate): shared decentralised
actor, centralised critic.  In every slot in which an agent has an intent change or evidence
pending, the actor chooses: nothing / intent / evidence / both.  Messages, relevance filter,
goodput-optimal rate, priority of confirmations and retransmissions are those of GOSC, so
only "what and when" is learned.  The price w of a channel use (cfg.energy_price, in slots or
survivors) is an input, so one policy per task covers the trade-off curve.  It does not see
GOSC's value (that would be GOSC plus learning), but the belief change its evidence causes.

Policies: results_r2/learned/{search,rescue}.npz, trained by train_learned.py.
"""
import os

import numpy as np

from gosc.belief import sigmoid
from gosc.messages import evidence_sizes

from . import schemes as _S
from .decouple import GoodputRateGOSC
from .run import OUT
from .schemes import ExtGOSC

N_ACT, N_OBS = 4, 20
ROOT = os.path.join(OUT, "learned")
WRANGE = {"search": (1e-4, 1e-2), "rescue": (1e-5, 1e-3)}       # slots / survivors per channel use


def mlp(w, x):
    h = np.tanh(x @ w[0] + w[1])
    h = np.tanh(h @ w[2] + w[3])
    return h @ w[4] + w[5]


class LearnedGate(ExtGOSC):
    _fixed_rates = GoodputRateGOSC._fixed_rates

    def __init__(self, cfg, channel, path=None, explore=False):
        super().__init__(cfg, channel, use_uep=False, voi_mode="bits", name="learned")
        z = np.load(path or os.path.join(ROOT, f"{cfg.task}.npz"))
        self.w = [z[f"w{i}"] for i in range(6)]
        self.explore, self.dec, self.slots = explore, [], []

    def features(self, agent, t, groups, snr_mean, sim):
        c, g = self.cfg, {q.kind: q.options[0] for q in groups}
        lo, hi = np.log(WRANGE[c.task])
        i, e = g.get("INTENT"), g.get("EVID")
        o = i or e
        p = float(self.channel.success_prob(o.rate, snr_mean, n=o.symbols)) if o else 0.0
        mis = 0.0
        if agent.pending_records:
            live = ~sim.declared.reshape(sim.Lc.shape)
            mis = float(np.abs(sigmoid(sim.Lc + agent.queued_llr) - sigmoid(sim.Lc))[live].sum())
        jump = 1.0
        if agent.target is not None and agent.shared_intent is not None:
            (a, b), (x, y) = divmod(agent.target, c.grid), divmod(agent.shared_intent, c.grid)
            jump = min((abs(a - x) + abs(b - y)) / 20.0, 2.0)
        claim, urg, n_open = 0.0, 0.0, 0.0
        if c.task == "rescue":
            tasks = _S.sim_tasks(sim, agent)
            claim, n_open = float(agent.target in tasks), len(tasks) / 4.0
            if tasks:
                urg = 1.0 / (1.0 + max(min(_deadline(v) for v in tasks.values()) - t, 0) / 50.0)
        # lost/delayed broadcasts: an agent only knows the declarations in its own view
        found = len(sim.located_time) if hasattr(sim, "located_time") else int(sim.declared.sum())
        old = t - agent.pending_records[0].t if agent.pending_records else 0
        return np.array([
            1.0 if i else 0.0, 1.0 if e else 0.0, (i.symbols if i else 0) / 100.0, (e.symbols if e else 0) / 100.0,
            min(len(agent.pending_records) / 20.0, 3.0), min(mis, 3.0), min(old / 30.0, 3.0),
            min((t - getattr(agent, "_last_rx", -1)) / 30.0, 4.0), min((t - getattr(agent, "_intent_t", t)) / 20.0, 3.0),
            jump, 1.0 if agent.shared_intent is None else 0.0, p, (o.rate if o else 0) / 6.0, claim, urg, n_open,
            t / 200.0, c.n_agents / 10.0, found / c.n_victims,
            2.0 * (np.log(max(self.price, 1e-9)) - lo) / (hi - lo) - 1.0], np.float32)

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        if self.explore and (not self.slots or self.slots[-1][0] != t):
            self.slots.append([t, 0, len(sim.located_time), len(getattr(sim, "rescue_done", ()))])
        groups = self.build_groups(agent, snr_mean, sim)
        order = [g for g in groups if g.kind == "CONF"]
        rest = {g.kind: g for g in groups if g.kind != "CONF"}
        if rest:
            x = self.features(agent, t, groups, snr_mean, sim)
            z = mlp(self.w, x)
            for a, need in ((1, "INTENT"), (2, "EVID")):          # impossible actions are masked
                if need not in rest:
                    z[a] = z[3] = -1e9
            pr = np.exp(z - z.max())
            pr /= pr.sum()
            a = int(self.rng.choice(N_ACT, p=pr)) if self.explore else int(np.argmax(pr))
            if self.explore:
                self.dec.append((len(self.slots) - 1, x, a, float(np.log(pr[a] + 1e-12)), z > -1e8))
            order += [rest[k] for k, on in (("INTENT", a in (1, 3)), ("EVID", a in (2, 3))) if on]
        chosen, left = [], self.cfg.symbols_per_slot
        for g in order:
            if g.options[0].symbols <= left:
                chosen.append((g, g.options[0]))
                left -= g.options[0].symbols
        res = self.apply(agent, chosen, t, snr_inst, sim)
        if any(q.kind != "CONF" for q in res.delivered):
            agent._last_rx = t
        if self.explore:
            self.slots[-1][1] += res.symbols
        return res


def _deadline(v):
    return v[0] if isinstance(v, (tuple, list)) else getattr(v, "deadline", v)


_S.EXT_SCHEMES["learned"] = lambda c, ch: LearnedGate(c, ch)
