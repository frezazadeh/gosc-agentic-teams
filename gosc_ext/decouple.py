"""Sequential schedulers that isolate the joint design.

GOSC decides *when* (value > price of delivery) and *how reliably* (value-aware rate)
with one rule.  The comparators below change exactly one of the two decisions and keep
the messages, relevance filter, ToM value, transport and HARQ of GOSC:

  D1 gosc_convrate  value trigger, then the conventional link-adaptation rate
                    (BLER <= 10 %); tuned over eta
  D2 gosc_goodrate  value trigger, then the goodput-maximising rate; tuned over eta
  D3 periodic_uep   periodic trigger (every k slots), then the value-aware rate;
                    tuned over (k, eta)
  D4 aoi_uep        age trigger (oldest unreleased item is A slots old), then the
                    value-aware rate; tuned over (A, eta)

D3/D4: the trigger *releases* everything pending; released messages are transmitted in
every slot until delivered (as the FIFO baselines retransmit), whatever their value.
Confirmations are always released.  The rate maximises V P_s(R) - lambda s(R), lambda
starting at eta and raised if the released messages exceed the slot.  A message whose
net value is not positive (GOSC would stay silent) is sent at the goodput-optimal
option, since by Theorem 1 no transmitted message should use a faster rate.

History: a first version of D3 used lambda = 0 (no tunable cost of protection) and
waited a full period after a failure.  It was an unfairly weak comparator and was
discarded before any result was used (results_r2/decouple_d3_price0_discarded.jsonl).
"""
import math

import numpy as np

from . import schemes as _S
from .schemes import ExtGOSC


class GoodputRateGOSC(ExtGOSC):
    def __init__(self, cfg, channel):
        super().__init__(cfg, channel, use_uep=False, name="gosc_goodrate")

    def _fixed_rates(self, bits, snr_mean):
        """Goodput-optimal rate or, if the packet does not fit into a slot at that
        rate, the lowest higher rate at which it fits (as the conventional ablation)."""
        c = self.cfg
        rates = np.asarray(c.rates, dtype=float)
        good = rates * np.asarray(self.channel.success_prob(rates, snr_mean, n=c.symbols_per_slot))
        r0 = float(rates[int(np.argmax(good))])
        for r in sorted(c.rates):
            if r >= r0 and math.ceil((bits + self.H) / r) <= c.symbols_per_slot:
                return (r,)
        return (r0,)


class TriggeredValueRate(ExtGOSC):
    """External trigger + value-aware rate.  cfg.sem_interval is k (or the age A)."""

    def __init__(self, cfg, channel, trigger, name):
        super().__init__(cfg, channel, name=name)
        self.trigger = trigger

    def _fires(self, agent, t, n_rel):
        k = max(1, int(self.cfg.sem_interval))
        if self.trigger == "periodic":
            return t % k == 0
        born = [r.t for r in agent.pending_records[n_rel:n_rel + 1]]
        if agent.target != getattr(agent, "acked_intent", agent.shared_intent):
            born.append(getattr(agent, "_intent_t", t))
        return bool(born) and t - min(born) + 1 >= k

    def _rate_select(self, groups, snr_mean):
        W = self.cfg.symbols_per_slot

        def good(o):
            ps = float(self.channel.success_prob(o.rate, snr_mean, n=o.symbols))
            return (o.bits - self.H) * ps / o.symbols
        fallback = {id(g): max(g.options, key=good) for g in groups}

        def pick(lam, opts=None):
            out = []
            for g in groups:
                o = max(g.options, key=lambda q: q.value - lam * q.symbols)
                out.append((g, o if o.value - lam * o.symbols > 0 else fallback[id(g)]))
            return out, sum(o.symbols for _, o in out)

        chosen, used = pick(self.price)
        if used <= W:
            return chosen
        hi = max(o.value / o.symbols for g in groups for o in g.options)
        lo, best = self.price, None
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            c, u = pick(mid)
            if u <= W:
                hi, best = mid, c
            else:
                lo = mid
        if best is not None:
            return best
        # still too large: confirmations, intent, then the evidence that fits
        out, left = [], W
        for g, o in pick(hi)[0]:
            fits = [q for q in g.options if q.symbols <= left]
            if fits:
                q = o if o.symbols <= left else max(fits, key=good)
                out.append((g, q))
                left -= q.symbols
        return out

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        n_rel = getattr(agent, "_n_rel", 0)
        if self._fires(agent, t, n_rel):
            n_rel, agent._intent_rel = len(agent.pending_records), True
        held = agent.pending_records[n_rel:]
        agent.pending_records = agent.pending_records[:n_rel]
        groups = self.build_groups(agent, snr_mean, sim)
        if not any(g.kind == "INTENT" for g in groups):
            # nothing to announce: a later change waits for the next trigger
            agent._intent_rel = False
        elif not getattr(agent, "_intent_rel", False):
            groups = [g for g in groups if g.kind != "INTENT"]
        chosen = self._rate_select(groups, snr_mean) if groups else []
        if self.log is not None:
            self.log.append((groups, chosen, self.price, self.cfg.symbols_per_slot))
        res = self.apply(agent, chosen, t, snr_inst, sim)
        agent._n_rel = len(agent.pending_records)
        agent.pending_records = agent.pending_records + held
        return res


_S.EXT_SCHEMES.update({
    "gosc_convrate": lambda c, ch: ExtGOSC(c, ch, use_uep=False, name="gosc_convrate"),
    "gosc_goodrate": GoodputRateGOSC,
    "periodic_uep": lambda c, ch: TriggeredValueRate(c, ch, "periodic", "periodic_uep"),
    "aoi_uep": lambda c, ch: TriggeredValueRate(c, ch, "aoi", "aoi_uep"),
})
