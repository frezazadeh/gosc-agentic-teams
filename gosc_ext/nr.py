"""NR resource granularity.  Every transmission of an agent is ONE
transport block that multiplexes its messages, carries H overhead bits once and occupies
whole resource blocks of 156 data resource elements (3GPP TS 38.214 per-PRB cap).

GOSC picks the (rate, number of RBs) with the largest P_s(R) * (value of the messages that
fit) - eta * 156 n, or stays silent.  The periodic family keeps its goodput rate but, once
the number of RBs is fixed, drops to the lowest rate at which the block still fits, so
padding is never wasted.  Requests/BSRs are not charged (this favours frequent senders).
"""
import math

from gosc.messages import evidence_sizes
from gosc.schemes import (Group, Option, SemanticRateAware, SemanticRateAwareFiltered,
                          SemanticRateAwareSuppress, TxResult)
from gosc.voi import TeamModel

from . import schemes as _S
from .delay import BETAS, rescale
from .schemes import ExtGOSC, _fifo

RB = 156


class NRGosc(ExtGOSC):
    def __init__(self, cfg, channel, beta=0.0):
        super().__init__(cfg, channel, name=f"nr_gosc_b{beta}" if beta else "nr_gosc")
        self.beta = beta

    def _options(self, bits, value, rates, snr_mean, n_records=0):
        return [Option(0.0, bits, 1, value, n_records)]     # raw value, rate chosen per block

    def transmit(self, agent, t, snr_mean, snr_inst, sim):
        recs, agent.pending_records = agent.pending_records, []
        items = [(g, g.options[0]) for g in self.build_groups(agent, snr_mean, sim)]
        agent.pending_records = recs
        if not items and not recs:
            return TxResult([])
        sizes = evidence_sizes(recs, self.cfg) if recs else []
        cand = []
        for n in range(1, self.cfg.symbols_per_slot // RB + 1):
            for r in self.cfg.rates:
                left, inc = int(RB * n * r) - self.H, []
                for g, o in items:
                    if o.bits <= left:
                        inc.append((g, o))
                        left -= o.bits
                k = sum(s <= left for s in sizes)
                if inc or k:
                    cand.append((n, r, inc, k))
        ks = sorted({c[3] for c in cand if c[3]})
        team = TeamModel(sim, agent, self.cfg.tom_temperature) if ks else None
        ev = self.evidence_voi(sim, recs, ks, team) if ks else {}
        val = [sum(o.value for _, o in inc) + ev.get(k, 0.0) for _, _, inc, k in cand]
        opts = [Option(r, 0, RB * n, v * float(self.channel.success_prob(r, snr_mean, n=RB * n)))
                for v, (n, r, _, _) in zip(val, cand)]
        opts = rescale(opts, max(val, default=0.0), self.price, self.beta)   # delay-aware value
        net = [o.value - self.price * o.symbols for o in opts]
        i = max(range(len(net)), key=net.__getitem__, default=None)
        if i is None or net[i] <= 0:
            return TxResult([])
        n, r, inc, k = cand[i]
        sel = [(g, Option(r, o.bits + self.H, 0, 0.0)) for g, o in inc]
        if k:
            sel.append((Group("EVID", []), Option(r, sizes[k - 1] + self.H, 0, 0.0, k)))
        n_tx = self.n_tx
        res = self.apply(agent, sel, t, snr_inst, sim)       # one fading block: all or nothing
        self.n_tx = n_tx + 1
        res.symbols, res.bits = RB * n, res.bits - self.H * (len(sel) - 1)
        return res


class NRFifo:
    def transmit(self, agent, t, snr_mean, snr_inst, sim, W=None):
        W, H = self.cfg.symbols_per_slot, self.cfg.overhead_bits
        backlog = self.backlog(agent, t, sim)
        rate = self.rate_for(snr_mean, W) if backlog else None
        if rate is None or int(W * rate) - H <= 0:
            return TxResult([])
        use = min(int(W * rate) - H, backlog)
        n = math.ceil((use + H) / (RB * rate))
        rate = min(float(r) for r in self.channel.rates if int(RB * n * r) >= use + H)
        res = TxResult([], symbols=RB * n, bits=use + H)
        self.n_tx += 1
        if not self.channel.decodes(rate, snr_inst, n=res.symbols):
            return res
        for q in (agent.prio, agent.queue):
            while q and use > 0:
                p = q[0]
                take = min(p.bits - p.sent, use)
                p.sent += take
                use -= take
                if p.sent == p.bits:
                    res.delivered.append(q.popleft())
        if isinstance(self, SemanticRateAwareFiltered):
            for p in res.delivered:
                for r in p.records:
                    sim.sensor.apply(agent.queued_llr, r, sign=-1.0)
        return res


def _nr(base):
    b = _fifo(base, aware=True)
    return type("NR" + base.__name__, (NRFifo, b), {})


_S.EXT_SCHEMES.update({"nr_gosc": NRGosc, "nr_sem_ra": _nr(SemanticRateAware),
                       "nr_sem_raf": _nr(SemanticRateAwareFiltered),
                       "nr_sem_ras": _nr(SemanticRateAwareSuppress)})
for _b in BETAS:
    _S.EXT_SCHEMES[f"nr_gosc_b{_b}"] = lambda c, ch, b=_b: NRGosc(c, ch, b)
