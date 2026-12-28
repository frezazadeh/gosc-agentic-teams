"""Where GOSC and the five learned policies spend channel uses.  Development seeds 20000000+ only
(outside every seed used so far; the learned policies were trained on seeds 20000-10^7).

    python -m gosc_ext.diag_gap 60
"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from . import adaptive, learned, run_v, sota  # noqa: F401
from .run import OUT, SETTINGS
from .sim import ExtSimulation
from .validate import point_kw

DEV = 20_000_000


def job(a):
    st, s, p, seed = a
    sim = ExtSimulation(SETTINGS[st].with_(**point_kw(p)), s, seed)
    sch, use = sim.scheme, collections.Counter()
    old = sch.apply

    def apply(agent, chosen, t, snr, view):
        tasks = getattr(view, "open_tasks", dict)() if view.cfg.task == "rescue" else {}
        n = len(agent.pending_records)
        for g, o in chosen:
            k = "CLAIM" if g.kind == "INTENT" and agent.target in tasks else g.kind
            use[k] += o.symbols
            use[k + "#"] += 1
            use["snr" + k] += 10 * np.log10(sim.channel.mean_snr(agent.pos))
            if g.kind == "EVID":
                use["rec"] += o.n_records
        r = old(agent, chosen, t, snr, view)
        use["ok"] += len(r.delivered)
        return r
    sch.apply = apply
    o = sim.run()
    return st, s, o["symbols"], o["completion_time"], o.get("saved_fraction", 0), dict(use)


if __name__ == "__main__":
    n = int(sys.argv[1])
    F, G = (json.load(open(os.path.join(OUT, f))) for f in ("s_frozen.json", "s_runs_frozen.json"))
    pts = {(st, "gosc_goodrate_v"[: None if st[0] == "r" else -2]): F[f"{st}/gosc_goodrate_v"][1] for st in SETTINGS if f"{st}/gosc_goodrate_v" in F}
    for st in {k[0] for k in pts}:
        s, p, _ = F[f"{st}/learned"]
        pts[st, s] = p
    pts.update({tuple(k.split("/")): v for k, v in G.items()})
    D = collections.defaultdict(list)
    with Pool(7) as pool:
        for st, s, *r in pool.imap_unordered(job, [(*k, p, DEV + i) for i in range(n) for k, p in pts.items()], chunksize=2):
            D[st, s].append(r)
    for (st, s), R in sorted(D.items()):
        u = collections.Counter()
        for r in R:
            u.update(r[3])
        a = lambda k: u[k] / n
        kinds = " ".join(f"{k} {a(k):5.0f}/{a(k + '#'):4.1f}tx@{u['snr' + k] / max(u[k + '#'], 1):4.1f}dB" for k in ("CONF", "CLAIM", "INTENT", "EVID"))
        print(f"{st:16s} {s[:14]:14s} {pts[st, s]:12s} uses {np.mean([r[0] for r in R]):6.0f} time {np.mean([r[1] for r in R]):5.1f} saved {np.mean([r[2] for r in R]):.3f} | {kinds} rec/tx {u['rec'] / max(u['EVID#'], 1):.1f}")
