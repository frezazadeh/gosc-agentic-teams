"""Transfer and held-out objective results of run_s.py (rules fixed in its docstring).

transfer   verdicts of run_transfer.py; Holm over all ratios of a table (40: learned and tom2c).
objective  objective (3) per (setting, weight) on seeds 14000-14099, every scheme at the point it chose
           on seeds 0-99; paired bootstrap of the difference to GOSC, 95%, Holm per competitor over 24.

    python -m gosc_ext.analyze_s
"""
import collections
import json
import os

import numpy as np

from .analyze_decouple import holm
from .run import HEADLINE, OUT
from .run_transfer import COND

ME = "gosc_goodrate_v"
rd = lambda n: [json.loads(x) for x in open(os.path.join(OUT, n))]


def boot(d, i):
    b = d[i].mean(1)
    return np.percentile(b, [2.5, 97.5]).tolist(), min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1e-4)


def transfer(rng):
    from .report_second import cmp
    D, res = collections.defaultdict(dict), {}
    for r in rd("s_transfer.jsonl"):
        D[r["setting"], r["family"]][r["seed"]] = r
    for (st, f), v in D.items():
        if f != ME:
            m = "completion_time" if st.startswith("search") else "saved_fraction"
            g, p = ({k: [x[i][k] for i in sorted(v)] for k in ("symbols", m)} for x in (D[st, ME], v))
            res[f"{st}/{f}"] = cmp(g, p, m, 0.0)
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for k, e in res.items():
        lo, hi = e["dci"]
        v = "tie" if h[k] >= .05 else ("win" if hi >= 0 else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 else "mixed")
        e.update(p_holm=h[k], verdict=v)
        tot[k.split("/")[0], k.split("/")[2], v] += 1
    for f in ("learned", "tom2c"):
        for t in ("search", "rescue"):
            for c in COND:
                if f"{t}/{c}/{f}" in res:
                    e = res[f"{t}/{c}/{f}"]
                    print(f"{f:8s}{t}/{c:8s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) other {e['yp']:.3f} ({e['up']:.0f}) ratio {e['ratio']:.2f} diff {e['diff']:+.3f} [{e['dci'][0]:+.3f},{e['dci'][1]:+.3f}] {e['verdict']}")
    print({"/".join(k): n for k, n in tot.items()})
    return res


def objective(rng):
    ch, D = json.load(open(os.path.join(OUT, "s_objective_points.json"))), collections.defaultdict(dict)
    for r in rd("s_objective.jsonl"):
        y = 8 * (1 - r["saved_fraction"]) if r["setting"].startswith("rescue") else r["completion_time"]
        D[r["setting"], r["scheme"], r["point"]][r["seed"]] = (y, r["symbols"])
    J = {}
    for k, p in ch.items():
        st, f, w = k.split("/")
        x = np.array([D[(st, *p)][s] for s in range(14000, 14100)], float)
        J[st, f, w] = x[:, 0] + float(w) * x[:, 1]
    i, res = rng.integers(0, 100, (10000, 100)), {}
    fam = sorted({f for _, f, _ in J} - {ME})
    for f in fam:
        E = {}
        for (st, g, w), j in J.items():
            if g == f:
                d = j - J[st, ME, w]
                ci, p = boot(d, i)
                E[f"{st}/{w}"] = dict(rel=float(d.mean() / J[st, ME, w].mean()), ci=ci, p=p)
        h = holm({k: e["p"] for k, e in E.items()})
        for k, e in E.items():
            e["sig"] = 0 if not (e["ci"][0] > 0 or e["ci"][1] < 0) else int(np.sign(e["rel"]))
            e["holm"] = e["sig"] if h[k] < .05 else 0
        res[f] = E
        c = lambda q: [sum(e[q] == s for e in E.values()) for s in (1, 0, -1)]
        print(f"{f:16s} GOSC better/undecided/worse {c('sig')}  Holm {c('holm')}  mean {100 * np.mean([e['rel'] for e in E.values()]):+.0f}%  worst for GOSC {min((round(100 * e['rel'], 1), k) for k, e in E.items())}")
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    json.dump(dict(transfer=transfer(rng), objective=objective(rng)), open(os.path.join(OUT, "s_second_summary.json"), "w"), indent=1, default=float)
