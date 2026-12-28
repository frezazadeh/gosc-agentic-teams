"""Joint (GOSC) versus sequential schedulers on matched frontiers.  Written before the
campaign finished; the method is not to be changed after seeing the results.

Primary   cost ratio (comparator / GOSC) at the common target on the evaluation-seed
          frontiers: Pareto front of the mean (cost, outcome) points, outcome
          interpolated linearly in log cost.  >1: the joint design is cheaper.
Secondary mean outcome difference at matched cost, averaged over the common log-cost
          range (positive: joint better), and the frozen points on fresh seeds.
Paired bootstrap over seeds (common resamples), Holm over settings x comparators.
Comparators have at least as many tuning points as GOSC, which favours them.
"""
import json
import os

import numpy as np

from .run import HEADLINE, OUT
from .run_decouple import ALL, load
from .validate import reference

COMP = ALL[1:]
B = 2000


def table(rows, st, metric):
    out = {}
    for sch in ALL:
        pts = {}
        for r in rows:
            if r["setting"] == st and r["scheme"] == sch:
                pts.setdefault(r["point"], {})[r["seed"]] = (r["symbols"], r[metric])
        pts = {p: v for p, v in pts.items() if len(v) >= 100}
        out[sch] = np.array([[v[s] for s in range(100)] for v in pts.values()], float)  # P x S x 2
    return out


def front(cost, y):
    """Pareto front; y is 'larger is better'."""
    o = np.lexsort((-y, cost))
    c, z = cost[o], y[o]
    keep = z > np.r_[-np.inf, np.maximum.accumulate(z)[:-1]]
    return np.log(c[keep]), z[keep]


def cost_at(f, target):
    c, y = f
    if y[-1] < target:
        return np.nan
    return c[0] if y[0] >= target else float(np.interp(target, y, c))


def mean_gap(fa, fb):
    lo, hi = max(fa[0][0], fb[0][0]), min(fa[0][-1], fb[0][-1])
    if hi <= lo:
        return np.nan
    g = np.linspace(lo, hi, 60)
    return float(np.mean(np.interp(g, *fa) - np.interp(g, *fb)))


def ci(b):
    b = b[np.isfinite(b)]
    if len(b) < 0.9 * B:
        return None, None
    return [float(v) for v in np.percentile(b, [2.5, 97.5])], float(min(1, 2 * min(np.mean(b <= 0), np.mean(b >= 0)) + 1 / B))


def holm(ps):
    o = sorted((p, k) for k, p in ps.items())
    out, run = {}, 0.0
    for i, (p, k) in enumerate(o):
        run = max(run, min(1.0, (len(o) - i) * p))
        out[k] = run
    return out


def main():
    rows, rng = load(), np.random.default_rng(1)
    res, P1, P2 = {}, {}, {}
    vp = os.path.join(OUT, "validate_decouple.json")
    val = json.load(open(vp)) if os.path.exists(vp) else {}
    for st in HEADLINE:
        metric, target = reference(st)
        sgn = -1.0 if metric == "completion_time" else 1.0
        T = table(rows, st, metric)
        W = np.vstack([np.full(100, 0.01), rng.multinomial(100, np.full(100, 0.01), size=B) / 100])
        F = {s: [front(c, y) for c, y in zip((a[:, :, 0] @ W.T).T, sgn * (a[:, :, 1] @ W.T).T)] for s, a in T.items()}
        C = {s: np.array([cost_at(f, sgn * target) for f in F[s]]) for s in ALL}
        res[st] = {"cost_at_target": {s: float(np.exp(C[s][0])) for s in ALL}}
        for s in COMP:
            lr = C[s] - C["gosc"]
            gap = np.array([mean_gap(a, b) for a, b in zip(F["gosc"], F[s])])
            (cr, p1), (cg, p2) = ci(lr[1:]), ci(gap[1:])
            e = dict(ratio=float(np.exp(lr[0])), ratio_ci=None if cr is None else [float(np.exp(v)) for v in cr],
                     gap=float(gap[0]), gap_ci=cg)
            P1[st, s], P2[st, s] = (1.0 if p1 is None else p1), (1.0 if p2 is None else p2)
            v = val.get(st, {})
            if v.get("gosc") and v.get(s):
                a, b = v["gosc"], v[s]
                i = rng.integers(0, 100, (B, 100))
                ca, cb = np.array(a["symbols"], float), np.array(b["symbols"], float)
                d = sgn * (np.array(a[metric], float) - np.array(b[metric], float))
                meets = lambda q: bool(sgn * np.mean(q[metric]) >= sgn * target)
                e["fresh"] = dict(points=[a["point"], b["point"]], meets=[meets(a), meets(b)],
                                  outcome=[float(np.mean(a[metric])), float(np.mean(b[metric]))],
                                  ratio=float(cb.mean() / ca.mean()),
                                  ratio_ci=np.percentile(cb[i].mean(1) / ca[i].mean(1), [2.5, 97.5]).tolist(),
                                  diff=float(d.mean()), diff_ci=np.percentile(d[i].mean(1), [2.5, 97.5]).tolist())
            res[st][s] = e
    h1, h2 = holm(P1), holm(P2)
    f = lambda v, c: f"{v:6.2f} " + ("[ -- ]" if c is None else f"[{c[0]:.2f}, {c[1]:.2f}]")
    for st in HEADLINE:
        print(st, {k: round(v) if np.isfinite(v) else None for k, v in res[st]["cost_at_target"].items()})
        for s in COMP:
            e = res[st][s]
            e["p_holm"], e["p_gap_holm"] = h1[st, s], h2[st, s]
            print(f"   {s:14s} ratio {f(e['ratio'], e['ratio_ci'])} pH={h1[st, s]:.3f} | gap {f(e['gap'], e['gap_ci'])} pH={h2[st, s]:.3f}")
            if "fresh" in e:
                q = e["fresh"]
                print(f"   {'':14s} fresh {f(q['ratio'], q['ratio_ci'])} diff {f(q['diff'], q['diff_ci'])} meets {q['meets']} {q['points']}")
    json.dump(res, open(os.path.join(OUT, "decouple_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
