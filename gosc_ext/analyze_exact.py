"""Exactness of x(lambda) alone and of the complete Algorithm 1
(with the greedy fill), against the exact multiple-choice knapsack optimum obtained by
dynamic programming, in both tasks.

    python -m gosc_ext.analyze_exact [--seeds 15] [--workers 2]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import adaptive, decouple  # noqa: F401
from .analyze_theory import lagrangian
from .run import OUT, SETTINGS
from .sim import ExtSimulation

CELLS = ("search-W100", "search-W50", "rescue-W100", "rescue-W50", "rescue-snr-5")


def optimum(groups, W, price):
    """Exact optimum of the per-slot problem: DP over the integer channel uses."""
    f = np.zeros(W + 1)
    for g in groups:
        new = f.copy()
        for o in g.options:
            if o.symbols <= W:
                np.maximum(new[o.symbols:], f[:W + 1 - o.symbols] + o.value - price * o.symbols,
                           out=new[o.symbols:])
        f = new
    return float(f[-1])


def run(a):
    cell, seed, scheme = a
    sim = ExtSimulation(SETTINGS[cell], scheme, seed)
    sim.scheme.log = []
    sim.run()
    J = lambda x, p: sum(o.value - p * o.symbols for _, o in x)
    out = []
    for groups, chosen, price, W in sim.scheme.log:
        if not groups:
            continue
        full, lam, xl, sl, binding = lagrangian(groups, W, price)
        assert [(id(g), id(o)) for g, o in full] == [(id(g), id(o)) for g, o in chosen]
        opt, jx, jf = optimum(groups, W, price), J(xl, price), J(chosen, price)
        assert jx <= jf + 1e-12 and jf <= opt + 1e-9            # the fill never lowers the value
        assert opt <= jx + (lam - price) * (W - sl) + 1e-9      # Theorem 2(ii)
        th = [min(price * o.symbols / o.value if o.value > 0 else np.inf for o in g.options)
              for g in groups if g.kind != "CONF"]
        out.append((binding, opt, jx, jf, len(chosen) > len(xl), len(th), sum(not np.isfinite(q) for q in th),
                    sum(np.exp(-1) < q < np.e for q in th)))
    return cell, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scheme", default="gosc")
    ap.add_argument("--out", default="exactness_r3.json")
    a = ap.parse_args()
    with Pool(a.workers) as p:
        res = p.map(run, [(c, s, a.scheme) for c in CELLS for s in range(a.seeds)], chunksize=1)
    summ = {}
    for c in CELLS:
        x = np.array([r for k, rs in res if k == c for r in rs], float)
        b = x[:, 0] == 1
        gap = lambda j: np.where(x[:, 1] > 1e-15, np.maximum(x[:, 1] - x[:, j], 0) / np.maximum(x[:, 1], 1e-15), 0)
        gx, gf = gap(2), gap(3)
        summ[c] = dict(instances=len(x), slack=1 - b.mean(), exact_x=(gx < 1e-9).mean(), exact_full=(gf < 1e-9).mean(),
                       bind_exact_x=(gx[b] < 1e-9).mean() if b.any() else None,
                       bind_exact_full=(gf[b] < 1e-9).mean() if b.any() else None,
                       bind_gap_x=gx[b].mean() if b.any() else None, bind_gap_full=gf[b].mean() if b.any() else None,
                       gap_full=gf.mean(), zero_value=x[:, 6].sum() / x[:, 5].sum(), within_e=x[:, 7].sum() / x[:, 5].sum(), fill_used_in_binding=x[b, 4].mean() if b.any() else None)
        summ[c] = {k: None if v is None else float(v) for k, v in summ[c].items()}
        print(c, {k: None if v is None else round(v, 4) for k, v in summ[c].items()}, flush=True)
    with open(os.path.join(OUT, a.out), "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
