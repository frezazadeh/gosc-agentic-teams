"""The dispatch comparison of dispatch_schednet.py on 900,000 new trials (28 Dec 2026).
The 20,000 test trials there leave intervals of +-0.5 points, too wide for differences of 0.1-0.6 points.
Saved policies, no training -> results_r2/dispatch_large.json

    python -m gosc_ext.check_dispatch_large
"""
import json
from multiprocessing import Pool

import numpy as np

from . import dispatch_schednet as D

BLOCKS, SIZE = range(700001, 700010), 100000


def block(seed):
    b, out = D.sample(np.random.default_rng(seed), SIZE), []
    g = D.gosc(b)
    for i in range(5):
        m = D.SchedNet(np.random.default_rng(i))
        with np.load(D.OUT / f"policy_{i}.npz") as z:
            for j, p in enumerate(q for l in m.policy for q in l.params):
                p[:] = z[f"arr_{j}"]
        d = m.scores(b) - g
        out.append((d.mean(), (d ** 2).mean()))
    return g.mean(), out


if __name__ == "__main__":
    with Pool(3) as pool:
        R = pool.map(block, BLOCKS, chunksize=1)
    n = len(BLOCKS) * SIZE
    a = np.array([r[1] for r in R]).mean(0)
    se = np.sqrt((a[:, 1] - a[:, 0] ** 2) / (n - 1))
    rows = [dict(run=i, schednet_minus_gosc=float(a[i, 0]), ci=[float(a[i, 0] - 2.575829 * se[i]), float(a[i, 0] + 2.575829 * se[i])]) for i in range(5)]
    out = dict(trials=n, gosc=float(np.mean([r[0] for r in R])), rows=rows)
    (D.OUT.parent / "dispatch_large.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
