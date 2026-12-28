"""Computation per agent and slot of the complete transmit() call, default setting (one core).

    python -m gosc_ext.time_scheduler
"""
import json
import os
import time

import numpy as np

from . import decouple, learned  # noqa: F401
from .run import OUT, SETTINGS
from .sim import ExtSimulation

if __name__ == "__main__":
    res = {}
    for s, w in (("gosc_goodrate", 3e-6), ("gosc", 1e-5), ("learned", 0.000193)):
        T = []
        for seed in range(7000, 7006):
            sim = ExtSimulation(SETTINGS["search-W100"].with_(energy_price=w), s, seed)
            f = sim.scheme.transmit

            def g(*a, **k):
                t = time.perf_counter()
                r = f(*a, **k)
                T.append(time.perf_counter() - t)
                return r
            sim.scheme.transmit = g
            sim.run()
        q = 1e3 * np.array(T)
        res[s] = dict(calls=len(q), mean_ms=q.mean(), median_ms=np.median(q), p95_ms=np.percentile(q, 95))
        print(s, {k: round(float(v), 2) for k, v in res[s].items()})
    json.dump(res, open(os.path.join(OUT, "timing.json"), "w"), indent=1, default=float)
