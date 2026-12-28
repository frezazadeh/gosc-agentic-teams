"""Development sweeps (seeds 9000-9099 only).  python -m gosc_ext.dev_adaptive scheme:prices ..."""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from . import adaptive, learned  # noqa: F401
from .run import OUT, SETTINGS
from .sim import ExtSimulation

PATH = os.path.join(OUT, "dev_adaptive.jsonl")


def job(a):
    st, s, w, seed = a
    sim = ExtSimulation(SETTINGS[st].with_(energy_price=w), s, seed)
    o = sim.run()
    return dict(setting=st, scheme=s, w=w, seed=seed, symbols=o["symbols"], time=o["completion_time"],
                saved=o.get("saved_fraction"), use=getattr(sim.scheme, "use", None))


def main(specs, sts, n):
    jobs = [(st, s, float(w), 9000 + i) for i in range(n) for st in sts for q in specs for s, ws in [q.split(":")] for w in ws.split(",")]
    seen = set()
    if os.path.exists(PATH):
        seen = {(r["setting"], r["scheme"], r["w"], r["seed"]) for r in map(json.loads, open(PATH))}
    with Pool(7) as p, open(PATH, "a") as f:
        for r in p.imap_unordered(job, [j for j in jobs if j not in seen], chunksize=2):
            f.write(json.dumps(r) + "\n")
    D = collections.defaultdict(list)
    for r in map(json.loads, open(PATH)):
        D[r["setting"], r["scheme"], r["w"]].append(r)
    for st in sts:
        print("==", st)
        for q in specs:
            s, ws = q.split(":")
            for w in map(float, ws.split(",")):
                R = [r for r in D[st, s, w] if r["seed"] < 9000 + n]
                y = [100 * r["saved"] if st[0] == "r" else r["time"] for r in R]
                u = {k: round(np.mean([(r["use"] or {}).get(k, 0) for r in R])) for k in ("CONF", "CLAIM", "INTENT", "EVID")} if R[0]["use"] is not None else ""
                print(f"  {s:11s} {w:8.1e} n={len(R)} uses {np.mean([r['symbols'] for r in R]):6.0f} outcome {np.mean(y):6.2f} ±{np.std(y) / len(y) ** .5:.2f} {u}")


if __name__ == "__main__":
    n, st = int(sys.argv[1]), sys.argv[2].split(",")
    main(sys.argv[3:], st, n)
