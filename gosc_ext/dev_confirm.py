"""Development runs of confirm.py.  Seeds 20000000+ only.
    python -m gosc_ext.dev_confirm N0 N1 setting[,setting] scheme:point[,point] ..."""
import collections, json, os, sys
from multiprocessing import Pool
import numpy as np
from . import adaptive, confirm, learned, run_v  # noqa: F401
from .run import OUT, SETTINGS
from .sim import ExtSimulation
DEV, PATH = 20_000_000, os.path.join(OUT, os.environ.get("DEVF", "dev_confirm") + ".jsonl")


def job(a):
    st, s, e, seed = a
    sim = ExtSimulation(SETTINGS[st].with_(energy_price=e), s, seed)
    o = sim.run()
    return dict(setting=st, scheme=s, eta=e, seed=seed, symbols=o["symbols"], y=o["saved_fraction"] * 100 if st[0] == "r" else o["completion_time"],
                settled=getattr(sim, "settled", 0), n_open=getattr(sim, "n_open", 0))


if __name__ == "__main__":
    n0, n1, sts = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
    cells = [(st, q.split(":")[0], float(e)) for st in sts for q in sys.argv[4:] for e in q.split(":")[1].split(",")]
    seen = {(r["setting"], r["scheme"], r["eta"], r["seed"]) for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else set()
    with Pool(int(os.environ.get("NW", 5))) as p, open(PATH, "a") as f:
        for r in p.imap_unordered(job, [(*c, DEV + i) for i in range(n0, n1) for c in cells if (*c, DEV + i) not in seen], chunksize=4):
            f.write(json.dumps(r) + "\n"); f.flush()
    D = collections.defaultdict(list)
    for r in map(json.loads, open(PATH)):
        if DEV + n0 <= r["seed"] < DEV + n1:
            D[r["setting"], r["scheme"], r["eta"]].append((r["symbols"], r["y"], r["settled"]))
    for c in cells:
        a = np.array(D[c], float)
        print(f"{c[0]:16s} {c[1]:18s} {c[2]:8.2e} n={len(a)} uses {a[:, 0].mean():6.0f} ±{a[:, 0].std() / len(a) ** .5:3.0f}  outcome {a[:, 1].mean():6.2f} ±{a[:, 1].std() / len(a) ** .5:.2f}  settled {a[:, 2].mean():.0f}")
