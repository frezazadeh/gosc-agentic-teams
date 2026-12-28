"""Re-evaluate the exact GOSC version at all previously selected search points.

Run python -m gosc_ext.check_search_objective. Same seeds and prices, no tuning.
"""
import json
from multiprocessing import Pool
from pathlib import Path
from . import confirm  # register final scheme
from .run import SETTINGS, OUT
from .sim import ExtSimulation


def job(args):
    st, p, seed = args
    cfg = SETTINGS[st].with_(energy_price=float(p[3:]))
    result = ExtSimulation(cfg, "gosc_w0.03", seed).run()
    return dict(setting=st, point=p, seed=seed, scheme="gosc_w0.03",
                completion_time=result["completion_time"], symbols=result["symbols"])


def main():
    data = Path(OUT)
    points = json.loads((data / "s_objective_points.json").read_text())
    pts = sorted({(k.split("/")[0], p) for k, (_, p) in points.items()
                  if k.startswith("search") and "/gosc_goodrate_v/" in k})
    out = data / "c_objective_search.jsonl"
    seen = set()
    if out.exists():
        for row in out.read_text().splitlines():
            r = json.loads(row)
            seen.add((r["setting"], r["point"], r["seed"]))
    jobs = [(s, p, i) for i in range(14000, 14100) for s, p in pts if (s, p, i) not in seen]
    with Pool(4) as pool, out.open("a") as f:
        for i, r in enumerate(pool.imap(job, jobs), 1):
            print(json.dumps(r), file=f, flush=True)
            if i % 40 == 0:
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
