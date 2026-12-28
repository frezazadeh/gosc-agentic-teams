"""All five training runs of the learned scheduler in the final comparison of run_s.py.

Written on 26 Dec 2026 AFTER that comparison was read, BEFORE any run below.  The four runs that were not
chosen by training score get exactly the tuning of the chosen one: the grid midpoints on seeds 0-99, the
three cheapest points near the target on seeds 12000-12099, the cheapest point meeting the target on the
200 pooled seeds, then the final seeds 16000-16399 against the stored GOSC missions.  All 30 cells are
reported, Holm over the ratios, verdicts of analyze_delay.py.  GOSC is not changed.

    python -m gosc_ext.run_s_runs [--workers 6]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import run_v
from .analyze_decouple import holm
from .learned import WRANGE
from .report_second import cmp
from .run import HEADLINE, OUT
from .run_delay import run
from .run_s import FINAL, ME, P, REFINE, mean, rd, row, task
from .validate import meets, reference


def points():
    """{(setting, run): {point: {seed: (uses, metric)}}} from all sweeps."""
    D = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rd("v_learned_sweep.jsonl") + rd("s_runs_sweep.jsonl"):
        if r["setting"] in HEADLINE and (r["seed"] < 100 or r["seed"] in REFINE):
            D[r["setting"], r["scheme"]][r["point"]][r["seed"]] = (r["symbols"], r[reference(r["setting"])[0]])
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    best = {t: run_v.best_run(t)[0] for t in ("search", "rescue")}
    cells = [(st, f"learned_s{k}") for st in HEADLINE for k in run_v.RUNS if k != best[task(st)]]
    path, rows = P("runs_sweep.jsonl"), []
    for st, s in cells:
        g = np.geomspace(*WRANGE[task(st)], 8)
        rows += [row(st, s, s, f"eta{float(e):.3g}") for e in np.sqrt(g[1:] * g[:-1])]
    with Pool(a.workers) as pool:
        run(pool, [(r, s) for s in range(100) for r in rows], path)
        D, rows = points(), []
        for st, s in cells:
            m, t = reference(st)
            slack = t * 1.02 if m == "completion_time" else t - 0.01
            c = sorted((mean(v, range(100))[0], p) for p, v in D[st, s].items() if meets(m, mean(v, range(100))[1], slack))[:3]
            rows += [row(st, s, s, p) for _, p in c]
        run(pool, [(r, i) for i in REFINE for r in rows], path)
        if not os.path.exists(P("runs_frozen.json")):
            D, F = points(), {}
            for st, s in cells:
                m, t = reference(st)
                c = [(mean(v)[0], p) for p, v in D[st, s].items() if len(v) == 200 and meets(m, mean(v)[1], t)]
                if c:
                    F[f"{st}/{s}"] = min(c)[1]
                else:
                    print("target not reached:", st, s, flush=True)
            json.dump(F, open(P("runs_frozen.json"), "w"), indent=1)
        F = json.load(open(P("runs_frozen.json")))
        print("frozen", F, flush=True)
        run(pool, [(row(*k.split("/"), k.split("/")[1], p), i) for i in FINAL for k, p in F.items()], P("runs.jsonl"))
    D, res = collections.defaultdict(dict), {}
    for r in rd("s_runs.jsonl") + [r for r in rd("s_final.jsonl") if r["family"] in (ME, "learned")]:
        D[r["setting"], r["scheme"] if r["family"] != ME else ME][r["seed"]] = r
    for st, s in sorted(D):
        if s != ME:
            m, t = reference(st)
            assert len(D[st, s]) == len(FINAL)
            col = lambda f: {q: [D[st, f][i][q] for i in FINAL] for q in ("symbols", m)}
            res[f"{st}/{s[-2:]}"] = dict(cmp(col(ME), col(s), m, 0.0), target=t, metric=m, chosen=s == f"learned_s{best[task(st)]}", point=D[st, s][FINAL[0]]["point"])
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for key, e in res.items():
        lo, hi = e["dci"]                                    # positive: GOSC better
        g, l = bool(meets(e["metric"], e["yg"], e["target"])), bool(meets(e["metric"], e["yp"], e["target"]))
        v = "tie" if h[key] >= .05 else ("win" if hi >= 0 and g else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 and l else "mixed")
        e.update(p_holm=h[key], verdict=v, gosc_meets=g, learned_meets=l)
        tot[key.split("-")[0], v] += 1
        print(f"{key:22s} {e['point']:14s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) {g} learned {e['yp']:.3f} ({e['up']:.0f}) {l} ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] diff {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    print({"/".join(k): n for k, n in tot.items()})
    json.dump(res, open(P("runs_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
