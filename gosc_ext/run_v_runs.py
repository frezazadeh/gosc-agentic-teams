"""Sensitivity of the final comparison to the training run of the learned scheduler.

Written AFTER the final comparison of run_v.py was read (25 Dec 2026): on the calibration
seeds some runs are much cheaper in search than the run chosen by training score.  Nothing
is tuned here.  Each of the five runs gets its own cheapest point that meets the target on
seeds 0-99 (the rule of run_v.freeze) and is evaluated on the final seeds 10000-10399
against the stored GOSC missions.  All 30 cells are reported, Holm over the 30 ratios; a run
that meets the target nowhere on the calibration seeds is listed as such.

    python -m gosc_ext.run_v_runs [--workers 6]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple, learned  # noqa: F401
from .analyze_decouple import holm
from .report_second import cmp
from .run import HEADLINE, OUT, SETTINGS
from .run_delay import run
from .run_v import RUNS, SEEDS
from .validate import point_kw, reference, select

PATH = os.path.join(OUT, "v_runs.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    J = lambda p: [json.loads(x) for x in open(os.path.join(OUT, p))]
    lrn, rows = J("v_learned_sweep.jsonl"), []
    for st in HEADLINE:
        m, target = reference(st)
        for k in RUNS:
            x = select(lrn, st, f"learned_s{k}", m, target)
            if not x:
                print("no point meets the target", st, k, flush=True)
                continue
            rows.append(dict(setting=st, family=f"learned_s{k}", scheme=x[1], point=x[2], cfg=SETTINGS[st].with_(**point_kw(x[2]))))
    with Pool(a.workers) as pool:
        run(pool, [(r, s) for s in SEEDS for r in rows], PATH)
    D = collections.defaultdict(dict)
    for r in J("v_runs.jsonl") + [r for r in J("v_final.jsonl") if r["family"] == "gosc_goodrate_v"]:
        D[r["setting"], r["family"]][r["seed"]] = r
    res = {}
    for st in HEADLINE:
        m, target = reference(st)
        col = lambda f: {q: [D[st, f][i][q] for i in SEEDS] for q in ("symbols", m)}
        for k in RUNS:
            if (st, f"learned_s{k}") in D:
                res[f"{st}/s{k}"] = dict(cmp(col("gosc_goodrate_v"), col(f"learned_s{k}"), m, 0.0), target=target, metric=m,
                                         point=next(iter(D[st, f"learned_s{k}"].values()))["point"])
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for key, e in res.items():
        lo, hi = e["dci"]                                    # positive: GOSC better
        ok = (lambda y: y <= e["target"] if e["metric"] == "completion_time" else y >= e["target"])
        g, l, sig = ok(e["yg"]), ok(e["yp"]), h[key] < 0.05
        v = "tie" if not sig else ("win" if hi >= 0 and g else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 and l else "mixed")
        e.update(p_holm=h[key], verdict=v, gosc_meets=bool(g), learned_meets=bool(l))
        tot[key.split("/")[0], v] += 1
        print(f"{key:22s} {e['point']:14s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) learned {e['yp']:.3f} ({e['up']:.0f}) meets {l} ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] pH {h[key]:.4f} GOSC better by {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    print({"/".join(k): n for k, n in tot.items()})
    json.dump(res, open(os.path.join(OUT, "v_runs_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
