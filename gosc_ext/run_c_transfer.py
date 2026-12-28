"""Unseen conditions with the GOSC of run_c.py, written 27 Dec 2026 after the fourth final comparison was read and
before any run below.

  points    frozen on W = 100 (c_frozen.json, c_frozen_control.json; s2 and s3 in rescue: the points of run_c_extra.py;
            ToM2C: s_frozen.json).  Nothing is tuned or trained again.
  schemes   GOSC, ALL five MAPPO runs, ToM2C; in rescue also the five policies with GOSC's confirmation rule.
  cases     the ten conditions per task of run_transfer.py, seeds 22000000-22000099, used by nothing else.
  verdicts  of run_transfer.py (no target exists: win = GOSC uses significantly less and its outcome is not
            significantly worse; loss = the reverse; mixed = the cheaper scheme has the significantly worse outcome;
            tie = no significant difference in channel uses), Holm over all ratios.  All cases are reported.

    python -m gosc_ext.run_c_transfer run|report [--workers 6]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import run_c as C
from . import run_c_extra as X
from .run import OUT, SETTINGS
from .run_transfer import COND
from .sim import ExtSimulation
from .validate import point_kw

SEEDS = range(22_000_000, 22_000_100)


def job(a):
    key, s, p, seed = a
    C.register(s)
    t, c = key.split("/")
    st = f"{t}-W100"
    sim = ExtSimulation(SETTINGS[st].with_(**{**point_kw(p), **COND[c]}), s, seed)
    o = sim.run()
    m = C.metric(st)
    return dict(setting=key, scheme=s, point=p, seed=seed, symbols=o["symbols"], **{m: o[m]}, completion=o["completion_time"],
                n_open=getattr(sim, "n_open", 0), settled=getattr(sim, "settled", 0))


def points():
    F = {**json.load(open(C.P("frozen.json"))), **json.load(open(C.P("frozen_control.json")))}
    pts = [(k.split("/")[0], v[0], v[1]) for k, v in F.items()] + X.points()
    pts += [(k.split("/")[0], v[0], v[1]) for k, v in json.load(open(os.path.join(OUT, "s_frozen.json"))).items() if k.endswith("/tom2c")]
    return [(st[:-5], s, p) for st, s, p in pts if st in ("search-W100", "rescue-W100")]


def report():
    from .analyze_decouple import holm
    from .report_second import cmp
    D, res = collections.defaultdict(dict), {}
    for r in C.rd("transfer.jsonl"):
        D[r["setting"], r["scheme"]][r["seed"]] = r
    for (key, s), v in sorted(D.items()):
        if s == C.ME:
            continue
        m = C.metric(key)
        assert len(v) == len(D[key, C.ME]) == len(SEEDS), (key, s, len(v))
        col = lambda f: {q: [D[key, f][i][q] for i in SEEDS] for q in ("symbols", m)}
        res[f"{key}/{s}"] = cmp(col(C.ME), col(s), m, 0.0)
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for k, e in res.items():
        lo, hi = e["dci"]                                     # difference in outcome, positive: GOSC better
        v = "tie" if h[k] >= .05 else ("win" if hi >= 0 else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 else "mixed")
        e.update(p_holm=h[k], verdict=v)
        tot["MAPPO+rule" if "learnedc" in k else "MAPPO" if "learned" in k else "ToM2C", k.split("/")[0], v] += 1
        print(f"{k:36s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) rival {e['yp']:.3f} ({e['up']:.0f}) ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] diff {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    for k, n in sorted(tot.items()):
        print(" / ".join(k), n)
    json.dump(res, open(C.P("transfer_summary.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.phase == "run":
        pts = points()
        print(pts, flush=True)
        C.job = job
        with Pool(a.workers) as pool:
            C.run(pool, [(f"{t}/{c}", s, p, q) for q in SEEDS for c in COND for t, s, p in pts], "transfer.jsonl")
    report()


if __name__ == "__main__":
    main()
