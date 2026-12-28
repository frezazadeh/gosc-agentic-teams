"""Final campaign for GOSC with one value function for every intention (gosc_goodrate_v).

Protocol, fixed on 25 Dec 2026 after development on seeds 9000-9099 and before any run below:
  sweep   seeds 0-99, rescue settings (in the search task nothing changes, so its points are
          kept): GOSC and the four schedulers that replace one of its decisions, all with the new
          value; Whittle, AoII and the 38 periodic configurations without claims.  Same grids as before.
  train   three more MAPPO runs per task (seeds 2-4), since GOSC was developed a second time as
          well; of the five runs the one with the best calibration score is used.  All five are
          swept on seeds 0-99 to report the spread over training seeds.
  freeze  cheapest point meeting the target on seeds 0-99.  Whittle, AoII and periodic use the
          cheaper of their two message sets (with / without claims).
  final   seeds 10000-10399, used by nothing else, every frozen point once; verdicts of
          analyze_delay.py.  Reported whatever the outcome.

    python -m gosc_ext.run_v sweep|learned|final [--workers 7]
"""
import argparse
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np

from experiments.plot_revision import load as jload, table

from . import adaptive, learned
from . import schemes as _S
from .learned import ROOT, WRANGE, LearnedGate
from .run import HEADLINE, OUT, PERIODIC, SETTINGS
from .run_decouple import PRICED, TRIGGERED, rows_for
from .run_delay import PUB, run
from .validate import point_kw, reference, select

ME = "gosc_goodrate_v"
SW, LSW, FINAL = (os.path.join(OUT, f"v_{x}.jsonl") for x in ("sweep", "learned_sweep", "final"))
FROZEN = os.path.join(OUT, "v_frozen.json")
RUNS, SEEDS = range(5), range(10000, 10400)
RES = [s for s in HEADLINE if s.startswith("rescue")]
for _r in RUNS:
    _S.EXT_SCHEMES[f"learned_s{_r}"] = lambda c, ch, r=_r: LearnedGate(c, ch, os.path.join(ROOT, f"{c.task}_s{r}_best.npz"))


def sweep(pool):
    rows = []
    for st in RES:
        b = SETTINGS[st]
        v = [dict(r, family=r["scheme"] + "_v", scheme=r["scheme"] + "_v") for r in rows_for(st)]
        v += [dict(setting=st, family=s + "_v", scheme=s + "_v", point=f"eta{e}", cfg=b.with_(energy_price=e))
              for s in PRICED for e in (3e-3, 1e-2)]
        v += [dict(setting=st, family=s, scheme=s + "_nc", point=f"eta{e}", cfg=b.with_(energy_price=e)) for s, es in PUB.items() for e in es]
        for s, k, th in PERIODIC:
            kw = dict(sem_interval=k, **({} if th is None else {"filter_eps": th}))
            v.append(dict(setting=st, family="periodic", scheme=s + "_nc", point=f"k{k}" + ("" if th is None else f"/th{th}"), cfg=b.with_(**kw)))
        rows += v
    rows.sort(key=lambda r: r["scheme"] != ME)
    print(len(rows), "configurations", flush=True)
    run(pool, [(r, s) for s in range(100) for r in rows], SW)


def learned_sweep(pool):
    rows = [dict(setting=st, family=f"learned_s{k}", scheme=f"learned_s{k}", point=f"eta{float(w):.3g}", cfg=SETTINGS[st].with_(energy_price=float(f"{w:.3g}")))
            for k in RUNS for st in HEADLINE for w in np.geomspace(*WRANGE[st.split("-")[0]], 8)]
    run(pool, [(r, s) for s in range(100) for r in rows], LSW)


def best_run(task):
    s = {k: min(r["score"] for r in map(json.loads, open(os.path.join(ROOT, f"{task}_s{k}_log.jsonl"))) if "score" in r) for k in RUNS}
    return min(s, key=s.get), s


def freeze():
    J = lambda p: [json.loads(x) for x in open(os.path.join(OUT, p))]
    old, new, lrn = J("decouple.jsonl") + J("delay_sweep.jsonl"), J("v_sweep.jsonl"), J("v_learned_sweep.jsonl")
    prev, per = json.load(open(os.path.join(OUT, "delay_frozen.json"))), [table(jload(n)) for n in ("rate_aware", "filtered_periodic", "suppress_periodic", "rescue")]
    pts = {}
    for st in HEADLINE:
        m, target = reference(st)
        res = st.startswith("rescue")
        for s in PRICED + tuple(TRIGGERED):
            x = select(new, st, s + "_v", m, target) if res else select(old, st, s, m, target)
            if x:
                pts[st, s + "_v"] = (x[1], x[2], x[0])
        for s in PUB:
            c = [x for x in (select(old, st, s, m, target), select(new, st, s, m, target) if res else None) if x]
            x = min(c)
            pts[st, s] = (x[1], x[2], x[0])
        sch, p = prev[f"{st}/periodic"]
        key = st.replace("search-", "")
        u = [np.mean([r["symbols"] for r in t[q]]) for t in per for q in ((sch, f"{key}/{p}"), (sch, f"{key.replace('rescue-', '')}/{p}")) if q in t and (res or "rescue" not in q[1])]
        c = [(float(u[0]), sch, p)]
        x = select(new, st, "periodic", m, target) if res else None
        x = min(c + ([x] if x else []))
        pts[st, "periodic"] = (x[1], x[2], x[0])
        k = best_run(st.split("-")[0])[0]
        x = select(lrn, st, f"learned_s{k}", m, target)
        if x:
            pts[st, "learned"] = (x[1], x[2], x[0])
    return pts


def final(pool):
    if not os.path.exists(FROZEN):
        json.dump({"/".join(k): v for k, v in freeze().items()}, open(FROZEN, "w"), indent=1)
    pts = json.load(open(FROZEN))
    for t in ("search", "rescue"):
        print("training runs", t, best_run(t), flush=True)
    rows = []
    for k, (sch, p, u) in pts.items():
        st, f = k.split("/")
        print("frozen", st, f, sch, p, round(u), flush=True)
        rows.append(dict(setting=st, family=f, scheme=sch, point=p, cfg=SETTINGS[st].with_(**point_kw(p))))
    run(pool, [(r, s) for s in SEEDS for r in rows], FINAL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        {"sweep": sweep, "learned": learned_sweep, "final": final}[a.phase](pool)
    if a.phase == "final":
        from .analyze_delay import main
        main("v_final.jsonl", 400, ME)
