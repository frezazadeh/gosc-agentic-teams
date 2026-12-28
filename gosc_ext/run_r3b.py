"""Follow-up runs of the scheduler comparison.

  extend   rescue task, two higher prices (3e-3, 1e-2) for the three value-triggered
           schemes, because some optima were at the edge of the price grid.  Decided
           AFTER seeing the first results; applied to all three schemes alike.
  confirm  seeds 5000-5199, never used before: GOSC, GOSC with the goodput rate
           (gosc_goodrate) and the journal's frozen periodic point, all frozen by the
           usual rule on the evaluation seeds.
  nr       resource-block granularity (nr.py): 1 RB per agent and slot, H = 32 bits;
           GOSC 7 prices, periodic family 38 points; then fresh seeds 3000-3099.

    python -m gosc_ext.run_r3b [--only extend confirm nr] [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple, nr  # noqa: F401
from .run import HEADLINE, OUT, PERIODIC, SETTINGS
from .run_decouple import JSONL, PRICED, load
from .sim import run_ext
from .validate import fresh, journal_frozen, point_kw, reference, select

NRF = os.path.join(OUT, "nr.jsonl")
NR_SET = ("search-W100", "search-K10", "search-clustered", "rescue-W100", "rescue-snr-5")
NR_ETA = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
KEEP = ("completion_time", "saved_fraction", "symbols", "bits", "ul_tx", "completed")


def _job(a):
    row, s = a
    o = run_ext(row["cfg"], row["scheme"], s)
    return {**{k: v for k, v in row.items() if k != "cfg"}, "seed": s, **{k: o[k] for k in KEEP if k in o}}


def _metric(a):
    o = run_ext(*a)
    return {k: o[k] for k in KEEP if k in o}


def sweep(pool, rows, path):
    seen = set()
    if os.path.exists(path):
        seen = {(r["setting"], r["scheme"], r["point"], r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(r, s) for s in range(100) for r in rows if (r["setting"], r["scheme"], r["point"], s) not in seen]
    print(os.path.basename(path), len(jobs), "missions", flush=True)
    with open(path, "a") as f:
        for i, o in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            f.write(json.dumps(o) + "\n")
            if i % 1000 == 0:
                f.flush()
                print("  ", i, flush=True)


def extend(pool):
    sweep(pool, [dict(setting=st, family=s, scheme=s, point=f"eta{e}", cfg=SETTINGS[st].with_(energy_price=e))
                 for st in HEADLINE if st.startswith("rescue") for s in PRICED for e in (3e-3, 1e-2)], JSONL)


def confirm(pool):
    rows, jv, res = load(), journal_frozen(), {}
    for st in HEADLINE:
        m, target = reference(st)
        e = {"metric": m, "target": target}
        pts = {s: select(rows, st, s, m, target)[1:] for s in ("gosc", "gosc_goodrate")}
        pts["periodic"] = (jv[st]["periodic"]["scheme"], jv[st]["periodic"]["point"].split("/", 1)[1])
        for k, (sch, p) in pts.items():
            o = pool.map(_metric, [(SETTINGS[st].with_(**point_kw(p)), sch, s) for s in range(5000, 5200)])
            e[k] = {"scheme": sch, "point": p, **{q: [x[q] for x in o] for q in o[0]}}
        res[st] = e
        print("confirm", st, round(target, 3), {k: (e[k]["point"], round(float(np.mean(e[k][m])), 3), round(float(np.mean(e[k]["symbols"])))) for k in pts}, flush=True)
    json.dump(res, open(os.path.join(OUT, "confirm_r3.json"), "w"))


def nr_run(pool):
    cfg = {st: SETTINGS[st].with_(symbols_per_slot=nr.RB, overhead_bits=32) for st in NR_SET}
    rows = [dict(setting=st, family="gosc", scheme="nr_gosc", point=f"eta{e}", cfg=c.with_(energy_price=e))
            for st, c in cfg.items() for e in NR_ETA]
    for st, c in cfg.items():
        for s, k, th in PERIODIC:
            p = f"k{k}" + (f"/th{th}" if th is not None else "")
            rows.append(dict(setting=st, family="periodic", scheme="nr_" + s, point=p, cfg=c.with_(**point_kw(p))))
    sweep(pool, rows, NRF)
    data, res = [json.loads(x) for x in open(NRF)], {}
    for st, c in cfg.items():
        m, target = reference(st)
        e = {"metric": m, "target": target}
        for fam in ("gosc", "periodic"):
            b = select(data, st, fam, m, target)
            e[fam] = b and {"scheme": b[1], "point": b[2], **fresh(pool, c.with_(**point_kw(b[2])), b[1])}
        res[st] = e
        print("nr", st, round(target, 3), {k: e[k] and (e[k]["point"], round(float(np.mean(e[k][m])), 3), round(float(np.mean(e[k]["symbols"])))) for k in ("gosc", "periodic")}, flush=True)
    json.dump(res, open(os.path.join(OUT, "validate_nr.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["extend", "confirm", "nr"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        for n in a.only:
            {"extend": extend, "confirm": confirm, "nr": nr_run}[n](pool)
