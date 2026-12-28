"""Rescue side experiments with the final main method (gosc_goodrate_v, see run_v.py).

Protocols, seeds and selection rules are those of run_main.py (noise, overhead, shared: tuned on
0-99, frozen point on 3000-3099) and run_r3b.nr_run (156-element blocks, H = 32); only GOSC's
rescue missions are new, the search task does not contain rescue claims and is unchanged.

  transfer   both tasks again, because the strongest training run changed.  Fixed before the
             first mission: points frozen in v_frozen.json, ten conditions and verdict rules of
             run_transfer.py, seeds 11000-11099 (used here only), all 20 cells reported.

    python -m gosc_ext.run_side_v [--only transfer exact overhead noise shared nr] [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import adaptive, decouple, learned, nr, run_main, run_transfer, run_v  # noqa: F401
from .run import OUT, SETTINGS
from .run_delay import run
from .schemes import EXT_SCHEMES
from .validate import fresh, point_kw, reference, select

M = "gosc_goodrate_v"


class NRGoscV(nr.NRGosc):
    claim_mode = "tom"


EXT_SCHEMES["nr_gosc_v"] = NRGoscV


def tuned(pool, name, cs):
    path = os.path.join(OUT, f"side_v_{name}.jsonl")
    cs = {k: c for k, c in cs.items() if k[0].startswith("rescue")}
    scheme = "nr_gosc_v" if name == "nr" else M
    rows = [dict(setting=f"{st}/{a}", family="gosc", scheme=scheme, point=f"eta{e}", cfg=c.with_(energy_price=e))
            for (st, a), c in cs.items() for e in dict.fromkeys(run_main.etas(st) + (3e-3, 1e-2))]
    run(pool, [(r, s) for s in range(100) for r in rows], path)
    data, res = [json.loads(x) for x in open(path)], {}
    for (st, a), c in cs.items():
        m, target = reference(st)
        x = select(data, f"{st}/{a}", "gosc", m, target)
        q = res[f"{st}/{a}"] = x and {"metric": m, "target": target, "point": x[2], **fresh(pool, c.with_(**point_kw(x[2])), scheme)}
        print(name, st, a, q and (q["point"], round(float(np.mean(q[m])), 3), round(float(np.mean(q["symbols"])))), flush=True)
    json.dump(res, open(os.path.join(OUT, f"validate_side_v_{name}.json"), "w"))


def exact(pool):
    """H = 0, exact values: the points of v_frozen.json on 3000-3099 (first column of overhead and noise)."""
    F, res = json.load(open(os.path.join(OUT, "v_frozen.json"))), {}
    for st in ("rescue-W100", "rescue-W50", "rescue-snr-5"):
        (m, target), p = reference(st), F[f"{st}/{M}"][1]
        q = res[st] = {"metric": m, "target": target, "point": p, **fresh(pool, SETTINGS[st].with_(**point_kw(p)), M)}
        print("exact", st, p, round(float(np.mean(q[m])), 3), round(float(np.mean(q["symbols"]))), flush=True)
    json.dump(res, open(os.path.join(OUT, "validate_side_v_exact.json"), "w"))


def transfer(workers):
    """run_transfer.main with the new points, seeds and output files."""
    from . import run_v_transfer
    run_v_transfer.main(workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["transfer", "exact", "overhead", "shared", "nr", "noise"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = run_main.cells()
    C["nr"] = {(st, "-"): SETTINGS[st].with_(symbols_per_slot=nr.RB, overhead_bits=32) for st in ("rescue-W100", "rescue-snr-5")}
    for n in a.only:
        if n == "transfer":
            transfer(a.workers)
        else:
            with Pool(a.workers) as pool:
                exact(pool) if n == "exact" else tuned(pool, n, C[n])
