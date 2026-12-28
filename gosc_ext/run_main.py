"""Secondary experiments with the main method (gosc_goodrate, see run_delay.py DECISION).

Same settings, seeds (0-99, frozen points on 3000-3099) and selection rule as run.py, so
the stored periodic / conventional missions are reused; only GOSC's missions are new.

  noise     log-normal (sigma 1, 2), order-of-magnitude and content-independent values
  overhead  H = 16, 32, 64 bits per packet
  shared    one uplink budget for all agents
  robust    price 1e-5: SNR, W, K, lost/delayed broadcast, finite blocklength; 'sem' alike

    python -m gosc_ext.run_main [--only noise overhead shared robust] [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple  # noqa: F401
from .run import ARMS, HEADLINE, OUT, SETTINGS, SHARED
from .run_delay import grid, run
from .validate import fresh, point_kw, reference, select

M = "gosc_goodrate"


def etas(st):
    return grid(st) + ((1e-5, 0.0) if st.startswith("rescue") else (0.0,))


def cells():
    """name -> {(setting, arm): config without the price}"""
    b = SETTINGS["search-W100"]
    c = {"noise": {(st, a): SETTINGS[st].with_(**ARMS[a][1]) for st in HEADLINE for a in ("ln1", "ln2", "quant", "perm")},
         "overhead": {(st, f"H{H}"): SETTINGS[st].with_(overhead_bits=H) for st in HEADLINE for H in (16, 32, 64)},
         "shared": {(st, "-"): k.with_(shared_budget=B, symbols_per_slot=B) for st, (k, B) in SHARED.items()}}
    r = {f"snr{v}": b.with_(snr_ref_db=v) for v in (-10, -5, 0, 5, 10, 15, 20)}
    r.update({f"W{w}": b.with_(symbols_per_slot=w) for w in (50, 200, 400)})
    r.update({f"K{k}": b.with_(n_agents=k) for k in (2, 4, 8, 10)})
    r.update({f"loss{p}": b.with_(dl_loss=p) for p in (0.1, 0.3, 0.5)})
    r.update({f"delay{d}": b.with_(dl_delay=d) for d in (1, 3, 5, 10)})
    r.update({f"fbl{v}": b.with_(error_model="fbl", snr_ref_db=v) for v in (-10, -5, 0, 5, 10, 15, 20)})
    c["robust"] = r
    return c


def tuned(pool, name, cs):
    path = os.path.join(OUT, f"main_{name}.jsonl")
    rows = [dict(setting=f"{st}/{a}", family="gosc", scheme=M, point=f"eta{e}", cfg=c.with_(energy_price=e))
            for (st, a), c in cs.items() for e in etas(st)]
    run(pool, [(r, s) for s in range(100) for r in rows], path)
    data, res = [json.loads(x) for x in open(path)], {}
    for (st, a), c in cs.items():
        m, target = reference(st)
        x = select(data, f"{st}/{a}", "gosc", m, target)
        res[f"{st}/{a}"] = x and {"metric": m, "target": target, "point": x[2], **fresh(pool, c.with_(**point_kw(x[2])), M)}
        q = res[f"{st}/{a}"]
        print(name, st, a, q and (q["point"], round(float(np.mean(q[m])), 3), round(float(np.mean(q["symbols"])))), flush=True)
    json.dump(res, open(os.path.join(OUT, f"validate_main_{name}.json"), "w"))


def robust(pool, cs):
    rows = [dict(setting=k, family=s, scheme=s, point="eta1e-05", cfg=c.with_(energy_price=1e-5))
            for k, c in cs.items() for s in (M, "sem")]
    rows += [dict(setting="snr5", family=s, scheme=s, point="eta1e-05", cfg=cs["snr5"]) for s in ("raw", "nl")]
    run(pool, [(r, s) for s in range(100) for r in rows], os.path.join(OUT, "main_robust.jsonl"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["overhead", "noise", "shared", "robust"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = cells()
    with Pool(a.workers) as pool:
        for n in a.only:
            robust(pool, C[n]) if n == "robust" else tuned(pool, n, C[n])
