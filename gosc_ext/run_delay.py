"""Campaign for delay-aware GOSC and published triggers.  Protocol fixed before any result:

  calib  seeds 1000-1059: gosc (beta=0), beta in BETAS, gosc_goodrate.  beta* minimises the
         mean log cost needed to reach the target, averaged over the six settings and five
         target factors (search 1.15..1.35 x, rescue 0.86..0.94 x the ideal reference on the
         same seeds); one beta for all settings.
  sweep  seeds 0-99: beta*, whittle, aoii (GOSC, D1-D4 and the periodic family exist already)
  final  seeds 7000-7399, never used: every scheme at its cheapest evaluation-seed point that
         meets the target.  Run once.

DECISION (2026-12-23, before the sweep and final stages; results_r2/delay_main.json): on the
calibration seeds the cost falls monotonically towards the limit beta -> 1 and gosc_goodrate,
which sends at the goodput-optimal rate, is the cheapest.  It is therefore the main method
("GOSC"); it entered this project as sequential comparator D2 and the paper says so.  The
beta-rules are reported on the calibration seeds only; the original joint GOSC (beta = 0)
stays in the final comparison as an ablation.

    python -m gosc_ext.run_delay calib|choose|sweep|final [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple, delay  # noqa: F401
from .analyze_decouple import cost_at, front
from .run import HEADLINE, OUT, SETTINGS
from .run_decouple import ALL, load
from .run_r3b import _job
from .validate import journal_frozen, point_kw, reference, select

CAL, EVA = os.path.join(OUT, "delay_calib.jsonl"), os.path.join(OUT, "delay_sweep.jsonl")
SCH = ("gosc",) + tuple(f"gosc_b{b}" for b in delay.BETAS) + ("gosc_goodrate",)
FACT = {"search": (1.15, 1.2, 1.25, 1.3, 1.35), "rescue": (0.86, 0.88, 0.9, 0.92, 0.94)}


def grid(st):
    return (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2) if st.startswith("rescue") else (3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def run(pool, jobs, path):
    seen = set()
    if os.path.exists(path):
        seen = {(r["setting"], r["scheme"], r["point"], r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(r, s) for r, s in jobs if (r["setting"], r["scheme"], r["point"], s) not in seen]
    print(os.path.basename(path), len(jobs), "missions", flush=True)
    with open(path, "a") as f:
        for i, o in enumerate(pool.imap_unordered(_job, jobs, chunksize=2), 1):
            f.write(json.dumps(o) + "\n")
            if i % 500 == 0:
                f.flush()
                print("  ", i, flush=True)


def row(st, s, e):
    return dict(setting=st, family=s, scheme=s, point=f"eta{e}", cfg=SETTINGS[st].with_(energy_price=e))


def calib(pool):
    rows = [row(st, "genie", 0.0) for st in HEADLINE] + [row(st, s, e) for st in HEADLINE for s in SCH for e in grid(st)]
    run(pool, [(r, s) for s in range(1000, 1060) for r in rows], CAL)


def choose(_=None):
    D = {}
    for r in map(json.loads, open(CAL)):
        m = "saved_fraction" if r["setting"].startswith("rescue") else "completion_time"
        D.setdefault((r["setting"], r["scheme"]), {}).setdefault(r["point"], []).append((r["seed"], r["symbols"], r[m]))
    n = min(len(v) for p in D.values() for v in p.values())
    res = {}
    for st in HEADLINE:
        task = st.split("-")[0]
        sg = 1.0 if task == "rescue" else -1.0
        ref = np.mean([y for _, _, y in D[st, "genie"]["eta0.0"]])
        for s in SCH:
            P = [np.mean([(c, y) for _, c, y in v], 0) for v in D[st, s].values()]
            f = front(np.array([p[0] for p in P]), sg * np.array([p[1] for p in P]))
            res[st, s] = [cost_at(f, sg * ref * k) for k in FACT[task]]
    print("seeds per point >=", n)
    for st in HEADLINE:
        print(f"{st:18s}", {s: [None if np.isnan(c) else round(float(np.exp(c))) for c in res[st, s]] for s in SCH})
    ok = {(st, i) for st in HEADLINE for i in range(5) if all(np.isfinite(res[st, s][i]) for s in SCH)}
    score = {s: float(np.exp(np.mean([res[st, s][i] - res[st, "gosc"][i] for st, i in ok]))) for s in SCH}
    b = min((s for s in SCH if s != "gosc_goodrate"), key=score.get)
    print("cost relative to GOSC (geometric mean over", len(ok), "targets):", {k: round(v, 3) for k, v in score.items()}, "-> choice", b)
    json.dump({"choice": b, "score": score, "n": n}, open(os.path.join(OUT, "delay_choice.json"), "w"))


PUB = {"whittle": (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),      # 8 points each, GOSC has 7-9
       "aoii": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)}
FINAL = os.path.join(OUT, "delay_final.jsonl")
FSEEDS = range(7000, 7400)


def chosen():
    return json.load(open(os.path.join(OUT, "delay_main.json")))["main"]


def sweep(pool):
    rows = [row(st, s, e) for st in HEADLINE for s, es in PUB.items() for e in es]
    run(pool, [(r, s) for s in range(100) for r in rows], EVA)


def frozen():
    """Cheapest evaluation-seed point meeting the target, for every scheme and setting."""
    rows = load() + [json.loads(x) for x in open(EVA)]
    jv, pts = journal_frozen(), {}
    for st in HEADLINE:
        m, target = reference(st)
        for s in dict.fromkeys((chosen(),) + ALL + tuple(PUB)):
            x = select(rows, st, s, m, target)
            if x:
                pts[st, s] = (s, x[2])
        pts[st, "periodic"] = (jv[st]["periodic"]["scheme"], jv[st]["periodic"]["point"].split("/", 1)[1])
    return pts


def final(pool):
    pts = frozen()
    for k, v in pts.items():
        print("frozen", *k, *v, flush=True)
    json.dump({"/".join(k): v for k, v in pts.items()}, open(os.path.join(OUT, "delay_frozen.json"), "w"), indent=1)
    rows = [dict(setting=st, family=f, scheme=sch, point=p, cfg=SETTINGS[st].with_(**point_kw(p))) for (st, f), (sch, p) in pts.items()]
    run(pool, [(r, s) for s in FSEEDS for r in rows], FINAL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.phase == "choose":
        choose()
    else:
        with Pool(a.workers) as pool:
            {"calib": calib, "sweep": sweep, "final": final}[a.phase](pool)
        if a.phase == "calib":
            choose()
