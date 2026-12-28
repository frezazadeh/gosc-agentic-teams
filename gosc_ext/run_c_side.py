"""Experiments of the paper that depend on GOSC's confirmation rule, repeated with the GOSC of run_c.py.
Fixed on 27 Dec 2026, after the fourth final comparison was read and before any run below; GOSC is not changed any more.
In the search task the new and the old GOSC differ only in the rounding of the rate of a confirmation (12 development
missions per setting: at most one channel use on average), so the secondary search experiments are kept.

  vtune      the decision variants of variants_c.py, tuned like GOSC in run_c.py: seeds 20001000-20001199, target met by
             one standard error, cheapest qualifying point.  Priced variants: prices in steps of 1.3 from their point of
             the third comparison, at least five, then extended as in run_c.py, and price 0 if nothing else qualifies.
             Triggers: every k in 1, 2, 3, 4, 6, 8, 12, 16, 24, 32.  gosc_wnow, gosc_w0.01, gosc_w0.1 (sensitivity to
             w): rescue only.
  vfinal     their frozen points once on the final seeds 21000000-21000399 (GOSC's missions there: those of run_c.py).
  sweep      GOSC in the rescue settings on the evaluation seeds 0-99: frontier figure and choice of points for objective.
  objective  mission objective (3): protocol of run_s.py, GOSC's rescue missions new, seeds 14000-14099.
  side       rescue: overhead, imperfect values, shared uplink, NR blocks; protocol of run_side_v.py (selection on 0-99
             without margin, as for the stored periodic missions, frozen point on 3000-3099).

    python -m gosc_ext.run_c_side vtune|vfinal|sweep|objective|side [--workers 4]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import run_c as C
from . import nr, run_main
from . import variants_c  # noqa: F401  (registers the variants, also in worker processes)
from .run import HEADLINE, OUT, SETTINGS
from .run_delay import run as run_rows
from .validate import FRESH, fresh, meets, point_kw, reference, select

RES = [s for s in HEADLINE if s.startswith("rescue")]
KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
GRID = (3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 3.5e-3, 5.5e-3, 7.692e-3, 1.05e-2, 1.45e-2, 2e-2)


def job(a):
    """run_c.job in this module, so that a worker process imports the variants before it runs a mission."""
    return C_JOB(a)


C_JOB = C.job


def kap(st):
    return "6.59" if st == "rescue-snr-5" else "3.9"


def variants():
    F, out = json.load(open(os.path.join(OUT, "s_frozen.json"))), []
    G = json.load(open(C.P("frozen.json")))
    for st in HEADLINE:
        g = float(G[f"{st}/{C.ME}"][1][3:])
        for s, old in (("c_conv", "gosc_convrate_v"), ("c_joint", "gosc_v")):
            p = F.get(f"{st}/{old}")
            out.append((st, s, (float(p[1][3:]) or 3e-6) if p else g))
        out += [(st, f"c_{t}{kap(st)}", None) for t in ("per", "age")]
        if st in RES:
            out += [(st, s, g) for s in ("gosc_wnow", "gosc_w0.01", "gosc_w0.1")]
    return out


def tag(p0, i):
    return f"k{KS[i]}" if p0 is None else "eta0" if i == "zero" else f"eta{p0 * 1.3 ** i:.4g}"


def vtune(pool):
    cells = {(st, s): (p0, list(range(10)) if p0 is None else list(range(-2, 3))) for st, s, p0 in variants()}
    for _ in range(16):
        C.run(pool, [(st, s, tag(p0, i), q) for q in C.TUNE for (st, s), (p0, I) in cells.items() for i in I], "vtune.jsonl")
        D, more, F = collections.defaultdict(list), 0, {}
        for r in C.rd("vtune.jsonl"):
            D[r["setting"], r["scheme"], r["point"]].append((r["symbols"], r[C.metric(r["setting"])]))
        for (st, s), (p0, I) in cells.items():
            m, target = reference(st)
            ok = {}
            for i in I:
                a = np.array(D[st, s, tag(p0, i)], float)
                assert len(a) == len(C.TUNE), (st, s, i, len(a))
                se = a[:, 1].std(ddof=1) / len(a) ** .5
                if meets(m, a[:, 1].mean() + (se if m == "completion_time" else -se), target):
                    ok[i] = a[:, 0].mean()
            if p0 is not None and "zero" not in I:
                if not ok:
                    if min(I) > -6:
                        I.insert(0, min(I) - 1)
                    else:
                        I.append("zero")
                    more += 1
                elif max(I) in ok and max(I) < 10:
                    I.append(max(I) + 1)
                    more += 1
            if ok:
                i = min(ok, key=ok.get)
                F[f"{st}/{s}"] = (s, tag(p0, i), float(ok[i]))
        if not more:
            break
    for st, s in cells:
        print("frozen", st, s, F.get(f"{st}/{s}", "target not reached"), flush=True)
    json.dump(F, open(C.P("frozen_variants.json"), "w"), indent=1)


def vfinal(pool):
    F = json.load(open(C.P("frozen_variants.json")))
    C.run(pool, [(k.split("/")[0], v[0], v[1], q) for q in C.FINAL for k, v in F.items()], "vfinal.jsonl")


def vreport():
    """As run_c.report, with its own Holm family, for the variants."""
    rd, P = C.rd, C.P
    C.rd = lambda n: [r for r in rd("final.jsonl") if r["scheme"] == C.ME] + rd("vfinal.jsonl")
    C.P = lambda n: P("vsummary.json") if n == "summary.json" else P(n)
    try:
        C.report()
    finally:
        C.rd, C.P = rd, P


def sweep(pool):
    C.run(pool, [(st, C.ME, f"eta{e:.4g}", q) for q in range(100) for st in RES for e in GRID], "sweep.jsonl")


def objective(pool):
    from .run_s import WEIGHTS
    D, ch = collections.defaultdict(list), {}
    for r in C.rd("sweep.jsonl"):
        D[r["setting"], r["point"]].append((r["symbols"], r["saved_fraction"]))
    for st in RES:
        A = {p: np.mean(v, 0) for (s, p), v in D.items() if s == st and len(v) == 100}
        assert len(A) == len(GRID)
        for w in WEIGHTS["rescue"]:
            ch[f"{st}/{C.ME}/{w}"] = min(A, key=lambda p: 8 * (1 - A[p][1]) + w * A[p][0])
    json.dump(ch, open(C.P("objective_points.json"), "w"), indent=1)
    print(ch, flush=True)
    pts = dict.fromkeys((k.split("/")[0], p) for k, p in ch.items())
    C.run(pool, [(st, C.ME, p, q) for q in range(14000, 14100) for st, p in pts], "objective.jsonl")


def side(pool):
    cells = run_main.cells()
    cells["nr"] = {(st, "-"): SETTINGS[st].with_(symbols_per_slot=nr.RB, overhead_bits=32) for st in ("rescue-W100", "rescue-snr-5")}
    cells["exact"] = {(st, "-"): SETTINGS[st] for st in RES}
    G = json.load(open(C.P("frozen.json")))
    rows_of = lambda path: [json.loads(x) for x in open(path) if x.strip()]
    for name in ("exact", "overhead", "shared", "nr", "noise"):
        path, res = os.path.join(OUT, f"c_side_{name}.jsonl"), {}
        cs = {k: c for k, c in cells[name].items() if k[0].startswith("rescue")}
        s = "nr_gosc_c" if name == "nr" else C.ME

        def mk(k, p):
            return dict(setting="/".join(k), family="gosc", scheme=s, point=p, cfg=cs[k].with_(**point_kw(p)))
        if name == "exact":
            pts = {k: G[f"{k[0]}/{C.ME}"][1] for k in cs}
        else:
            run_rows(pool, [(mk(k, f"eta{e:.4g}"), q) for q in range(100) for k in cs for e in GRID], path)
            data, pts = [r for r in rows_of(path) if r["seed"] < 100], {}
            for k in cs:
                x = select(data, "/".join(k), "gosc", *reference(k[0]))
                if x:
                    pts[k] = x[2]
        for k in cs:
            m, target = reference(k[0])
            key = "/".join(k)
            if k not in pts:
                res[key] = None
                print(name, key, "target not reached", flush=True)
                continue
            q = res[key] = {"metric": m, "target": target, "point": pts[k],
                            **fresh(pool, cs[k].with_(**point_kw(pts[k])), s)}   # as run_side_v.py: also stores total_symbols
            print(name, key, pts[k], round(float(np.mean(q[m])), 3), round(float(np.mean(q["symbols"]))), flush=True)
        json.dump(res, open(os.path.join(OUT, f"validate_c_{name}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("vtune", "vfinal", "vreport", "sweep", "objective", "side"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.phase == "vreport":
        return vreport()
    C.job = job
    with Pool(a.workers) as pool:
        globals()[a.phase](pool)
    if a.phase == "vfinal":
        vreport()


if __name__ == "__main__":
    main()
