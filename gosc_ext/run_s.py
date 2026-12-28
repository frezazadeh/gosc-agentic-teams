"""Extended comparison with further published schedulers (sota.py).

Protocol, fixed on 26 Dec 2026 before any run below.  It replaces the final comparison of run_v.py in
the paper; that result was known when this was written, and the paper says so.

  sweep     seeds 0-99.  New: tom2c (10 thresholds), periodic_good_v / aoi_good_v (trigger-only
            controls), and for EVERY priced scheme (GOSC, joint, 10% BLER, Whittle, AoII, learned) the
            geometric midpoints of its grid.  Reason: GOSC's prices were a factor 3 apart, the
            learned policy's a factor 1.9, which blurs a comparison of costs at a target.
  schednet  three training runs per task (train_schednet.py); the run with the best training score is
            swept over its 12 (k, m).
  refine    for every scheme and setting, the three cheapest points within 2% (search) or 0.01
            (rescue) of the target on seeds 0-99 get 100 more seeds, 12000-12099.
  freeze    cheapest point meeting the target on the 200 pooled seeds.
  final     seeds 16000-16399, used by nothing else, every frozen point once; verdict rule of
            analyze_delay.py, Holm over all ratios.  Reported whatever the outcome.
  objective mission objective (3) on held-out seeds 14000-14099: for each of the four weights of
            analyze_objective.py every scheme uses its best swept point of seeds 0-99.
  transfer  the ten conditions per task of run_transfer.py for GOSC, learned and tom2c at the points
            frozen on W100, seeds 18000-18099, verdict rule of run_transfer.py.

    python -m gosc_ext.run_s sweep|schednet|refine|final|objective|transfer|status [--workers 6]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from experiments.plot_revision import load as jload, table

from . import adaptive, learned, run_v, sota  # noqa: F401
from . import schemes as _S
from .learned import ROOT, WRANGE
from .run import HEADLINE, OUT, SETTINGS
from .run_delay import PUB, run
from .run_transfer import COND
from .validate import meets, point_kw, reference

ME = "gosc_goodrate_v"
P = lambda n: os.path.join(OUT, f"s_{n}")
TAU = (0.01, 0.03, 0.1, 0.3, 0.55, 1.0, 1.3, 1.7, 2.2, 3.0)
MID = {"search": (5.5e-6, 1.7e-5, 5.5e-5, 1.7e-4, 5.5e-4), "rescue": (5.5e-6, 1.7e-5, 5.5e-5, 1.7e-4, 5.5e-4, 1.7e-3, 5.5e-3)}
PMID = {"whittle": (0.0055, 0.017, 0.055, 0.17, 0.55, 1.7, 5.5), "aoii": (0.0017, 0.0055, 0.017, 0.055, 0.17, 0.55, 1.7)}
OWN = ("gosc_goodrate", "gosc", "gosc_convrate")
FAMILIES = (ME, "periodic", "whittle", "aoii", "learned", "tom2c", "schednet", "periodic_good_v", "aoi_good_v", "gosc_convrate_v", "gosc_v")
REFINE, FINAL, OBJ, TRANSFER = range(12000, 12100), range(16000, 16400), range(14000, 14100), range(18000, 18100)
SRUNS = range(3)
for _r in SRUNS:
    _S.EXT_SCHEMES[f"schednet_s{_r}"] = lambda c, ch, r=_r: sota.SchedNet(c, ch, os.path.join(ROOT, f"schednet_{c.task}_s{r}_best.npz"))
task = lambda st: st.split("-")[0]
row = lambda st, f, s, p: dict(setting=st, family=f, scheme=s, point=p, cfg=SETTINGS[st].with_(**point_kw(p)))
rd = lambda n: [json.loads(x) for x in open(os.path.join(OUT, n))] if os.path.exists(os.path.join(OUT, n)) else []


def best_schednet(t):
    s = {k: min(r["score"] for r in map(json.loads, open(os.path.join(ROOT, f"schednet_{t}_s{k}_log.jsonl"))) if "score" in r) for k in SRUNS}
    return min(s, key=s.get), s


def sweep(pool):
    rows = []
    for st in HEADLINE:
        t, v = task(st), "_v" if st.startswith("rescue") else ""
        rows += [row(st, s + "_v", s + v, f"eta{e}") for s in OWN for e in MID[t]]
        rows += [row(st, s, s + n, f"eta{e}") for s, es in PMID.items() for e in es for n in (("", "_nc") if v else ("",))]
        rows += [row(st, "tom2c", "tom2c", f"eta{e}") for e in TAU]
        rows += [row(st, s, s, f"k{k}") for s, ks in (("periodic_good_v", (1, 2, 4, 8, 16)), ("aoi_good_v", (2, 4, 8, 16))) for k in ks]
        g = np.geomspace(*WRANGE[t], 8)
        k = run_v.best_run(t)[0]
        rows += [row(st, "learned", f"learned_s{k}", f"eta{float(e):.3g}") for e in np.sqrt(g[1:] * g[:-1])]
    print(len(rows), "configurations", flush=True)
    run(pool, [(r, s) for s in range(100) for r in rows], P("sweep.jsonl"))


def schednet(pool):
    b = {t: best_schednet(t) for t in ("search", "rescue")}
    print("schednet runs", b, flush=True)
    rows = [row(st, "schednet", f"schednet_s{b[task(st)][0]}", f"k{k + 100 * m}") for st in HEADLINE for k, m in sota.KM]
    run(pool, [(r, s) for s in range(100) for r in rows], P("sweep.jsonl"))


def data():
    """{(setting, family): {(scheme, point): {seed: (uses, metric)}}} of every sweep."""
    D = collections.defaultdict(lambda: collections.defaultdict(dict))
    best = {t: f"learned_s{run_v.best_run(t)[0]}" for t in ("search", "rescue")}
    m = lambda st: "saved_fraction" if st.startswith("rescue") else "completion_time"

    def add(r, f):
        if f in FAMILIES and r["seed"] < 100 or r["seed"] in REFINE:
            D[r["setting"], f][r["scheme"], r["point"]][r["seed"]] = (r["symbols"], r[m(r["setting"])])
    for r in rd("decouple.jsonl") + rd("delay_sweep.jsonl"):
        if r["scheme"] in PUB:
            add(r, r["scheme"])
        elif r["setting"].startswith("search"):
            add(r, r["scheme"] + "_v")
    for r in rd("v_sweep.jsonl"):
        add(r, r["family"])
    for r in rd("v_learned_sweep.jsonl"):
        if r["setting"] in HEADLINE and r["scheme"] == best[task(r["setting"])]:
            add(r, "learned")
    for r in rd("s_sweep.jsonl") + rd("s_refine.jsonl"):
        add(r, r["family"])
    per = [table(jload(n)) for n in ("rate_aware", "filtered_periodic", "suppress_periodic", "rescue")]
    for st in HEADLINE:
        key, res = st.replace("search-", ""), st.startswith("rescue")
        for t in per:
            for (sch, p), v in t.items():
                own = t is not per[3] and p.startswith(key + "/") and sch in ("sem_ra", "sem_raf", "sem_ras")
                if own or (res and t is per[3] and sch == "sem_ra" and p.startswith(st[7:] + "/")):
                    q = D[st, "periodic"][sch, p.split("/", 1)[1]]
                    q.update({r["seed"]: (r["symbols"], r[m(st)]) for r in v if r["seed"] < 100})
    return D


def mean(v, seeds=None):
    return np.mean([x for s, x in v.items() if seeds is None or s in seeds], 0)


def candidates(D):
    out = []
    for st in HEADLINE:
        m, target = reference(st)
        slack = target * 1.02 if m == "completion_time" else target - 0.01
        for f in FAMILIES:
            c = sorted((mean(v, range(100))[0], k) for k, v in D[st, f].items()
                       if sum(s < 100 for s in v) == 100 and meets(m, mean(v, range(100))[1], slack))[:3]
            out += [row(st, f, *k) for _, k in c]
    return out


def refine(pool):
    run(pool, [(r, s) for s in REFINE for r in candidates(data())], P("refine.jsonl"))


def freeze():
    D, pts = data(), {}
    for st in HEADLINE:
        m, target = reference(st)
        for f in FAMILIES:
            c = [(mean(v)[0], *k) for k, v in D[st, f].items() if len(v) == 200 and meets(m, mean(v)[1], target)]
            if c:
                u, s, p = min(c)
                pts[f"{st}/{f}"] = (s, p, float(u))
            else:
                print("target not reached:", st, f, flush=True)
    return pts


def final(pool):
    if not os.path.exists(P("frozen.json")):
        json.dump(freeze(), open(P("frozen.json"), "w"), indent=1)
    pts = json.load(open(P("frozen.json")))
    for k, v in pts.items():
        print("frozen", k, *v, flush=True)
    run(pool, [(row(*k.split("/"), s, p), i) for i in FINAL for k, (s, p, _) in pts.items()], P("final.jsonl"))


WEIGHTS = {"search": (3e-4, 1e-3, 3e-3, 1e-2), "rescue": (3e-5, 1e-4, 3e-4, 1e-3)}


def objective(pool):
    D, ch = data(), {}
    for st in HEADLINE:
        res = st.startswith("rescue")
        for f in FAMILIES:
            A = {k: mean(v, range(100)) for k, v in D[st, f].items() if sum(s < 100 for s in v) == 100}
            for w in WEIGHTS[task(st)]:
                ch[f"{st}/{f}/{w}"] = min(A, key=lambda k: (8 * (1 - A[k][1]) if res else A[k][1]) + w * A[k][0])
    json.dump(ch, open(P("objective_points.json"), "w"), indent=1)
    rows = {(k.split("/")[0], *v): row(*k.split("/")[:2], *v) for k, v in ch.items()}
    run(pool, [(r, s) for s in OBJ for r in rows.values()], P("objective.jsonl"))


def transfer(pool):
    F, rows = json.load(open(P("frozen.json"))), []
    for t in ("search", "rescue"):
        for f in (ME, "learned", "tom2c"):
            if f"{t}-W100/{f}" in F:
                s, p, _ = F[f"{t}-W100/{f}"]
                rows += [dict(setting=f"{t}/{c}", family=f, scheme=s, point=p, cfg=SETTINGS[f"{t}-W100"].with_(**{**kw, **point_kw(p)})) for c, kw in COND.items()]
    run(pool, [(r, s) for s in TRANSFER for r in rows], P("transfer.jsonl"))


def status(_=None):
    D = data()
    for st in HEADLINE:
        for f in FAMILIES:
            print(st, f, len(D[st, f]), "points,", sum(sum(s < 100 for s in v) == 100 for v in D[st, f].values()), "complete")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("sweep", "schednet", "refine", "final", "objective", "transfer", "status"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.phase == "status":
        status()
    else:
        with Pool(a.workers) as pool:
            globals()[a.phase](pool)
        if a.phase == "final":
            from .analyze_delay import main
            main("s_final.jsonl", len(FINAL), ME)
