"""Evaluate the learned scheduler exactly as every other scheme (protocol fixed before training):

  pick    of two independent training runs per task, keep the policy with the best calibration score
  sweep   evaluation seeds 0-99, eight channel-use prices spanning the training range
  final   the cheapest point whose mean outcome meets the target, once on seeds 7000-7399,
          against the GOSC missions already stored there (GOSC is not re-tuned)
  report  ratio, outcome difference (Holm over the six settings) and mission objective (3)

    python -m gosc_ext.run_learned [--workers 6]
"""
import argparse
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np

from . import learned  # noqa: F401
from .analyze_decouple import holm
from .learned import ROOT, WRANGE
from .report_second import cmp
from .run import HEADLINE, OUT, SETTINGS
from .run_decouple import load
from .run_delay import FSEEDS, run
from .validate import point_kw, reference, select

SWEEP, FINAL = os.path.join(OUT, "learned_sweep.jsonl"), os.path.join(OUT, "learned_final.jsonl")
ME = "gosc_goodrate"


def pick():
    for task in ("search", "rescue"):
        s = {}
        for k in (0, 1):
            p = os.path.join(ROOT, f"{task}_s{k}_log.jsonl")
            if os.path.exists(p):
                s[k] = min(r["score"] for r in map(json.loads, open(p)) if "score" in r)
        b = min(s, key=s.get)
        shutil.copy(os.path.join(ROOT, f"{task}_s{b}_best.npz"), os.path.join(ROOT, f"{task}.npz"))
        print("policy", task, "calibration scores", s, "-> run", b, flush=True)


def report(frozen):
    F, G = {}, {}
    for r in map(json.loads, open(FINAL)):
        F.setdefault(r["setting"], {})[r["seed"]] = r
    for r in map(json.loads, open(os.path.join(OUT, "delay_final.jsonl"))):
        if r["family"] == ME:
            G.setdefault(r["setting"], {})[r["seed"]] = r
    res = {}
    for st in HEADLINE:
        if st not in frozen:
            res[st] = None
            continue
        m, target = reference(st)
        L = lambda d: {k: [d[st][s][k] for s in FSEEDS] for k in ("symbols", m)}
        res[st] = {**cmp(L(G), L(F), m, target), "point": frozen[st]}
    h = holm({k: e["p"] for k, e in res.items() if e})
    for st, e in res.items():
        if e:
            e["p_holm"] = h[st]
        print("final", st, "target not reached on evaluation seeds" if not e else
              f"{e['point']} ratio {e['ratio']:.2f} {np.round(e['ci'], 2)} pH {h[st]:.4f} | outcome GOSC {e['yg']:.3f} learned {e['yp']:.3f} diff {e['diff']:+.3f} {np.round(e['dci'], 3)} | meets {e['g']} {e['b']}")
    json.dump(res, open(os.path.join(OUT, "learned_summary.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    pick()
    rows = [dict(setting=st, family="learned", scheme="learned", point=f"eta{float(w):.3g}", cfg=SETTINGS[st].with_(energy_price=float(f"{w:.3g}")))
            for st in HEADLINE for w in np.geomspace(*WRANGE[st.split("-")[0]], 8)]
    with Pool(a.workers) as pool:
        run(pool, [(r, s) for s in range(100) for r in rows], SWEEP)
        data, frozen = [json.loads(x) for x in open(SWEEP)], {}
        for st in HEADLINE:
            m, target = reference(st)
            x = select(data, st, "learned", m, target)
            print("sweep", st, "target", round(target, 3), [(r["point"], round(float(np.mean([q[m] for q in data if q["setting"] == st and q["point"] == r["point"]])), 3),
                  round(float(np.mean([q["symbols"] for q in data if q["setting"] == st and q["point"] == r["point"]])))) for r in rows if r["setting"] == st], "->", x and x[2], flush=True)
            if x:
                frozen[st] = x[2]
        run(pool, [(dict(setting=st, family="learned", scheme="learned", point=p, cfg=SETTINGS[st].with_(**point_kw(p))), s) for s in FSEEDS for st, p in frozen.items()], FINAL)
    report(frozen)


if __name__ == "__main__":
    main()
