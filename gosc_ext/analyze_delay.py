"""Final comparison (seeds 7000-7399, frozen points).  Written before the final stage ran.

Per setting and comparator: channel-use ratio comparator/GOSC and outcome difference (positive:
GOSC better), paired bootstrap (B = 10,000), Holm over all ratios.  Verdict:
  win   ratio > 1 significantly, GOSC's outcome not significantly worse, GOSC meets the target
  loss  ratio < 1 significantly, comparator's outcome not significantly worse, comparator meets it
  mixed one scheme is cheaper but the other has the significantly better outcome, or the
        cheaper scheme misses the target on average
  tie   ratio not significant
'GOSC' is the main method recorded in delay_main.json before the final stage.
"""
import json
import os

import numpy as np

from .analyze_decouple import holm
from .run import HEADLINE, OUT
from .validate import reference


def main(path="delay_final.jsonl", n=400, me=None):
    me = me or json.load(open(os.path.join(OUT, "delay_main.json")))["main"]
    D = {}
    for r in map(json.loads, open(os.path.join(OUT, path))):
        m = reference_metric(r["setting"])
        D.setdefault((r["setting"], r["family"]), {})[r["seed"]] = (r["symbols"], r[m], r["point"])
    assert all(len(v) == n for v in D.values()), {k: len(v) for k, v in D.items() if len(v) != n}
    rng, E, ps = np.random.default_rng(7), {}, {}
    for st in HEADLINE:
        m, target = reference(st)
        sg = -1.0 if m == "completion_time" else 1.0
        seeds = sorted(D[st, me])
        X = {f: np.array([D[st, f][s][:2] for s in seeds], float) for (q, f) in D if q == st}
        i = rng.integers(0, n, (10000, n))
        for f, x in X.items():
            mg = sg * (x[:, 1] - target)
            E[st, f] = dict(point=D[st, f][seeds[0]][2], uses=x[:, 0].mean(), outcome=x[:, 1].mean(), target=target,
                            meets=bool(mg.mean() >= 0), sure=bool(np.percentile(mg[i].mean(1), 2.5) > 0))
        for f, x in X.items():
            if f == me:
                continue
            q = x[i, 0].mean(1) / X[me][i, 0].mean(1)
            d = sg * (X[me][:, 1] - x[:, 1])
            ps[st, f] = min(1.0, 2 * min((q <= 1).mean(), (q >= 1).mean()) + 1e-4)
            E[st, f].update(ratio=x[:, 0].mean() / X[me][:, 0].mean(), ratio_ci=np.percentile(q, [2.5, 97.5]).tolist(),
                            diff=d.mean(), diff_ci=np.percentile(d[i].mean(1), [2.5, 97.5]).tolist())
    h = holm(ps)
    for (st, f), p in h.items():
        e, g = E[st, f], E[st, me]
        e["p_holm"] = p
        if p >= 0.05:
            v = "tie"
        elif e["ratio"] > 1:
            v = "win" if g["meets"] and e["diff_ci"][1] >= 0 else "mixed"
        else:
            v = "loss" if e["meets"] and e["diff_ci"][0] <= 0 else "mixed"
        e["verdict"] = v
    for st in HEADLINE:
        g = E[st, me]
        print(f"{st} target {g['target']:.3f} | {me} {g['point']} {g['uses']:.0f} -> {g['outcome']:.3f} meets {g['meets']}/{g['sure']}")
        for (q, f), e in E.items():
            if q == st and f != me:
                print(f"   {f:14s} {e['point']:12s} {e['uses']:7.0f} -> {e['outcome']:6.3f} {str(e['meets']):5s} ratio {e['ratio']:5.2f} "
                      f"[{e['ratio_ci'][0]:.2f},{e['ratio_ci'][1]:.2f}] p {e['p_holm']:.3f} diff {e['diff']:+.3f} [{e['diff_ci'][0]:+.3f},{e['diff_ci'][1]:+.3f}] {e['verdict']}")
    fam = sorted({f for _, f in ps})
    print({f: {v: sum(E[st, f]["verdict"] == v for st in HEADLINE if (st, f) in ps) for v in ("win", "tie", "mixed", "loss")} for f in fam})
    json.dump({f"{a}/{b}": e for (a, b), e in E.items()}, open(os.path.join(OUT, path.replace(".jsonl", "_summary.json")), "w"), indent=1, default=float)


def reference_metric(st):
    return "saved_fraction" if st.startswith("rescue") else "completion_time"


if __name__ == "__main__":
    main()
