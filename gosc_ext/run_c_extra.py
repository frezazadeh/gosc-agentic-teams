"""Addendum to run_c.py, written 27 Dec 2026 ~09:45, while the final runs were in progress and before any final
outcome had been read (only mission counts and the tuning results had been looked at).

Reason: MAPPO runs s2 and s3 never met the rescue target by one standard error at W = 100 and W = 50, at any price, so
run_c.py froze no point for them there and leaves out 4 of the 30 MAPPO cells.  These include the two cells GOSC lost in
the third comparison, so leaving them out would favour GOSC.
Rule for the four cells: the cheapest tuned price whose MEAN outcome meets the target on the tuning seeds, i.e. without
the margin GOSC has to keep (this favours MAPPO).  Same final seeds, GOSC unchanged, Holm over all ratios again.
Must be disclosed with the result.

    python -m gosc_ext.run_c_extra run|report [--workers 2]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import run_c as C
from .validate import meets, reference

CELLS = [(st, s) for st in ("rescue-W100", "rescue-W50") for s in ("learned_s2", "learned_s3")]


def points():
    F = json.load(open(C.P("frozen.json")))
    D = collections.defaultdict(list)
    for r in C.rd("tune.jsonl"):
        D[r["setting"], r["scheme"], r["point"]].append((r["symbols"], r[C.metric(r["setting"])]))
    out = []
    for st, s in CELLS:
        assert f"{st}/{s}" not in F
        m, target = reference(st)
        ok = {}
        for (a, b, p), v in D.items():
            if (a, b) == (st, s):
                v = np.array(v, float)
                assert len(v) == len(C.TUNE)
                if meets(m, v[:, 1].mean(), target):
                    ok[p] = v[:, 0].mean()
        out.append((st, s, min(ok, key=ok.get)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.phase == "run":
        pts = points()
        print(pts, flush=True)
        with Pool(a.workers) as pool:
            C.run(pool, [(*p, q) for q in C.FINAL for p in pts], "extra.jsonl")
        return
    rd, P = C.rd, C.P
    C.rd = lambda n: rd("final.jsonl") + rd("extra.jsonl")
    C.P = lambda n: P("summary_all.json") if n == "summary.json" else P(n)
    C.report()


if __name__ == "__main__":
    main()
