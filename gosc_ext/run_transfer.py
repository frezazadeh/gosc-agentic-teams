"""Transfer of frozen operating points to conditions used neither for tuning nor for training.

Fixed before the first mission was run (25 Dec 2026):
  - GOSC (gosc_goodrate) and the learned scheduler keep the points frozen on search-W100 and
    rescue-W100 (GOSC eta 3e-6 / 1e-3, learned 0.000193 / 0.000518); nothing is re-tuned or re-trained.
  - The same ten conditions for both tasks; none was in the learned policy's training set
    (search: W100, K10, clustered; rescue: W100, W50, -5 dB) or in a tuning sweep of either method
    at these points.  Seeds 8000-8099 are used here only.
  - Paired bootstrap, Holm over the 20 channel-use ratios (learned / GOSC).  No target exists, so
      win    GOSC uses significantly less, its outcome is not significantly worse
      loss   learned uses significantly less, its outcome is not significantly worse
      mixed  the cheaper scheme has the significantly worse outcome
      tie    no significant difference in channel uses
  - All 20 cells are reported.

    python -m gosc_ext.run_transfer [--workers 6]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple, learned  # noqa: F401
from .analyze_decouple import holm
from .report_second import cmp
from .run import OUT, SETTINGS
from .run_delay import run

PATH, SEEDS = os.path.join(OUT, "transfer.jsonl"), range(8000, 8100)
POINT = {"search": {"gosc_goodrate": 3e-6, "learned": 0.000193}, "rescue": {"gosc_goodrate": 1e-3, "learned": 0.000518}}
COND = {"snr-10": dict(snr_ref_db=-10), "snr0": dict(snr_ref_db=0), "snr15": dict(snr_ref_db=15),
        "W200": dict(symbols_per_slot=200), "W400": dict(symbols_per_slot=400), "K4": dict(n_agents=4), "K8": dict(n_agents=8),
        "loss0.3": dict(dl_loss=0.3), "delay3": dict(dl_delay=3), "fbl5": dict(error_model="fbl", snr_ref_db=5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rows = [dict(setting=f"{t}/{c}", family=s, scheme=s, point=f"eta{w}", cfg=SETTINGS[f"{t}-W100"].with_(energy_price=w, **kw))
            for t in POINT for c, kw in COND.items() for s, w in POINT[t].items()]
    with Pool(a.workers) as pool:
        run(pool, [(r, s) for s in SEEDS for r in rows], PATH)
    D = collections.defaultdict(dict)
    for r in map(json.loads, open(PATH)):
        D[r["setting"], r["scheme"]][r["seed"]] = r
    res = {}
    for t in POINT:
        m = "completion_time" if t == "search" else "saved_fraction"
        for c in COND:
            g, p = ({k: [D[f"{t}/{c}", s][i][k] for i in SEEDS] for k in ("symbols", m)} for s in ("gosc_goodrate", "learned"))
            res[f"{t}/{c}"] = cmp(g, p, m, 0.0)
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for k, e in res.items():
        lo, hi = e["dci"]                                    # positive: GOSC better
        sig = h[k] < 0.05
        v = "tie" if not sig else ("win" if hi >= 0 else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 else "mixed")
        e.update(p_holm=h[k], verdict=v)
        tot[k.split("/")[0], v] += 1
        print(f"{k:16s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) learned {e['yp']:.3f} ({e['up']:.0f}) ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] pH {h[k]:.4f} GOSC better by {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    print(dict(tot))
    json.dump(res, open(os.path.join(OUT, "transfer_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
